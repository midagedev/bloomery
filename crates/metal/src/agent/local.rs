//! The world a start runs in on this Mac: the Metal census, the host's memory, the hub's listing
//! and the cache. [`Local`] answers what [`World`] asks of them; the session's open, which only
//! the binary holds, is the closure it is given.
//!
//! A row's files come from its repo's listing at the repo's `main` branch (one listing a repo),
//! less what the cache holds: the hub's own helpers read them ([`hf::catalog::availability`]). A
//! listing the network refuses leaves the cache to stand in, as `--hf` does; any other failure of
//! a listing ends the pick by name. A row is planned from its header: the cache's own file when it
//! holds the set whole, else a header-only copy read by range ([`model_hf::remote`]) under the
//! cache's `headers` directory. A row whose header cannot be read is the plan's refusal `header`,
//! with the cause on stderr.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use bloomery_device::Census;
use hf::catalog::{self, Avail, Kind};
use hf::fetch::{self, Client, Event as FetchEvent, NOT_THERE_HINT, verified_entries};
use hf::source::Source;
use hf::{Entry, HfError};
use model_hf::remote;
use serve::Server;
use serve::exit::Code;
use serve::listener::Listener;

use super::drive::World;
use super::fit::{self, CTX_DEFAULT, Fits, Unfit, Wants};
use super::flags::Args;
use super::pick::{self, Machine, Plan, PlanRefusal, REVISION, Row, estimate};
use super::refuse::{self, NAME, Refusal};
use crate::census::MetalCensus;
use crate::model_arg::{self, Model, ResolveError};

/// One repo as the pick reads it.
struct Repo {
    /// The listing; `None` where the hub could not be reached and the cache stands in.
    listed: Option<Vec<Entry>>,
    /// The cache's verified files.
    cached: Vec<Entry>,
}

impl Repo {
    /// The cached checkpoint index, when the row is a folder and the cache holds it verified.
    fn index(&self, row: &Row, root: &Path) -> Result<Option<PathBuf>, HfError> {
        let entries = self.listed.as_deref().unwrap_or(&self.cached);
        if row.kind == Kind::Folder
            && entries.iter().any(|e| {
                e.path == safetensors::Folder::INDEX && catalog::is_cached(e, &self.cached)
            })
        {
            return hf::cache_path(root, row.repo, safetensors::Folder::INDEX).map(Some);
        }
        Ok(None)
    }
}

/// What the pick has read of the hub and the cache.
pub struct Hub {
    client: Client,
    root: PathBuf,
    repos: BTreeMap<&'static str, Repo>,
    /// The file or folder each row was planned from, by repo and variant: a row planned in two
    /// rooms (the room now and the machine's) reads its header from the hub once.
    headers: BTreeMap<(&'static str, &'static str), PathBuf>,
}

impl Hub {
    /// The hub as the process's environment gives it: the cache at `$BLOOMERY_CACHE`, else
    /// `~/.cache/bloomery/hf`; offline under `$HF_HUB_OFFLINE`.
    fn new() -> Result<Hub, Refusal> {
        let root = model_arg::cache_root().map_err(|e| refuse::hf_refusal(&e))?;
        let client = Client::new(root).map_err(|e| refuse::hf_refusal(&e))?;
        Ok(Hub::over(client))
    }

    /// The hub `client` reaches, and the cache it fills.
    #[must_use]
    pub fn over(client: Client) -> Hub {
        Hub {
            root: client.root.clone(),
            client,
            repos: BTreeMap::new(),
            headers: BTreeMap::new(),
        }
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

    /// What the listing and the cache hold of `row`. Where no listing could be read the verified
    /// files are all there is: a row whose set they hold whole is present with nothing to fetch,
    /// and every other row is [`Avail::OfflineUncached`].
    fn avail(&mut self, row: &Row) -> Result<Avail, HfError> {
        let root = self.root.clone();
        let repo = self.repo(row.repo)?;
        let index = repo.index(row, &root)?;
        match &repo.listed {
            Some(entries) => catalog::availability(
                row.files(),
                entries,
                &repo.cached,
                index.as_deref(),
                &|file| fetch::held_bytes(&root, row.repo, file),
            ),
            None => Ok(catalog::availability_offline(
                row.files(),
                &repo.cached,
                index.as_deref(),
            )),
        }
    }

    /// The bytes of all of `row`'s files in the listing, those the cache holds included: what a
    /// load of the set takes, whatever is still to fetch.
    fn set_bytes(&mut self, row: &Row) -> Result<u64, String> {
        let root = self.root.clone();
        let repo = self.repo(row.repo).map_err(|e| e.to_string())?;
        let entries: &[Entry] = repo.listed.as_deref().unwrap_or(&repo.cached);
        let index = repo.index(row, &root).map_err(|e| e.to_string())?;
        let files = catalog::row_files(row.files(), entries, index.as_deref())
            .map_err(|e| e.to_string())?
            .ok_or_else(|| format!("{}: the listing lacks {}", row.repo, row.variant))?;
        Ok(files.iter().map(|file| file.size).sum())
    }

    /// The file or folder the plan of `row` reads: the cache's own when it holds the whole set,
    /// else a header-only copy under the cache's `headers` directory (the headers are read again
    /// on every pick, since `main` moves, and once in a pick: a row asked in two rooms is read
    /// once).
    fn header(&mut self, row: &'static Row) -> Result<PathBuf, String> {
        if let Some(path) = self.headers.get(&(row.repo, row.variant)) {
            return Ok(path.clone());
        }
        let path = self.read_header(row)?;
        self.headers.insert((row.repo, row.variant), path.clone());
        Ok(path)
    }

    /// [`Hub::header`], read from the hub.
    fn read_header(&mut self, row: &Row) -> Result<PathBuf, String> {
        let root = self.root.clone();
        let repo = self.repo(row.repo).map_err(|e| e.to_string())?;
        // Where no listing could be read the verified files are all there is.
        let entries: &[Entry] = repo.listed.as_deref().unwrap_or(&repo.cached);
        let index = repo.index(row, &root).map_err(|e| e.to_string())?;
        let files = catalog::row_files(row.files(), entries, index.as_deref())
            .map_err(|e| e.to_string())?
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
                    hf::cache_path(&root, row.repo, &first.path).map_err(|e| e.to_string())
                }
                Kind::Folder => Ok(root.join(row.repo)),
            };
        }
        if repo.listed.is_none() {
            return Err(format!(
                "{}: no listing, and the cache holds no whole set",
                row.repo
            ));
        }
        sparse(&self.client, &root, row, &files)
    }
}

/// `files` of `row` as a header-only copy under the cache, and the path the plan opens it by.
fn sparse(client: &Client, root: &Path, row: &Row, files: &[Entry]) -> Result<PathBuf, String> {
    let dir = remote::headers_dir(root, row.repo, REVISION);
    match row.kind {
        Kind::Gguf => {
            let paths = remote::sparse_set(
                client,
                row.repo,
                REVISION,
                files,
                &dir,
                &mut |_: &Entry, _: &remote::HeaderStat| {},
            )
            .map_err(|e| e.to_string())?;
            paths
                .into_iter()
                .next()
                .ok_or_else(|| format!("{}: the set has no file", row.repo))
        }
        Kind::Folder => {
            remote::sparse_checkpoint(client, row.repo, REVISION, files, &dir, &mut |_: &Entry| {})
                .map_err(|e| e.to_string())
        }
    }
}

/// The host's available memory, or the refusal that names the read that failed. A start reads it
/// once, here, and the devices' free bytes are capped by the same figure
/// ([`crate::census::MetalCensus`]): one definition of "available".
fn host_available(read: Result<os::HostMemory, os::OsError>) -> Result<u64, Refusal> {
    read.map(|memory| memory.available_bytes).map_err(|e| {
        Refusal::new(
            Code::Refused,
            format!("the host's available memory could not be read: {e}"),
        )
    })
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

    /// The world over `hub`, the hub's listing and cache a test serves.
    pub fn over(hub: Hub, open: O) -> Local<O> {
        Local {
            hub: Some(hub),
            open,
        }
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
        let host_room = host_available(os::host_memory())?;
        let no_device = |why: String| Refusal::new(Code::NoDevice, why);
        let cards = MetalCensus::census().map_err(|e| no_device(e.to_string()))?;
        if cards.is_empty() {
            return Err(no_device(pick::NO_DEVICE.to_owned()));
        }
        let root = self.hub()?.root.clone();
        let cache_free = catalog::cache_free_bytes(&root).map_err(|e| refuse::hf_refusal(&e))?;
        Ok(Machine {
            cards,
            host_room,
            cache_root: root,
            cache_free,
        })
    }

    fn listed(&mut self, row: &'static Row) -> Result<Avail, Refusal> {
        self.hub()?.avail(row).map_err(|e| refuse::hf_refusal(&e))
    }

    fn plan(&mut self, row: &'static Row, wants: &Wants, free: u64) -> Result<Plan, PlanRefusal> {
        if !row.plans_from_header() {
            // The cache's own folder is planned as any other; the files still to come are not.
            let held = self.hub().and_then(|hub| {
                let avail = hub.avail(row).map_err(|e| refuse::hf_refusal(&e))?;
                match avail {
                    Avail::Present {
                        download_bytes: 0, ..
                    } => Ok(None),
                    Avail::Present { .. } => hub
                        .set_bytes(row)
                        .map(Some)
                        .map_err(|why| Refusal::new(Code::Refused, why)),
                    Avail::NotInRepo | Avail::OfflineUncached => Ok(None),
                }
            });
            match held {
                Ok(Some(bytes)) => return estimate(bytes, free),
                Ok(None) => {}
                Err(refusal) => {
                    eprintln!("{NAME}: pick: {}:{}: {refusal}", row.repo, row.variant);
                    return Err(PlanRefusal::header());
                }
            }
        }
        let path = match self.hub().map(|hub| hub.header(row)) {
            Ok(Ok(path)) => path,
            Ok(Err(why)) => {
                eprintln!("{NAME}: pick: {}:{}: {why}", row.repo, row.variant);
                return Err(PlanRefusal::header());
            }
            Err(refusal) => {
                eprintln!("{NAME}: pick: {}:{}: {refusal}", row.repo, row.variant);
                return Err(PlanRefusal::header());
            }
        };
        match fit::of_path(&path, wants, CTX_DEFAULT, free) {
            Ok(fits) => Ok(Plan {
                ctx: Some(u64::try_from(fits.ctx).unwrap_or(u64::MAX)),
                fit: catalog::Fit::Planned,
                need: fits.held_bytes,
            }),
            Err(unfit) => {
                if !matches!(unfit, Unfit::NoFit { .. } | Unfit::PastLimit { .. }) {
                    eprintln!("{NAME}: pick: {}:{}: {unfit}", row.repo, row.variant);
                }
                Err(PlanRefusal::of(&unfit))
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

    fn fits(&mut self, path: &Path, wants: &Wants, free: u64) -> Result<Fits, Unfit> {
        fit::of_path(path, wants, CTX_DEFAULT, free)
    }

    fn open(&mut self, args: Args, model: &Model, listener: Listener) -> Result<Server, Refusal> {
        (self.open)(args, model, listener)
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use hf::Check;
    use hf::catalog::Status;
    use hf::fetch::digest;

    use super::*;

    const GGUF_REPO: &str = "o/Tiny-GGUF";
    const FOLDER_REPO: &str = "o/Tiny-4bit";
    const SHARD: &str = "Tiny-Q4_K_M.gguf";

    static GGUF_ROW: Row = Row {
        variant: "Q4_K_M",
        kind: Kind::Gguf,
        repo: GGUF_REPO,
        bytes: 0,
        status: Status::Verified { evidence: "test" },
    };

    static FOLDER_ROW: Row = Row {
        variant: "mlx-4bit",
        kind: Kind::Folder,
        repo: FOLDER_REPO,
        bytes: 0,
        status: Status::Verified { evidence: "test" },
    };

    /// A scratch directory of the test's own, removed when the test ends.
    struct Scratch(PathBuf);

    impl std::ops::Deref for Scratch {
        type Target = PathBuf;

        fn deref(&self) -> &PathBuf {
            &self.0
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn scratch(name: &str) -> Scratch {
        let dir =
            std::env::temp_dir().join(format!("bloomery-local-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("a scratch dir");
        Scratch(dir)
    }

    /// A `file://` hub under `dir/hub` that lists `repo` at `main` with `served` (path, bytes) and
    /// serves those files, and lists `unserved` (path, size) with no file behind them; a client
    /// caching under `dir/cache`. A served file longer than its bytes (`(path, bytes, size)` in
    /// `grown`) is a hole after them, as a model file is to a header read: it is listed at `size`.
    fn hub(
        dir: &Path,
        repo: &str,
        served: &[(&str, &[u8])],
        grown: &[(&str, &[u8], u64)],
        unserved: &[(&str, u64)],
    ) -> Client {
        let mut json = Vec::new();
        let listed = |path: &str, size: u64, oid: &str| {
            format!(
                "{{\"type\":\"file\",\"path\":\"{path}\",\"size\":{size},\"lfs\":{{\"oid\":\"{oid}\",\"size\":{size}}}}}"
            )
        };
        let put = |path: &str, content: &[u8], size: u64| {
            let src = dir.join("hub").join(repo).join("resolve/main").join(path);
            fs::create_dir_all(src.parent().expect("a parent")).expect("a hub dir");
            fs::write(&src, content).expect("a hub file");
            let file = fs::OpenOptions::new()
                .write(true)
                .open(&src)
                .expect("a hub file");
            file.set_len(size).expect("a hole after the bytes");
            src
        };
        for (path, content) in served {
            let size = content.len() as u64;
            let src = put(path, content, size);
            let oid = digest(&src, Check::Sha256, size).expect("a digest");
            json.push(listed(path, size, &oid));
        }
        for (path, content, size) in grown {
            put(path, content, *size);
            json.push(listed(path, *size, &"0".repeat(64)));
        }
        for (path, size) in unserved {
            json.push(listed(path, *size, &"0".repeat(64)));
        }
        let tree = dir.join("hub/api/models").join(repo).join("tree");
        fs::create_dir_all(&tree).expect("a tree dir");
        fs::write(tree.join("main"), format!("[{}]", json.join(","))).expect("a listing");
        Client {
            base: format!("file://{}", dir.join("hub").display()),
            token: None,
            root: dir.join("cache"),
            curl: "curl".into(),
            offline: false,
            revision: "main".to_owned(),
        }
    }

    /// `client` unable to reach its hub, as under `HF_HUB_OFFLINE`.
    fn offline(client: &Client) -> Client {
        Client {
            base: client.base.clone(),
            token: None,
            root: client.root.clone(),
            curl: client.curl.clone(),
            offline: true,
            revision: client.revision.clone(),
        }
    }

    /// Puts `paths` of `repo` into the client's cache, verified, as a fetch does.
    fn cache(client: &Client, repo: &str, paths: &[&str]) {
        let listed = client.listing_at(repo, REVISION).expect("a listing");
        for entry in listed.iter().filter(|e| paths.contains(&e.path.as_str())) {
            client.fetch(repo, entry, &mut |_| {}).expect("a fetch");
        }
    }

    /// The world over `client`, whose open is never called.
    fn world(
        client: Client,
    ) -> Local<impl FnMut(Args, &Model, Listener) -> Result<Server, Refusal>> {
        Local::over(Hub::over(client), |_, _, _| {
            Err(Refusal::new(Code::Refused, "the open is not under test"))
        })
    }

    /// The header of a GGUF a plan reads and the length of the whole file.
    fn header_file() -> (Vec<u8>, u64) {
        crate::arch::synthetic_header()
    }

    /// What the listing says is left to download is what the cache lacks: all of a row's file
    /// when the cache is empty, none once the cache holds it verified. Mutant: `avail` asks the
    /// helper with no cached files.
    #[test]
    fn a_listing_less_the_cache_is_what_is_left_to_download() {
        let dir = scratch("listed");
        let body = b"a model file".to_vec();
        let client = hub(&dir, GGUF_REPO, &[(SHARD, &body)], &[], &[]);
        let mut empty = world(offline_free(&client));
        assert_eq!(
            empty.listed(&GGUF_ROW).expect("listed"),
            Avail::Present {
                download_bytes: body.len() as u64,
                held: 0
            }
        );
        cache(&client, GGUF_REPO, &[SHARD]);
        let mut held = world(offline_free(&client));
        assert_eq!(
            held.listed(&GGUF_ROW).expect("listed"),
            Avail::Present {
                download_bytes: 0,
                held: 0
            }
        );
    }

    /// A client over the same hub and cache as `client`, with no state of its own.
    fn offline_free(client: &Client) -> Client {
        Client {
            base: client.base.clone(),
            token: None,
            root: client.root.clone(),
            curl: client.curl.clone(),
            offline: client.offline,
            revision: client.revision.clone(),
        }
    }

    /// Offline, a checkpoint folder is present only when the cache holds every shard its index
    /// names: with one shard missing the row is `offline-uncached` (the pick ends 74), not present
    /// with nothing to fetch. Mutant: the offline branch reads no index.
    #[test]
    fn a_folder_partly_cached_offline_is_offline_uncached() {
        let dir = scratch("partial");
        let index = br#"{"weight_map":{"t0":"a.safetensors","t1":"b.safetensors"}}"#;
        let client = hub(
            &dir,
            FOLDER_REPO,
            &[
                ("model.safetensors.index.json", index),
                ("a.safetensors", b"aaaa"),
                ("b.safetensors", b"bbbb"),
                ("config.json", b"{}"),
            ],
            &[],
            &[],
        );
        cache(
            &client,
            FOLDER_REPO,
            &[
                "model.safetensors.index.json",
                "a.safetensors",
                "config.json",
            ],
        );
        let mut partial = world(offline(&client));
        assert_eq!(
            partial.listed(&FOLDER_ROW).expect("listed"),
            Avail::OfflineUncached
        );
        cache(&client, FOLDER_REPO, &["b.safetensors"]);
        let mut whole = world(offline(&client));
        assert_eq!(
            whole.listed(&FOLDER_ROW).expect("listed"),
            Avail::Present {
                download_bytes: 0,
                held: 0
            }
        );
    }

    /// A row the cache does not hold is planned from a header-only copy read by range under the
    /// cache's `headers` directory: the plan says `planned` with the context the start serves, and
    /// the row's own cache stays empty (nothing was downloaded). Mutant: a plan that refuses a row
    /// the cache lacks.
    #[test]
    fn an_uncached_row_is_planned_from_a_header_only_copy() {
        let dir = scratch("planned");
        let (head, len) = header_file();
        let client = hub(&dir, GGUF_REPO, &[], &[(SHARD, &head, len)], &[]);
        let root = client.root.clone();
        let mut local = world(client);
        let wants = Wants {
            ctx: Some(4096),
            ..Wants::default()
        };
        let plan = local
            .plan(&GGUF_ROW, &wants, u64::MAX)
            .expect("the row is planned");
        let copy = remote::headers_dir(&root, GGUF_REPO, REVISION).join(SHARD);
        // The plan's need is the bytes the file's own fit check holds at those rows.
        let held = fit::of_path(&copy, &wants, CTX_DEFAULT, u64::MAX)
            .expect("the copy fits an unbounded room")
            .held_bytes;
        assert_eq!(
            plan,
            Plan {
                ctx: Some(4096),
                fit: catalog::Fit::Planned,
                need: held,
            }
        );
        assert!(copy.exists(), "{}", copy.display());
        assert!(
            verified_entries(&root, GGUF_REPO)
                .expect("the cache")
                .is_empty()
        );
    }

    /// A folder the seat plans only from its whole files (Inkling 2 Mini's, whose NVFP4 global
    /// scales are tensor data) is decided on its bytes while the cache lacks it: no header is read
    /// and nothing is written under the cache's `headers`, a room under the bytes is `no-fit`
    /// naming them (the whole set's, the cache's part of it included), and once the cache holds the folder whole the plan reads the cache's own
    /// folder (the synthetic folder here is refused as a file the seat does not run, which an
    /// estimate would not be). Mutant: a plan that reads a header-only copy of such a folder.
    #[test]
    fn a_folder_planned_only_from_its_whole_files_is_an_estimate_until_it_is_cached() {
        let row: &'static Row = crate::agent::pick::models()
            .iter()
            .find(|model| model.name == "inkling-2-mini")
            .and_then(|model| model.rows.first())
            .expect("the Inkling row");
        let dir = scratch("estimate");
        let index = br#"{"weight_map":{"t0":"a.safetensors"}}"#;
        let files: [(&str, &[u8]); 3] = [
            ("model.safetensors.index.json", index),
            ("a.safetensors", b"aaaa"),
            ("config.json", b"{}"),
        ];
        let client = hub(&dir, row.repo, &files, &[], &[]);
        let root = client.root.clone();
        let mut local = world(client.clone());
        let total: u64 = files.iter().map(|(_, body)| body.len() as u64).sum();
        let held = local
            .plan(row, &Wants::default(), total)
            .expect("the folder holds on its bytes");
        assert_eq!(
            held,
            Plan {
                ctx: None,
                fit: catalog::Fit::Estimate,
                need: total,
            }
        );
        assert!(
            !remote::headers_dir(&root, row.repo, REVISION).exists(),
            "an estimate reads no header"
        );
        let short = local
            .plan(row, &Wants::default(), total - 1)
            .expect_err("a room under the bytes");
        assert_eq!(
            (short.code.as_str(), short.need_bytes),
            ("no-fit", Some(total))
        );
        // A folder the cache holds in part still takes all its bytes: the room is judged on the set.
        cache(&client, row.repo, &["config.json"]);
        let part = world(client.clone())
            .plan(row, &Wants::default(), total - 1)
            .expect_err("a room under the whole set's bytes");
        assert_eq!(
            (part.code.as_str(), part.need_bytes),
            ("no-fit", Some(total))
        );
        let paths: Vec<&str> = files.iter().map(|(path, _)| *path).collect();
        cache(&client, row.repo, &paths);
        let refused = world(client)
            .plan(row, &Wants::default(), total)
            .expect_err("the cache's own folder is read, and this one is no model");
        assert_eq!(refused.code, "unsupported");
    }

    /// A row whose header cannot be read is the plan's refusal `header`, which `rejected` names, not
    /// an estimate that lets it pass: here the listing names a file the hub does not serve.
    /// Mutant: a row with no readable header passes.
    #[test]
    fn a_header_that_cannot_be_read_is_the_headers_refusal() {
        let dir = scratch("header");
        let client = hub(&dir, GGUF_REPO, &[], &[], &[(SHARD, 1 << 20)]);
        let mut local = world(client);
        let refused = local
            .plan(&GGUF_ROW, &Wants::default(), u64::MAX)
            .expect_err("no header, no plan");
        assert_eq!(refused, PlanRefusal::header());
        assert_eq!(refused.code, "header");
    }

    /// The start's flags reach the plan of a row, which refuses in its class with what would hold:
    /// a count past the file's training is `usage` offering its limit, a room it cannot fit `no-fit`
    /// naming the bytes. Mutant: the plan reads the default flags.
    #[test]
    fn the_start_flags_reach_the_plan_of_a_row() {
        let dir = scratch("flags");
        let (head, len) = header_file();
        let client = hub(&dir, GGUF_REPO, &[], &[(SHARD, &head, len)], &[]);
        let mut local = world(client);
        let past = Wants {
            ctx: Some(262_145),
            ..Wants::default()
        };
        let refused = local
            .plan(&GGUF_ROW, &past, u64::MAX)
            .expect_err("past the training");
        assert_eq!(
            (refused.code.as_str(), refused.ctx_offer),
            ("usage", Some(262_144))
        );
        let refused = local
            .plan(&GGUF_ROW, &Wants::default(), 1)
            .expect_err("no room");
        assert_eq!(refused.code, "no-fit");
        assert!(refused.need_bytes.is_some_and(|need| need > 1));
    }

    /// A host memory read that fails is its own named refusal: not `no-device`, which means no
    /// Metal device, and it names the read. Mutant: the class `no-device`.
    #[test]
    fn an_unreadable_host_memory_is_its_own_refusal() {
        let read = Err(os::OsError::Unsupported {
            call: "host_memory",
        });
        let refused = host_available(read).expect_err("a failed read refuses");
        assert_eq!(refused.code, Code::Refused);
        assert!(
            refused
                .message
                .contains("the host's available memory could not be read"),
            "{}",
            refused.message
        );
        let memory = os::HostMemory {
            total_bytes: 10,
            available_bytes: 7,
        };
        assert_eq!(host_available(Ok(memory)).expect("a read"), 7);
    }
}
