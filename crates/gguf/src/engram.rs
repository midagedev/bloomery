//! A model's Engram in its header, and the file that may hold its tables.
//!
//! The header states the Engram's scalars, its hash constants (as KV arrays or
//! as integer tensors) and the file of its tables under each publisher's
//! spelling: [`EngramFacts`] is one architecture's table of them, read through
//! [`crate::facts`], and [`crate::arch::engram_facts`] looks it up by the
//! file's `general.architecture`. Both the Engram crate and the model open read
//! the facts from this crate, which is why the mechanism sits here: they depend
//! on it and it on neither.
//!
//! The Engram tables of some sets are not in the model split: a separate GGUF
//! holds them, in either layout ([`EngramLayout`]) — a table a site, in a file
//! of architecture [`Companion::arch`] that `<arch>.engram.file` names, or
//! every site's rows in the one tensor of a file that names no architecture
//! (what llama.cpp takes as `--ple FILE`). [`Split::open`] attaches it
//! ([`attach_companion`]) as a further shard, so every reader that looks a
//! tensor up in the split, or opens the split's shard paths, sees the tables
//! as part of the model. The path a command line ([`name_companion`]) or the
//! environment ([`Companion::env`]) gives is one setting, and this module is
//! where the two meet.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use crate::facts::{Fact, FactError, HashFact, count, counts, counts_opt, full_key, text_opt};
use crate::{GENERAL_ARCHITECTURE, Gguf, LoadError, Split, Value};

/// The flag that names a model's companion file on a command line, as
/// llama.cpp spells it.
pub const COMPANION_FLAG: &str = "--ple";

/// The key a model and a companion state the checkpoint they are of under.
const GENERAL_BASENAME: &str = "general.basename";
/// The key a file states its own name under.
const GENERAL_NAME: &str = "general.name";
/// The key that states a model's version, a checkpoint's date where its
/// publisher names it by one.
const GENERAL_VERSION: &str = "general.version";

/// One architecture's Engram facts under every publisher's spelling.
#[derive(Clone, Copy, Debug)]
pub struct EngramFacts {
    /// The blocks that carry an Engram table.
    pub layer_ids: Fact,
    /// Hash heads per n-gram order.
    pub head_count: Fact,
    /// The longest n-gram.
    pub max_ngram: Fact,
    /// Values in one Engram row.
    pub key_length: Fact,
    /// The context value of a position before the sequence starts.
    pub pad_id: Fact,
    /// Rows of each site's table, when the file states them.
    pub rows: Fact,
    /// The companion file's name.
    pub file: Fact,
    /// The identity of the tables the model and the companion both state.
    pub source: Fact,
    /// Per site, one multiplier per n-gram position.
    pub multipliers: HashFact,
    /// Per site, one prime (bucket size) per hash head and order.
    pub primes: HashFact,
    /// Per site, each bucket's first row.
    pub offsets: HashFact,
    /// The compressed vocabulary, indexed by token id.
    pub token_map: HashFact,
    /// The tensor of Engram site `layer`'s table ([`EngramLayout::PerSite`]);
    /// `None` for an architecture whose files keep every site's rows in the
    /// one tensor alone.
    pub table: Option<fn(u64) -> String>,
    /// The one tensor that holds every site's rows back to back, in site
    /// order ([`EngramLayout::Concatenated`]).
    pub concat_table: &'static str,
    /// Per site, each bucket's first row counted from the concatenated
    /// table's row 0: what places a site in it.
    pub concat_offsets: Fact,
    /// The file that holds the tables when the model split lacks them.
    pub companion: Companion,
}

/// Where an architecture's Engram tables live when its model split lacks them.
#[derive(Clone, Copy, Debug)]
pub struct Companion {
    /// `general.architecture` of the companion file.
    pub arch: &'static str,
    /// The environment variable that names the companion file beside
    /// [`COMPANION_FLAG`]; `None` for an architecture the flag alone serves.
    pub env: Option<EnvPath>,
    /// The companions a refusal can name for the reader to download.
    pub published: &'static [Published],
}

/// An environment variable that holds a companion file's path.
#[derive(Clone, Copy, Debug)]
pub struct EnvPath {
    /// The variable, as the errors name it.
    pub name: &'static str,
    /// The path it holds, when set: used only when the model split lacks an
    /// Engram table.
    pub path: fn() -> Option<PathBuf>,
}

/// A companion file a publisher keeps beside its model files.
#[derive(Clone, Copy, Debug)]
pub struct Published {
    /// The `general.basename` of the models it is for.
    pub basename: &'static str,
    /// The file's name in the repository.
    pub file: &'static str,
    /// The repository's page.
    pub url: &'static str,
}

/// The companion the command line named, for the whole process.
static NAMED: OnceLock<PathBuf> = OnceLock::new();

/// The command line's [`COMPANION_FLAG`] names `path`: every split this process
/// opens from now on takes its Engram tables from it, as the architecture's
/// variable ([`Companion::env`]) would have it. A path that is no file, a
/// second call that names another file and the variable naming another one are
/// refused here, before the caller downloads or opens a model.
pub fn name_companion(path: &Path) -> Result<(), LoadError> {
    if !path.is_file() {
        return Err(not_a_file(COMPANION_FLAG, path));
    }
    for env in crate::arch::companions().filter_map(|c| c.env) {
        let var = (env.path)();
        given(Some(path), by_env(env, var.as_deref()))?;
    }
    let held = NAMED.get_or_init(|| path.to_path_buf());
    if one_file(held, path) {
        return Ok(());
    }
    Err(companion_err(
        path,
        format!(
            "{COMPANION_FLAG} names it, and {COMPANION_FLAG} {} before it: a model has one Engram file",
            held.display()
        ),
    ))
}

/// What a start says of the Engram companion `split`, the process's model,
/// took: the file, its tables' type and their rows; `None` for a model that
/// takes none. A model that takes none while the command line's
/// [`COMPANION_FLAG`] names a file ([`name_companion`]) is refused by name, so
/// a flag that did nothing is never silent.
pub fn companion_line(split: &Split) -> Result<Option<String>, LoadError> {
    line_of(NAMED.get().map(PathBuf::as_path), split)
}

fn line_of(named: Option<&Path>, split: &Split) -> Result<Option<String>, LoadError> {
    let Some((path, g)) = split.companion() else {
        return match named {
            Some(p) => Err(companion_err(
                p,
                format!(
                    "{COMPANION_FLAG} names it, and this {} model reads no Engram file",
                    split.architecture().unwrap_or("<missing>")
                ),
            )),
            None => Ok(None),
        };
    };
    let tables: Vec<_> = g
        .iter_tensors()
        .map(|t| {
            let rows = t.dims.get(1).copied().unwrap_or(0);
            format!("{} {} rows={rows}", t.name, t.ty)
        })
        .collect();
    Ok(Some(format!(
        "engram tables: {} ({})",
        path.display(),
        tables.join(", ")
    )))
}

/// A companion path a setting gave, and the setting.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Given<'a> {
    /// The flag or the variable, as the errors name it.
    pub(crate) by: &'static str,
    pub(crate) path: &'a Path,
}

/// The refusal of a setting `by` whose `path` is no file.
fn not_a_file(by: &str, path: &Path) -> LoadError {
    companion_err(path, format!("the {by} path is not a file"))
}

/// Whether two spellings name one file.
fn one_file(a: &Path, b: &Path) -> bool {
    a == b || matches!((a.canonicalize(), b.canonicalize()), (Ok(a), Ok(b)) if a == b)
}

/// The path `var` that the variable `env` holds, as a setting.
fn by_env(env: EnvPath, var: Option<&Path>) -> Option<Given<'_>> {
    var.map(|path| Given { by: env.name, path })
}

/// The one setting the flag and an architecture's variable are: either's path,
/// or the one file both name. Two files are refused with both named.
fn given<'a>(
    flag: Option<&'a Path>,
    var: Option<Given<'a>>,
) -> Result<Option<Given<'a>>, LoadError> {
    match (flag, var) {
        (Some(f), Some(v)) if !one_file(f, v.path) => Err(companion_err(
            f,
            format!(
                "{COMPANION_FLAG} names it, and {} names {}: one setting, two files",
                v.by,
                v.path.display()
            ),
        )),
        (Some(path), _) => Ok(Some(Given {
            by: COMPANION_FLAG,
            path,
        })),
        (None, var) => Ok(var),
    }
}

/// How a file lays out its Engram tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngramLayout {
    /// One tensor a site ([`EngramFacts::table`]), the site's rows from its
    /// row 0.
    PerSite,
    /// Every site's rows in one tensor ([`EngramFacts::concat_table`]), site
    /// after site in `layer_ids` order; a site starts at its first bucket's
    /// offset ([`EngramFacts::concat_offsets`]).
    Concatenated,
}

/// One Engram site's rows in the file: the tensor that holds them, the
/// tensor row the site's row 0 is, the site's row count, the rows' ggml type
/// id and their width (the tensor's `ne[0]`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SiteTable {
    /// The block the site is.
    pub layer: u64,
    pub tensor: String,
    pub base_row: u64,
    pub rows: u64,
    pub type_id: u32,
    pub width: u64,
}

/// A tensor's header as [`EngramTables::read`] looks it up: its dims
/// (`ne[0]` first) and its ggml type id.
pub type TableHeader = (Vec<u64>, u32);

/// Every Engram site's rows, by the file's layout: the one owner of where a
/// site's rows are, for the model's open and the Engram crate's header-only
/// one alike.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngramTables {
    pub layout: EngramLayout,
    /// In `layer_ids` order.
    pub sites: Vec<SiteTable>,
}

fn table_err(name: &str, detail: impl Into<String>) -> LoadError {
    LoadError::EngramTable {
        name: name.to_string(),
        detail: detail.into(),
    }
}

impl EngramLayout {
    /// The layout of a file whose header is `meta` and which holds tensor
    /// `name` when `has(name)`; `None` when the header lists no Engram site.
    /// The concatenated table beside a per-site one is refused by name. A
    /// file with neither is of the layout its architecture names a site's
    /// table in ([`EngramFacts::table`]): its tables may sit in a companion
    /// ([`attach_companion`]), and [`EngramTables::read`] names what is
    /// missing.
    pub fn of(
        meta: &[(String, Value)],
        arch: &str,
        facts: &EngramFacts,
        has: impl Fn(&str) -> bool,
    ) -> Result<Option<EngramLayout>, LoadError> {
        let Some(layers) = counts_opt(meta, arch, &facts.layer_ids).map_err(LoadError::from)?
        else {
            return Ok(None);
        };
        let per_site: Vec<String> = facts
            .table
            .iter()
            .flat_map(|table| layers.iter().map(|&l| table(l)))
            .filter(|n| has(n))
            .collect();
        match (has(facts.concat_table), per_site.is_empty()) {
            (true, false) => Err(table_err(
                facts.concat_table,
                format!(
                    "is in the file beside the per-site tables {per_site:?}: two layouts of one Engram"
                ),
            )),
            (false, _) if facts.table.is_some() => Ok(Some(EngramLayout::PerSite)),
            _ => Ok(Some(EngramLayout::Concatenated)),
        }
    }
}

impl EngramTables {
    /// Every site's rows in a file whose header is `meta` and whose tensor
    /// `name` has the header `find(name)`; `None` when the header lists no
    /// Engram site. Refused by name: a per-site table that is missing or not
    /// 2-D, and a concatenated table whose sites (each `Σ` its buckets'
    /// primes rows, at its first bucket's [`EngramFacts::concat_offsets`])
    /// do not follow one another from row 0 to its last row.
    pub fn read(
        meta: &[(String, Value)],
        arch: &str,
        facts: &EngramFacts,
        find: impl Fn(&str) -> Option<TableHeader>,
    ) -> Result<Option<EngramTables>, LoadError> {
        let Some(layout) = EngramLayout::of(meta, arch, facts, |n| find(n).is_some())? else {
            return Ok(None);
        };
        let layers = counts(meta, arch, &facts.layer_ids).map_err(LoadError::from)?;
        let two_d = |name: &str, (dims, ty): TableHeader| match dims[..] {
            [width, rows] => Ok((width, rows, ty)),
            _ => Err(table_err(
                name,
                format!("has dims {dims:?}, want [width, rows]"),
            )),
        };
        let sites = match (layout, facts.table) {
            (EngramLayout::PerSite, Some(table)) => layers
                .iter()
                .map(|&layer| {
                    let tensor = table(layer);
                    let header = find(&tensor).ok_or_else(|| {
                        table_err(
                            &tensor,
                            format!(
                                "is not in the file, nor is {}, and {} lists layer {layer}",
                                facts.concat_table,
                                full_key(arch, facts.layer_ids.name)
                            ),
                        )
                    })?;
                    let (width, rows, type_id) = two_d(&tensor, header)?;
                    Ok(SiteTable {
                        layer,
                        tensor,
                        base_row: 0,
                        rows,
                        type_id,
                        width,
                    })
                })
                .collect::<Result<Vec<_>, LoadError>>()?,
            _ => concatenated(meta, arch, facts, &layers, &find, two_d)?,
        };
        Ok(Some(EngramTables { layout, sites }))
    }

    /// The site of block `layer`, if the header lists it.
    #[must_use]
    pub fn site(&self, layer: u64) -> Option<&SiteTable> {
        self.sites.iter().find(|s| s.layer == layer)
    }
}

/// The sites of [`EngramLayout::Concatenated`]: site `e`'s rows are the sum
/// of its buckets' primes and start at its first bucket's absolute offset,
/// which must be where the sites before it end; the last ends at the
/// table's last row.
fn concatenated(
    meta: &[(String, Value)],
    arch: &str,
    facts: &EngramFacts,
    layers: &[u64],
    find: &impl Fn(&str) -> Option<TableHeader>,
    two_d: impl Fn(&str, TableHeader) -> Result<(u64, u64, u32), LoadError>,
) -> Result<Vec<SiteTable>, LoadError> {
    let name = facts.concat_table;
    let header = find(name).ok_or_else(|| table_err(name, "is not in the file"))?;
    let (width, total, type_id) = two_d(name, header)?;
    let fact = |e: FactError| LoadError::from(e);
    let primes = counts(meta, arch, &facts.primes.kv).map_err(fact)?;
    let offsets = counts(meta, arch, &facts.concat_offsets).map_err(fact)?;
    let (primes_key, offsets_key) = (
        full_key(arch, facts.primes.kv.name),
        full_key(arch, facts.concat_offsets.name),
    );
    let sites = layers.len();
    if primes.is_empty() || !primes.len().is_multiple_of(sites) || offsets.len() != primes.len() {
        return Err(table_err(
            name,
            format!(
                "{primes_key} holds {} buckets and {offsets_key} {}: not the same whole number for each of {sites} sites",
                primes.len(),
                offsets.len()
            ),
        ));
    }
    let n_cols = primes.len() / sites;
    let mut next = 0u64;
    let mut out = Vec::with_capacity(sites);
    for (e, &layer) in layers.iter().enumerate() {
        let chunk = &primes[e * n_cols..(e + 1) * n_cols];
        let rows = chunk
            .iter()
            .try_fold(0u64, |a, &p| a.checked_add(p))
            .ok_or_else(|| table_err(name, format!("site {e}'s buckets pass a u64 of rows")))?;
        let base_row = offsets[e * n_cols];
        if base_row != next {
            return Err(table_err(
                name,
                format!(
                    "{offsets_key} starts site {e} (layer {layer}) at row {base_row}; the sites before it end at row {next}"
                ),
            ));
        }
        next = base_row
            .checked_add(rows)
            .ok_or_else(|| table_err(name, format!("site {e} ends past a u64 row")))?;
        out.push(SiteTable {
            layer,
            tensor: name.to_string(),
            base_row,
            rows,
            type_id,
            width,
        });
    }
    if next != total {
        return Err(table_err(
            name,
            format!("has {total} rows; the sites' buckets ({primes_key}) cover {next}"),
        ));
    }
    Ok(out)
}

fn companion_err(path: &Path, detail: impl Into<String>) -> LoadError {
    LoadError::Companion {
        path: path.display().to_string(),
        detail: detail.into(),
    }
}

/// `first`'s directory, as a path that can be read.
pub(crate) fn dir_of(first: &Path) -> &Path {
    first
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

/// Where the companion named `name` sits: beside `first`, then in the
/// sibling directory named by `name`'s stem. Each is returned in lookup
/// order; `name` must be a bare file name.
fn companion_candidates(
    facts: &EngramFacts,
    first: &Path,
    name: &str,
) -> Result<[PathBuf; 2], LoadError> {
    let bare = Path::new(name);
    let stem = bare.file_stem().and_then(|s| s.to_str());
    if bare.components().count() != 1 || stem.is_none() || name.contains(['/', '\\']) {
        return Err(companion_err(
            first,
            format!("{} {name:?} is not a bare file name", facts.file.name),
        ));
    }
    let dir = first.parent().unwrap_or_else(|| Path::new("."));
    let sibling = dir.join("..").join(stem.unwrap_or_default());
    Ok([dir.join(name), sibling.join(name)])
}

/// Whether a file that calls itself `file` may hold a part of the model whose
/// basename is `model`: its name starts with the model's words, in any case and
/// with any separator between them.
fn starts_with_model(file: &str, model: &str) -> bool {
    let mut theirs = words_of(file);
    words_of(model).all(|w| theirs.next().is_some_and(|t| t.eq_ignore_ascii_case(w)))
}

/// A name's words: its runs of letters, digits and points.
fn words_of(name: &str) -> impl Iterator<Item = &str> {
    name.split(|c: char| !(c.is_alphanumeric() || c == '.'))
        .filter(|w| !w.is_empty())
}

/// The checkpoint dates, the words of four digits (`1214`), that the names in
/// `meta` state: `general.name`, `general.basename` and `general.version`. A
/// converter that parses a repository's name moves the date out of the
/// basename into the version, so no one key is where it stands.
fn dates_of(meta: &[(String, Value)]) -> Vec<&str> {
    [GENERAL_NAME, GENERAL_BASENAME, GENERAL_VERSION]
        .iter()
        .filter_map(|key| text_of(meta, key))
        .flat_map(words_of)
        .filter(|w| w.len() == 4 && w.bytes().all(|b| b.is_ascii_digit()))
        .collect()
}

/// The tensor count the GGUF file at `path` states in its first 16 bytes;
/// `None` for a file that is no GGUF.
pub(crate) fn stated_tensors(path: &Path) -> std::io::Result<Option<u64>> {
    let mut head = [0u8; 16];
    match std::fs::File::open(path)?.read_exact(&mut head) {
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        read => read?,
    }
    let [m0, m1, m2, m3, _, _, _, _, count @ ..] = head;
    Ok(([m0, m1, m2, m3] == *b"GGUF").then(|| u64::from_le_bytes(count)))
}

/// The model's Engram facts the companion is checked against.
struct Sites {
    layers: Vec<u64>,
    key_length: u64,
    rows: Option<Vec<u64>>,
    /// The rows each site's hash reaches, the sum of its bucket sizes; `None`
    /// for a header that does not state them.
    reach: Option<Vec<u64>>,
    source: Option<String>,
}

impl Sites {
    fn read(
        meta: &[(String, Value)],
        arch: &str,
        facts: &EngramFacts,
    ) -> Result<Option<Sites>, LoadError> {
        let Some(layers) = counts_opt(meta, arch, &facts.layer_ids).map_err(LoadError::from)?
        else {
            return Ok(None);
        };
        let primes = counts_opt(meta, arch, &facts.primes.kv).map_err(LoadError::from)?;
        let reach = primes.and_then(|p| {
            let cols = p.len().checked_div(layers.len()).filter(|&c| c > 0)?;
            (cols * layers.len() == p.len())
                .then(|| p.chunks(cols).map(|site| site.iter().sum()).collect())
        });
        Ok(Some(Sites {
            reach,
            key_length: count(meta, arch, &facts.key_length).map_err(LoadError::from)?,
            rows: counts_opt(meta, arch, &facts.rows).map_err(LoadError::from)?,
            source: text_opt(meta, arch, &facts.source).map_err(LoadError::from)?,
            layers,
        }))
    }
}

/// A model split that lacks Engram tables, and what the file that holds them
/// must be.
struct Wanted<'a> {
    facts: &'a EngramFacts,
    arch: &'a str,
    /// The model's keys.
    meta: &'a [(String, Value)],
    /// The model's first shard.
    first: &'a Path,
    sites: Sites,
    /// The sites whose rows the split lacks, never empty.
    missing: Vec<u64>,
}

impl Wanted<'_> {
    /// The companion at `path`, checked.
    fn open(&self, path: PathBuf) -> Result<(PathBuf, Gguf), LoadError> {
        let g = crate::open_shard(&path)?;
        self.check(&path, &g)?;
        Ok((path, g))
    }

    /// The file that holds the tables: the one a setting gave, else the one the
    /// header names, else the one beside the model.
    fn find(&self, given: Option<Given<'_>>) -> Result<(PathBuf, Gguf), LoadError> {
        if let Some(Given { by, path }) = given {
            if path.is_file() {
                return self.open(path.to_path_buf());
            }
            return Err(not_a_file(by, path));
        }
        let name = text_opt(self.meta, self.arch, &self.facts.file).map_err(LoadError::from)?;
        match name {
            Some(name) => self.named(&name),
            None => self.beside(),
        }
    }

    /// The companion the header names `name`: the first of
    /// [`companion_candidates`] that exists; none present is an error naming
    /// every path looked at.
    fn named(&self, name: &str) -> Result<(PathBuf, Gguf), LoadError> {
        let [beside, sibling] = companion_candidates(self.facts, self.first, name)?;
        for p in [&beside, &sibling] {
            if p.is_file() {
                return self.open(p.clone());
            }
        }
        Err(companion_err(
            self.first,
            format!(
                "the model split lacks Engram tables; {} names {name:?}, found neither at {} nor at {}: \
                 {}give its path with {}",
                full_key(self.arch, self.facts.file.name),
                beside.display(),
                sibling.display(),
                self.download()
                    .map_or_else(String::new, |d| format!("{d}, or ")),
                self.settings()
            ),
        ))
    }

    /// Where the model's publisher keeps the file, for a refusal: `None` for a
    /// model of no [`Published`] row.
    fn download(&self) -> Option<String> {
        let basename = text_of(self.meta, GENERAL_BASENAME)?;
        let published = self.facts.companion.published.iter();
        published
            .filter(|p| p.basename == basename)
            .map(|p| format!("download {} from {}", p.file, p.url))
            .next()
    }

    /// The settings that name a companion, for a refusal.
    fn settings(&self) -> String {
        let env = self.facts.companion.env;
        let env = env.map_or_else(String::new, |e| format!("{}=FILE, or ", e.name));
        format!("{env}bloomery-serve's {COMPANION_FLAG} FILE")
    }

    /// The one GGUF file in the first shard's directory that holds the tables
    /// and fits the model. Only a file of no more tensors than the model has
    /// sites can be one, so of every other file 16 bytes are read. Two that
    /// fit, and none, are refused by name: the first with both, the second with
    /// the settings, what to download, and each file that holds an Engram
    /// table and does not fit, with why.
    fn beside(&self) -> Result<(PathBuf, Gguf), LoadError> {
        let dir = dir_of(self.first);
        let mut paths = std::fs::read_dir(dir)?
            .map(|e| e.map(|e| e.path()))
            .collect::<std::io::Result<Vec<_>>>()?;
        paths.retain(|p| p.extension().is_some_and(|x| x == "gguf") && p.is_file());
        paths.sort();
        let most = self.sites.layers.len() as u64;
        let (mut fit, mut refused) = (Vec::new(), Vec::new());
        for path in paths {
            match stated_tensors(&path) {
                Ok(Some(n)) if (1..=most).contains(&n) => {}
                Ok(_) => continue,
                Err(e) => {
                    refused.push(companion_err(&path, e.to_string()));
                    continue;
                }
            }
            match crate::open_shard(&path) {
                Ok(g) if !self.holds_a_table(&g) => {}
                Ok(g) => match self.check(&path, &g) {
                    Ok(()) => fit.push((path, g)),
                    Err(e) => refused.push(e),
                },
                Err(e) => refused.push(e),
            }
        }
        if fit.len() > 1 {
            let names: Vec<_> = fit.iter().map(|(p, _)| p.display().to_string()).collect();
            return Err(companion_err(
                self.first,
                format!(
                    "the model split lacks Engram tables, and {} files beside it hold them ({}): name \
                     one with {}",
                    names.len(),
                    names.join(", "),
                    self.settings()
                ),
            ));
        }
        fit.pop().ok_or_else(|| self.none_beside(dir, &refused))
    }

    /// Whether `g` holds a table of the model in either layout.
    fn holds_a_table(&self, g: &Gguf) -> bool {
        g.find(self.facts.concat_table).is_some()
            || (self.facts.table).is_some_and(|table| {
                let mut layers = self.sites.layers.iter();
                layers.any(|&l| g.find(&table(l)).is_some())
            })
    }

    /// The refusal of a model no file in `dir` holds the tables of; `refused`
    /// are the files that came near.
    fn none_beside(&self, dir: &Path, refused: &[LoadError]) -> LoadError {
        let download = self.download().unwrap_or_else(|| {
            let first = self.missing.first().copied().unwrap_or(0);
            let a_site = (self.facts.table).map_or_else(String::new, |table| {
                format!(", or of one {} a layer", table(first))
            });
            format!(
                "get the file its publisher keeps them in (a GGUF of {} alone{a_site})",
                self.facts.concat_table
            )
        });
        let near: String = refused.iter().map(|e| format!("; {e}")).collect();
        companion_err(
            self.first,
            format!(
                "the model split lacks the Engram tables of layers {:?}, and no file in {} holds \
                 them: {download}, and put it there or give its path with {}{near}",
                self.missing,
                dir.display(),
                self.settings()
            ),
        )
    }

    /// The companion `g` (at `path`) holds the tables the model lacks, of the
    /// model's own export, in the shape the model's header states.
    fn check(&self, path: &Path, g: &Gguf) -> Result<(), LoadError> {
        let theirs = text_opt(g.keys(), self.arch, &self.facts.source).map_err(LoadError::from)?;
        if let (Some(ours), Some(theirs)) = (&self.sites.source, &theirs)
            && ours != theirs
        {
            return Err(companion_err(
                path,
                format!(
                    "{} is {theirs:?}, the model's is {ours:?}: the tables are another export's",
                    full_key(self.arch, self.facts.source.name)
                ),
            ));
        }
        let (ours, theirs) = (dates_of(self.meta), dates_of(g.keys()));
        if !ours.is_empty() && !theirs.is_empty() && !theirs.iter().any(|d| ours.contains(d)) {
            return Err(companion_err(
                path,
                format!(
                    "its names say checkpoint {}, the model's say {}: the tables are another \
                     checkpoint's",
                    theirs.join(", "),
                    ours.join(", ")
                ),
            ));
        }
        match self.facts.table {
            Some(table) if g.find(self.facts.concat_table).is_none() => {
                self.check_per_site(path, g, table)
            }
            _ => self.check_concatenated(path, g),
        }
    }

    /// `g` is the one table of every site's rows and nothing else, and the
    /// model's sites tile it ([`EngramTables::read`], the reader's own rule).
    ///
    /// Its split numbers are not read: a publisher numbers the file as one more
    /// shard of its own set, which says nothing of a model split another way.
    /// The hash constants of two checkpoints of one model are the same, so rows
    /// and widths cannot tell their tables apart; the names can.
    fn check_concatenated(&self, path: &Path, g: &Gguf) -> Result<(), LoadError> {
        let bad = |detail: String| companion_err(path, detail);
        let table = self.facts.concat_table;
        if g.find(table).is_none() {
            return Err(bad(format!(
                "lacks {table}, the rows of every Engram site, which the model split lacks too"
            )));
        }
        if let Some(a) = g.architecture()
            && a != self.facts.companion.arch
            && a != self.arch
        {
            return Err(bad(format!(
                "{GENERAL_ARCHITECTURE} is {a:?}, want {:?}, {:?} or none",
                self.facts.companion.arch, self.arch
            )));
        }
        if g.tensor_count() != 1 {
            return Err(bad(format!(
                "holds {} tensors beside {table}: the Engram file holds that table alone",
                g.tensor_count() - 1
            )));
        }
        if self.missing.len() != self.sites.layers.len() {
            return Err(bad(format!(
                "holds {table}, the rows of every site, and the model split holds the table of a \
                 site of its own (it lacks those of layers {:?} of {:?}): two layouts of one Engram",
                self.missing, self.sites.layers
            )));
        }
        let model = text_of(self.meta, GENERAL_BASENAME);
        if let (Some(model), Some(file)) = (model, text_of(g.keys(), GENERAL_NAME))
            && !starts_with_model(file, model)
        {
            return Err(bad(format!(
                "{GENERAL_NAME} is {file:?}, the model's {GENERAL_BASENAME} is {model:?}: the \
                 tables are another model's"
            )));
        }
        let find = |n: &str| g.find(n).map(|t| (t.dims.clone(), t.ty.as_u32()));
        let tables = EngramTables::read(self.meta, self.arch, self.facts, find)
            .map_err(|e| bad(e.to_string()))?;
        let width = tables.and_then(|t| t.sites.first().map(|s| s.width));
        if width != Some(self.sites.key_length) {
            return Err(bad(format!(
                "{table} has rows of {} values, {} says {}",
                width.unwrap_or(0),
                full_key(self.arch, self.facts.key_length.name),
                self.sites.key_length
            )));
        }
        Ok(())
    }

    /// `g` holds exactly the tables the model lacks, a tensor a site under the
    /// name `table` gives it.
    fn check_per_site(
        &self,
        path: &Path,
        g: &Gguf,
        table: fn(u64) -> String,
    ) -> Result<(), LoadError> {
        let bad = |detail: String| companion_err(path, detail);
        let (facts, sites) = (self.facts, &self.sites);
        let file_arch = facts.companion.arch;
        match g.architecture() {
            Some(a) if a == file_arch => {}
            other => {
                return Err(bad(format!(
                    "{GENERAL_ARCHITECTURE} is {:?}, want {file_arch:?}",
                    other.unwrap_or("<missing>")
                )));
            }
        }
        if g.value("split.count")
            .and_then(Value::as_unsigned)
            .is_some_and(|c| c != 1)
        {
            return Err(bad(
                "is one shard of a split set; the companion is one file".to_string(),
            ));
        }
        for t in g.iter_tensors() {
            let site = sites.layers.iter().position(|&l| table(l) == t.name);
            let Some(site) = site else {
                return Err(bad(format!(
                    "{} is not the table of an Engram layer of the model ({:?})",
                    t.name, sites.layers
                )));
            };
            let rows = match t.dims[..] {
                [width, rows] if width == sites.key_length => rows,
                _ => {
                    return Err(bad(format!(
                        "{} has dims {:?}, want [{}, rows]",
                        t.name, t.dims, sites.key_length
                    )));
                }
            };
            if let Some(want) = sites.rows.as_ref().map(|r| r.get(site))
                && want != Some(&rows)
            {
                return Err(bad(format!(
                    "{} has {rows} rows, {} says {want:?}",
                    t.name,
                    full_key(self.arch, facts.rows.name)
                )));
            }
        }
        for (t, reach) in g.iter_tensors().filter_map(|t| {
            let reach = sites.reach.as_ref()?;
            let site = (sites.layers.iter()).position(|&l| table(l) == t.name)?;
            Some((t, *reach.get(site)?))
        }) {
            let rows = t.dims.get(1).copied().unwrap_or(0);
            if rows < reach {
                return Err(bad(format!(
                    "{} has {rows} rows, and {} hashes into {reach}",
                    t.name,
                    full_key(self.arch, facts.primes.kv.name)
                )));
            }
        }
        for &l in &self.missing {
            let name = table(l);
            if g.find(&name).is_none() {
                return Err(bad(format!(
                    "lacks {name}, which the model split lacks too"
                )));
            }
        }
        Ok(())
    }
}

/// The text `meta` states under the bare key `key`.
fn text_of<'a>(meta: &'a [(String, Value)], key: &str) -> Option<&'a str> {
    meta.iter().find_map(|(k, v)| match v {
        Value::String(s) if k == key => Some(s.as_str()),
        _ => None,
    })
}

/// Attach the Engram companion to `split` when the model needs one: an
/// architecture with an Engram table ([`crate::arch::engram_facts`]) whose
/// header lists Engram sites, a model split that lacks a site's table, and the
/// file that holds it ([`Wanted::find`]). A split whose tables are all
/// present, or a header with no Engram sites, is left alone; a setting that
/// names a file for such a model is refused, because the file would be
/// ignored.
pub fn attach_companion(split: &mut Split) -> Result<(), LoadError> {
    let Some(arch) = split.architecture().map(str::to_string) else {
        return Ok(());
    };
    let Some(facts) = crate::arch::engram_facts(&arch) else {
        return Ok(());
    };
    let env = facts.companion.env;
    let var = env.and_then(|e| (e.path)());
    let var = env.and_then(|e| by_env(e, var.as_deref()));
    let given = given(NAMED.get().map(PathBuf::as_path), var)?;
    attach_companion_with(split, &arch, facts, given)
}

pub(crate) fn attach_companion_with(
    split: &mut Split,
    arch: &str,
    facts: &EngramFacts,
    given: Option<Given<'_>>,
) -> Result<(), LoadError> {
    let first = split
        .shard_path(0)
        .map(Path::to_path_buf)
        .unwrap_or_default();
    let sites = Sites::read(split.keys(), arch, facts)?;
    let layout = EngramLayout::of(split.keys(), arch, facts, |n| split.find(n).is_some())?;
    // A site's rows are in its own table, or in the one that holds every site's.
    let missing: Vec<u64> = match (&sites, layout) {
        (Some(s), Some(layout)) => {
            let own = facts.table.filter(|_| layout == EngramLayout::PerSite);
            let table = |l| own.map_or_else(|| facts.concat_table.to_string(), |t| t(l));
            let lacking = |&l: &u64| split.find(&table(l)).is_none();
            s.layers.iter().copied().filter(lacking).collect()
        }
        _ => Vec::new(),
    };
    let (Some(sites), false) = (sites, missing.is_empty()) else {
        return match given {
            Some(Given { by, path }) => Err(companion_err(
                path,
                format!(
                    "{by} names a file, and the model split {} holds every Engram table it needs",
                    first.display()
                ),
            )),
            None => Ok(()),
        };
    };
    let wanted = Wanted {
        facts,
        arch,
        meta: split.keys(),
        first: &first,
        sites,
        missing,
    };
    let (path, g) = wanted.find(given)?;
    split.attach_companion(g, path)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ENV: &str = "ENGRAM_FILE";

    #[test]
    fn the_flag_and_the_variable_are_one_setting() {
        let d = std::env::temp_dir().join(format!("engram-given-{}", std::process::id()));
        std::fs::create_dir_all(d.join("sub")).unwrap();
        let (a, b) = (d.join("a.gguf"), d.join("b.gguf"));
        std::fs::write(&a, b"a").unwrap();
        std::fs::write(&b, b"b").unwrap();
        let by = |flag: Option<&Path>, var: Option<&Path>| {
            given(flag, var.map(|path| Given { by: ENV, path }))
                .map(|g| g.map(|g| (g.by, g.path.to_path_buf())))
        };
        assert_eq!(by(None, None).unwrap(), None);
        assert_eq!(
            by(Some(&a), None).unwrap(),
            Some((COMPANION_FLAG, a.clone()))
        );
        assert_eq!(by(None, Some(&b)).unwrap(), Some((ENV, b.clone())));
        // One file, in the same words or in others.
        let round = d.join("sub").join("..").join("a.gguf");
        for var in [&a, &round] {
            assert_eq!(
                by(Some(&a), Some(var)).unwrap(),
                Some((COMPANION_FLAG, a.clone()))
            );
        }
        // Two files, there or not.
        for var in [b, d.join("none.gguf")] {
            let e = by(Some(&a), Some(&var)).unwrap_err().to_string();
            for want in [COMPANION_FLAG, ENV, "a.gguf", &var.display().to_string()] {
                assert!(e.contains(want), "{want}: {e}");
            }
        }
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// The process's one setting: this test alone gives it, and no test opens a V4.1 split
    /// through [`Split::open`] in this crate.
    #[test]
    fn the_flag_names_one_file_a_process() {
        let d = std::env::temp_dir().join(format!("engram-flag-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let (a, b) = (&d.join("a.gguf"), &d.join("b.gguf"));
        // A path that is no file is refused where it is given, and is not the process's.
        let e = name_companion(a).unwrap_err().to_string();
        assert!(e.contains("is not a file") && e.contains("a.gguf"), "{e}");
        for p in [a, b] {
            std::fs::write(p, b"GGUF").unwrap();
        }
        name_companion(a).unwrap();
        name_companion(a).unwrap();
        let e = name_companion(b).unwrap_err().to_string();
        std::fs::remove_dir_all(&d).unwrap();
        assert!(e.contains("a.gguf") && e.contains("b.gguf"), "{e}");
        assert!(e.contains(COMPANION_FLAG), "{e}");
    }

    #[test]
    fn a_flag_a_model_did_not_use_is_refused_by_name() {
        let d = std::env::temp_dir().join(format!("engram-unused-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join("m.gguf");
        let arch = Value::String("deepseek4".to_string());
        crate::write::write_file(&p, &[(GENERAL_ARCHITECTURE.to_string(), arch)], &[]);
        let split = Split::open_model(&p).unwrap();
        assert_eq!(line_of(None, &split).unwrap(), None);
        let e = line_of(Some(Path::new("tables.gguf")), &split);
        let e = e.unwrap_err().to_string();
        for want in [COMPANION_FLAG, "tables.gguf", "deepseek4"] {
            assert!(e.contains(want), "{want}: {e}");
        }
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_model_is_named_by_the_first_words_of_its_companion() {
        let model = "DeepSeek-V4.1-Flash-1214";
        for file in [
            "DeepSeek-V4.1-Flash-1214 Engram tables",
            "deepseek v4.1 flash 1214",
        ] {
            assert!(starts_with_model(file, model), "{file}");
        }
        for file in [
            "DeepSeek-V4.1-Flash-1017 Engram tables",
            "DeepSeek-V4.1-Flash",
            "Engram tables of DeepSeek-V4.1-Flash-1214",
            "DeepSeek-V4.1-Flash-12145",
            "",
        ] {
            assert!(!starts_with_model(file, model), "{file}");
        }
    }
}
