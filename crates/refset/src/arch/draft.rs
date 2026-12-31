//! The draft file a family keeps beside its target (an MTP head, or a block
//! draft): the one table of such files ([`beside_drafts`]) and the rules that
//! pick the file a run opens ([`BesideDraft::pick`], [`BesideDraft::pick_for`]),
//! the row's lever first.
//!
//! A family whose draft is a file of its own, not a part of the target (GLM's
//! NextN block is inside the target's file, so it has no row), is one
//! [`BesideDraft`] row keyed by the architecture its target files declare. The
//! row says how the draft's file is found ([`DraftFile`]): one file for every
//! target of the architecture, or one per checkpoint the target can be made
//! from (MiMo's MTP head is trained against its own checkpoint's hidden state,
//! so MOPD and RL each have theirs). The `--hf` resolve fetches the row's
//! files ([`BesideDraft::candidates`]) beside the set's first shard, where the
//! engine's draft rule ([`BesideDraft::pick`]) opens it from. A family adds its
//! row here, by data:
//!
//! 1. a `pub static` [`BesideDraft`] with the draft's file ([`DraftFile`]; the
//!    file name of a path is what the repo's file is looked up by and what
//!    lands beside the target), and
//! 2. its entry in [`BESIDE_DRAFTS`].
//!
//! The usability rule (whether a fetched set can run the draft) is not data:
//! it reads the family's plan, which sits above this crate, so it lives in the
//! model crate (`model::arch::draft::draft_usable`, a table by architecture),
//! which refuses a row it has no rule for by name; the fetch (`gpu-gates`'
//! `model_file`) fetches no draft for it.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use super::ling33;
use super::mimo2;
use super::mistral5;
use super::qwen4exp;

/// The lever the MTP rows name their draft file by.
pub const MTP_LEVER: &str = "BLOOMERY_MTP_DRAFT";

/// Where the draft file a run opens came from ([`BesideDraft::pick`]); the
/// lever named is the row's ([`BesideDraft::lever`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftFrom {
    /// The row's lever.
    Lever(&'static str),
    /// The file of the row's draft name in the target's directory, or in the
    /// directory the target's symlinks resolve to.
    Beside,
    /// The target checkpoint folder's own MTP tensors.
    Folder,
    /// The row's path itself: the row's lever unset and no file of its name
    /// beside the target.
    Family(&'static str),
}

impl DraftFrom {
    /// Where the file came from, as an error about opening it says.
    #[must_use]
    pub fn describe(self) -> String {
        match self {
            DraftFrom::Lever(lever) => lever.to_owned(),
            DraftFrom::Beside => "the shared draft's name beside the target".to_owned(),
            DraftFrom::Folder => "the target checkpoint folder".to_owned(),
            DraftFrom::Family(lever) => format!(
                "the family's path: {lever} is unset and no file of the shared draft's name is \
                 beside the target"
            ),
        }
    }
}

impl DraftFrom {
    /// The file was found by the pick, not named: beside the target, or the family's own path.
    /// Such a file is a guess about the target (the shared draft of one model sits in a directory
    /// of another's files), so an unset draft that does not read it is off, never a refusal; the
    /// row's lever ([`DraftFrom::Lever`]) is the user's word and a checkpoint folder
    /// ([`DraftFrom::Folder`]) the target's own, and a refusal of either ends the start.
    #[must_use]
    pub fn is_found(self) -> bool {
        matches!(self, DraftFrom::Beside | DraftFrom::Family(_))
    }
}

/// One family's beside-file draft.
#[derive(Debug)]
pub struct BesideDraft {
    /// The `general.architecture` its target files declare.
    pub arch: &'static str,
    /// How the draft's file is found for a target.
    pub file: DraftFile,
    /// The lever that names the draft's file instead ([`MTP_LEVER`] for the
    /// MTP rows), as [`DraftFrom`] names it.
    pub lever: &'static str,
}

/// How a family's draft file is found for a target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftFile {
    /// One file serves every target of the architecture. Its path is the
    /// family's, and also the file's identity: the file name of the path is
    /// the name the draft goes by in a repo and beside a target.
    Fixed(&'static str),
    /// One file per checkpoint the target can be made from. The target's
    /// `general.name` picks the entry; the entries' checkpoints are distinct.
    ByCheckpoint(&'static [CheckpointFile]),
}

/// The draft file of one checkpoint ([`DraftFile::ByCheckpoint`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CheckpointFile {
    /// The checkpoint's `general.name`, in the target's header and in the
    /// draft's.
    pub checkpoint: &'static str,
    /// The family's path of this checkpoint's draft, and its identity as a
    /// [`DraftFile::Fixed`] path is.
    pub path: &'static str,
}

/// A file a row's draft goes by: the path, and the checkpoint it follows
/// (`None`: the file serves every checkpoint).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Candidate {
    pub checkpoint: Option<&'static str>,
    pub path: &'static str,
}

impl Candidate {
    /// The file name the draft goes by, in a repo's listing and beside a
    /// target.
    ///
    /// # Panics
    /// When [`Candidate::path`] names no file: a row is a constant, and the
    /// table's test holds every row to one.
    #[must_use]
    pub fn name(&self) -> &'static str {
        Path::new(self.path)
            .file_name()
            .and_then(OsStr::to_str)
            .unwrap_or_else(|| panic!("the draft path {:?} names no file", self.path))
    }
}

/// A target made from a checkpoint the row has no draft file for.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
#[error(
    "no {arch} draft file is made from checkpoint {checkpoint:?}: the table knows {}",
    .known.join(", ")
)]
pub struct UnknownCheckpoint {
    pub arch: &'static str,
    pub checkpoint: String,
    pub known: Vec<&'static str>,
}

impl BesideDraft {
    /// Every file the draft goes by, in preference order: the one file of a
    /// [`DraftFile::Fixed`] row, or each checkpoint's of a
    /// [`DraftFile::ByCheckpoint`] one.
    #[must_use]
    pub fn candidates(&self) -> Vec<Candidate> {
        match self.file {
            DraftFile::Fixed(path) => vec![Candidate {
                checkpoint: None,
                path,
            }],
            DraftFile::ByCheckpoint(files) => files
                .iter()
                .map(|f| Candidate {
                    checkpoint: Some(f.checkpoint),
                    path: f.path,
                })
                .collect(),
        }
    }

    /// The MTP draft file a run of `target` opens, for a row whose file does
    /// not depend on the checkpoint ([`DraftFile::Fixed`]), the first of:
    ///
    /// 1. `set`, when given (the lever, which its reading has proven a file);
    /// 2. the file of the path's name in `target`'s directory, as the path
    ///    spells it;
    /// 3. the file of that name in the directory of `target` with its
    ///    symlinks resolved, when that directory is another one: a shard
    ///    reached through a symlink, or one a user linked by hand, keeps its
    ///    draft beside the real file, not beside the link;
    /// 4. the path.
    ///
    /// The family's identity stays the path whichever the run opens: a set is
    /// checked against that path, never against this one.
    ///
    /// # Panics
    /// On a [`DraftFile::ByCheckpoint`] row, which has no one path: the
    /// caller names the target's checkpoint ([`BesideDraft::pick_for`]).
    #[must_use]
    pub fn pick(&self, set: Option<&Path>, target: &Path) -> (PathBuf, DraftFrom) {
        match self.file {
            DraftFile::Fixed(path) => pick_path(path, self.lever, set, target),
            DraftFile::ByCheckpoint(_) => panic!(
                "the {} draft file follows the target's checkpoint: pick_for names it",
                self.arch
            ),
        }
    }

    /// [`BesideDraft::pick`] for a target made from `checkpoint` (its
    /// `general.name`): the file of that checkpoint's entry, never another
    /// checkpoint's file lying beside the target. A [`DraftFile::Fixed`] row
    /// serves every checkpoint, so the pick is its own. A checkpoint the row
    /// has no entry for is refused by name, with the ones it has.
    pub fn pick_for(
        &self,
        checkpoint: &str,
        set: Option<&Path>,
        target: &Path,
    ) -> Result<(PathBuf, DraftFrom), UnknownCheckpoint> {
        match self.file {
            DraftFile::Fixed(path) => Ok(pick_path(path, self.lever, set, target)),
            DraftFile::ByCheckpoint(files) => files
                .iter()
                .find(|f| f.checkpoint == checkpoint)
                .map(|f| pick_path(f.path, self.lever, set, target))
                .ok_or_else(|| UnknownCheckpoint {
                    arch: self.arch,
                    checkpoint: checkpoint.to_string(),
                    known: files.iter().map(|f| f.checkpoint).collect(),
                }),
        }
    }

    /// Every path [`BesideDraft::pick`] checks when the lever is unset, in
    /// that order, whether or not a file is there: the draft's name in the
    /// target's directory, that name in the resolved directory when it is a
    /// different one, then the [`DraftFile::Fixed`] path when it is not
    /// already one of those. The `load draft=off` line names this list, so a
    /// missing sidecar says where the run looked, once per path.
    ///
    /// # Panics
    /// On a [`DraftFile::ByCheckpoint`] row, which has no one path: the
    /// caller names the target's checkpoint ([`BesideDraft::pick_for`]).
    #[must_use]
    pub fn places(&self, target: &Path) -> Vec<PathBuf> {
        let path = match self.file {
            DraftFile::Fixed(path) => path,
            DraftFile::ByCheckpoint(_) => panic!(
                "the {} draft file follows the target's checkpoint: pick_for names it",
                self.arch
            ),
        };
        let mut out: Vec<_> = beside_paths(path, target).collect();
        let family = PathBuf::from(path);
        if !out.contains(&family) {
            out.push(family);
        }
        out
    }
}

/// How a draft that ships as a checkpoint folder is known on a disk: the folder's own name, or the
/// file of the released checkpoint that holds the draft, which may lie in that checkpoint's folder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BesideFolder {
    /// The end of the name of a folder that holds the draft alone.
    pub end: &'static str,
    /// The released checkpoint's file with the draft's tensors.
    pub file: &'static str,
}

impl BesideFolder {
    /// The folders around `target` that go by the draft, in the order a run tries them: the
    /// target's own directory when it holds the file, then the folders of the draft's name in that
    /// directory and beside it, then the folders beside it that hold the file. Each directory of
    /// [`sibling_dirs`] is searched so, and a folder counts when it holds a `config.json`; whether
    /// its draft is the target's is the opener's to say.
    #[must_use]
    pub fn places(&self, target: &Path) -> Vec<PathBuf> {
        let folders = |dir: &Path| -> Vec<PathBuf> {
            let mut all: Vec<PathBuf> = std::fs::read_dir(dir)
                .into_iter()
                .flatten()
                .filter_map(|e| Some(e.ok()?.path()))
                .filter(|p| p.join("config.json").is_file())
                .collect();
            all.sort();
            all
        };
        let named = |p: &PathBuf| {
            p.file_name()
                .and_then(OsStr::to_str)
                .is_some_and(|n| n.ends_with(self.end))
        };
        let mut out: Vec<PathBuf> = Vec::new();
        for dir in sibling_dirs(target) {
            let own = dir.join("config.json").is_file() && dir.join(self.file).is_file();
            // The directory above, as the path spells it and with its symlinks resolved.
            let real = dir.canonicalize().ok();
            let above = [dir.parent(), real.as_deref().and_then(Path::parent)];
            let beside: Vec<PathBuf> = above
                .into_iter()
                .flatten()
                .filter(|p| !p.as_os_str().is_empty())
                .flat_map(folders)
                .collect();
            let inside = folders(&dir);
            let found = own
                .then(|| dir.clone())
                .into_iter()
                .chain(
                    inside
                        .into_iter()
                        .chain(beside.iter().cloned())
                        .filter(named),
                )
                .chain(
                    beside
                        .iter()
                        .filter(|p| p.join(self.file).is_file())
                        .cloned(),
                );
            for p in found {
                let same = |q: &PathBuf| p.canonicalize().ok() == q.canonicalize().ok();
                if !out.iter().any(same) {
                    out.push(p);
                }
            }
        }
        out
    }
}

/// Beside paths in the pick's order: the draft's name in the target's
/// directory, then that name in the resolved directory when it differs.
/// [`BesideDraft::places`] and [`pick_path`] both walk this, so a search
/// change is one edit and the off line names the paths the pick checks.
fn beside_paths<'a>(path: &'static str, target: &'a Path) -> impl Iterator<Item = PathBuf> + 'a {
    let name = Path::new(path).file_name();
    let unresolved = target.parent();
    let first = unresolved.and_then(|dir| name.map(|n| dir.join(n)));
    let resolved = std::iter::once_with(move || {
        let resolved = target.canonicalize().ok()?;
        let same = unresolved.and_then(|dir| dir.join(".").canonicalize().ok());
        resolved
            .parent()
            .filter(|dir| Some(*dir) != same.as_deref())
            .and_then(|dir| name.map(|n| dir.join(n)))
    })
    .flatten();
    first.into_iter().chain(resolved)
}

/// Target GGUF facts needed to match a sibling draft by header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetFacts {
    pub arch: Option<String>,
    pub hidden: Option<u64>,
    pub vocab: Option<usize>,
}

impl TargetFacts {
    /// Extract [`TargetFacts`] from an already-opened target GGUF header.
    #[must_use]
    pub fn from_header(split: &gguf::Split) -> TargetFacts {
        let arch = split.architecture().map(str::to_owned);
        let hidden = arch.as_deref().and_then(|a| {
            split
                .value(&format!("{a}.embedding_length"))
                .and_then(|v| v.as_unsigned())
        });
        let vocab = gguf_vocab_len(split);
        TargetFacts {
            arch,
            hidden,
            vocab,
        }
    }
}

fn gguf_vocab_len(split: &gguf::Split) -> Option<usize> {
    match split.value("tokenizer.ggml.tokens") {
        Some(gguf::Value::Array(arr)) => Some(arr.len()),
        _ => None,
    }
}

fn target_facts(target: &Path) -> TargetFacts {
    gguf::Split::open(target).ok().map_or(
        TargetFacts {
            arch: None,
            hidden: None,
            vocab: None,
        },
        |s| TargetFacts::from_header(&s),
    )
}

fn is_dflash_gguf(split: &gguf::Split) -> bool {
    split.architecture() == Some("dflash")
        || split.keys().iter().any(|(k, _)| k.starts_with("dflash."))
}

fn matches_dflash_header(split: &gguf::Split, target: &TargetFacts) -> bool {
    if !is_dflash_gguf(split) {
        return false;
    }
    if let (Some(th), Some(dh)) = (
        target.hidden,
        split
            .value("dflash.embedding_length")
            .and_then(|v| v.as_u64()),
    ) && th != dh
    {
        return false;
    }
    if let (Some(tv), Some(dv)) = (target.vocab, gguf_vocab_len(split))
        && tv != dv
    {
        return false;
    }
    true
}

/// Whether `split` is a standalone MTP GGUF sidecar compatible with `target`.
///
/// Requires `nextn.eh_proj` without trunk `blk.0.attn_`/`blk.0.ssm_` tensors. When `target`
/// states an architecture or hidden width, the candidate must state matching values (rejecting
/// non-first split shards lacking `general.architecture` or `{arch}.embedding_length`). When
/// both carry `tokenizer.ggml.tokens`, their lengths must match (stripped MTP sidecars without
/// a tokenizer array remain eligible).
#[must_use]
pub fn matches_mtp_header(split: &gguf::Split, target: &TargetFacts) -> bool {
    let arch = split.architecture();
    if is_dflash_gguf(split) || arch == Some("clip") {
        return false;
    }
    let has_eh = split
        .iter_tensors()
        .any(|(_, t)| t.name.contains("nextn.eh_proj"));
    let has_blk0 = split
        .iter_tensors()
        .any(|(_, t)| t.name.starts_with("blk.0.attn_") || t.name.starts_with("blk.0.ssm_"));
    if !has_eh || has_blk0 {
        return false;
    }
    if let Some(ta) = target.arch.as_deref()
        && arch != Some(ta)
    {
        return false;
    }
    if let Some(th) = target.hidden {
        let Some(da) = arch else {
            return false;
        };
        let Some(dh) = split
            .value(&format!("{da}.embedding_length"))
            .and_then(|v| v.as_unsigned())
        else {
            return false;
        };
        if th != dh {
            return false;
        }
    }
    if let (Some(tv), Some(dv)) = (target.vocab, gguf_vocab_len(split))
        && tv != dv
    {
        return false;
    }
    true
}

/// Parent directory of `target` (normalized to `.` when relative with no slash), followed by the
/// canonicalized parent when `target` is a symlink pointing elsewhere.
#[must_use]
pub fn sibling_dirs(target: &Path) -> Vec<PathBuf> {
    let normalize = |p: &Path| {
        if p.as_os_str().is_empty() {
            PathBuf::from(".")
        } else {
            p.to_path_buf()
        }
    };
    let unresolved = target.parent().map(normalize);
    let resolved = target
        .canonicalize()
        .ok()
        .and_then(|p| p.parent().map(normalize))
        .filter(|dir| {
            unresolved
                .as_ref()
                .and_then(|u| u.join(".").canonicalize().ok())
                .as_deref()
                != Some(dir.as_path())
        });
    unresolved.into_iter().chain(resolved).collect()
}

/// The sole match of `pred` in the first directory with any: `target` itself when `with_folder`,
/// then its sibling directories ([`sibling_dirs`]). Two or more matches in one directory stop the
/// scan (`None`), failing closed on ambiguity.
#[must_use]
pub fn sole_match_beside(
    target: &Path,
    with_folder: bool,
    pred: impl Fn(&Path) -> bool,
) -> Option<PathBuf> {
    let target_canon = target.canonicalize().ok();
    let canon = |d: &Path| d.canonicalize().unwrap_or_else(|_| d.to_path_buf());
    let mut dirs: Vec<PathBuf> = Vec::new();
    for dir in with_folder
        .then(|| target.to_path_buf())
        .into_iter()
        .chain(sibling_dirs(target))
    {
        if !dirs.iter().any(|d| canon(d) == canon(&dir)) {
            dirs.push(dir);
        }
    }
    for dir in dirs {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut found: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| target_canon.is_none() || p.canonicalize().ok() != target_canon)
            .filter(|p| pred(p))
            .collect();
        found.sort();
        match found.len() {
            0 => {}
            1 => return Some(found.remove(0)),
            _ => return None,
        }
    }
    None
}

/// Scan sibling directories of `target` for a GGUF draft file by inspecting
/// GGUF headers (never filename prefixes), returning the sole matching path.
fn header_scan_beside(target: &Path, want_dflash: bool) -> Option<PathBuf> {
    let facts = target_facts(target);
    sole_match_beside(target, false, |p| {
        if !p.is_file() {
            return false;
        }
        let Ok(split) = gguf::Split::open(p) else {
            return false;
        };
        if want_dflash {
            matches_dflash_header(&split, &facts)
        } else {
            matches_mtp_header(&split, &facts)
        }
    })
}

/// Whether `path` is a `clip` vision projector GGUF whose projector type
/// (`clip.projector_type`, falling back to `clip.vision.projector_type`, matching
/// `vision::arch::header::projector_value`) is in `projector_types` and whose
/// `clip.vision.projection_dim` matches `target_hidden`.
#[must_use]
pub fn matches_mmproj_header(path: &Path, projector_types: &[&str], target_hidden: u64) -> bool {
    let Ok(g) = gguf::Gguf::open(path) else {
        return false;
    };
    if g.architecture() != Some("clip") {
        return false;
    }
    let Some(proj_type) = g
        .value("clip.projector_type")
        .or_else(|| g.value("clip.vision.projector_type"))
        .and_then(|v| v.as_str())
    else {
        return false;
    };
    if !projector_types.contains(&proj_type) {
        return false;
    }
    let Some(proj_dim) = g
        .value("clip.vision.projection_dim")
        .and_then(|v| v.as_unsigned())
    else {
        return false;
    };
    proj_dim == target_hidden
}

/// Scan `target` itself (when `target` is a checkpoint folder) and its sibling directories
/// ([`sibling_dirs`]) for a sole unambiguous compatible `clip` vision projector GGUF matching any
/// entry in `projector_types` and `target_hidden`. Never trusts filenames and fails closed
/// (`None`) when zero or two+ matches exist in a directory.
#[must_use]
pub fn discover_mmproj_beside(
    target: &Path,
    target_hidden: u64,
    projector_types: &[&str],
) -> Option<PathBuf> {
    if projector_types.is_empty() {
        return None;
    }
    sole_match_beside(target, target.is_dir(), |p| {
        p.is_file() && matches_mmproj_header(p, projector_types, target_hidden)
    })
}

/// [`BesideDraft::pick`]'s rule over one path, `lever` the row's.
fn pick_path(
    path: &'static str,
    lever: &'static str,
    set: Option<&Path>,
    target: &Path,
) -> (PathBuf, DraftFrom) {
    if let Some(p) = set {
        return (p.to_path_buf(), DraftFrom::Lever(lever));
    }
    if let Some(p) = beside_paths(path, target).find(|p| p.is_file()) {
        return (p, DraftFrom::Beside);
    }
    let want_dflash = lever == DSPARK_LEVER;
    if let Some(p) = header_scan_beside(target, want_dflash) {
        return (p, DraftFrom::Beside);
    }
    (PathBuf::from(path), DraftFrom::Family(lever))
}

/// `BLOOMERY_DSPARK_MODEL`, the lever of the DSpark-kind draft files (V4.1's
/// sets, [`super::deepseek41::dspark_model`], and Raon-1's row,
/// [`super::raon1::DFLASH_BESIDE`]), as the environment holds it: `None` when
/// it is unset or empty. The crate's one reading of it.
#[must_use]
pub fn dspark_lever() -> Option<String> {
    std::env::var(DSPARK_LEVER).ok().filter(|p| !p.is_empty())
}

/// The lever the DSpark-kind draft rows name their file by.
pub const DSPARK_LEVER: &str = "BLOOMERY_DSPARK_MODEL";

/// The file a checkpoint folder holds its DSpark draft's weights in, beside `config.json`, which
/// states the draft.
pub const DSPARK_FOLDER_FILE: &str = "mtp.safetensors";

/// Why no one DSpark draft was found beside a target, or a draft's path was refused.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum DsparkBeside {
    /// Two files of the convention's name beside one target: which is its draft is not the
    /// engine's guess.
    #[error(
        "two DSpark drafts beside {}: {} and {}; set {DSPARK_LEVER} to the one to open",
        target.display(), first.display(), second.display()
    )]
    Two {
        target: PathBuf,
        first: PathBuf,
        second: PathBuf,
    },
    /// The directory the search lists could not be read.
    #[error("{}: {error}", dir.display())]
    Dir { dir: PathBuf, error: String },
    /// A draft's path in neither form ([`DsparkForm`]).
    #[error(
        "{}: not a DSpark draft's path (a checkpoint folder holding config.json and \
         {DSPARK_FOLDER_FILE}, that folder's {DSPARK_FOLDER_FILE}, or a .gguf file)",
        .0.display()
    )]
    Form(PathBuf),
}

/// The DSpark draft beside `target` in llama.cpp's convention: for a GGUF target, the one
/// `dspark-*.gguf` file in its directory, or, with none there, in the directory its symlinks
/// resolve to (the order [`BesideDraft::pick`] walks); for a checkpoint folder, its
/// [`DSPARK_FOLDER_FILE`]. `None` when there is no such file. Two such files beside one target and
/// a directory that cannot be listed are refused by name.
pub fn dspark_beside(target: &Path) -> Result<Option<PathBuf>, DsparkBeside> {
    if target.is_dir() {
        // Folder targets may bundle `mtp.*` tensors inside their own model shards
        // (e.g. EXAONE MoE), so only the dedicated sidecar file is picked automatically.
        // Callers passing an explicit `BLOOMERY_DSPARK_MODEL` still accept any `*.safetensors`
        // via `DsparkForm::of`.
        let file = target.join(DSPARK_FOLDER_FILE);
        return Ok(file.is_file().then_some(file));
    }
    let target_canon = target.canonicalize().ok();
    for dir in sibling_dirs(target) {
        let unread = |e: std::io::Error| DsparkBeside::Dir {
            dir: dir.clone(),
            error: e.to_string(),
        };
        let mut found = Vec::new();
        let mut header_found = Vec::new();
        for entry in std::fs::read_dir(&dir).map_err(unread)? {
            let name = entry.map_err(unread)?.file_name();
            let path = dir.join(&name);
            if !path.is_file() {
                continue;
            }
            if target_canon.is_some() && path.canonicalize().ok() == target_canon {
                continue;
            }
            let named = name
                .to_str()
                .is_some_and(|n| n.starts_with("dspark-") && n.ends_with(".gguf"));
            if named {
                found.push(path);
            } else if let Ok(split) = gguf::Split::open(&path)
                && is_dflash_gguf(&split)
            {
                header_found.push(path);
            }
        }
        let picked = if !found.is_empty() {
            &mut found
        } else {
            &mut header_found
        };
        picked.sort();
        match picked.as_slice() {
            [] => {}
            [one] => return Ok(Some(one.clone())),
            [first, second, ..] => {
                return Err(DsparkBeside::Two {
                    target: target.to_path_buf(),
                    first: first.clone(),
                    second: second.clone(),
                });
            }
        }
    }
    Ok(None)
}

/// The DFlash draft beside the GGUF `target` that a start with no draft word may serve: the one file
/// of [`dspark_beside`], held to the model whose header `model` is. `Err` says why a file lying there
/// is not served, for the start's line; the start itself goes on without a draft.
pub fn dflash_beside_unset(target: &Path, model: &gguf::Split) -> Result<Option<PathBuf>, String> {
    let Some(path) = dspark_beside(target).map_err(|e| e.to_string())? else {
        return Ok(None);
    };
    let draft = gguf::Split::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    match dflash_misfit(&draft, model) {
        None => Ok(Some(path)),
        Some(why) => Err(format!("{}: {why}", path.display())),
    }
}

/// Why the DFlash draft `draft` was not made for `model`, by the two headers: its width, its
/// vocabulary, or a tapped layer the model has not got. A count either header leaves out is not held.
fn dflash_misfit(draft: &gguf::Split, model: &gguf::Split) -> Option<String> {
    if !is_dflash_gguf(draft) {
        return Some(format!(
            "a {} file, not a DFlash draft",
            draft.architecture().unwrap_or("nameless")
        ));
    }
    let of = TargetFacts::from_header(model);
    let of_draft = |key: &str| {
        draft
            .value(&format!("dflash.{key}"))
            .and_then(gguf::Value::as_unsigned)
    };
    let width = of_draft("target_hidden_size").or_else(|| of_draft("embedding_length"));
    if let (Some(d), Some(m)) = (width, of.hidden)
        && d != m
    {
        return Some(format!("reads rows of {d} values, the model's have {m}"));
    }
    if let (Some(d), Some(m)) = (gguf_vocab_len(draft), of.vocab)
        && d != m
    {
        return Some(format!("scores {d} tokens, the model {m}"));
    }
    let taps = match draft.value("dflash.target_layers") {
        Some(gguf::Value::Array(taps)) => taps.iter().filter_map(gguf::Value::as_unsigned).max(),
        _ => None,
    };
    if let (Some(d), Some(m)) = (taps, model.arch_get_u64("block_count"))
        && d > m
    {
        return Some(format!("reads layer {d}'s rows, the model has {m} layers"));
    }
    None
}

/// The DSpark draft a run of `target` opens: `set` when given (the lever, [`dspark_lever`]), else
/// [`dspark_beside`]'s, with where it came from ([`DraftFrom::Lever`], [`DraftFrom::Beside`] for a
/// GGUF target's, [`DraftFrom::Folder`] for a checkpoint folder's own). `None`: neither.
pub fn dspark_pick(
    set: Option<&Path>,
    target: &Path,
) -> Result<Option<(PathBuf, DraftFrom)>, DsparkBeside> {
    if let Some(p) = set {
        return Ok(Some((p.to_path_buf(), DraftFrom::Lever(DSPARK_LEVER))));
    }
    let from = if target.is_dir() {
        DraftFrom::Folder
    } else {
        DraftFrom::Beside
    };
    Ok(dspark_beside(target)?.map(|p| (p, from)))
}

/// The two forms a DSpark draft comes in, by what its path is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DsparkForm {
    /// A checkpoint folder whose `config.json` states the draft and whose [`DSPARK_FOLDER_FILE`]
    /// holds its weights.
    Folder(PathBuf),
    /// A GGUF file of llama.cpp's DSpark convention.
    Gguf(PathBuf),
}

impl DsparkForm {
    /// The form `path` is: a folder holding `config.json` and [`DSPARK_FOLDER_FILE`] (or any
    /// `*.safetensors`), a `.safetensors` file in such a folder, or a GGUF file (by extension or
    /// `GGUF` magic bytes). Any other path is refused by name.
    pub fn of(path: &Path) -> Result<DsparkForm, DsparkBeside> {
        let has_any_st = |dir: &Path| {
            dir.join(DSPARK_FOLDER_FILE).is_file()
                || std::fs::read_dir(dir).ok().is_some_and(|rd| {
                    rd.flatten().any(|e| {
                        let p = e.path();
                        p.is_file() && p.extension() == Some(OsStr::new("safetensors"))
                    })
                })
        };
        let folder = |dir: &Path| {
            (dir.join("config.json").is_file() && has_any_st(dir))
                .then(|| DsparkForm::Folder(dir.to_path_buf()))
        };
        let is_gguf_magic = |p: &Path| {
            use std::io::Read;
            let mut magic = [0u8; 4];
            std::fs::File::open(p)
                .and_then(|mut f| f.read_exact(&mut magic))
                .is_ok()
                && &magic == b"GGUF"
        };
        let form = if path.is_dir() {
            folder(path)
        } else if !path.is_file() {
            None
        } else if path.extension() == Some(OsStr::new("safetensors")) {
            path.parent().and_then(folder)
        } else if path.extension() == Some(OsStr::new("gguf")) || is_gguf_magic(path) {
            Some(DsparkForm::Gguf(path.to_path_buf()))
        } else {
            None
        };
        form.ok_or_else(|| DsparkBeside::Form(path.to_path_buf()))
    }
}

/// The MiMo-V2.6-Flash MTP sidecar (`mtp-<checkpoint>-Q8_0.gguf`; the repos'
/// Q4_0 and BF16 files are not rows, since a resolve fetches every file of
/// the table the repo holds). The two checkpoints' sidecars differ in
/// `general.name` alone, so a target takes its own checkpoint's. Not a row of
/// [`beside_drafts`] while the mimo2 seat runs no draft: a `--hf` resolve
/// would fetch the 2.38 GB file and nothing would read it.
pub static MIMO2_BESIDE: BesideDraft = BesideDraft {
    arch: mimo2::ARCH,
    lever: MTP_LEVER,
    file: DraftFile::ByCheckpoint(&[
        CheckpointFile {
            checkpoint: "MiMo-V2.6-Flash-MOPD",
            path: "/data/moved/models/MiMo-V2.6-Flash-MOPD/mtp-MiMo-V2.6-Flash-MOPD-Q8_0.gguf",
        },
        CheckpointFile {
            checkpoint: "MiMo-V2.6-Flash-RL",
            path: "/models/MiMo-V2.6-Flash-RL/mtp-MiMo-V2.6-Flash-RL-Q8_0.gguf",
        },
    ]),
};

/// Every family's beside-file draft: the rows a `--hf` resolve looks for in a
/// repo.
static BESIDE_DRAFTS: &[&BesideDraft] =
    &[&qwen4exp::mtp::BESIDE, &ling33::BESIDE, &mistral5::BESIDE];

/// Every beside-file draft row.
#[must_use]
pub fn beside_drafts() -> &'static [&'static BesideDraft] {
    BESIDE_DRAFTS
}

/// The beside-file draft of the architecture `arch`; none for a family that
/// has none.
#[must_use]
pub fn beside_draft(arch: &str) -> Option<&'static BesideDraft> {
    BESIDE_DRAFTS.iter().copied().find(|d| d.arch == arch)
}

#[cfg(test)]
mod tests {
    use super::{
        BesideDraft, BesideFolder, Candidate, DSPARK_FOLDER_FILE, DSPARK_LEVER, DraftFile,
        DraftFrom, DsparkBeside, DsparkForm, MIMO2_BESIDE, MTP_LEVER, UnknownCheckpoint,
        beside_draft, beside_drafts, dflash_beside_unset, dspark_beside, dspark_pick,
    };
    use crate::arch::all;
    use std::path::{Path, PathBuf};

    /// Only a file the pick found is a guess an unset draft may decline.
    #[test]
    fn only_a_found_draft_is_a_guess() {
        assert!(DraftFrom::Beside.is_found());
        assert!(DraftFrom::Family(MTP_LEVER).is_found());
        assert!(!DraftFrom::Lever(MTP_LEVER).is_found());
        assert!(!DraftFrom::Folder.is_found());
    }

    /// The qwen4exp row, as the function it replaced answered, written out
    /// here with the literals: the file name, the path and the three
    /// `DraftFrom` cases. A wrong name in the row moves none of these.
    #[test]
    fn the_qwen4exp_row_answers_as_the_function_it_replaced_did() {
        const PATH: &str =
            "/data/models/Qwen3.8-Flash-Next/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf";
        const NAME: &str = "mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf";
        // The replaced `draft_file`, body for body.
        fn old(set: Option<&Path>, target: &Path) -> (PathBuf, DraftFrom) {
            if let Some(p) = set {
                return (p.to_path_buf(), DraftFrom::Lever(MTP_LEVER));
            }
            let beside = Path::new(PATH)
                .file_name()
                .zip(target.parent())
                .map(|(name, dir)| dir.join(name))
                .filter(|p| p.is_file());
            match beside {
                Some(p) => (p, DraftFrom::Beside),
                None => (PathBuf::from(PATH), DraftFrom::Family(MTP_LEVER)),
            }
        }

        let row = beside_draft("qwen4exp").expect("qwen4exp has a row");
        assert_eq!(row.file, DraftFile::Fixed(PATH));
        assert_eq!(
            row.candidates(),
            [Candidate {
                checkpoint: None,
                path: PATH
            }]
        );
        assert_eq!(row.candidates()[0].name(), NAME);

        let dir = std::env::temp_dir().join(format!("bloomery-beside-row-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
        let target = dir.join("target-00001-of-00004.gguf");
        let other = dir.join("elsewhere.gguf");
        for set in [None, Some(other.as_path())] {
            assert_eq!(row.pick(set, &target), old(set, &target), "no file beside");
        }
        assert_eq!(
            row.pick(None, &target),
            (PathBuf::from(PATH), DraftFrom::Family(MTP_LEVER))
        );
        let beside = dir.join(NAME);
        std::fs::write(&beside, b"").unwrap_or_else(|e| panic!("{}: {e}", beside.display()));
        for set in [None, Some(other.as_path())] {
            assert_eq!(row.pick(set, &target), old(set, &target), "a file beside");
        }
        assert_eq!(row.pick(None, &target), (beside, DraftFrom::Beside));
        assert_eq!(
            row.pick(Some(&other), &target),
            (other, DraftFrom::Lever(MTP_LEVER))
        );
        std::fs::remove_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    }

    /// A fixed row serves every checkpoint: naming one changes no pick.
    #[test]
    fn a_fixed_row_serves_every_checkpoint() {
        let row = beside_draft("qwen4exp").expect("qwen4exp has a row");
        let target = Path::new("/nowhere/target-00001-of-00004.gguf");
        for checkpoint in ["a", "b"] {
            assert_eq!(
                row.pick_for(checkpoint, None, target),
                Ok(row.pick(None, target))
            );
        }
    }

    /// An architecture with no row has no draft to fetch or open: every
    /// family of the table but qwen4exp, Ling 3.3 (bailingmoe3) and Mistral 5, and a string no
    /// family states ([`MIMO2_BESIDE`] is not in the table; its doc says why).
    // PIN(2026-12-26): bailingmoe3 gained a row, its DSpark draft, so `--hf` and a start
    // by name fetch it beside the set.
    // PIN(2026-12-31): mistral5 gained a row, its next-token block as a file of its own, so a
    // `--hf` start of the GGUF fetches it beside the trunk.
    #[test]
    fn a_family_without_a_row_has_no_beside_draft() {
        for f in all() {
            let Some(arch) = f.arch else { continue };
            assert_eq!(
                beside_draft(arch).is_some(),
                matches!(arch, "qwen4exp" | "bailingmoe3" | "mistral5"),
                "{}: the row's presence for {arch}",
                f.name
            );
        }
        assert!(beside_draft("no-such-arch").is_none());
    }

    /// The ling33 seat opens the draft beside a set only as its `dspark-*.gguf` ([`dspark_beside`]), so the name the
    /// `--hf` resolve fetches for it has to be one.
    #[test]
    fn the_ling_row_fetches_a_name_the_seat_opens() {
        let row = beside_draft("bailingmoe3").expect("bailingmoe3 has a row");
        let files = row.candidates();
        assert_eq!(files.len(), 1);
        let name = files[0].name();
        assert!(
            name.starts_with("dspark-") && name.ends_with(".gguf"),
            "{name}"
        );
    }

    /// Every row names a file, and no architecture holds two rows; a row's
    /// files go by distinct names, one a checkpoint.
    #[test]
    fn every_row_names_a_file_and_an_architecture_once() {
        let rows: Vec<&BesideDraft> = beside_drafts().to_vec();
        for (i, r) in rows.iter().enumerate() {
            let files = r.candidates();
            assert!(!files.is_empty(), "{}: no draft file", r.arch);
            for (j, c) in files.iter().enumerate() {
                assert!(!c.name().is_empty(), "{}: no file name", c.path);
                assert!(
                    files[..j]
                        .iter()
                        .all(|o| o.name() != c.name() && o.checkpoint != c.checkpoint),
                    "{}: a second file named {} for {:?}",
                    r.arch,
                    c.name(),
                    c.checkpoint
                );
                assert_eq!(
                    c.checkpoint.is_some(),
                    matches!(r.file, DraftFile::ByCheckpoint(_)),
                    "{}: the checkpoint of {}",
                    r.arch,
                    c.path
                );
            }
            assert!(
                rows[..i].iter().all(|o| o.arch != r.arch),
                "{}: a second row",
                r.arch
            );
        }
    }

    /// A row of this test's own, so no test depends on a path that exists.
    const ROW_PATH: &str = "/nowhere/mtp-linked-shard.gguf";
    const ROW_NAME: &str = "mtp-linked-shard.gguf";
    const ROW: BesideDraft = BesideDraft {
        arch: "test",
        lever: MTP_LEVER,
        file: DraftFile::Fixed(ROW_PATH),
    };

    /// A directory of the test's own, removed when the test ends, passed or not.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(test: &str) -> Self {
            let dir =
                std::env::temp_dir().join(format!("bloomery-beside-{test}-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
            Scratch(dir)
        }

        /// An empty file `name` in the subdirectory `dir`, made as needed.
        fn file(&self, dir: &str, name: &str) -> PathBuf {
            let d = self.0.join(dir);
            std::fs::create_dir_all(&d).unwrap_or_else(|e| panic!("{}: {e}", d.display()));
            let p = d.join(name);
            std::fs::write(&p, b"").unwrap_or_else(|e| panic!("{}: {e}", p.display()));
            p
        }

        /// `links/<name>`, a symlink to `real`.
        fn link(&self, real: &Path) -> PathBuf {
            let d = self.0.join("links");
            std::fs::create_dir_all(&d).unwrap_or_else(|e| panic!("{}: {e}", d.display()));
            let p = d.join(real.file_name().expect("a shard names a file"));
            os::symlink(real, &p)
                .unwrap_or_else(|e| panic!("{} -> {}: {e}", p.display(), real.display()));
            p
        }

        /// `dir`, with its symlinks resolved, as the run opens it.
        fn real_dir(&self, dir: &str) -> PathBuf {
            let d = self.0.join(dir);
            d.canonicalize()
                .unwrap_or_else(|e| panic!("{}: {e}", d.display()))
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            // A directory left behind is litter, not a result: the test's own
            // assertions already said what they had to.
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// `-m` a symlink whose directory holds no draft: the draft beside the
    /// real shard is the run's, as the real directory spells it.
    #[test]
    fn a_symlinked_target_finds_the_draft_beside_the_real_shard() {
        if !os::symlinks_or_skip("a_symlinked_target_finds_the_draft_beside_the_real_shard") {
            return;
        }
        let s = Scratch::new("link-real");
        let shard = s.file("real", "shard-00001.gguf");
        s.file("real", ROW_NAME);
        let target = s.link(&shard);
        assert_eq!(
            ROW.pick(None, &target),
            (s.real_dir("real").join(ROW_NAME), DraftFrom::Beside)
        );
    }

    /// A draft in the link's own directory is found first: the unresolved
    /// directory is the user's word, the resolved one the fallback.
    #[test]
    fn a_draft_beside_the_link_wins_over_one_beside_the_real_shard() {
        if !os::symlinks_or_skip("a_draft_beside_the_link_wins_over_one_beside_the_real_shard") {
            return;
        }
        let s = Scratch::new("link-first");
        let shard = s.file("real", "shard-00001.gguf");
        s.file("real", ROW_NAME);
        let beside_link = s.file("links", ROW_NAME);
        let target = s.link(&shard);
        assert_eq!(ROW.pick(None, &target), (beside_link, DraftFrom::Beside));
    }

    /// A symlink whose real directory holds no draft either is the family's
    /// path.
    #[test]
    fn a_symlink_with_no_draft_beside_either_shard_is_the_family_path() {
        if !os::symlinks_or_skip("a_symlink_with_no_draft_beside_either_shard_is_the_family_path") {
            return;
        }
        let s = Scratch::new("link-none");
        let shard = s.file("real", "shard-00001.gguf");
        let target = s.link(&shard);
        assert_eq!(
            ROW.pick(None, &target),
            (PathBuf::from(ROW_PATH), DraftFrom::Family(MTP_LEVER))
        );
    }

    /// A target that is no symlink and has no draft beside it is the family's
    /// path, as before the resolved directory was looked at.
    #[test]
    fn a_plain_target_with_no_draft_beside_is_the_family_path() {
        let s = Scratch::new("plain-none");
        let target = s.file("only", "shard-00001.gguf");
        assert_eq!(
            ROW.pick(None, &target),
            (PathBuf::from(ROW_PATH), DraftFrom::Family(MTP_LEVER))
        );
        let beside = target.with_file_name(ROW_NAME);
        assert_eq!(ROW.places(&target), vec![beside, PathBuf::from(ROW_PATH)]);
    }

    /// A plain shard opened through a symlinked directory sits in one
    /// directory however it is spelled, so the off line names it once.
    #[test]
    fn a_target_under_a_symlinked_directory_names_its_directory_once() {
        if !os::symlinks_or_skip("a_target_under_a_symlinked_directory_names_its_directory_once") {
            return;
        }
        let s = Scratch::new("dir-link");
        s.file("real", "shard-00001.gguf");
        let dir = s.0.join("dir");
        os::symlink(&s.real_dir("real"), &dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
        let target = dir.join("shard-00001.gguf");
        assert_eq!(
            ROW.places(&target),
            vec![dir.join(ROW_NAME), PathBuf::from(ROW_PATH)]
        );
    }

    /// A bare file name sits in the working directory, which `cargo test`
    /// sets to the package root, so the off line names that directory once.
    #[test]
    fn a_bare_file_name_names_the_working_directory_once() {
        let target = Path::new("Cargo.toml");
        assert_eq!(
            ROW.places(target),
            vec![PathBuf::from(ROW_NAME), PathBuf::from(ROW_PATH)]
        );
    }

    #[test]
    fn a_folder_draft_is_found_in_the_order_of_its_places() {
        const ROW: BesideFolder = BesideFolder {
            end: "-Draft",
            file: "last.safetensors",
        };
        let s = Scratch::new("folder");
        let target = s.file("models/x-GGUF", "x.gguf");
        let dir = |d: &str| s.0.join("models").join(d);
        assert_eq!(ROW.places(&target), Vec::<PathBuf>::new());
        // A folder with no config, and one that goes by neither the name nor the file.
        s.file("models/w-Draft", "last.safetensors");
        s.file("models/other", "config.json");
        assert_eq!(ROW.places(&target), Vec::<PathBuf>::new());
        // The released checkpoint beside it, whole or a part of it with the file.
        s.file("models/x", "config.json");
        s.file("models/x", "last.safetensors");
        assert_eq!(ROW.places(&target), vec![dir("x")]);
        // A folder of the draft's name comes first, one inside the target's directory before it.
        s.file("models/x-Draft", "config.json");
        s.file("models/x-Draft", "last.safetensors");
        assert_eq!(ROW.places(&target), vec![dir("x-Draft"), dir("x")]);
        s.file("models/x-GGUF/x-Draft", "config.json");
        let inside = dir("x-GGUF/x-Draft");
        assert_eq!(
            ROW.places(&target),
            vec![inside.clone(), dir("x-Draft"), dir("x")]
        );
        // The file and its config beside the target itself, before every folder; named once.
        s.file("models/x-GGUF", "config.json");
        s.file("models/x-GGUF", "last.safetensors");
        assert_eq!(
            ROW.places(&target),
            vec![dir("x-GGUF"), inside, dir("x-Draft"), dir("x")]
        );
    }

    /// The beside path is the family's path when the target already sits in
    /// that directory, so the off line names it once.
    #[test]
    fn places_names_the_family_path_once_when_the_target_sits_there() {
        let target = Path::new("/nowhere/shard.gguf");
        assert_eq!(ROW.places(target), vec![PathBuf::from(ROW_PATH)]);
    }

    /// A symlink is looked at in the link's directory and then beside the
    /// real shard, and the family's path is last. The off line names all three.
    #[test]
    fn places_names_the_link_the_real_shard_and_the_family_path() {
        if !os::symlinks_or_skip("places_names_the_link_the_real_shard_and_the_family_path") {
            return;
        }
        let s = Scratch::new("places");
        let shard = s.file("real", "shard-00001.gguf");
        let target = s.link(&shard);
        assert_eq!(
            ROW.places(&target),
            vec![
                s.0.join("links").join(ROW_NAME),
                s.real_dir("real").join(ROW_NAME),
                PathBuf::from(ROW_PATH),
            ]
        );
    }

    /// The mimo2 row, written out with the literals: one Q8_0 sidecar a
    /// checkpoint, MOPD first, the name the hub's repos hold.
    #[test]
    fn the_mimo2_row_holds_a_sidecar_for_each_checkpoint() {
        let row = &MIMO2_BESIDE;
        let files: Vec<(Option<&str>, &str)> = row
            .candidates()
            .iter()
            .map(|c| (c.checkpoint, c.name()))
            .collect();
        assert_eq!(
            files,
            [
                (
                    Some("MiMo-V2.6-Flash-MOPD"),
                    "mtp-MiMo-V2.6-Flash-MOPD-Q8_0.gguf"
                ),
                (
                    Some("MiMo-V2.6-Flash-RL"),
                    "mtp-MiMo-V2.6-Flash-RL-Q8_0.gguf"
                ),
            ]
        );
        assert_eq!(
            row.candidates()[0].path,
            "/data/moved/models/MiMo-V2.6-Flash-MOPD/mtp-MiMo-V2.6-Flash-MOPD-Q8_0.gguf"
        );
    }

    /// The pick resolves the target's own checkpoint's file: the other
    /// checkpoint's file lying beside the target is not taken, the lever
    /// wins, and a checkpoint the row lacks is refused naming the ones it
    /// has.
    #[test]
    fn the_pick_is_the_targets_own_checkpoints_file() {
        const MOPD: &str = "MiMo-V2.6-Flash-MOPD";
        const RL: &str = "MiMo-V2.6-Flash-RL";
        const MOPD_FILE: &str = "mtp-MiMo-V2.6-Flash-MOPD-Q8_0.gguf";
        const RL_FILE: &str = "mtp-MiMo-V2.6-Flash-RL-Q8_0.gguf";
        let row = &MIMO2_BESIDE;
        let dir =
            std::env::temp_dir().join(format!("bloomery-beside-mimo2-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
        let target = dir.join("MiMo-V2.6-Flash-MOPD-MXFP4-00001-of-00002.gguf");
        let touch = |name: &str| -> PathBuf {
            let p = dir.join(name);
            std::fs::write(&p, b"").unwrap_or_else(|e| panic!("{}: {e}", p.display()));
            p
        };

        // Only the RL sidecar is beside a MOPD target: the MOPD pick falls
        // back to the MOPD family path, and the RL target takes the file.
        let rl = touch(RL_FILE);
        assert_eq!(
            row.pick_for(MOPD, None, &target),
            Ok((
                PathBuf::from(
                    "/data/moved/models/MiMo-V2.6-Flash-MOPD/mtp-MiMo-V2.6-Flash-MOPD-Q8_0.gguf"
                ),
                DraftFrom::Family(MTP_LEVER)
            ))
        );
        assert_eq!(row.pick_for(RL, None, &target), Ok((rl, DraftFrom::Beside)));
        let mopd = touch(MOPD_FILE);
        assert_eq!(
            row.pick_for(MOPD, None, &target),
            Ok((mopd, DraftFrom::Beside))
        );
        let lever = dir.join("elsewhere.gguf");
        assert_eq!(
            row.pick_for(MOPD, Some(&lever), &target),
            Ok((lever, DraftFrom::Lever(MTP_LEVER)))
        );
        assert_eq!(
            row.pick_for("MiMo-V2.6-Flash-Other", None, &target),
            Err(UnknownCheckpoint {
                arch: "mimo2",
                checkpoint: "MiMo-V2.6-Flash-Other".to_string(),
                known: vec![MOPD, RL],
            })
        );
        std::fs::remove_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    }

    /// A row with one file a checkpoint has no single path: the
    /// checkpoint-free pick is refused by name, never answered with one
    /// checkpoint's file.
    #[test]
    #[should_panic(expected = "follows the target's checkpoint")]
    fn a_checkpoint_row_has_no_checkpoint_free_pick() {
        let row = &MIMO2_BESIDE;
        let _ = row.pick(None, Path::new("/nowhere/target.gguf"));
    }

    /// The DSpark convention's draft beside a target: none, then the one `dspark-*.gguf` beside a
    /// GGUF target (another file's name, a directory of the name and the target's other shards
    /// never one), two refused by name with both, the file beside the real target when the target
    /// is a symlink to it, a folder's own `mtp.safetensors`; the lever's path first. The form is
    /// read from the path: a folder (or its `mtp.safetensors`) with `config.json`, a `.gguf` file,
    /// anything else refused by name.
    #[test]
    fn the_dspark_draft_beside_a_target_is_the_one_of_its_name() {
        if !os::symlinks_or_skip("the_dspark_draft_beside_a_target_is_the_one_of_its_name") {
            return;
        }
        let root =
            std::env::temp_dir().join(format!("bloomery-dspark-beside-{}", std::process::id()));
        let at = |p: &Path| p.display().to_string();
        let mk = |p: &Path| std::fs::create_dir_all(p).unwrap_or_else(|e| panic!("{}: {e}", at(p)));
        let touch = |p: &Path| std::fs::write(p, b"").unwrap_or_else(|e| panic!("{}: {e}", at(p)));
        let dir = root.join("gguf");
        mk(&dir);
        let target = dir.join("Model-UD-Q4_K_XL.gguf");
        touch(&target);
        touch(&dir.join("mmproj-BF16.gguf"));
        touch(&dir.join("dspark-Model-Q8_0.txt"));
        mk(&dir.join("dspark-dir.gguf"));
        assert_eq!(dspark_beside(&target), Ok(None));
        assert_eq!(dspark_pick(None, &target), Ok(None));
        let draft = dir.join("dspark-Model-Q8_0.gguf");
        touch(&draft);
        assert_eq!(dspark_beside(&target), Ok(Some(draft.clone())));
        assert_eq!(
            dspark_pick(None, &target),
            Ok(Some((draft.clone(), DraftFrom::Beside)))
        );
        let lever = root.join("elsewhere.gguf");
        assert_eq!(
            dspark_pick(Some(&lever), &target),
            Ok(Some((lever, DraftFrom::Lever(DSPARK_LEVER))))
        );
        assert_eq!(DsparkForm::of(&draft), Ok(DsparkForm::Gguf(draft.clone())));

        {
            let linked = root.join("linked");
            mk(&linked);
            let link = linked.join("Model-UD-Q4_K_XL.gguf");
            os::symlink(&target, &link).unwrap_or_else(|e| panic!("{}: {e}", at(&link)));
            let found = dspark_beside(&link)
                .expect("one draft")
                .expect("beside the real file");
            assert_eq!(found.file_name(), draft.file_name());
        }

        let second = dir.join("dspark-Model-BF16.gguf");
        touch(&second);
        assert_eq!(
            dspark_beside(&target),
            Err(DsparkBeside::Two {
                target: target.clone(),
                first: second,
                second: draft,
            })
        );

        let folder = root.join("folder");
        mk(&folder);
        assert_eq!(dspark_beside(&folder), Ok(None));
        assert_eq!(
            DsparkForm::of(&folder),
            Err(DsparkBeside::Form(folder.clone()))
        );
        let mtp = folder.join(DSPARK_FOLDER_FILE);
        touch(&mtp);
        assert_eq!(dspark_beside(&folder), Ok(Some(mtp.clone())));
        assert_eq!(
            dspark_pick(None, &folder),
            Ok(Some((mtp.clone(), DraftFrom::Folder)))
        );
        assert_eq!(DsparkForm::of(&mtp), Err(DsparkBeside::Form(mtp.clone())));
        touch(&folder.join("config.json"));
        for p in [&folder, &mtp] {
            assert_eq!(DsparkForm::of(p), Ok(DsparkForm::Folder(folder.clone())));
        }
        let config = folder.join("config.json");
        assert_eq!(DsparkForm::of(&config), Err(DsparkBeside::Form(config)));
        std::fs::remove_dir_all(&root).unwrap_or_else(|e| panic!("{}: {e}", at(&root)));
    }

    fn write_tiny_gguf(path: &Path, kvs: &[(String, gguf::Value)], tensor_names: &[&str]) {
        let decls: Vec<gguf::write::TensorDecl> = tensor_names
            .iter()
            .map(|name| gguf::write::TensorDecl {
                name: (*name).to_owned(),
                dims: vec![4],
                type_id: 0, // F32
                nbytes: 16,
            })
            .collect();
        let layout = gguf::write::Layout::new(kvs, decls).expect("valid tiny gguf layout");
        let file = std::fs::File::create(path).expect("create tiny gguf");
        let mut w = gguf::write::Writer::new(file, layout).expect("gguf writer");
        let zeros = [0u8; 16];
        for name in tensor_names {
            w.tensor(name, &zeros).expect("write tensor");
        }
        w.finish().expect("finish gguf");
    }

    fn write_tiny_safetensors(path: &Path, tensor_name: &str) {
        let hdr =
            format!(r#"{{"{tensor_name}":{{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}}}"#);
        let mut out = (hdr.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(hdr.as_bytes());
        out.extend_from_slice(&[0u8; 8]);
        std::fs::write(path, out).expect("write tiny safetensors");
    }

    /// A start with no draft word serves the DFlash file beside a model made for it, by the headers
    /// and whatever its name: none lies there, then the published name, then one header fact wrong at
    /// a time, each refused with its two numbers, and two files refused with both names.
    #[test]
    fn an_unset_word_serves_the_dflash_file_made_for_the_model() {
        use gguf::Value::{Array, String as Text, U32};
        let root =
            std::env::temp_dir().join(format!("bloomery-dflash-unset-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("the test's folder");
        let tokens = |n: usize| Array(vec![Text("a".into()); n]);
        let target = root.join("Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf");
        write_tiny_gguf(
            &target,
            &[
                ("general.architecture".into(), Text("muse-glimmer".into())),
                ("muse-glimmer.embedding_length".into(), U32(6144)),
                ("muse-glimmer.block_count".into(), U32(52)),
                ("tokenizer.ggml.tokens".into(), tokens(3)),
            ],
            &["blk.0.attn_q.weight"],
        );
        let model = gguf::Split::open(&target).expect("the target's header");
        let beside = || dflash_beside_unset(&target, &model);
        assert_eq!(beside(), Ok(None));

        let draft = root.join("dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf");
        let write = |arch: &str, width: u32, vocab: usize, tap: u32| {
            write_tiny_gguf(
                &draft,
                &[
                    ("general.architecture".into(), Text(arch.into())),
                    (format!("{arch}.embedding_length"), U32(width)),
                    (
                        format!("{arch}.target_layers"),
                        Array(vec![U32(2), U32(tap)]),
                    ),
                    ("tokenizer.ggml.tokens".into(), tokens(vocab)),
                ],
                &["fc.weight"],
            );
        };
        write("dflash", 6144, 3, 52);
        assert_eq!(beside(), Ok(Some(draft.clone())));
        for ((width, vocab, tap), said) in [
            (
                (4096, 3, 52),
                "reads rows of 4096 values, the model's have 6144",
            ),
            ((6144, 2, 52), "scores 2 tokens, the model 3"),
            (
                (6144, 3, 53),
                "reads layer 53's rows, the model has 52 layers",
            ),
        ] {
            write("dflash", width, vocab, tap);
            assert_eq!(beside(), Err(format!("{}: {said}", draft.display())));
        }
        write("dflash", 6144, 3, 52);
        let second = root.join("another.gguf");
        std::fs::copy(&draft, &second).expect("a second draft");
        let why = beside().expect_err("two drafts are no one's pick");
        assert!(
            why.contains("another.gguf") && why.contains("dflash-Muse"),
            "{why}"
        );
        std::fs::remove_file(&draft).expect("the first draft");
        // A file of the DSpark name is found by it, so its header must still say it is a draft.
        let named = root.join("dspark-other.gguf");
        std::fs::rename(&second, &named).expect("a draft by name");
        assert_eq!(beside(), Ok(Some(named.clone())));
        std::fs::copy(&target, &named).expect("another model by the draft's name");
        assert_eq!(
            beside(),
            Err(format!(
                "{}: a muse-glimmer file, not a DFlash draft",
                named.display()
            ))
        );
        std::fs::remove_dir_all(&root).expect("the test's folder");
    }

    #[test]
    fn header_scan_picks_arbitrarily_named_drafts_and_guards_vocab_and_target_shards() {
        let root =
            std::env::temp_dir().join(format!("bloomery-draft-header-scan-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let mtp_dir = root.join("mtp");
        std::fs::create_dir_all(&mtp_dir).unwrap();

        let vocab_a = gguf::Value::Array(vec![
            gguf::Value::String("a".into()),
            gguf::Value::String("b".into()),
        ]);
        let vocab_b = gguf::Value::Array(vec![gguf::Value::String("a".into())]);

        let target = mtp_dir.join("base_weights.gguf");
        write_tiny_gguf(
            &target,
            &[
                (
                    "general.architecture".into(),
                    gguf::Value::String("qwen4exp".into()),
                ),
                ("qwen4exp.embedding_length".into(), gguf::Value::U64(2048)),
                ("tokenizer.ggml.tokens".into(), vocab_a.clone()),
            ],
            &["blk.0.attn_q.weight"],
        );

        // Vocab-mismatched MTP draft must NOT be picked.
        let wrong_vocab = mtp_dir.join("other_finetune_sidecar.gguf");
        write_tiny_gguf(
            &wrong_vocab,
            &[
                (
                    "general.architecture".into(),
                    gguf::Value::String("qwen4exp".into()),
                ),
                ("qwen4exp.embedding_length".into(), gguf::Value::U64(2048)),
                ("tokenizer.ggml.tokens".into(), vocab_b),
            ],
            &["blk.40.nextn.eh_proj.weight"],
        );
        assert_eq!(super::header_scan_beside(&target, false), None);

        // Wrong architecture, missing architecture (non-first shard), and wrong hidden width
        // must all be rejected (kills arch/hidden guard mutants).
        let wrong_arch = mtp_dir.join("other_arch_sidecar.gguf");
        write_tiny_gguf(
            &wrong_arch,
            &[
                (
                    "general.architecture".into(),
                    gguf::Value::String("qwen35moe".into()),
                ),
                ("qwen35moe.embedding_length".into(), gguf::Value::U64(2048)),
                ("tokenizer.ggml.tokens".into(), vocab_a.clone()),
            ],
            &["blk.40.nextn.eh_proj.weight"],
        );
        let no_arch_shard = mtp_dir.join("shard_00002_of_00002.gguf");
        write_tiny_gguf(&no_arch_shard, &[], &["blk.40.nextn.eh_proj.weight"]);
        let wrong_hidden = mtp_dir.join("other_hidden_sidecar.gguf");
        write_tiny_gguf(
            &wrong_hidden,
            &[
                (
                    "general.architecture".into(),
                    gguf::Value::String("qwen4exp".into()),
                ),
                ("qwen4exp.embedding_length".into(), gguf::Value::U64(4096)),
                ("tokenizer.ggml.tokens".into(), vocab_a.clone()),
            ],
            &["blk.40.nextn.eh_proj.weight"],
        );
        assert_eq!(super::header_scan_beside(&target, false), None);

        // Arbitrarily named matching MTP draft IS picked by header (even through pick_path).
        let matching_mtp = mtp_dir.join("custom_spec_head.bin");
        write_tiny_gguf(
            &matching_mtp,
            &[
                (
                    "general.architecture".into(),
                    gguf::Value::String("qwen4exp".into()),
                ),
                ("qwen4exp.embedding_length".into(), gguf::Value::U64(2048)),
                ("tokenizer.ggml.tokens".into(), vocab_a),
            ],
            &["blk.40.nextn.eh_proj.weight"],
        );
        assert_eq!(
            super::header_scan_beside(&target, false),
            Some(matching_mtp.clone())
        );
        assert_eq!(
            super::pick_path(
                "/nonexistent/mtp-default.gguf",
                "BLOOMERY_MTP_MODEL",
                None,
                &target
            ),
            (matching_mtp, DraftFrom::Beside)
        );

        // Arbitrarily named DFlash GGUF beside a GGUF target: vocab-mismatched DFlash draft is
        // skipped by `header_scan_beside`, while a matching DFlash draft is picked by both
        // `header_scan_beside` and `dspark_beside`.
        let dflash_dir = root.join("dflash");
        std::fs::create_dir_all(&dflash_dir).unwrap();
        let dvocab_a = gguf::Value::Array(vec![
            gguf::Value::String("x".into()),
            gguf::Value::String("y".into()),
        ]);
        let dvocab_b = gguf::Value::Array(vec![gguf::Value::String("x".into())]);
        let dtarget = dflash_dir.join("target_model.gguf");
        write_tiny_gguf(
            &dtarget,
            &[
                (
                    "general.architecture".into(),
                    gguf::Value::String("qwen35moe".into()),
                ),
                ("qwen35moe.embedding_length".into(), gguf::Value::U64(2048)),
                ("tokenizer.ggml.tokens".into(), dvocab_a.clone()),
            ],
            &["blk.0.attn_q.weight"],
        );
        let wrong_dflash = dflash_dir.join("other_dflash.gguf");
        write_tiny_gguf(
            &wrong_dflash,
            &[
                (
                    "general.architecture".into(),
                    gguf::Value::String("dflash".into()),
                ),
                ("dflash.embedding_length".into(), gguf::Value::U64(2048)),
                ("tokenizer.ggml.tokens".into(), dvocab_b),
            ],
            &["fc.weight"],
        );
        assert_eq!(super::header_scan_beside(&dtarget, true), None);
        std::fs::remove_file(&wrong_dflash).unwrap();

        let ddraft = dflash_dir.join("renamed_draft.gguf");
        write_tiny_gguf(
            &ddraft,
            &[
                (
                    "general.architecture".into(),
                    gguf::Value::String("dflash".into()),
                ),
                ("dflash.embedding_length".into(), gguf::Value::U64(2048)),
                ("tokenizer.ggml.tokens".into(), dvocab_a),
            ],
            &["fc.weight"],
        );
        assert_eq!(
            super::header_scan_beside(&dtarget, true),
            Some(ddraft.clone())
        );
        assert_eq!(dspark_beside(&dtarget), Ok(Some(ddraft)));

        // Folder target whose own model shard carries `mtp.*` tensors must NOT be mistaken
        // for a DSpark sidecar (regression guard for Must-Fix #1).
        let folder = root.join("hf_target_with_bundled_mtp");
        std::fs::create_dir_all(&folder).unwrap();
        write_tiny_safetensors(
            &folder.join("model-00001-of-00002.safetensors"),
            "mtp.eh_proj.weight",
        );
        write_tiny_safetensors(
            &folder.join("model-00002-of-00002.safetensors"),
            "mtp.norm.weight",
        );
        assert_eq!(dspark_beside(&folder), Ok(None));

        // Ambiguous primary directory (symlink dir) must fail closed (`None`) and NOT fall
        // through to the real target's secondary sibling directory (which holds a sole match).
        let ambig_real = root.join("ambig_mtp_real");
        let ambig_link_dir = root.join("ambig_mtp_link");
        std::fs::create_dir_all(&ambig_real).unwrap();
        std::fs::create_dir_all(&ambig_link_dir).unwrap();
        let ambig_real_target = ambig_real.join("target.gguf");
        let avocab = gguf::Value::Array(vec![
            gguf::Value::String("a".into()),
            gguf::Value::String("b".into()),
        ]);
        write_tiny_gguf(
            &ambig_real_target,
            &[
                (
                    "general.architecture".into(),
                    gguf::Value::String("qwen4exp".into()),
                ),
                ("qwen4exp.embedding_length".into(), gguf::Value::U64(2048)),
                ("tokenizer.ggml.tokens".into(), avocab.clone()),
            ],
            &["blk.0.attn_q.weight"],
        );
        // Sole match in the secondary sibling dir (real target's dir).
        let secondary_mtp = ambig_real.join("mtp_fallback.gguf");
        write_tiny_gguf(
            &secondary_mtp,
            &[
                (
                    "general.architecture".into(),
                    gguf::Value::String("qwen4exp".into()),
                ),
                ("qwen4exp.embedding_length".into(), gguf::Value::U64(2048)),
                ("tokenizer.ggml.tokens".into(), avocab.clone()),
            ],
            &["blk.40.nextn.eh_proj.weight"],
        );
        // Two matches in the primary sibling dir (symlink's dir).
        for name in ["mtp_one.gguf", "mtp_two.gguf"] {
            write_tiny_gguf(
                &ambig_link_dir.join(name),
                &[
                    (
                        "general.architecture".into(),
                        gguf::Value::String("qwen4exp".into()),
                    ),
                    ("qwen4exp.embedding_length".into(), gguf::Value::U64(2048)),
                    ("tokenizer.ggml.tokens".into(), avocab.clone()),
                ],
                &["blk.40.nextn.eh_proj.weight"],
            );
        }
        #[cfg(unix)]
        {
            let ambig_link = ambig_link_dir.join("target.gguf");
            std::os::unix::fs::symlink(&ambig_real_target, &ambig_link).unwrap();
            // Sanity: secondary dir alone resolves unambiguously when probed via real target.
            assert_eq!(
                super::header_scan_beside(&ambig_real_target, false),
                Some(secondary_mtp)
            );
            // Primary dir has 2 matches -> must fail closed and NOT fall through to secondary.
            assert_eq!(super::header_scan_beside(&ambig_link, false), None);
        }

        // `discover_mmproj_beside` reads `clip.projector_type` (primary key used by Qwen3VL,
        // DeepSeek, GLM, MiniCPM, Pixtral, Hy4, Gemma4) as well as `clip.vision.projector_type`
        // (Inkling2 fallback), rejects dimension/type mismatches, and fails closed on ambiguity.
        let mm_dir = root.join("mmproj_scan");
        std::fs::create_dir_all(&mm_dir).unwrap();
        let mm_target = mm_dir.join("model.gguf");
        std::fs::write(&mm_target, b"placeholder").unwrap();

        let primary_key = mm_dir.join("arbitrary_vision.gguf");
        write_tiny_gguf(
            &primary_key,
            &[
                (
                    "general.architecture".into(),
                    gguf::Value::String("clip".into()),
                ),
                (
                    "clip.projector_type".into(),
                    gguf::Value::String("qwen3vl_merger".into()),
                ),
                ("clip.vision.projection_dim".into(), gguf::Value::U64(2048)),
            ],
            &["v.patch_embd.weight"],
        );
        assert_eq!(
            super::discover_mmproj_beside(&mm_target, 2048, &["qwen3vl_merger"]),
            Some(primary_key)
        );
        assert_eq!(
            super::discover_mmproj_beside(&mm_target, 4096, &["qwen3vl_merger"]),
            None
        );
        assert_eq!(
            super::discover_mmproj_beside(&mm_target, 2048, &["deepseek41v"]),
            None
        );
        assert_eq!(super::discover_mmproj_beside(&mm_target, 2048, &[]), None);

        // Second compatible projector with the fallback key triggers fail-closed ambiguity across
        // multi-projector callers (`&["qwen3vl_merger", "inkling2v"]`), while single-projector
        // callers still resolve unambiguously.
        let fallback_key = mm_dir.join("fallback_vision.gguf");
        write_tiny_gguf(
            &fallback_key,
            &[
                (
                    "general.architecture".into(),
                    gguf::Value::String("clip".into()),
                ),
                (
                    "clip.vision.projector_type".into(),
                    gguf::Value::String("inkling2v".into()),
                ),
                ("clip.vision.projection_dim".into(), gguf::Value::U64(2048)),
            ],
            &["v.patch_embd.weight"],
        );
        assert_eq!(
            super::discover_mmproj_beside(&mm_target, 2048, &["inkling2v"]),
            Some(fallback_key)
        );
        assert_eq!(
            super::discover_mmproj_beside(&mm_target, 2048, &["qwen3vl_merger", "inkling2v"]),
            None
        );

        let _ = std::fs::remove_dir_all(&root);
    }
}
