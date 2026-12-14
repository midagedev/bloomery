//! A checkpoint folder as the input of `bloomery-quantize` (`--hf DIR`): the split `prepare` would write of the
//! folder, read without writing it. The folder is planned as `prepare` plans it (the same map, the same
//! `--arch` and `--drop`, the same shards of `--hf-shard-gib`, [`crate::shards::plan_shards`]), so the header keys, the
//! tensors, their order, their shard and every byte of each are the intermediate set's. A tensor's bytes are made when
//! the quantizer asks for them, from the stored tensors of the folder alone: a stack of experts reads the experts of
//! the run asked for and no others — one tensor an expert, or the experts of a stack the checkpoint stores as one
//! plane a projection — so an expert batch costs its own bytes.
//!
//! A folder whose shards are not all there yet (a download in progress) is planned from the table its map derives of
//! the config ([`FolderMap::stored`], as `prepare --follow` plans it) once its index is: the header, the types and the
//! bytes of the plan are the whole folder's ([`Source::note`] says so). No tensor's bytes are read before every shard
//! is there: a read while one is not is refused by that shard's name, so a write attempted then writes nothing.
//! A folder with no index is read only when it holds one `*.safetensors` file (a single-file checkpoint): one of
//! several cannot say whether every shard is there, so it is refused naming the index it lacks.
//!
//! A tensor the split would write with a `.scale` beside it, or as a row table, is refused by name: no map of a
//! `--hf` folder makes one, and the quantizer reads whole rows of one type.

use std::borrow::Cow;
use std::collections::HashMap;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use gguf::{GgmlType, TensorInfo, Value};
use hf::modelopt::{self, Normal, Plain, Use};
use hf::quant_config::{Format, Placed, Plan};
use quantize::cli::HfInput;
use quantize::source::Source;
use quantize::{Error, Result};
use safetensors::{Folder, Safetensors};

use crate::arch::{self, MapUse};
use crate::folder::{self, FolderMap, Make};
use crate::part;
use crate::select::Select;
use crate::shards::plan_shards;

fn refused(what: impl std::fmt::Display) -> Error {
    Error::Refused(what.to_string())
}

/// The folder `input.dir`, opened as the split `prepare` writes of it with `input`'s architecture word, drops and
/// shard size; the quantizer's [`Source`].
///
/// # Errors
///
/// A folder no map reads, a refusal of the map or of its plan, and a tensor this source does not make, by name.
pub fn open(input: &HfInput) -> Result<Box<dyn Source + Send>> {
    let model_type = folder::model_type(&input.dir).map_err(refused)?;
    let options = folder::Options {
        arch: input.arch.clone(),
        select: Select::of(input.drop.clone(), vec![]).map_err(refused)?,
        source: true,
    };
    arch::with_split_map(&model_type, Open { input, options }).ok_or_else(|| {
        refused(format!(
            "{}: model_type {model_type:?} has no split map; --hf reads {:?}",
            input.dir.display(),
            arch::split_model_types()
        ))
    })?
}

struct Open<'a> {
    input: &'a HfInput,
    options: folder::Options,
}

/// The shell of header-only shards a folder whose shards are not all there is planned from
/// ([`crate::follow::shell`]): a directory under the temp dir, removed with the source that read it.
struct Shell {
    path: PathBuf,
}

impl Shell {
    fn new() -> Shell {
        Shell {
            path: std::env::temp_dir().join(format!(
                "bloomery-quantize-hf-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.as_nanos())
            )),
        }
    }
}

/// The shard the index names that is not there, or not whole yet, for a folder that does not open
/// whole: its path, or the path and what its header claims past its bytes. `None` for a folder
/// that opens whole. Any other failure of the opening is the folder's own refusal.
fn missing_shard(dir: &Path) -> Result<Option<String>> {
    indexed_or_sole(dir)?;
    let Err(err) = Folder::open(dir) else {
        return Ok(None);
    };
    let index = dir.join(Folder::INDEX);
    let map = |e: safetensors::Error| refused(format!("{}: {e}; {err}", dir.display()));
    let weights = Folder::weight_map(&index).map_err(map)?;
    let mut shards: Vec<&str> = weights.values().map(String::as_str).collect();
    shards.sort_unstable();
    shards.dedup();
    for shard in shards {
        let path = dir.join(shard);
        match Safetensors::open(&path) {
            Ok(_) => {}
            Err(safetensors::Error::Io(p, e)) if e.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Some(p));
            }
            // A header past its file's end, or a data section shorter than the header's tensors.
            Err(safetensors::Error::Format(w)) if short(&w) => {
                return Ok(Some(format!("{}: {w}", path.display())));
            }
            Err(e) => return Err(refused(format!("{}: {e}", path.display()))),
        }
    }
    Err(refused(format!("{}: {err}", dir.display())))
}

/// A folder with an index, or with no index and one `*.safetensors` file (the files
/// [`Folder::open`] reads when there is no index). Several files and no index are refused naming
/// the index: whether every shard of the folder is there is the index's to say, and a download
/// whose index has not arrived would otherwise be read as the shards that have.
fn indexed_or_sole(dir: &Path) -> Result<()> {
    if dir.join(Folder::INDEX).exists() {
        return Ok(());
    }
    let io = |e: std::io::Error| refused(format!("{}: {e}", dir.display()));
    let mut files = 0usize;
    for entry in std::fs::read_dir(dir).map_err(io)? {
        let path = entry.map_err(io)?.path();
        if path.is_file()
            && path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.ends_with(".safetensors"))
        {
            files += 1;
        }
    }
    if files > 1 {
        return Err(refused(format!(
            "{}: no {} beside its {files} *.safetensors files, so --hf cannot tell whether every \
             shard is there",
            dir.display(),
            Folder::INDEX
        )));
    }
    Ok(())
}

/// Whether a shard's refusal says its file is shorter than its header claims.
fn short(why: &str) -> bool {
    why.contains("runs past the file's") || why.contains("in a data section of")
}

impl MapUse for Open<'_> {
    type Out = Result<Box<dyn Source + Send>>;

    fn with<M: FolderMap>(self) -> Self::Out {
        let dir = &self.input.dir;
        let at = || dir.display().to_string();
        // A shard still arriving: the plan comes from the config's table, the shards open when a tensor is read.
        let missing = missing_shard(dir)?;
        let shell = missing.as_ref().map(|_| Shell::new());
        let (checkpoint, plan, planned, kvs) = match &shell {
            None => {
                let folder::Read {
                    checkpoint,
                    plan,
                    planned,
                    kvs,
                    ..
                } = folder::read_with::<M>(dir, false, &self.options)
                    .map_err(|e| refused(format!("{}: {e}", at())))?;
                (checkpoint, plan, planned, kvs)
            }
            Some(shell) => {
                crate::follow::shell::<M>(dir, &shell.path)
                    .map_err(|e| refused(format!("{}: {e}", at())))?;
                let folder::Staged {
                    checkpoint,
                    plan,
                    planned,
                    kvs,
                    ..
                } = folder::read_staged::<M>(dir, &shell.path, false, &self.options)
                    .map_err(|e| refused(format!("{}: {e}", at())))?;
                (checkpoint, plan, planned, kvs)
            }
        };
        let mut entries = HashMap::new();
        for p in &planned {
            let name = &p.decl.name;
            // A row table with a tensor scale beside it is refused below; one whose blocks carry theirs
            // (the Engram tables' MXFP8) is a tensor like any other.
            let scale_beside = GgmlType::from_u32(p.decl.type_id).reads_scale();
            let entry = match &p.make {
                Make::Tensor(m) if m.role != Use::Rows || !scale_beside => Entry::Stored {
                    sources: m.sources.clone(),
                    role: m.role,
                    mover: checkpoint.mover(name, &m.steps),
                    // A stack: one tensor an expert, or the experts of one plane a projection.
                    stack: (m.dims.len() == 3)
                        .then(|| (m.dims[2], m.sources.len() == 1))
                        .filter(|&(experts, plane)| plane || experts == m.sources.len() as u64),
                },
                Make::Constant(c) => Entry::Made(c.bytes()),
                Make::Tensor(_) => {
                    return Err(refused(format!("{name}: a row table is not read by --hf")));
                }
                Make::Scale { of } => {
                    return Err(refused(format!(
                        "{name}: the tensor scale beside {of} is not read by --hf"
                    )));
                }
            };
            entries.insert(name.clone(), entry);
        }
        let limit = self.input.shard_gib << 30;
        let shards =
            plan_shards(planned, &kvs, limit).map_err(|e| refused(format!("--hf: {e}")))?;
        let mut tensors = Vec::new();
        for (no, (shard, _)) in shards.iter().enumerate() {
            let mut offset = 0;
            for p in shard {
                let d = &p.decl;
                tensors.push((
                    no,
                    TensorInfo {
                        name: d.name.clone(),
                        dims: d.dims.clone(),
                        ty: GgmlType::from_u32(d.type_id),
                        offset,
                        nbytes: d.nbytes,
                    },
                ));
                offset += d.nbytes;
            }
        }
        let held = OnceLock::new();
        let note = missing.map(|why| {
            format!(
                "the folder's shards are not all there ({why}): planned from the config's table of what it \
                 stores, as `prepare --follow` plans it; no tensor's bytes are read before every shard is"
            )
        });
        Ok(Box::new(HfSource {
            label: at(),
            dir: dir.clone(),
            held,
            plan,
            kvs,
            shards: shards.len(),
            tensors,
            entries,
            note,
            shell,
        }))
    }
}

/// How a tensor of the split is made.
enum Entry {
    /// Of folder tensors: one, a stack's experts in expert order, or the experts of one plane a projection.
    Stored {
        sources: Vec<String>,
        role: Use,
        /// The move the map makes of the normalized tensor, if any.
        mover: Option<part::Step>,
        /// A stack's expert count, and whether the checkpoint stores them as one 3-D tensor; a
        /// run of experts is read alone ([`Source::read`]).
        stack: Option<(u64, bool)>,
    },
    /// Values the map gives, as the F32 tensor's bytes.
    Made(Vec<u8>),
}

struct HfSource {
    label: String,
    dir: PathBuf,
    /// The folder's shards, opened whole the first time a tensor's bytes are asked for.
    held: OnceLock<std::result::Result<Folder, String>>,
    plan: Plan,
    kvs: Vec<(String, Value)>,
    shards: usize,
    tensors: Vec<(usize, TensorInfo)>,
    entries: HashMap<String, Entry>,
    /// What the plan of a folder whose shards are not all there is read from.
    note: Option<String>,
    /// The shell of header-only shards that plan was read from ([`crate::follow::shell`]), removed
    /// with the source.
    shell: Option<Shell>,
}

impl Drop for HfSource {
    fn drop(&mut self) {
        if let Some(shell) = &self.shell {
            let _ = std::fs::remove_dir_all(&shell.path);
        }
    }
}

impl HfSource {
    /// The folder, its shards opened whole the first time a tensor's bytes are asked for; a shard
    /// that is not there or not whole refuses the read by its name, as it does on every later ask.
    fn folder(&self) -> Result<&Folder> {
        self.held
            .get_or_init(|| {
                Folder::open(&self.dir).map_err(|_| {
                    missing_shard(&self.dir)
                        .ok()
                        .flatten()
                        .unwrap_or_else(|| "its shards do not open".to_string())
                })
            })
            .as_ref()
            .map_err(|e| refused(format!("{}: {e}", self.label)))
    }

    /// The split's tensor `name`.
    fn info(&self, name: &str) -> Result<TensorInfo> {
        self.tensors
            .iter()
            .find(|(_, t)| t.name == name)
            .map(|(_, t)| t.clone())
            .ok_or_else(|| refused(format!("{name}: not a tensor of the folder's split")))
    }

    /// The plan's place of the tensor `info`'s source `source`.
    fn place<'p>(&'p self, info: &TensorInfo, source: &'p str) -> Result<&'p Placed> {
        self.plan.placed.get(source).ok_or_else(|| {
            refused(format!(
                "{}: its source {source} is not placed by the plan",
                info.name
            ))
        })
    }

    /// `sources` normalized as the split's writer does, held to the declared type and `want` bytes.
    fn make(
        &self,
        info: &TensorInfo,
        placed: &[(&str, &Placed)],
        role: Use,
        mover: Option<&part::Step>,
        want: u64,
    ) -> Result<Vec<u8>> {
        let folder = self.folder()?;
        let mut n = modelopt::normalize(|s| folder.raw(s), placed, role)
            .map_err(|e| refused(format!("{}: {e}", info.name)))?;
        if let Some(step) = mover {
            step(&mut n).map_err(|e| refused(format!("{}: {e}", info.name)))?;
        }
        held(info, n, want)
    }
}

impl HfSource {
    /// The role the rows of the 2-D tensor `info`, made of the one stored `source`, are cut under
    /// ([`modelopt::normalize_part`]), when the folder's headers say they can be: a part of the tensor is then made
    /// from the rows it holds alone, where the whole tensor is made for any other read. An MXFP8 row table keeps
    /// its scales in its blocks, so its rows are cut as a matrix's are, to the same bytes.
    fn part_role(&self, info: &TensorInfo, source: &str, role: Use) -> Option<Use> {
        if info.dims.len() != 2 {
            return None;
        }
        let placed = self.place(info, source).ok()?;
        let folder = self.folder().ok()?;
        let part = if role == Use::Rows && placed.format == Format::Mxfp8 {
            Use::Matrix(Plain::Bf16)
        } else {
            role
        };
        modelopt::check_part(
            |s| folder.raw(s),
            &[(source, placed)],
            part,
            &info.dims,
            (1, 0..1),
        )
        .ok()
        .map(|()| part)
    }

    /// The rows of `info` that `bytes` holds, made from those rows of the stored `source` alone.
    fn read_rows(
        &self,
        info: &TensorInfo,
        source: &str,
        part: Use,
        bytes: &Range<u64>,
    ) -> Result<Vec<u8>> {
        let name = &info.name;
        let rows = info.dims[1];
        let rb = info
            .nbytes
            .checked_div(rows)
            .filter(|rb| rb * rows == info.nbytes);
        let Some(rb) = rb
            .filter(|&rb| rb > 0 && bytes.start.is_multiple_of(rb) && bytes.end.is_multiple_of(rb))
        else {
            return Err(refused(format!(
                "{name}: bytes {}..{} are not whole rows of a tensor of {rows} rows and {} bytes",
                bytes.start, bytes.end, info.nbytes
            )));
        };
        if bytes.start == bytes.end {
            return Ok(Vec::new());
        }
        let placed = self.place(info, source)?;
        let folder = self.folder()?;
        let n = modelopt::normalize_part(
            |s| folder.raw(s),
            &[(source, placed)],
            part,
            &info.dims,
            (1, bytes.start / rb..bytes.end / rb),
        )
        .map_err(|e| refused(format!("{name}: {e}")))?;
        held(info, n, bytes.end - bytes.start)
    }
}

/// `n` held to what the split declares: its type and `want` bytes.
fn held(info: &TensorInfo, n: Normal, want: u64) -> Result<Vec<u8>> {
    if GgmlType::from_u32(n.type_id) != info.ty || n.bytes.len() as u64 != want {
        return Err(refused(format!(
            "{}: made {} bytes of type {}, the split declares {want} of {:?}",
            info.name,
            n.bytes.len(),
            n.type_id,
            info.ty
        )));
    }
    Ok(n.bytes)
}

/// The experts a byte range of a stack holds: its first and past-the-end expert and an expert's bytes;
/// a range that is not whole experts is refused by name.
fn whole_experts(
    name: &str,
    nbytes: u64,
    experts: u64,
    bytes: &Range<u64>,
) -> Result<(usize, usize, u64)> {
    let per = nbytes / experts;
    if per * experts != nbytes || !bytes.start.is_multiple_of(per) || !bytes.end.is_multiple_of(per)
    {
        return Err(refused(format!(
            "{name}: bytes {}..{} are not whole experts of {per} bytes",
            bytes.start, bytes.end
        )));
    }
    Ok((
        (bytes.start / per) as usize,
        (bytes.end / per) as usize,
        per,
    ))
}

impl Source for HfSource {
    fn label(&self) -> String {
        format!("{} (checkpoint folder)", self.label)
    }

    fn note(&self) -> Option<String> {
        self.note.clone()
    }

    fn keys(&self) -> &[(String, Value)] {
        &self.kvs
    }

    fn shard_count(&self) -> usize {
        self.shards
    }

    fn tensors(&self) -> Vec<(usize, TensorInfo)> {
        self.tensors.clone()
    }

    fn reads_rows(&self, name: &str) -> bool {
        let (Some(entry), Ok(info)) = (self.entries.get(name), self.info(name)) else {
            return false;
        };
        match entry {
            Entry::Made(_) => true,
            Entry::Stored { mover: Some(_), .. } => false,
            // a stack's experts are read alone, one tensor an expert or the planes of a plane stack
            Entry::Stored { stack: Some(_), .. } => true,
            Entry::Stored { sources, role, .. } => {
                matches!(sources.as_slice(), [s] if self.part_role(&info, s, *role).is_some())
            }
        }
    }

    /// The folder files the tensors `names` are made of (each source and its companions) and no others, so a
    /// machine that holds only the files of its shards can write them; one of those files that is not there, or not
    /// whole, refuses here by its path, before any output exists.
    fn restrict(&self, names: &[&str]) -> Result<()> {
        let mut wanted: Vec<&str> = Vec::new();
        for &name in names {
            let entry = self
                .entries
                .get(name)
                .ok_or_else(|| refused(format!("{name}: not a tensor of the folder's split")))?;
            if let Entry::Stored { sources, .. } = entry {
                let info = self.info(name)?;
                for source in sources {
                    wanted.push(source);
                    let placed = self.place(&info, source)?;
                    wanted.extend(placed.companions.iter().map(String::as_str));
                }
            }
        }
        wanted.sort_unstable();
        wanted.dedup();
        let part = Folder::open_part(&self.dir, &wanted).map_err(|e| {
            refused(format!(
                "{}: {e}: a tensor of the shards this run writes is read from it",
                self.label
            ))
        })?;
        // A folder already opened whole (a read came first) stays as it is.
        let _ = self.held.set(Ok(part));
        Ok(())
    }

    fn read(&self, name: &str, bytes: Range<u64>) -> Result<Cow<'_, [u8]>> {
        let (_, info) = self
            .tensors
            .iter()
            .find(|(_, t)| t.name == name)
            .ok_or_else(|| refused(format!("{name}: not a tensor of the folder's split")))?;
        if bytes.start > bytes.end || bytes.end > info.nbytes {
            return Err(refused(format!(
                "{name}: bytes {}..{} of a tensor of {}",
                bytes.start, bytes.end, info.nbytes
            )));
        }
        let entry = self.entries.get(name).expect("every tensor has its entry");
        let whole = bytes == (0..info.nbytes);
        match entry {
            Entry::Made(all) => Ok(Cow::Owned(
                all[bytes.start as usize..bytes.end as usize].to_vec(),
            )),
            // The experts of a stack, one tensor an expert: each alone.
            Entry::Stored {
                sources,
                role,
                mover: None,
                stack: Some((experts, false)),
                ..
            } if !whole => {
                let (e0, e1, per) = whole_experts(name, info.nbytes, *experts, &bytes)?;
                let sources = &sources[e0..e1];
                let placed = sources
                    .iter()
                    .map(|s| Ok((s.as_str(), self.place(info, s)?)))
                    .collect::<Result<Vec<_>>>()?;
                Ok(Cow::Owned(self.make(
                    info,
                    &placed,
                    *role,
                    None,
                    (e1 - e0) as u64 * per,
                )?))
            }
            // The experts of a stack the checkpoint stores as one plane a projection.
            Entry::Stored {
                sources,
                role,
                mover: None,
                stack: Some((experts, true)),
                ..
            } if !whole => {
                let (e0, e1, _) = whole_experts(name, info.nbytes, *experts, &bytes)?;
                let [source] = sources.as_slice() else {
                    return Err(refused(format!("{name}: a plane stack has one source")));
                };
                let placed = self.place(info, source)?;
                let folder = self.folder()?;
                let n = modelopt::normalize_part(
                    |s| folder.raw(s),
                    &[(source.as_str(), placed)],
                    *role,
                    &info.dims,
                    (2, e0 as u64..e1 as u64),
                )
                .map_err(|e| refused(format!("{name}: {e}")))?;
                Ok(Cow::Owned(held(info, n, bytes.end - bytes.start)?))
            }
            Entry::Stored {
                sources,
                role,
                mover,
                stack,
            } => {
                // The rows of a 2-D tensor of one stored source: made from those rows alone, so a tensor too
                // large to hold is read a chunk of rows at a time.
                if !whole
                    && mover.is_none()
                    && stack.is_none()
                    && let [source] = sources.as_slice()
                    && let Some(part) = self.part_role(info, source, *role)
                {
                    return Ok(Cow::Owned(self.read_rows(info, source, part, &bytes)?));
                }
                let placed = sources
                    .iter()
                    .map(|s| Ok((s.as_str(), self.place(info, s)?)))
                    .collect::<Result<Vec<_>>>()?;
                let all = self.make(info, &placed, *role, mover.as_ref(), info.nbytes)?;
                if whole {
                    Ok(Cow::Owned(all))
                } else {
                    Ok(Cow::Owned(
                        all[bytes.start as usize..bytes.end as usize].to_vec(),
                    ))
                }
            }
        }
    }
}
