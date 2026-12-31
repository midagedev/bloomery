//! A checkpoint folder as the program reads it, whatever its architecture: the tensors of its
//! split, each declared in the GGUF type its stored format and role give ([`plan_tensors`]), the
//! header those tensors and the folder's keys make ([`read`]), and serving's tokenizer checked
//! against Hugging Face's ([`served_as_hf`]). A model supplies its checkpoint's facts as a
//! [`FolderMap`] (names, layouts, keys); everything else about a folder is here. `prepare` writes
//! that header and the tensors' bytes as a split; a load opens the folder as it is ([`open`]):
//! the same header held as a located split (`gguf::Split::located`), the tensors a card holds read
//! through the folder's part source ([`crate::part::Checkpoint`]), the tensors the host reads kept
//! where the folder stores them ([`Origin`]), and the row tables read there too
//! (`model::part::StoredRows`). Both read the folder through these functions alone, so a folder
//! and the split `prepare` writes of it describe one model.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};

use bloomery_levers::PREPARE_Q8;
use gguf::write::{Layout, TensorDecl};
use gguf::{GgmlType, Place, Split, StackLayout, Value};
use hf::modelopt::{self, Normal, Plain, Use};
use hf::quant_config::{self, Config, Format, ModuleClass, Placed, Plan};
use safetensors::{Dtype, Folder, Raw};
use serde_json::Value as Json;

use model::part::{StoredPlane, StoredRows};

use crate::part::{self, Made};
use crate::select::Select;

pub(crate) mod scales;

/// The vocabulary a map names: the config's vocabulary fields.
pub type VocabSpec = hf::vocab::Config;

/// Why a folder was refused.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A model's own refusal of its config, its names or a step.
    #[error(transparent)]
    Model(Box<dyn std::error::Error + Send + Sync>),
    #[error("{name}: {what}")]
    Tensor { name: String, what: String },
    #[error(transparent)]
    Part(#[from] part::Error),
    #[error(transparent)]
    Tensors(#[from] safetensors::Error),
    #[error(transparent)]
    Quant(#[from] quant_config::Error),
    #[error(transparent)]
    Normal(#[from] modelopt::Error),
    #[error(transparent)]
    Vocab(#[from] hf::vocab::Error),
    #[error(transparent)]
    Layout(#[from] gguf::write::WriteError),
    #[error(transparent)]
    Header(#[from] gguf::LoadError),
    #[error(transparent)]
    Tokenizer(#[from] tokenizer::Error),
    #[error("{0}")]
    Refused(String),
}

impl From<String> for Error {
    fn from(why: String) -> Error {
        Error::Refused(why)
    }
}

/// The tensor `name` refused for `what`.
pub fn refuse(name: &str, what: impl Into<String>) -> Error {
    Error::Tensor {
        name: name.to_string(),
        what: what.into(),
    }
}

/// A checkpoint folder's model, as [`read`] takes it: the facts of one architecture's checkpoint.
pub trait FolderMap: Sized {
    /// A move of a normalized tensor into the program's layout, one of the model's own.
    type Step: Clone + std::fmt::Debug + PartialEq;

    /// `config.json`'s `model_type` values (the top level's, else `text_config`'s) this map reads.
    const MODEL_TYPES: &'static [&'static str];

    /// The config read and checked: its geometry, and every field the map does not take refused
    /// by name.
    fn parse(config: &Json) -> Result<Self, Error>;

    /// The header's `general.architecture`: the config's alone, so a model is seated by it before
    /// its files are read ([`architecture`]).
    fn architecture(&self) -> &'static str;

    /// The class of the weight module `module`, for a quantization config that targets classes;
    /// `None` for another or unknown role.
    fn module_class(&self, module: &str) -> Option<ModuleClass>;

    /// The header's tensors of the folder tensors `tensors` (name and row-major logical shape: a
    /// packed weight's unpacked shape), each tensor of the folder a source of one of them or
    /// skipped with the reason (a vision tower, a draft), never dropped.
    fn map<'a>(&self, tensors: &[(&'a str, &'a [usize])]) -> Result<Mapping<Self::Step>, Error>;

    /// The move `steps` make of the normalized tensor `name`, for the part source; `None` when
    /// there are none.
    fn mover(&self, name: &str, steps: &[Self::Step]) -> Option<part::Step>;

    /// The header's model keys, from the config and the planned tensors (name and ggml dims).
    fn header(
        &self,
        planned: &[(&str, &[u64])],
        folder: &Folder,
    ) -> Result<Vec<(String, Value)>, Error>;

    /// The tokenizer's vocabulary fields of the config.
    fn vocab(&self) -> &VocabSpec;

    /// Whether the folder holds the tokenizer of its split. A draft's own folder does not: its ids are its
    /// target's, so its split carries no vocabulary, and it is no model a load opens by itself.
    fn speaks(&self) -> bool {
        true
    }

    /// The one line a load prints where the folder holds a part the load leaves off (a vision
    /// tower, a next-token block), from the reasons the map skipped its tensors for
    /// ([`Opened::off`]); `None` for a map whose folders leave off nothing of the kind.
    fn off(&self, skipped: &BTreeMap<String, String>) -> Option<String> {
        let _ = skipped;
        None
    }

    /// The quantization config the folder's tensors are placed by: the folder's `config.json`
    /// (and `hf_quant_config.json`) unless the map's folder has none of its own.
    fn quant_config(&self, dir: &Path) -> Result<Config, Error> {
        Ok(Config::read(dir)?)
    }

    /// The tensors a folder of this config stores, and which of the index's other names the map
    /// skips; `None` for a map that cannot say them from the config alone. `prepare --follow`
    /// plans from them before the folder's shards are all there and holds each shard's own
    /// header to them.
    fn stored(&self) -> Option<Stored> {
        None
    }

    /// The map reading its config under the architecture word `word` (`prepare --arch`); a map
    /// with one word takes that word and refuses any other.
    fn with_arch(self, word: &str) -> Result<Self, Error> {
        if word == self.architecture() {
            return Ok(self);
        }
        Err(Error::Refused(format!(
            "--arch {word:?}: this map has one architecture word, {:?}",
            self.architecture()
        )))
    }

    /// The map for a load on a card with FP8 products ([`Ask::fp8`]): a map whose body reads some
    /// of its FP8 matrices as FP8 there asks [`Use::Fp8Rows`] of them.
    #[must_use]
    fn for_fp8(self) -> Self {
        self
    }

    /// The map for a load whose card reads six-bit words ([`Ask::six`]): a map that holds the
    /// matrices a decode step reads as MXFP8 asks [`Plain::Mxfp6`] of them.
    #[must_use]
    fn for_six(self) -> Self {
        self
    }

    /// The tensors of the header that no folder tensor holds, by the program's name: values the
    /// map makes of the config. A name a mapped tensor has is refused.
    fn constants(&self) -> Result<BTreeMap<String, Constant>, Error> {
        Ok(BTreeMap::new())
    }

    /// The draft the folder holds beside the target the map reads (tensors the map skips as a
    /// draft's), as a load opens it: its header, named by `path` as the target's header is, and
    /// its planned tensors, each in its stored format, which join the part source; `None` for a
    /// folder that holds no draft, and for a map that reads none. The target's header keys are
    /// `kvs`. A refusal is the draft's alone ([`Opened::draft`]).
    fn draft(
        &self,
        path: &Path,
        folder: &Folder,
        plan: &Plan,
        kvs: &[(String, Value)],
    ) -> Result<Option<Draft<Self::Step>>, Error> {
        let _ = (path, folder, plan, kvs);
        Ok(None)
    }
}

/// The tensors a folder of a config stores, from the config alone ([`FolderMap::stored`]).
pub struct Stored {
    /// Each tensor's name, dtype and shape, the ones the map skips left out.
    pub tensors: Vec<(String, Dtype, Vec<usize>)>,
    /// Why the map skips the folder tensor `name`; `None` for a name it reads.
    pub skips: fn(&str) -> Option<&'static str>,
}

/// A draft model a folder holds: its header and its planned tensors.
pub type Draft<S> = (Split, Vec<Planned<S>>);

/// What a map makes of a folder: its header tensors and the folder tensors it leaves out.
pub struct Mapping<S> {
    pub tensors: BTreeMap<String, Mapped<S>>,
    /// Each folder tensor the model does not read, with why.
    pub skipped: BTreeMap<String, String>,
}

/// Where a mapped tensor's bytes are served from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Origin {
    /// Bytes the load makes of the sources (a normalize, a cast, a step): no run of any file holds
    /// them.
    Made,
    /// The one source's bytes as the folder stores them, declared as the type: the host reads
    /// them in place.
    File(GgmlType),
    /// The sources, a matrix each in expert order, as the folder stores them, declared as the
    /// type in the layout: the host reads each matrix in place. Kept only where the stored
    /// format is that type's rows ([`modelopt::type_of`] of [`Use::Rows`]), or NVFP4 whose block
    /// scales are stored compressed, read back once into the scale store ([`scales`]); a stack
    /// stored in another (BF16) is made.
    Stack { ty: GgmlType, layout: StackLayout },
}

/// The origin a map's [`Origin::Stack`] of type `ty` takes in a folder whose tensor is `format`.
/// The stack is kept in the rows type its format gives ([`modelopt::type_of`]). The map names it
/// where its folder holds one form; a folder whose layers hold another (an MLX folder whose
/// experts mix `nvfp4` and `mxfp8`) keeps the type its plan places; a format with no rows type is
/// made, not kept. MXFP4 rows are kept only where the map names them: a plan of another type is
/// never moved to them, so a folder's MXFP4 layer under such a map is made as it always was.
fn stack_kept_as(format: Format, ty: GgmlType, layout: StackLayout) -> Origin {
    match modelopt::type_of(format, Use::Rows) {
        Some(rows) if rows == ty.as_u32() => Origin::Stack { ty, layout },
        Some(rows)
            if rows != GgmlType::MXFP4_ROWS.as_u32()
                && matches!(
                    ty,
                    GgmlType::NVFP4_ROWS | GgmlType::MXFP8 | GgmlType::F8E4M3_ROWS
                ) =>
        {
            Origin::Stack {
                ty: GgmlType::from_u32(rows),
                layout,
            }
        }
        _ => Origin::Made,
    }
}

/// Where a plan reads a tensor its map keeps in place ([`Origin::File`], [`Origin::Stack`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Keep {
    /// Where the folder stores it: a load of the folder ([`open`]).
    InPlace,
    /// Nowhere: every tensor is made, as in the split `prepare` writes ([`read`]) and in a
    /// draft, whose tensors join the part source.
    Made,
    /// Nowhere, as [`Keep::Made`], for a split the quantizer reads ([`Options::source`]): a matrix
    /// stored F32 stays F32 where the split `prepare` writes refuses it without the Q8_0 rewrite,
    /// and one a load rounds to MXFP8 keeps its stored words.
    Source,
}

/// One tensor of the header and how it is made of the folder's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mapped<S> {
    /// The folder tensors it is made from: one, a stack's experts in expert order, or a row
    /// table's parts in part order.
    pub sources: Vec<String>,
    pub role: Use,
    pub steps: Vec<S>,
    /// ggml's dims, the fastest axis first.
    pub dims: Vec<u64>,
    pub origin: Origin,
}

/// The plan's place of the tensor `name`, or its refusal by name.
fn place<'p>(plan: &'p Plan, name: &str) -> Result<&'p Placed, Error> {
    plan.placed.get(name).ok_or_else(|| {
        let why = plan
            .refused
            .get(name)
            .map_or("not a weight of the plan", String::as_str);
        refuse(name, why)
    })
}

impl<S> Mapped<S> {
    /// Each source with its place in `plan`, in source order: what [`modelopt::normalize`]
    /// reads, and [`modelopt::format_of`] the one format of.
    pub fn placed<'p>(&'p self, plan: &'p Plan) -> Result<Vec<(&'p str, &'p Placed)>, Error> {
        self.sources
            .iter()
            .map(|s| Ok((s.as_str(), place(plan, s)?)))
            .collect()
    }

    /// Every folder tensor it reads: each source and the companions of its place in `plan`.
    pub fn reads<'p>(&'p self, plan: &'p Plan) -> Result<Vec<&'p str>, Error> {
        let mut out = vec![];
        for (source, placed) in self.placed(plan)? {
            out.push(source);
            out.extend(placed.companions.iter().map(String::as_str));
        }
        Ok(out)
    }

    /// A row table's parts, one at a time in order: each normalized by its place in `plan`, and
    /// refused when its type or tensor scale is not the first part's, as the table keeps one.
    pub fn parts<'s, 'a: 's>(
        &'s self,
        plan: &'s Plan,
        get: impl Fn(&str) -> Result<Raw<'a>, safetensors::Error> + Copy + 's,
    ) -> impl Iterator<Item = Result<Normal, Error>> + 's {
        let mut table: Option<(u32, Vec<f32>)> = None;
        self.sources.iter().map(move |src| {
            let p = place(plan, src)?;
            let n = modelopt::normalize(get, &[(src.as_str(), p)], self.role)
                .map_err(|e| refuse(src, e.to_string()))?;
            match &table {
                Some((ty, scale)) if (*ty, scale) != (n.type_id, &n.scale) => Err(refuse(
                    src,
                    format!(
                        "type {} scale {:?}, the table's type {ty} scale {scale:?}",
                        n.type_id, n.scale
                    ),
                )),
                _ => {
                    table.get_or_insert_with(|| (n.type_id, n.scale.clone()));
                    Ok(n)
                }
            }
        })
    }
}

/// A tensor of the header that no folder tensor holds: F32 values the map makes of the config,
/// such as the rope's frequency factors, which a GGUF file stores as a tensor.
#[derive(Clone, Debug, PartialEq)]
pub struct Constant {
    /// ggml's dims, the fastest axis first.
    pub dims: Vec<u64>,
    /// The values, as many as the dims hold, all finite.
    pub values: Vec<f32>,
}

impl Constant {
    /// The values as the little-endian bytes of the F32 tensor.
    pub fn bytes(&self) -> Vec<u8> {
        self.values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }
}

/// `x + 1` on an F32 norm gain: the Gemma norm scales by `1 + weight`, and the program's norm
/// scales by its gain. A map whose only move is this one takes it as its [`FolderMap::Step`]; a
/// map with moves of its own has a step that calls it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlusOne;

impl PlusOne {
    /// Add 1 to every value of the F32 gain `t`. A gain that is not F32 or holds a value that is
    /// not finite is refused with why (the caller names the tensor), and `t` is then as it was.
    pub fn apply(&self, t: &mut Normal) -> Result<(), String> {
        if t.type_id != GgmlType::F32.as_u32() {
            return Err(format!("+1 needs F32, not type {}", t.type_id));
        }
        let gains = t.bytes.as_chunks_mut::<4>().0;
        if let Some(x) = gains
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .find(|x| !x.is_finite())
        {
            return Err(format!("+1 of non-finite input {x}"));
        }
        for b in gains {
            *b = (f32::from_le_bytes(*b) + 1.0).to_le_bytes();
        }
        Ok(())
    }
}

/// [`FolderMap::mover`] of a map whose only step is [`PlusOne`]: the steps in order over the
/// normalized tensor `name`, a refusal naming it; `None` when there are no steps.
pub fn plus_one_mover(name: &str, steps: &[PlusOne]) -> Option<part::Step> {
    (!steps.is_empty()).then(|| {
        let (name, steps) = (name.to_string(), steps.to_vec());
        Box::new(move |n: &mut Normal| {
            steps
                .iter()
                .try_for_each(|s| s.apply(n).map_err(|why| format!("{name}: {why}")))
        }) as part::Step
    })
}

/// The one unit dim of a 3-D tensor dropped, its bytes as they are: an MLX convolution stores its
/// taps `[channels, kernel, 1]` (ggml dims `[1, kernel, channels]`), rows of `kernel` values once
/// it is gone. A map whose only move is this one takes it as its [`FolderMap::Step`]; a map with
/// moves of its own has a step that calls it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Squeeze;

impl Squeeze {
    /// Drop the unit dim of the 3-D tensor `t`. A tensor of another rank, or with no unit dim or
    /// more than one, is refused with why (the caller names the tensor), and `t` is then as it
    /// was.
    pub fn apply(&self, t: &mut Normal) -> Result<(), String> {
        let unit = t.dims.iter().filter(|&&n| n == 1).count();
        if t.dims.len() != 3 || unit != 1 {
            return Err(format!(
                "{:?} is not a 3-D tensor with one unit dim",
                t.dims
            ));
        }
        t.dims.retain(|&n| n != 1);
        Ok(())
    }
}

/// One tensor of the split: its declaration and how its bytes are made.
pub struct Planned<S> {
    pub decl: TensorDecl,
    pub make: Make<S>,
}

/// How a planned tensor's bytes are made.
pub enum Make<S> {
    /// The mapped tensor, from its sources as the plan places them.
    Tensor(Mapped<S>),
    /// The `.scale` beside the tensor `of`: its tensor scales, one a source for a stack.
    Scale { of: String },
    /// The values the map gives ([`FolderMap::constants`]); no folder tensor is a source.
    Constant(Constant),
}

/// The folder as both readers take it: its config, its tensors, the quantization plan, the
/// planned tensors, the header's keys and serving's tokenizer.
pub struct Read<M: FolderMap> {
    pub checkpoint: M,
    pub folder: Folder,
    pub plan: Plan,
    pub planned: Vec<Planned<M::Step>>,
    /// Each folder tensor the map skipped, with why.
    pub skipped: BTreeMap<String, String>,
    pub kvs: Vec<(String, Value)>,
    /// `None` for a folder that holds none ([`FolderMap::speaks`]).
    pub tokenizer: Option<tokenizer::Tokenizer>,
}

/// A folder's plan whose shards are not all there ([`read_staged`]): [`Read`] with no folder, as
/// the folder it was planned from holds headers and no tensor bytes.
pub struct Staged<M: FolderMap> {
    pub checkpoint: M,
    pub plan: Plan,
    pub planned: Vec<Planned<M::Step>>,
    pub skipped: BTreeMap<String, String>,
    pub kvs: Vec<(String, Value)>,
    /// `None` for a folder that holds none ([`FolderMap::speaks`]).
    pub tokenizer: Option<tokenizer::Tokenizer>,
}

/// [`read_with`] for a folder whose shards are not all there: the plan is read from `shell`, a
/// folder of header-only shards ([`crate::follow::Follow::plan`]) beside the config, and the
/// tokenizer from `dir`.
pub fn read_staged<M: FolderMap>(
    dir: &Path,
    shell: &Path,
    q8: bool,
    options: &Options,
) -> Result<Staged<M>, Error> {
    let Folded {
        checkpoint,
        plan,
        planned,
        skipped,
        kvs,
        ..
    } = fold_with::<M>(shell, &read_config(dir)?, q8, options.made(), options)?;
    let (kvs, tokenizer) = split_keys(dir, &checkpoint, kvs)?;
    Ok(Staged {
        checkpoint,
        plan,
        planned,
        skipped,
        kvs,
        tokenizer,
    })
}

/// The config of a Mistral consolidated folder, which has it where Hugging Face has `config.json`.
pub const PARAMS: &str = "params.json";

/// A folder's config, read.
pub(crate) fn read_config(dir: &Path) -> Result<Json, Error> {
    let config = dir.join("config.json");
    let params = dir.join(PARAMS);
    if !config.exists() && params.exists() {
        return crate::arch::mistral5::from_params(read_json(&params)?);
    }
    read_json(&config)
}

/// The JSON file at `path`, read; a file that cannot be read or parsed is refused by its path.
pub(crate) fn read_json(path: &Path) -> Result<Json, Error> {
    std::fs::read(path)
        .map_err(|e| e.to_string())
        .and_then(|b| serde_json::from_slice(&b).map_err(|e| e.to_string()))
        .map_err(|e| Error::Refused(format!("{}: {e}", path.display())))
}

/// The folder read up to its tokenizer: what both [`read`] and [`open`] build on.
struct Folded<M: FolderMap> {
    checkpoint: M,
    folder: Folder,
    plan: Plan,
    planned: Vec<Planned<M::Step>>,
    skipped: BTreeMap<String, String>,
    /// The map's keys, not yet the tokenizer's.
    kvs: Vec<(String, Value)>,
}

/// What a load asks of the matrices a map reads as Q8_0 ([`open_for`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ask {
    /// Each one stored BF16 or F32 is written as Q8_0 ([`read`]'s `q8`); else it stays as stored.
    pub q8: bool,
    /// The card has FP8 products: an FP8 one keeps its values where the map's body reads them
    /// ([`FolderMap::for_fp8`]).
    pub fp8: bool,
    /// The card's kernels read MXFP6: the matrices a decode step reads are fitted to it where the
    /// map says so ([`FolderMap::for_six`]), else to the map's eight-bit words.
    pub six: bool,
}

impl Ask {
    /// `map` as this load asks for it.
    fn of<M: FolderMap>(self, map: M) -> M {
        let map = if self.fp8 { map.for_fp8() } else { map };
        if self.six { map.for_six() } else { map }
    }
}

/// What a `prepare` run asks of the split beyond the folder's own plan.
#[derive(Default)]
pub struct Options {
    /// The architecture word the header is written under, in place of the folder's own.
    pub arch: Option<String>,
    /// The tensors the split holds.
    pub select: Select,
    /// The split is the quantizer's source (`--hf`), not a file for a card site: a matrix stored
    /// F32 stays F32, which the quantizer rewrites into its file type, where `prepare` refuses it
    /// without `BLOOMERY_PREPARE_Q8=1` ([`Keep::Source`]).
    pub source: bool,
}

impl Options {
    /// The keep of a split every tensor of which is made.
    fn made(&self) -> Keep {
        if self.source {
            Keep::Source
        } else {
            Keep::Made
        }
    }
}

fn fold_with<M: FolderMap>(
    dir: &Path,
    config: &Json,
    q8: bool,
    keep: Keep,
    options: &Options,
) -> Result<Folded<M>, Error> {
    let checkpoint = M::parse(config)?;
    let checkpoint = match &options.arch {
        Some(word) => checkpoint.with_arch(word)?,
        None => checkpoint,
    };
    fold(dir, checkpoint, q8, keep, &options.select)
}

/// [`fold_with`] past its config, which the map `checkpoint` is the reading of.
fn fold<M: FolderMap>(
    dir: &Path,
    checkpoint: M,
    q8: bool,
    keep: Keep,
    select: &Select,
) -> Result<Folded<M>, Error> {
    let folder = Folder::open(dir)?;
    let entries: Vec<(String, Dtype, Vec<usize>)> = folder
        .names()
        .map(|n| {
            folder
                .raw(n)
                .map(|r| (n.to_string(), r.dtype, r.shape.to_vec()))
        })
        .collect::<Result<_, _>>()?;
    let Planning {
        plan,
        planned,
        skipped,
    } = plan_tensors(
        &checkpoint,
        &checkpoint.quant_config(dir)?,
        &entries,
        q8,
        keep,
    )?;
    let planned = select.apply(planned)?;
    let kvs = checkpoint.header(
        &planned
            .iter()
            .map(|p| (p.decl.name.as_str(), p.decl.dims.as_slice()))
            .collect::<Vec<_>>(),
        &folder,
    )?;
    Ok(Folded {
        checkpoint,
        folder,
        plan,
        planned,
        skipped,
        kvs,
    })
}

/// The map's keys `kvs` with the folder's tokenizer keys added, and serving's tokenizer built from
/// them and checked against Hugging Face's ([`served_as_hf`]); a folder with `tekken.json` and no
/// `tokenizer.json` is read as Mistral's file ([`tekken_tokenized`]).
fn tokenized<M: FolderMap>(
    dir: &Path,
    checkpoint: &M,
    mut kvs: Vec<(String, Value)>,
) -> Result<(Vec<(String, Value)>, tokenizer::Tokenizer), Error> {
    if !checkpoint.speaks() {
        return Err(Error::Refused(format!(
            "{}: a draft's folder, whose ids are its target's: it holds no tokenizer and is no model to \
             open; bloomery-quantize --hf writes the draft's file of it",
            dir.display()
        )));
    }
    if !dir.join("tokenizer.json").exists() && dir.join("tekken.json").exists() {
        return tekken_tokenized(dir, checkpoint.vocab().size(), kvs);
    }
    let vocab = hf::vocab::keys(dir, checkpoint.vocab())?;
    kvs.extend(vocab.keys.iter().cloned());
    let tokenizer = served_as_hf(&kvs, &vocab)?;
    Ok((kvs, tokenizer))
}

/// A split's keys, and the tokenizer they build where the folder holds one.
type SplitKeys = (Vec<(String, Value)>, Option<tokenizer::Tokenizer>);

/// [`tokenized`] for a split written of the folder, with the publisher's sampling defaults
/// ([`hf::generation::sampling`]) where the tokenizer's row gave none of its own
/// ([`tekken_tokenized`]). A folder that holds no tokenizer ([`FolderMap::speaks`]) gives its split
/// the map's keys alone.
fn split_keys<M: FolderMap>(
    dir: &Path,
    checkpoint: &M,
    kvs: Vec<(String, Value)>,
) -> Result<SplitKeys, Error> {
    if !checkpoint.speaks() {
        return Ok((kvs, None));
    }
    let (mut kvs, tokenizer) = tokenized(dir, checkpoint, kvs)?;
    if !kvs.iter().any(|(k, _)| k.starts_with("general.sampling.")) {
        kvs.extend(hf::generation::sampling(dir)?);
    }
    Ok((kvs, Some(tokenizer)))
}

/// A folder whose vocabulary is Mistral's `tekken.json`, which ships with no `tokenizer.json`, no
/// chat template and no sampling defaults: the file's own keys ([`tokenizer::Tekken`]), then the
/// model's row for what the folder lacks (`models::mistral5::header_keys`: the template of
/// tokenizer version `v15` and the card's sampling). Hugging Face has no tokenizer to check
/// serving's against here; the reader checks the tokenizer it built against the file's own counts
/// and special ids ([`tokenizer::Tekken::tokenizer`]), and this checks the file's size against the
/// `vocab_size` the folder's config names, so an embedding row without a token or a token without
/// an embedding row is refused by name.
fn tekken_tokenized(
    dir: &Path,
    vocab_size: u32,
    mut kvs: Vec<(String, Value)>,
) -> Result<(Vec<(String, Value)>, tokenizer::Tokenizer), Error> {
    use model::arch::models::mistral5;
    let path = dir.join("tekken.json");
    let refused = |what: String| Error::Refused(format!("{}: {what}", path.display()));
    let file = tokenizer::Tekken::read_file(&path).map_err(|e| refused(e.to_string()))?;
    if file.version() != mistral5::TEKKEN_VERSION {
        return Err(refused(format!(
            "tokenizer version {:?}; the chat template of this build is {:?}'s",
            file.version(),
            mistral5::TEKKEN_VERSION
        )));
    }
    let tokenizer = file.tokenizer().map_err(|e| refused(e.to_string()))?;
    if tokenizer.n_vocab() as u64 != u64::from(vocab_size) {
        return Err(refused(format!(
            "{} tokens, and the folder's vocab_size is {vocab_size}",
            tokenizer.n_vocab()
        )));
    }
    let added: Vec<_> = file
        .keys()
        .iter()
        .cloned()
        .chain(mistral5::header_keys())
        .collect();
    if let Some((key, _)) = added
        .iter()
        .find(|(k, _)| kvs.iter().any(|(have, _)| have == k))
    {
        return Err(refused(format!("the folder's header already has {key}")));
    }
    kvs.extend(added);
    Ok((kvs, tokenizer))
}

/// The folder `dir` read and checked as the map `M` reads it: `config.json`, its tensors placed
/// by its quantization config and planned for the split `prepare` writes ([`plan_tensors`],
/// [`Keep::Made`], `q8` as there), the header's keys
/// (the model's, the tokenizer's and a cut folder's fixture keys), and serving's tokenizer built
/// from them and checked against Hugging Face's ([`served_as_hf`]).
pub fn read<M: FolderMap>(dir: &Path, q8: bool) -> Result<Read<M>, Error> {
    read_with(dir, q8, &Options::default())
}

/// [`read`] with the architecture word and the tensor selection of `options`: the split of a
/// folder written under another word, or holding some of its tensors.
pub fn read_with<M: FolderMap>(dir: &Path, q8: bool, options: &Options) -> Result<Read<M>, Error> {
    let Folded {
        checkpoint,
        folder,
        plan,
        planned,
        skipped,
        kvs,
    } = fold_with::<M>(dir, &read_config(dir)?, q8, options.made(), options)?;
    let (mut kvs, tokenizer) = split_keys(dir, &checkpoint, kvs)?;
    kvs.extend(fixture_keys(dir)?);
    Ok(Read {
        checkpoint,
        folder,
        plan,
        planned,
        skipped,
        kvs,
        tokenizer,
    })
}

/// The `bloomery.fixture.` keys of a cut folder (`fixture cut`), which the split written from the
/// folder carries so that the fixture tier reads the file as the fixture it is
/// ([`refset::fixture::folder_values`]); none for a folder that holds none. The keys of a folder
/// opened for a load ([`open`]) stay out of its header: the load reads them from the folder.
fn fixture_keys(dir: &Path) -> Result<Vec<(String, Value)>, Error> {
    refset::fixture::folder_values(dir)
        .map_err(|e| Error::Refused(format!("{}: {e}", dir.display())))
}

/// A folder as a load opens it ([`open`]).
pub struct Opened {
    /// The header `prepare` writes as its split's first shard, with every tensor of the split and
    /// the place of each ([`gguf::Place`]): the tensors the host reads where the folder stores
    /// them are readable through it, every other tensor is read through the part source.
    pub header: Split,
    /// The draft's header, borrowing the target's embedding and head ([`FolderMap::draft`]):
    /// `None` for a folder that holds no draft, and the draft's refusal for one the map does not
    /// read, which refuses the draft alone.
    pub draft: Result<Option<Split>, Error>,
    /// Every tensor of the header but the row tables and the `.scale` tensors, whose scales each
    /// part carries, and the draft's tensors when the draft reads them.
    pub source: part::Checkpoint,
    /// The row tables read where the folder stores them, by header name.
    pub rows: BTreeMap<String, StoredRows>,
    /// Each folder tensor the map skipped, with why.
    pub skipped: BTreeMap<String, String>,
    /// The line a load prints for a part it leaves off ([`FolderMap::off`]).
    pub off: Option<String>,
    /// Serving's tokenizer, checked against Hugging Face's.
    pub tokenizer: tokenizer::Tokenizer,
}

/// The folder `dir` opened for a load, every part in its stored format (no Q8_0 rewrite), by the
/// map its config's `model_type` names: a type no map reads is refused by name. Any refusal of
/// the map, of [`plan_tensors`] or of the places its tensors ask for ([`open_as`]) is the
/// folder's.
pub fn open(dir: &Path) -> Result<Opened, Error> {
    open_with(dir, false)
}

/// [`open`], with each BF16 or F32 matrix the map reads as Q8_0 written as Q8_0 at load where
/// `q8` asks ([`read`]'s `q8`), and every other part in its stored format.
pub fn open_with(dir: &Path, q8: bool) -> Result<Opened, Error> {
    open_for(
        dir,
        Ask {
            q8,
            ..Ask::default()
        },
    )
}

/// [`open`], the matrices a map reads as Q8_0 written as `ask` says.
pub fn open_for(dir: &Path, ask: Ask) -> Result<Opened, Error> {
    let config = read_config(dir)?;
    (map_of(&config, &dir.display())?.open)(dir, &config, ask)
}

/// The `general.architecture` the header of a folder whose `config.json` holds `config` names,
/// read from the config by the map [`open`] would pick ([`FolderMap::architecture`]).
pub fn architecture(config: &[u8]) -> Result<&'static str, Error> {
    let config: Json =
        serde_json::from_slice(config).map_err(|e| Error::Refused(format!("config.json: {e}")))?;
    (map_of(&config, &"config.json")?.architecture)(&config)
}

/// [`architecture`] of a Mistral consolidated folder, whose [`PARAMS`] holds `params`.
pub fn architecture_of_params(params: &[u8]) -> Result<&'static str, Error> {
    let params: Json =
        serde_json::from_slice(params).map_err(|e| Error::Refused(format!("{PARAMS}: {e}")))?;
    let config = crate::arch::mistral5::from_params(params)?;
    (map_of(&config, &PARAMS)?.architecture)(&config)
}

/// The architecture the map `M` reads `config` as ([`architecture`]).
pub fn architecture_as<M: FolderMap>(config: &Json) -> Result<&'static str, Error> {
    Ok(M::parse(config)?.architecture())
}

/// The row of [`crate::arch::MAPS`] that reads a folder whose config is `config`, by its
/// `model_type`; `at` names the folder in a refusal.
fn map_of(
    config: &Json,
    at: &dyn std::fmt::Display,
) -> Result<&'static crate::arch::MapRow, Error> {
    let model_type =
        model_type_of(config).ok_or_else(|| format!("{at}: config.json names no model_type"))?;
    crate::arch::MAPS
        .iter()
        .find(|row| row.model_types.contains(&model_type))
        .ok_or_else(|| {
            let known: Vec<&str> = crate::arch::MAPS
                .iter()
                .flat_map(|row| row.model_types.iter().copied())
                .collect();
            format!("{at}: model_type {model_type:?} has no folder map; the maps read {known:?}")
                .into()
        })
}

/// The model type of the folder `dir`'s `config.json`, which [`open`] picks its map by.
pub fn model_type(dir: &Path) -> Result<String, Error> {
    let config = read_config(dir)?;
    model_type_of(&config)
        .map(str::to_string)
        .ok_or_else(|| format!("{}: config.json names no model_type", dir.display()).into())
}

/// The key a DSpark bundle's config has: the draft's own weights beside a copy of its target's config.
pub(crate) const BUNDLE: &str = "dspark_bundle_format";

/// `config.json`'s model type: the top level's, else `text_config`'s. A draft's bundle ([`BUNDLE`]) names its
/// target's there, so its own is the architecture its `dspark_config` names.
fn model_type_of(config: &Json) -> Option<&str> {
    if config.get(BUNDLE).is_some() {
        return config.pointer("/dspark_config/architectures/0")?.as_str();
    }
    config
        .get("model_type")
        .or_else(|| config.get("text_config")?.get("model_type"))?
        .as_str()
}

/// The folder `dir`, whose config is `config`, opened as the map `M` reads it ([`open_for`], `ask`
/// as there), and the draft it holds ([`FolderMap::draft`]). Any refusal of [`read`] or of the
/// places the map's tensors ask for is the folder's; one of the draft is the draft's, held in
/// [`Opened::draft`].
pub fn open_as<M: FolderMap>(dir: &Path, config: &Json, ask: Ask) -> Result<Opened, Error> {
    let checkpoint = ask.of(M::parse(config)?);
    let Folded {
        checkpoint,
        folder,
        plan,
        planned,
        skipped,
        kvs,
    } = fold(dir, checkpoint, ask.q8, Keep::InPlace, &Select::default())?;
    let (kvs, tokenizer) = tokenized(dir, &checkpoint, kvs)?;
    let Assembled {
        header,
        draft,
        source,
        rows,
    } = assemble(
        &checkpoint,
        dir,
        (folder, plan, planned),
        &kvs,
        scales::store().as_deref(),
    )?;
    let off = checkpoint.off(&skipped);
    Ok(Opened {
        header,
        draft,
        source,
        rows,
        skipped,
        off,
        tokenizer,
    })
}

/// A folder opened for a reader of weights alone: [`Opened`] without its tokenizer, for a folder whose tokenizer file no reader
/// takes yet (a Mistral `tekken.json`) or that has none (a cut fixture). The header, the part source and the row tables are the
/// ones [`open`] builds: only [`tokenized`] is left out, so the header carries the map's keys and not the vocabulary's.
pub struct OpenedHeader {
    /// [`Opened::header`].
    pub header: Split,
    /// [`Opened::source`].
    pub source: part::Checkpoint,
    /// [`Opened::rows`].
    pub rows: BTreeMap<String, StoredRows>,
    /// [`Opened::skipped`].
    pub skipped: BTreeMap<String, String>,
}

/// The folder `dir` opened as the map `M` reads it, with no tokenizer read ([`OpenedHeader`]); `ask` as in [`open_for`]. Any
/// refusal of the map, of [`plan_tensors`] or of the places its tensors ask for is the folder's.
pub fn open_untokenized<M: FolderMap>(dir: &Path, ask: Ask) -> Result<OpenedHeader, Error> {
    let checkpoint = ask.of(M::parse(&read_config(dir)?)?);
    let Folded {
        checkpoint,
        folder,
        plan,
        planned,
        skipped,
        kvs,
    } = fold(dir, checkpoint, ask.q8, Keep::InPlace, &Select::default())?;
    let Assembled {
        header,
        source,
        rows,
        ..
    } = assemble(
        &checkpoint,
        dir,
        (folder, plan, planned),
        &kvs,
        scales::store().as_deref(),
    )?;
    Ok(OpenedHeader {
        header,
        source,
        rows,
        skipped,
    })
}

/// The plan of an opened folder, a line each: the header's tensors and bytes by where a load reads
/// them and by type, and the folder tensors the map skipped by reason. Every map prints its plan
/// through this one function, so a new map's folder needs no printing of its own.
pub fn plan_lines(header: &Split, skipped: &BTreeMap<String, String>) -> Vec<String> {
    let mut total = (0usize, 0u64);
    let mut by_place = [
        ("read in place from the folder's files", (0usize, 0u64)),
        ("stacks of matrices read in place", (0, 0)),
        ("made at load from the folder's tensors", (0, 0)),
        ("with no place", (0, 0)),
    ];
    let mut by_type: BTreeMap<u32, (usize, u64)> = BTreeMap::new();
    let tally = |(n, bytes): &mut (usize, u64), nbytes: u64| {
        *n += 1;
        *bytes += nbytes;
    };
    for (_, t) in header.iter_tensors() {
        tally(&mut total, t.nbytes);
        tally(by_type.entry(t.ty.as_u32()).or_default(), t.nbytes);
        let place = match header.place(&t.name) {
            Some(Place::File { .. } | Place::Runs { .. }) => 0,
            Some(Place::Stack { .. }) => 1,
            Some(Place::Made) => 2,
            None => 3,
        };
        tally(&mut by_place[place].1, t.nbytes);
    }
    let mut lines = vec![format!(
        "{}: {} tensors, {} bytes; {} folder tensors skipped",
        header.architecture().unwrap_or("no architecture"),
        total.0,
        total.1,
        skipped.len()
    )];
    for (label, (n, bytes)) in by_place.into_iter().filter(|(_, (n, _))| *n > 0) {
        lines.push(format!("{n} tensors, {bytes} bytes {label}"));
    }
    for (&id, &(n, bytes)) in &by_type {
        let name = GgmlType::from_u32(id)
            .name()
            .map_or_else(|| format!("type {id}"), str::to_string);
        lines.push(format!("{n} tensors, {bytes} bytes of {name}"));
    }
    let mut reasons: BTreeMap<&str, usize> = BTreeMap::new();
    for why in skipped.values() {
        *reasons.entry(why).or_default() += 1;
    }
    for (why, n) in reasons {
        lines.push(format!("skipped {n} folder tensors: {why}"));
    }
    lines
}

/// What [`open_as`] builds of a folder's planned tensors, before the tokenizer.
struct Assembled {
    header: Split,
    draft: Result<Option<Split>, Error>,
    source: part::Checkpoint,
    rows: BTreeMap<String, StoredRows>,
}

/// Where a planned tensor is read before its file's index is known.
enum Spot {
    Made,
    File(PathBuf, std::ops::Range<u64>),
    Stack {
        codes_in: Vec<PathBuf>,
        codes_at: Vec<u64>,
        scales_in: Vec<PathBuf>,
        scales_at: Vec<u64>,
        codes_per: u64,
        scales_per: u64,
        layout: StackLayout,
        scales: Vec<f32>,
    },
}

/// The located header, the draft, the part source and the row tables of the folder `dir`'s
/// planned tensors, its compressed block scales read back into the scale store `store`
/// ([`scales`]).
fn assemble<M: FolderMap>(
    checkpoint: &M,
    dir: &Path,
    (folder, plan, planned): (Folder, Plan, Vec<Planned<M::Step>>),
    kvs: &[(String, Value)],
    store: Option<&Path>,
) -> Result<Assembled, Error> {
    let layout = Layout::new(kvs, planned.iter().map(|p| p.decl.clone()).collect())?;
    let mut wanted = scales::Wanted::new(dir, store)?;
    let mut spots = Vec::with_capacity(planned.len());
    let mut made = BTreeMap::new();
    let mut constants = BTreeMap::new();
    let mut rows = BTreeMap::new();
    for Planned { decl, make } in planned {
        let m = match make {
            Make::Tensor(m) => m,
            Make::Constant(c) => {
                constants.insert(decl.name.clone(), c);
                spots.push(Spot::Made);
                continue;
            }
            Make::Scale { .. } => {
                spots.push(Spot::Made);
                continue;
            }
        };
        if m.role == Use::Rows {
            rows.insert(decl.name.clone(), table_rows(&folder, &plan, &decl, &m)?);
            spots.push(Spot::Made);
            continue;
        }
        spots.push(match m.origin {
            Origin::Made => Spot::Made,
            Origin::File(_) => {
                let (file, range) = folder.file_range(&m.sources[0])?;
                Spot::File(file, range)
            }
            Origin::Stack { layout, .. } => {
                stack_in_place(&folder, &plan, &decl, &m, layout, &mut wanted)?
            }
        });
        let step = checkpoint.mover(&decl.name, &m.steps);
        made.insert(
            decl.name,
            Made {
                sources: m.sources,
                role: m.role,
                dims: m.dims,
                step,
            },
        );
    }
    let pending_path = wanted.path.clone();
    // Keep the lock until the header maps this cache generation.
    let (decoded, scale_lock) = wanted.open()?.unzip();
    let decoded_path = decoded.as_ref().map(|d| d.path().to_path_buf());
    if let (Some(pending), Some(decoded)) = (pending_path, decoded_path.as_ref()) {
        for spot in &mut spots {
            if let Spot::Stack { scales_in, .. } = spot {
                for file in scales_in {
                    if *file == pending {
                        file.clone_from(decoded);
                    }
                }
            }
        }
    }
    let used: BTreeSet<&PathBuf> = spots
        .iter()
        .flat_map(|s| match s {
            Spot::Made => Vec::new(),
            Spot::File(file, _) => vec![file],
            Spot::Stack {
                codes_in,
                scales_in,
                ..
            } => codes_in.iter().chain(scales_in).collect(),
        })
        .collect();
    // The scale store follows the folder shards.
    let mut files: Vec<PathBuf> = used
        .into_iter()
        .filter(|f| decoded_path.as_ref() != Some(*f))
        .cloned()
        .collect();
    if !files.is_empty() {
        let first = first_shard(&folder)?;
        if !files.contains(&first) {
            files.push(first);
        }
        files.sort();
    }
    files.extend(decoded_path);
    let index = |file: &PathBuf| {
        files
            .iter()
            .position(|f| f == file)
            .ok_or_else(|| format!("{} is no shard", file.display()))
    };
    let indices = |runs: Vec<PathBuf>| runs.iter().map(index).collect::<Result<Vec<_>, _>>();
    let places = spots
        .into_iter()
        .map(|spot| {
            Ok(match spot {
                Spot::Made => Place::Made,
                Spot::File(file, range) => Place::File {
                    shard: index(&file)?,
                    range,
                },
                Spot::Stack {
                    codes_in,
                    codes_at,
                    scales_in,
                    scales_at,
                    codes_per,
                    scales_per,
                    layout,
                    scales,
                } => Place::Stack {
                    codes_in: indices(codes_in)?,
                    codes_at,
                    scales_in: indices(scales_in)?,
                    scales_at,
                    codes_per,
                    scales_per,
                    layout,
                    scales,
                },
            })
        })
        .collect::<Result<Vec<_>, Error>>()?;
    let path = files.first().cloned().unwrap_or_else(|| dir.to_path_buf());
    let header = Split::located(path.clone(), &layout, &files, places)?;
    drop(scale_lock);
    let draft = checkpoint
        .draft(&path, &folder, &plan, kvs)
        .and_then(|drafted| {
            let Some((draft, tensors)) = drafted else {
                return Ok(None);
            };
            let mut parts = BTreeMap::new();
            for Planned { decl, make } in tensors {
                let m = match make {
                    Make::Tensor(m) => m,
                    Make::Scale { .. } => continue,
                    Make::Constant(_) => {
                        return Err(refuse(&decl.name, "a draft's constant is not read"));
                    }
                };
                if m.role == Use::Rows {
                    return Err(refuse(&decl.name, "a draft's row table is not read"));
                }
                let step = checkpoint.mover(&decl.name, &m.steps);
                parts.insert(
                    decl.name,
                    Made {
                        sources: m.sources,
                        role: m.role,
                        dims: m.dims,
                        step,
                    },
                );
            }
            made.extend(parts);
            Ok(Some(draft))
        });
    Ok(Assembled {
        header,
        draft,
        source: part::Checkpoint::new(folder, plan, made)?
            .with_constants(constants)
            .with_scales(decoded),
        rows,
    })
}

/// The folder's first shard file by name: the one that names a located split of it.
fn first_shard(folder: &Folder) -> Result<PathBuf, Error> {
    let mut first: Option<PathBuf> = None;
    for name in folder.names() {
        let (file, _) = folder.file_range(name)?;
        if first.as_ref().is_none_or(|f| file < *f) {
            first = Some(file);
        }
    }
    first.ok_or_else(|| {
        "a folder of no tensor has no first shard"
            .to_string()
            .into()
    })
}

/// The name of the `.scale` tensor beside the tensor `name`.
fn scale_name(name: &str) -> String {
    format!("{}.scale", name.strip_suffix(".weight").unwrap_or(name))
}

/// The stack `decl`, mapped as `m`, where `folder` stores it: each expert's code plane and its
/// block-scale plane, two runs wherever the folder keeps them, each in its own shard
/// ([`StackLayout::Planes`]), with the expert's tensor scale, the factor its results are
/// multiplied by (none for OCP's MXFP4, which has no tensor scale); a block scale stored
/// compressed is the plain one `wanted` places in the scale store. Every code plane has the
/// stack's size, and every block-scale plane.
fn stack_in_place<S>(
    folder: &Folder,
    plan: &Plan,
    decl: &TensorDecl,
    m: &Mapped<S>,
    layout: StackLayout,
    wanted: &mut scales::Wanted,
) -> Result<Spot, Error> {
    let name = &decl.name;
    if layout != StackLayout::Planes {
        return Err(
            format!("{name}: a folder keeps a stack's matrices as planes, not {layout:?}").into(),
        );
    }
    let get = |n: &str| folder.raw(n);
    // One source whose stored leading axis is the experts: an MLX expert stack, whose code and
    // block-scale planes are one 3-D tensor each and whose per-expert scales the placed format
    // reads ([`modelopt::mlx_expert_planes`]).
    if let [source] = m.sources.as_slice()
        && folder
            .raw(source)
            .map(|r| r.shape.len() == 3)
            .unwrap_or(false)
    {
        return mlx_stack_in_place(folder, plan, m, source, layout);
    }
    let (mut codes_in, mut codes_at) = (Vec::new(), Vec::new());
    let (mut scales_in, mut scales_at) = (Vec::new(), Vec::new());
    let mut scales = Vec::with_capacity(m.sources.len());
    let mut per: Option<(u64, u64)> = None;
    for (source, placed) in m.placed(plan)? {
        let (scale, scale_file, planes) = if placed.format == Format::Mxfp4 {
            let block_scale = modelopt::mxfp4_rows_scale(&get, source, placed)?;
            let (file, planes) = folder.file_range(block_scale)?;
            (None, file, planes)
        } else if placed.format == placed.format.decoded() {
            let (scale, block_scale) = modelopt::nvfp4_rows_scale(&get, source, placed)?;
            let (file, planes) = folder.file_range(block_scale)?;
            (Some(scale), file, planes)
        } else {
            let (scale, file, planes) = wanted.push(folder, source, placed)?;
            (Some(scale), file, planes)
        };
        let (codes_file, codes) = folder.file_range(source)?;
        let sizes = (codes.end - codes.start, planes.end - planes.start);
        if let Some(of) = per.filter(|&of| of != sizes) {
            return Err(format!(
                "{source}: codes of {} bytes and block scales of {} bytes, the stack's {} and {}",
                sizes.0, sizes.1, of.0, of.1
            )
            .into());
        }
        per = Some(sizes);
        codes_in.push(codes_file);
        codes_at.push(codes.start);
        scales_in.push(scale_file);
        scales_at.push(planes.start);
        scales.extend(scale);
    }
    let Some((codes_per, scales_per)) = per else {
        return Err(format!("{name}: a stack of no matrix").into());
    };
    Ok(Spot::Stack {
        codes_in,
        codes_at,
        scales_in,
        scales_at,
        codes_per,
        scales_per,
        layout,
        scales,
    })
}

/// [`stack_in_place`]'s one-tensor arm: the stack `decl`, mapped as `m` to the one source
/// `source` whose stored leading axis is its experts — an MLX expert stack, its code plane and
/// block-scale plane one 3-D tensor each, read expert after expert at `experts · rows` runs, with
/// the per-expert multipliers its placed format reads. The header's type names the values a row
/// holds, and the stack's dims the stored geometry: `[k, rows, experts]` of `k` the values the
/// format's words hold.
fn mlx_stack_in_place<S>(
    folder: &Folder,
    plan: &Plan,
    m: &Mapped<S>,
    source: &str,
    layout: StackLayout,
) -> Result<Spot, Error> {
    let placed = place(plan, source)?;
    let experts = modelopt::mlx_expert_planes(&|n| folder.raw(n), source, placed)?;
    if m.dims
        != [
            experts.k as u64,
            experts.rows as u64,
            experts.experts as u64,
        ]
    {
        return Err(refuse(
            source,
            format!(
                "the header's dims {:?} are not the stored [k, rows, experts] [{}, {}, {}]",
                m.dims, experts.k, experts.rows, experts.experts
            ),
        ));
    }
    let raw = folder.raw(source)?;
    let &[_, rows, words] = raw.shape else {
        return Err(refuse(source, "is not a 3-D expert plane"));
    };
    let groups = experts.k
        / match placed.format {
            Format::MlxNvfp4 => 16,
            _ => 32,
        };
    let (codes_file, codes) = folder.file_range(source)?;
    let (scales_file, scales) = folder.file_range(experts.block)?;
    let (codes_per, scales_per) = ((rows * words * 4) as u64, (rows * groups) as u64);
    let at = |run: std::ops::Range<u64>, per: u64| {
        (0..experts.experts as u64).map(move |e| run.start + e * per)
    };
    Ok(Spot::Stack {
        codes_in: vec![codes_file; experts.experts],
        codes_at: at(codes, codes_per).collect(),
        scales_in: vec![scales_file; experts.experts],
        scales_at: at(scales, scales_per).collect(),
        codes_per,
        scales_per,
        layout,
        scales: experts.scales,
    })
}

/// The row table `decl`, mapped as `m`, where `folder` stores it: each part's byte range in its
/// shard. F8 values or NVFP4 codes and block scales stay in their separate
/// stored planes. Each part must have the table's width and tensor scale,
/// and their rows must add up to the table's.
fn table_rows<S>(
    folder: &Folder,
    plan: &Plan,
    decl: &TensorDecl,
    m: &Mapped<S>,
) -> Result<StoredRows, Error> {
    let name = &decl.name;
    let ty = GgmlType::from_u32(decl.type_id);
    // Values per block-scale byte, for the formats that store a plane of block scales.
    let per_scale: Option<u64> = match ty {
        GgmlType::F8E4M3_ROWS => None,
        GgmlType::NVFP4_ROWS => Some(16),
        GgmlType::MXFP8 => Some(32),
        _ => return Err(format!("{name}: {ty} is not F8, NVFP4 or MXFP8 rows").into()),
    };
    let (width, rows) = match decl.dims[..] {
        [width, rows]
            if width > 0 && rows > 0 && size_of(decl.type_id, &decl.dims) == Some(decl.nbytes) =>
        {
            (width, rows)
        }
        _ => return Err(format!("{name}: dims {:?} are not a table's", decl.dims).into()),
    };
    let get = |n: &str| folder.raw(n);
    let mut scale: Option<f32> = None;
    let mut runs = Vec::with_capacity(m.sources.len());
    let mut scale_runs = Vec::new();
    let divisor = if ty == GgmlType::NVFP4_ROWS { 2 } else { 1 };
    let mut held = 0u64;
    for (source, placed) in m.placed(plan)? {
        let s = match ty {
            GgmlType::NVFP4_ROWS => {
                let (s, block_scale) = modelopt::nvfp4_rows_scale(&get, source, placed)?;
                scale_runs.push(folder.file_range(block_scale)?);
                s
            }
            GgmlType::MXFP8 => {
                let block_scale = modelopt::mxfp8_rows_scale(&get, source, placed)?;
                scale_runs.push(folder.file_range(block_scale)?);
                1.0
            }
            _ => modelopt::fp8_rows_scale(&get, source, placed)?.0,
        };
        if let Some(t) = scale.filter(|&t| t != s) {
            return Err(format!("{source}: tensor scale {s}, the table's {t}").into());
        }
        scale = Some(s);
        let shape = folder.raw(source)?.shape;
        let &[part_rows, columns] = shape else {
            return Err(format!("{source}: shape {shape:?} is not a table part's").into());
        };
        let part_width = (columns as u64)
            .checked_mul(divisor)
            .ok_or_else(|| format!("{source}: row width overflow"))?;
        if part_width != width {
            return Err(
                format!("{source}: rows of {part_width} values, the table's {width}").into(),
            );
        }
        held = held
            .checked_add(part_rows as u64)
            .ok_or_else(|| format!("{name}: row count overflow"))?;
        runs.push(folder.file_range(source)?);
    }
    if held != rows {
        return Err(format!("{name}: its parts hold {held} rows, the table {rows}").into());
    }
    Ok(StoredRows {
        values: StoredPlane {
            row_bytes: width / divisor,
            runs,
        },
        block_scales: per_scale.map(|n| StoredPlane {
            row_bytes: width / n,
            runs: scale_runs,
        }),
        scale: scale.ok_or_else(|| format!("{name}: a table of no parts"))?,
    })
}

/// What [`plan_tensors`] makes of a folder.
pub struct Planning<S> {
    pub plan: Plan,
    pub planned: Vec<Planned<S>>,
    /// Each folder tensor the map skipped, with why.
    pub skipped: BTreeMap<String, String>,
}

/// Whether a tensor stored as `dtype` is the bytes of type `ty`.
fn stored_as(dtype: Dtype, ty: GgmlType) -> bool {
    matches!(
        (dtype, ty),
        (Dtype::Bf16, GgmlType::BF16) | (Dtype::F32, GgmlType::F32) | (Dtype::F16, GgmlType::F16)
    )
}

/// The folder's `entries` (name, dtype, shape) placed by its `config`, and each tensor the map
/// makes of them declared in the type its placed format and role give (or, for a tensor `keep`
/// keeps in place, the type its origin names), its `.scale` beside it where the type
/// reads one. An unquantized matrix the map reads as Q8_0 stays in its stored format unless `q8`
/// asks for the rewrite; F32 matrices need that rewrite. Unquantized expert stacks are
/// unsupported. A folder tensor the map neither reads nor skips is refused by name.
pub fn plan_tensors<M: FolderMap>(
    checkpoint: &M,
    config: &Config,
    entries: &[(String, Dtype, Vec<usize>)],
    q8: bool,
    keep: Keep,
) -> Result<Planning<M::Step>, Error> {
    let plan = quant_config::plan(
        config,
        entries
            .iter()
            .map(|(n, d, s)| (n.as_str(), *d, s.as_slice())),
        |module| checkpoint.module_class(module),
    );
    let logical: Vec<(&str, Vec<usize>)> = entries
        .iter()
        .filter_map(
            |(n, _, s)| match (plan.placed.get(n), plan.refused.contains_key(n)) {
                (Some(p), _) => Some((n.as_str(), p.format.logical(s))),
                (None, true) => Some((n.as_str(), s.clone())),
                (None, false) => None,
            },
        )
        .collect();
    let Mapping {
        tensors: mapped,
        skipped,
    } = checkpoint.map(
        &logical
            .iter()
            .map(|(n, s)| (*n, s.as_slice()))
            .collect::<Vec<_>>(),
    )?;
    let read: HashSet<&str> = mapped
        .values()
        .flat_map(|m| m.sources.iter().map(String::as_str))
        .chain(skipped.keys().map(String::as_str))
        .collect();
    if let Some((name, _)) = logical.iter().find(|(n, _)| !read.contains(n)) {
        return Err(refuse(name, "is neither read nor skipped by the map"));
    }
    let stored: HashMap<&str, (Dtype, &[usize])> =
        if mapped.values().any(|m| m.origin != Origin::Made) {
            entries
                .iter()
                .map(|(n, d, s)| (n.as_str(), (*d, s.as_slice())))
                .collect()
        } else {
            HashMap::new()
        };
    let mut planned = planned_tensors(&plan, mapped, q8, &stored, keep)?;
    for (name, constant) in checkpoint.constants()? {
        let one = planned_constant(&planned, name, constant)?;
        planned.push(one);
    }
    Ok(Planning {
        plan,
        planned,
        skipped,
    })
}

/// Each tensor of `mapped` declared in the type its place in `plan` and its role give (or, for a
/// tensor kept in place, the type its origin names, its source's stored dtype and shape in
/// `stored`), its `.scale` beside it where the type reads one ([`plan_tensors`], `q8` and
/// `keep` as there). A router stored F32 keeps F32 whatever role the map reads it in.
pub fn planned_tensors<S>(
    plan: &Plan,
    mapped: BTreeMap<String, Mapped<S>>,
    q8: bool,
    stored: &HashMap<&str, (Dtype, &[usize])>,
    keep: Keep,
) -> Result<Vec<Planned<S>>, Error> {
    let mut planned = Vec::new();
    for (name, mut m) in mapped {
        let source = &m.sources[0];
        let format = modelopt::format_of(&m.placed(plan)?)?;
        if m.role == Use::Mxfp8Scaled
            && m.placed(plan)?.iter().any(|(_, p)| p.companions.is_empty())
        {
            return Err(refuse(
                source,
                "is read as MXFP8 under a qscale_weight, and none sits beside it",
            ));
        }
        // The scale a BF16 weight was placed with ([`quant_config::plan`]'s `qscale_weight` branch) is read by one role. Any
        // other would write the weight alone and drop its scale: a conversion that looks whole and is not. A fit to MXFP6
        // takes a scale of its own from the master values, on a grid the checkpoint's scale is not of.
        if !matches!(m.role, Use::Mxfp8Scaled | Use::Matrix(Plain::Mxfp6))
            && m.placed(plan)?
                .iter()
                .any(|(_, p)| p.format == Format::Bf16 && !p.companions.is_empty())
        {
            return Err(refuse(
                source,
                "has a qscale_weight beside it, and its role does not read it: the weight alone would be written and the scale dropped",
            ));
        }
        m.role = m.role.of(format);
        // The quantizer rounds the folder's own values: a matrix rounded here for a load
        // ([`Plain::Mxfp8`]) would reach it rounded once already.
        if keep == Keep::Source && m.role == Use::Matrix(Plain::Mxfp8) {
            match format {
                Format::Bf16 => m.role = Use::Matrix(Plain::Bf16),
                Format::F32 => m.role = Use::Matrix(Plain::F32),
                _ => {}
            }
        }
        m.origin = match (keep, m.origin) {
            (Keep::Made | Keep::Source, _) => Origin::Made,
            (Keep::InPlace, Origin::Stack { ty, layout }) => {
                stack_kept_as(format.decoded(), ty, layout)
            }
            (Keep::InPlace, origin) => origin,
        };
        let type_id = match m.origin {
            Origin::Made => {
                if m.role == Use::Matrix(Plain::Q8_0)
                    && matches!(format, Format::Bf16 | Format::F32)
                {
                    if m.dims.len() == 3 {
                        return Err(refuse(
                            source,
                            format!(
                                "{name}: {format} expert stacks are unsupported by the converter"
                            ),
                        ));
                    }
                    if !q8 {
                        if format == Format::F32 {
                            if keep != Keep::Source {
                                return Err(refuse(
                                    source,
                                    format!(
                                        "{name} is stored {format}, a form its card site does not read; {PREPARE_Q8}=1 writes Q8_0"
                                    ),
                                ));
                            }
                            m.role = Use::Matrix(Plain::F32);
                        } else {
                            m.role = Use::Matrix(Plain::Bf16);
                        }
                    }
                }
                if format == Format::F32
                    && (name.ends_with(".ffn_gate_inp.weight")
                        || name.ends_with(".ffn_gate_inp_shexp.weight"))
                {
                    m.role = Use::Matrix(Plain::F32);
                }
                let made = modelopt::type_of(format, m.role).ok_or_else(|| {
                    refuse(
                        source,
                        format!("{format} read as {:?} has no GGUF type here", m.role),
                    )
                })?;
                // MXFP4 rows are the folder's own planes, kept in place: the writer has no made form of
                // them, so a plan that made them would fail at the write.
                if made == GgmlType::MXFP4_ROWS.as_u32() {
                    return Err(refuse(
                        source,
                        format!(
                            "{format} read as {:?} is MXFP4 rows, held in place only: a made tensor has no such form",
                            m.role
                        ),
                    ));
                }
                made
            }
            Origin::File(ty) => kept_file(&name, &m, ty, format, stored)?,
            Origin::Stack { ty, .. } => kept_stack(&name, &m, ty)?,
        };
        let nbytes = size_of(type_id, &m.dims).ok_or_else(|| {
            format!(
                "{name}: dims {:?} are not whole blocks of type {type_id}",
                m.dims
            )
        })?;
        // One tensor scale an expert of a stack — one a source, or the experts of the one-tensor
        // stack a load keeps in place; one for a row table, whatever its parts.
        let scales = GgmlType::from_u32(type_id)
            .reads_scale()
            .then_some(match m.role {
                Use::Rows => 1,
                Use::Matrix(_) | Use::Q8_0 | Use::Fp8Rows | Use::Mxfp8Scaled | Use::Exact => {
                    if m.dims.len() == 3 {
                        m.dims[2] as usize
                    } else {
                        m.sources.len()
                    }
                }
            });
        let decl = TensorDecl {
            name: name.clone(),
            dims: m.dims.clone(),
            type_id,
            nbytes,
        };
        planned.push(Planned {
            decl,
            make: Make::Tensor(m),
        });
        if let Some(n) = scales {
            let n = u64::try_from(n).map_err(|_| format!("{name}: scale count exceeds u64"))?;
            let nbytes = size_of(0, &[n])
                .ok_or_else(|| format!("{name}: scale byte count overflows u64"))?;
            let decl = TensorDecl {
                name: scale_name(&name),
                dims: vec![n],
                type_id: 0,
                nbytes,
            };
            planned.push(Planned {
                decl,
                make: Make::Scale { of: name },
            });
        }
    }
    Ok(planned)
}

/// The constant `name` declared F32 at its dims. A name another tensor of the header has, dims
/// that are empty, hold a zero or do not take as many values as the constant has, and a value
/// that is not finite are refused by name.
fn planned_constant<S>(
    taken: &[Planned<S>],
    name: String,
    constant: Constant,
) -> Result<Planned<S>, Error> {
    if taken.iter().any(|p| p.decl.name == name) {
        return Err(refuse(
            &name,
            "is a constant of the map and a tensor of the folder's",
        ));
    }
    let count = constant
        .dims
        .iter()
        .try_fold(1u64, |n, &d| n.checked_mul(d))
        .filter(|&n| n > 0 && !constant.dims.is_empty());
    if count != Some(constant.values.len() as u64) {
        return Err(refuse(
            &name,
            format!(
                "dims {:?} do not take its {} values",
                constant.dims,
                constant.values.len()
            ),
        ));
    }
    if let Some(v) = constant.values.iter().find(|v| !v.is_finite()) {
        return Err(refuse(&name, format!("the constant holds {v}")));
    }
    let type_id = GgmlType::F32.as_u32();
    let nbytes = size_of(type_id, &constant.dims)
        .ok_or_else(|| format!("{name}: dims {:?} are not whole F32 rows", constant.dims))?;
    Ok(Planned {
        decl: TensorDecl {
            name,
            dims: constant.dims.clone(),
            type_id,
            nbytes,
        },
        make: Make::Constant(constant),
    })
}

/// The type id of the tensor `name`, mapped as `m` to stay in the one file tensor as stored: its
/// bytes read as `ty`, which its stored type, its dims and its role in the part source must all
/// give.
fn kept_file<S>(
    name: &str,
    m: &Mapped<S>,
    ty: GgmlType,
    format: Format,
    stored: &HashMap<&str, (Dtype, &[usize])>,
) -> Result<u32, Error> {
    let [source] = m.sources.as_slice() else {
        return Err(refuse(name, "kept in the file, it has exactly one source"));
    };
    if m.role == Use::Rows {
        return Err(refuse(
            source,
            "a row table is not kept as one run of bytes",
        ));
    }
    if !m.steps.is_empty() {
        return Err(refuse(source, "kept in the file, it has no step"));
    }
    let &(dtype, shape) = stored
        .get(source.as_str())
        .ok_or_else(|| refuse(source, "is not in the folder"))?;
    if !stored_as(dtype, ty) {
        return Err(refuse(
            source,
            format!(
                "is stored {}, not as {ty}: only its stored bytes can stay",
                dtype.name()
            ),
        ));
    }
    if m.dims
        .iter()
        .copied()
        .ne(shape.iter().rev().map(|&d| d as u64))
    {
        return Err(refuse(
            source,
            format!(
                "{shape:?} stored, the header's dims {:?}: the order of its bytes would change",
                m.dims
            ),
        ));
    }
    let type_id = ty.as_u32();
    if modelopt::type_of(format, m.role) != Some(type_id) {
        return Err(refuse(
            source,
            format!(
                "the part source reads {format} as {:?}, not as the {ty} that stays in the file",
                m.role
            ),
        ));
    }
    Ok(type_id)
}

/// The type id of the stack `name`, mapped as `m` to stay in the folder's tensors as stored: one
/// matrix a source, `ty`, or one source whose stored leading axis is its experts (an MLX expert
/// stack, [`stack_in_place`]'s one-tensor arm).
fn kept_stack<S>(name: &str, m: &Mapped<S>, ty: GgmlType) -> Result<u32, Error> {
    if m.role == Use::Rows {
        return Err(refuse(name, "a row table is not kept as a stack"));
    }
    if !m.steps.is_empty() {
        return Err(refuse(name, "kept in place, a stack has no step"));
    }
    if m.dims.len() != 3 || (m.dims[2] != m.sources.len() as u64 && m.sources.len() != 1) {
        return Err(refuse(
            name,
            format!(
                "dims {:?} are not [k, rows, {}], one matrix a source",
                m.dims,
                m.sources.len()
            ),
        ));
    }
    Ok(ty.as_u32())
}

/// Serving's tokenizer, built from the header's keys `kvs`, which must preserve HF's split,
/// rendering, special ids, automatic BOS/EOS and generation stop sets.
pub fn served_as_hf(
    kvs: &[(String, Value)],
    vocab: &hf::vocab::Keys,
) -> Result<tokenizer::Tokenizer, Error> {
    let served = tokenizer::Tokenizer::from_keys(kvs)?;
    let mut split = served.special_tokens().to_vec();
    split.sort_unstable();
    if split != vocab.added {
        return Err(format!(
            "serving splits text on tokens {split:?}, HF on its added tokens {:?}",
            vocab.added
        )
        .into());
    }
    if let Some(id) = vocab.stop.iter().find(|id| !served.eog().contains(id)) {
        return Err(format!(
            "the folder's stop set holds token {id}, where serving does not end generation"
        )
        .into());
    }
    if let Some(id) = served.eog().iter().find(|id| !vocab.stop.contains(id)) {
        return Err(
            format!("serving stops at token {id}, where the folder's stop set continues").into(),
        );
    }
    let expected = |key: &str| vocab.keys.iter().find(|(k, _)| k == key).map(|(_, v)| v);
    let Some(Value::Array(types)) = expected("tokenizer.ggml.token_type") else {
        return Err("HF tokenizer has no tokenizer.ggml.token_type"
            .to_string()
            .into());
    };
    if types.len() != served.n_vocab() {
        return Err("serving vocabulary size differs from HF's"
            .to_string()
            .into());
    }
    for (id, ty) in types.iter().enumerate() {
        let id = u32::try_from(id).map_err(|_| format!("token {id} past u32"))?;
        // A token HF types control (3) is serving's control and one it types unknown (2) is
        // serving's unknown (a SentencePiece vocabulary's unknown piece); nothing else is either,
        // but a plain added token of HF's (typed user-defined, 4) that serving's loader also made
        // control where the reference's names promote it (`<end_of_turn>`, `</s>`: the loader's
        // control bit beside the piece's user-defined one).
        let is = |t: i32| *ty == Value::I32(t);
        let a = served.attr(id).unwrap_or(0);
        let control = a & tokenizer::attr::CONTROL != 0;
        let unknown = a & tokenizer::attr::UNKNOWN != 0;
        let promoted = control
            && is(4)
            && a & tokenizer::attr::USER_DEFINED != 0
            && vocab.plain_added.contains(&id);
        if (control != is(3) && !promoted) || unknown != is(2) {
            return Err(
                format!("serving control/rendering at token {id} differs from HF's").into(),
            );
        }
    }
    // HF splits a text on each of its plain added tokens, so each one's spelling must come out of
    // serving as that one id: split on (typed user-defined) or formed by the vocabulary's own
    // merges (a whitespace-only run piece). `parse_special` is on: a control token written in a
    // text is its id, as HF's plain added token is.
    if !vocab.plain_added.is_empty() {
        let Some(Value::Array(tokens)) = expected("tokenizer.ggml.tokens") else {
            return Err("HF tokenizer has no tokenizer.ggml.tokens"
                .to_string()
                .into());
        };
        for &id in &vocab.plain_added {
            let Some(Value::String(text)) = tokens.get(id as usize) else {
                return Err(
                    format!("HF's plain added token {id} is outside the vocabulary").into(),
                );
            };
            let got = served.encode(text, false, true);
            if got != [id] {
                return Err(format!(
                    "serving encodes HF's plain added token {text:?} (id {id}) as {got:?}, where \
                     HF keeps it one token"
                )
                .into());
            }
        }
    }
    for (key, actual) in [
        ("tokenizer.ggml.add_bos_token", served.add_bos()),
        ("tokenizer.ggml.add_eos_token", served.add_eos()),
    ] {
        // An absent key is the flag off; a value that is not a bool is refused, not read as off.
        let want = match expected(key) {
            None => false,
            Some(v) => v
                .as_bool()
                .ok_or_else(|| format!("HF {key} is {v:?}, not a bool"))?,
        };
        if actual != want {
            return Err(format!("serving {key} differs from HF's").into());
        }
    }
    let specials = served.specials();
    for (key, actual) in [
        ("tokenizer.ggml.bos_token_id", specials.bos),
        ("tokenizer.ggml.eos_token_id", specials.eos),
        ("tokenizer.ggml.padding_token_id", specials.pad),
        ("tokenizer.ggml.unknown_token_id", specials.unk),
        ("tokenizer.ggml.seperator_token_id", specials.sep),
    ] {
        // A BOS id is asked only where the vocabulary adds one, which the tokenizer refuses
        // without it; a folder that names none (HF's own: no `bos_token`) keeps none.
        if actual.is_none() && key == "tokenizer.ggml.eos_token_id" {
            return Err(format!("serving requires {key}").into());
        }
        if actual.map(u64::from) != expected(key).and_then(Value::as_u64) {
            return Err(format!("serving {key} differs from HF's").into());
        }
    }
    Ok(served)
}

/// The bytes of a tensor of `type_id` and `dims`, its blocks as the type's row sizes them.
pub fn size_of(type_id: u32, dims: &[u64]) -> Option<u64> {
    let ty = GgmlType::from_u32(type_id);
    let (blck, size) = ty.blck_size().zip(ty.type_size())?;
    if dims.is_empty() || !dims[0].is_multiple_of(blck) {
        return None;
    }
    gguf::tensor_bytes(blck, size, dims)
}

#[cfg(test)]
mod tests {
    use hf::quant_config::plan;
    use serde_json::json;

    use crate::test_support::temp_dir;

    use super::*;

    /// A stack a map names as MXFP4 rows is kept in place where the folder holds MXFP4 pairs,
    /// and made where it holds another format; a stack a map names as another rows type keeps
    /// its plan over an MXFP4 layer's format as a format with no rows type of its own would:
    /// made, never moved to MXFP4 rows. The mix of NVFP4 and MXFP8 stays as it was.
    #[test]
    fn mxfp4_rows_are_kept_only_where_the_map_names_them() {
        let planes = StackLayout::Planes;
        let kept = |format, ty| stack_kept_as(format, ty, planes);
        let stack = |ty| Origin::Stack { ty, layout: planes };
        assert_eq!(
            kept(Format::Mxfp4, GgmlType::MXFP4_ROWS),
            stack(GgmlType::MXFP4_ROWS)
        );
        assert_eq!(kept(Format::Bf16, GgmlType::MXFP4_ROWS), Origin::Made);
        assert_eq!(kept(Format::Mxfp4, GgmlType::NVFP4_ROWS), Origin::Made);
        assert_eq!(kept(Format::Mxfp4, GgmlType::MXFP8), Origin::Made);
        assert_eq!(
            kept(Format::Nvfp4, GgmlType::NVFP4_ROWS),
            stack(GgmlType::NVFP4_ROWS)
        );
        assert_eq!(
            kept(Format::Mxfp8, GgmlType::NVFP4_ROWS),
            stack(GgmlType::MXFP8)
        );
    }

    /// A table in F8 parts across two shards is read where the folder stores it: each part's
    /// byte range in its shard, in the parts' order, at the one tensor scale. Parts at unequal
    /// scales, a part of another width, parts short of the table's rows and a table stored in
    /// another layout (FP4-Local's NVFP4 rows) are refused by name.
    #[test]
    fn a_table_s_rows_are_read_where_the_folder_stores_them() {
        let dir = temp_dir("folder-ple");
        let make = |nvfp4: bool, second_scale: f32, width: usize| {
            let hq = json!({"quantization": {"quant_algo": "MIXED_PRECISION",
                "quantized_layers": {"e": {"quant_algo": if nvfp4 { "NVFP4" } else { "FP8" }}}}});
            let (one, two) = (1.5f32.to_le_bytes(), second_scale.to_le_bytes());
            let divisor = if nvfp4 { 2 } else { 1 };
            let (a, b) = (
                vec![0x38u8; 2 * 160 / divisor],
                vec![0x40u8; 3 * width / divisor],
            );
            let (a_shape, b_shape) = ([2, 160 / divisor], [3, width / divisor]);
            let (sa_shape, sb_shape) = ([2, 160 / 16], [3, width / 16]);
            let (sa, sb) = (vec![0x38; 2 * 160 / 16], vec![0x40; 3 * width / 16]);
            let dtype = if nvfp4 { "U8" } else { "F8_E4M3" };
            let mut first: Vec<(&str, &str, &[usize], &[u8])> = vec![
                ("e.shard_0.weight", dtype, &a_shape, &a),
                (
                    if nvfp4 {
                        "e.shard_0.weight_scale_2"
                    } else {
                        "e.shard_0.weight_scale"
                    },
                    "F32",
                    &[1],
                    &one,
                ),
            ];
            let mut second: Vec<(&str, &str, &[usize], &[u8])> = vec![
                ("e.shard_1.weight", dtype, &b_shape, &b),
                (
                    if nvfp4 {
                        "e.shard_1.weight_scale_2"
                    } else {
                        "e.shard_1.weight_scale"
                    },
                    "F32",
                    &[1],
                    &two,
                ),
            ];
            if nvfp4 {
                first.push(("e.shard_0.weight_scale", "F8_E4M3", &sa_shape, &sa));
                second.push(("e.shard_1.weight_scale", "F8_E4M3", &sb_shape, &sb));
            }
            std::fs::write(dir.join("a.safetensors"), safetensors::write(&first)).unwrap();
            std::fs::write(dir.join("b.safetensors"), safetensors::write(&second)).unwrap();
            std::fs::write(
                dir.join(Folder::INDEX),
                json!({"weight_map": first.iter().map(|t| (t.0, "a.safetensors"))
                    .chain(second.iter().map(|t| (t.0, "b.safetensors")))
                    .collect::<BTreeMap<_, _>>()})
                .to_string(),
            )
            .unwrap();
            let folder = Folder::open(&dir).unwrap();
            let entries: Vec<(String, Dtype, Vec<usize>)> = folder
                .names()
                .map(|n| {
                    let r = folder.raw(n).unwrap();
                    (n.to_string(), r.dtype, r.shape.to_vec())
                })
                .collect();
            let p = plan(
                &Config::parse(&json!({}), Some(&hq)).unwrap(),
                entries
                    .iter()
                    .map(|(n, d, s)| (n.as_str(), *d, s.as_slice())),
                crate::arch::module_class,
            );
            (folder, p)
        };
        let m = Mapped::<()> {
            sources: vec!["e.shard_0.weight".into(), "e.shard_1.weight".into()],
            role: Use::Rows,
            steps: vec![],
            dims: vec![160, 5],
            origin: Origin::Made,
        };
        let decl = |ty: GgmlType, rows: u64| TensorDecl {
            name: "per_layer_token_embd.weight".into(),
            dims: vec![160, rows],
            type_id: ty.as_u32(),
            nbytes: size_of(ty.as_u32(), &[160, rows]).unwrap(),
        };
        let (folder, p) = make(false, 1.5, 160);
        let got = table_rows(&folder, &p, &decl(GgmlType::F8E4M3_ROWS, 5), &m).unwrap();
        assert_eq!((got.values.row_bytes, got.scale), (160, 1.5));
        assert!(got.block_scales.is_none());
        let read = |(path, range): &(PathBuf, std::ops::Range<u64>)| {
            std::fs::read(path).unwrap()[range.start as usize..range.end as usize].to_vec()
        };
        assert_eq!(read(&got.values.runs[0]), vec![0x38u8; 320]);
        assert_eq!(read(&got.values.runs[1]), vec![0x40u8; 480]);
        let refusal = |folder: &Folder, p: &Plan, ty, rows| {
            table_rows(folder, p, &decl(ty, rows), &m)
                .expect_err("refused")
                .to_string()
        };
        for dims in [vec![0, 5], vec![160, 0], vec![160, u64::MAX]] {
            let mut bad = decl(GgmlType::F8E4M3_ROWS, 5);
            bad.dims = dims;
            bad.nbytes = 0;
            let e = table_rows(&folder, &p, &bad, &m).unwrap_err().to_string();
            assert!(e.contains("not a table"), "{e}");
        }
        let e = refusal(&folder, &p, GgmlType::F8E4M3_ROWS, 6);
        assert!(e.contains("its parts hold 5 rows, the table 6"), "{e}");
        let e = refusal(&folder, &p, GgmlType::NVFP4_ROWS, 5);
        assert!(e.contains("not plain NVFP4 code and scale rows"), "{e}");
        // The next folder rewrites the files, which Windows refuses while they are mapped.
        drop(folder);
        let (folder, p) = make(false, 2.0, 160);
        let e = refusal(&folder, &p, GgmlType::F8E4M3_ROWS, 5);
        assert!(e.contains("e.shard_1.weight: tensor scale 2"), "{e}");
        // The next folder rewrites the files, which Windows refuses while they are mapped.
        drop(folder);
        let (folder, p) = make(false, 1.5, 96);
        let e = refusal(&folder, &p, GgmlType::F8E4M3_ROWS, 5);
        assert!(e.contains("rows of 96 values, the table's 160"), "{e}");
        // The next folder rewrites the files, which Windows refuses while they are mapped.
        drop(folder);
        let (folder, p) = make(true, 1.5, 160);
        let got = table_rows(&folder, &p, &decl(GgmlType::NVFP4_ROWS, 5), &m).unwrap();
        assert_eq!((got.values.row_bytes, got.scale), (80, 1.5));
        assert_eq!(read(&got.values.runs[0]), vec![0x38; 160]);
        assert_eq!(read(&got.values.runs[1]), vec![0x40; 240]);
        let scales = got.block_scales.unwrap();
        assert_eq!(scales.row_bytes, 10);
        assert_eq!(read(&scales.runs[0]), vec![0x38; 20]);
        assert_eq!(read(&scales.runs[1]), vec![0x40; 30]);
        // The next folder rewrites the files, which Windows refuses while they are mapped.
        drop(folder);
        let (folder, p) = make(true, 2.0, 160);
        let e = refusal(&folder, &p, GgmlType::NVFP4_ROWS, 5);
        assert!(e.contains("e.shard_1.weight: tensor scale 2"), "{e}");
        // The next folder rewrites the files, which Windows refuses while they are mapped.
        drop(folder);
        let (folder, p) = make(true, 1.5, 96);
        let e = refusal(&folder, &p, GgmlType::NVFP4_ROWS, 5);
        assert!(e.contains("rows of 96 values, the table's 160"), "{e}");
        drop(folder);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A model of a few tensors that asks for every way the owner keeps one: an embedding and a
    /// router kept as stored, a norm made with a step, three experts kept as a stack, and a
    /// vision tensor skipped. Anything else the folder holds the map reads nor skips.
    struct Toy(VocabSpec, bool, Option<String>);

    impl FolderMap for Toy {
        type Step = ();
        const MODEL_TYPES: &'static [&'static str] = &["toy"];

        fn parse(config: &Json) -> Result<Self, Error> {
            Ok(Toy(
                VocabSpec::parse(config)?,
                config["keep"].as_bool().unwrap_or(true),
                config["constant"].as_str().map(str::to_string),
            ))
        }

        fn module_class(&self, _: &str) -> Option<ModuleClass> {
            None
        }

        fn map<'a>(&self, tensors: &[(&'a str, &'a [usize])]) -> Result<Mapping<()>, Error> {
            let mut out = Mapping {
                tensors: BTreeMap::new(),
                skipped: BTreeMap::new(),
            };
            let mut experts = BTreeMap::new();
            // A model that keeps nothing in place makes every tensor.
            let kept = |origin| if self.1 { origin } else { Origin::Made };
            for &(name, shape) in tensors {
                let one = |role, origin, steps| Mapped {
                    sources: vec![name.to_string()],
                    role,
                    steps,
                    dims: shape.iter().rev().map(|&d| d as u64).collect(),
                    origin,
                };
                match name {
                    "emb.weight" => out.tensors.insert(
                        "token_embd.weight".into(),
                        one(
                            Use::Matrix(Plain::Bf16),
                            kept(Origin::File(GgmlType::BF16)),
                            vec![],
                        ),
                    ),
                    "gate.weight" => out.tensors.insert(
                        "ffn_gate_inp.weight".into(),
                        one(
                            Use::Matrix(Plain::F32),
                            kept(Origin::File(GgmlType::F32)),
                            vec![],
                        ),
                    ),
                    "norm.weight" => out.tensors.insert(
                        "output_norm.weight".into(),
                        one(Use::Matrix(Plain::F32), Origin::Made, vec![()]),
                    ),
                    "vision.weight" => out
                        .skipped
                        .insert(name.into(), "vision".into())
                        .map(|_| one(Use::Matrix(Plain::F32), Origin::Made, vec![])),
                    _ => {
                        if let Some(id) = name
                            .strip_prefix("ex.")
                            .and_then(|r| r.split('.').next()?.parse::<usize>().ok())
                        {
                            experts.insert(id, (name, shape));
                        }
                        None
                    }
                };
            }
            if !experts.is_empty() {
                let (sources, dims) = safetensors::expert_stack(&experts, 3)?;
                out.tensors.insert(
                    "exps.weight".into(),
                    Mapped {
                        sources,
                        role: Use::Matrix(Plain::Q8_0),
                        steps: vec![],
                        dims: dims.into_iter().map(|d| d as u64).collect(),
                        origin: kept(Origin::Stack {
                            ty: GgmlType::NVFP4_ROWS,
                            layout: StackLayout::Planes,
                        }),
                    },
                );
            }
            Ok(out)
        }

        fn mover(&self, _: &str, steps: &[()]) -> Option<part::Step> {
            (!steps.is_empty()).then(|| Box::new(|_: &mut Normal| Ok(())) as part::Step)
        }

        fn architecture(&self) -> &'static str {
            "toy"
        }

        fn header(&self, _: &[(&str, &[u64])], _: &Folder) -> Result<Vec<(String, Value)>, Error> {
            Ok(vec![(
                gguf::GENERAL_ARCHITECTURE.into(),
                Value::String(self.architecture().into()),
            )])
        }

        fn vocab(&self) -> &VocabSpec {
            &self.0
        }

        fn constants(&self) -> Result<BTreeMap<String, Constant>, Error> {
            Ok(self
                .2
                .iter()
                .map(|name| {
                    let values = vec![1.0, 1e30, -2.0, 0.5];
                    (
                        name.clone(),
                        Constant {
                            dims: vec![2, 2],
                            values,
                        },
                    )
                })
                .collect())
        }
    }

    /// How the toy folder stores its three NVFP4 experts.
    #[derive(Clone, Copy, PartialEq)]
    enum Experts {
        /// Each expert's codes then its block scales, then its tensor scale, the experts out of
        /// order, all in one file.
        Planes,
        /// Every expert's codes, then every block scale, then every tensor scale, in expert
        /// order, all in one file.
        Apart,
        /// As [`Experts::Planes`], the last expert in another file.
        TwoFiles,
        /// Every expert's codes in one file, every block scale and tensor scale in another.
        ScalesElsewhere,
        /// As [`Experts::Planes`], each expert 16 rows whose block scales are stored as `csf`
        /// ([`csf_scales`]).
        Csf,
        /// As [`Experts::Planes`], the last expert's codes one row short.
        Uneven,
    }

    fn codes(e: usize) -> Vec<u8> {
        (0..128)
            .map(|j| (0x10 * (e as u8 + 1)).wrapping_add(j))
            .collect()
    }

    fn block_scales(e: usize) -> Vec<u8> {
        (0..16).map(|j| 0x30 + 4 * e as u8 + j).collect()
    }

    /// Expert `e`'s plain block scales under [`Experts::Csf`]: 16 rows of 4 groups, each a byte a
    /// row's base and a 4-bit code give, but one the `csf` stream stores apart.
    fn csf_scales(e: usize) -> Vec<u8> {
        let mut s: Vec<u8> = (0..64)
            .map(|i| 0x30 + ((i / 4 + i % 4 + e) % 8) as u8)
            .collect();
        s[21] = 0x7e;
        s
    }

    /// [`csf_scales`] stored as `csf`: the fixed slab (16 bases, then each row's codes two a
    /// byte, low nibble first) and the exception word of the byte stored apart.
    fn csf_parts(e: usize) -> (Vec<u8>, Vec<u8>) {
        let s = csf_scales(e);
        let mut fixed = vec![0x30u8; 16];
        fixed.extend(
            s.chunks(2)
                .map(|p| (p[0] - 0x30) & 15 | ((p[1] - 0x30) & 15) << 4),
        );
        (fixed, (21u32 | 0x7e << 24).to_le_bytes().to_vec())
    }

    const TENSOR_SCALES: [f32; 3] = [1.5, 2.5, 3.5];

    /// The toy folder `dir` with `extra` tensors (name, dtype, shape, bytes) in file `a`: `a`
    /// holds the embedding, the norm and the extras, `b` the experts (the router with them
    /// under `Experts::Apart`).
    fn toy_folder(
        dir: &Path,
        experts: Experts,
        extra: &[(&str, &'static str, Vec<usize>, Vec<u8>)],
    ) {
        type Tensor = (String, &'static str, Vec<usize>, Vec<u8>);
        let emb: Vec<u8> = (0..64).collect();
        let gate: Vec<u8> = (0..64).map(|i| 0x80 + i).collect();
        let norm: Vec<u8> = (0..16).map(|i| 0x40 + i).collect();
        let expert = |e: usize, rows: usize| -> Vec<Tensor> {
            if experts == Experts::Csf {
                let (fixed, exceptions) = csf_parts(e);
                let codes: Vec<u8> = (0..4).flat_map(|_| codes(e)).collect();
                return vec![
                    (format!("ex.{e}.weight"), "U8", vec![16, 32], codes),
                    (
                        format!("ex.{e}.weight_scale.nvfp4_csf_fixed"),
                        "U8",
                        vec![1, 48],
                        fixed,
                    ),
                    (
                        format!("ex.{e}.weight_scale.nvfp4_csf_exceptions"),
                        "U32",
                        vec![1],
                        exceptions,
                    ),
                    (
                        format!("ex.{e}.weight_scale_2"),
                        "F32",
                        vec![1],
                        TENSOR_SCALES[e].to_le_bytes().to_vec(),
                    ),
                ];
            }
            vec![
                (
                    format!("ex.{e}.weight"),
                    "U8",
                    vec![rows, 32],
                    codes(e)[..rows * 32].to_vec(),
                ),
                (
                    format!("ex.{e}.weight_scale"),
                    "F8_E4M3",
                    vec![rows, 4],
                    block_scales(e)[..rows * 4].to_vec(),
                ),
                (
                    format!("ex.{e}.weight_scale_2"),
                    "F32",
                    vec![1],
                    TENSOR_SCALES[e].to_le_bytes().to_vec(),
                ),
            ]
        };
        let mut a: Vec<Tensor> = vec![
            ("emb.weight".into(), "BF16", vec![4, 8], emb),
            ("norm.weight".into(), "BF16", vec![8], norm),
        ];
        a.extend(
            extra
                .iter()
                .map(|(n, d, s, b)| (n.to_string(), *d, s.clone(), b.clone())),
        );
        let mut b: Vec<Tensor> = vec![("gate.weight".into(), "F32", vec![2, 8], gate)];
        let mut c: Vec<Tensor> = vec![];
        match experts {
            Experts::Planes | Experts::Uneven | Experts::Csf => {
                let last = if experts == Experts::Uneven { 3 } else { 4 };
                b.extend(expert(2, last));
                b.extend(expert(0, 4));
                b.extend(expert(1, 4));
            }
            Experts::TwoFiles => {
                b.extend(expert(0, 4));
                b.extend(expert(1, 4));
                c.extend(expert(2, 4));
            }
            Experts::ScalesElsewhere => {
                let all: Vec<Vec<Tensor>> = (0..3).map(|e| expert(e, 4)).collect();
                b.extend(all.iter().map(|t| t[0].clone()));
                c.extend(all.iter().flat_map(|t| t[1..].to_vec()));
            }
            Experts::Apart => {
                let all: Vec<Vec<Tensor>> = (0..3).map(|e| expert(e, 4)).collect();
                b.extend(all.iter().map(|t| t[0].clone()));
                b.extend(all.iter().map(|t| t[1].clone()));
                b.extend(all.iter().map(|t| t[2].clone()));
            }
        }
        let mut map = BTreeMap::new();
        for (file, tensors) in [("a", &a), ("b", &b), ("c", &c)] {
            if tensors.is_empty() {
                continue;
            }
            let view: Vec<(&str, &str, &[usize], &[u8])> = tensors
                .iter()
                .map(|(n, d, s, bytes)| (n.as_str(), *d, s.as_slice(), bytes.as_slice()))
                .collect();
            std::fs::write(
                dir.join(format!("{file}.safetensors")),
                safetensors::write(&view),
            )
            .unwrap();
            map.extend(
                tensors
                    .iter()
                    .map(|t| (t.0.clone(), format!("{file}.safetensors"))),
            );
        }
        std::fs::write(
            dir.join(Folder::INDEX),
            json!({"weight_map": map}).to_string(),
        )
        .unwrap();
        std::fs::write(
            dir.join("config.json"),
            json!({"model_type": "toy", "vocab_size": 16}).to_string(),
        )
        .unwrap();
        let mut ex = json!({"quant_algo": "NVFP4"});
        if experts == Experts::Csf {
            ex["weight_scale_encoding"] = "csf".into();
        }
        let hq = json!({"quantization": {"quant_algo": "MIXED_PRECISION",
            "quantized_layers": {"ex": ex}}});
        std::fs::write(dir.join("hf_quant_config.json"), hq.to_string()).unwrap();
    }

    fn toy_assembled(dir: &Path) -> Result<Assembled, Error> {
        let config = read_config(dir)?;
        let Folded {
            checkpoint,
            folder,
            plan,
            planned,
            kvs,
            ..
        } = fold_with::<Toy>(dir, &config, false, Keep::InPlace, &Options::default())?;
        let store = dir.join("scales");
        assemble(
            &checkpoint,
            dir,
            (folder, plan, planned),
            &kvs,
            Some(&store),
        )
    }

    /// The toy folder opens as a located split over its files: the embedding and the router are
    /// the files' bytes where they lie, the stack's matrices are read at their places with the
    /// experts' tensor scales beside them (each matrix's block scales directly after its codes
    /// when the folder stores them so, a plane apart when it keeps every code plane before every
    /// scale plane, in the file that holds each plane when a matrix or its block scales lie in
    /// another), the norm and every `.scale` are made, and the part source holds every tensor.
    /// FAIL-first: the stack's runs all named in its first matrix's file read another file's
    /// bytes, or refuse the stack.
    #[test]
    fn a_folder_opens_as_a_located_split() {
        for (experts, codes_shards, scales_shards) in [
            (Experts::Planes, [1, 1, 1], [1, 1, 1]),
            (Experts::Apart, [1, 1, 1], [1, 1, 1]),
            (Experts::TwoFiles, [1, 1, 2], [1, 1, 2]),
            (Experts::ScalesElsewhere, [1, 1, 1], [2, 2, 2]),
        ] {
            let dir = temp_dir("folder-located");
            toy_folder(&dir, experts, &[]);
            let a = toy_assembled(&dir).unwrap();
            let split = &a.header;
            let files = 1 + codes_shards.iter().chain(&scales_shards).max().unwrap();
            assert_eq!(split.shard_count(), files);
            for (i, f) in ["a", "b", "c"][..files].iter().enumerate() {
                assert_eq!(
                    split.shard_path(i).unwrap(),
                    dir.join(format!("{f}.safetensors"))
                );
            }
            assert_eq!(split.architecture(), Some("toy"));
            assert!(!split.is_header_only());
            let emb: Vec<u8> = (0..64).collect();
            let gate: Vec<u8> = (0..64).map(|i| 0x80 + i).collect();
            assert_eq!(split.data("token_embd.weight").unwrap(), emb);
            assert_eq!(split.data("ffn_gate_inp.weight").unwrap(), gate);
            let (_, info) = split.find("token_embd.weight").unwrap();
            assert_eq!((info.ty, info.dims.clone()), (GgmlType::BF16, vec![8, 4]));
            for e in 0..3 {
                let m = split.matrix("exps.weight", e).unwrap();
                assert_eq!(m.codes, codes(e), "expert {e}");
                assert_eq!(m.block_scales, block_scales(e), "expert {e}");
            }
            let Some(Place::Stack {
                codes_in,
                codes_at,
                scales_in,
                scales_at,
                codes_per,
                scales_per,
                layout,
                scales,
            }) = split.place("exps.weight")
            else {
                panic!("the stack is a stack");
            };
            assert_eq!(
                (*codes_per, *scales_per, *layout),
                (128, 16, StackLayout::Planes)
            );
            assert_eq!(scales, &TENSOR_SCALES);
            assert_eq!(
                (&codes_in[..], &scales_in[..]),
                (&codes_shards[..], &scales_shards[..]),
                "each run's shard"
            );
            let next_to_codes = |e: usize| scales_at[e] == codes_at[e] + 128;
            match experts {
                Experts::TwoFiles | Experts::ScalesElsewhere => {}
                Experts::Planes => {
                    assert!((0..3).all(next_to_codes), "{codes_at:?} {scales_at:?}");
                    assert!(
                        codes_at[2] < codes_at[0] && codes_at[0] < codes_at[1],
                        "the experts lie out of order: {codes_at:?}"
                    );
                }
                _ => {
                    assert!(!(0..3).any(next_to_codes), "{codes_at:?} {scales_at:?}");
                    assert!(
                        codes_at[0] < codes_at[1]
                            && codes_at[1] < codes_at[2]
                            && codes_at[2] < scales_at[0]
                            && scales_at[0] < scales_at[1]
                            && scales_at[1] < scales_at[2],
                        "every code plane lies before every scale plane: {codes_at:?} {scales_at:?}"
                    );
                }
            }
            let (_, info) = split.find("exps.weight").unwrap();
            assert_eq!(
                (info.ty, info.dims.clone(), info.nbytes),
                (GgmlType::NVFP4_ROWS, vec![64, 4, 3], 3 * 144)
            );
            for name in ["output_norm.weight", "exps.scale"] {
                assert_eq!(split.place(name), Some(&Place::Made), "{name}");
                let e = split.data(name).unwrap_err().to_string();
                assert!(e.contains(name) && e.contains("made"), "{e}");
            }
            let e = split.data("exps.weight").unwrap_err().to_string();
            assert!(e.contains("stack"), "{e}");
            let made: Vec<&str> = a.source.made().keys().map(String::as_str).collect();
            assert_eq!(
                made,
                [
                    "exps.weight",
                    "ffn_gate_inp.weight",
                    "output_norm.weight",
                    "token_embd.weight"
                ]
            );
            assert!(a.rows.is_empty());
            std::fs::remove_dir_all(&dir).unwrap();
        }
    }

    /// A stack whose block scales the folder stores as `csf` opens in place as a plain one: each
    /// expert's codes where the folder stores them, its plain block scale at its place in the scale
    /// store's file, which follows the folder's files. The open writes no scale: the file holds
    /// zeros until the part source makes them (`make_in_place`), then each expert's plain scale.
    /// A later open keeps a written file as it is (a byte changed in it stays), also through an
    /// alias of the folder's path; one after a folder file changed opens another generation,
    /// and an open before that one's scales are written keeps its file under the key's pending
    /// mark. Older headers reopen their own generation, whether already filled or still pending.
    /// FAIL-first: the stack was made, so the header held no matrix of it; replacing a generation
    /// at the same path makes an older header reopen the new one's unwritten scales.
    #[test]
    fn a_folder_reads_compressed_block_scales_back_once() {
        use model::part::Source;

        let dir = temp_dir("folder-csf");
        toy_folder(&dir, Experts::Csf, &[]);
        let a = toy_assembled(&dir).unwrap();
        let split = &a.header;
        assert_eq!(split.shard_count(), 3);
        let file = split.shard_path(2).unwrap().to_path_buf();
        assert_eq!(file.parent(), Some(dir.join("scales").as_path()));
        let Some(Place::Stack {
            codes_in,
            scales_in,
            scales_at,
            scales_per,
            scales,
            ..
        }) = split.place("exps.weight")
        else {
            panic!("the stack is kept in place");
        };
        assert_eq!((&codes_in[..], &scales_in[..]), (&[1; 3][..], &[2; 3][..]));
        assert_eq!((*scales_per, &scales[..]), (64, &TENSOR_SCALES[..]));
        let matrix = |split: &Split, e: usize| {
            let m = split.matrix("exps.weight", e).unwrap();
            (m.codes.to_vec(), m.block_scales.to_vec())
        };
        for e in 0..3 {
            let codes: Vec<u8> = (0..4).flat_map(|_| codes(e)).collect();
            assert_eq!(matrix(split, e), (codes, vec![0; 64]), "expert {e}");
        }
        a.source.make_in_place().unwrap();
        for e in 0..3 {
            assert_eq!(matrix(split, e).1, csf_scales(e), "expert {e}");
        }
        if os::symlinks_or_skip("a_folder_reads_compressed_block_scales_back_once's alias clause") {
            let alias = dir.with_extension("alias");
            os::symlink(&dir, &alias).unwrap();
            let through = toy_assembled(&alias).unwrap();
            assert_eq!(
                through
                    .header
                    .shard_path(2)
                    .unwrap()
                    .canonicalize()
                    .unwrap(),
                file.canonicalize().unwrap()
            );
            assert_eq!(
                matrix(&through.header, 0).1,
                csf_scales(0),
                "an alias of the folder keeps its file"
            );
            os::remove_symlink(&alias).unwrap();
        }
        let poke = std::fs::OpenOptions::new().write(true).open(&file).unwrap();
        os::FileExt::write_all_at(&poke, &[0x55], scales_at[0]).unwrap();
        let b = toy_assembled(&dir).unwrap();
        assert_eq!(b.header.shard_path(2).unwrap(), file);
        b.source.make_in_place().unwrap();
        assert_eq!(matrix(&b.header, 0).1[0], 0x55, "the written file is kept");
        let later = std::time::SystemTime::now() + std::time::Duration::from_secs(60);
        std::fs::File::options()
            .write(true)
            .open(dir.join("b.safetensors"))
            .unwrap()
            .set_modified(later)
            .unwrap();
        let c = toy_assembled(&dir).unwrap();
        let old_bytes = std::fs::read(split.shard_path(2).unwrap()).unwrap();
        let at = usize::try_from(scales_at[0]).unwrap();
        assert_eq!(
            &old_bytes[at..at + 64],
            matrix(split, 0).1.as_slice(),
            "an older header reopens its mapped generation"
        );
        assert_ne!(c.header.shard_path(2).unwrap(), file);
        assert_eq!(
            matrix(&c.header, 0).1,
            vec![0; 64],
            "a new generation, not yet made"
        );
        let d = toy_assembled(&dir).unwrap();
        assert_eq!(c.header.shard_path(2), d.header.shard_path(2));
        std::fs::File::options()
            .write(true)
            .open(dir.join("b.safetensors"))
            .unwrap()
            .set_modified(later + std::time::Duration::from_secs(60))
            .unwrap();
        let e = toy_assembled(&dir).unwrap();
        c.source.make_in_place().unwrap();
        assert_eq!(matrix(&c.header, 0).1, csf_scales(0));
        assert_eq!(
            matrix(&d.header, 0).1,
            csf_scales(0),
            "an unwritten file under the key's pending mark is kept"
        );
        let pending_bytes = std::fs::read(c.header.shard_path(2).unwrap()).unwrap();
        assert_eq!(
            &pending_bytes[at..at + 64],
            csf_scales(0),
            "an older pending generation is filled at its own path"
        );
        assert_eq!(matrix(&e.header, 0).1, vec![0; 64]);
        e.source.make_in_place().unwrap();
        assert_eq!(matrix(&e.header, 0).1, csf_scales(0));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A constant of the map is a tensor of the header that no folder tensor holds: declared F32
    /// at its dims, made (no run of any file), held by the part source beside the folder's
    /// tensors, and read by it whole or cut along a dim as its values are. One that takes a name
    /// a folder tensor's program name has, and one whose dims do not take its values or that has a
    /// value that is not finite, are refused by name. Mutants (each red at its line): the
    /// constants not handed to the part source (`constants()` is empty), a cut read whole (the
    /// bytes of the part), the collision check dropped (`is a constant of the map`).
    #[test]
    fn a_constant_is_a_made_tensor_no_folder_tensor_holds() {
        use model::part::{Source, Take};
        let dir = temp_dir("folder-constant");
        toy_folder(&dir, Experts::Planes, &[]);
        let config = |name: &str| {
            std::fs::write(
                dir.join("config.json"),
                json!({"model_type": "toy", "vocab_size": 16, "constant": name}).to_string(),
            )
            .unwrap();
            read_config(&dir).unwrap()
        };
        let folded = |name: &str| {
            fold_with::<Toy>(
                &dir,
                &config(name),
                false,
                Keep::InPlace,
                &Options::default(),
            )
        };
        let Folded {
            checkpoint,
            folder,
            plan,
            planned,
            kvs,
            ..
        } = folded("rope.weight").unwrap();
        let constants: BTreeMap<String, Constant> = planned
            .iter()
            .filter_map(|p| match &p.make {
                Make::Constant(c) => Some((p.decl.name.clone(), c.clone())),
                _ => None,
            })
            .collect();
        assert_eq!(
            constants.keys().map(String::as_str).collect::<Vec<_>>(),
            ["rope.weight"]
        );
        let a = assemble(&checkpoint, &dir, (folder, plan, planned), &kvs, None).unwrap();
        let (_, info) = a.header.find("rope.weight").unwrap();
        assert_eq!(
            (info.ty, info.dims.clone(), info.nbytes),
            (GgmlType::F32, vec![2, 2], 16)
        );
        assert_eq!(a.header.place("rope.weight"), Some(&Place::Made));
        assert_eq!(
            a.source.made().len(),
            4,
            "a constant is no tensor of the folder"
        );
        assert_eq!(a.source.constants(), &constants);

        let Folded { folder, plan, .. } = folded("rope.weight").unwrap();
        let source = part::Checkpoint::new(folder, plan, BTreeMap::new())
            .unwrap()
            .with_constants(constants);
        let bytes: Vec<u8> = [1.0f32, 1e30, -2.0, 0.5]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let whole = source.plan(|_, _, _| Ok::<_, String>(Take::Whole)).unwrap();
        let [p] = &whole[..] else {
            panic!("one tensor: {}", whole.len());
        };
        assert_eq!(source.read(p).unwrap().spans().concat(), bytes);
        assert_eq!(source.read_bytes(p).unwrap(), 32);
        source.release(p).unwrap();
        // The second row of the two by two, cut along its second dim.
        let cut = source
            .plan(|_, _, _| Ok::<_, String>(Take::Part(1, 1..2)))
            .unwrap();
        let [p] = &cut[..] else {
            panic!("one part: {}", cut.len());
        };
        assert_eq!(p.info.dims, [2, 1]);
        assert_eq!(
            source.read(p).unwrap().spans().concat(),
            bytes[8..].to_vec()
        );

        let e = folded("output_norm.weight").err().unwrap().to_string();
        assert!(
            e.contains("output_norm.weight") && e.contains("is a constant of the map"),
            "{e}"
        );
        let planned_of = |dims: Vec<u64>, values: Vec<f32>| {
            planned_constant::<()>(&[], "c.weight".into(), Constant { dims, values })
        };
        for (what, dims, values) in [
            ("dims of no value", vec![], vec![1.0]),
            ("a zero dim", vec![0, 2], vec![]),
            ("too few values", vec![2, 2], vec![1.0; 3]),
            ("too many values", vec![2], vec![1.0; 3]),
            ("a NaN", vec![2], vec![1.0, f32::NAN]),
            ("an infinity", vec![2], vec![f32::INFINITY, 1.0]),
        ] {
            let e = planned_of(dims, values)
                .err()
                .unwrap_or_else(|| panic!("{what} is refused"))
                .to_string();
            assert!(e.contains("c.weight"), "{what}: {e}");
        }
        assert!(planned_of(vec![2, 2], vec![1.0; 4]).is_ok());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A map that keeps no tensor in place gets the header alone, named by the folder, as a header
    /// of no file is: one shard, no tensor readable, and the part source holds every tensor.
    #[test]
    fn a_map_that_keeps_nothing_gets_the_header_alone() {
        let dir = temp_dir("folder-made");
        toy_folder(&dir, Experts::Planes, &[]);
        std::fs::write(
            dir.join("config.json"),
            json!({"model_type": "toy", "vocab_size": 16, "keep": false}).to_string(),
        )
        .unwrap();
        let a = toy_assembled(&dir).unwrap();
        let split = &a.header;
        assert_eq!(split.shard_count(), 1);
        assert_eq!(split.shard_path(0).unwrap(), dir);
        assert!(split.is_header_only());
        for name in ["token_embd.weight", "exps.weight", "exps.scale"] {
            assert_eq!(split.place(name), Some(&Place::Made), "{name}");
            assert!(split.data(name).is_err(), "{name}");
        }
        assert_eq!(a.source.made().len(), 4);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A stack whose planes differ in size, a stack of rows, and a tensor the map neither reads
    /// nor skips are refused by name.
    // PIN(2026-10-31): a stack across files opens, each run in its own shard
    // (`a_folder_opens_as_a_located_split`).
    #[test]
    fn what_the_folder_does_not_store_as_the_map_says_is_refused_by_name() {
        let refusal = |experts, extra: &[(&str, &'static str, Vec<usize>, Vec<u8>)]| {
            let dir = temp_dir("folder-refuses");
            toy_folder(&dir, experts, extra);
            let e = match toy_assembled(&dir) {
                Ok(_) => panic!("the folder must be refused"),
                Err(e) => e.to_string(),
            };
            std::fs::remove_dir_all(&dir).unwrap();
            e
        };
        let dir = temp_dir("folder-uneven");
        toy_folder(&dir, Experts::Uneven, &[]);
        let folder = Folder::open(&dir).unwrap();
        let entries: Vec<(String, Dtype, Vec<usize>)> = folder
            .names()
            .map(|n| {
                let r = folder.raw(n).unwrap();
                (n.to_string(), r.dtype, r.shape.to_vec())
            })
            .collect();
        let p = plan(
            &Config::read(&dir).unwrap(),
            entries
                .iter()
                .map(|(n, d, s)| (n.as_str(), *d, s.as_slice())),
            |_| None,
        );
        let sources: Vec<String> = (0..3).map(|e| format!("ex.{e}.weight")).collect();
        let m = Mapped::<()> {
            sources,
            role: Use::Matrix(Plain::Q8_0),
            steps: vec![],
            dims: vec![64, 4, 3],
            origin: Origin::Made,
        };
        let decl = TensorDecl {
            name: "exps.weight".into(),
            dims: vec![64, 4, 3],
            type_id: GgmlType::NVFP4_ROWS.as_u32(),
            nbytes: 3 * 144,
        };
        let mut wanted = scales::Wanted::new(&dir, None).unwrap();
        let e = stack_in_place(&folder, &p, &decl, &m, StackLayout::Planes, &mut wanted)
            .err()
            .unwrap()
            .to_string();
        assert!(
            e.contains(
                "ex.2.weight: codes of 96 bytes and block scales of 12 bytes, the stack's 128 and 16"
            ),
            "{e}"
        );
        let e = stack_in_place(&folder, &p, &decl, &m, StackLayout::Rows, &mut wanted)
            .err()
            .unwrap()
            .to_string();
        assert!(e.contains("keeps a stack's matrices as planes"), "{e}");
        std::fs::remove_dir_all(&dir).unwrap();
        let e = refusal(
            Experts::Planes,
            &[("stray.weight", "F32", vec![2], vec![0; 8])],
        );
        assert!(
            e.contains("stray.weight: is neither read nor skipped by the map"),
            "{e}"
        );
        let vision = ("vision.weight", "F32", vec![2], vec![0; 8]);
        let dir = temp_dir("folder-skips");
        toy_folder(&dir, Experts::Planes, &[vision]);
        let planning = {
            let config = read_config(&dir).unwrap();
            let Folded { skipped, .. } =
                fold_with::<Toy>(&dir, &config, false, Keep::InPlace, &Options::default()).unwrap();
            skipped
        };
        assert_eq!(
            planning.iter().collect::<Vec<_>>(),
            [(&"vision.weight".to_string(), &"vision".to_string())]
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A tensor kept as stored must be stored in the type it is declared as, in the order its
    /// dims give, with no step and no other source; a stack must be one matrix a source.
    #[test]
    fn a_kept_tensor_must_stay_as_stored() {
        let one = |sources: &[&str], dims: &[u64], steps: Vec<()>, role| Mapped {
            sources: sources.iter().map(ToString::to_string).collect(),
            role,
            steps,
            dims: dims.to_vec(),
            origin: Origin::Made,
        };
        let shape: &[usize] = &[4, 8];
        let stored: HashMap<&str, (Dtype, &[usize])> =
            HashMap::from([("w", (Dtype::F32, shape)), ("v", (Dtype::Bf16, shape))]);
        let f32s = Use::Matrix(Plain::F32);
        let kept = |m: &Mapped<()>, ty, format| kept_file("x", m, ty, format, &stored);
        assert_eq!(
            kept(
                &one(&["w"], &[8, 4], vec![], f32s),
                GgmlType::F32,
                Format::F32
            )
            .unwrap(),
            GgmlType::F32.as_u32()
        );
        for (m, ty, format, want) in [
            (
                one(&["w", "v"], &[8, 4], vec![], f32s),
                GgmlType::F32,
                Format::F32,
                "x: kept in the file, it has exactly one source",
            ),
            (
                one(&["w"], &[8, 4], vec![()], f32s),
                GgmlType::F32,
                Format::F32,
                "w: kept in the file, it has no step",
            ),
            (
                one(&["w"], &[8, 4], vec![], Use::Rows),
                GgmlType::F32,
                Format::F32,
                "w: a row table is not kept as one run of bytes",
            ),
            (
                one(&["w"], &[8, 4], vec![], f32s),
                GgmlType::BF16,
                Format::F32,
                "w: is stored F32, not as bf16",
            ),
            (
                one(&["w"], &[4, 8], vec![], f32s),
                GgmlType::F32,
                Format::F32,
                "the order of its bytes would change",
            ),
            (
                one(&["v"], &[8, 4], vec![], f32s),
                GgmlType::BF16,
                Format::Bf16,
                "the part source reads BF16 as",
            ),
            (
                one(&["absent"], &[8, 4], vec![], f32s),
                GgmlType::F32,
                Format::F32,
                "absent: is not in the folder",
            ),
        ] {
            let e = kept(&m, ty, format).unwrap_err().to_string();
            assert!(e.contains(want), "{want}: {e}");
        }
        let stack = |sources: &[&str], dims: &[u64], steps| {
            kept_stack(
                "s",
                &one(sources, dims, steps, Use::Matrix(Plain::Q8_0)),
                GgmlType::NVFP4_ROWS,
            )
        };
        assert!(stack(&["a", "b"], &[64, 4, 2], vec![]).is_ok());
        for (r, want) in [
            (
                stack(&["a", "b"], &[64, 4, 3], vec![]),
                "[k, rows, 2], one matrix a source",
            ),
            (
                stack(&["a", "b"], &[64, 4], vec![]),
                "[k, rows, 2], one matrix a source",
            ),
            (
                stack(&["a", "b"], &[64, 4, 2], vec![()]),
                "a stack has no step",
            ),
        ] {
            let e = r.unwrap_err().to_string();
            assert!(e.contains(want), "{want}: {e}");
        }
    }

    /// A folder's config names its map by `model_type`, the top level's or `text_config`'s; one
    /// no map reads, or none, is refused by name.
    #[test]
    fn a_model_type_no_map_reads_is_refused_by_name() {
        let dir = temp_dir("folder-types");
        let refusal = |config: Json| {
            std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
            open(&dir).err().expect("refused").to_string()
        };
        let e = refusal(json!({"model_type": "nope"}));
        let read: Vec<&str> = crate::arch::MAPS
            .iter()
            .flat_map(|row| row.model_types.iter().copied())
            .collect();
        assert!(
            e.contains(&format!(
                "model_type \"nope\" has no folder map; the maps read {read:?}"
            )),
            "{e}"
        );
        let e = refusal(json!({"text_config": {"model_type": "nope2"}}));
        assert!(e.contains("\"nope2\""), "{e}");
        let e = refusal(json!({"architectures": []}));
        assert!(e.contains("config.json names no model_type"), "{e}");
        assert_eq!(
            model_type_of(&json!({"model_type": "a", "text_config": {"model_type": "b"}})),
            Some("a")
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The plan of a folder lists its header's tensors and bytes by where a load reads them and
    /// by type, and the folder tensors the map skipped by reason: the toy folder's embedding and
    /// router are read in place, its experts one stack, the norm and the experts' scales made.
    #[test]
    fn the_plan_of_a_folder_lists_where_each_tensor_is_read_and_what_is_skipped() {
        let dir = temp_dir("folder-plan");
        toy_folder(
            &dir,
            Experts::Planes,
            &[("vision.weight", "F32", vec![2], vec![0; 8])],
        );
        let config = read_config(&dir).unwrap();
        let Folded {
            checkpoint,
            folder,
            plan,
            planned,
            skipped,
            kvs,
        } = fold_with::<Toy>(&dir, &config, false, Keep::InPlace, &Options::default()).unwrap();
        let a = assemble(&checkpoint, &dir, (folder, plan, planned), &kvs, None).unwrap();
        let name = |ty: GgmlType| ty.name().unwrap();
        // Header: token_embd BF16 64 B and ffn_gate_inp F32 64 B in place; exps NVFP4 3 x 144 B a
        // stack; output_norm F32 32 B and exps.scale F32 12 B made.
        assert_eq!(
            plan_lines(&a.header, &skipped),
            [
                "toy: 5 tensors, 604 bytes; 1 folder tensors skipped".to_string(),
                "2 tensors, 128 bytes read in place from the folder's files".to_string(),
                "1 tensors, 432 bytes stacks of matrices read in place".to_string(),
                "2 tensors, 44 bytes made at load from the folder's tensors".to_string(),
                format!("3 tensors, 108 bytes of {}", name(GgmlType::F32)),
                format!("1 tensors, 64 bytes of {}", name(GgmlType::BF16)),
                format!("1 tensors, 432 bytes of {}", name(GgmlType::NVFP4_ROWS)),
                "skipped 1 folder tensors: vision".to_string(),
            ]
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// `+1` adds 1 to every value of an F32 gain; a gain that is not F32 or holds a value that is
    /// not finite is refused with why and left as it was (the earlier values too), and the largest
    /// finite gain stays finite, so no result is out of range.
    #[test]
    fn plus_one_adds_one_and_refuses_what_is_not_a_finite_f32_gain() {
        let gain = |type_id: u32, v: &[f32]| Normal {
            type_id,
            dims: vec![v.len() as u64],
            bytes: v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            scale: vec![],
        };
        let f32_id = GgmlType::F32.as_u32();
        let mut n = gain(f32_id, &[0.5, -1.0, 0.0, f32::MAX]);
        PlusOne.apply(&mut n).unwrap();
        assert_eq!(n.bytes, gain(f32_id, &[1.5, 0.0, 1.0, f32::MAX]).bytes);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut n = gain(f32_id, &[1.0, bad]);
            let before = n.bytes.clone();
            let e = PlusOne.apply(&mut n).unwrap_err();
            assert!(e.contains("+1 of non-finite input"), "{bad}: {e}");
            assert_eq!(n.bytes, before, "{bad}");
        }
        let mut n = gain(GgmlType::BF16.as_u32(), &[1.0]);
        let e = PlusOne.apply(&mut n).unwrap_err();
        assert!(e.contains("+1 needs F32, not type"), "{e}");
    }

    /// The mover of a map whose only step is `+1`: no steps, no mover; the steps run in order over
    /// the gain, and a refusal names the tensor. Mutants: the tensor's name dropped from the
    /// refusal, only the first step run.
    #[test]
    fn plus_one_mover_runs_every_step_and_names_the_tensor_it_refuses() {
        let gain = |v: &[f32]| Normal {
            type_id: GgmlType::F32.as_u32(),
            dims: vec![v.len() as u64],
            bytes: v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            scale: vec![],
        };
        assert!(plus_one_mover("g", &[]).is_none());
        let mover = plus_one_mover("blk.0.attn_norm.weight", &[PlusOne, PlusOne]).unwrap();
        let mut n = gain(&[0.5, -1.0]);
        mover(&mut n).unwrap();
        assert_eq!(n.bytes, gain(&[2.5, 1.0]).bytes);
        let e = mover(&mut gain(&[f32::NAN])).unwrap_err();
        assert!(
            e.starts_with("blk.0.attn_norm.weight: +1 of non-finite input"),
            "{e}"
        );
    }

    /// A Mistral folder's `params.json` names the architecture its map writes, and as a
    /// `config.json` it names none.
    #[test]
    fn a_params_file_names_its_folders_architecture() {
        let params = crate::test_support::json("mistral5-params.json").to_string();
        assert_eq!(
            architecture_of_params(params.as_bytes()).unwrap(),
            "mistral5"
        );
        let e = architecture(params.as_bytes()).unwrap_err().to_string();
        assert!(e.contains("config.json names no model_type"), "{e}");
        let e = architecture_of_params(b"{}").unwrap_err().to_string();
        assert!(e.contains("not the params of a mistral5 folder"), "{e}");
    }

    /// The folder of Mistral 5's released shape with the fixture cut of its `tekken.json` and
    /// `vocab_size` set to the cut's: `(directory, checkpoint)`.
    fn tekken_folder(name: &str) -> (PathBuf, crate::arch::mistral5::Checkpoint) {
        let dir = temp_dir(name);
        let mut bytes = Vec::new();
        std::io::Read::read_to_end(
            &mut flate2::read::GzDecoder::new(
                &include_bytes!("../../tokenizer/tests/fixtures/mistral5/tekken.json.gz")[..],
            ),
            &mut bytes,
        )
        .unwrap();
        std::fs::write(dir.join("tekken.json"), bytes).unwrap();
        let mut p = crate::test_support::json("mistral5-params.json");
        p["vocab_size"] = Json::from(FIXTURE_TOKENS);
        let params = crate::arch::mistral5::from_params(p).unwrap();
        (
            dir,
            crate::arch::mistral5::Checkpoint::parse(&params).unwrap(),
        )
    }

    /// The ids of the fixture cut of Mistral 5's `tekken.json`: 3061 vocabulary tokens and the
    /// 1000 special tokens.
    const FIXTURE_TOKENS: u32 = 4061;

    /// A folder that holds `tekken.json` and no `tokenizer.json` opens as Mistral's file: the
    /// file's keys, the model's template and sampling, and serving's tokenizer built from them,
    /// whose ids are the file's, `</s>` the one stop, and the template's `[THINK]`, `[INST]` and
    /// `[TOOL_CALLS]` each one special token.
    #[test]
    fn a_tekken_folder_opens_as_mistrals_file() {
        let (dir, checkpoint) = tekken_folder("tekken-open");
        let (kvs, tok) = tokenized(&dir, &checkpoint, vec![]).unwrap();
        let get = |name: &str| kvs.iter().find(|(k, _)| k == name).map(|(_, v)| v);
        assert_eq!(
            get("tokenizer.ggml.pre").and_then(Value::as_str),
            Some("tekken-num3")
        );
        assert_eq!(
            get("tokenizer.chat_template").and_then(Value::as_str),
            Some(model::arch::models::mistral5::CHAT_TEMPLATE)
        );
        for key in [
            "general.sampling.temp",
            "general.sampling.top_p",
            "general.sampling.min_p",
        ] {
            assert!(matches!(get(key), Some(Value::F32(_))), "{key}");
        }
        assert_eq!(tok.n_vocab(), FIXTURE_TOKENS as usize);
        assert_eq!(tok.eog(), [2]);
        for (text, id) in [
            ("[INST]", 3),
            ("[THINK]", 34),
            ("[TOOL_CALLS]", 9),
            ("</s>", 2),
        ] {
            assert_eq!(tok.encode(text, false, true), [id], "{text}");
        }
        // The same keys build the same tokenizer through the GGUF header's reader.
        let again = tokenizer::Tokenizer::from_keys(&kvs).unwrap();
        assert_eq!(
            again.encode("[INST]hi[/INST]", false, true),
            tok.encode("[INST]hi[/INST]", false, true)
        );
        std::fs::remove_file(dir.join("tekken.json")).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }

    /// A `tekken.json` the reader cannot honour, a size the folder's config does not name, and a
    /// header that already has a key the row writes are each a refusal that names the fault; a
    /// folder with neither tokenizer file is still the vocabulary reader's refusal.
    ///
    /// FAIL-first (2026-12-18, Spark): with the size check removed the second case opens
    /// (`folder.rs:3025`).
    #[test]
    fn a_tekken_folder_that_does_not_fit_is_refused_by_name() {
        let (dir, checkpoint) = tekken_folder("tekken-refused");
        let e = |dir: &Path, vocab: Vec<(String, Value)>| {
            tokenized(dir, &checkpoint, vocab)
                .err()
                .unwrap()
                .to_string()
        };
        // A file that is not a tekken.json.
        std::fs::write(dir.join("tekken.json"), "{}").unwrap();
        let not_a_tekken = e(&dir, vec![]);
        assert!(
            not_a_tekken.contains("tekken.json: ") && not_a_tekken.contains("config"),
            "{not_a_tekken}"
        );
        // A size the config does not name: the real folder's vocab_size against the cut.
        let params =
            crate::arch::mistral5::from_params(crate::test_support::json("mistral5-params.json"))
                .unwrap();
        let real = crate::arch::mistral5::Checkpoint::parse(&params).unwrap();
        let (cut, _) = tekken_folder("tekken-size");
        let size = tokenized(&cut, &real, vec![]).err().unwrap().to_string();
        assert!(
            size.contains("4061 tokens, and the folder's vocab_size is"),
            "{size}"
        );
        // A header that already holds a key.
        let dup = tokenized(
            &cut,
            &checkpoint,
            vec![(
                "tokenizer.chat_template".to_string(),
                Value::String(String::new()),
            )],
        )
        .err()
        .unwrap()
        .to_string();
        assert!(
            dup.contains("the folder's header already has tokenizer.chat_template"),
            "{dup}"
        );
        // Neither tokenizer file.
        std::fs::remove_file(cut.join("tekken.json")).unwrap();
        let none = tokenized(&cut, &checkpoint, vec![])
            .err()
            .unwrap()
            .to_string();
        assert!(!none.contains("tekken"), "{none}");
        for d in [&dir, &cut] {
            let _ = std::fs::remove_file(d.join("tekken.json"));
            std::fs::remove_dir(d).unwrap();
        }
    }

    /// An MLX stack kept in place holds a tensor scale an expert where its type reads one (nvfp4: the
    /// expert's global scale over the formats' maxima) and none where it does not (mxfp8, whose E8M0
    /// block scales are all it has): `gguf::Place::check` refuses a scale given to a type that reads none,
    /// so a producer that wrote the 1.0 of the old comment would refuse every MLX mxfp8 folder.
    ///
    /// FAIL-first (2026-12-18, Spark): with `mlx_expert_planes` answering `vec![1.0; experts]` for mxfp8 the
    /// stack holds two scales and this is red.
    #[test]
    fn an_mlx_stack_in_place_holds_a_scale_only_where_its_type_reads_one() {
        let dir = temp_dir("folder-mlx-stack");
        let weight = vec![0x38u8; 2 * 2 * 8 * 4];
        let groups = vec![0x38u8; 2 * 2 * 4];
        let global = [3.0f32.to_le_bytes(), 5.0f32.to_le_bytes()].concat();
        // Two experts of two rows of eight words: mxfp8 holds 32 values a row (one group), nvfp4 64 (four).
        let tensors: Vec<(&str, &str, &[usize], &[u8])> = vec![
            ("m.weight", "U32", &[2, 2, 8], &weight),
            ("m.scales", "U8", &[2, 2, 1], &groups[..4]),
            ("n.weight", "U32", &[2, 2, 8], &weight),
            ("n.scales", "U8", &[2, 2, 4], &groups),
            ("n.global_scale", "F32", &[2], &global),
        ];
        std::fs::write(dir.join("a.safetensors"), safetensors::write(&tensors)).unwrap();
        std::fs::write(
            dir.join(Folder::INDEX),
            json!({"weight_map": tensors.iter().map(|t| (t.0, "a.safetensors"))
                .collect::<BTreeMap<_, _>>()})
            .to_string(),
        )
        .unwrap();
        let folder = Folder::open(&dir).unwrap();
        let mut plan = Plan::default();
        for (name, format, companions) in [
            ("m.weight", Format::MlxMxfp8, vec!["m.scales"]),
            (
                "n.weight",
                Format::MlxNvfp4,
                vec!["n.scales", "n.global_scale"],
            ),
        ] {
            plan.placed.insert(
                name.to_string(),
                Placed {
                    format,
                    companions: companions.into_iter().map(String::from).collect(),
                },
            );
        }
        let mut wanted = scales::Wanted::new(&dir, None).unwrap();
        let mut stack = |source: &str, ty: GgmlType, dims: Vec<u64>| {
            let m = Mapped::<()> {
                sources: vec![source.to_string()],
                role: Use::Rows,
                steps: vec![],
                dims: dims.clone(),
                origin: Origin::Stack {
                    ty,
                    layout: StackLayout::Planes,
                },
            };
            let decl = TensorDecl {
                name: "exps.weight".into(),
                dims,
                type_id: ty.as_u32(),
                nbytes: 0,
            };
            match stack_in_place(&folder, &plan, &decl, &m, StackLayout::Planes, &mut wanted) {
                Ok(Spot::Stack { scales, .. }) => scales,
                Ok(_) => panic!("{source}: not a stack"),
                Err(e) => panic!("{source}: {e}"),
            }
        };
        assert!(
            stack("m.weight", GgmlType::MXFP8, vec![32, 2, 2]).is_empty(),
            "mxfp8 reads no tensor scale"
        );
        assert_eq!(
            stack("n.weight", GgmlType::NVFP4_ROWS, vec![64, 2, 2]),
            [3.0 / (6.0 * 448.0), 5.0 / (6.0 * 448.0)],
            "nvfp4: the expert's global scale over the formats' maxima"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// MXFP4 rows are the folder's own planes, held in place: a tensor a plan would make as them (a map's
    /// `Use::Rows` over an MXFP4 layer, under a keep that moves nothing or one that is in place without a
    /// stack) is refused at the plan, naming the tensor, not at the write. The `Matrix` role of the same layer
    /// still makes ggml's MXFP4 blocks.
    ///
    /// FAIL-first (2026-12-18, Spark): with the refusal removed the `Use::Rows` read is planned as type 2009
    /// (`MXFP4_ROWS`) and this is red.
    #[test]
    fn a_made_mxfp4_rows_tensor_is_refused_at_the_plan() {
        let mut plan = Plan::default();
        plan.placed.insert(
            "m.weight".to_string(),
            Placed {
                format: Format::Mxfp4,
                companions: vec!["m.weight_scale".to_string()],
            },
        );
        let mapped = |role: Use| {
            BTreeMap::from([(
                "blk.0.ffn_up.weight".to_string(),
                Mapped::<()> {
                    sources: vec!["m.weight".to_string()],
                    role,
                    steps: vec![],
                    dims: vec![64, 4],
                    origin: Origin::Made,
                },
            )])
        };
        let stored = HashMap::new();
        for keep in [Keep::Made, Keep::Source, Keep::InPlace] {
            let e = planned_tensors(&plan, mapped(Use::Rows), false, &stored, keep)
                .err()
                .unwrap_or_else(|| panic!("{keep:?}: a made MXFP4 rows tensor is planned"))
                .to_string();
            assert!(
                e.contains("m.weight") && e.contains("MXFP4 rows") && e.contains("in place only"),
                "{keep:?}: {e}"
            );
        }
        let read = planned_tensors(
            &plan,
            mapped(Use::Matrix(Plain::Q8_0)),
            false,
            &stored,
            Keep::Made,
        )
        .expect("the Matrix role makes MXFP4 blocks");
        assert_eq!(read[0].decl.type_id, GgmlType::MXFP4.as_u32());
    }

    /// A BF16 weight the plan places with a `qscale_weight` companion is read by [`Use::Mxfp8Scaled`] and by no other
    /// role: any other would write the BF16 weight and drop the scale it was placed with, a conversion that looks whole
    /// and is not. The refusal names the tensor and the scale. A BF16 weight placed with no companion is read by any role.
    ///
    /// FAIL-first (2026-12-18, Spark): with the refusal removed the `Matrix(Plain::Bf16)` read is planned and this is red.
    #[test]
    fn a_qscale_weight_no_role_reads_is_refused() {
        let place = |companions: Vec<String>| {
            let mut plan = Plan::default();
            plan.placed.insert(
                "m.weight".to_string(),
                Placed {
                    format: Format::Bf16,
                    companions,
                },
            );
            plan
        };
        let mapped = |role: Use| {
            BTreeMap::from([(
                "blk.0.attn_q.weight".to_string(),
                Mapped::<()> {
                    sources: vec!["m.weight".to_string()],
                    role,
                    steps: vec![],
                    dims: vec![64, 4],
                    origin: Origin::Made,
                },
            )])
        };
        let stored = HashMap::new();
        let scaled = place(vec!["m.qscale_weight".to_string()]);
        let read = planned_tensors(
            &scaled,
            mapped(Use::Mxfp8Scaled),
            false,
            &stored,
            Keep::Made,
        )
        .expect("the scaled role reads the scale");
        assert_eq!(read[0].decl.type_id, GgmlType::MXFP8.as_u32());
        let e = planned_tensors(
            &scaled,
            mapped(Use::Matrix(Plain::Bf16)),
            false,
            &stored,
            Keep::Made,
        )
        .err()
        .expect("a role that reads the weight alone is refused")
        .to_string();
        assert!(
            e.contains("m.weight") && e.contains("qscale_weight") && e.contains("does not read"),
            "{e}"
        );
        let bare = place(vec![]);
        planned_tensors(
            &bare,
            mapped(Use::Matrix(Plain::Bf16)),
            false,
            &stored,
            Keep::Made,
        )
        .expect("a BF16 weight with no companion is read as BF16");
    }

    /// A matrix a map rounds to MXFP8 for its loads is that in a load and in a split a card reads, and its stored words,
    /// BF16 or F32, in the split the quantizer reads: rounded there, the quantizer would round it a second time and
    /// nothing would say so.
    #[test]
    fn a_matrix_a_load_rounds_reaches_the_quantizer_as_stored() {
        for (format, words) in [(Format::Bf16, Plain::Bf16), (Format::F32, Plain::F32)] {
            let mut plan = Plan::default();
            plan.placed.insert(
                "m.weight".to_string(),
                Placed {
                    format,
                    companions: vec![],
                },
            );
            let read = |keep: Keep| {
                let mapped = BTreeMap::from([(
                    "blk.0.gdp_q.weight".to_string(),
                    Mapped::<()> {
                        sources: vec!["m.weight".to_string()],
                        role: Use::Matrix(Plain::Mxfp8),
                        steps: vec![],
                        dims: vec![64, 4],
                        origin: Origin::Made,
                    },
                )]);
                let planned = planned_tensors(&plan, mapped, false, &HashMap::new(), keep)
                    .unwrap_or_else(|e| panic!("{format} under {keep:?}: {e}"));
                let [p] = &planned[..] else {
                    panic!("{format} under {keep:?}: {} tensors", planned.len());
                };
                let Make::Tensor(m) = &p.make else {
                    panic!("{format} under {keep:?}: not a tensor of the folder");
                };
                (p.decl.type_id, m.role)
            };
            for keep in [Keep::InPlace, Keep::Made] {
                assert_eq!(
                    read(keep),
                    (GgmlType::MXFP8.as_u32(), Use::Matrix(Plain::Mxfp8)),
                    "{format} under {keep:?}"
                );
            }
            let stored = modelopt::type_of(format, Use::Matrix(words)).expect("a plain type");
            assert_eq!(
                read(Keep::Source),
                (stored, Use::Matrix(words)),
                "{format}: the quantizer reads the folder's words"
            );
        }
    }
}
