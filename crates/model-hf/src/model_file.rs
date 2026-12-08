//! The model file a load opens, a GGUF split or a checkpoint folder, behind one owner.
//! [`ModelFile::open`] picks by what the path is: a directory is a checkpoint folder, which
//! [`folder::open`] reads by the map its config names, and anything else is the first shard of a
//! GGUF split. Either way the header, the tokenizer, the name and the weights are asked of the
//! one value, so a caller that loads a model never chooses between the two.
//!
//! [`Weights`] is the tensors' bytes by header name. Under a GGUF split it lends the mapped
//! bytes, no copy; under a folder it holds the bytes the folder's part source makes of the
//! stored planes, each in the type its header declares, so a tensor's bytes are what the
//! prepared split of the same folder carries.

use std::collections::BTreeMap;
use std::convert::Infallible;
use std::path::{Path, PathBuf};

use gguf::{GgmlType, Split};
use model::part::{Part, Planned, Source, Take};
use tokenizer::Tokenizer;

use crate::folder;
use crate::part::Checkpoint;

/// Why a model file was refused.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The path is no GGUF split: its first shard, or a shard it names, is refused.
    #[error("open {}: {source}", .path.display())]
    Gguf {
        path: PathBuf,
        source: gguf::LoadError,
    },
    /// The directory is no checkpoint folder a map reads.
    #[error("checkpoint folder {}: {source}", .path.display())]
    Folder {
        path: PathBuf,
        source: Box<folder::Error>,
    },
    /// A GGUF split refused a tensor's read.
    #[error(transparent)]
    Split(#[from] model::part::Error),
    /// A checkpoint folder refused a tensor's read.
    #[error(transparent)]
    Checkpoint(#[from] crate::part::Error),
    /// The name is no weight of the file: a tensor it does not hold, a row table of a folder, or
    /// a scale a weight carries.
    #[error("{name}: not a weight of the model file")]
    Unknown { name: String },
    #[error(transparent)]
    Tokenizer(#[from] tokenizer::Error),
}

/// A model file as a load opens it.
pub enum ModelFile {
    /// A GGUF split.
    Gguf(Split),
    /// A checkpoint folder, opened by the map its config names.
    Folder(Box<folder::Opened>),
}

impl ModelFile {
    /// The model file at `path`: a directory is a checkpoint folder ([`folder::open`]), any other
    /// path the first shard of a GGUF split ([`Split::open`]). A refusal names the path.
    pub fn open(path: impl AsRef<Path>) -> Result<ModelFile, Error> {
        let path = path.as_ref();
        if path.is_dir() {
            let opened = folder::open(path).map_err(|source| Error::Folder {
                path: path.to_path_buf(),
                source: Box::new(source),
            })?;
            return Ok(ModelFile::Folder(Box::new(opened)));
        }
        let split = Split::open(path).map_err(|source| Error::Gguf {
            path: path.to_path_buf(),
            source,
        })?;
        Ok(ModelFile::Gguf(split))
    }

    /// The header: a split's first shard, or the header a folder's tensors and config make, with
    /// every tensor of the file and the keys a split carries (the tokenizer's and the chat
    /// template among them).
    #[must_use]
    pub fn header(&self) -> &Split {
        match self {
            ModelFile::Gguf(split) => split,
            ModelFile::Folder(opened) => &opened.header,
        }
    }

    /// The tokenizer the header's keys build. A folder's was built from those keys and checked
    /// against Hugging Face's at [`ModelFile::open`]; it is that one, copied, not built twice.
    pub fn tokenizer(&self) -> Result<Tokenizer, Error> {
        match self {
            ModelFile::Gguf(split) => Ok(Tokenizer::from_keys(split.keys())?),
            ModelFile::Folder(opened) => Ok(opened.tokenizer.clone()),
        }
    }

    /// The name the model goes by: the header's `general.name`, else a folder's own name; `None`
    /// for a split that states none and for a folder path with no final component.
    #[must_use]
    pub fn name(&self) -> Option<String> {
        if let Some(name) = self.header().value("general.name").and_then(|v| v.as_str()) {
            return Some(name.to_string());
        }
        let ModelFile::Folder(_) = self else {
            return None;
        };
        self.disk_path()?
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
    }

    /// The model's path on disk: the first shard of a GGUF split, or the checkpoint folder's path.
    fn disk_path(&self) -> Option<&Path> {
        match self {
            ModelFile::Gguf(split) => split.shard_path(0),
            ModelFile::Folder(opened) => {
                // A header over no file is named by the folder; one over the folder's shards by the first.
                let at = opened.header.shard_path(0)?;
                if opened.header.is_header_only() {
                    Some(at)
                } else {
                    at.parent()
                }
            }
        }
    }

    /// Directories to probe for sibling sidecars, nearest scope first: for a checkpoint folder,
    /// the folder itself then its parent; for a GGUF split, its parent (plus canonical parent
    /// when opened via a symlink).
    fn sibling_dirs(&self) -> Vec<PathBuf> {
        let Some(disk) = self.disk_path() else {
            return Vec::new();
        };
        let mut raw = Vec::new();
        if matches!(self, ModelFile::Folder(_)) {
            raw.push(disk.to_path_buf());
        }
        let parent = |p: &Path| {
            p.parent().map(|d| {
                if d.as_os_str().is_empty() {
                    PathBuf::from(".")
                } else {
                    d.to_path_buf()
                }
            })
        };
        if let Some(dir) = parent(disk) {
            raw.push(dir);
        }
        if let Ok(canon) = disk.canonicalize()
            && let Some(dir) = parent(&canon)
        {
            raw.push(dir);
        }
        let mut seen = Vec::new();
        let mut out = Vec::new();
        for dir in raw {
            let key = dir.canonicalize().unwrap_or_else(|_| dir.clone());
            if !seen.contains(&key) {
                seen.push(key);
                out.push(dir);
            }
        }
        out
    }

    /// Probe sibling directories in order and return the sole entry matching `pred` in the first
    /// directory that yields any match. Two or more matches in one directory are ambiguous and
    /// stop the search (`None`).
    fn scan_beside(&self, pred: impl Fn(&Path) -> bool) -> Option<PathBuf> {
        let self_canon = self.disk_path().and_then(|p| p.canonicalize().ok());
        for dir in self.sibling_dirs() {
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            let mut found: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| self_canon.is_none() || p.canonicalize().ok() != self_canon)
                .filter(|p| pred(p))
                .collect();
            found.sort();
            if found.len() == 1 {
                return Some(found.remove(0));
            }
            if found.len() > 1 {
                return None;
            }
        }
        None
    }

    /// Discover a sole unambiguous compatible vision projector (`clip` GGUF) beside this model
    /// by inspecting GGUF headers (never trusting filenames). Returns `None` if zero or two+
    /// compatible projectors exist.
    #[must_use]
    pub fn discover_mmproj(&self) -> Option<PathBuf> {
        let hidden = target_hidden(self.header());
        self.scan_beside(|p| p.is_file() && matches_mmproj_header(p, hidden))
    }

    /// Discover a sole unambiguous compatible MTP draft sidecar (either a GGUF MTP file or an
    /// HF/MLX MTP sidecar folder with `config.json` + `*.safetensors`) beside this model by
    /// inspecting headers and config metadata (never trusting filenames).
    #[must_use]
    pub fn discover_mtp(&self) -> Option<PathBuf> {
        let header = self.header();
        let target_arch = header.architecture().map(str::to_owned);
        let hidden = target_hidden(header);
        let vocab = target_vocab(header);
        self.scan_beside(|p| {
            if p.is_file() {
                matches_mtp_gguf(p, target_arch.as_deref(), hidden, vocab)
            } else if p.is_dir() {
                matches_mtp_folder(p, hidden, vocab)
            } else {
                false
            }
        })
    }

    /// Every tensor's bytes, planned whole from the headers alone.
    pub fn weights(&self) -> Result<Weights<'_>, Error> {
        let (backing, planned) = match self {
            ModelFile::Gguf(split) => (Backing::Split(split), split.plan(whole)?),
            ModelFile::Folder(opened) => (
                Backing::Checkpoint(&opened.source),
                opened.source.plan(whole)?,
            ),
        };
        let planned = planned
            .into_iter()
            .map(|p| (p.info.name.clone(), p))
            .collect();
        Ok(Weights { backing, planned })
    }
}

/// The rule that takes every tensor whole.
fn whole(_: &str, _: GgmlType, _: &[u64]) -> Result<Take, Infallible> {
    Ok(Take::Whole)
}

fn target_hidden(header: &Split) -> Option<u64> {
    let arch = header.architecture()?;
    header
        .value(&format!("{arch}.embedding_length"))
        .and_then(|v| v.as_unsigned())
}

fn target_vocab(header: &Split) -> Option<u64> {
    if let Some(gguf::Value::Array(tokens)) = header.value("tokenizer.ggml.tokens") {
        return Some(tokens.len() as u64);
    }
    header
        .iter_tensors()
        .find(|(_, t)| t.name == "token_embd.weight" || t.name == "output.weight")
        .and_then(|(_, t)| t.dims.get(1).copied())
}

fn single_gguf_vocab(g: &gguf::Gguf) -> Option<u64> {
    match g.value("tokenizer.ggml.tokens") {
        Some(gguf::Value::Array(tokens)) => Some(tokens.len() as u64),
        _ => None,
    }
}

fn matches_mmproj_header(path: &Path, target_hidden: Option<u64>) -> bool {
    let Ok(g) = gguf::Gguf::open(path) else {
        return false;
    };
    if g.architecture() != Some("clip") {
        return false;
    }
    if g.value("clip.vision.projector_type")
        .and_then(|v| v.as_str())
        .is_none()
    {
        return false;
    }
    let Some(proj_dim) = g
        .value("clip.vision.projection_dim")
        .and_then(|v| v.as_unsigned())
    else {
        return false;
    };
    target_hidden.is_none_or(|th| th == proj_dim)
}

fn matches_mtp_gguf(
    path: &Path,
    target_arch: Option<&str>,
    target_hidden: Option<u64>,
    target_vocab: Option<u64>,
) -> bool {
    let Ok(g) = gguf::Gguf::open(path) else {
        return false;
    };
    let arch = g.architecture();
    if arch == Some("clip")
        || arch == Some("dflash")
        || g.keys().iter().any(|(k, _)| k.starts_with("dflash."))
    {
        return false;
    }
    let has_eh = g.iter_tensors().any(|t| t.name.contains("nextn.eh_proj"));
    let has_blk0 = g
        .iter_tensors()
        .any(|t| t.name.starts_with("blk.0.attn_") || t.name.starts_with("blk.0.ssm_"));
    if !has_eh || has_blk0 {
        return false;
    }
    if let (Some(ta), Some(da)) = (target_arch, arch)
        && ta != da
    {
        return false;
    }
    if let (Some(th), Some(da)) = (target_hidden, arch)
        && let Some(dh) = g
            .value(&format!("{da}.embedding_length"))
            .and_then(|v| v.as_unsigned())
        && th != dh
    {
        return false;
    }
    if let (Some(tv), Some(dv)) = (target_vocab, single_gguf_vocab(&g))
        && tv != dv
    {
        return false;
    }
    true
}

fn has_sole_safetensors(dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    let count = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
        .take(2)
        .count();
    count == 1
}

fn has_mtp_safetensors(dir: &Path) -> bool {
    let nested = dir.join("mtp");
    dir.join("model.safetensors").is_file()
        || nested.join("model.safetensors").is_file()
        || has_sole_safetensors(dir)
        || has_sole_safetensors(&nested)
}

fn json_u64_field(json: &serde_json::Value, key: &str) -> Option<u64> {
    json.get("text_config")
        .and_then(|t| t.get(key))
        .or_else(|| json.get(key))
        .and_then(|v| v.as_u64())
}

fn matches_mtp_folder(dir: &Path, target_hidden: Option<u64>, target_vocab: Option<u64>) -> bool {
    if !has_mtp_safetensors(dir) {
        return false;
    }
    let Ok(text) = std::fs::read_to_string(dir.join("config.json")) else {
        return false;
    };
    let Ok(json) = serde_json::from_str::<serde_json::Value>(&text) else {
        return false;
    };
    let Some(model_type) = json.get("model_type").and_then(|v| v.as_str()) else {
        return false;
    };
    if !model_type.contains("mtp") {
        return false;
    }
    if let (Some(th), Some(fh)) = (target_hidden, json_u64_field(&json, "hidden_size"))
        && th != fh
    {
        return false;
    }
    if let (Some(tv), Some(fv)) = (target_vocab, json_u64_field(&json, "vocab_size"))
        && tv != fv
    {
        return false;
    }
    true
}

/// Where a [`Weights`] reads from.
#[derive(Clone, Copy)]
enum Backing<'a> {
    Split(&'a Split),
    Checkpoint(&'a Checkpoint),
}

/// The tensors of a [`ModelFile`], whole, by their header names: the tensors the part source
/// reads. A folder's row tables, which its header lists, and the scales a weight carries are not
/// among them.
pub struct Weights<'a> {
    backing: Backing<'a>,
    planned: BTreeMap<String, Planned>,
}

impl<'a> Weights<'a> {
    /// The names `bytes` takes, in order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.planned.keys().map(String::as_str)
    }

    /// The bytes of tensor `name`, in the type and dims its header declares. A name that is no
    /// weight of the file is refused by name.
    pub fn bytes(&self, name: &str) -> Result<Part<'a>, Error> {
        let planned = self.planned.get(name).ok_or_else(|| Error::Unknown {
            name: name.to_string(),
        })?;
        match self.backing {
            Backing::Split(split) => Ok(split.read(planned)?),
            Backing::Checkpoint(source) => Ok(source.read(planned)?),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::io::BufWriter;

    use gguf::write::{Layout, TensorDecl, Writer};

    use super::*;
    use crate::test_support::{small_qwen3_folder, temp_dir};

    /// A one-shard GGUF named `tiny` in `dir` holding the F32 tensors `t0`, `t1` and `t2` of two,
    /// three and four values, each tensor's own.
    fn tiny_gguf(dir: &Path) -> PathBuf {
        let path = dir.join("tiny.gguf");
        let tensors: Vec<(String, Vec<u8>)> = (0..3u32)
            .map(|i| {
                let bytes = (0..i + 2)
                    .flat_map(|j| ((i * 10 + j) as f32).to_le_bytes())
                    .collect();
                (format!("t{i}"), bytes)
            })
            .collect();
        let decls = tensors
            .iter()
            .map(|(name, bytes)| TensorDecl {
                name: name.clone(),
                dims: vec![bytes.len() as u64 / 4],
                type_id: 0,
                nbytes: bytes.len() as u64,
            })
            .collect();
        let name = (
            "general.name".to_string(),
            gguf::Value::String("tiny".into()),
        );
        let layout = Layout::new(&[name], decls).unwrap();
        let mut writer = Writer::new(BufWriter::new(File::create(&path).unwrap()), layout).unwrap();
        for (name, bytes) in &tensors {
            writer.tensor(name, bytes).unwrap();
        }
        writer.finish().unwrap();
        path
    }

    /// A GGUF split opens as one and its weights are its tensors by name; a tensor's bytes are the
    /// file's mapped run itself, not a copy of it.
    #[test]
    fn a_split_lends_its_mapped_bytes() {
        let dir = temp_dir("model-file-split");
        let file = ModelFile::open(tiny_gguf(&dir)).unwrap();
        assert!(matches!(file, ModelFile::Gguf(_)));
        assert_eq!(file.name().as_deref(), Some("tiny"));
        let weights = file.weights().unwrap();
        assert_eq!(weights.names().collect::<Vec<_>>(), ["t0", "t1", "t2"]);
        for name in ["t0", "t1", "t2"] {
            let part = weights.bytes(name).unwrap();
            let mapped = file.header().data(name).unwrap();
            let spans = part.spans();
            assert_eq!(spans.len(), 1, "{name}");
            assert_eq!(spans[0], mapped, "{name}");
            assert!(std::ptr::eq(spans[0], mapped), "{name}: a copy of the run");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A folder opens as one and its weights are the tensors of its header; each tensor's bytes are
    /// what the folder's part source reads of it, in the size its header declares.
    #[test]
    fn a_folder_s_weights_are_its_source_s_parts() {
        let dir = temp_dir("model-file-folder");
        small_qwen3_folder(&dir);
        let file = ModelFile::open(&dir).unwrap();
        let ModelFile::Folder(opened) = &file else {
            panic!("a directory opens as a folder");
        };
        let folder_name = dir.file_name().map(|n| n.to_string_lossy().into_owned());
        assert_eq!(file.name(), folder_name);
        let weights = file.weights().unwrap();
        let mut header: Vec<&str> = file
            .header()
            .iter_tensors()
            .map(|(_, t)| t.name.as_str())
            .collect();
        header.sort_unstable();
        assert_eq!(weights.names().collect::<Vec<_>>(), header);
        let planned = opened.source.plan(whole).unwrap();
        assert_eq!(planned.len(), header.len());
        for p in &planned {
            let name = &p.info.name;
            let bytes = weights.bytes(name).unwrap().spans().concat();
            assert_eq!(bytes.len() as u64, p.info.nbytes, "{name}");
            assert_eq!(
                bytes,
                opened.source.read(p).unwrap().spans().concat(),
                "{name}"
            );
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A folder's tokenizer encodes as the one `open` checked against Hugging Face's, and so
    /// does the one its header's keys build: the copy handed out is the tokenizer the header
    /// spells.
    #[test]
    fn a_folder_s_tokenizer_is_the_checked_one() {
        let dir = temp_dir("model-file-tokenizer");
        small_qwen3_folder(&dir);
        let file = ModelFile::open(&dir).unwrap();
        let ModelFile::Folder(opened) = &file else {
            panic!("a directory opens as a folder");
        };
        let handed = file.tokenizer().unwrap();
        let built = Tokenizer::from_keys(file.header().keys()).unwrap();
        assert_eq!(handed.eog(), built.eog());
        assert_eq!(handed.special_tokens(), built.special_tokens());
        for text in ["Aa", "aAaA", "AA"] {
            let ids = built.encode(text, true, true);
            assert!(!ids.is_empty(), "{text:?}");
            assert_eq!(ids, handed.encode(text, true, true), "{text:?}");
            assert_eq!(ids, opened.tokenizer.encode(text, true, true), "{text:?}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A name that is no weight is refused by its name, under a split and under a folder alike.
    #[test]
    fn an_unknown_name_is_refused_by_name() {
        let dir = temp_dir("model-file-unknown");
        let folder = dir.join("folder");
        std::fs::create_dir(&folder).unwrap();
        small_qwen3_folder(&folder);
        for path in [tiny_gguf(&dir), folder] {
            let file = ModelFile::open(&path).unwrap();
            let weights = file.weights().unwrap();
            let e = weights.bytes("no.such.tensor").err().unwrap().to_string();
            assert_eq!(e, "no.such.tensor: not a weight of the model file");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// An empty directory is refused as a checkpoint folder, by its path and the config it lacks,
    /// and a path that holds no split by its path.
    #[test]
    fn a_path_that_is_no_model_file_is_refused_by_name() {
        let dir = temp_dir("model-file-refused");
        let refusal = |path: &Path| ModelFile::open(path).err().unwrap().to_string();
        let e = refusal(&dir);
        assert!(
            e.starts_with(&format!("checkpoint folder {}: ", dir.display())),
            "{e}"
        );
        assert!(
            e.contains(&format!("{}", dir.join("config.json").display())),
            "{e}"
        );
        let missing = dir.join("missing.gguf");
        let e = refusal(&missing);
        assert!(
            e.starts_with(&format!("open {}: ", missing.display())),
            "{e}"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The fixture folder `<family>-mlx` and the split `prepare` made of it, `<family>-mlxsplit`,
    /// under the fixture root, read as one model file: the same weights by name, each in the
    /// same type, dims, scales and bytes, and a tokenizer that encodes a fixed text to the same
    /// ids.
    fn assert_a_folder_reads_as_its_prepared_split(family: &str) {
        let root = refset::fixture::root().unwrap();
        let first = refset::fixture::first_shard_at(
            &format!("{root}/{family}-mlxsplit"),
            "`prepare` writes it from the family's MLX fixture folder",
        )
        .unwrap();
        let folder = ModelFile::open(format!("{root}/{family}-mlx")).unwrap();
        let split = ModelFile::open(first).unwrap();
        assert!(matches!(folder, ModelFile::Folder(_)));
        assert!(matches!(split, ModelFile::Gguf(_)));
        let (a, b) = (folder.weights().unwrap(), split.weights().unwrap());
        assert_eq!(a.names().collect::<Vec<_>>(), b.names().collect::<Vec<_>>());
        for name in a.names() {
            let (x, y) = (a.bytes(name).unwrap(), b.bytes(name).unwrap());
            assert_eq!(x.info.ty, y.info.ty, "{name}");
            assert_eq!(x.info.dims, y.info.dims, "{name}");
            assert_eq!(x.scale, y.scale, "{name}");
            let (x, y) = (x.spans().concat(), y.spans().concat());
            assert!(
                x == y,
                "{name}: the bytes differ from byte {:?}",
                x.iter().zip(&y).position(|(p, q)| p != q)
            );
        }
        let text = "The quick brown fox jumps over the lazy dog. 12345\n<|im_start|>user\nhello<|im_end|>\n";
        let (x, y) = (folder.tokenizer().unwrap(), split.tokenizer().unwrap());
        assert_eq!(x.n_vocab(), y.n_vocab());
        let ids = x.encode(text, true, true);
        assert!(ids.len() > 20, "{ids:?}");
        assert_eq!(ids, y.encode(text, true, true));
    }

    #[test]
    #[ignore = "needs the fixture root's qwen3moe-mlx folder and its qwen3moe-mlxsplit split"]
    fn hw_a_qwen3_fixture_folder_reads_as_its_prepared_split() {
        assert_a_folder_reads_as_its_prepared_split("qwen3moe");
    }

    #[test]
    #[ignore = "needs the fixture root's qwen35moe-mlx folder and its qwen35moe-mlxsplit split"]
    fn hw_a_qwen35_fixture_folder_reads_as_its_prepared_split() {
        assert_a_folder_reads_as_its_prepared_split("qwen35moe");
    }

    /// Write a minimal valid GGUF at `path` carrying `kv` metadata and F32 scalar `tensor_names`.
    fn write_gguf(path: &Path, kv: &[(String, gguf::Value)], tensor_names: &[&str]) {
        let bytes = 0.0f32.to_le_bytes();
        let decls: Vec<TensorDecl> = tensor_names
            .iter()
            .map(|name| TensorDecl {
                name: (*name).to_owned(),
                dims: vec![1],
                type_id: 0,
                nbytes: 4,
            })
            .collect();
        let layout = Layout::new(kv, decls).unwrap();
        let mut writer = Writer::new(BufWriter::new(File::create(path).unwrap()), layout).unwrap();
        for name in tensor_names {
            writer.tensor(name, &bytes).unwrap();
        }
        writer.finish().unwrap();
    }

    fn token_array(n: usize) -> gguf::Value {
        gguf::Value::Array(
            (0..n)
                .map(|i| gguf::Value::String(format!("t{i}")))
                .collect(),
        )
    }

    #[test]
    fn discover_mmproj_matches_by_clip_header_and_rejects_mismatch_or_ambiguity() {
        let dir = temp_dir("model-file-discover-mmproj");
        let target = dir.join("model.gguf");
        write_gguf(
            &target,
            &[
                (
                    "general.architecture".into(),
                    gguf::Value::String("qwen4exp".into()),
                ),
                ("qwen4exp.embedding_length".into(), gguf::Value::U32(2048)),
            ],
            &["blk.0.attn_norm.weight"],
        );
        let file = ModelFile::open(&target).unwrap();
        assert_eq!(file.discover_mmproj(), None);

        // Wrong projection_dim is skipped even if named like an mmproj.
        let wrong = dir.join("mmproj-wrong.gguf");
        write_gguf(
            &wrong,
            &[
                (
                    "general.architecture".into(),
                    gguf::Value::String("clip".into()),
                ),
                (
                    "clip.vision.projector_type".into(),
                    gguf::Value::String("qwen3vl_merger".into()),
                ),
                ("clip.vision.projection_dim".into(), gguf::Value::U32(4096)),
            ],
            &["v.patch_embd.weight"],
        );
        assert_eq!(file.discover_mmproj(), None);

        // Arbitrarily named compatible projector is discovered by header alone.
        let right = dir.join("opaque_vision_blob.bin");
        write_gguf(
            &right,
            &[
                (
                    "general.architecture".into(),
                    gguf::Value::String("clip".into()),
                ),
                (
                    "clip.vision.projector_type".into(),
                    gguf::Value::String("qwen3vl_merger".into()),
                ),
                ("clip.vision.projection_dim".into(), gguf::Value::U32(2048)),
            ],
            &["v.patch_embd.weight"],
        );
        assert_eq!(file.discover_mmproj(), Some(right.clone()));

        // Two compatible projectors are ambiguous -> None.
        let second = dir.join("another_vision_blob.bin");
        std::fs::copy(&right, &second).unwrap();
        assert_eq!(file.discover_mmproj(), None);

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn discover_mtp_matches_gguf_and_folder_sidecars_and_rejects_mismatch_or_ambiguity() {
        let dir = temp_dir("model-file-discover-mtp");
        let target = dir.join("target.gguf");
        write_gguf(
            &target,
            &[
                (
                    "general.architecture".into(),
                    gguf::Value::String("qwen35moe".into()),
                ),
                ("qwen35moe.embedding_length".into(), gguf::Value::U32(1024)),
                ("tokenizer.ggml.tokens".into(), token_array(16)),
            ],
            &["blk.0.attn_q.weight"],
        );
        let file = ModelFile::open(&target).unwrap();
        assert_eq!(file.discover_mtp(), None);

        // Full model carrying blk.0 + nextn.eh_proj is not an MTP sidecar.
        let full_with_mtp = dir.join("other_full.gguf");
        write_gguf(
            &full_with_mtp,
            &[
                (
                    "general.architecture".into(),
                    gguf::Value::String("qwen35moe".into()),
                ),
                ("qwen35moe.embedding_length".into(), gguf::Value::U32(1024)),
                ("tokenizer.ggml.tokens".into(), token_array(16)),
            ],
            &["blk.0.attn_q.weight", "blk.40.nextn.eh_proj.weight"],
        );
        assert_eq!(file.discover_mtp(), None);

        // Vocab-mismatched GGUF MTP sidecar is rejected.
        let bad_vocab = dir.join("sidecar_wrong_vocab.bin");
        write_gguf(
            &bad_vocab,
            &[
                (
                    "general.architecture".into(),
                    gguf::Value::String("qwen35moe".into()),
                ),
                ("qwen35moe.embedding_length".into(), gguf::Value::U32(1024)),
                ("tokenizer.ggml.tokens".into(), token_array(32)),
            ],
            &["blk.40.nextn.eh_proj.weight"],
        );
        assert_eq!(file.discover_mtp(), None);

        // Arbitrarily named compatible GGUF MTP sidecar is discovered.
        let good_gguf = dir.join("opaque_draft.bin");
        write_gguf(
            &good_gguf,
            &[
                (
                    "general.architecture".into(),
                    gguf::Value::String("qwen35moe".into()),
                ),
                ("qwen35moe.embedding_length".into(), gguf::Value::U32(1024)),
                ("tokenizer.ggml.tokens".into(), token_array(16)),
            ],
            &["blk.40.nextn.eh_proj.weight"],
        );
        assert_eq!(file.discover_mtp(), Some(good_gguf.clone()));

        // Adding a compatible HF/MLX MTP folder makes discovery ambiguous -> None.
        let good_folder = dir.join("opaque_draft_dir");
        std::fs::create_dir(&good_folder).unwrap();
        std::fs::write(
            good_folder.join("config.json"),
            r#"{"model_type":"qwen3_5_mtp","text_config":{"hidden_size":1024,"vocab_size":16}}"#,
        )
        .unwrap();
        std::fs::write(good_folder.join("custom_weights.safetensors"), b"").unwrap();
        assert_eq!(file.discover_mtp(), None);

        // Removing the GGUF sidecar leaves the sole compatible HF/MLX MTP folder.
        std::fs::remove_file(&good_gguf).unwrap();
        assert_eq!(file.discover_mtp(), Some(good_folder.clone()));

        // Changing the folder's hidden_size makes it incompatible -> None.
        std::fs::write(
            good_folder.join("config.json"),
            r#"{"model_type":"qwen3_5_mtp","text_config":{"hidden_size":2048,"vocab_size":16}}"#,
        )
        .unwrap();
        assert_eq!(file.discover_mtp(), None);

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn folder_model_discovers_sidecar_inside_folder_and_in_parent() {
        let dir = temp_dir("model-file-folder-sidecar");
        let model_dir = dir.join("qwen_folder");
        std::fs::create_dir(&model_dir).unwrap();
        small_qwen3_folder(&model_dir);
        let file = ModelFile::open(&model_dir).unwrap();
        let hidden = target_hidden(file.header()).unwrap();
        assert_eq!(file.discover_mmproj(), None);

        // Compatible projector placed in parent directory is found.
        let parent_proj = dir.join("parent_vision.bin");
        write_gguf(
            &parent_proj,
            &[
                (
                    "general.architecture".into(),
                    gguf::Value::String("clip".into()),
                ),
                (
                    "clip.vision.projector_type".into(),
                    gguf::Value::String("qwen3vl_merger".into()),
                ),
                (
                    "clip.vision.projection_dim".into(),
                    gguf::Value::U32(hidden as u32),
                ),
            ],
            &["v.patch_embd.weight"],
        );
        assert_eq!(file.discover_mmproj(), Some(parent_proj.clone()));

        // A projector inside the checkpoint folder takes precedence (nearest scope).
        let inner_proj = model_dir.join("inner_vision.bin");
        std::fs::copy(&parent_proj, &inner_proj).unwrap();
        assert_eq!(file.discover_mmproj(), Some(inner_proj));

        std::fs::remove_dir_all(&dir).unwrap();
    }
}
