//! What `/props` says of the model a Metal seat serves (`engine.model`): [`serve::ModelProps`], read
//! once at the open from the file the seat loaded, so the step does no work for it.
//!
//! The app keeps a conversation's engine state only against a model the server names, so every
//! seat states one, through [`engine_props`]: the one function the seats build their
//! [`EngineProps`] with. The rules are the CUDA seats' (`gpu-gates` `bind.rs` `model_props`):
//! the architecture, the type that holds the most bytes of the tensors a step reads (the token
//! embedding and the tensors no step reads left out), the bytes of every shard on disk, the layer
//! and expert counts and the training context; a fact the file does not state is left out of the
//! props and named on one line ([`Facts::line`]), never guessed.
//!
//! A GGUF split and a checkpoint folder differ in four facts only. Both are a [`Split`] (a
//! folder's header carries the architecture, `block_count`, `context_length` and `expert_*` keys
//! its map writes from `config.json`, and every tensor), so the architecture reader
//! ([`model::arch::spec`]) gives the layer and expert counts of either. A GGUF's `format` is
//! `gguf`, its `quant` the dominant type of its tensors, its `bytes` and `files` its shards. A
//! folder's `format` is `safetensors`, its `bytes` and `files` its `.safetensors` files (the list
//! the cache identity digests, [`cacheid::folder_shards`]) and its `quant` what its `config.json`
//! states: an MLX `quantization` block's `bits` and `group_size` (`mlx-4bit-g64`; a `mode` other
//! than MLX's default affine is named, `mlx-mxfp4-4bit-g32`). A module with an entry of its own in
//! that block is not weighed against the block's default, and a folder whose config has no such
//! block (a ModelOpt or FP8 one) leaves its quant out by name. The cache identity's own labels
//! (`mlx`, `ftype-N`) are another thing and are not changed here: a cache file names the one it
//! was written under.

use std::fs;
use std::path::Path;

use gguf::Split;
use model::arch::TrustTier;
use model::placement::{ModelTensors, Role};
use model_hf::ModelFile;
use serde_json::Value;
use serve::cachefile::Identity;
use serve::{EngineProps, ModelProps};

use crate::agent::cacheid;
use crate::agent::refuse::NAME;

/// A fact of `engine.model` the file does not state, by its JSON key, with why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unstated {
    pub fact: &'static str,
    pub why: String,
}

/// What a seat states of its model, and the facts it leaves out.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Facts {
    pub model: ModelProps,
    pub unstated: Vec<Unstated>,
}

impl Facts {
    fn left_out(&mut self, fact: &'static str, why: impl Into<String>) {
        self.unstated.push(Unstated {
            fact,
            why: why.into(),
        });
    }

    /// One line naming every fact left out and why (facts left out for one reason share it);
    /// `None` when none is.
    #[must_use]
    pub fn line(&self) -> Option<String> {
        let mut groups: Vec<(Vec<&str>, &str)> = Vec::new();
        for u in &self.unstated {
            match groups.iter_mut().find(|(_, why)| *why == u.why) {
                Some((names, _)) => names.push(u.fact),
                None => groups.push((vec![u.fact], &u.why)),
            }
        }
        if groups.is_empty() {
            return None;
        }
        let parts: Vec<String> = groups
            .iter()
            .map(|(names, why)| format!("{} ({why})", names.join(", ")))
            .collect();
        Some(format!(
            "{NAME}: /props engine.model leaves out {}",
            parts.join("; ")
        ))
    }
}

/// The type name that holds the most bytes of the tensors a step reads: the row-gathered tables
/// (the token embedding, the engram tables) and the tensors no step reads are no part of the
/// count. Equal totals go to the name that sorts last, as `bind.rs` does. `None` for a model with
/// no such tensor.
fn dominant_type(model: &ModelTensors) -> Option<String> {
    let mut by_type: std::collections::BTreeMap<&'static str, u64> =
        std::collections::BTreeMap::new();
    for t in &model.tensors {
        let gathered_or_unread = matches!(
            t.role,
            Role::TokenEmbedding
                | Role::EngramTable
                | Role::EngramHash
                | Role::Unread
                | Role::Unused
        );
        if let (false, Some(name)) = (gathered_or_unread, t.ty.name()) {
            *by_type.entry(name).or_default() += t.file_bytes;
        }
    }
    by_type
        .iter()
        .max_by_key(|&(_, &bytes)| bytes)
        .map(|(&name, _)| name.to_owned())
}

/// What `split`'s header states: the architecture and the training context from its keys, and the
/// layer and expert counts (and, with `quant_of_tensors`, the quant) from the architecture
/// reader's classification of its tensors. A reader that refuses the header leaves those facts out
/// with its refusal.
fn read_header(split: &Split, trust: TrustTier, quant_of_tensors: bool) -> Facts {
    let mut facts = Facts {
        model: ModelProps {
            arch: split.architecture().map(str::to_owned),
            ctx_train: split.arch_get_u64("context_length"),
            trust: Some(trust.as_str().to_owned()),
            ..ModelProps::default()
        },
        unstated: Vec::new(),
    };
    if facts.model.arch.is_none() {
        facts.left_out("arch", "the header names no general.architecture");
    }
    if facts.model.ctx_train.is_none() {
        let key = split.arch_key("context_length");
        facts.left_out("ctx_train", format!("the header states no {key}"));
    }
    match model::arch::spec(split) {
        Ok(read) => {
            if quant_of_tensors {
                facts.model.quant = dominant_type(&read.tensors);
                if facts.model.quant.is_none() {
                    facts.left_out("quant", "no tensor a step reads names a type");
                }
            }
            facts.model.n_layers = u64::try_from(read.tensors.layers).ok();
            facts.model.n_experts = Some(read.tensors.experts);
            facts.model.n_experts_used = Some(read.tensors.experts_used);
        }
        Err(e) => {
            let why = format!("the architecture reader refuses the header: {e}");
            let reader_facts: &[&'static str] = if quant_of_tensors {
                &["quant", "n_layers", "n_experts", "n_experts_used"]
            } else {
                &["n_layers", "n_experts", "n_experts_used"]
            };
            for fact in reader_facts {
                facts.left_out(fact, why.clone());
            }
        }
    }
    facts
}

/// The facts a header states ([`of_gguf`] and [`of_folder`] add what the disk holds).
#[must_use]
pub fn of_header(split: &Split, trust: TrustTier) -> Facts {
    read_header(split, trust, true)
}

/// The facts of a GGUF split: its header's, and the lengths of its shard files on disk.
#[must_use]
pub fn of_gguf(split: &Split, trust: TrustTier) -> Facts {
    let mut facts = of_header(split, trust);
    facts.model.format = Some("gguf".to_owned());
    facts.model.files = u64::try_from(split.shard_count()).ok();
    let mut total = 0u64;
    let mut unread = None;
    for i in 0..split.shard_count() {
        match split.shard_path(i).map(|p| (p, fs::metadata(p))) {
            Some((_, Ok(m))) => total += m.len(),
            Some((p, Err(e))) => {
                unread.get_or_insert(format!("{}: {e}", p.display()));
            }
            None => {
                unread.get_or_insert(format!("shard {i} names no file"));
            }
        }
    }
    match unread {
        None => facts.model.bytes = Some(total),
        Some(why) => facts.left_out("bytes", why),
    }
    facts
}

/// The quant label the config of the checkpoint folder `dir` states, or why it states none.
fn folder_quant(dir: &Path) -> Result<String, String> {
    let path = dir.join("config.json");
    let text = fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let config: Value =
        serde_json::from_str(&text).map_err(|e| format!("{}: not JSON: {e}", path.display()))?;
    let Some(block) = config.get("quantization").and_then(Value::as_object) else {
        let method = config
            .get("quantization_config")
            .and_then(|q| q.get("quant_method"))
            .and_then(Value::as_str);
        return Err(match method {
            Some(m) => format!(
                "config.json holds no MLX `quantization` block (its quantization_config names \
                 quant_method {m})"
            ),
            None => "config.json holds no MLX `quantization` block".to_owned(),
        });
    };
    let number = |key: &str| {
        block
            .get(key)
            .and_then(Value::as_u64)
            .ok_or_else(|| format!("the `quantization` block states no integer `{key}`"))
    };
    let (bits, group) = (number("bits")?, number("group_size")?);
    match block.get("mode") {
        None => Ok(format!("mlx-{bits}bit-g{group}")),
        Some(Value::String(mode)) if mode == "affine" => Ok(format!("mlx-{bits}bit-g{group}")),
        Some(Value::String(mode)) => Ok(format!("mlx-{mode}-{bits}bit-g{group}")),
        Some(_) => Err("the `quantization` block's `mode` is no string".to_owned()),
    }
}

/// The sizes of the `.safetensors` files of the checkpoint folder `dir`, in name order.
fn folder_shard_sizes(dir: &Path) -> Result<Vec<u64>, String> {
    cacheid::folder_shards(dir)?
        .iter()
        .map(|p| {
            fs::metadata(p)
                .map(|m| m.len())
                .map_err(|e| format!("{}: {e}", p.display()))
        })
        .collect()
}

/// The facts of the checkpoint folder `dir`, whose header is `split`: the header's but the quant,
/// and the folder's own `.safetensors` bytes and count and the quant its config states.
#[must_use]
pub fn of_folder(dir: &Path, split: &Split, trust: TrustTier) -> Facts {
    let mut facts = read_header(split, trust, false);
    facts.model.format = Some("safetensors".to_owned());
    match folder_shard_sizes(dir) {
        Ok(sizes) if !sizes.is_empty() => {
            facts.model.bytes = Some(sizes.iter().sum());
            facts.model.files = u64::try_from(sizes.len()).ok();
        }
        Ok(_) => {
            let why = format!("{} holds no .safetensors file", dir.display());
            facts.left_out("bytes", why.clone());
            facts.left_out("files", why);
        }
        Err(why) => {
            facts.left_out("bytes", why.clone());
            facts.left_out("files", why);
        }
    }
    match folder_quant(dir) {
        Ok(quant) => facts.model.quant = Some(quant),
        Err(why) => facts.left_out("quant", why),
    }
    facts
}

/// The facts of the model `file` opened from `path`: a GGUF split's or a checkpoint folder's.
#[must_use]
pub fn of_file(file: &ModelFile, path: &Path, trust: TrustTier) -> Facts {
    match file {
        ModelFile::Gguf(split) => of_gguf(split, trust),
        ModelFile::Folder(_) => of_folder(path, file.header(), trust),
    }
}

/// `engine.model` of a seat serving `file` (opened from `path`, in a session that judged it
/// `trust`): [`of_file`]'s facts, and every fact the file leaves out named on one line on stderr.
/// Read it while the file is in hand, before the seat lets the file go.
#[must_use]
pub fn model_props(file: &ModelFile, path: &Path, trust: TrustTier) -> ModelProps {
    let facts = of_file(file, path, trust);
    if let Some(line) = facts.line() {
        eprintln!("{line}");
    }
    facts.model
}

/// The props of a seat that serves the model `model` ([`model_props`]), whose cache files are
/// named by `cache_identity`: the one place a Metal seat's [`EngineProps`] is built, so no seat
/// states no model.
#[must_use]
pub fn engine_props(model: ModelProps, cache_identity: Option<Identity>) -> EngineProps {
    EngineProps {
        model: Some(model),
        cache_identity,
        ..EngineProps::default()
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::{Path, PathBuf};

    use gguf::write::{Layout, TensorDecl};
    use gguf::{GgmlType, Split, Value};
    use model::arch::TrustTier;
    use model::placement::{ModelTensor, ModelTensors, Role};

    use super::*;
    use crate::instance;

    /// A scratch directory, empty.
    fn scratch(what: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("bloomery-props-{what}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("a scratch dir");
        dir
    }

    /// The Qwen3.6-35B-A3B synthetic file's header and tensor table as a split whose one shard is
    /// `at` (a file on disk or not).
    fn synthetic(at: &Path) -> Split {
        let (header, len) = crate::arch::synthetic_header();
        Split::from_headers(vec![(at.to_path_buf(), header, len)]).expect("the header opens")
    }

    /// A tensor of `ty` and `bytes` in `role`.
    fn tensor(name: &str, role: Role, ty: GgmlType, bytes: u64) -> ModelTensor {
        ModelTensor {
            name: name.to_owned(),
            shard: 0,
            layer: None,
            role,
            ty,
            dims: vec![1],
            file_bytes: bytes,
            gathered_rows: None,
        }
    }

    fn tensors(of: Vec<ModelTensor>) -> ModelTensors {
        ModelTensors {
            tensors: of,
            layers: 1,
            experts: 0,
            experts_used: 0,
            bf16_words: |_| false,
            dense_slab: None,
        }
    }

    /// A header whose architecture no reader reads: one tensor, a context length.
    fn unreadable_header() -> Split {
        let kvs = vec![
            (
                gguf::GENERAL_ARCHITECTURE.to_owned(),
                Value::String("nonesuch".to_owned()),
            ),
            ("nonesuch.context_length".to_owned(), Value::U32(4096)),
        ];
        let id = GgmlType::F32.as_u32();
        let (_, blck, tsz) = gguf::ggml_type_info(id).expect("a sized type");
        let dims = vec![8];
        let decl = TensorDecl {
            name: "token_embd.weight".to_owned(),
            nbytes: gguf::tensor_bytes(blck, tsz, &dims).expect("a size"),
            dims,
            type_id: id,
        };
        let layout = Layout::new(&kvs, vec![decl]).expect("lays out");
        Split::header_only(PathBuf::from("nonesuch.gguf"), &layout).expect("opens")
    }

    /// What a header of the Qwen3.6 synthetic file states, from the shape row it is made at.
    #[test]
    fn a_gguf_header_states_the_files_facts() {
        let split = synthetic(Path::new("synthetic.gguf"));
        let facts = of_header(&split, TrustTier::Verified);
        let moe = instance::QWEN35MOE_A3B.key.routed().expect("a routed row");
        assert_eq!(
            facts.model,
            ModelProps {
                arch: Some("qwen35moe".to_owned()),
                quant: Some("q4_K".to_owned()),
                n_layers: Some(2),
                n_experts: Some(u64::from(moe.router.experts)),
                n_experts_used: Some(u64::from(moe.top_k)),
                ctx_train: Some(262_144),
                trust: Some("verified".to_owned()),
                ..ModelProps::default()
            }
        );
        assert_eq!(facts.unstated, []);
    }

    /// The type of `/props`' `quant` is the one that holds the most bytes of the tensors a step
    /// reads: a gathered table (the token embedding) and a tensor no step reads hold more bytes
    /// here than any weight and are no part of the count. Mutant: the exclusion dropped.
    #[test]
    fn the_quant_counts_the_tensors_a_step_reads() {
        let all = tensors(vec![
            tensor(
                "token_embd.weight",
                Role::TokenEmbedding,
                GgmlType::Q8_0,
                900,
            ),
            tensor("blk.0.unread", Role::Unread, GgmlType::F16, 800),
            tensor("blk.0.mtp", Role::Unused, GgmlType::BF16, 700),
            tensor("blk.0.attn_q", Role::Attention, GgmlType::Q4_K, 100),
            tensor(
                "blk.0.ffn_down_exps",
                Role::RoutedExperts,
                GgmlType::Q4_K,
                300,
            ),
            tensor("output.weight", Role::Head, GgmlType::Q6_K, 350),
        ]);
        assert_eq!(dominant_type(&all), Some("q4_K".to_owned()));
        assert_eq!(dominant_type(&tensors(Vec::new())), None);
    }

    /// A GGUF split's bytes are its shard files' lengths on disk and its files their count; a shard
    /// that cannot be read leaves both the bytes and the count's honest half out by name.
    #[test]
    fn a_gguf_splits_bytes_are_its_files_on_disk() {
        let dir = scratch("gguf");
        let shard = dir.join("model.gguf");
        fs::write(&shard, vec![0u8; 1234]).expect("a shard");
        let facts = of_gguf(&synthetic(&shard), TrustTier::Verified);
        assert_eq!(facts.model.format.as_deref(), Some("gguf"));
        assert_eq!(facts.model.bytes, Some(1234));
        assert_eq!(facts.model.files, Some(1));
        assert_eq!(facts.unstated, []);

        let gone = of_gguf(&synthetic(&dir.join("gone.gguf")), TrustTier::Verified);
        assert_eq!(gone.model.bytes, None);
        assert_eq!(gone.model.files, Some(1));
        assert_eq!(
            gone.unstated.iter().map(|u| u.fact).collect::<Vec<_>>(),
            ["bytes"]
        );
        fs::remove_dir_all(dir).expect("cleaned");
    }

    /// A checkpoint folder's bytes are its `.safetensors` files and nothing else beside them, its
    /// files their count, its quant what its config's `quantization` block says (bits and group),
    /// and the rest is its header's.
    #[test]
    fn a_checkpoint_folder_states_its_bits_group_and_shard_bytes() {
        let dir = scratch("folder");
        fs::write(
            dir.join("config.json"),
            r#"{"model_type":"x","quantization":{"group_size":64,"bits":4,"mode":"affine"}}"#,
        )
        .expect("a config");
        fs::write(dir.join("model-00001-of-00002.safetensors"), vec![0u8; 100]).expect("a shard");
        fs::write(dir.join("model-00002-of-00002.safetensors"), vec![0u8; 250]).expect("a shard");
        fs::write(dir.join("tokenizer.json"), vec![0u8; 999]).expect("a tokenizer");
        let facts = of_folder(&dir, &synthetic(&dir), TrustTier::Verified);
        assert_eq!(
            facts.model,
            ModelProps {
                format: Some("safetensors".to_owned()),
                arch: Some("qwen35moe".to_owned()),
                quant: Some("mlx-4bit-g64".to_owned()),
                bytes: Some(350),
                files: Some(2),
                n_layers: Some(2),
                n_experts: facts.model.n_experts,
                n_experts_used: facts.model.n_experts_used,
                ctx_train: Some(262_144),
                trust: Some("verified".to_owned()),
            }
        );
        assert_eq!(facts.unstated, []);
        fs::remove_dir_all(dir).expect("cleaned");
    }

    /// A mode other than MLX's default names itself in the label.
    #[test]
    fn a_mode_other_than_affine_names_itself() {
        let dir = scratch("mode");
        fs::write(
            dir.join("config.json"),
            r#"{"quantization":{"group_size":32,"bits":4,"mode":"mxfp4"}}"#,
        )
        .expect("a config");
        fs::write(dir.join("model.safetensors"), vec![0u8; 8]).expect("a shard");
        let facts = of_folder(&dir, &synthetic(&dir), TrustTier::Verified);
        assert_eq!(facts.model.quant.as_deref(), Some("mlx-mxfp4-4bit-g32"));
        fs::remove_dir_all(dir).expect("cleaned");
    }

    /// What a folder does not state is left out by name and never guessed: a config with no MLX
    /// block, a folder with no config, one with no shard.
    #[test]
    fn what_a_folder_does_not_state_is_left_out_by_name() {
        let names = |f: &Facts| f.unstated.iter().map(|u| u.fact).collect::<Vec<_>>();

        let dir = scratch("none");
        fs::write(
            dir.join("config.json"),
            r#"{"quantization_config":{"quant_method":"fp8"}}"#,
        )
        .expect("a config");
        fs::write(dir.join("model.safetensors"), vec![0u8; 8]).expect("a shard");
        let facts = of_folder(&dir, &synthetic(&dir), TrustTier::Verified);
        assert_eq!(facts.model.quant, None);
        assert_eq!(facts.model.bytes, Some(8));
        assert_eq!(names(&facts), ["quant"]);
        assert!(
            facts.unstated[0].why.contains("fp8"),
            "{:?}",
            facts.unstated
        );

        fs::remove_file(dir.join("config.json")).expect("config removed");
        let facts = of_folder(&dir, &synthetic(&dir), TrustTier::Verified);
        assert_eq!(names(&facts), ["quant"]);

        fs::remove_file(dir.join("model.safetensors")).expect("shard removed");
        let facts = of_folder(&dir, &synthetic(&dir), TrustTier::Verified);
        assert_eq!((facts.model.bytes, facts.model.files), (None, None));
        assert_eq!(names(&facts), ["bytes", "files", "quant"]);
        fs::remove_dir_all(dir).expect("cleaned");
    }

    /// A header no reader reads still states its architecture and context length, and leaves the
    /// facts that need the reader's tensors out, each by name with the reader's refusal.
    #[test]
    fn a_header_no_reader_reads_leaves_the_reader_facts_out_by_name() {
        let facts = of_header(&unreadable_header(), TrustTier::CapabilityMatched);
        assert_eq!(facts.model.arch.as_deref(), Some("nonesuch"));
        assert_eq!(facts.model.ctx_train, Some(4096));
        assert_eq!(facts.model.trust.as_deref(), Some("capability-matched"));
        assert_eq!(
            (
                &facts.model.quant,
                facts.model.n_layers,
                facts.model.n_experts,
                facts.model.n_experts_used
            ),
            (&None, None, None, None)
        );
        let named: Vec<_> = facts.unstated.iter().map(|u| u.fact).collect();
        assert_eq!(named, ["quant", "n_layers", "n_experts", "n_experts_used"]);
        assert!(
            facts.unstated.iter().all(|u| u.why.contains("nonesuch")),
            "{:?}",
            facts.unstated
        );
    }

    /// The line a seat prints names each fact left out; a seat that leaves none out prints none.
    #[test]
    fn the_line_names_every_fact_left_out() {
        let none = of_header(&synthetic(Path::new("s.gguf")), TrustTier::Verified);
        assert_eq!(none.line(), None);
        let some = of_header(&unreadable_header(), TrustTier::Verified);
        let line = some.line().expect("a line");
        for name in ["quant", "n_layers", "n_experts", "n_experts_used"] {
            assert!(line.contains(name), "{line}");
        }
    }

    /// A seat's props carry the model it read and the identity of its cache files, and nothing
    /// else a seat has no fact of. Mutant: the model left out.
    #[test]
    fn a_seats_props_carry_the_model_and_the_identity() {
        let facts = of_header(&synthetic(Path::new("s.gguf")), TrustTier::Verified);
        let props = engine_props(facts.model.clone(), None);
        assert_eq!(props.model, Some(facts.model));
        assert!(props.cache_identity.is_none());
    }
}
