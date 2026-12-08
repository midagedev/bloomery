//! Format-agnostic, content-driven artifact probing (`ArtifactProbe`).
//!
//! Identifies local model artifacts (GGUF files, HF safetensors folders, MLX
//! safetensors folders, or standalone `.safetensors` files) purely from their
//! binary headers, tensor names, and `config.json` — never from user- or
//! uploader-chosen filenames.

use std::collections::BTreeSet;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use gguf::Split;
use safetensors::{Folder, Safetensors};
use serde_json::Value as Json;

/// On-disk container format detected by content (magic bytes / metadata).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArtifactFormat {
    /// GGUF single file or multi-shard split (magic `"GGUF"`).
    Gguf,
    /// Hugging Face safetensors directory (`config.json` + indexed or unindexed `*.safetensors`).
    HfSafetensors,
    /// MLX quantized safetensors directory (`config.json` with `"quantization"` or unindexed MLX tensors).
    MlxSafetensors,
    /// Standalone `.safetensors` file without a surrounding `config.json`.
    SingleSafetensors,
}

/// Functional role of an artifact, inferred from headers and tensor keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArtifactRole {
    /// Full language model target (may also bundle in-file MTP layers).
    TargetModel,
    /// Standalone Multi-Token Prediction (NextN / MTP) draft layer.
    MtpDraft,
    /// Standalone DFlash / DSpark block-diffusion draft model.
    DFlashDraft,
    /// Vision / multimodal projector (`clip` / `mmproj` / vision tower).
    VisionProjector,
    /// Valid weight container whose role could not be classified unambiguously.
    Unknown,
}

/// Content-probed summary of a local model or sidecar artifact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Artifact {
    pub path: PathBuf,
    pub format: ArtifactFormat,
    pub role: ArtifactRole,
    pub arch: Option<String>,
    pub hidden: Option<usize>,
    pub vocab: Option<usize>,
    pub n_trunk: Option<usize>,
    pub has_in_file_mtp: bool,
}

impl Artifact {
    /// Whether this sidecar artifact is geometrically compatible with `target`.
    #[must_use]
    pub fn compatible_with(&self, target: &Artifact) -> bool {
        if let (Some(a), Some(b)) = (self.hidden, target.hidden)
            && a != b
        {
            return false;
        }
        if let (Some(a), Some(b)) = (self.vocab, target.vocab)
            && a != b
        {
            return false;
        }
        if self.role == ArtifactRole::MtpDraft
            && let (Some(a), Some(b)) = (&self.arch, &target.arch)
            && a != b
        {
            return false;
        }
        true
    }
}

/// Why a path could not be probed as a recognized model artifact.
#[derive(Debug, thiserror::Error)]
pub enum ProbeError {
    #[error("{path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("{path}: {detail}")]
    Format { path: PathBuf, detail: String },
}

/// Probe any local path (file or directory) purely by its content headers and
/// metadata, independent of filename conventions.
pub fn probe(path: &Path) -> Result<Artifact, ProbeError> {
    if path.is_dir() {
        return probe_dir(path);
    }
    let magic = read_magic(path)?;
    if magic.starts_with(b"GGUF") {
        return probe_gguf(path);
    }
    if looks_like_safetensors(&magic) {
        return probe_single_safetensors(path);
    }
    Err(ProbeError::Format {
        path: path.to_path_buf(),
        detail: "unrecognized file format (not GGUF or safetensors)".to_string(),
    })
}

/// Discover compatible sidecars of role `want` beside `target` (same directory,
/// direct subdirectories, and resolved symlink parent directory if different),
/// purely by probing headers/JSON — never by filename prefix.
///
/// Results are sorted deterministically by canonical path and deduplicated.
pub fn discover_sidecars(target: &Path, want: ArtifactRole) -> Vec<Artifact> {
    let Ok(target_art) = probe(target) else {
        return Vec::new();
    };
    let target_canon = target.canonicalize().ok();
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Some(p) = target.parent() {
        dirs.push(p.to_path_buf());
    }
    if let Some(canon) = &target_canon
        && let Some(p) = canon.parent()
        && !dirs
            .iter()
            .any(|d| d.canonicalize().ok().as_deref() == Some(p))
    {
        dirs.push(p.to_path_buf());
    }

    let mut seen: BTreeSet<PathBuf> = BTreeSet::new();
    let mut out: Vec<Artifact> = Vec::new();
    for dir in dirs {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
        paths.sort();
        for p in paths {
            let key = p.canonicalize().unwrap_or_else(|_| p.clone());
            if target_canon.as_ref() == Some(&key) || !seen.insert(key) {
                continue;
            }
            if let Ok(art) = probe(&p)
                && art.role == want
                && art.compatible_with(&target_art)
            {
                out.push(art);
            }
        }
    }
    out
}

fn read_magic(path: &Path) -> Result<[u8; 16], ProbeError> {
    let mut f = File::open(path).map_err(|source| ProbeError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut buf = [0u8; 16];
    let n = f.read(&mut buf).map_err(|source| ProbeError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    if n < 8 {
        return Err(ProbeError::Format {
            path: path.to_path_buf(),
            detail: "file shorter than 8 bytes".to_string(),
        });
    }
    Ok(buf)
}

fn looks_like_safetensors(magic: &[u8; 16]) -> bool {
    let header_len = u64::from_le_bytes(magic[0..8].try_into().expect("8 bytes"));
    (2..=100 * 1024 * 1024).contains(&header_len) && magic[8] == b'{'
}

fn probe_gguf(path: &Path) -> Result<Artifact, ProbeError> {
    // Skip non-first shards (split.no > 0) cleanly so directory scans don't duplicate splits.
    let split = Split::open(path).map_err(|e| ProbeError::Format {
        path: path.to_path_buf(),
        detail: e.to_string(),
    })?;
    let arch = split.architecture().map(str::to_owned);
    let prefix = arch.as_deref().unwrap_or("");
    let u_key = |suffix: &str| -> Option<usize> {
        split
            .value(&format!("{prefix}.{suffix}"))
            .and_then(|v| v.as_u64())
            .and_then(|n| usize::try_from(n).ok())
    };
    let hidden = u_key("embedding_length");
    let block_count = u_key("block_count");
    let nextn = u_key("nextn_predict_layers").unwrap_or(0);
    let vocab = u_key("vocab_size").or_else(|| {
        split
            .find("token_embd.weight")
            .and_then(|(_, t)| t.dims.get(1).copied())
            .and_then(|n| usize::try_from(n).ok())
    });

    let has_clip_key = split.value("clip.projector_type").is_some()
        || split.value("clip.has_vision_encoder").is_some()
        || arch.as_deref() == Some("clip");
    let has_dflash_key = arch.as_deref() == Some("dflash")
        || split.keys().iter().any(|(k, _)| k.starts_with("dflash."));

    let mut has_eh_proj = false;
    let mut has_trunk_blk0 = false;
    let mut has_vision_blk = false;
    for (_, t) in split.iter_tensors() {
        if t.name.contains("nextn.eh_proj") {
            has_eh_proj = true;
        }
        if t.name.starts_with("blk.0.attn_") || t.name.starts_with("blk.0.ssm_") {
            has_trunk_blk0 = true;
        }
        if t.name.starts_with("v.blk.") || t.name.starts_with("mm.") {
            has_vision_blk = true;
        }
    }

    let (role, n_trunk, has_in_file_mtp) = if has_clip_key || (has_vision_blk && !has_trunk_blk0) {
        (ArtifactRole::VisionProjector, None, false)
    } else if has_dflash_key {
        (ArtifactRole::DFlashDraft, None, false)
    } else if has_eh_proj && !has_trunk_blk0 {
        let trunk = block_count.and_then(|b| b.checked_sub(nextn.max(1)));
        (ArtifactRole::MtpDraft, trunk, false)
    } else {
        let trunk = block_count.map(|b| b.saturating_sub(nextn));
        let in_file = nextn > 0 && has_eh_proj;
        (ArtifactRole::TargetModel, trunk, in_file)
    };

    Ok(Artifact {
        path: path.to_path_buf(),
        format: ArtifactFormat::Gguf,
        role,
        arch,
        hidden,
        vocab,
        n_trunk,
        has_in_file_mtp,
    })
}

fn classify_safetensors_names<'a>(names: impl Iterator<Item = &'a str>) -> ArtifactRole {
    let mut has_mtp = false;
    let mut has_dflash = false;
    let mut has_trunk = false;
    let mut has_vision = false;
    for name in names {
        if name.starts_with("mtp.") || name.contains("nextn.") || name.contains("eh_proj") {
            has_mtp = true;
        }
        if name.contains("dflash") || name == "fc.weight" || name == "hidden_norm.weight" {
            has_dflash = true;
        }
        if name.contains("layers.0.self_attn")
            || name.contains("layers.0.linear_attn")
            || name.contains("layers.0.mixer")
            || name.contains("embed_tokens")
        {
            has_trunk = true;
        }
        if name.starts_with("visual.")
            || name.starts_with("vision_tower.")
            || name.starts_with("mm_projector.")
        {
            has_vision = true;
        }
    }
    if has_dflash && !has_trunk {
        ArtifactRole::DFlashDraft
    } else if has_mtp && !has_trunk {
        ArtifactRole::MtpDraft
    } else if has_vision && !has_trunk {
        ArtifactRole::VisionProjector
    } else if has_trunk {
        ArtifactRole::TargetModel
    } else {
        ArtifactRole::Unknown
    }
}

fn probe_single_safetensors(path: &Path) -> Result<Artifact, ProbeError> {
    let st = Safetensors::open(path).map_err(|e| ProbeError::Format {
        path: path.to_path_buf(),
        detail: e.to_string(),
    })?;
    let role = classify_safetensors_names(st.names());
    let hidden = st
        .entry("mtp.fc.weight")
        .or_else(|| st.entry("mtp.eh_proj.weight"))
        .or_else(|| st.entry("eh_proj.weight"))
        .and_then(|e| e.shape.first().copied());
    Ok(Artifact {
        path: path.to_path_buf(),
        format: ArtifactFormat::SingleSafetensors,
        role,
        arch: None,
        hidden,
        vocab: None,
        n_trunk: None,
        has_in_file_mtp: false,
    })
}

fn json_usize(v: &Json, key: &str) -> Option<usize> {
    v.get(key)
        .and_then(|x| x.as_u64())
        .and_then(|n| usize::try_from(n).ok())
}

fn probe_dir(dir: &Path) -> Result<Artifact, ProbeError> {
    let cfg_path = dir.join("config.json");
    if cfg_path.is_file() {
        let text = std::fs::read_to_string(&cfg_path).map_err(|source| ProbeError::Io {
            path: cfg_path.clone(),
            source,
        })?;
        let cfg: Json = serde_json::from_str(&text).map_err(|e| ProbeError::Format {
            path: cfg_path,
            detail: e.to_string(),
        })?;
        let text_cfg = cfg
            .get("text_config")
            .filter(|v| v.is_object())
            .unwrap_or(&cfg);
        let is_mlx = cfg.get("quantization").is_some_and(|v| v.is_object());
        let format = if is_mlx {
            ArtifactFormat::MlxSafetensors
        } else {
            ArtifactFormat::HfSafetensors
        };
        let arch = cfg
            .get("model_type")
            .and_then(|v| v.as_str())
            .or_else(|| text_cfg.get("model_type").and_then(|v| v.as_str()))
            .map(str::to_owned);
        let hidden =
            json_usize(text_cfg, "hidden_size").or_else(|| json_usize(&cfg, "hidden_size"));
        let vocab = json_usize(text_cfg, "vocab_size").or_else(|| json_usize(&cfg, "vocab_size"));
        let n_trunk = json_usize(text_cfg, "num_hidden_layers")
            .or_else(|| json_usize(&cfg, "num_hidden_layers"));
        let nextn = json_usize(text_cfg, "num_nextn_predict_layers")
            .or_else(|| json_usize(&cfg, "num_nextn_predict_layers"))
            .unwrap_or(0);

        let role = if cfg.get("dflash_config").is_some()
            || cfg.get("speculators_config").is_some()
            || cfg.get("aux_hidden_state_layer_ids").is_some()
        {
            ArtifactRole::DFlashDraft
        } else if let Ok(folder) = Folder::open(dir) {
            classify_safetensors_names(folder.names())
        } else if let Ok(folder) = Folder::open(&dir.join("mtp")) {
            classify_safetensors_names(folder.names())
        } else {
            ArtifactRole::TargetModel
        };

        return Ok(Artifact {
            path: dir.to_path_buf(),
            format,
            role,
            arch,
            hidden,
            vocab,
            n_trunk,
            has_in_file_mtp: role == ArtifactRole::TargetModel && nextn > 0,
        });
    }

    // Directory without config.json: check safetensors directly (or `mtp/` subfolder).
    if let Ok(folder) = Folder::open(dir).or_else(|_| Folder::open(&dir.join("mtp"))) {
        let role = classify_safetensors_names(folder.names());
        return Ok(Artifact {
            path: dir.to_path_buf(),
            format: ArtifactFormat::MlxSafetensors,
            role,
            arch: None,
            hidden: None,
            vocab: None,
            n_trunk: None,
            has_in_file_mtp: false,
        });
    }

    Err(ProbeError::Format {
        path: dir.to_path_buf(),
        detail: "directory has no config.json and no *.safetensors".to_string(),
    })
}

#[cfg(test)]
mod tests {
    use std::fs::{self, File};
    use std::io::BufWriter;

    use gguf::Value;
    use gguf::quant::GgmlType;
    use gguf::write::{Layout, TensorDecl, Writer};

    use super::*;

    fn write_gguf(path: &Path, kvs: &[(String, Value)], tensors: &[(&str, Vec<u64>, GgmlType)]) {
        let mut raw = Vec::new();
        let mut decls = Vec::new();
        for (name, dims, ty) in tensors {
            let elems: u64 = dims.iter().product();
            let nbytes = match ty {
                GgmlType::F32 => elems * 4,
                _ => panic!("test helper only uses F32"),
            };
            decls.push(TensorDecl {
                name: (*name).to_string(),
                dims: dims.clone(),
                type_id: ty.as_u32(),
                nbytes,
            });
            raw.push(vec![0u8; nbytes as usize]);
        }
        let layout = Layout::new(kvs, decls).expect("layout");
        let mut w = Writer::new(BufWriter::new(File::create(path).unwrap()), layout).unwrap();
        for ((name, _, _), bytes) in tensors.iter().zip(&raw) {
            w.tensor(name, bytes).unwrap();
        }
        w.finish().unwrap();
    }

    fn write_st(path: &Path, names: &[(&str, &[usize])]) {
        let mut header = serde_json::Map::new();
        let mut off = 0usize;
        for (name, shape) in names {
            let n: usize = shape.iter().product();
            let bytes = n * 4;
            header.insert(
                (*name).to_string(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [off, off + bytes]
                }),
            );
            off += bytes;
        }
        let hbytes = serde_json::to_vec(&Json::Object(header)).unwrap();
        let mut out = (hbytes.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(&hbytes);
        out.resize(out.len() + off, 0);
        fs::write(path, out).unwrap();
    }

    #[test]
    fn probes_gguf_and_discovers_arbitrarily_named_sidecars() {
        let dir = std::env::temp_dir().join(format!("bloomery_probe_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        // Target GGUF with arbitrary filename.
        let target = dir.join("my_model.gguf");
        write_gguf(
            &target,
            &[
                (
                    "general.architecture".into(),
                    Value::String("qwen4exp".into()),
                ),
                ("qwen4exp.embedding_length".into(), Value::U32(64)),
                ("qwen4exp.vocab_size".into(), Value::U32(128)),
                ("qwen4exp.block_count".into(), Value::U32(4)),
            ],
            &[
                ("token_embd.weight", vec![64, 128], GgmlType::F32),
                ("blk.0.attn_q.weight", vec![64, 64], GgmlType::F32),
            ],
        );

        // Compatible MTP draft with completely non-standard filename ("foo.gguf").
        let mtp_ok = dir.join("foo.gguf");
        write_gguf(
            &mtp_ok,
            &[
                (
                    "general.architecture".into(),
                    Value::String("qwen4exp".into()),
                ),
                ("qwen4exp.embedding_length".into(), Value::U32(64)),
                ("qwen4exp.vocab_size".into(), Value::U32(128)),
                ("qwen4exp.block_count".into(), Value::U32(5)),
                ("qwen4exp.nextn_predict_layers".into(), Value::U32(1)),
            ],
            &[("blk.4.nextn.eh_proj.weight", vec![128, 64], GgmlType::F32)],
        );

        // Incompatible MTP draft (wrong hidden dim 32 vs 64).
        let mtp_bad = dir.join("wrong_dim.gguf");
        write_gguf(
            &mtp_bad,
            &[
                (
                    "general.architecture".into(),
                    Value::String("qwen4exp".into()),
                ),
                ("qwen4exp.embedding_length".into(), Value::U32(32)),
                ("qwen4exp.block_count".into(), Value::U32(5)),
                ("qwen4exp.nextn_predict_layers".into(), Value::U32(1)),
            ],
            &[("blk.4.nextn.eh_proj.weight", vec![64, 32], GgmlType::F32)],
        );

        // DFlash draft with arbitrary filename ("bar.gguf").
        let dflash = dir.join("bar.gguf");
        write_gguf(
            &dflash,
            &[
                (
                    "general.architecture".into(),
                    Value::String("dflash".into()),
                ),
                ("dflash.embedding_length".into(), Value::U32(64)),
            ],
            &[("fc.weight", vec![64, 64], GgmlType::F32)],
        );

        // Vision projector with arbitrary filename ("baz.gguf").
        let proj = dir.join("baz.gguf");
        write_gguf(
            &proj,
            &[
                ("general.architecture".into(), Value::String("clip".into())),
                (
                    "clip.projector_type".into(),
                    Value::String("qwen3vl".into()),
                ),
            ],
            &[("v.blk.0.attn_q.weight", vec![16, 16], GgmlType::F32)],
        );

        // Standalone single-file safetensors MTP with arbitrary filename.
        let st_mtp = dir.join("custom_draft.safetensors");
        write_st(&st_mtp, &[("mtp.eh_proj.weight", &[64, 128])]);

        // Unindexed HF DFlash folder with arbitrary safetensors filename.
        let hf_dflash = dir.join("some_folder");
        fs::create_dir_all(&hf_dflash).unwrap();
        fs::write(
            hf_dflash.join("config.json"),
            r#"{"hidden_size": 64, "dflash_config": {"mask_token_id": 1}}"#,
        )
        .unwrap();
        write_st(
            &hf_dflash.join("weights_only.safetensors"),
            &[("fc.weight", &[64, 64])],
        );

        let t_art = probe(&target).expect("probe target");
        assert_eq!(t_art.role, ArtifactRole::TargetModel);
        assert_eq!(t_art.format, ArtifactFormat::Gguf);
        assert_eq!(t_art.hidden, Some(64));

        let mtps = discover_sidecars(&target, ArtifactRole::MtpDraft);
        assert_eq!(
            mtps.len(),
            2,
            "expected foo.gguf and custom_draft.safetensors, got {mtps:?}"
        );
        assert!(mtps.iter().any(|a| a.path == mtp_ok));
        assert!(mtps.iter().any(|a| a.path == st_mtp));
        assert!(!mtps.iter().any(|a| a.path == mtp_bad));

        let dflashes = discover_sidecars(&target, ArtifactRole::DFlashDraft);
        assert_eq!(
            dflashes.len(),
            2,
            "expected bar.gguf and some_folder, got {dflashes:?}"
        );
        assert!(dflashes.iter().any(|a| a.path == dflash));
        assert!(dflashes.iter().any(|a| a.path == hf_dflash));

        let projs = discover_sidecars(&target, ArtifactRole::VisionProjector);
        assert_eq!(projs.len(), 1);
        assert_eq!(projs[0].path, proj);

        let _ = fs::remove_dir_all(&dir);
    }
}
