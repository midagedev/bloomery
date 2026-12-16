//! What a cache file of a Metal server belongs to: the model's shards by their sampled digest
//! ([`serve::cachefile::model_digest`]; an Inkling 2 folder's safetensors, or a GGUF split's
//! shards), the vocabulary and the cache's rows, and the session's byte form. The server and the
//! e2e gate name it here, so a file the gate saves is the file the server loads.

use std::path::{Path, PathBuf};

use gguf::Split;
use runtime::seqbytes::SeqBytes;
use serve::cachefile::{self, Identity};

use crate::arch::inkling2::ARCH;

/// The `.safetensors` shards of the checkpoint folder `model` (or the one file `model` names),
/// sorted.
pub(crate) fn folder_shards(model: &Path) -> Result<Vec<PathBuf>, String> {
    let mut shards: Vec<PathBuf> = if model.is_dir() {
        // An entry that cannot be read is no file to leave out: the digest would name a folder of
        // fewer shards than it holds, and a cache file would then load under another model.
        let mut found = Vec::new();
        for entry in std::fs::read_dir(model).map_err(|e| format!("{}: {e}", model.display()))? {
            let path = entry
                .map_err(|e| format!("{}: a directory entry cannot be read: {e}", model.display()))?
                .path();
            if path.extension().is_some_and(|x| x == "safetensors") {
                found.push(path);
            }
        }
        found
    } else {
        vec![model.to_path_buf()]
    };
    shards.sort();
    Ok(shards)
}

/// The identity of an Inkling 2 server over the checkpoint folder `model` (or the one safetensors
/// file), whose cache holds `ctx` rows and whose head reads `n_vocab` rows, saving `session`'s
/// bytes.
///
/// # Errors
/// The folder or one of its entries cannot be read, or it holds no shard.
pub fn identity_of(
    model: &Path,
    ctx: usize,
    n_vocab: usize,
    session: &dyn SeqBytes,
) -> Result<Identity, String> {
    // A constant on purpose: this start loads the MLX-quantized folders only (`--model` is a
    // folder of `.safetensors`, never a GGUF), so the quantization is a fact of the family's
    // loader, not of the folder; the folder's own bytes are named by `digest` and `shards`.
    identity(
        ARCH,
        ARCH,
        "mlx",
        &folder_shards(model)?,
        ctx,
        n_vocab,
        session,
    )
}

/// The identity of a server over the model `model` of architecture `arch` (`split` is its
/// header): a checkpoint folder's safetensors shards ("mlx"), or the shards of the GGUF split
/// whose first shard `model` names, whose cache holds `ctx` rows and whose head reads `n_vocab`
/// rows, saving `session`'s bytes. The digest samples every shard ([`cachefile::model_digest`]),
/// so a cache file loads only under files that agree at the samples and in every shard's size; a
/// GGUF's quantization label is its own `general.file_type` as `ftype-N` (`unnamed` without one),
/// shown beside the digest that holds the bytes.
///
/// # Errors
/// A shard cannot be read, or the split names no file.
pub fn identity_of_model(
    model: &Path,
    split: &Split,
    arch: &str,
    ctx: usize,
    n_vocab: usize,
    session: &dyn SeqBytes,
) -> Result<Identity, String> {
    if model.is_dir() {
        return identity(
            arch,
            arch,
            "mlx",
            &folder_shards(model)?,
            ctx,
            n_vocab,
            session,
        );
    }
    let shards: Vec<PathBuf> = (0..split.shard_count())
        .map(|i| {
            split
                .shard_path(i)
                .map(Path::to_path_buf)
                .ok_or_else(|| format!("{}: shard {i} names no file", model.display()))
        })
        .collect::<Result<_, _>>()?;
    let quant = match split.value("general.file_type").and_then(|v| v.as_u64()) {
        Some(t) => format!("ftype-{t}"),
        None => "unnamed".to_owned(),
    };
    identity(arch, arch, &quant, &shards, ctx, n_vocab, session)
}

/// The identity of `shards` under family and architecture names, the quantization `quant`.
fn identity(
    family: &str,
    arch: &str,
    quant: &str,
    shards: &[PathBuf],
    ctx: usize,
    n_vocab: usize,
    session: &dyn SeqBytes,
) -> Result<Identity, String> {
    let d = cachefile::model_digest(shards).map_err(|e| e.to_string())?;
    Ok(Identity {
        family: family.to_owned(),
        arch: arch.to_owned(),
        quant: quant.to_owned(),
        n_vocab: n_vocab as u64,
        digest: d.digest,
        shards: d.shard_bytes,
        ctx: ctx as u64,
        ctx_grows: false,
        // An entry that holds an image is never saved (the byte form refuses it by name), so no
        // entry of a file names an encoder, whether or not the server takes images.
        encoder: None,
        state_format: session.format().to_owned(),
    })
}
