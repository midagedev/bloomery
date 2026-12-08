//! What a cache file of a Mac server belongs to: the model's shards by their sampled digest
//! ([`serve::cachefile::model_digest`]), the vocabulary and the cache's rows, and the session's byte
//! form. An Inkling 2 server's model is a folder of safetensors shards ([`identity_of`]), a
//! Qwen4 server's a GGUF file or split ([`identity_of_gguf`]). The server and the e2e gate name it
//! here, so a file the gate saves is the file the server loads.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use gguf::Split;
use runtime::seqbytes::SeqBytes;
use serve::cachefile::{self, Identity};

use crate::arch::inkling2::ARCH;

/// The identity of a server over the checkpoint folder `model` (or the one safetensors file),
/// whose cache holds `ctx` rows and whose head reads `n_vocab` rows, saving `session`'s bytes.
///
/// # Errors
/// The folder or one of its entries cannot be read, or it holds no shard.
pub fn identity_of(
    model: &Path,
    ctx: usize,
    n_vocab: usize,
    session: &dyn SeqBytes,
) -> Result<Identity, String> {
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
    let d = cachefile::model_digest(&shards).map_err(|e| e.to_string())?;
    Ok(Identity {
        family: ARCH.to_owned(),
        arch: ARCH.to_owned(),
        // A constant on purpose: this start loads the MLX-quantized folders only (`--model` is a
        // folder of `.safetensors`, never a GGUF), so the quantization is a fact of the family's
        // loader, not of the folder; the folder's own bytes are named by `digest` and `shards`.
        quant: "mlx".to_owned(),
        n_vocab: n_vocab as u64,
        digest: d.digest,
        shards: d.shard_bytes,
        ctx: ctx as u64,
        encoder: None,
        state_format: session.format().to_owned(),
    })
}

/// The identity of a server over the GGUF file `split` (its shards, in order), of family and
/// architecture `arch`, whose cache holds `ctx` rows and whose head reads `n_vocab` rows, saving
/// `session`'s bytes. The quantization is the type that holds the most bytes of the file's tensors
/// (`bind::model_props`' rule on the CUDA seats: a name the file states, never a guess); a file
/// whose tensors are all of a type with no name has `unnamed`.
///
/// # Errors
/// A shard that cannot be read, or a split that names no shard path.
pub fn identity_of_gguf(
    split: &Split,
    arch: &str,
    ctx: usize,
    n_vocab: usize,
    session: &dyn SeqBytes,
) -> Result<Identity, String> {
    let shards: Vec<PathBuf> = (0..split.shard_count())
        .map(|i| {
            split
                .shard_path(i)
                .map(Path::to_path_buf)
                .ok_or_else(|| format!("shard {i} of the model names no file"))
        })
        .collect::<Result<_, _>>()?;
    let d = cachefile::model_digest(&shards).map_err(|e| e.to_string())?;
    let mut by_type: BTreeMap<&'static str, u64> = BTreeMap::new();
    for (_, t) in split.iter_tensors() {
        if let Some(name) = t.ty.name() {
            *by_type.entry(name).or_default() += t.nbytes;
        }
    }
    let quant = by_type
        .iter()
        .max_by_key(|&(_, &bytes)| bytes)
        .map_or_else(|| "unnamed".to_owned(), |(&name, _)| name.to_owned());
    Ok(Identity {
        family: arch.to_owned(),
        arch: arch.to_owned(),
        quant,
        n_vocab: n_vocab as u64,
        digest: d.digest,
        shards: d.shard_bytes,
        ctx: ctx as u64,
        // An entry that holds an image is never saved (the byte form refuses it by name), so no
        // entry of a file names an encoder, whether or not the server takes images.
        encoder: None,
        state_format: session.format().to_owned(),
    })
}
