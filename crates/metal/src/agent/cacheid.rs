//! What a cache file of an Inkling 2 server belongs to: the folder's safetensors shards by their
//! sampled digest ([`serve::cachefile::model_digest`]), the vocabulary and the cache's rows, and the
//! session's byte form. The server and the e2e gate name it here, so a file the gate saves is the
//! file the server loads.

use std::path::{Path, PathBuf};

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
