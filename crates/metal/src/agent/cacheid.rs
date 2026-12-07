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
/// The folder cannot be read, or holds no shard.
pub fn identity_of(
    model: &Path,
    ctx: usize,
    n_vocab: usize,
    session: &dyn SeqBytes,
) -> Result<Identity, String> {
    let mut shards: Vec<PathBuf> = if model.is_dir() {
        std::fs::read_dir(model)
            .map_err(|e| format!("{}: {e}", model.display()))?
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
            .collect()
    } else {
        vec![model.to_path_buf()]
    };
    shards.sort();
    let d = cachefile::model_digest(&shards).map_err(|e| e.to_string())?;
    Ok(Identity {
        family: ARCH.to_owned(),
        arch: ARCH.to_owned(),
        quant: "mlx".to_owned(),
        n_vocab: n_vocab as u64,
        digest: d.digest,
        shards: d.shard_bytes,
        ctx: ctx as u64,
        encoder: None,
        state_format: session.format().to_owned(),
    })
}
