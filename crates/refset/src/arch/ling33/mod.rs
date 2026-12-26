//! Ling 3.3 Flash's reference sets (`bailingmoe3`), written by `tools/ref/ling33_ref.py`: the publisher's modeling file on the
//! CPU in f32 with eager attention (the folder's FP8 weights decoded to f32 first; the KDA layers' four flash-linear-attention
//! helpers replaced by plain torch loops, which `ling33_ref.py check-fla` holds to flash-linear-attention), run by
//! `tools/ref/ling33-dump.sh`. A set is a dump_ref-format set, one directory a prompt: `short` (120 ids and 16 greedy steps),
//! `mid` (600), `mid_k64` (600, `index_topk` 64), `mid_c1` (600, every SwiGLU limit 1) and `long` (2,300). The rows are the
//! writer's (its docstring lists them); [`set::LingSet`] reads them and [`set::check_inputs`] holds a set to its recipe. A
//! set's identity is its folder's first shard (`# model`), the writer (`# build`, [`BUILD`]) and `# arch` ([`ARCH`]); a cut's
//! set states its `# fixture` line too.

pub mod fixture;
pub mod set;

#[cfg(test)]
mod tests;

use crate::arch::BesideDraft;
use crate::arch::draft::DraftFile;

/// The architecture every set names in its `# arch` line, and the fixture table's name of the model.
pub const ARCH: &str = "bailingmoe3";

/// The DSpark draft a set keeps beside its first shard: the publisher's `inclusionAI/Ling-3.3-flash-dspark` as Q4_K_M.
/// The path is the file name alone, which is all the `--hf` resolve reads: it fetches the file of this name from the
/// set's repo, and the ling33 seat finds it as the `dspark-*.gguf` of the set's folder
/// ([`dspark_beside`](crate::arch::draft::dspark_beside)). The seat reads no lever; `--draft-model` names another file.
pub static BESIDE: BesideDraft = BesideDraft {
    arch: ARCH,
    file: DraftFile::Fixed("dspark-Ling-3.3-flash-Q4_K_M.gguf"),
    lever: "--draft-model",
};

/// The build every set names: the writer `tools/ref/ling33_ref.py` by the first 12 hex digits of its md5.
/// `tests::the_writer_pin_is_the_source_in_the_tree` holds it to the tree.
pub const BUILD: &str = "ling33_ref-fd575b5a9283";

/// The architecture's families, in the order `refset-check` lists them.
pub static FAMILIES: &[&crate::family::Family] = &[&fixture::TF];
