//! GLM-5.4's reference sets (`glm_loop`), written by `tools/ref/glm54_ref.py`: the Hugging Face forward of the checkpoint folder
//! (transformers PR 52355, CPU f32, eager attention; the folder's FP8 weights decoded to f32 first), run by
//! `tools/ref/glm54-dump.sh`. A set is a dump_ref-format set, one directory a prompt: `short` (120 ids and 16 greedy steps),
//! `mid` (600), `mid_k64` (600, `index_topk` 64) and `long` (2,300). The rows are the writer's (its docstring lists them);
//! [`set::GlmSet`] reads them and [`set::check_inputs`] holds a set to its recipe. A set's identity is its folder's first shard
//! (`# model`), the writer (`# build`, [`BUILD`]) and `# arch` ([`ARCH`]); a cut's set states its `# fixture` line too.

pub mod fixture;
pub mod set;

#[cfg(test)]
mod tests;

/// The architecture every set names in its `# arch` line, and the fixture table's name of the model.
pub const ARCH: &str = "glm_loop";

/// The build every set names: the writer `tools/ref/glm54_ref.py` by the first 12 hex digits of its md5.
/// `tests::the_writer_pin_is_the_source_in_the_tree` holds it to the tree.
pub const BUILD: &str = "glm54_ref-684e6976e66c";

/// The architecture's families, in the order `refset-check` lists them.
pub static FAMILIES: &[&crate::family::Family] = &[&fixture::TF];
