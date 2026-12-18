//! The `mistral5` reader: Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview), 72 sublayers in 40
//! blocks of Gated DeltaProduct (`M`) or sparse multi-query attention with a DSA indexer (`*`)
//! mixers, each followed by nothing, a dense squared-ReLU feed-forward block (`-`) or a latent
//! mixture of experts (`E`), joined by a residual of three streams. The folder's own checkpoint
//! (`params.json` and `consolidated-*.safetensors`) is read by `model_hf::arch::mistral5`, which
//! writes the header this module reads: the keys of [`hparams`], the tensors of [`names`].
//!
//! - [`spec`]: the layer pattern's blocks and where the checkpoint keeps each one's tensors.
//! - [`hparams`]: every key the header carries, and the check of every tensor against them.
//! - [`roles`]: the tensors each kind of block holds and their dims.
//! - [`names`]: the header's tensor names.
//!
//! The description in `models` (`ModelSpec`) and the placement of the model are not here: the
//! `models` vocabulary has no gated delta-product mixer, no DSA-indexed multi-query mixer and no
//! wide residual yet.

/// `general.architecture`.
pub const ARCH: &str = "mistral5";

pub mod attn;
pub mod attn_fixture;
pub mod block;
pub mod forward;
pub mod gdp;
pub mod host;
pub mod hparams;
pub mod moe;
pub mod names;
pub mod place;
pub mod roles;
pub mod spec;
pub mod wide;
