//! Inkling 2 Mini's vision encoder as its mmproj file declares it (`clip.projector_type =
//! inkling2v`): a ViT of 23 blocks, each a LayerNorm with bias, separate query, key and value
//! projections with bias, an exact-GELU MLP with bias, a learned per-channel scale (`ls1`, `ls2`)
//! on each residual branch, and an axial 2-D rotary embedding on the queries and keys; before the
//! blocks a linear patch embedding without bias, a learned 32×32 position table resampled
//! bilinearly to the image's grid, a class row ahead of the patches and a LayerNorm; after them
//! the projector (`mm.1`, `mm.2`): four neighbouring patches of a merge group joined into one
//! 4,096-wide row, a linear layer, an exact GELU and a linear layer to the text model's width,
//! neither with a bias.
//!
//! The host side of an image is llama.cpp's mtmd rule for this projector
//! (`mtmd_image_preprocessor_inkling2v`, which is also the reference's): no resize, the image
//! padded below and to the right to a multiple of 40 pixels with −1 on the 8-bit scale
//! ([`crate::size::SizeRule::padded`]), then `(v − 127.5) / 127.5` in f32, cut in merge order one
//! 20-pixel patch a frame ([`media`]). An image takes one prompt position a merged token, with no
//! delimiter or newline row between them; its parts join one block each ([`PartJoin::Blocks`]).
//!
//! [`PartJoin::Blocks`]: crate::media::PartJoin::Blocks

pub mod card;
pub mod hparams;
pub mod media;
pub mod names;
pub mod rope;
pub mod tensors;

pub use crate::size;
pub use crate::size::{SizeRule, TokenLimits};
pub use hparams::{FolderConfig, Hparams};
pub use media::{Media, canvas, preprocess};

/// `projector_type` of the files this module reads.
pub const PROJECTOR_TYPE: &str = "inkling2v";

/// The side of the learned position table: `v.position_embd.weight` has `POS_SIDE²` rows (the
/// config's `posemb_grid_size`).
pub const POS_SIDE: usize = 32;

/// The rows the encoder's stream carries beyond the image's patches: one class row, first.
pub const CLASS_ROWS: usize = 1;

/// The rows an image of `nx`×`ny` merged tokens hands the text model: one a token.
#[must_use]
pub const fn rows_of(nx: usize, ny: usize) -> usize {
    nx * ny
}
