//! `muse-glimmer`: Muse Glimmer 1.5, a text decoder of one repeated layer. Every layer is
//! grouped-query attention of one head width — the sliding layers rope inside their window and
//! the full layers are NoPE, all of them with a per-head q/k norm (a constant gain synthesised at
//! conversion) and an output gated by a projection of the layer input, the Muse families' common
//! attention ([`crate::arch::muse`]) — over a dense SwiGLU block, both sublayers joining the stream
//! through their own post-norms ([`models::Residual::Sandwich`]). The head scales then softcaps
//! its logits.
//!
//! The file's keys (`hparams`), every tensor's role (`roles`), the tensor names (`names`) and the
//! typed description (`spec`). The rope's pairing is the file's own key (`rope.pairing`): Meta's
//! GGUF holds NORM rows (its converter un-permutes q and k), a checkpoint folder's rows are in
//! the rotate-half layout. The Glimmer body (`crates/gpu-glimmer`) runs the description: the
//! placement inputs in `place`, its own coverage rows in `coverage`. The dialect's authority is llama.cpp's `src/models/muse-glimmer.cpp`.

pub mod coverage;
pub mod hparams;
pub mod names;
pub mod place;
pub mod roles;
pub mod spec;

/// `general.architecture`.
pub const ARCH: &str = "muse-glimmer";
