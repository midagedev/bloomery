//! bloomery-gpu-deepseek41 — the DeepSeek-V4.1 device code: the
//! `#[cuda_module]`s only this architecture runs, beside the re-exports of
//! the three that V4.1 and ERNIE 5.5 share — the attention over window rows ⧺
//! compressed rows ([`bloomery_gpu::hca`]), the pooled compressed KV
//! ([`bloomery_gpu::compress`]) and the tail rope
//! ([`bloomery_gpu::rope_tail`]), which are `bloomery-gpu`'s and are read
//! here as [`attn`], [`compress`] and [`rope`]. This crate's own modules live
//! outside `bloomery-gpu` so that a compiler defect in one of them breaks the
//! builds that depend on this crate and no other: a build without this crate
//! in its graph never compiles V4.1 device code. Device bodies shared with
//! V2-Lite are called as `bloomery_gpu::cores::*`; a body is reachable from
//! here when
//! it is `pub` and `#[inline(always)]`, and it inlines into the same
//! instructions it compiles to in its own crate.
//!
//! Every kernel entry in this crate carries a model prefix, `ds41_<op>` for
//! the V4.1 target and `dflash_<op>` for the DSpark draft: cuda-oxide derives
//! a kernel's host symbol from the entry name alone, not from its crate or
//! module, so an entry name another crate also declares fails to link.
//!
//! One module per V4.1-only op, all declared here up front, so writing an
//! op's kernels touches its own module and not this file.
//!
//! Like `bloomery-gpu`, this crate is built with `cargo oxide` only.

pub mod attn;
pub mod block;
pub mod body;
pub mod chain;
pub mod compress;
pub mod dense;
pub mod draft;
pub mod experts;
pub mod experts_mxfp4;
pub mod feature_tap;
pub mod index_key;
pub mod indexer;
pub mod markov;
pub mod params;
pub mod prompt_body;
pub mod prompt_walk;
pub mod rope;
pub mod routed_collect;
pub mod router;
pub mod shared_routed;
pub mod span;
pub mod swap;
pub mod tier_join;

pub use body::NODE_FAMILY;
