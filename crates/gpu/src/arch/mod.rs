//! The architecture-specific half of the GPU engine (docs/arch-split.md).
//!
//! Three layers of host code know a model, and all three live under here: the
//! load-time plan (which tensors, which keys, which derived weights), the
//! capture-time chain (which launches in which order) and the taps a gate
//! reads back. The kernels do not: a kernel is named for a shape and takes
//! that shape as launch arguments, so it stays in the crate root beside the
//! runtime (docs/gpu-design.md decision 6).
//!
//! Module names are the `general.architecture` strings themselves, so one
//! `grep deepseek41` finds the chain, the metadata keys, the tool profile and
//! the gates at once.

pub mod deepseek2;
pub mod gated_mla;
pub mod hybrid;
pub mod inkling2;
pub mod kimi_k3;
pub mod latent_roped;
pub mod musespark;
pub mod nemotron_h;
pub mod nemotron_h_moe;
pub mod qwen3moe;
pub mod raon1;
pub mod routed_ffn;
pub mod rows_kit;
pub mod site_rows;
pub mod step_order;
