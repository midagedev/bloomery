//! The `glm_loop` program on one card (GLM-5.4): latent attention under a lightning indexer whose
//! lists shared layers read, a sigmoid-routed block over the common host tier, and a trunk that
//! walks one region of its layers twice, each walk damped by a gate of its own.
//!
//! The body runs one token a step ([`Body`]). It has no prompt batch, no next-token draft, no
//! adaptive residency, no expert tier card and no parked sequences; an open that asks for one of
//! the last three is refused by name.

mod attn;
pub mod body;
pub mod collect;
mod ffn;
mod step;
mod taps;
mod tensors;

pub use body::{Body, GlmLoopModel};
pub use taps::StepTaps;
