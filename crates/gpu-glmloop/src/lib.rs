//! The `glm_loop` program on one card (GLM-5.4): latent attention under a lightning indexer whose
//! lists shared layers read, a sigmoid-routed block over the common host tier, and a trunk that
//! walks one region of its layers twice, each walk damped by a gate of its own.
//!
//! The body runs one token a step ([`Body`]) and a prompt in units of rows ([`prefill`]). Its
//! card experts follow the text under the common residency machine ([`resid`]). It holds one sequence,
//! whose state can be saved and put back ([`seq`]). It has no next-token draft, no expert tier card and no
//! parked sequences; an open that asks for one of the last two is refused by name.

mod attn;
pub mod body;
mod bulk;
pub mod collect;
mod ffn;
mod points;
pub mod prefill;
pub mod rings;
mod rooms;
pub mod seq;
mod step;
pub mod stream;
mod taps;
mod tensors;

pub use bloomery_gpu_deepseek41::prompt_body::{BulkArm, PromptBody};
pub use body::{Body, GlmLoopModel};
pub use bulk::{WALK_UNITS, bulk_least, plan_short};
pub use ffn::N_USED;
pub use taps::StepTaps;

/// The rows from which a unit's shared expert runs over the unit; under them it runs a row at a time.
pub use bloomery_gpu_deepseek41::shared_routed::GATED_FROM;
