//! Ling 3.3 Flash (`bailingmoe3`) on one card: delta attention layers over a recurrent state, every eighth
//! a latent attention over the pools its indexer keeps, and a grouped sigmoid-routed block over the common
//! host tier, clamped in the last layers.
//!
//! The body runs one token a step ([`Body`]) and a prompt in units of rows ([`prefill`]); both run a
//! layer's mixer by one path over runs of rows ([`mix`]). Its card experts follow the text under the common
//! residency machine. A sequence is saved and put back whole or at a checkpoint ([`state`]), and a load may
//! hold several ([`slots`]). A block draft
//! reads it and has it verify the drafted rows ([`draft`]). It reads text: a media token's id is refused by
//! name. It has no next-token draft and no expert tier card; an open that asks for a tier is refused by name.

pub mod body;
mod bulk;
pub mod counts;
pub mod draft;
mod ffn;
mod index;
mod mix;
mod points;
pub mod prefill;
mod rooms;
pub mod seq;
pub mod slots;
mod state;
mod step;
mod taps;
mod tensors;

pub use bloomery_gpu_deepseek41::prompt_body::{BulkArm, PromptBody};
pub use body::{Body, LingModel};
pub use bulk::{SHARE_LEAST, bulk_least, plan_short};
pub use counts::StepCounts;
pub use draft::features::attach_features;
pub use draft::pass::verify_bytes;
pub use ffn::{Cut, Released};
pub use model::arch::ling33::batch::WALK_UNITS;
pub use slots::price_slots;
pub use state::seq_bytes;
pub use taps::{RowTaps, StoreRows};
