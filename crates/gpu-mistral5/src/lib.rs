//! bloomery-gpu-mistral5 — Mistral 5 (Nano, NemoChonk-Nano-95B-A7B, Flash) on the card: the wide
//! residual and the blocks around a mixer slot. Built with `cargo oxide`, as the device crates it
//! links are.
//!
//! - [`wide`]: the 3-stream wide residual's boundary — a sublayer's write fused with the next
//!   reads (reader, writer and retention factors resolved at load, the norm in the same launch) —
//!   and the readout;
//! - [`dsum`]: a block's sum of squares in pairs of `f32`, off the card's FP64 units;
//! - [`moe`]: the latent MoE's shapes and the join of the routed slots (the weighted slot sum and
//!   the routed norm in one launch, over the card's rows and a host tier's);
//! - [`route`]: the router of a step and of a short verify, a token's own blocks of one launch: the
//!   common router's bits without its serial walk;
//! - [`lin`]: a dense projection by the name of its resident weight (the common sites);
//! - [`block`]: the block program, the mixer slot ([`block::Mixer`]) and the early hand-off of the
//!   routed branch's inputs ([`block::Program::routed_inputs`]);
//! - [`mixer`]: the GDP and DSA attention mixers with their sequence state and the pass's words;
//! - [`media`]: image rows in a prompt call (`MediaBody` for the body: the spans' rows replace the
//!   embeddings of their positions);
//! - [`body`]: the whole model on one card, its load, step, prompt pass and reset
//!   ([`body::Body`], a `ChainBody`).
//!
//! A pass's router (`route_body::sigmoid_keyed_512_10`), the experts' card leg with the clamped square
//! (`card_leg::Relu2Leg::enqueue_clamped`) and the dense sites are `bloomery-gpu`'s. The host
//! reference every launch answers to is `model::arch::mistral5`.

pub mod block;
pub mod body;
pub mod draft_rows;
pub mod dsum;
pub mod gdp;
pub mod gdp_bulk;
pub mod lin;
pub mod media;
pub mod mixer;
pub mod moe;
pub mod route;
pub mod wide;
