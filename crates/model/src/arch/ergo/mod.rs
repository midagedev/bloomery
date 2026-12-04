//! The `ergo` reader: Amazon Ergo's validated description, placement inputs and every tensor's
//! role. Every layer is grouped-query attention with a per-head q/k norm, windowed on the pattern's
//! windowed layers (roped in NORM pairs) and full with no rotation on the others, over a dense
//! squared-ReLU block on the leading layers and a biased-sigmoid-routed mixture of squared-ReLU
//! experts whose output each expert's own gain norms and scales, beside a shared squared-ReLU
//! expert with an output norm, each sublayer joined by the gated residual ([`models::Residual::Gated`]).
//! The facts no GGUF key states come from the architecture's description row
//! ([`crate::arch::rules`]); the spelling of the q, k and v projections and the layer pattern are
//! read from the file and held to one over the trunk. Executable admission belongs to the common
//! program registry ([`crate::arch::coverage`]): no program runs this family yet.

pub mod hparams;
pub mod names;
pub mod place;
mod roles;
pub mod spec;
