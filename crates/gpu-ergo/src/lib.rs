//! Amazon Ergo's composition over the common owners: the head128 GQA binding (a 512-key window
//! ring roped in NORM pairs, or a NoPE plane) joined by the gated residual, the dense squared-ReLU
//! lead and the routed block — the biased sigmoid router at 256/top-8, the card's experts through
//! the relu² card leg with each expert's own output norm, the host's through the common host tier
//! (and the NVMe tier behind it), and the shared squared-ReLU expert with its output norm — over
//! the common placement plan. Device-linked consumers build this crate with `cargo oxide`.

pub mod body;
pub mod collect;
pub mod prefill;
mod rows;
mod step;
pub mod tier;

pub use body::{
    ErgoBody, ErgoModel, ErgoRouter, MoeRow, ProbeRow, Route, RouteRow, StepInput, plant_routes,
    set_taps,
};
pub use prefill::prompt;

#[cfg(test)]
mod tests;
