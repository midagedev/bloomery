//! The Qwen4 (`qwen4exp`) family on Metal: four-stream gated hyper-connections
//! (`hc_gated`), host-resident per-layer n-gram embeddings (`ple`), sigmoid-gated
//! delta rule (`delta`), token-pool selecting attention (`qsa`), and MoE FFN
//! with a gated shared expert.

/// The architecture string of Qwen4 GGUF files.
pub const ARCH: &str = "qwen4exp";

#[cfg(target_os = "macos")]
mod arena;
#[cfg(target_os = "macos")]
pub mod check;
#[cfg(target_os = "macos")]
pub mod generate;
#[cfg(target_os = "macos")]
pub mod mtp;
#[cfg(target_os = "macos")]
mod ops;
#[cfg(target_os = "macos")]
pub mod plan;
#[cfg(target_os = "macos")]
pub mod session;
#[cfg(target_os = "macos")]
mod state;
#[cfg(target_os = "macos")]
mod target;

#[cfg(target_os = "macos")]
pub use mtp::MtpOpened;
#[cfg(target_os = "macos")]
pub use session::{MtpArena, Session, SessionError};
