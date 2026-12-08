//! The Inkling 2 family on this backend: the visits' buffers ([`layout`]) and
//! the dispatches and bytes a decoded token walks ([`count`]), host arithmetic
//! that builds on every OS, and on macOS the session that runs its tokens —
//! the check of a file ([`check`]), its buffers (`arena`), the walk (`ops`),
//! the prompt pass over rows (`pass`), the session ([`session`]), the
//! runtime's target (`target`), greedy generation ([`generate`]) and
//! `generate_metal --plan`'s verdict ([`plan`]).

/// The architecture the family's files name.
pub const ARCH: &str = "inkling2";

/// The llama.cpp master looped-layer dialect architecture string (`"inkling2_loop"`).
pub const ARCH_LOOP: &str = models::INKLING2_LOOP;

/// Whether a GGUF `general.architecture` string belongs to the Inkling 2 family.
#[must_use]
pub fn is_arch(arch: Option<&str>) -> bool {
    matches!(arch, Some(ARCH | ARCH_LOOP))
}

#[cfg(target_os = "macos")]
mod arena;
#[cfg(target_os = "macos")]
pub mod check;
#[cfg(target_os = "macos")]
mod clock;
pub mod count;
#[cfg(target_os = "macos")]
pub mod generate;
pub mod layout;
#[cfg(target_os = "macos")]
mod ops;
#[cfg(target_os = "macos")]
mod pass;
#[cfg(target_os = "macos")]
pub mod plan;
#[cfg(target_os = "macos")]
mod profile;
#[cfg(target_os = "macos")]
pub mod session;
#[cfg(target_os = "macos")]
mod target;

#[cfg(target_os = "macos")]
pub use clock::{StepClock, StepTerms};
#[cfg(target_os = "macos")]
pub use pass::PassRoutes;
#[cfg(target_os = "macos")]
pub use profile::{GroupBytes, ProfileGroup};
#[cfg(target_os = "macos")]
pub use session::{Inputs, Routes, Session, SessionError, Tap};
