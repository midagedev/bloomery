//! The body's adaptive expert residency (`BLOOMERY_RESIDENCY`), run by the common machine
//! (`bloomery_gpu::host::swap`): [`Body::open_placed_with`] starts it as the load's last step, and the
//! model's step and prompt boundaries drive it. This file holds what a gate reads it by.
//!
//! - A looped layer's experts are one set for both of its visits, and the rule counts the picks of each
//!   ([`Tally::set_visits`]), so an expert both visits pick weighs twice.
//! - A decode step keeps its one row; a prompt call is one pass that keeps none, so the rule counts
//!   decode rows alone.
//!
//! [`Tally::set_visits`]: bloomery_gpu::host::swap::Tally::set_visits

use bloomery_gpu::host::PassKind;
use bloomery_gpu::host::swap::PassReport;
use bloomery_gpu::host::swap_source::FileSwap;

use crate::body::Body;

impl Body {
    /// Keep every residency boundary's report from now on, for [`Body::take_residency_passes`]: a gate
    /// that reads them asks once, with the boundaries it takes at most between two takes, `passes`.
    pub fn log_residency(&mut self, passes: usize) {
        self.shell.log_residency(passes);
    }

    /// The residency machine's source, when the load runs one.
    #[must_use]
    pub fn residency_source(&self) -> Option<&FileSwap> {
        self.shell.residency_source()
    }

    /// The residency boundaries' reports since the last take, in order, each with the kind of the pass
    /// it ended.
    pub fn take_residency_passes(&mut self) -> Vec<(PassKind, PassReport)> {
        self.shell.take_residency_passes()
    }
}
