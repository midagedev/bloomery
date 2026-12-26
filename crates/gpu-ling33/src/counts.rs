//! What a step's routed picks cost: how many the card served and how many the host, and where the step's
//! wall went. Read off the common tier's counters, which every step moves, so a reader takes them before
//! and after the steps it asks about.

use std::time::Duration;

use bloomery_gpu::host::HybridStats;
use bloomery_gpu::routed_block::RouterEntry;

use crate::body::Body;

/// The picks and the host's time over some steps.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StepCounts {
    /// Routed layers served, a step's every one.
    pub legs: u64,
    /// Picks routed: the router's a layer.
    pub picks: u64,
    /// Those the host summed; the card's are the others.
    pub host_picks: u64,
    /// The host's time from a layer's go to its signal.
    pub host: Duration,
}

impl StepCounts {
    fn of(s: &HybridStats, used: usize) -> StepCounts {
        StepCounts {
            legs: s.served,
            picks: s.served * used as u64,
            host_picks: s.host_slots,
            host: Duration::from_nanos(s.leg_ns),
        }
    }

    /// The counts since `before`, of the same body.
    #[must_use]
    pub fn since(self, before: StepCounts) -> StepCounts {
        StepCounts {
            legs: self.legs - before.legs,
            picks: self.picks - before.picks,
            host_picks: self.host_picks - before.host_picks,
            host: self.host.saturating_sub(before.host),
        }
    }

    /// The picks the card served.
    #[must_use]
    pub fn card_picks(&self) -> u64 {
        self.picks - self.host_picks
    }

    /// One line over `steps` steps of `wall` together: the picks a step by where they were served, the
    /// host's leg and the rest of the wall, which the card's launches and their waits fill.
    #[must_use]
    pub fn line(&self, steps: u64, wall: Duration) -> String {
        let per = |v: f64| v / steps.max(1) as f64;
        let ms = |d: Duration| per(d.as_secs_f64() * 1e3);
        let share = self.card_picks() as f64 / self.picks.max(1) as f64;
        format!(
            "steps={steps} picks_card={:.1} picks_host={:.1} card_share={share:.4} host_leg_ms={:.3} \
             rest_ms={:.3} step_ms={:.3}",
            per(self.card_picks() as f64),
            per(self.host_picks as f64),
            ms(self.host),
            ms(wall.saturating_sub(self.host)),
            ms(wall)
        )
    }
}

impl<R: RouterEntry> Body<R> {
    /// The counts over the load's life.
    #[must_use]
    pub fn step_counts(&self) -> StepCounts {
        StepCounts::of(&self.shell.hybrid().stats(), R::N_USED)
    }
}
