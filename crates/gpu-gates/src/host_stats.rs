//! The host tier's step statistics under `BLOOMERY_STEP_STATS`, the one
//! printer every binary whose body has a host tier and no engram rows
//! shares: the generate binaries (`generate_qwen3moe`, `generate_glm5next`,
//! `generate_kimi_k3`) print after their loop ([`print_stats`]), and a server's
//! seat prints as it steps ([`SeatStats`], the hybrid seat's). A probe is one
//! read of the body's host tier — its counters since load and, beside the
//! probe before, the go waits of the services in between — with the expert
//! tier's counters (a card's or a node's, and the node link's
//! request-to-answer wall), the NVMe tier's, the process's page faults and
//! the card's free device bytes, and the records are
//! [`crate::record::STAT_STEP_HOST`] and [`crate::record::STAT_SUMMARY_HOST`].
//! `generate_ds41` keeps its own probe beside these (its engram fields have no
//! host-tier reader).

use std::time::{Duration, Instant};

use crate::GateError;
use crate::record::{self, Record};
use bloomery_gpu::Gpu;
use bloomery_gpu::host::HostTier;
use bloomery_gpu::host::nvtier::NvTierStats;
use bloomery_gpu::host::run::HostRun;
use bloomery_gpu::host::step::GapSummary;
use bloomery_gpu::hybrid::HybridStats;

/// The expert tiers' counters, summed over the tiers a load holds (one):
/// layers asked of them, routed slots they computed, the host's waits for
/// them, and the node link's answers ([`bloomery_gpu::host::tier::TierStats`]).
#[derive(Clone, Copy, Debug, Default)]
struct Tiers {
    layers: u64,
    picks: u64,
    settle_ns: u64,
    settle_early: u64,
    trips: u64,
    trip_ns: u64,
    trip_max_ns: u64,
}

impl Tiers {
    fn of(tier: &HostTier<HostRun>) -> Tiers {
        let mut sum = Tiers::default();
        for t in tier.tier_stats() {
            sum.layers += t.issued;
            sum.picks += t.layer_hits.iter().sum::<u64>();
            sum.settle_ns += t.settle_ns;
            sum.settle_early += t.settle_early;
            sum.trips += t.trips;
            sum.trip_ns += t.trip_ns;
            sum.trip_max_ns = sum.trip_max_ns.max(t.trip_max_ns);
        }
        sum
    }
}

/// The counters one `BLOOMERY_STEP_STATS` read takes: the host tier's since
/// load, the expert tier's and the NVMe tier's, the go waits of the services
/// since the probe before, the process's page faults since start, and the
/// card's free device bytes now.
pub struct Probe {
    hybrid: HybridStats,
    /// The go waits of the services since the probe before; zeros at the
    /// first read, and over a span no service ran in.
    gap: GapSummary,
    tiers: Tiers,
    nv: NvTierStats,
    majflt: u64,
    minflt: u64,
    vram_free: u64,
    /// When the read ended, and how long it took.
    at: Instant,
    read: Duration,
    /// The step's wall as the caller timed it, when it did.
    wall: Option<Duration>,
}

impl Probe {
    /// One read of `tier` with the process's faults and `gpu`'s free device
    /// bytes: the tier's counters since load and the go waits of the
    /// services since `prev`'s read (`None` before the first).
    pub fn read(
        tier: &HostTier<HostRun>,
        gpu: &Gpu,
        prev: Option<&Probe>,
    ) -> Result<Probe, GateError> {
        let t0 = Instant::now();
        let hybrid = tier.stats();
        let gap = match prev {
            Some(p) => tier.gap_summary(p.hybrid.gaps, hybrid.gaps)?,
            None => GapSummary::default(),
        };
        let tiers = Tiers::of(tier);
        let nv = tier.nvme_tier().map(|t| t.stats()).unwrap_or_default();
        Probe::finish(t0, (hybrid, gap, tiers, nv), gpu)
    }

    /// The read of a load with no host tier (every routed expert on the
    /// card, or none routed): the host's and the tiers' counters are zero, and
    /// the step's wall, faults and free device bytes are all it holds.
    pub fn bare(gpu: &Gpu) -> Result<Probe, GateError> {
        let t0 = Instant::now();
        Probe::finish(
            t0,
            (
                HybridStats::default(),
                GapSummary::default(),
                Tiers::default(),
                NvTierStats::default(),
            ),
            gpu,
        )
    }

    fn finish(
        t0: Instant,
        (hybrid, gap, tiers, nv): (HybridStats, GapSummary, Tiers, NvTierStats),
        gpu: &Gpu,
    ) -> Result<Probe, GateError> {
        let (minflt, majflt) = faults()?;
        let vram_free = u64::try_from(gpu.mem_info()?.0)?;
        let at = Instant::now();
        Ok(Probe {
            hybrid,
            gap,
            tiers,
            nv,
            majflt,
            minflt,
            vram_free,
            at,
            read: at - t0,
            wall: None,
        })
    }

    /// This read as the one that ends a step of wall `wall`.
    #[must_use]
    pub fn timed(mut self, wall: Duration) -> Probe {
        self.wall = Some(wall);
        self
    }
}

/// The process's minor and major page faults since start
/// ([`os::fault_counts`]; refused by name where the platform keeps no such
/// split).
pub fn faults() -> Result<(u64, u64), GateError> {
    let counts = os::fault_counts(os::FaultScope::Process)?;
    Ok((counts.minor, counts.major))
}

/// What one step moved: the difference of two reads, `p` before and `q` after.
struct Delta {
    served: u64,
    leg_us: f64,
    straggle_us: f64,
    host_slots: u64,
    host_w2: f64,
    go_early: u64,
    parks: u64,
    majflt: u64,
    minflt: u64,
    wall_us: f64,
    tier_layers: u64,
    tier_picks: u64,
    tier_wait_us: f64,
    tier_early: u64,
    node_skipped: u64,
    node_trips: u64,
    node_trip_ns: u64,
    nv_misses: u64,
    nv_fills: u64,
    nv_fill_us: f64,
}

impl Delta {
    /// `wall_us` is the step's wall as `q` was timed ([`Probe::timed`]), else
    /// the span between the two reads.
    fn between(p: &Probe, q: &Probe) -> Delta {
        let (h, g) = (&p.hybrid, &q.hybrid);
        let served = g.served - h.served;
        Delta {
            served,
            leg_us: (g.leg_ns - h.leg_ns) as f64 / 1e3,
            straggle_us: (g.straggle_ns - h.straggle_ns) as f64 / 1e3,
            host_slots: g.host_slots - h.host_slots,
            host_w2: if served == 0 {
                0.0
            } else {
                (g.host_w2 - h.host_w2) / served as f64
            },
            go_early: g.go_early - h.go_early,
            parks: g.parks_in_service - h.parks_in_service,
            majflt: q.majflt - p.majflt,
            minflt: q.minflt - p.minflt,
            wall_us: q
                .wall
                .unwrap_or_else(|| q.at.duration_since(p.at))
                .as_secs_f64()
                * 1e6,
            tier_layers: q.tiers.layers - p.tiers.layers,
            tier_picks: q.tiers.picks - p.tiers.picks,
            tier_wait_us: (q.tiers.settle_ns - p.tiers.settle_ns) as f64 / 1e3,
            tier_early: q.tiers.settle_early - p.tiers.settle_early,
            node_skipped: g.node_skipped - h.node_skipped,
            node_trips: q.tiers.trips - p.tiers.trips,
            node_trip_ns: q.tiers.trip_ns - p.tiers.trip_ns,
            nv_misses: q.nv.misses - p.nv.misses,
            nv_fills: q.nv.fills - p.nv.fills,
            nv_fill_us: (q.nv.fill_ns - p.nv.fill_ns) as f64 / 1e3,
        }
    }

    /// The node layers' mean request-to-answer wall in this step (µs), zero
    /// where none was answered.
    fn node_trip_us(&self) -> f64 {
        if self.node_trips == 0 {
            0.0
        } else {
            self.node_trip_ns as f64 / self.node_trips as f64 / 1e3
        }
    }
}

/// The `stat step` record of step `i`, the deltas `d` of the reads `p` and
/// `q` that bound it; `warm` marks a step the summary leaves out. The
/// printer's one place for the record's fields: `vram_free`, the cumulative
/// maxima and the go waits are `q`'s, not deltas.
fn step_record(i: usize, warm: bool, d: &Delta, q: &Probe) -> Record {
    Record::new(&record::STAT_STEP_HOST)
        .u("i", i)
        .flag("warm", warm)
        .u("served", d.served)
        .f("leg_us", d.leg_us)
        .f("straggle_us", d.straggle_us)
        .f("straggle_max_us", q.hybrid.straggle_max_ns as f64 / 1e3)
        .u("host_slots", d.host_slots)
        .f("host_w2", d.host_w2)
        .u("go_early", d.go_early)
        .u("parks", d.parks)
        .u("majflt", d.majflt)
        .u("minflt", d.minflt)
        .u("vram_free", q.vram_free)
        .f("gap_min_us", q.gap.min_ns as f64 / 1e3)
        .f("gap_p50_us", q.gap.p50_ns as f64 / 1e3)
        .f("gap_max_us", q.gap.max_ns as f64 / 1e3)
        .f("wall_us", d.wall_us)
        .f("probe_us", q.read.as_secs_f64() * 1e6)
        .u("tier_layers", d.tier_layers)
        .u("tier_picks", d.tier_picks)
        .f("tier_wait_us", d.tier_wait_us)
        .u("tier_early", d.tier_early)
        .u("node_skipped", d.node_skipped)
        .u("node_trips", d.node_trips)
        .f("node_trip_us", d.node_trip_us())
        .f("node_trip_max_us", q.tiers.trip_max_ns as f64 / 1e3)
        .u("nv_misses", d.nv_misses)
        .u("nv_fills", d.nv_fills)
        .f("nv_fill_us", d.nv_fill_us)
}

/// The steps a `stat summary` covers, folded as they come: what
/// [`Summary::print`] reports and clears.
struct Summary {
    legs: Vec<f64>,
    walls: Vec<f64>,
    straggle_max: f64,
    slots: u64,
    majflt: u64,
    minflt: u64,
    vram_free_min: u64,
    probe_us: f64,
    picks: u64,
    wait_us: f64,
    skipped: u64,
    trips: u64,
    trip_ns: u64,
    nv_misses: u64,
    nv_fills: u64,
}

impl Summary {
    fn new() -> Summary {
        Summary {
            legs: Vec::new(),
            walls: Vec::new(),
            straggle_max: 0.0,
            slots: 0,
            majflt: 0,
            minflt: 0,
            vram_free_min: u64::MAX,
            probe_us: 0.0,
            picks: 0,
            wait_us: 0.0,
            skipped: 0,
            trips: 0,
            trip_ns: 0,
            nv_misses: 0,
            nv_fills: 0,
        }
    }

    /// One step past the warm-up: its deltas `d` and the read `q` that ends it.
    fn push(&mut self, d: &Delta, q: &Probe) {
        self.legs.push(d.leg_us);
        self.walls.push(d.wall_us);
        self.straggle_max = self.straggle_max.max(d.straggle_us);
        self.slots += d.host_slots;
        self.majflt += d.majflt;
        self.minflt += d.minflt;
        self.vram_free_min = self.vram_free_min.min(q.vram_free);
        self.probe_us += q.read.as_secs_f64() * 1e6;
        self.picks += d.tier_picks;
        self.wait_us += d.tier_wait_us;
        self.skipped += d.node_skipped;
        self.trips += d.node_trips;
        self.trip_ns += d.node_trip_ns;
        self.nv_misses += d.nv_misses;
        self.nv_fills += d.nv_fills;
    }

    /// The `stat summary` record of the steps pushed, `vram_free_load` the
    /// free device bytes at the first read; nothing for none.
    fn record(&mut self, vram_free_load: u64) -> Option<Record> {
        let n = self.legs.len();
        if n == 0 {
            return None;
        }
        let mean = |v: &[f64]| v.iter().sum::<f64>() / n as f64;
        let (leg_mean, wall_mean) = (mean(&self.legs), mean(&self.walls));
        self.legs.sort_by(f64::total_cmp);
        self.walls.sort_by(f64::total_cmp);
        let trip_us = if self.trips == 0 {
            0.0
        } else {
            self.trip_ns as f64 / self.trips as f64 / 1e3
        };
        let r = Record::new(&record::STAT_SUMMARY_HOST)
            .u("steps", n)
            .f("leg_us_mean", leg_mean)
            .f("leg_us_p50", lower_median(&self.legs))
            .f("straggle_us_max", self.straggle_max)
            .f("host_slots_mean", self.slots as f64 / n as f64)
            .u("majflt", self.majflt)
            .u("minflt", self.minflt)
            .u("vram_free_load", vram_free_load)
            .u("vram_free_min", self.vram_free_min)
            .f("wall_us_mean", wall_mean)
            .f("wall_us_p50", lower_median(&self.walls))
            .f("probe_us_mean", self.probe_us / n as f64)
            .f("tier_picks_mean", self.picks as f64 / n as f64)
            .f("tier_wait_us_mean", self.wait_us / n as f64)
            .u("node_skipped", self.skipped)
            .f("node_trip_us_mean", trip_us)
            .u("nv_misses", self.nv_misses)
            .u("nv_fills", self.nv_fills);
        *self = Summary::new();
        Some(r)
    }
}

/// One `stat step` record per generated step from the deltas of `probes`
/// (one read before the first generated step, one after each), then the
/// `stat summary` over the steps past `warm`; nothing without two reads.
/// `leg_us` and `host_slots` are summed over the step's `served` layers;
/// `vram_free` is the read after the step, not a delta; `gap_*_us` are the
/// go waits of the step's services (the probe after the step holds them),
/// zeros when it ran none.
pub fn print_stats(probes: &[Probe], warm: usize) {
    record::require(record::groups::host_stats::STATS, "host_stats::print_stats");
    let Some(first) = probes.first() else {
        return;
    };
    let mut summary = Summary::new();
    for (k, w) in probes.windows(2).enumerate() {
        let i = k + 1;
        let d = Delta::between(&w[0], &w[1]);
        step_record(i, i <= warm, &d, &w[1]).print();
        if i > warm {
            summary.push(&d, &w[1]);
        }
    }
    if let Some(r) = summary.record(first.vram_free) {
        r.print();
    }
}

/// A server seat's step statistics: a `stat step` record on stderr for each
/// pass the seat runs, and a `stat summary` over the passes since the last
/// one, flushed where the seat's next prompt call begins ([`SeatStats::flush`]),
/// as its `tier census` is. Armed once at load under `BLOOMERY_STEP_STATS`
/// (the seat keeps `None` otherwise, so an unarmed seat reads no clock and no
/// counter); a prompt call moves the counters past what a step reads, so the
/// seat reads again after it ([`SeatStats::rebase`]) and the next step's
/// deltas start there.
pub struct SeatStats {
    prev: Probe,
    i: usize,
    load_vram_free: u64,
    summary: Summary,
}

impl SeatStats {
    /// Arm the stamps of the tier's node link and take the first read of
    /// `tier` (`None`: a load with no host tier) on `gpu`.
    pub fn open(tier: Option<&HostTier<HostRun>>, gpu: &Gpu) -> Result<SeatStats, GateError> {
        record::require(record::groups::host_stats::STATS, "host_stats::SeatStats");
        if let Some(t) = tier {
            t.arm_trips();
        }
        let prev = Self::read(tier, gpu, None)?;
        Ok(SeatStats {
            load_vram_free: prev.vram_free,
            prev,
            i: 0,
            summary: Summary::new(),
        })
    }

    fn read(
        tier: Option<&HostTier<HostRun>>,
        gpu: &Gpu,
        prev: Option<&Probe>,
    ) -> Result<Probe, GateError> {
        match tier {
            Some(t) => Probe::read(t, gpu, prev),
            None => Probe::bare(gpu),
        }
    }

    /// After a pass of wall `wall`: its `stat step` record, from the counters
    /// since the read before it.
    pub fn step(
        &mut self,
        tier: Option<&HostTier<HostRun>>,
        gpu: &Gpu,
        wall: Duration,
    ) -> Result<(), GateError> {
        let q = Self::read(tier, gpu, Some(&self.prev))?.timed(wall);
        self.i += 1;
        let d = Delta::between(&self.prev, &q);
        step_record(self.i, false, &d, &q).eprint();
        self.summary.push(&d, &q);
        self.prev = q;
        Ok(())
    }

    /// After a prompt call: the counters as they stand, so the next pass's
    /// deltas leave the call's out. Read without a previous sample: a prompt
    /// call's gap span can pass the gap ring (a step-port prompt of more than
    /// `GAP_RING` services), and no record wants the call's gap summary.
    pub fn rebase(&mut self, tier: Option<&HostTier<HostRun>>, gpu: &Gpu) -> Result<(), GateError> {
        self.prev = Self::read(tier, gpu, None)?;
        Ok(())
    }

    /// The `stat summary` record of the passes since the last flush, on
    /// stderr; nothing when there were none.
    pub fn flush(&mut self) {
        if let Some(r) = self.summary.record(self.load_vram_free) {
            r.eprint();
        }
    }
}

/// The lower median of `sorted` (ascending, at least one value): the value at
/// `(n − 1) / 2`, the convention of the go waits' p50 ([`GapSummary`]), so a
/// summary's `_p50` fields mean one thing.
#[must_use]
pub fn lower_median(sorted: &[f64]) -> f64 {
    assert!(!sorted.is_empty(), "lower_median of no values");
    sorted[(sorted.len() - 1) / 2]
}

#[cfg(test)]
mod tests {
    use super::*;

    // No read and one read print nothing and do not panic: a run that generated no step (a plan-only or a zero-token
    // smoke) hands an empty list. Mutant: `probes[0]` read before the guard (b1c8e1d5e) panics here.
    #[test]
    fn no_or_one_read_prints_nothing() {
        print_stats(&[], 0);
        print_stats(&[probe(hybrid(0, 0, 0), Tiers::default(), None)], 0);
    }

    fn probe(hybrid: HybridStats, tiers: Tiers, wall: Option<Duration>) -> Probe {
        Probe {
            hybrid,
            gap: GapSummary::default(),
            tiers,
            nv: NvTierStats::default(),
            majflt: 0,
            minflt: 0,
            vram_free: 1000,
            at: Instant::now(),
            read: Duration::from_micros(7),
            wall,
        }
    }

    fn hybrid(served: u64, leg_ns: u64, host_slots: u64) -> HybridStats {
        HybridStats {
            served,
            leg_ns,
            host_slots,
            ..HybridStats::default()
        }
    }

    // A step reads the difference of its two reads: the layers the host served and the
    // slots it ran, the host leg in us, the tier's layers and picks, and the node layers
    // answered with their mean request-to-answer wall (the sum of their trips over their
    // count, in us); the wall is the caller's own timer, not the span between the reads.
    #[test]
    fn a_step_reads_its_deltas_and_the_mean_of_its_node_trips() {
        let before = probe(
            hybrid(8, 400_000, 60),
            Tiers {
                layers: 10,
                picks: 100,
                trips: 10,
                trip_ns: 1_000_000,
                trip_max_ns: 150_000,
                ..Tiers::default()
            },
            None,
        );
        let after = probe(
            hybrid(12, 700_000, 90),
            Tiers {
                layers: 14,
                picks: 140,
                trips: 14,
                trip_ns: 2_000_000,
                trip_max_ns: 400_000,
                ..Tiers::default()
            },
            Some(Duration::from_micros(2000)),
        );
        let d = Delta::between(&before, &after);
        assert_eq!(
            (
                d.served,
                d.host_slots,
                d.tier_layers,
                d.tier_picks,
                d.node_trips
            ),
            (4, 30, 4, 40, 4)
        );
        assert_eq!(d.leg_us, 300.0);
        assert_eq!(
            d.wall_us, 2000.0,
            "the step's own timer, not the reads' span"
        );
        assert_eq!(d.node_trip_us(), 250.0, "1 000 000 ns over 4 trips");
    }

    // A step that answered no node layer has a trip mean of zero (never a division by
    // zero), and a summary's trip mean is over the trips, not over the steps: a step with
    // none leaves it, and a flush covers the steps since the last and starts again.
    #[test]
    fn the_summary_means_the_trips_over_the_trips_and_a_flush_starts_again() {
        let quiet = probe(hybrid(0, 0, 0), Tiers::default(), None);
        let still = probe(
            hybrid(0, 0, 0),
            Tiers::default(),
            Some(Duration::from_micros(10)),
        );
        let d = Delta::between(&quiet, &still);
        assert_eq!(d.node_trip_us(), 0.0);
        let busy = probe(
            hybrid(4, 100_000, 30),
            Tiers {
                trips: 4,
                trip_ns: 1_000_000,
                trip_max_ns: 300_000,
                ..Tiers::default()
            },
            Some(Duration::from_micros(500)),
        );
        let mut summary = Summary::new();
        summary.push(&d, &still);
        summary.push(&Delta::between(&still, &busy), &busy);
        assert_eq!((summary.trips, summary.trip_ns), (4, 1_000_000));
        assert!(summary.record(1000).is_some(), "two steps kept");
        assert!(summary.record(1000).is_none(), "a flush clears the steps");
    }

    #[test]
    fn the_lower_median_is_the_value_at_the_middle_below() {
        assert_eq!(lower_median(&[1.0]), 1.0);
        assert_eq!(lower_median(&[1.0, 2.0]), 1.0);
        assert_eq!(lower_median(&[1.0, 2.0, 3.0]), 2.0);
        assert_eq!(lower_median(&[1.0, 2.0, 3.0, 4.0]), 2.0);
    }
}
