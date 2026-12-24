//! The host set a placed load read in and, when asked, locked: a load
//! artifact the host tier holds for the model's lifetime, declared before
//! the host computation whose mappings its lock's spans are pages of.

use crate::GpuError;
use crate::room::host_grow::HostYielder;
use bloomery_levers::HostCfg;
use gguf::Split;
use model::placement::host_lock::{HostLock, HostSet, Walk, YieldPages};
use model::placement::workstation::ArenaGrant;
use model::placement::{ExpertList, ModelTensor, Plan, Yield};
use model::r8file::{HostR8, R8Source};

/// What a placed load did to its plan's host set: populated it, locked it,
/// both or neither ([`HostCfg`]), in the files the host tier reads
/// ([`HostR8`]). Holds the lock, when there is one, for as long as it lives;
/// its owner keeps the split's mappings alive longer.
pub struct HostResidency {
    set: HostSet,
    /// The sidecar's answer the set was made beside, which a count of its pages reads it through again.
    r8: HostR8,
    populate: Option<Walk>,
    lock: Option<HostLock>,
    arena: ArenaGrant,
    /// The pages of the host experts the plan keeps at load to yield to its K/V's growth
    /// (`HostTotals::grow`), resolved at load; `None` for a plan with none.
    yields: Option<YieldPages>,
}

impl HostResidency {
    /// The host set of `plan` over `split` — the host segments whose tensor
    /// `keep` selects — populated, then locked, as `cfg` asks. Populating
    /// first makes the lock a walk over resident pages. When the host tier
    /// reads the r8 sidecar ([`HostR8::at_load`] under `cfg.r8`, the same
    /// reading and the same mapping a V4.1 host tier's build takes), the
    /// stacks it holds are walked in its mapping and their source pages are
    /// not; everything else is the source's.
    pub fn at_load(
        split: &Split,
        plan: &Plan<'_>,
        keep: impl Fn(&ModelTensor) -> bool,
        cfg: HostCfg,
    ) -> Result<HostResidency, GpuError> {
        HostResidency::at_load_with(split, plan, keep, cfg, &[], &[])
    }

    /// [`HostResidency::at_load`] of a set that also holds `extra` and knows
    /// `known`, experts of card segments the host must serve too
    /// ([`HostSet::of_known`]: adaptive residency's churn pool): `extra`'s
    /// are populated and locked with the plan's host segments, `known`'s
    /// neither.
    pub fn at_load_with(
        split: &Split,
        plan: &Plan<'_>,
        keep: impl Fn(&ModelTensor) -> bool,
        cfg: HostCfg,
        extra: &[(usize, ExpertList)],
        known: &[(usize, ExpertList)],
    ) -> Result<HostResidency, GpuError> {
        const WHAT: &str = "HostResidency::at_load";
        let r8 = HostR8::at_load(split, cfg.r8)?;
        let src = R8Source::of(split, &r8)?;
        let set = HostSet::of_known(src, plan, keep, extra, known)
            .map_err(|e| GpuError::plan(WHAT, e))?;
        let populate = cfg
            .populate
            .then(|| set.populate(src))
            .transpose()
            .map_err(|e| GpuError::plan(WHAT, e))?;
        let lock = cfg
            .lock
            .then(|| HostLock::lock(src, &set))
            .transpose()
            .map_err(|e| GpuError::plan(WHAT, e))?;
        let grow: Vec<(usize, u32)> = plan
            .host
            .grow
            .yields
            .iter()
            .map(|y| (y.layer, y.id))
            .collect();
        let yields = (!grow.is_empty())
            .then(|| YieldPages::of(src, plan, &grow))
            .transpose()
            .map_err(|e| GpuError::plan(WHAT, e))?;
        Ok(HostResidency {
            set,
            r8,
            populate,
            lock,
            arena: ArenaGrant::whole(plan.host.nvme_arena_bytes),
            yields,
        })
    }

    /// This load with the NVMe tier arena `arena` the host's reading let it
    /// take ([`HostNeed::grant`](model::placement::workstation::HostNeed::grant)),
    /// in place of the plan's own.
    #[must_use]
    pub fn with_arena(mut self, arena: ArenaGrant) -> HostResidency {
        self.arena = arena;
        self
    }

    /// The host set the load walked.
    #[must_use]
    pub fn set(&self) -> &HostSet {
        &self.set
    }

    /// The set's pages and how many of them the page cache holds now ([`HostSet::resident_total`]), over
    /// `split`, the split the set was made from; `None` for an empty set, refused by name where the answer
    /// would not be the truth.
    pub fn resident_total(&self, split: &Split) -> Result<Option<(u64, u64)>, GpuError> {
        const WHAT: &str = "HostResidency::resident_total";
        let src = R8Source::of(split, &self.r8)?;
        self.set
            .resident_total(src)
            .map_err(|e| GpuError::plan(WHAT, e))
    }

    /// The populate walk; `None` with `BLOOMERY_HOST_POPULATE=0`.
    #[must_use]
    pub fn populated(&self) -> Option<&Walk> {
        self.populate.as_ref()
    }

    /// The lock; `None` unless `BLOOMERY_HOST_LOCK=1`.
    #[must_use]
    pub fn lock(&self) -> Option<&HostLock> {
        self.lock.as_ref()
    }

    /// The NVMe tier arena the load builds: the plan's, or what the host's
    /// reading left of it ([`HostResidency::with_arena`]).
    #[must_use]
    pub fn arena(&self) -> ArenaGrant {
        self.arena
    }
}

impl HostYielder for HostResidency {
    /// Each yield's pages given up through the runs resolved at load ([`YieldPages::release`]),
    /// unlocked first under the load's lock. Refused by name on a load whose plan kept no host
    /// expert to yield, or a yield past the ones resolved.
    fn yield_experts(&mut self, at: usize, yields: &[Yield]) -> Result<u64, GpuError> {
        const WHAT: &str = "HostResidency::yield_experts";
        let unlock = self.lock.is_some();
        let pages = self.yields.as_mut().ok_or(GpuError::State {
            what: WHAT,
            missing: "host experts the plan kept to yield",
        })?;
        let mut dropped = 0u64;
        for k in at..at + yields.len() {
            dropped += pages
                .release(k, unlock)
                .map_err(|e| GpuError::plan(WHAT, e))?;
        }
        Ok(dropped)
    }
}
