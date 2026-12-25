//! The body's rooms: every stored layer's cache rows are one ([`bloomery_gpu::RoomTensor`]) and every
//! indexer's keys another, reserved for the context and backed page by page as far as the sequence
//! reaches. A list names the cache rows a step reads, so under the plan's `BLOOMERY_KV_HOST` word their
//! pages may lie on the host; the keys are read whole and stay on the card. A looped layer's ring lies
//! behind its rows in the same tensor and is backed with the first of them.
//!
//! The plan counts the rooms at its floor ([`model::arch::place_hybrid::KvLayout::with_latent_rooms`]);
//! the body fits them through the rows a launch writes ([`Body::fit`]) before it runs. A fit that runs
//! out of card bytes asks the residency machine for experts' ([`bloomery_gpu::fit_rooms`]), which it
//! refuses while a long prompt borrows their slots, so a prompt call fits each segment's rows between two
//! passes, before the segment borrows any ([`fit_segment`]).
//! A reset gives the pages back, and with [`KvGiveback::Reset`] the experts too; so does the first prompt
//! call after a cut that left a longer sequence's pages behind ([`give_back_cut`]).

use std::sync::Arc;
use std::time::Instant;

use bloomery_gpu::host::served::{ResidencyParts, TierBody};
use bloomery_gpu::model::HostServed;
use bloomery_gpu::{
    Elastic, ElasticBody, ElasticStats, FilledBytes, FreedBytes, GiveBackState, GivePhases, Gpu,
    GpuError, KvBackings, KvGiveback, KvRoomBody, fit_rooms, free_for_card, give_back,
    give_back_at_reset,
};
use bloomery_levers::KvHost;
use model::placement::Plan;
use model::placement::elastic::GiveBackRule;

use crate::body::{Body, GlmLoopModel};

const WHAT: &str = "glm_loop Body rooms";

/// What the body keeps for its rooms: the plan's floor in positions, and the give-back.
#[derive(Default)]
pub(crate) struct Rooms {
    pub floor: Option<usize>,
    pub giveback: GiveBackState,
}

/// Where the stores' pages lie on the load `plan` made on its stage card `card`. A load with no
/// `machine` to free experts' bytes later keeps free what its card-only rooms may still back.
pub(crate) fn backings(gpu: &Gpu, plan: &Plan<'_>, card: usize, machine: bool) -> KvBackings {
    let of = KvBackings::of_plan(plan, card, gpu.opened_free());
    KvBackings {
        keep: of.keep.holding_growth(!machine && of.word != KvHost::Off),
        ..of
    }
}

/// The rooms of `m` fitted through the last of the `n` rows a prompt call's next segment feeds from its
/// position, with no pass open; nothing for rows past the context, which the segment's pass refuses.
pub(crate) fn fit_segment(m: &mut GlmLoopModel, n: usize) -> Result<(), GpuError> {
    let at = m.pos() as usize;
    let (_, _, body) = m.body_parts(WHAT)?;
    if at.saturating_add(n) > body.sh.ctx {
        return Ok(());
    }
    body.fit(at, n)
}

/// [`Body::give_back_past`] ahead of a prompt call of `n` rows at `m`'s position, with no pass open.
pub(crate) fn give_back_cut(m: &mut GlmLoopModel, n: usize) -> Result<(), GpuError> {
    let at = m.pos() as usize;
    let (gpu, _, body) = m.body_parts(WHAT)?;
    body.give_back_past(gpu, (at, at.saturating_add(n)))
}

impl Body {
    /// The rooms fitted through `pos + rows` positions before a launch writes rows from `pos`. Never
    /// inside a capture.
    pub(crate) fn fit(&mut self, pos: usize, rows: usize) -> Result<(), GpuError> {
        fit_rooms(self, pos, rows)
    }

    /// The bytes the rooms back with memory of their own, on the card and on the host.
    #[must_use]
    pub fn room_mapped(&self) -> (usize, usize) {
        self.stores
            .iter()
            .flat_map(|st| {
                let keys = st.index.as_ref().map(|i| i.keys.mapped());
                [Some(st.latent.mapped()), keys]
            })
            .flatten()
            .fold((0, 0), |(c, h), (card, host)| (c + card, h + host))
    }

    /// Every room's pages past what the sequence reached given back, its end; with the give-back on,
    /// those past the plan's floor whatever it reached.
    pub(crate) fn settle_rooms(&mut self) -> Result<(), GpuError> {
        self.settle_within(match self.rooms.giveback.mode() {
            KvGiveback::Off => usize::MAX,
            KvGiveback::Reset => self.rooms.floor.unwrap_or(usize::MAX),
        })
    }

    /// Every room's pages past the first `within` positions given back.
    fn settle_within(&mut self, within: usize) -> Result<(), GpuError> {
        let before = self.room_mapped().0;
        let t = Instant::now();
        for st in &mut self.stores {
            st.latent.settle_within(within)?;
            if let Some(i) = &mut st.index {
                i.keys.settle_within(within)?;
            }
        }
        let after = self.room_mapped().0;
        let phases = &mut self.rooms.giveback.phases;
        phases.unmap = t.elapsed();
        phases.unmap_bytes = before.saturating_sub(after) as u64;
        Ok(())
    }

    /// Whether a reset restores the experts the sequence it ends demoted.
    #[must_use]
    pub fn kv_giveback(&self) -> KvGiveback {
        self.rooms.giveback.mode()
    }

    /// Set the give-back.
    ///
    /// # Errors
    /// By name, for [`KvGiveback::Reset`] on a load with no K/V floor or no residency machine.
    pub fn set_kv_giveback(&mut self, mode: KvGiveback) -> Result<(), GpuError> {
        let missing = |missing| GpuError::State {
            what: WHAT,
            missing,
        };
        if mode == KvGiveback::Reset {
            if self.rooms.floor.is_none() {
                return Err(missing(
                    "a load planned at a K/V floor for a give-back at a reset",
                ));
            }
            if self.expert_quantum().is_none() {
                return Err(missing(
                    "a residency machine for a give-back at a reset (BLOOMERY_RESIDENCY off holds none)",
                ));
            }
        }
        self.rooms.giveback.set_mode(mode);
        Ok(())
    }

    /// The give-back's counters over the load's life.
    #[must_use]
    pub fn kv_giveback_stats(&self) -> ElasticStats {
        self.rooms.giveback.stats()
    }

    /// Where the last reset's wall went.
    #[must_use]
    pub fn kv_giveback_phases(&self) -> GivePhases {
        self.rooms.giveback.phases
    }

    /// What a reset gives back once the stores are empty: the experts the sequence demoted, in the card
    /// bytes the floor's own pages do not still need.
    pub(crate) fn give_back(&mut self, gpu: &Gpu, parked_keep: u64) -> Result<(), GpuError> {
        let (KvGiveback::Reset, Some(floor)) = (self.rooms.giveback.mode(), self.rooms.floor)
        else {
            return Ok(());
        };
        let own = self.unbacked_within(floor);
        give_back_at_reset(
            self,
            gpu,
            own.saturating_add(parked_keep),
            |b, d| b.rooms.giveback.phases.card_read = d,
            |b, moved| b.rooms.giveback.extend(moved),
        )
    }

    /// The device bytes the first `positions` positions' rows still ask of the card.
    fn unbacked_within(&self, positions: usize) -> u64 {
        self.stores
            .iter()
            .map(|st| {
                let keys = st.index.as_ref();
                st.latent.unbacked_within(positions)
                    + keys.map_or(0, |i| i.keys.unbacked_within(positions))
            })
            .sum()
    }

    /// The device bytes the rooms back past the first `positions` positions' rows.
    fn backed_past(&self, positions: usize) -> u64 {
        self.stores
            .iter()
            .map(|st| {
                let keys = st.index.as_ref();
                st.latent.backed_past(positions) + keys.map_or(0, |i| i.keys.backed_past(positions))
            })
            .sum()
    }

    /// What a cut left of a longer sequence given back, ahead of a call whose rows run from `at` to
    /// `through`: the rooms' pages past them and the plan's floor, and the experts those took, as at a
    /// reset. Only with the give-back on, and only where the pages hold a slot of every layer the machine
    /// moves.
    fn give_back_past(&mut self, gpu: &Gpu, (at, through): (usize, usize)) -> Result<(), GpuError> {
        let (KvGiveback::Reset, Some(floor), Some((layers, slot))) = (
            self.rooms.giveback.mode(),
            self.rooms.floor,
            self.expert_quantum(),
        ) else {
            return Ok(());
        };
        let within = through.max(floor);
        if self.withdrawn_most() == 0 || self.backed_past(within) < layers.saturating_mul(slot) {
            return Ok(());
        }
        self.shell.hybrid.settle(gpu.stream())?;
        self.settle_within(within)?;
        // The rows below `at` live on: the rooms count them as this sequence's again.
        self.fit_each(at, at)?;
        let keep = self.unbacked_within(within);
        let stream = gpu.stream();
        stream.synchronize()?;
        let (free, _) = gpu.mem_info()?;
        let mut moved = Vec::new();
        let room = (free as u64, keep);
        let done = give_back(self, "cut", room, GiveBackRule::RESET, |e| moved.push(e));
        self.rooms.giveback.extend(moved);
        done
    }

    /// Experts' bytes freed for an allocation of the card's that is no room.
    pub(crate) fn free_card(&mut self, site: &'static str, want: u64) -> Result<bool, GpuError> {
        free_for_card(self, site, want, |b, e| {
            if b.rooms.giveback.mode() == KvGiveback::Reset {
                b.rooms.giveback.push(e);
            }
        })
    }
}

/// The refusal of a load with no residency machine.
fn no_machine() -> GpuError {
    GpuError::State {
        what: WHAT,
        missing: "a residency machine to move experts' bytes for the stores",
    }
}

impl KvRoomBody for Body {
    const WHAT: &'static str = WHAT;

    fn fit_each(&mut self, pos: usize, through: usize) -> Result<(), GpuError> {
        for st in &mut self.stores {
            // The keys first: they have no other place than the card.
            if let Some(i) = &mut st.index {
                i.keys.fit(through)?;
                i.keys.own_from(pos)?;
            }
            st.latent.fit(through)?;
            st.latent.own_from(pos)?;
        }
        Ok(())
    }

    fn asks(&self, through: usize) -> usize {
        self.stores
            .iter()
            .map(|st| {
                let keys = st.index.as_ref().map_or(0, |i| i.keys.asks(through));
                st.latent.asks(through) + keys
            })
            .sum()
    }

    fn free_expert_bytes(&mut self, want: u64) -> Result<FreedBytes, GpuError> {
        // The slots the last long prompt borrowed hold their experts again before a page of them goes.
        self.units.settle_bulk()?;
        let stream = Arc::clone(&self.engine);
        let ResidencyParts { glue, hybrid, .. } = self.residency_parts().ok_or_else(no_machine)?;
        let freed = glue.free_bytes(hybrid, &stream, want)?;
        Ok(FreedBytes {
            bytes: freed.bytes,
            slots: freed.k,
            layers: freed.layers.len(),
        })
    }

    fn gave_back(&mut self, asked: u64, freed: &FreedBytes) {
        self.rooms.giveback.stats_mut().gave_back(freed.bytes);
        if self.rooms.giveback.mode() == KvGiveback::Reset {
            self.rooms.giveback.push(Elastic::GiveBack {
                site: "fit",
                asked,
                freed: *freed,
            });
        }
    }
}

impl ElasticBody for Body {
    fn fill_expert_bytes(&mut self, room: u64) -> Result<FilledBytes, GpuError> {
        let t = Instant::now();
        self.units.settle_bulk()?;
        let ResidencyParts { glue, hybrid, .. } = self.residency_parts().ok_or_else(no_machine)?;
        let filled = glue.fill_bytes(hybrid, room)?;
        let phases = &mut self.rooms.giveback.phases;
        phases.fill = t.elapsed();
        if let Some(m) = self.shell.hybrid.swap() {
            phases.fill_phases = m.last_fill_phases();
        }
        Ok(FilledBytes {
            bytes: filled.bytes,
            slots: filled.k,
            layers: filled.layers.len(),
        })
    }

    fn seed_filled(&mut self) -> Result<(), GpuError> {
        let stream = Arc::clone(&self.engine);
        let t = Instant::now();
        let report = HostServed::residency_reset(self, &stream)?.ok_or_else(no_machine)?;
        let phases = &mut self.rooms.giveback.phases;
        phases.seed = t.elapsed();
        if let Some(m) = self.shell.hybrid.swap() {
            phases.seed_phases = m.last_reset_phases();
        }
        self.rooms.giveback.add_seeded(report.copies as u64);
        Ok(())
    }

    fn expert_quantum(&self) -> Option<(u64, u64)> {
        self.shell.glue.quantum(&self.shell.hybrid)
    }

    fn withdrawn_slots(&self) -> usize {
        self.shell.glue.withdrawn_slots(&self.shell.hybrid)
    }

    fn withdrawn_most(&self) -> usize {
        self.shell.glue.withdrawn_most(&self.shell.hybrid)
    }

    fn blocked(&self) -> Option<String> {
        self.shell.hybrid.is_poisoned().then(|| {
            "the host tier is poisoned (its refusal lifts after this reset): the restore waits for the \
             next one"
                .to_owned()
        })
    }

    fn elastic_stats(&mut self) -> &mut ElasticStats {
        self.rooms.giveback.stats_mut()
    }

    fn take_moves(&mut self) -> Vec<Elastic> {
        self.rooms.giveback.take_moves()
    }
}
