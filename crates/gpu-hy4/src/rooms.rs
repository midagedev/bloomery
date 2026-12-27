//! The body's rooms: every sparse layer's cache is one ([`bloomery_gpu::RoomTensor`]), backed page
//! by page as far as the sequence reaches, on the card or, under the plan's `BLOOMERY_KV_HOST`
//! word, on the host. The plan counts them at its floor ([`model::arch::hy4::place`]); the body
//! fits them through the rows a launch writes ([`Body::fit`]) before the launch runs, never inside
//! a capture, and a reset gives the pages back.
//!
//! What is no room stays flat and counted at the context: the pooled keys, their scores, the index
//! ring, the list and the window layers' rings. A fit that runs out of card bytes asks the placed
//! load's residency machine for expert bytes, and on a load that runs none it is the room's named
//! refusal ([`bloomery_gpu::fit_rooms`]); no page is shared between two sequences' stores.

use std::time::Instant;

use bloomery_gpu::{
    Elastic, ElasticBody, ElasticStats, FilledBytes, FreedBytes, GivePhases, Gpu, GpuError,
    KvGiveback, KvRoomBody, RoomTensor, fit_rooms, free_for_card, give_back_at_reset,
};

use crate::body::{Body, Store, WHAT};

impl Body {
    /// Every sparse layer's cache room, layer by layer.
    fn rooms_mut(&mut self) -> impl Iterator<Item = &mut RoomTensor<u16>> {
        self.stores.iter_mut().filter_map(|store| match store {
            Store::Dsa(d) => Some(&mut d.cache),
            Store::Swa { .. } => None,
        })
    }

    /// The rooms fitted through `pos + rows` positions before a launch writes rows from `pos`
    /// ([`fit_rooms`]). Never inside a capture.
    pub(crate) fn fit(&mut self, pos: usize, rows: usize) -> Result<(), GpuError> {
        fit_rooms(self, pos, rows)
    }

    /// Every cache room backed through `positions` positions at once: the pages a flat store of
    /// that many positions would hold, which a gate's baseline reads to prove the lazily fitted
    /// rooms hold the same rows. Never inside a capture.
    ///
    /// # Errors
    ///
    /// The room's named refusal ([`GpuError::NoRoom`]).
    pub fn fit_through(&mut self, positions: usize) -> Result<(), GpuError> {
        self.fit(0, positions)
    }

    /// The bytes the cache rooms back with memory of their own, on the card and on the host: what
    /// the rows the live sequence reached hold, by pages.
    #[must_use]
    pub fn room_mapped(&self) -> (usize, usize) {
        self.stores
            .iter()
            .filter_map(|store| match store {
                Store::Dsa(d) => Some(d.cache.mapped()),
                Store::Swa { .. } => None,
            })
            .fold((0, 0), |(c, h), (rc, rh)| (c + rc, h + rh))
    }

    /// Every cache room's pages given back, the sequence's end: after the device has finished
    /// every call that could read one. With `--kv-giveback reset`, pages past the K/V floor go
    /// back whatever the sequence reached.
    pub(crate) fn settle_rooms(&mut self) -> Result<(), GpuError> {
        let within = match self.giveback.mode() {
            KvGiveback::Off => usize::MAX,
            KvGiveback::Reset => self.kv_floor.unwrap_or(usize::MAX),
        };
        let before = self.room_mapped().0;
        let t = Instant::now();
        let done = self
            .rooms_mut()
            .try_for_each(|room| room.settle_within(within));
        let after = self.room_mapped().0;
        self.giveback.phases.unmap = t.elapsed();
        self.giveback.phases.unmap_bytes = before.saturating_sub(after) as u64;
        done
    }

    /// Whether a reset restores what the sequence it ends demoted ([`KvGiveback`]).
    #[must_use]
    pub fn kv_giveback(&self) -> KvGiveback {
        self.giveback.mode()
    }

    /// Set the K/V give-back mode. [`KvGiveback::Reset`] is refused by name without a K/V floor
    /// or without a residency machine.
    ///
    /// # Errors
    ///
    /// As above.
    pub fn set_kv_giveback(&mut self, mode: KvGiveback) -> Result<(), GpuError> {
        if mode == KvGiveback::Reset {
            if self.kv_floor.is_none() {
                return Err(GpuError::State {
                    what: WHAT,
                    missing: "a load planned at a K/V floor for a give-back at a reset",
                });
            }
            if self.expert_quantum().is_none() {
                return Err(GpuError::State {
                    what: WHAT,
                    missing: "a residency machine for a give-back at a reset (BLOOMERY_RESIDENCY \
                              off holds none)",
                });
            }
        }
        self.giveback.set_mode(mode);
        Ok(())
    }

    /// The give-back's counters over the load's life ([`ElasticStats`]).
    #[must_use]
    pub fn kv_giveback_stats(&self) -> ElasticStats {
        self.giveback.stats()
    }

    /// Where the last reset's wall went ([`GivePhases`]).
    #[must_use]
    pub fn kv_giveback_phases(&self) -> GivePhases {
        self.giveback.phases
    }

    /// The experts the restores' seeds copied onto the card over the load's life.
    #[must_use]
    pub fn kv_seeded(&self) -> u64 {
        self.giveback.seeded()
    }

    pub(crate) fn give_back_at_reset(
        &mut self,
        gpu: &Gpu,
        parked_keep: u64,
    ) -> Result<(), GpuError> {
        if self.giveback.mode() != KvGiveback::Reset {
            return Ok(());
        }
        let Some(floor) = self.kv_floor else {
            return Ok(());
        };
        let live_keep: u64 = self
            .stores
            .iter()
            .filter_map(|store| match store {
                Store::Dsa(d) => Some(d.cache.unbacked_within(floor)),
                Store::Swa { .. } => None,
            })
            .sum();
        let keep = live_keep.saturating_add(parked_keep);
        give_back_at_reset(
            self,
            gpu,
            keep,
            |b, d| b.giveback.phases.card_read = d,
            |b, moved| b.giveback.extend(moved),
        )
    }

    pub(crate) fn free_card_room_elastic(
        &mut self,
        site: &'static str,
        want: u64,
    ) -> Result<bool, GpuError> {
        free_for_card(self, site, want, |b, e| {
            if b.giveback.mode() == KvGiveback::Reset {
                b.giveback.push(e);
            }
        })
    }
}

impl ElasticBody for Body {
    fn fill_expert_bytes(&mut self, room: u64) -> Result<FilledBytes, GpuError> {
        self.settle_bulk()?;
        let t = Instant::now();
        let filled = match self.placed.as_mut() {
            Some(p) => p.fill_expert_bytes(room),
            None => Err(GpuError::State {
                what: WHAT,
                missing: "a residency machine to fill expert slots from",
            }),
        };
        self.giveback.phases.fill = t.elapsed();
        if let Some((_, fill)) = self.placed.as_ref().and_then(|p| p.last_phases()) {
            self.giveback.phases.fill_phases = fill;
        }
        filled
    }

    fn seed_filled(&mut self) -> Result<(), GpuError> {
        let Some(p) = self.placed.as_mut() else {
            return Err(GpuError::State {
                what: WHAT,
                missing: "a residency machine to copy the restored slots' experts in",
            });
        };
        let t = Instant::now();
        let report = p.seed_filled();
        self.giveback.phases.seed = t.elapsed();
        if let Some((reset, _)) = self.placed.as_ref().and_then(|p| p.last_phases()) {
            self.giveback.phases.seed_phases = reset;
        }
        self.giveback.add_seeded(report?.copies as u64);
        Ok(())
    }

    fn expert_quantum(&self) -> Option<(u64, u64)> {
        self.placed.as_ref()?.expert_quantum()
    }

    fn withdrawn_slots(&self) -> usize {
        self.placed.as_ref().map_or(0, |p| p.withdrawn_slots())
    }

    fn withdrawn_most(&self) -> usize {
        self.placed.as_ref().map_or(0, |p| p.withdrawn_most())
    }

    fn blocked(&self) -> Option<String> {
        self.placed
            .as_ref()
            .is_some_and(|p| p.tier_poisoned())
            .then(|| {
                "the host tier is poisoned (its refusal lifts after this reset): the restore waits \
                 for the next one"
                    .to_owned()
            })
    }

    fn elastic_stats(&mut self) -> &mut ElasticStats {
        self.giveback.stats_mut()
    }

    fn take_moves(&mut self) -> Vec<Elastic> {
        self.giveback.take_moves()
    }
}

/// The rooms [`fit_rooms`] runs: every sparse layer's cache, the placed load's residency machine
/// the one that frees expert bytes for them.
impl KvRoomBody for Body {
    const WHAT: &'static str = WHAT;

    fn fit_each(&mut self, pos: usize, through: usize) -> Result<(), GpuError> {
        self.rooms_mut().try_for_each(|room| {
            room.fit(through)?;
            room.own_from(pos)
        })
    }

    fn asks(&self, through: usize) -> usize {
        self.stores
            .iter()
            .map(|store| match store {
                Store::Dsa(d) => d.cache.asks(through),
                Store::Swa { .. } => 0,
            })
            .sum()
    }

    /// The placed host's machine gives the bytes back
    /// ([`bloomery_gpu::host::placed::PlacedHost::free_expert_bytes`]); a whole-card load has
    /// none and is refused by name.
    fn free_expert_bytes(&mut self, want: u64) -> Result<FreedBytes, GpuError> {
        self.settle_bulk()?;
        match self.placed.as_mut() {
            Some(p) => p.free_expert_bytes(want),
            None => Err(GpuError::State {
                what: WHAT,
                missing: "a residency machine to free expert bytes for the stores",
            }),
        }
    }

    fn gave_back(&mut self, asked: u64, freed: &FreedBytes) {
        self.giveback.stats_mut().gave_back(freed.bytes);
        if self.giveback.mode() == KvGiveback::Reset {
            self.giveback.push(Elastic::GiveBack {
                site: "fit",
                asked,
                freed: *freed,
            });
        }
    }
}
