//! The body's rooms: on a load whose plan spreads its experts at a K/V floor (`Plan::kv_floor`,
//! the mixed load's server default or `BLOOMERY_KV_FLOOR`), every windowless visit's K and V
//! planes are one room ([`Roomed`]), reserved for the context and backed page by page as far as
//! the sequence reaches — the buffers the plan declares as rooms
//! ([`model::arch::place_hybrid::KvLayout::rel_bias_rooms`]), on the card (a plane every step
//! reads whole is card-only whatever `BLOOMERY_KV_HOST` says). The body fits them through the
//! rows a launch writes ([`Body::fit`]) before the launch runs, never inside a capture; a fit that
//! runs out of card bytes asks the placed load's residency machine for expert bytes
//! ([`fit_rooms`]): dense attention demotes card experts first. A reset settles them
//! ([`Body::settle_rooms`]), and with the give-back on ([`KvGiveback::Reset`]) it also restores
//! what the sequence it ends demoted ([`Body::give_back_at_reset`]).
//!
//! What is no room stays flat and counted at the context: the windowed visits' rings, the conv
//! rings. A load with no floor (the whole-card load, `BLOOMERY_KV_FLOOR=off`, residency off)
//! holds its planes flat, zeroed at load, as before.

use std::sync::Arc;
use std::time::Instant;

use cuda_core::CudaStream;
use model::arch::place_hybrid::REL_BIAS_ROOMS;

use super::super::state::{StoreShape, VisitStore};
use super::Body;
pub(super) use crate::room::elastic::GiveBackState;
use crate::room::elastic::{Elastic, ElasticBody, ElasticStats, FilledBytes, give_back_at_reset};
pub use crate::room::elastic::{GivePhases, KvGiveback};
use crate::room::kv::{FreedBytes, KvRoomBody, fit_rooms};
use crate::room::{Backing, Roomed, Run};
use crate::{Gpu, GpuError};

/// The rooms' name in a refusal.
const WHAT: &str = "inkling2 K/V rooms";

/// The windowless visits' K and V rooms of a floored load, one a visit, in run order, and what
/// the residency machine gave back for them.
pub(in super::super) struct KvRooms {
    pub(in super::super) rooms: Vec<Roomed<()>>,
    gave: KvGave,
    /// The positions the plan reserved the rooms' pages for ([`model::placement::Plan::kv_floor`]):
    /// the pages of the first `floor` positions are the plan's, the ones past it the machine
    /// demoted experts for.
    pub(in super::super) floor: usize,
}

/// What the residency machine gave back for the rooms' growth over the load's life
/// ([`KvRoomBody::gave_back`]): the give-backs, the bytes [`fit_rooms`] asked and the machine
/// freed, the slots a layer and the layers of the last one, and the slots of every give-back,
/// each layer's counted (`slot_layers`, what `freed` is a share of).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KvGave {
    pub times: usize,
    pub asked: u64,
    pub freed: u64,
    pub slots: usize,
    pub layers: usize,
    pub slot_layers: usize,
}

impl KvRooms {
    /// Every visit's stores of `shapes`, in run order: with a `floor`, each visit `windowed`
    /// leaves unset ([`super::state::shapes`]'s flags) holds its K and V planes in one room
    /// ([`roomed_store`]), every other visit's planes flat and zeroed ([`VisitStore::new`]);
    /// without, every visit's flat. The rooms come back beside the stores, `None` when no
    /// visit holds one. Load-time only.
    pub(in super::super) fn stores(
        stream: &Arc<CudaStream>,
        shapes: &[StoreShape],
        windowed: impl Iterator<Item = bool>,
        floor: Option<usize>,
    ) -> Result<(Vec<VisitStore>, Option<KvRooms>), GpuError> {
        let mut rooms = Vec::new();
        let mut stores = Vec::with_capacity(shapes.len());
        for (&shape, windowed) in shapes.iter().zip(windowed) {
            if floor.is_some() && !windowed {
                let (store, room) = roomed_store(stream, shape)?;
                stores.push(store);
                rooms.push(room);
            } else {
                stores.push(VisitStore::new(stream, shape)?);
            }
        }
        let rooms = floor.filter(|_| !rooms.is_empty()).map(|floor| KvRooms {
            rooms,
            gave: KvGave::default(),
            floor,
        });
        Ok((stores, rooms))
    }
}

/// A windowless visit's stores of `shape` with its K and V planes in one room on the card: the
/// two planes ([`REL_BIAS_ROOMS`], K then V) of `n_kv` runs, one a key head, of `rows` rows of
/// `head` f16 values — the head-major layout the append writes — every page mapping the spare
/// until a fit backs it; the conv ring flat and zeroed. The planes are views over the room's
/// range: the store's buffers free nothing, the room (held beside them) unmaps it.
fn roomed_store(
    stream: &Arc<CudaStream>,
    shape: StoreShape,
) -> Result<(VisitStore, Roomed<()>), GpuError> {
    const { assert!(REL_BIAS_ROOMS.len() == 2) };
    let row = shape.head * size_of::<u16>();
    let runs: Vec<Run> = (0..shape.n_kv)
        .map(|h| Run {
            at: h * shape.rows * row,
            row,
            per: 1,
            rows: shape.rows,
        })
        .collect();
    let plane = shape.n_kv * shape.rows * shape.head;
    let mut planes = None;
    let room = Roomed::with_backing::<u16, 2>(
        Arc::clone(stream),
        plane,
        &runs,
        "inkling2 windowless K/V",
        Backing::Card,
        |views| views,
    )?
    .map(|[k, v]| planes = Some((k, v)));
    let (kc, vc) = planes.ok_or(GpuError::state(WHAT, "the room's two planes"))?;
    let store = VisitStore::with_planes(stream, shape, (kc, vc))?;
    Ok((store, room))
}

impl Body {
    /// The rooms fitted through `pos + rows` positions before a launch writes rows from `pos`
    /// ([`fit_rooms`]); nothing on a load with no rooms. Never inside a capture.
    ///
    /// # Errors
    ///
    /// The named [`GpuError::NoRoom`] a fit the residency machine cannot make room for ends in.
    pub(super) fn fit(&mut self, pos: usize, rows: usize) -> Result<(), GpuError> {
        if self.kv_rooms.is_none() {
            return Ok(());
        }
        fit_rooms(self, pos, rows)
    }

    /// The bytes the K/V rooms back with memory of their own on the card: what the rows the live
    /// sequence reached hold, by pages. 0 on a load with no rooms.
    #[must_use]
    pub fn room_mapped(&self) -> usize {
        self.kv_rooms
            .as_ref()
            .map_or(0, |r| r.rooms.iter().map(Roomed::mapped).sum())
    }

    /// What the residency machine gave back for the rooms so far; `None` on a load with no
    /// rooms.
    #[must_use]
    pub fn kv_gave(&self) -> Option<KvGave> {
        self.kv_rooms.as_ref().map(|r| r.gave)
    }

    /// The bytes of new card pages a fit through `through` positions asks ([`KvRoomBody::asks`]).
    #[must_use]
    pub fn kv_asks(&self, through: usize) -> usize {
        KvRoomBody::asks(self, through)
    }

    /// Whether the load holds its windowless planes in rooms (its plan spread the experts at a
    /// K/V floor).
    #[must_use]
    pub fn kv_roomed(&self) -> bool {
        self.kv_rooms.is_some()
    }

    /// Every room's pages past the reach of the sequence it ends given back, the sequence's end
    /// ([`Room::settle`]): after the device has finished every call that could read one. With
    /// the give-back on ([`KvGiveback::Reset`]) the pages past the plan's floor go back whatever
    /// the sequence reached ([`Room::settle_within`]): the sequence is dropped, and the restore
    /// that follows needs those card bytes now, not at the next sequence's end.
    pub(super) fn settle_rooms(&mut self) -> Result<(), GpuError> {
        let within = match self.giveback.mode() {
            KvGiveback::Off => usize::MAX,
            KvGiveback::Reset => self.kv_rooms.as_ref().map_or(usize::MAX, |r| r.floor),
        };
        let t = Instant::now();
        let Some(r) = self.kv_rooms.as_mut() else {
            return Ok(());
        };
        let before: usize = r.rooms.iter().map(Roomed::mapped).sum();
        let done = r
            .rooms
            .iter_mut()
            .try_for_each(|room| room.settle_within(within));
        let after: usize = r.rooms.iter().map(Roomed::mapped).sum();
        self.giveback.phases.unmap = t.elapsed();
        self.giveback.phases.unmap_bytes = before.saturating_sub(after) as u64;
        done
    }

    /// Whether a reset restores what the sequence it ends demoted ([`KvGiveback`]); the setting
    /// a load starts with is [`KvGiveback::Off`].
    #[must_use]
    pub fn kv_giveback(&self) -> KvGiveback {
        self.giveback.mode()
    }

    /// Set the give-back. [`KvGiveback::Reset`] is refused by name on a load that holds no rooms
    /// (its plan spread no experts at a K/V floor: nothing is demoted for pages) and on one with
    /// no residency machine (nothing to restore the slots of).
    ///
    /// # Errors
    ///
    /// As above.
    pub fn set_kv_giveback(&mut self, mode: KvGiveback) -> Result<(), GpuError> {
        if mode == KvGiveback::Reset {
            if self.kv_rooms.is_none() {
                return Err(GpuError::state(
                    WHAT,
                    "a load planned at a K/V floor (its windowless planes in rooms) for a give-back \
                     at a reset",
                ));
            }
            if self.withdrawn_slots_machine().is_none() {
                return Err(GpuError::state(
                    WHAT,
                    "a residency machine for a give-back at a reset (BLOOMERY_RESIDENCY off holds \
                     none)",
                ));
            }
        }
        self.giveback.set_mode(mode);
        Ok(())
    }

    /// The give-back's counters over the load's life: the gave-back and filled bytes and counts
    /// the K/V fits and the resets made, the quiet-boundary clock (a reset a tick) and the
    /// boundaries a restore was held ([`ElasticStats::held`]).
    #[must_use]
    pub fn kv_giveback_stats(&self) -> ElasticStats {
        self.giveback.stats()
    }

    /// Where the last reset's wall went ([`GivePhases`]); all zero before the first, and with the
    /// give-back off the rooms' unmapping and the stores' clearing alone.
    #[must_use]
    pub fn kv_giveback_phases(&self) -> GivePhases {
        self.giveback.phases
    }

    /// The experts the restores' seeds copied onto the card over the load's life.
    #[must_use]
    pub fn kv_seeded(&self) -> u64 {
        self.giveback.seeded()
    }

    /// The machine's withdrawn slots on every layer, `None` on a load with no residency machine
    /// ([`ElasticBody::withdrawn_slots`] reads 0 for both a load with none and a card that
    /// withdrew nothing).
    fn withdrawn_slots_machine(&self) -> Option<usize> {
        let p = self.placed.as_ref()?;
        p.host.expert_quantum().map(|_| p.host.withdrawn_slots())
    }

    /// A reset's give-back ([`KvGiveback::Reset`]), after the rooms gave their pages past the
    /// floor back and the host tier settled: when a layer holds a withdrawn slot, the engine
    /// stream drains, the card's free bytes are read and the withdrawn slots the room past the
    /// floor's own unbacked pages holds are restored and seeded ([`give_back`]); the moves and
    /// why a restore was held are kept for [`ElasticBody::take_moves`]. Nothing on a load with
    /// the give-back off, and no card read, sync or allocation where nothing is withdrawn.
    ///
    /// The read waits for no cleanup of cuda-core's retirement thread (`Gpu::settle_frees`,
    /// which this call made until 2026-12-08): the rooms' pages are released on this thread
    /// (`cuMemUnmap` and `cuMemRelease` in the room's `settle_within`), so they are in the free
    /// bytes at once, and a buffer dropped since the last read is a `cuMemFree` on that one
    /// thread, behind every other model's and test's frees in the process (ledger row 61). What
    /// such a free still owes would make the read low, which sizes the restore low (fewer slots
    /// than the demotion freed, the rest at the next reset) and never over-restores. The Small
    /// give-back gate read the lag on both of its resets (2026-12-08, Mid residency, 5090): the free
    /// bytes before and after the settle were equal, 519110656 B and 787546112 B, so the settle
    /// bought nothing here and could end the server on a timeout.
    ///
    /// # Errors
    ///
    /// The card's free bytes unreadable, and the seed's failure after a restore.
    pub(super) fn give_back_at_reset(
        &mut self,
        gpu: &Gpu,
        parked_keep: u64,
    ) -> Result<(), GpuError> {
        if self.giveback.mode() != KvGiveback::Reset {
            return Ok(());
        }
        let Some(r) = self.kv_rooms.as_ref() else {
            return Ok(());
        };
        let live_keep: u64 = r
            .rooms
            .iter()
            .map(|room| room.unbacked_within(r.floor))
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

    pub(super) fn free_card_room_elastic(
        &mut self,
        site: &'static str,
        want: u64,
    ) -> Result<bool, GpuError> {
        crate::free_for_card(self, site, want, |b, e| {
            if b.giveback.mode() == KvGiveback::Reset {
                b.giveback.push(e);
            }
        })
    }
}

impl ElasticBody for Body {
    /// The withdrawn slots' pages backed again on every machine layer
    /// ([`crate::host::placed::PlacedHost::fill_expert_bytes`]); the slots hold no expert until
    /// [`ElasticBody::seed_filled`].
    fn fill_expert_bytes(&mut self, room: u64) -> Result<FilledBytes, GpuError> {
        let t = Instant::now();
        let filled = match self.placed.as_mut() {
            Some(p) => p.host.fill_expert_bytes(room),
            None => Err(GpuError::state(
                WHAT,
                "a residency machine to fill expert slots from",
            )),
        };
        self.giveback.phases.fill = t.elapsed();
        if let Some((_, fill)) = self.placed.as_ref().and_then(|p| p.host.last_phases()) {
            self.giveback.phases.fill_phases = fill;
        }
        filled
    }

    /// The machine's reset to the seed the fill grew: this body's rule only swaps a hot host
    /// expert for a cold card one, so no flip would put an expert in a restored slot, and the
    /// reset copies the seed's experts in at once, in one pass, as a fresh load holds them.
    fn seed_filled(&mut self) -> Result<(), GpuError> {
        let Some(p) = self.placed.as_mut() else {
            return Err(GpuError::state(
                WHAT,
                "a residency machine to copy the restored slots' experts in",
            ));
        };
        let t = Instant::now();
        let report = p.host.seed_filled();
        self.giveback.phases.seed = t.elapsed();
        if let Some((reset, _)) = self.placed.as_ref().and_then(|p| p.host.last_phases()) {
            self.giveback.phases.seed_phases = reset;
        }
        self.giveback.add_seeded(report?.copies as u64);
        Ok(())
    }

    fn expert_quantum(&self) -> Option<(u64, u64)> {
        self.placed.as_ref()?.host.expert_quantum()
    }

    fn withdrawn_slots(&self) -> usize {
        self.placed.as_ref().map_or(0, |p| p.host.withdrawn_slots())
    }

    fn withdrawn_most(&self) -> usize {
        self.placed.as_ref().map_or(0, |p| p.host.withdrawn_most())
    }

    /// A poisoned host tier: the reset runs before the model lifts a refusal's poison
    /// ([`crate::GpuModel::reset`]), and the machine's own reset ([`ElasticBody::seed_filled`])
    /// on a tier in that state would break the machine and leave the poison. The restore waits
    /// for the next reset, after the lift, and the held reset says why.
    fn blocked(&self) -> Option<String> {
        self.placed
            .as_ref()
            .is_some_and(|p| p.host.tier_poisoned())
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

/// The rooms [`fit_rooms`] runs: every windowless visit's planes, the placed load's residency
/// machine the one that frees expert bytes for them. The body shares no page between two
/// sequences, so a fit only backs pages.
impl KvRoomBody for Body {
    const WHAT: &'static str = WHAT;

    fn fit_each(&mut self, _pos: usize, through: usize) -> Result<(), GpuError> {
        match self.kv_rooms.as_mut() {
            Some(r) => r.rooms.iter_mut().try_for_each(|room| room.fit(through)),
            None => Ok(()),
        }
    }

    fn asks(&self, through: usize) -> usize {
        self.kv_rooms
            .as_ref()
            .map_or(0, |r| r.rooms.iter().map(|room| room.asks(through)).sum())
    }

    /// The placed host's machine gives the bytes back
    /// ([`crate::host::placed::PlacedHost::free_expert_bytes`]); a load with no placed host has
    /// none and is refused by name.
    fn gave_back(&mut self, asked: u64, freed: &FreedBytes) {
        self.giveback.stats_mut().gave_back(freed.bytes);
        if self.giveback.mode() == KvGiveback::Reset {
            self.giveback.push(Elastic::GiveBack {
                site: "fit",
                asked,
                freed: *freed,
            });
        }
        if let Some(r) = self.kv_rooms.as_mut() {
            r.gave = KvGave {
                times: r.gave.times + 1,
                asked: r.gave.asked + asked,
                freed: r.gave.freed + freed.bytes,
                slots: freed.slots,
                layers: freed.layers,
                slot_layers: r.gave.slot_layers + freed.slots * freed.layers,
            };
        }
    }

    fn free_expert_bytes(&mut self, want: u64) -> Result<FreedBytes, GpuError> {
        match self.placed.as_mut() {
            Some(p) => p.host.free_expert_bytes(want),
            None => Err(GpuError::state(
                WHAT,
                "a residency machine to free expert bytes for the stores",
            )),
        }
    }
}
