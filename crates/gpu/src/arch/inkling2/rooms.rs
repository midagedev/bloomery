//! The body's rooms: on a load whose plan spreads its experts at a K/V floor (`Plan::kv_floor`,
//! the mixed load's server default or `BLOOMERY_KV_FLOOR`), every windowless visit's K and V
//! planes are one room ([`Roomed`]), reserved for the context and backed page by page as far as
//! the sequence reaches — the buffers the plan declares as rooms
//! ([`model::arch::place_hybrid::KvLayout::rel_bias_rooms`]), on the card (a plane every step
//! reads whole is card-only whatever `BLOOMERY_KV_HOST` says). The body fits them through the
//! rows a launch writes ([`Body::fit`]) before the launch runs, never inside a capture; a fit that
//! runs out of card bytes asks the placed load's residency machine for expert bytes
//! ([`fit_rooms`]): dense attention demotes card experts first. A reset settles them
//! ([`Body::settle_rooms`]).
//!
//! What is no room stays flat and counted at the context: the windowed visits' rings, the conv
//! rings. A load with no floor (the whole-card load, `BLOOMERY_KV_FLOOR=off`, residency off)
//! holds its planes flat, zeroed at load, as before.

use std::sync::Arc;

use cuda_core::CudaStream;
use model::arch::place_hybrid::REL_BIAS_ROOMS;

use super::super::state::{StoreShape, VisitStore};
use super::Body;
use crate::GpuError;
use crate::room::kv::{FreedBytes, KvRoomBody, fit_rooms};
use crate::room::{Backing, Room, Roomed, Run};

/// The rooms' name in a refusal.
const WHAT: &str = "inkling2 K/V rooms";

/// The windowless visits' K and V rooms of a floored load, one a visit, in run order, and what
/// the residency machine gave back for them.
pub(super) struct KvRooms {
    rooms: Vec<Roomed<()>>,
    gave: KvGave,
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
    /// Every visit's stores of `shapes`, in run order: with `floored`, each visit `windowed`
    /// leaves unset ([`super::state::shapes`]'s flags) holds its K and V planes in one room
    /// ([`roomed_store`]), every other visit's planes flat and zeroed ([`VisitStore::new`]);
    /// without, every visit's flat. The rooms come back beside the stores, `None` when no
    /// visit holds one. Load-time only.
    pub(super) fn stores(
        stream: &Arc<CudaStream>,
        shapes: &[StoreShape],
        windowed: impl Iterator<Item = bool>,
        floored: bool,
    ) -> Result<(Vec<VisitStore>, Option<KvRooms>), GpuError> {
        let mut rooms = Vec::new();
        let mut stores = Vec::with_capacity(shapes.len());
        for (&shape, windowed) in shapes.iter().zip(windowed) {
            if floored && !windowed {
                let (store, room) = roomed_store(stream, shape)?;
                stores.push(store);
                rooms.push(room);
            } else {
                stores.push(VisitStore::new(stream, shape)?);
            }
        }
        let rooms = (!rooms.is_empty()).then_some(KvRooms {
            rooms,
            gave: KvGave::default(),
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
    /// ([`Room::settle`]): after the device has finished every call that could read one.
    pub(super) fn settle_rooms(&mut self) -> Result<(), GpuError> {
        match self.kv_rooms.as_mut() {
            Some(r) => r
                .rooms
                .iter_mut()
                .flat_map(|room| room.rooms_mut().iter_mut())
                .try_for_each(Room::settle),
            None => Ok(()),
        }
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
