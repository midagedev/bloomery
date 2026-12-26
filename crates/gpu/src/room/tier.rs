//! The rooms of a body over the common host tier ([`TierRooms`]): what every such body does the same way
//! with the by-position stores it holds in rooms ([`RoomTensor`]), over the residency machine its shell
//! runs. A body names its rooms, its shell and its book; this file fits them, frees and fills experts'
//! bytes for them ([`KvRoomBody`], [`ElasticBody`]) and gives back what a sequence no longer reaches.
//!
//! The plan counts the rooms at its floor and the body fits them through the rows a launch writes
//! ([`TierRooms::fit`]) before it runs. A fit that runs out of card bytes asks the residency machine for
//! experts' ([`fit_rooms`]), which it refuses while a long prompt borrows their slots, so a prompt call fits
//! each segment's rows between two passes, before the segment borrows any ([`fit_segment`]). A reset gives
//! the pages back, and with [`KvGiveback::Reset`] the experts too; so does the first prompt call after a
//! cut that left a longer sequence's pages behind ([`give_back_cut`]).

use std::sync::Arc;
use std::time::Instant;

use bloomery_levers::KvHost;
use cuda_core::CudaStream;
use model::placement::Plan;
use model::placement::elastic::GiveBackRule;

use crate::checkpoint::{Marked, prompt_marked};
use crate::host::served::{ResidencyParts, TierBody, prompt_pass};
use crate::host::shell::TierShell;
use crate::model::{ChainBody, HostServed};
use crate::{
    Elastic, ElasticBody, ElasticStats, FilledBytes, FreedBytes, GiveBackState, GivePhases, Gpu,
    GpuError, GpuModel, KvBackings, KvGiveback, KvRoomBody, RoomTensor, fit_rooms, free_for_card,
    give_back, give_back_at_reset,
};

/// What a body keeps for its rooms: the plan's floor in positions, the give-back, and the stream the
/// residency machine frees slots on, the step's.
pub struct RoomBook {
    pub floor: Option<usize>,
    pub giveback: GiveBackState,
    pub engine: Arc<CudaStream>,
}

impl RoomBook {
    /// The book of a load on `engine` planned at `floor`, giving nothing back at a reset.
    #[must_use]
    pub fn new(engine: Arc<CudaStream>, floor: Option<u64>) -> RoomBook {
        RoomBook {
            floor: floor.map(|f| f as usize),
            giveback: GiveBackState::default(),
            engine,
        }
    }
}

/// Where the stores' pages lie on the load `plan` made on its stage card `card`. A load with no
/// `machine` to free experts' bytes later keeps free what its card-only rooms may still back.
pub fn backings(gpu: &Gpu, plan: &Plan<'_>, card: usize, machine: bool) -> KvBackings {
    let of = KvBackings::of_plan(plan, card, gpu.opened_free());
    KvBackings {
        keep: of.keep.holding_growth(!machine && of.word != KvHost::Off),
        ..of
    }
}

/// The rooms of `m` fitted through the last of the `n` rows a prompt call's next segment feeds from its
/// position, with no pass open; nothing for rows past the context, which the segment's pass refuses.
pub fn fit_segment<B: ChainBody + TierRooms>(
    m: &mut GpuModel<B>,
    n: usize,
) -> Result<(), GpuError> {
    let at = m.pos() as usize;
    let (_, _, body) = m.body_parts(B::ROOMS)?;
    if at.saturating_add(n) > body.context() {
        return Ok(());
    }
    body.fit(at, n)
}

/// [`TierRooms::give_back_past`] ahead of a prompt call of `n` rows at `m`'s position, with no pass open.
pub fn give_back_cut<B: ChainBody + TierRooms>(
    m: &mut GpuModel<B>,
    n: usize,
) -> Result<(), GpuError> {
    let at = m.pos() as usize;
    let (gpu, _, body) = m.body_parts(B::ROOMS)?;
    body.give_back_past(gpu, (at, at.saturating_add(n)))
}

/// A session's prompt call: `feed` over the segments between the call's checkpoints ([`prompt_marked`]),
/// each segment one residency pass ([`prompt_pass`]), without which a load that streams its host experts
/// refuses the call. The rooms are fitted a segment at a time, ahead of its pass, so a call that ends too
/// deep for whole layers still streams them up to there; what a cut left of a longer sequence is given back
/// first.
///
/// # Errors
/// `feed`'s, and a checkpoint or a residency boundary that failed.
pub fn marked_call<B: ChainBody + TierRooms + Marked>(
    m: &mut GpuModel<B>,
    ids: &[u32],
    mut feed: impl FnMut(&mut GpuModel<B>, &[u32]) -> Result<u32, GpuError>,
) -> Result<u32, GpuError> {
    give_back_cut(m, ids.len())?;
    prompt_marked(m, ids, |m, seg| {
        fit_segment(m, seg.len())?;
        prompt_pass(m, |m| feed(m, seg))
    })
}

/// A body whose by-position stores are rooms beside a tier of experts ([module doc](self)).
pub trait TierRooms: TierBody + Sized {
    /// What the refusals name.
    const ROOMS: &'static str;

    /// The positions the stores hold.
    fn context(&self) -> usize;

    fn book(&self) -> &RoomBook;

    fn book_mut(&mut self) -> &mut RoomBook;

    fn shell(&self) -> &TierShell<Self::Experts>;

    fn shell_mut(&mut self) -> &mut TierShell<Self::Experts>;

    /// Every room, a layer's card-only ones ahead of those whose pages may lie on the host.
    fn each_room(&self, f: &mut dyn FnMut(&RoomTensor<u16>));

    /// [`TierRooms::each_room`], to write; the first refusal ends it.
    fn each_room_mut(
        &mut self,
        f: &mut dyn FnMut(&mut RoomTensor<u16>) -> Result<(), GpuError>,
    ) -> Result<(), GpuError>;

    /// The rooms fitted through `pos + rows` positions before a launch writes rows from `pos`. Never
    /// inside a capture.
    fn fit(&mut self, pos: usize, rows: usize) -> Result<(), GpuError> {
        fit_rooms(self, pos, rows)
    }

    /// The bytes the rooms back with memory of their own, on the card and on the host.
    fn room_mapped(&self) -> (usize, usize) {
        let mut sum = (0, 0);
        self.each_room(&mut |r| {
            let (card, host) = r.mapped();
            sum = (sum.0 + card, sum.1 + host);
        });
        sum
    }

    /// Every room's pages past what the sequence reached given back, its end; with the give-back on,
    /// those past the plan's floor whatever it reached.
    fn settle_rooms(&mut self) -> Result<(), GpuError> {
        let book = self.book();
        let within = match book.giveback.mode() {
            KvGiveback::Off => usize::MAX,
            KvGiveback::Reset => book.floor.unwrap_or(usize::MAX),
        };
        self.settle_within(within)
    }

    /// Every room's pages past the first `within` positions given back.
    fn settle_within(&mut self, within: usize) -> Result<(), GpuError> {
        let before = self.room_mapped().0;
        let t = Instant::now();
        self.each_room_mut(&mut |r| r.settle_within(within))?;
        let after = self.room_mapped().0;
        let phases = &mut self.book_mut().giveback.phases;
        phases.unmap = t.elapsed();
        phases.unmap_bytes = before.saturating_sub(after) as u64;
        Ok(())
    }

    /// Whether a reset restores the experts the sequence it ends demoted.
    fn kv_giveback(&self) -> KvGiveback {
        self.book().giveback.mode()
    }

    /// Set the give-back.
    ///
    /// # Errors
    /// By name, for [`KvGiveback::Reset`] on a load with no K/V floor or no residency machine.
    fn set_kv_giveback(&mut self, mode: KvGiveback) -> Result<(), GpuError> {
        if mode == KvGiveback::Reset {
            if self.book().floor.is_none() {
                return Err(GpuError::state(
                    Self::ROOMS,
                    "a load planned at a K/V floor for a give-back at a reset",
                ));
            }
            if ElasticBody::expert_quantum(self).is_none() {
                return Err(GpuError::state(
                    Self::ROOMS,
                    "a residency machine for a give-back at a reset (BLOOMERY_RESIDENCY off holds none)",
                ));
            }
        }
        self.book_mut().giveback.set_mode(mode);
        Ok(())
    }

    /// The give-back's counters over the load's life.
    fn kv_giveback_stats(&self) -> ElasticStats {
        self.book().giveback.stats()
    }

    /// Where the last reset's wall went.
    fn kv_giveback_phases(&self) -> GivePhases {
        self.book().giveback.phases
    }

    /// The first half of a reset: the tier settled, the rooms' pages given back, `clear` run between
    /// them and the phases' end.
    fn reset_rooms(
        &mut self,
        gpu: &Gpu,
        clear: impl FnOnce(&mut Self) -> Result<(), GpuError>,
    ) -> Result<(), GpuError> {
        let start = Instant::now();
        self.book_mut().giveback.phases = GivePhases::default();
        self.hybrid_mut().settle(gpu.stream())?;
        self.book_mut().giveback.phases.settle = start.elapsed();
        self.settle_rooms()?;
        clear(self)?;
        self.book_mut().giveback.phases.body = start.elapsed();
        Ok(())
    }

    /// What a reset gives back once the stores are empty: the experts the sequence demoted, in the card
    /// bytes the floor's own pages do not still need.
    fn give_back_rooms(&mut self, gpu: &Gpu, parked_keep: u64) -> Result<(), GpuError> {
        let start = Instant::now();
        let book = self.book();
        let done = match (book.giveback.mode(), book.floor) {
            (KvGiveback::Reset, Some(floor)) => {
                let own = self.unbacked_within(floor);
                give_back_at_reset(
                    self,
                    gpu,
                    own.saturating_add(parked_keep),
                    |b, d| b.book_mut().giveback.phases.card_read = d,
                    |b, moved| b.book_mut().giveback.extend(moved),
                )
            }
            _ => Ok(()),
        };
        self.book_mut().giveback.phases.body += start.elapsed();
        done
    }

    /// The device bytes the first `positions` positions' rows still ask of the card.
    fn unbacked_within(&self, positions: usize) -> u64 {
        let mut sum = 0;
        self.each_room(&mut |r| sum += r.unbacked_within(positions));
        sum
    }

    /// The device bytes the rooms back past the first `positions` positions' rows.
    fn backed_past(&self, positions: usize) -> u64 {
        let mut sum = 0;
        self.each_room(&mut |r| sum += r.backed_past(positions));
        sum
    }

    /// What a cut left of a longer sequence given back, ahead of a call whose rows run from `at` to
    /// `through`: the rooms' pages past them and the plan's floor, and the experts those took, as at a
    /// reset. Only with the give-back on, and only where the pages hold a slot of every layer the machine
    /// moves.
    fn give_back_past(&mut self, gpu: &Gpu, (at, through): (usize, usize)) -> Result<(), GpuError> {
        let book = self.book();
        let (KvGiveback::Reset, Some(floor), Some((layers, slot))) =
            (book.giveback.mode(), book.floor, self.expert_quantum())
        else {
            return Ok(());
        };
        let within = through.max(floor);
        if self.withdrawn_most() == 0 || self.backed_past(within) < layers.saturating_mul(slot) {
            return Ok(());
        }
        self.hybrid_mut().settle(gpu.stream())?;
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
        self.book_mut().giveback.extend(moved);
        done
    }

    /// Experts' bytes freed for an allocation of the card's that is no room.
    fn free_card(&mut self, site: &'static str, want: u64) -> Result<bool, GpuError> {
        free_for_card(self, site, want, |b, e| {
            let giveback = &mut b.book_mut().giveback;
            if giveback.mode() == KvGiveback::Reset {
                giveback.push(e);
            }
        })
    }
}

/// The refusal of a load with no residency machine.
fn no_machine<B: TierRooms>() -> GpuError {
    GpuError::state(
        B::ROOMS,
        "a residency machine to move experts' bytes for the stores",
    )
}

impl<B: TierRooms> KvRoomBody for B {
    const WHAT: &'static str = B::ROOMS;

    fn fit_each(&mut self, pos: usize, through: usize) -> Result<(), GpuError> {
        self.each_room_mut(&mut |r| {
            r.fit(through)?;
            r.own_from(pos)
        })
    }

    fn asks(&self, through: usize) -> usize {
        let mut sum = 0;
        self.each_room(&mut |r| sum += r.asks(through));
        sum
    }

    fn free_expert_bytes(&mut self, want: u64) -> Result<FreedBytes, GpuError> {
        // The slots the last long prompt borrowed hold their experts again before a page of them goes.
        self.residency_ready()?;
        let stream = Arc::clone(&self.book().engine);
        let ResidencyParts { glue, hybrid, .. } =
            self.residency_parts().ok_or_else(no_machine::<B>)?;
        let freed = glue.free_bytes(hybrid, &stream, want)?;
        Ok(FreedBytes {
            bytes: freed.bytes,
            slots: freed.k,
            layers: freed.layers.len(),
        })
    }

    fn gave_back(&mut self, asked: u64, freed: &FreedBytes) {
        let giveback = &mut self.book_mut().giveback;
        giveback.stats_mut().gave_back(freed.bytes);
        if giveback.mode() == KvGiveback::Reset {
            giveback.push(Elastic::GiveBack {
                site: "fit",
                asked,
                freed: *freed,
            });
        }
    }
}

impl<B: TierRooms> ElasticBody for B {
    fn fill_expert_bytes(&mut self, room: u64) -> Result<FilledBytes, GpuError> {
        let t = Instant::now();
        self.residency_ready()?;
        let ResidencyParts { glue, hybrid, .. } =
            self.residency_parts().ok_or_else(no_machine::<B>)?;
        let filled = glue.fill_bytes(hybrid, room)?;
        let last = hybrid.swap().map(|m| m.last_fill_phases());
        let phases = &mut self.book_mut().giveback.phases;
        phases.fill = t.elapsed();
        if let Some(last) = last {
            phases.fill_phases = last;
        }
        Ok(FilledBytes {
            bytes: filled.bytes,
            slots: filled.k,
            layers: filled.layers.len(),
        })
    }

    fn seed_filled(&mut self) -> Result<(), GpuError> {
        let stream = Arc::clone(&self.book().engine);
        let t = Instant::now();
        let report = HostServed::residency_reset(self, &stream)?.ok_or_else(no_machine::<B>)?;
        let last = self.hybrid().swap().map(|m| m.last_reset_phases());
        let giveback = &mut self.book_mut().giveback;
        giveback.phases.seed = t.elapsed();
        if let Some(last) = last {
            giveback.phases.seed_phases = last;
        }
        giveback.add_seeded(report.copies as u64);
        Ok(())
    }

    fn expert_quantum(&self) -> Option<(u64, u64)> {
        let shell = self.shell();
        shell.glue.quantum(&shell.hybrid)
    }

    fn withdrawn_slots(&self) -> usize {
        let shell = self.shell();
        shell.glue.withdrawn_slots(&shell.hybrid)
    }

    fn withdrawn_most(&self) -> usize {
        let shell = self.shell();
        shell.glue.withdrawn_most(&shell.hybrid)
    }

    fn blocked(&self) -> Option<String> {
        self.hybrid().is_poisoned().then(|| {
            "the host tier is poisoned (its refusal lifts after this reset): the restore waits for the \
             next one"
                .to_owned()
        })
    }

    fn elastic_stats(&mut self) -> &mut ElasticStats {
        self.book_mut().giveback.stats_mut()
    }

    fn take_moves(&mut self) -> Vec<Elastic> {
        self.book_mut().giveback.take_moves()
    }
}
