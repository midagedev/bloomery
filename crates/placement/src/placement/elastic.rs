//! The elastic expert tenant's arithmetic, pure: the bytes a fill may take of
//! the card's free ones, and whether a fill may run at this boundary. The residency machine (`bloomery_gpu::host::swap`) gives
//! slots back when a later allocation does not fit and fills them again when
//! the card has room, and counts the slots that fit in the bytes this module
//! offers. Nothing here touches a device.
//!
//! A quantum is one slot on every layer the machine holds stacks of: the
//! smallest give-back, and the unit a fill is counted in. A fill never takes
//! the last [`FILL_KEEP_QUANTA`] quanta above the margin, so a request's page
//! growth within them never evicts what was just filled, and a fill waits
//! [`FILL_HOLD`] quiet boundaries (a sequence's end) after a give-back before it runs, so a card that
//! oscillates between the two settles instead of thrashing. A K/V fit that
//! would leave the card under its margin takes the bytes off the experts
//! first ([`yield_first`]): what the fill holds, and where the planes would
//! lie on the host otherwise, planned experts down to [`planes_slots`].
//!
//! A *reset give-back* ([`GiveBackRule`]) is the same fill at the one boundary where a long
//! request's K/V ends: the experts a request past the K/V floor demoted for its pages come
//! back when the sequence is dropped, to the plan the floor made, not past it. It is held for
//! nothing ([`GiveBackRule::RESET`], a hold of 0 boundaries: the demotion it undoes was made
//! by the sequence that just ended) and keeps only the floor's own unbacked pages free, since
//! the plan already counted them.
//!
//! Experts that made room for the planes ([`planes_slots`]) lent it ([`LentRoom`]): the room stays the
//! K/V's over the sequences that follow, and goes back once they have run [`LENT_STEPS`] steps
//! without it.

use super::{ModelTensors, PlacementError, Plan, Role, per_expert};

/// Quanta of free bytes above the margin a fill leaves untouched.
pub const FILL_KEEP_QUANTA: u64 = 2;

/// Slots a layer [`grows`] leaves of those the machine may give up. A release gives back whole pages, so
/// the stacks of a layer keep up to a page each past the slots they lost, and a fit's last page passes its
/// last row: both together are less than one slot a layer on every model with experts of some megabytes.
pub const GROWTH_KEEP_SLOTS: u64 = 1;

/// The share of a layer's experts the card keeps from K/V planes that can lie on the host: one in this
/// many ([`planes_slots`]). [derived] A page of planes on the host costs every row its picks over the
/// link, and an expert off the card costs the rows that route to it, which are the more the fewer the card
/// holds: on Qwen3.8-Flash-Next a GB of planes is worth 0.45 ms a round at the least, a GB of experts 0.12
/// with 290 of 512 a layer on the card and 0.24 with 185, so the two meet near 64.
pub const PLANES_KEEP: usize = 8;

/// The slots a layer with `live` experts on the card, `pinned` of them never a victim, gives to K/V planes
/// that would lie on the host otherwise: all past one in [`PLANES_KEEP`] of the layer's `n_expert`, and
/// past the machine's own floor of one live expert beside the pinned ones.
#[must_use]
pub fn planes_slots(live: usize, pinned: usize, n_expert: usize) -> usize {
    live.saturating_sub(n_expert.div_ceil(PLANES_KEEP).max(pinned + 1))
}

/// Quiet boundaries (a sequence's end) after a give-back before a fill may run.
pub const FILL_HOLD: u64 = 16;

/// Quiet boundaries between two looks at the card for a fill: a settle at
/// boundary `b` is followed by the next look at `b + FILL_HOLD` at the
/// earliest, so a request-by-request server reads the card once per hold and
/// not at every request's end.
pub const FILL_LOOK: u64 = FILL_HOLD;

/// The tenant's moves since the load, and the boundary clock its hold counts
/// in: a *quiet boundary* is a sequence's end (the seat ticks it,
/// [`ElasticStats::tick`]), where the K/V rooms have given their pages past
/// the floor back and no allocation is in flight. Every give-back, whoever
/// ran it (a settle, a retried allocation, a K/V fit), stamps the clock
/// through [`ElasticStats::gave_back`], so the fill's hold has one owner.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ElasticStats {
    pub give_backs: u64,
    pub give_back_bytes: u64,
    pub fills: u64,
    pub fill_bytes: u64,
    /// Quiet boundaries a give-back was due and nothing was restored: the room held no slot,
    /// or the machine refused (the record line names which).
    pub held: u64,
    /// Quiet boundaries since the load.
    pub boundary: u64,
    /// The boundary the last give-back ran at, for the fill's hold.
    pub last_give_back: Option<u64>,
    /// The boundary the card was last read for a settle at.
    pub last_settle: Option<u64>,
}

impl ElasticStats {
    /// A quiet boundary passed; the new boundary.
    pub fn tick(&mut self) -> u64 {
        self.boundary = self.boundary.saturating_add(1);
        self.boundary
    }

    /// A give-back of `bytes` ran now.
    pub fn gave_back(&mut self, bytes: u64) {
        self.give_backs += 1;
        self.give_back_bytes = self.give_back_bytes.saturating_add(bytes);
        self.last_give_back = Some(self.boundary);
    }

    /// A fill that backed `bytes` ran now.
    pub fn filled(&mut self, bytes: u64) {
        self.fills += 1;
        self.fill_bytes = self.fill_bytes.saturating_add(bytes);
    }

    /// A give-back was due now and restored nothing.
    pub fn held(&mut self) {
        self.held += 1;
    }

    /// The card was read for a settle now.
    pub fn settled(&mut self) {
        self.last_settle = Some(self.boundary);
    }

    /// Whether a quiet boundary should read the card for a fill: a layer has
    /// a `withdrawn` slot to fill, the hold after the last give-back is over
    /// ([`fill_allowed`]) and the card was not read within [`FILL_LOOK`]
    /// boundaries. False costs nothing: no stream sync, no card read.
    #[must_use]
    pub fn fill_due(&self, withdrawn: usize) -> bool {
        withdrawn > 0
            && fill_allowed(self.boundary, self.last_give_back)
            && self
                .last_settle
                .is_none_or(|at| self.boundary.saturating_sub(at) >= FILL_LOOK)
    }
}

/// The place bound the card kernels read for a layer whose stacks hold
/// `slots` slots and whose map has `live` experts on the card: the stacks'
/// slots, not the live count. The live count moves with a give-back, a fill
/// and every promotion into a spare slot, while a captured step holds the
/// bound as a launch argument and a route table is sized by it; the slots
/// are fixed at the load, every place the map can name is below them, and a
/// slot no expert holds is named by no place. `None` when the stacks hold
/// fewer slots than the live experts (a load the leg refuses by name).
#[must_use]
pub fn reach(live: usize, slots: usize) -> Option<usize> {
    (slots >= live).then_some(slots)
}

/// The experts a layer's seed list ranks past its live experts, so the rule's card set bound can
/// grow with a fill (`SwapRule::give` refuses a bound past the experts the seed ranks): every
/// expert of the layer's `n_expert` that is neither one of the `live` experts the seed names nor
/// on a tier card (`tier`), in id order. A fill's slots take them after the seed's own, so the
/// first request sees a filled card, and the residency's heat reorders them from there. Empty
/// when nothing is reserved past the live experts, so a load that reserves nothing keeps its
/// seed list as it is.
#[must_use]
pub fn seed_tail(n_expert: usize, live: &[u32], tier: &[u32], reserved: usize) -> Vec<u32> {
    if reserved == 0 {
        return Vec::new();
    }
    let mut named = vec![false; n_expert];
    for &id in live.iter().chain(tier) {
        if let Some(n) = named.get_mut(id as usize) {
            *n = true;
        }
    }
    (0..n_expert as u32)
        .filter(|&id| !named[id as usize])
        .collect()
}

/// One slot on each of `layers` layers: `layers × slot_bytes`, saturating.
#[must_use]
pub fn quantum(layers: u64, slot_bytes: u64) -> u64 {
    layers.saturating_mul(slot_bytes)
}

/// The bytes a fill may take now: every byte of `free` past the margin and a
/// keep of [`FILL_KEEP_QUANTA`] quanta; 0 when nothing is past them, or when a
/// quantum is 0 (no layer or no stack bytes: there is nothing to fill). Bytes,
/// not slots: a slot is backed in whole pages, so what it takes depends on
/// where each layer's stacks end inside a page and can pass a quantum. The
/// machine that holds the pages counts the slots, and a room cut down to whole
/// quanta can hide from it a slot the card has the room for.
#[must_use]
pub fn fill_room(free: u64, margin: u64, layers: u64, slot_bytes: u64) -> u64 {
    let q = quantum(layers, slot_bytes);
    if q == 0 {
        return 0;
    }
    let keep = margin.saturating_add(FILL_KEEP_QUANTA.saturating_mul(q));
    free.saturating_sub(keep)
}

/// The bytes a K/V fit takes off the experts before it backs its pages: 0
/// while the `asks` bytes of new pages leave the card `margin` of its `free`
/// bytes, else the shortfall below the margin plus a `page`, at most the
/// `gives` bytes the experts give up for it. Those are what the fill holds
/// above the plan, which took the room the K/V would otherwise grow into, and
/// where the planes would lie on the host otherwise also planned experts'
/// ([`planes_slots`]). Past `gives` the fit spills or refuses as its room does.
/// A card already under its margin counts that deficit in the shortfall; a
/// fit that asks no page takes nothing.
#[must_use]
pub fn yield_first(asks: u64, free: u64, margin: u64, page: u64, gives: u64) -> u64 {
    if asks == 0 || gives == 0 {
        return 0;
    }
    let need = asks.saturating_add(margin);
    if free >= need {
        return 0;
    }
    (need - free).saturating_add(page).min(gives)
}

/// Whether a fill may run at boundary `boundary`: no give-back yet, or the
/// last one ([`Some`]`(at)`) at least [`FILL_HOLD`] boundaries ago.
#[must_use]
pub fn fill_allowed(boundary: u64, last_give_back: Option<u64>) -> bool {
    fill_allowed_after(boundary, last_give_back, FILL_HOLD)
}

/// [`fill_allowed`] with the hold a caller names: no give-back yet, or the last one at least
/// `hold` boundaries ago (a hold of 0 never waits).
#[must_use]
pub fn fill_allowed_after(boundary: u64, last_give_back: Option<u64>, hold: u64) -> bool {
    last_give_back.is_none_or(|at| boundary.saturating_sub(at) >= hold)
}

/// When and how much a reset gives back of what the sequence it ends demoted: the one rule
/// every family that restores at a reset reads, with the hold as its argument (the constant
/// [`FILL_HOLD`] is the quiet-boundary fill's, tuned for a card that oscillates between a
/// fill and a K/V fit; a reset's give-back undoes the demotion of the sequence that just
/// ended, so a hold of [`GiveBackRule::RESET`] waits for none).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GiveBackRule {
    /// Quiet boundaries after a give-back before this rule restores.
    pub hold: u64,
    /// The device bytes a restore backs at most.
    pub most: u64,
}

impl GiveBackRule {
    /// The reset's rule: a sequence's end restores at once.
    ///
    /// PIN(2026-12-07): a hold of 0 boundaries. Derivation: the demotion a reset restores was
    /// made by the sequence that just ended, so there is no oscillation for a hold to damp
    /// (the quiet-boundary fill's [`FILL_HOLD`] of 16 exists for a card that gives and fills
    /// every few requests); a hold of `h` leaves the next `h` resets restoring nothing, and the
    /// short requests after a long one run on the demoted pool for `h` requests. Evidence: the
    /// R3 gate's mutant that put [`FILL_HOLD`] in the rule's place restored nothing at the first
    /// reset, and the short request after it read rel 4.971e-1 from a fresh load's row (commit
    /// d6eec79a5's message).
    ///
    /// On the reset path a hold of 1 acts the same: the body ticks the boundary clock just before
    /// it asks [`GiveBackRule::due`], and every give-back that stamped `last_give_back` (a K/V
    /// fit) ran at an earlier boundary, so the gap is 1 or more there. The rule itself waits for
    /// none, which `due` at a gap of 0 shows.
    pub const RESET: GiveBackRule = GiveBackRule {
        hold: 0,
        most: u64::MAX,
    };

    /// The rule of a room that was lent: at once, and no more than the `bytes` still out, so that
    /// what the machine gave up for another reason stays the card's.
    #[must_use]
    pub const fn lent(bytes: u64) -> GiveBackRule {
        GiveBackRule {
            hold: 0,
            most: bytes,
        }
    }

    /// Whether the boundary `stats` stands at restores: a layer has a `withdrawn` slot and the
    /// hold after the last give-back is over. False costs nothing: no stream sync, no card
    /// read.
    #[must_use]
    pub fn due(self, stats: &ElasticStats, withdrawn: usize) -> bool {
        withdrawn > 0 && fill_allowed_after(stats.boundary, stats.last_give_back, self.hold)
    }

    /// The device bytes a restore may back: the card's `free` bytes less `keep`, what the
    /// plan counted as still to come (the K/V floor's pages not yet backed). Not a quantum
    /// more: the restore returns the card to the plan, whose headroom the plan itself
    /// reserved, so the extra quanta [`FILL_KEEP_QUANTA`] holds above a margin for a fill
    /// past the plan are not asked of it. 0 when `free` does not pass `keep`.
    #[must_use]
    pub fn room(self, free: u64, keep: u64) -> u64 {
        free.saturating_sub(keep).min(self.most)
    }
}

/// The steps a load runs without the room its experts lent the K/V planes before the room goes
/// back: what giving it back costs against what a step gains by it. [derived] A 2 MiB page the
/// reset took from the planes is backed for the experts in some 0.12 ms and filled in 0.13
/// (Qwen3.8-Flash-Next on a 5090), and its experts are worth 0.24 us a step there: some 1,050 steps,
/// whatever the count of pages, since both sides grow with it. Given back at that point, a room
/// that is asked for again right after has cost the load at most twice what the best choice would.
pub const LENT_STEPS: u64 = 1_024;

/// The card room the experts lent the K/V planes and has not come back, and the steps the load has
/// run since a sequence last needed it. Pure: the body says what it lends, runs and ends.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LentRoom {
    bytes: u64,
    /// Steps run since a sequence last ended.
    ran: u64,
    /// Steps of the sequences that have done without the room since one needed it.
    without: u64,
    /// The most positions one of those reached.
    reach: u64,
}

impl LentRoom {
    /// The bytes out.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// The steps the load has done without them.
    #[must_use]
    pub fn without(&self) -> u64 {
        self.without
    }

    /// The experts lent `bytes` more: the room is needed now.
    pub fn took(&mut self, bytes: u64) {
        self.bytes = self.bytes.saturating_add(bytes);
        self.start_over();
    }

    /// A step ran.
    pub fn ran(&mut self) {
        self.ran = self.ran.saturating_add(1);
    }

    /// A sequence of `reach` positions ends with `spare` card bytes no row lies on, free ones past
    /// the margin and pages past its rows alike. Where they cover the room that is out, the
    /// sequence ran without it. The answer is the positions the K/V keeps its pages of when the
    /// room goes back now, `None` while it stays: fewer than [`LENT_STEPS`] steps without it.
    pub fn ended(&mut self, reach: u64, spare: u64) -> Option<u64> {
        if self.bytes == 0 || spare < self.bytes {
            self.start_over();
            return None;
        }
        self.without = self.without.saturating_add(std::mem::take(&mut self.ran));
        self.reach = self.reach.max(reach);
        (self.without >= LENT_STEPS).then_some(self.reach)
    }

    /// `bytes` of the room went back. What is still out waits its time again.
    pub fn back(&mut self, bytes: u64) {
        self.bytes = self.bytes.saturating_sub(bytes);
        self.start_over();
    }

    fn start_over(&mut self) {
        (self.ran, self.without, self.reach) = (0, 0, 0);
    }
}

/// The most card bytes a fill could ever take back from a plan's card: the
/// terms the plan assumed rather than summed from the file (its context,
/// scratch and reserve bytes) and the headroom it left past the margin. The
/// dense, expert, rounding, K/V, stage-row and prompt-pass bytes are exact
/// sums and never come back.
#[must_use]
pub fn reclaimable(totals: &super::CardTotals, margin: u64) -> u64 {
    let past_margin = totals
        .headroom_bytes
        .saturating_sub(i128::from(margin))
        .max(0);
    totals
        .context_bytes
        .saturating_add(totals.scratch_bytes)
        .saturating_add(totals.reserve_bytes)
        .saturating_add(u64::try_from(past_margin).unwrap_or(u64::MAX))
}

/// The bytes of one card slot of layer `layer`, an expert of every routed stack it has; `None` for a layer
/// with no routed experts.
///
/// # Errors
/// A stack whose bytes its experts do not divide.
pub fn slot_bytes(model: &ModelTensors, layer: usize) -> Result<Option<u64>, PlacementError> {
    let stacks =
        (model.tensors.iter()).filter(|t| t.role == Role::RoutedExperts && t.layer == Some(layer));
    let mut per = None;
    for t in stacks {
        let one = per_expert(t, model.experts_of(t))?.1;
        per = Some(per.unwrap_or(0u64).saturating_add(one));
    }
    Ok(per)
}

/// The card bytes the residency machine of `word` gives up of `plan`'s stage card `card`, less
/// [`GROWTH_KEEP_SLOTS`], by the machine's own rule (`bloomery_gpu::host::swap`): one count of slots off
/// every layer that holds any, so the layer with the fewest bounds them all, by what it holds past the
/// word's spares, its pinned experts and one that moves. 0 for a word that runs no machine.
///
/// # Errors
/// As [`slot_bytes`].
pub fn gives_up(plan: &Plan<'_>, card: usize, word: &str) -> Result<u64, PlacementError> {
    let Some(kept) = bloomery_levers::residency_word_least_fewest(word) else {
        return Ok(0);
    };
    let layers = plan.machine.cards.get(card).map(|c| c.layers.clone());
    let held = |l: usize| plan.n_l.get(l).copied().filter(|&n| n > 0);
    let (mut fewest, mut quantum) = (u64::MAX, 0u64);
    for (l, n) in layers
        .into_iter()
        .flatten()
        .filter_map(|l| Some((l, held(l)?)))
    {
        fewest = fewest.min(n);
        quantum = quantum.saturating_add(slot_bytes(plan.model, l)?.unwrap_or(0));
    }
    let slots = fewest.saturating_sub(kept + GROWTH_KEEP_SLOTS);
    Ok(if quantum == 0 {
        0
    } else {
        slots.saturating_mul(quantum)
    })
}

/// Whether the rooms of a load of `plan` reach its context on card `card`, `past` the bytes they take past
/// the plan's floor: the card holds them in the bytes the plan leaves over its margin and those the machine
/// of the residency `word` gives up ([`gives_up`]). A plan with no floor laid them out already.
///
/// # Errors
/// [`PlacementError::CardGrowth`] where it does not, and as [`slot_bytes`].
pub fn grows(plan: &Plan<'_>, card: usize, past: u64, word: &str) -> Result<(), PlacementError> {
    let Some(floor) = plan.kv_floor.filter(|&f| f < plan.ctx_max) else {
        return Ok(());
    };
    let Some((on, totals)) = plan.machine.cards.get(card).zip(plan.cards.get(card)) else {
        return Ok(());
    };
    let left = totals.headroom_bytes - i128::from(on.margin_bytes);
    let free = u64::try_from(left.max(0)).unwrap_or(u64::MAX);
    let room = free.saturating_add(gives_up(plan, card, word)?);
    if past <= room {
        return Ok(());
    }
    Err(PlacementError::CardGrowth {
        card: on.name.clone(),
        floor,
        ctx: plan.ctx_max,
        need: past,
        room,
        free,
    })
}

/// The slots a layer's card stacks reserve on an elastic load: the plan's
/// `live` experts and the slots `reclaimable` bytes fill at one `quantum`
/// each, at most the model's `n_expert`; `live` when the quantum is 0.
#[must_use]
pub fn capacity(live: u64, reclaimable: u64, quantum: u64, n_expert: u64) -> u64 {
    let extra = reclaimable.checked_div(quantum).unwrap_or(0);
    live.saturating_add(extra).min(n_expert)
}

/// The rows of an expert stack reserved for `slots` experts, each expert
/// holding `rows_per_expert` rows (`dims[1]` of the stack tensor): a slot is
/// that many rows, and an upload counts rows. `None` when the product passes
/// `usize`.
#[must_use]
pub fn stack_rows(slots: usize, rows_per_expert: usize) -> Option<usize> {
    slots.checked_mul(rows_per_expert)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A capacity is counted in slots and an upload in rows: 117 slots of a
    /// 2560-row expert are 299 520 rows, which hold the 240 640 rows of 94
    /// live experts; read as rows, 117 is below them.
    ///
    /// FAIL-first: a `stack_rows` that returns `slots` goes red on the first
    /// assertion, and the second shows the unit slip the load refused by.
    #[test]
    fn a_capacity_in_slots_is_rows_per_expert_times_slots() {
        let (per, live, slots) = (2560, 94, 117);
        assert_eq!(stack_rows(slots, per), Some(299_520));
        assert!(stack_rows(slots, per).unwrap() >= live * per);
        assert!(slots < live * per);
        assert_eq!(stack_rows(usize::MAX, 2), None);
    }

    /// The fill keeps the margin and two quanta: with 10 quanta of free bytes
    /// above a margin, it may take 8, never 9.
    ///
    /// FAIL-first: a `fill_room` that forgets `FILL_KEEP_QUANTA` returns 10 quanta and the
    /// first assertion goes red; one that forgets the margin returns 3,200 on the second.
    #[test]
    fn a_fill_keeps_the_margin_and_two_quanta() {
        let (layers, slot) = (4, 100);
        let q = quantum(layers, slot);
        assert_eq!(q, 400);
        assert_eq!(fill_room(1_000 + 10 * q, 1_000, layers, slot), 8 * q);
        assert_eq!(fill_room(10 * q, 1_000, layers, slot), 2_200);
        assert_eq!(fill_room(1_000 + 2 * q + 1, 1_000, layers, slot), 1);
        assert_eq!(fill_room(1_000 + 2 * q, 1_000, layers, slot), 0);
        assert_eq!(fill_room(900, 1_000, layers, slot), 0);
    }

    /// The room a fill is offered is all of it, not the whole quanta in it: a card whose free
    /// bytes leave 241,565,696 past the margin and the keep holds the 207,618,048 bytes of
    /// pages one more slot takes on 48 layers that end where a plan of 5,091 experts ends
    /// them, more than the 191,692,800 of the one quantum in that room.
    ///
    /// FAIL-first (`.mutants/servered-room-in-quanta.patch`): a room cut down to whole quanta
    /// is 191,692,800 and holds no slot.
    #[test]
    fn a_fills_room_is_not_cut_down_to_whole_quanta() {
        let (layers, slot) = (48, 3_993_600);
        let room = fill_room(1_698_693_120, 1 << 30, layers, slot);
        assert_eq!((quantum(layers, slot), room), (191_692_800, 241_565_696));
        assert!(room >= 207_618_048);
    }

    /// A zero quantum fills nothing, and a quantum past 64 bits leaves no room.
    #[test]
    fn a_zero_quantum_and_one_past_64_bits_fill_nothing() {
        assert_eq!(fill_room(u64::MAX, 0, 0, 100), 0);
        assert_eq!(fill_room(u64::MAX, 0, 4, 0), 0);
        assert_eq!(fill_room(u64::MAX, 0, 1 << 40, 1 << 40), 0);
    }

    /// The reclaimable bytes are the assumed terms and the headroom past the
    /// margin, never a negative headroom; the capacity adds their quanta to the
    /// live count and stops at the model's experts.
    ///
    /// FAIL-first: a `reclaimable` that adds the whole headroom returns 1_300 on
    /// the first case; a `capacity` that forgets the cap returns 12 on the last.
    #[test]
    fn the_capacity_adds_the_reclaimable_quanta_to_the_live_count() {
        let totals = |headroom: i128| super::super::CardTotals {
            dense_bytes: 0,
            expert_bytes: 0,
            rounding_bytes: 0,
            experts: 0,
            kv_bytes: 0,
            stage_rows_bytes: 0,
            scratch_bytes: 100,
            context_bytes: 200,
            reserve_bytes: 300,
            prompt_bytes: 0,
            ring_bytes: 0,
            ring_half: 0,
            graph_bytes: 0,
            headroom_bytes: headroom,
        };
        assert_eq!(reclaimable(&totals(700), 400), 900);
        assert_eq!(reclaimable(&totals(300), 400), 600);
        assert_eq!(reclaimable(&totals(-50), 400), 600);
        assert_eq!(capacity(4, 900, 400, 16), 6);
        assert_eq!(capacity(4, 900, 0, 16), 4);
        assert_eq!(capacity(10, 900, 400, 11), 11);
    }

    /// Fill first, on the fixture serve gate's elastic refill [the log's numbers; the take-back
    /// derived]: the settle left 1,122,893,824 B free over a 1 GiB margin with 230,686,720 B
    /// filled (17 slots on 4 layers), and the long prompt asked 117,440,512 B of new pages. It
    /// takes back the 68,288,512 B it falls under the margin plus a 2 MiB page; a fit within the
    /// 49,152,000 B of slack takes nothing; a fit past everything the fill holds takes the fill
    /// and no more; a card under its margin counts the deficit; a fit asking no page takes
    /// nothing whatever the card reads.
    ///
    /// FAIL-first: a `yield_first` that drops the margin term (`asks > free`) returns 0 on the
    /// first assertion; one that drops the `held` cap returns 2,100,428,800 B on the fourth,
    /// which only demoting planned experts could make.
    #[test]
    fn a_kv_fit_takes_back_the_fill_past_the_margin_and_never_more() {
        const MIB: u64 = 1 << 20;
        let (free, margin, page, held) = (1_122_893_824, 1 << 30, 2 * MIB, 230_686_720);
        assert_eq!(
            yield_first(117_440_512, free, margin, page, held),
            70_385_664
        );
        assert_eq!(yield_first(49_152_000, free, margin, page, held), 0);
        assert_eq!(
            yield_first(49_152_000 + 1, free, margin, page, held),
            1 + page
        );
        assert_eq!(yield_first(2 << 30, free, margin, page, held), held);
        assert_eq!(
            yield_first(page, margin - 10, margin, page, held),
            page + 10 + page
        );
        assert_eq!(yield_first(0, margin - 10, margin, page, held), 0);
        assert_eq!(yield_first(117_440_512, free, margin, page, 0), 0);
    }

    /// The room the experts lent stays the planes' over the sequences that need it and for
    /// [`LENT_STEPS`] steps past the last one, then goes back at a sequence's end with the pages
    /// those sequences used kept; a sequence that needs it, or a new ask, starts the count over.
    ///
    /// FAIL-first: an `ended` that answers at once gives `Some(8192)` where the first short sequence
    /// ends; one that leaves the count over a sequence that needs the room answers in the third
    /// block; one that answers for a room that is not out answers last.
    #[test]
    fn a_lent_room_goes_back_once_the_kv_has_done_without_it() {
        let run = |l: &mut LentRoom, steps: u64| (0..steps).for_each(|_| l.ran());
        let mut l = LentRoom::default();
        run(&mut l, 2 * LENT_STEPS);
        l.took(100);
        run(&mut l, 2 * LENT_STEPS);
        assert_eq!(l.ended(128_000, 99), None, "the rows lie on the room");
        run(&mut l, 1_000);
        assert_eq!(l.ended(8_192, 100), None, "a short one does not pay for it");
        run(&mut l, LENT_STEPS - 1_001);
        assert_eq!((l.ended(12_000, 100), l.without()), (None, LENT_STEPS - 1));
        let one_more = |mut l: LentRoom, reach, spare| {
            run(&mut l, 1);
            l.ended(reach, spare)
        };
        assert_eq!(
            one_more(l, 9_000, 100),
            Some(12_000),
            "the most one reached"
        );

        let mut needed = l;
        assert_eq!(needed.ended(128_000, 0), None);
        assert_eq!(one_more(needed, 9_000, 100), None, "over again");
        let mut more = l;
        more.took(50);
        assert_eq!((one_more(more, 9_000, 150), more.bytes()), (None, 150));

        l.back(60);
        assert_eq!((l.bytes(), l.without()), (40, 0), "a part went back");
        l.back(60);
        run(&mut l, 2 * LENT_STEPS);
        assert_eq!((l.ended(9_000, 1 << 40), l.bytes()), (None, 0), "none out");
    }

    /// A restore of a lent room backs what is out and no more; a reset's has no such bound.
    ///
    /// FAIL-first: a `room` that leaves out `most` answers 700 on the first assertion.
    #[test]
    fn a_lent_rooms_restore_is_bounded_by_what_is_out() {
        assert_eq!(GiveBackRule::lent(300).room(1_000, 300), 300);
        assert_eq!(GiveBackRule::lent(900).room(1_000, 300), 700);
        assert_eq!(GiveBackRule::RESET.room(1_000, 300), 700);
    }

    /// The card keeps one in eight of a layer's experts from the planes, or the pinned ones and one
    /// more where those are more, and a layer at or under that gives nothing.
    ///
    /// FAIL-first: a `planes_slots` of `live - pinned - 1` alone gives 293 on the first assertion.
    #[test]
    fn the_planes_leave_a_layer_an_eighth_of_its_experts() {
        assert_eq!(planes_slots(294, 0, 512), 230);
        assert_eq!(planes_slots(294, 99, 512), 194);
        assert_eq!(planes_slots(65, 0, 512), 1);
        assert_eq!(planes_slots(64, 0, 512), 0);
        assert_eq!(planes_slots(40, 0, 512), 0);
        assert_eq!(planes_slots(9, 0, 60), 1, "the share rounds up");
    }

    /// Qwen3.8-Flash-Next's planes at 8,423 positions on a 32 GB card [the log's numbers; the ask
    /// derived]: 1,253,113,856 B free past the first step and 201,326,592 B of new pages fall
    /// 21,954,560 B under a margin of 1 GiB, so the fit asks that and a page, which one slot off each
    /// of 48 layers covers; with no expert to give it asks nothing and its room spills.
    ///
    /// FAIL-first: a `yield_first` that asks for the planes' whole bytes asks 203,423,744.
    #[test]
    fn a_fit_of_planes_asks_the_experts_for_its_shortfall_alone() {
        let (asks, free, page) = (201_326_592, 1_253_113_856, 2 << 20);
        let slot = 1_746_002;
        let gives = |live| (planes_slots(live, 0, 512) * 48) as u64 * slot;
        let ask = yield_first(asks, free, 1 << 30, page, gives(293));
        assert_eq!(ask, 21_954_560 + page);
        assert!(ask <= 48 * slot, "one slot a layer");
        assert_eq!(yield_first(asks, free, 1 << 30, page, gives(64)), 0);
    }

    /// A fill waits `FILL_HOLD` boundaries after a give-back.
    ///
    /// FAIL-first: a `fill_allowed` that reads `>` for `>=` goes red on the boundary case.
    #[test]
    fn a_fill_waits_after_a_give_back() {
        assert!(fill_allowed(0, None));
        assert!(!fill_allowed(10, Some(10)));
        assert!(!fill_allowed(10 + FILL_HOLD - 1, Some(10)));
        assert!(fill_allowed(10 + FILL_HOLD, Some(10)));
    }

    /// A reset's give-back is held for the hold its rule names: a hold of 0 restores at the
    /// boundary the demotion was made at, the quiet fill's `FILL_HOLD` waits 16 resets for it.
    ///
    /// FAIL-first: a rule that reads the constant `FILL_HOLD` for its own `hold` (the
    /// hold not taken as an argument) is false on the first assertion.
    #[test]
    fn a_reset_give_back_is_not_held_by_the_fill_hold() {
        let mut stats = ElasticStats::default();
        stats.tick();
        stats.gave_back(1 << 30);
        assert_eq!(stats.last_give_back, Some(1));
        stats.tick();
        assert!(
            GiveBackRule::RESET.due(&stats, 2),
            "the reset restores at once"
        );
        assert!(!fill_allowed(stats.boundary, stats.last_give_back));
        let held = GiveBackRule {
            hold: FILL_HOLD,
            ..GiveBackRule::RESET
        };
        assert!(!held.due(&stats, 2), "a hold of FILL_HOLD waits");
        for _ in 0..FILL_HOLD - 2 {
            stats.tick();
        }
        assert!(!held.due(&stats, 2));
        stats.tick();
        assert!(held.due(&stats, 2));
        assert_eq!(stats.boundary - stats.last_give_back.unwrap(), FILL_HOLD);
        assert!(fill_allowed_after(5, Some(5), 0));
        assert!(!fill_allowed_after(5, Some(5), 1));
    }

    /// The tallies count what they say: each `held` is one boundary a give-back was due and
    /// restored nothing, and the rule that waits for none restores at the very boundary of the
    /// last give-back (`due` at a gap of 0), which only a hold of 0 does.
    ///
    /// FAIL-first: a `held` that adds 0 reads 0 on the first assertion; a `RESET` of hold 1 is
    /// false on the second.
    #[test]
    fn the_held_count_counts_and_a_reset_waits_for_no_boundary() {
        let mut s = ElasticStats::default();
        s.held();
        s.held();
        assert_eq!(s.held, 2);
        s.tick();
        s.gave_back(1);
        assert_eq!(s.boundary, s.last_give_back.unwrap());
        assert!(GiveBackRule::RESET.due(&s, 1), "a gap of 0 boundaries");
        let one = GiveBackRule {
            hold: 1,
            ..GiveBackRule::RESET
        };
        assert!(!one.due(&s, 1));
    }

    /// Nothing withdrawn is nothing due, whatever the hold; the restore's room is the free
    /// bytes past what the floor's pages keep, never negative.
    ///
    /// FAIL-first: a `due` that drops the withdrawn test is true on the first assertion; a
    /// `room` that keeps two quanta more (the fill's extra) reads 600 on the third.
    #[test]
    fn a_reset_give_back_needs_a_withdrawn_slot_and_asks_the_free_bytes_past_the_keep() {
        let mut stats = ElasticStats::default();
        stats.tick();
        assert!(!GiveBackRule::RESET.due(&stats, 0));
        assert!(GiveBackRule::RESET.due(&stats, 1));
        assert_eq!(GiveBackRule::RESET.room(1_000, 400), 600);
        assert_eq!(GiveBackRule::RESET.room(400, 1_000), 0);
        assert_eq!(GiveBackRule::RESET.room(400, 400), 0);
    }

    /// The place bound is the stacks' slots whatever the live count does: after
    /// a fill and the promotions into the filled slots (live 94 → 117 of 117
    /// slots) every place a map can name is below it, and after a give-back
    /// (live 94 → 70) it does not move, so a captured step's argument and a
    /// route table sized by it stay right. Stacks with fewer slots than live
    /// experts have no bound.
    ///
    /// FAIL-first: a `reach` that returns the live count reds the first loop
    /// at live 70 (it reads 70, not 117).
    #[test]
    fn the_place_bound_is_the_slots_and_covers_every_filled_place() {
        let slots = 117;
        for live in [70, 94, 100, 117] {
            assert_eq!(reach(live, slots), Some(slots), "live {live}");
        }
        let live = 94;
        for filled in 0..=(slots - live) {
            let highest = live + filled - 1;
            assert!(highest < reach(live, slots).unwrap(), "{filled} filled");
        }
        assert_eq!(reach(118, 117), None);
        assert_eq!(reach(0, 0), Some(0));
    }

    /// The seed list past the live experts names the experts a fill's slots take: none when
    /// nothing is reserved, else every expert neither live nor on a tier card, in id order.
    ///
    /// FAIL-first: a `seed_tail` that forgets the tier experts lists 3 and the rule refuses
    /// it (an away expert in the seed); one that returns nothing leaves the rule unable to
    /// fill past its spares, which the runtime's seed test shows.
    #[test]
    fn the_seed_tail_is_every_expert_neither_live_nor_on_a_tier_card() {
        assert_eq!(seed_tail(8, &[5, 0, 2], &[3], 4), [1, 4, 6, 7]);
        assert!(seed_tail(8, &[5, 0, 2], &[3], 0).is_empty());
        assert_eq!(seed_tail(3, &[0, 1, 2], &[], 2), Vec::<u32>::new());
    }

    /// A give-back starts the fill's hold whoever ran it, on the quiet-boundary
    /// clock: the fill is due [`FILL_HOLD`] boundaries after it and not before.
    /// This is the sequence the serving gate holds: a give-back under K/V
    /// growth, the K/V shrunk at the sequence's end, quiet boundaries, then
    /// the fill.
    ///
    /// FAIL-first: a `gave_back` that leaves `last_give_back` unset (the
    /// K/V fit's give-back stamped nothing) makes the first assertion in the
    /// loop red at boundary 3.
    #[test]
    fn a_give_back_holds_the_fill_for_the_hold_on_the_quiet_clock() {
        let mut s = ElasticStats::default();
        for _ in 0..3 {
            s.tick();
        }
        s.settled();
        s.gave_back(4_096);
        assert_eq!((s.give_backs, s.give_back_bytes), (1, 4_096));
        assert_eq!(s.last_give_back, Some(3));
        for _ in 0..FILL_HOLD - 1 {
            s.tick();
            assert!(!s.fill_due(5), "boundary {} is inside the hold", s.boundary);
        }
        s.tick();
        assert_eq!(s.boundary, 3 + FILL_HOLD);
        assert!(s.fill_due(5));
    }

    /// A quiet boundary reads the card only when a fill could run: nothing
    /// withdrawn, a look within [`FILL_LOOK`] boundaries before, or the hold
    /// still on is no read. A fill counts its bytes and a later give-back
    /// restarts the hold.
    ///
    /// FAIL-first: a `fill_due` that ignores `withdrawn` reds the first
    /// assertion; one that ignores `last_settle` reds the second.
    #[test]
    fn a_quiet_boundary_reads_the_card_only_when_a_fill_could_run() {
        let mut s = ElasticStats::default();
        assert!(!s.fill_due(0), "nothing withdrawn: nothing to fill");
        assert!(s.fill_due(1));
        s.settled();
        s.tick();
        assert!(!s.fill_due(1), "the card was read a boundary ago");
        for _ in 0..FILL_LOOK {
            s.tick();
        }
        assert!(s.fill_due(1));
        s.filled(1_000);
        s.filled(24);
        assert_eq!((s.fills, s.fill_bytes), (2, 1_024));
        s.gave_back(1);
        assert!(!s.fill_due(1), "a give-back restarts the hold");
    }
}
