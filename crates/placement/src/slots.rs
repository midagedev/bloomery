//! What one resident sequence of a load holds, and the rules that count
//! `slots` of them: the bytes a multi-slot plan, a park budget and the
//! context split read ([`SeqTerms`]), the per-layer view a placement plan
//! counts `slots` sequences' stores by ([`SlotsOf`]), and the context each
//! of `slots` slots gets from a total ([`split_ctx`]). A load fills
//! [`SeqTerms`] from its own owners of each term; nothing here knows an
//! architecture.

use std::num::NonZeroU64;

use bloomery_levers::KvHost;
use runtime::stores::{Class, PosLayout};

use crate::placement::KvBytes;
use crate::placement::card_budget;

/// One sequence's per-layer stores on a load: the bytes each layer holds at
/// a context, and how many layers the load runs, `0..count`. The count is a
/// field, not a [`SeqTerms::bytes`] parameter, because a load and its draft
/// each have their own, and a [`KvBytes`] answers past its last layer by its
/// own rule (0 on one, a fixed window's ring on another): only the load
/// knows where its sum stops.
#[derive(Clone, Copy)]
pub struct Stores<'a> {
    /// The bytes each layer holds at a context.
    pub kv: &'a dyn KvBytes,
    /// The layers the load runs.
    pub count: usize,
}

impl Stores<'_> {
    /// Every layer's bytes at `positions`; `None` past u64.
    fn bytes(&self, positions: u64) -> Option<u64> {
        (0..self.count).try_fold(0u64, |sum, layer| {
            sum.checked_add(self.kv.layer_bytes(layer, positions))
        })
    }
}

/// What one resident sequence of a load holds on its card: the terms a
/// multi-slot plan, a park budget and the context split read.
#[derive(Clone, Copy)]
pub struct SeqTerms<'a> {
    /// The sequence's per-layer stores: its positional rows and each layer's
    /// fixed state.
    pub layers: Stores<'a>,
    /// The draft's per-layer stores of the sequence, on a load that drafts;
    /// `None` on one that does not.
    pub draft: Option<Stores<'a>>,
    /// Card bytes the sequence holds beside its stores, whatever its length:
    /// buffers the load holds once as its own for whichever sequence is live,
    /// apart from a plan's kv class, and every other sequence holds a copy
    /// of.
    pub beside: u64,
}

impl<'a> SeqTerms<'a> {
    /// Card bytes of `slots` sequences of `positions` positions each: every
    /// term — each layer's stores, the draft's, the bytes beside them —
    /// times `slots`; `u64::MAX` past u64 bytes, which no card holds. Exact,
    /// before the card allocator rounds each allocation: a [`KvBytes`] gives
    /// a layer's bytes, not its allocations, and a plan's cache term counts
    /// them unrounded too. Ring shadows are not in it: they are host bytes
    /// (page-locked, [`KvBytes::shadow_bytes`]), which a plan counts on the
    /// host through [`SeqTerms::slots_of`]. These are the card's bytes, not a
    /// park's: a park budget counts a parked sequence in the form the park
    /// holds on the host, which need not keep a fixed state as the card does.
    /// Nor are they a plan's kv class, which holds one `beside` less
    /// ([`SeqTerms::plan_kv`]): this, or `slots` times one sequence's bytes,
    /// set against a plan's kv class is off by exactly one `beside`.
    #[must_use]
    pub fn bytes(&self, positions: u64, slots: u64) -> u64 {
        self.stores(positions)
            .and_then(|stores| stores.checked_add(self.beside))
            .and_then(|one| one.checked_mul(slots))
            .unwrap_or(u64::MAX)
    }

    /// The card bytes a placement plan of `slots` sequences of `positions`
    /// positions holds in its kv classes, the load's and its draft's summed:
    /// every sequence's stores, and the bytes beside them a plan adds
    /// ([`SeqTerms::plan_beside`]). [`SeqTerms::bytes`] less one `beside`; 0
    /// at no slot; `u64::MAX` past u64 bytes.
    #[must_use]
    pub fn plan_kv(&self, positions: u64, slots: u64) -> u64 {
        self.stores(positions)
            .and_then(|stores| stores.checked_mul(slots))
            .zip(self.past_live(slots))
            .and_then(|(stores, beside)| stores.checked_add(beside))
            .unwrap_or(u64::MAX)
    }

    /// The bytes beside the stores a placement plan of `slots` sequences
    /// adds to its kv class: every sequence's but the live one's, which the
    /// load holds as its own; 0 at one slot or none; `u64::MAX` past u64
    /// bytes.
    #[must_use]
    pub fn plan_beside(&self, slots: u64) -> u64 {
        self.past_live(slots).unwrap_or(u64::MAX)
    }

    /// The per-layer view a placement plan counts `slots` sequences' stores
    /// by: [`SeqTerms::layers`] times `slots`.
    #[must_use]
    pub fn slots_of(&self, slots: u64) -> SlotsOf<'a> {
        SlotsOf {
            kv: self.layers.kv,
            slots,
            rooms: self.layers.kv.rooms().map(|r| r.times(slots)),
        }
    }

    /// One sequence's stores at `positions`, the draft's with them; `None`
    /// past u64.
    fn stores(&self, positions: u64) -> Option<u64> {
        let draft = self.draft.map_or(Some(0), |d| d.bytes(positions))?;
        self.layers.bytes(positions)?.checked_add(draft)
    }

    /// `beside` of every sequence but the live one; `None` past u64.
    fn past_live(&self, slots: u64) -> Option<u64> {
        self.beside.checked_mul(slots.saturating_sub(1))
    }
}

/// A [`KvBytes`] times `slots` ([`SeqTerms::slots_of`]): each layer's cache
/// and its ring shadows held `slots` times over. A product past u64 bytes is
/// `u64::MAX`, which no card or host holds.
#[derive(Clone)]
pub struct SlotsOf<'a> {
    kv: &'a dyn KvBytes,
    slots: u64,
    /// The load's rooms held by every slot ([`PosLayout::times`]).
    rooms: Option<PosLayout>,
}

impl KvBytes for SlotsOf<'_> {
    fn layer_bytes(&self, layer: usize, ctx_max: u64) -> u64 {
        self.kv
            .layer_bytes(layer, ctx_max)
            .saturating_mul(self.slots)
    }

    fn rooms(&self) -> Option<&PosLayout> {
        self.rooms.as_ref()
    }

    fn shadow_bytes(&self, layer: usize, ctx_max: u64) -> u64 {
        self.kv
            .shadow_bytes(layer, ctx_max)
            .saturating_mul(self.slots)
    }

    /// One copy for every slot: the slots read one stage's rows.
    fn stage_position_bytes(&self, ctx_max: u64) -> u64 {
        self.kv.stage_position_bytes(ctx_max)
    }

    fn host_yields(&self) -> bool {
        self.kv.host_yields()
    }

    fn experts_give(&self) -> bool {
        self.kv.experts_give()
    }
}

/// The host bytes a host-backed K/V room holds at `positions` positions under the planes' backing
/// `host` (`BLOOMERY_KV_HOST`), `rooms` already times the slots ([`PosLayout::times`]): every
/// `Select` buffer's run rounded up to whole pages of `page`, the page a host-capable room takes.
/// `all` holds them whole; `spill` and `experts` hold what the card's floor (`floor`, the positions the plan
/// reads the rooms at) does not, the pages past it, and nothing where the plan has no floor (the
/// card holds the cap); `off` holds none. What a plan counts against its host room
/// ([`Plan::kv_host_planes`]) so a session's growth meets no host `NoRoom`; one function for every
/// planner.
///
/// [`Plan::kv_host_planes`]: crate::placement::Plan::kv_host_planes
#[must_use]
pub fn kv_host_room(
    rooms: &PosLayout,
    positions: u64,
    floor: Option<u64>,
    host: KvHost,
    page: u64,
) -> u64 {
    assert!(page > 0, "the page a host-capable room takes is positive");
    let on_host = |class: Class| (class == Class::Host).then_some(page);
    let held = |at: u64| {
        (0..rooms.layers()).fold(0u64, |sum, layer| {
            sum.saturating_add(rooms.paged(layer, at, on_host))
        })
    };
    match host {
        KvHost::Off => 0,
        KvHost::All => held(positions),
        KvHost::Spill | KvHost::Experts => floor.map_or(0, |f| {
            held(positions).saturating_sub(held(f.min(positions)))
        }),
    }
}

/// What the card leaves the K/V of a slot to grow into past the plan's floor, under `spill`: the
/// terms [`kv_on_card`] reads, the loaded card's and the room's own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvCardRoom {
    /// The card's free bytes once the load has made its buffers, before a request: the reading
    /// the room's pages are given from, the margin inside it. Not the plan's headroom, which
    /// counts reserves a run does not make.
    pub free_bytes: u64,
    /// The free bytes a spill room keeps ([`Card::margin_bytes`]).
    ///
    /// [`Card::margin_bytes`]: crate::placement::Card::margin_bytes
    pub margin_bytes: u64,
    /// The page a host-capable room takes.
    pub page: u64,
    /// Whether a spill page also leaves free what the card-class buffers may still grow by, to the
    /// slot's whole context (a load with no residency machine to give card bytes back, the room's
    /// `CardKeep::hold_growth`): then the whole growth comes off the free bytes from the floor on,
    /// not only what a position has reached.
    pub hold_growth: bool,
}

/// Where the card stops holding a slot's K/V ([`kv_on_card`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvOnCard {
    /// The positions of a slot the card holds: past them a page of a host-capable buffer is
    /// backed on the host. The slot's whole context where the card holds it all.
    pub positions: u64,
    /// The host bytes the slots' pages hold once every slot reaches the context; 0 where the
    /// card holds it all.
    pub host_bytes: u64,
}

impl KvOnCard {
    /// Whether the card holds a slot of `ctx` positions whole.
    #[must_use]
    pub fn holds(self, ctx: u64) -> bool {
        self.positions >= ctx
    }
}

/// The bytes the card-class buffers of `rooms` (the pooled keys, scanned whole every step: no
/// page of them goes to the host) hold at `at` positions past what they held at the plan's
/// `floor`: they grow on the card out of the same free bytes, beside the host-capable pages. Exact
/// rows; the rounding of their own pages is under a page a run.
fn card_growth(rooms: &PosLayout, floor: u64, at: u64) -> u64 {
    let card_class = |positions: u64| {
        (0..rooms.layers()).fold(0u64, |sum, layer| {
            sum.saturating_add(
                rooms
                    .bytes(layer, positions)
                    .saturating_sub(rooms.host_able(layer, positions)),
            )
        })
    };
    card_class(at).saturating_sub(card_class(floor.min(at)))
}

/// The positions of one slot the card holds of `rooms` (already times the slots, as
/// [`kv_host_room`] reads them) before a page of a host-capable buffer is backed on the host,
/// for a load whose plan read them at `floor` and a slot of `ctx` positions, under `spill`.
///
/// A page goes to the card while the free bytes the growth leaves (the card-class buffers' growth taken
/// first, `card_growth`: to the position, or to the context where the room holds for it,
/// [`KvCardRoom::hold_growth`]) keep the room's margin ([`card_budget::pages_before_margin`], the
/// threshold the room applies page by page at run time), and to the host past it. The host
/// bytes of the pages past the floor are [`kv_host_room`]'s, so this takes neither the bytes of a
/// position nor the threshold from a second formula. The lowest-position page goes first, so
/// the first position backed on the host is where the card's pages run out.
#[must_use]
pub fn kv_on_card(rooms: &PosLayout, (floor, ctx): (u64, u64), room: KvCardRoom) -> KvOnCard {
    let free = room.free_bytes;
    let wanted = |at: u64| kv_host_room(rooms, at, Some(floor), KvHost::Spill, room.page);
    let granted = |at: u64| {
        let grown = if room.hold_growth { ctx } else { at };
        let left = free.saturating_sub(card_growth(rooms, floor, grown));
        card_budget::pages_before_margin(left, room.margin_bytes, room.page)
            .saturating_mul(room.page)
    };
    // The card's pages (`granted`) fall and the pages wanted (`wanted`) rise with the
    // position, so the positions that fit are a prefix: bisect its end.
    let fits = |at: u64| wanted(at) <= granted(at);
    if fits(ctx) {
        return KvOnCard {
            positions: ctx,
            host_bytes: 0,
        };
    }
    let (mut held, mut past) = (floor.min(ctx), ctx);
    while past - held > 1 {
        let mid = held + (past - held) / 2;
        if fits(mid) {
            held = mid;
        } else {
            past = mid;
        }
    }
    KvOnCard {
        positions: held,
        host_bytes: wanted(ctx).saturating_sub(granted(ctx)),
    }
}

/// A slot whose f16 K/V spills inside its context: where the card stops holding it in each cache
/// format ([`kv_spill_hint`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvSpill {
    /// The slot's context.
    pub ctx: u64,
    /// Where the card stops holding the slot's K/V in the f16 layout.
    pub f16: KvOnCard,
    /// Where it stops holding it in the q8_0 layout, priced against the same free bytes the f16
    /// load leaves: what q8_0's smaller floor would give back, and the experts a q8_0 plan would
    /// re-spread, are not counted. An approximation, exact where the f16 plan already holds
    /// every expert on the card.
    pub q8: KvOnCard,
}

/// The terms of a load's hint ([`kv_spill_hint`]) that its plan gives, read before the load:
/// the rooms in each layout (already times the slots), the floor, a slot's context, the backing,
/// whether the user set the format, the room's margin and page. The loaded card gives the rest
/// ([`KvSpillTerms::hint`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvSpillTerms {
    /// The rooms in the f16 layout, times the slots.
    pub f16: PosLayout,
    /// The rooms in the q8_0 layout, times the slots.
    pub q8: PosLayout,
    /// The plan's floor, `None` where none is in force.
    pub floor: Option<u64>,
    /// A slot's context.
    pub ctx: u64,
    /// The planes' backing.
    pub host: KvHost,
    /// Whether the user set the cache format.
    pub format_set: bool,
    /// The free bytes a spill room keeps.
    pub margin_bytes: u64,
    /// The page a host-capable room takes.
    pub page: u64,
}

impl KvSpillTerms {
    /// The hint on a card with `free_bytes` free after the load, `hold_growth` whether its room
    /// holds for the card-class growth ([`KvCardRoom::hold_growth`]).
    #[must_use]
    pub fn hint(&self, free_bytes: u64, hold_growth: bool) -> Option<KvSpill> {
        kv_spill_hint(
            (&self.f16, &self.q8),
            (self.floor, self.ctx),
            (self.host, self.format_set),
            KvCardRoom {
                free_bytes,
                margin_bytes: self.margin_bytes,
                page: self.page,
                hold_growth,
            },
        )
    }
}

/// What the default f16 cache costs on a card that cannot hold a slot's K/V whole, or `None`:
/// where the card stops holding it in each of the two layouts (`f16`, `q8` are the load's rooms
/// in them, already times the slots) over a plan with `floor` and a slot of `ctx` positions. Asked
/// only when the planes' backing is `spill` with a floor in force and the cache format was not
/// set by the user (`format_set`: their word, they chose it), and answered only when f16 spills
/// inside the context.
#[must_use]
pub fn kv_spill_hint(
    (f16, q8): (&PosLayout, &PosLayout),
    (floor, ctx): (Option<u64>, u64),
    (host, format_set): (KvHost, bool),
    room: KvCardRoom,
) -> Option<KvSpill> {
    let floor = floor.filter(|_| host.spills() && !format_set)?;
    let on_f16 = kv_on_card(f16, (floor, ctx), room);
    (!on_f16.holds(ctx)).then(|| KvSpill {
        ctx,
        f16: on_f16,
        q8: kv_on_card(q8, (floor, ctx), room),
    })
}

/// The card bytes `layer`'s rooms (times the slots) hold beside their exact rows at `positions`
/// positions: every buffer rounded up to whole pages. A card-class buffer rounds at `card_page`;
/// a host-class one at the card's page under `off`, at the page a host-capable room takes
/// (`host_page`) under `spill`, and holds no card bytes under `all`. `None` past u64, or under
/// `spill`/`all` with no `host_page`.
#[must_use]
pub fn layer_padding(
    rooms: &PosLayout,
    layer: usize,
    positions: u64,
    (card_page, host_page): (u64, Option<u64>),
    host: KvHost,
) -> Option<u64> {
    assert!(
        card_page > 0,
        "the device allocation granularity is positive"
    );
    if host != KvHost::Off && host_page.is_none() {
        return None;
    }
    rooms.padding(layer, positions, |class| match class {
        Class::Card => Some(card_page),
        Class::Host => match host {
            KvHost::Off => Some(card_page),
            KvHost::Spill | KvHost::Experts => host_page,
            KvHost::All => None,
        },
    })
}

/// The device's spare pages a card holding a room keeps beside its rooms: the card rooms' shared
/// spare page and, where any word but `off` backs a room on the host at another page, that room's
/// own. `None` past u64.
#[must_use]
pub fn room_spare((card_page, host_page): (u64, Option<u64>), host: KvHost) -> Option<u64> {
    match host_page {
        Some(at) if host != KvHost::Off && at != card_page => card_page.checked_add(at),
        _ => Some(card_page),
    }
}

/// The card bytes `rooms` (times the slots) hold beside their exact rows at `positions`
/// positions on one card holding every layer: each layer's rounding ([`layer_padding`]) and the
/// spare pages ([`room_spare`]) once. `None` as they are.
#[must_use]
pub fn room_padding(
    rooms: &PosLayout,
    positions: u64,
    pages: (u64, Option<u64>),
    host: KvHost,
) -> Option<u64> {
    (0..rooms.layers()).try_fold(room_spare(pages, host)?, |sum, layer| {
        sum.checked_add(layer_padding(rooms, layer, positions, pages, host)?)
    })
}

/// The card bytes one card holding `layers` of `rooms` holds beside their exact rows at
/// `positions` positions over `slots` slots: each of its layers' rounding ([`layer_padding`]) on
/// every slot, and the spare pages ([`room_spare`]) once. `beside` is the per-slot rounding of a
/// store outside the layout that this card also holds (a draft's planes), `None` where it holds
/// none. A card with no room layer and no such store pays nothing. `None` past u64, or as
/// [`layer_padding`].
#[must_use]
pub fn card_padding(
    rooms: &PosLayout,
    layers: std::ops::Range<usize>,
    (positions, slots): (u64, u64),
    pages: (u64, Option<u64>),
    host: KvHost,
    beside: Option<u64>,
) -> Option<u64> {
    let mut held = layers.start..layers.end.min(rooms.layers());
    let holds = held.clone().any(|l| !rooms.buffers(l).is_empty());
    if !holds && beside.is_none() {
        return Some(0);
    }
    let per_slot = held.try_fold(beside.unwrap_or(0), |sum, layer| {
        sum.checked_add(layer_padding(rooms, layer, positions, pages, host)?)
    })?;
    per_slot
        .checked_mul(slots)?
        .checked_add(room_spare(pages, host)?)
}

/// Why `total` positions do not split across `slots` slots ([`split_ctx`]),
/// with every term of the split, so a caller names it in its own words.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum SplitError {
    /// No slot to split the positions across.
    #[error("{total} positions split across no slot: a split serves at least one")]
    NoSlots { total: u64 },
    /// A slot's share below the least a slot loads at.
    #[error(
        "{total} positions across {slots} slots give a slot {split}, below the floor of {floor}"
    )]
    BelowFloor {
        total: u64,
        slots: u64,
        split: u64,
        floor: u64,
    },
}

/// The positions each slot gets when `slots` slots split `total`:
/// ⌊total / slots⌋, so the slots together never hold more than `total`.
/// Refused by name at no slot and below `floor`, the least a slot loads at.
/// What the floor stands for is the caller's, so the refusal names its value,
/// not its reason; it is not zero, because a slot of no position is never a
/// split.
pub fn split_ctx(total: u64, slots: u64, floor: NonZeroU64) -> Result<u64, SplitError> {
    let Some(split) = total.checked_div(slots) else {
        return Err(SplitError::NoSlots { total });
    };
    if split < floor.get() {
        return Err(SplitError::BelowFloor {
            total,
            slots,
            split,
            floor: floor.get(),
        });
    }
    Ok(split)
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use std::sync::LazyLock;

    use runtime::stores::{Access, PosBuf, PosLayout};

    use bloomery_levers::KvHost;

    use super::{
        KvCardRoom, KvOnCard, SeqTerms, SplitError, Stores, kv_host_room, kv_on_card,
        kv_spill_hint, room_padding, split_ctx,
    };
    use crate::placement::KvBytes;

    /// Layer 1's planes of the toy: 4 B a position, selected.
    static TOY_ROOMS: LazyLock<PosLayout> = LazyLock::new(|| {
        PosLayout::new(vec![
            vec![],
            vec![PosBuf {
                what: "planes",
                row: 4,
                per: 1,
                runs: 1,
                access: Access::Select { rows: 1 },
            }],
        ])
    });

    /// Layer 0 a fixed state of 1,000 B; layer 1 7 B a position, with a ring
    /// shadow of 3 B a position; any layer past those 99 B, which a sum over
    /// the load's two layers must not read.
    struct Toy;

    impl KvBytes for Toy {
        fn layer_bytes(&self, layer: usize, ctx_max: u64) -> u64 {
            match layer {
                0 => 1000,
                1 => 7 * ctx_max,
                _ => 99,
            }
        }

        fn rooms(&self) -> Option<&PosLayout> {
            Some(&TOY_ROOMS)
        }

        fn shadow_bytes(&self, layer: usize, ctx_max: u64) -> u64 {
            if layer == 1 { 3 * ctx_max } else { 0 }
        }
    }

    /// A draft of one layer of 5 B a position.
    struct Draft;

    impl KvBytes for Draft {
        fn layer_bytes(&self, layer: usize, ctx_max: u64) -> u64 {
            if layer == 0 { 5 * ctx_max } else { 0 }
        }
    }

    fn terms() -> SeqTerms<'static> {
        SeqTerms {
            layers: Stores { kv: &Toy, count: 2 },
            draft: Some(Stores {
                kv: &Draft,
                count: 1,
            }),
            beside: 11,
        }
    }

    /// (t1) One sequence is its two layers, the draft's layer and the bytes
    /// beside them, and `slots` sequences are every term times `slots`,
    /// the bytes beside included; past u64 the sum is `u64::MAX`.
    #[test]
    fn bytes_count_every_term_per_slot() {
        let t = terms();
        let plain = SeqTerms { draft: None, ..t };
        for c in [1, 4096, 4097] {
            assert_eq!(t.bytes(c, 1), 1000 + 7 * c + 5 * c + 11, "ctx {c}");
            assert_eq!(plain.bytes(c, 1), 1000 + 7 * c + 11, "ctx {c}");
            for n in [2, 3, 8] {
                assert_eq!(t.bytes(c, n), n * t.bytes(c, 1), "ctx {c}, {n} slots");
                assert_eq!(plain.bytes(c, n), n * plain.bytes(c, 1), "ctx {c}");
            }
        }
        assert_eq!(t.bytes(4096, u64::MAX), u64::MAX);
    }

    /// (t1b) A plan's kv classes hold every sequence's stores and the bytes
    /// beside them of all but the live one: one `beside` less than
    /// [`SeqTerms::bytes`] at any count of slots, none at no slot.
    #[test]
    fn plan_kv_is_one_beside_less() {
        let t = terms();
        for c in [1, 4096] {
            for n in [1, 2, 3, 8] {
                assert_eq!(
                    t.plan_kv(c, n) + t.beside,
                    t.bytes(c, n),
                    "ctx {c}, {n} slots"
                );
                assert_eq!(t.plan_beside(n), (n - 1) * 11, "{n} slots");
            }
        }
        assert_eq!((t.plan_kv(4096, 0), t.plan_beside(0)), (0, 0));
        assert_eq!(t.plan_kv(4096, u64::MAX), u64::MAX);
        assert_eq!(t.plan_beside(u64::MAX), u64::MAX);
    }

    /// (t2) The plan's view: every layer's bytes, planes and shadows times
    /// `slots`, whatever the layer.
    #[test]
    fn slots_of_multiplies_every_layer() {
        let t = terms();
        for n in [1, 2, 4] {
            let view = t.slots_of(n);
            for layer in 0..3 {
                for c in [1, 4096] {
                    assert_eq!(view.layer_bytes(layer, c), n * Toy.layer_bytes(layer, c));
                    let rooms = view.rooms().expect("the toy's rooms times the slots");
                    assert_eq!(rooms.host_able(layer, c), n * TOY_ROOMS.host_able(layer, c));
                    assert_eq!(view.shadow_bytes(layer, c), n * Toy.shadow_bytes(layer, c));
                }
            }
        }
        assert_eq!(t.slots_of(u64::MAX).layer_bytes(0, 1), u64::MAX);
    }

    /// (t3) The floor of the share, exact or with a remainder; no slot, and a
    /// share below the floor (none at all among them), refused by name with
    /// every term.
    #[test]
    fn split_ctx_floors_and_refuses() {
        let floor = |f: u64| NonZeroU64::new(f).expect("a floor");
        assert_eq!(split_ctx(12, 3, floor(1)), Ok(4));
        assert_eq!(split_ctx(14, 3, floor(1)), Ok(4));
        assert_eq!(split_ctx(12, 3, floor(4)), Ok(4));
        assert_eq!(split_ctx(12, 1, floor(12)), Ok(12));
        assert_eq!(
            split_ctx(12, 0, floor(1)),
            Err(SplitError::NoSlots { total: 12 })
        );
        let below = split_ctx(14, 3, floor(5));
        assert_eq!(
            below,
            Err(SplitError::BelowFloor {
                total: 14,
                slots: 3,
                split: 4,
                floor: 5
            })
        );
        assert_eq!(
            below.map_err(|e| e.to_string()),
            Err("14 positions across 3 slots give a slot 4, below the floor of 5".to_string())
        );
        assert_eq!(
            split_ctx(2, 3, floor(1)),
            Err(SplitError::BelowFloor {
                total: 2,
                slots: 3,
                split: 0,
                floor: 1
            })
        );
    }

    /// Two latent layers of K3.1's shape: a cached row of 1,152 B a position (`Select`, host-able)
    /// and an index key row of 256 B (`Scan`, card-only).
    fn latent() -> PosLayout {
        let layer = || {
            vec![
                PosBuf {
                    what: "cache",
                    row: 1_152,
                    per: 1,
                    runs: 1,
                    access: Access::Select { rows: 2_048 },
                },
                PosBuf {
                    what: "keys",
                    row: 256,
                    per: 1,
                    runs: 1,
                    access: Access::Scan,
                },
            ]
        };
        PosLayout::new(vec![layer(), layer()])
    }

    const MIB: u64 = 1 << 20;

    /// The host bytes of the host-able run [derived by hand, page 2 MiB]: at 262,144 positions
    /// the cached run is 301,989,888 B = 144 whole pages; at a floor of 8,192 it is 9,437,184 B,
    /// 4.5 pages, held as 5 = 10,485,760 B. `spill` holds the difference, 291,504,128 B a layer;
    /// `all` the whole run; `off` and a spill with no floor hold none; the key run never counts.
    /// Mutants: the floor's pages not taken off, the key run counted, `all` counted as `spill`.
    #[test]
    fn the_host_room_counts_the_pages_past_the_floor() {
        let rooms = latent();
        let room = |floor, host| kv_host_room(&rooms, 262_144, floor, host, 2 * MIB);
        assert_eq!(room(Some(8_192), KvHost::Spill), 2 * 291_504_128);
        assert_eq!(room(None, KvHost::All), 2 * 301_989_888);
        assert_eq!(
            room(None, KvHost::Spill),
            0,
            "no floor, the card holds the cap"
        );
        assert_eq!(room(Some(8_192), KvHost::Off), 0);
        assert_eq!(
            room(Some(262_144), KvHost::Spill),
            0,
            "a floor at the cap holds all on the card"
        );
        assert_eq!(
            kv_host_room(
                &rooms.times(3),
                262_144,
                Some(8_192),
                KvHost::Spill,
                2 * MIB
            ),
            3 * 2 * 291_504_128,
            "every slot's rooms"
        );
    }

    /// The page rounding of the rooms at 100,000 positions [derived by hand]: the cached run is
    /// 115,200,000 B, 54.9 pages of 2 MiB (143,360 B past its rows), the key run 25,600,000 B,
    /// 12.2 pages (1,662,976 B past); two layers and the device's spare page, 5,709,824 B under
    /// `off`. Under `spill` at a host page of 4 MiB the cached run rounds there (2,240,512 B past)
    /// and the device holds the host room's spare page beside the card's: 14,098,432 B; under
    /// `all` the cached run holds no card page: 9,617,408 B. A host backing with no page is
    /// `None`. Mutants: the spare page dropped, the host class rounded at the card's page under
    /// `spill`, `all` still padding the cached run.
    #[test]
    fn the_rooms_round_their_pages_beside_the_rows() {
        let rooms = latent();
        let pad = |host, host_page| room_padding(&rooms, 100_000, (2 * MIB, host_page), host);
        assert_eq!(pad(KvHost::Off, None), Some(5_709_824));
        assert_eq!(pad(KvHost::Spill, Some(4 * MIB)), Some(14_098_432));
        assert_eq!(pad(KvHost::All, Some(4 * MIB)), Some(9_617_408));
        assert_eq!(pad(KvHost::Spill, None), None);
        assert_eq!(
            room_padding(&rooms.times(2), 100_000, (2 * MIB, None), KvHost::Off),
            Some(2 * 2 * (143_360 + 1_662_976) + 2 * MIB),
            "the buffers round per slot, the spare page once"
        );
    }

    /// The page of the toy rooms below, in bytes.
    const PAGE: u64 = 1_024;

    /// A slot of 4,096 positions over a floor of 256 (one page of the f16 toy below).
    const SLOT: (u64, u64) = (256, 4_096);

    /// One layer whose selected (host-capable) plane takes `row` bytes a position: 4 B is the f16
    /// toy, 256 positions a 1,024 B page; 2 B is the q8_0 toy, 512 positions a page.
    fn plane(row: u64) -> PosBuf {
        PosBuf {
            what: "planes",
            row,
            per: 1,
            runs: 1,
            access: Access::Select { rows: 1 },
        }
    }

    fn f16_toy() -> PosLayout {
        PosLayout::new(vec![vec![plane(4)]])
    }

    fn q8_toy() -> PosLayout {
        PosLayout::new(vec![vec![plane(2)]])
    }

    /// The f16 toy with a scanned (card-only) buffer of 1 B a position beside its plane.
    fn keyed_toy() -> PosLayout {
        PosLayout::new(vec![vec![
            plane(4),
            PosBuf {
                what: "keys",
                row: 1,
                per: 1,
                runs: 1,
                access: Access::Scan,
            },
        ]])
    }

    /// A card with `free` B free after the load (the margin of one page inside them).
    fn room(free: u64) -> KvCardRoom {
        KvCardRoom {
            free_bytes: free,
            margin_bytes: PAGE,
            page: PAGE,
            hold_growth: false,
        }
    }

    /// The toy's pages past the floor [derived by hand]: a plane of 4 B a position fills a page
    /// every 256 positions, so the floor's 256 positions are one page and a slot of 4,096 wants
    /// 15 more, 15,360 B; at `p` positions it wants `ceil(p / 256) - 1` pages. `n` free
    /// pages and the margin's one gives the card `n` of them. 16,384 B free (15 pages and
    /// the margin) holds the whole slot, so nothing spills; one byte less is 14 pages past the
    /// margin, so the card holds 15 x 256 = 3,840 positions (the floor's page and 14 more) and
    /// the host the last page, 1,024 B.
    #[test]
    fn a_card_that_holds_the_whole_slot_spills_nothing() {
        let whole = kv_on_card(&f16_toy(), SLOT, room(16_384));
        assert_eq!(
            whole,
            KvOnCard {
                positions: 4_096,
                host_bytes: 0
            }
        );
        assert!(whole.holds(4_096));
        assert_eq!(
            kv_spill_hint(
                (&f16_toy(), &q8_toy()),
                (Some(256), 4_096),
                (KvHost::Spill, false),
                room(16_384)
            ),
            None,
            "no hint where f16 holds the whole context"
        );
        let short = kv_on_card(&f16_toy(), SLOT, room(16_383));
        assert_eq!(
            short,
            KvOnCard {
                positions: 3_840,
                host_bytes: 1_024
            }
        );
        assert!(!short.holds(4_096));
    }

    /// 11,264 B free is 10 pages past the margin: f16 wants `ceil(p / 256) - 1` of them,
    /// so the card holds 11 x 256 = 2,816 positions and the host the other 5 pages, 5,120 B
    /// [derived by hand]. q8_0's plane takes 2 B a position (512 positions a page, the floor still
    /// one page), so the whole slot wants 7 pages, 7,168 B, and fits. A slot's hint is those
    /// positions and the q8_0 answer.
    ///
    /// Mutant: q8_0 priced at f16's bytes (the f16 rooms read for both formats) reads q8_0 as
    /// spilling at 2,816, reddening this and the next test.
    #[test]
    fn f16_spills_at_its_position_and_q8_fits() {
        let hint = kv_spill_hint(
            (&f16_toy(), &q8_toy()),
            (Some(256), 4_096),
            (KvHost::Spill, false),
            room(11_264),
        )
        .expect("f16 spills inside the slot's context");
        assert_eq!(hint.ctx, 4_096);
        assert_eq!(
            hint.f16,
            KvOnCard {
                positions: 2_816,
                host_bytes: 5_120
            }
        );
        assert_eq!(
            hint.q8,
            KvOnCard {
                positions: 4_096,
                host_bytes: 0
            }
        );
        assert!(hint.q8.holds(hint.ctx));
    }

    /// 5,120 B free is 4 pages past the margin: f16 holds 5 x 256 = 1,280 positions, 11,264
    /// B on the host; q8_0 holds 5 x 512 = 2,560 (7,168 B wanted, 3,072 B on the host) [derived by
    /// hand], more but not the slot.
    #[test]
    fn both_formats_spill_and_q8_goes_further() {
        let hint = kv_spill_hint(
            (&f16_toy(), &q8_toy()),
            (Some(256), 4_096),
            (KvHost::Spill, false),
            room(5_120),
        )
        .expect("f16 spills");
        assert_eq!(
            hint.f16,
            KvOnCard {
                positions: 1_280,
                host_bytes: 11_264
            }
        );
        assert_eq!(
            hint.q8,
            KvOnCard {
                positions: 2_560,
                host_bytes: 3_072
            }
        );
        assert!(hint.q8.positions > hint.f16.positions);
        assert!(!hint.q8.holds(hint.ctx));
    }

    /// A format the user set, a backing that is not `spill` and a plan with no floor ask no
    /// hint, on a card where the default f16 would spill (the room of the test above).
    ///
    /// Mutant: the format-set guard dropped answers the second row.
    #[test]
    fn a_set_format_and_another_backing_ask_no_hint() {
        let ask = |floor, host, set| {
            kv_spill_hint(
                (&f16_toy(), &q8_toy()),
                (floor, 4_096),
                (host, set),
                room(11_264),
            )
        };
        assert!(
            ask(Some(256), KvHost::Spill, false).is_some(),
            "the default asks"
        );
        assert_eq!(
            ask(Some(256), KvHost::Spill, true),
            None,
            "the user set the format"
        );
        assert_eq!(
            ask(Some(256), KvHost::Off, false),
            None,
            "off holds the cap on the card"
        );
        assert_eq!(
            ask(Some(256), KvHost::All, false),
            None,
            "all backs every page on the host"
        );
        assert_eq!(
            ask(None, KvHost::Spill, false),
            None,
            "no floor, the card holds the cap"
        );
    }

    /// 2,048 B fewer free bytes are 8 pages instead of 10: the card holds 9 x 256 = 2,304
    /// positions, 512 fewer, the bytes over the 4 B a position takes [derived by hand]. Free bytes
    /// under the margin leave no page past the floor.
    #[test]
    fn fewer_free_bytes_move_the_position_down_by_their_positions() {
        let on = |free| kv_on_card(&f16_toy(), SLOT, room(free)).positions;
        assert_eq!(on(11_264), 2_816);
        assert_eq!(on(9_216), 2_304);
        assert_eq!(on(1_023), 256, "nothing left past the floor");
        assert_eq!(on(0), 256, "no free byte holds the floor alone");
    }

    /// Every slot's share is counted the way the plan counts it: two slots hold two copies of the
    /// rooms, so the same 10 free pages hold `ceil(p / 256) - 1 <= 5`, 6 x 256 = 1,536 positions
    /// of each, and 2 x 15,360 - 10,240 = 20,480 B go to the host [derived by hand].
    #[test]
    fn every_slots_share_is_counted() {
        assert_eq!(
            kv_on_card(&f16_toy().times(2), SLOT, room(11_264)),
            KvOnCard {
                positions: 1_536,
                host_bytes: 20_480
            }
        );
    }

    /// A scanned buffer (the pooled keys) grows on the card beside the pages, out of the same
    /// free bytes, so its growth past the floor moves the position down: with a card-only buffer
    /// of 1 B a position the 11,264 B room holds 2,304 positions, not 2,816 [derived by hand: at
    /// 2,304 the pages want 8 and the card holds `(11,264 - 2,048 - 1,024) / 1,024` = 8; at 2,305
    /// it wants 9 and holds 7], and 9,216 B go to the host at 4,096.
    #[test]
    fn card_only_buffers_grow_out_of_the_same_free_bytes() {
        assert_eq!(
            kv_on_card(&keyed_toy(), SLOT, room(11_264)),
            KvOnCard {
                positions: 2_304,
                host_bytes: 9_216
            }
        );
    }

    /// A room that holds for the card-only buffers takes their whole growth to the slot's context
    /// off the free bytes from the floor on: 3,840 B for the keyed toy (1 B a position past the
    /// 256 of the floor), leaving `(11,264 - 3,840 - 1,024) / 1,024` = 6 pages, so the card holds
    /// 7 x 256 = 1,792 positions, not the 2,304 of the test above [derived by hand]. At the context
    /// both rooms have given the buffers the same bytes: the host holds 9,216 B either way.
    ///
    /// Mutant: the hold ignored (the growth taken to the position) reads 2,304.
    #[test]
    fn a_room_that_holds_for_the_card_only_growth_takes_it_whole_from_the_floor() {
        let held = KvCardRoom {
            hold_growth: true,
            ..room(11_264)
        };
        assert_eq!(
            kv_on_card(&keyed_toy(), SLOT, held),
            KvOnCard {
                positions: 1_792,
                host_bytes: 9_216
            }
        );
    }
}
