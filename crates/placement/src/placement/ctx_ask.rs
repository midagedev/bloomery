//! The context a load serves, from the user's slots and context: the ask
//! comes first, and the plan fills the card around it.
//!
//! A set `--ctx` is the total over the slots, as llama-server reads `-c`;
//! each slot takes its floor share. The plan is made at that share and the
//! load either holds it or stops by name, with the largest share the card
//! would hold ([`AskError::DoesNotFit`]). It is never cut.
//!
//! With no `--ctx`, a slot is planned at the model's limit. Only this default
//! is fitted: when that plan is short, the slot takes the largest context
//! under it, a multiple of the step and no less than the floor, whose plan
//! holds. A plan is short when its card cannot hold the load's resident bytes
//! plus that context's sequence state, when its unified pool no card share
//! fits, or when its host cannot hold what the card then leaves it: the NVMe
//! expert tier's floor over the room ([`PlacementError::host_room_short`]),
//! the K/V pages a host-backed room holds, or, on a body that serves no tier
//! past the host, the experts it would page ([`Probe::Short`]); any other
//! refusal is the seat's error as it stands (a set arena, or the draft's host
//! experts, past the room: no context's). A seat whose unset residency runs on its
//! plan also leaves the default the experts that rule needs: a plan whose
//! card holds fewer than the rule's least in a layer is short too
//! ([`card_experts_floor`]), so the card's room is not all spent on context.
//! A set context is the user's and is not read that way. Callers validate a
//! set context against the model's limit; here it only sets the default.

use std::collections::BTreeSet;
use std::fmt;
use std::num::NonZeroU64;

use super::workstation::{HostNeed, HostShort};
use super::{PlacementError, Plan, Role, Violation, per_expert};

/// The slots a load serves when `--parallel` is unset.
pub const DEFAULT_SLOTS: usize = 1;

/// The most slots `--parallel auto` serves ([`most_slots`]).
pub const AUTO_MOST: usize = 8;

/// `--parallel auto`'s count: the most slots in `1..=most` whose plan at one
/// request's context holds (`holds`: `false` is a short plan), each count
/// planned at most once, by bisection (a plan of more slots holds more bytes,
/// so the counts that hold are those below a point). `None` when one slot is
/// short, which the seat's one-slot ask refuses by name.
///
/// # Errors
/// The first error `holds` returns: a refusal that is not a short memory.
pub fn most_slots<E>(
    most: usize,
    mut holds: impl FnMut(usize) -> Result<bool, E>,
) -> Result<Option<usize>, E> {
    if most == 0 || !holds(1)? {
        return Ok(None);
    }
    super::ctx::largest(1, most, |n| Ok((holds(n)?, None))).map(Some)
}

/// The user's context ask.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ask {
    /// A set `--ctx`: the total over the slots.
    Set {
        /// The positions asked over every slot.
        total: u64,
    },
    /// `--ctx` unset: the model's limit, fitted to the machine.
    Default,
}

/// The most positions a slot serves, and the word that names its source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limit {
    /// The positions.
    pub positions: u64,
    /// The name of the model bound, such as `trained`.
    pub source: &'static str,
}

/// The contexts the default and a refused set ask search: every one a
/// multiple of `step`, none below `floor`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Steps {
    /// The least slot context searched.
    pub floor: u64,
    /// The rounding of every context searched.
    pub step: u64,
}

/// The unset default's own ceiling (`choose_capped`): the context a default
/// asks first is the least of the model's limit and `bar`, because a context
/// costs speed even where every lever stays on: the K/V it pins on the host,
/// the indexer's pools, the checkpoints a cache keeps. A larger context is
/// the user's `--ctx-size`, and the `ctx` line names the largest one the plan
/// holds (`max=`).
///
/// `bar` is the context every model serves by default and no more
/// (PIN(2026-12-05): 262,144, the user's 256k bar; round ctxfit: the 0.4.3
/// candidate's default of 1,048,576 on one 5090 read 10-27 % under the same
/// binary's `--ctx-size 32768` rows, and on a 12 GB card the fitted ~1M
/// default read 41.3 tok/s against 53.8 at 262,144, its residency off).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cap {
    /// The most positions a slot's unset default asks first, whatever the
    /// model's limit.
    pub bar: u64,
}

/// What the cap did to a default that held at its target: the target is the
/// bar and the model's limit is higher.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capped {
    /// The bar the default stopped at ([`Cap::bar`]).
    pub bar: u64,
    /// The largest context a set `--ctx-size` could take a slot at, under
    /// the model's limit: the largest step whose plan holds, by the same
    /// probe the default used (so what the seat's probe leaves, a seat's
    /// experts floor among them, it leaves here too). `bar` when no step
    /// above the bar holds.
    pub max: u64,
}

/// A seat's plan at one slot context, as the seat reads its outcome.
pub enum Probe<P> {
    /// The plan holds.
    Holds(P),
    /// A smaller context is what the plan asks for ([`Short`]). Only this
    /// outcome lets the default search below.
    Short(Short),
}

/// Which memory a context leaves short.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    /// The card: the load's resident bytes plus the context's sequence
    /// state pass its bytes, or leave its experts under the floor
    /// ([`card_experts_floor`]).
    Card,
    /// The host: the NVMe expert tier's floor passes its room
    /// ([`PlacementError::host_room_short`]), the experts the card leaves it
    /// pass its room on a body that serves no tier past the host, or the K/V
    /// pages it holds pass the room with no routed expert left on it
    /// ([`PlacementError::kv_host_short`]).
    Host,
}

impl fmt::Display for Side {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Card => "card",
            Self::Host => "host",
        })
    }
}

/// A plan short of one memory at a context: the bytes it would hold there
/// and the bytes it has for them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Short {
    /// The memory.
    pub on: Side,
    /// The bytes it would hold.
    pub need: u64,
    /// Its bytes for them.
    pub room: u64,
}

impl Short {
    /// What to change when `on` is short at the least context tried, over `slots`. The host's
    /// are those of [`PlacementError::HostRoomFloor`]: free host memory, or a placement whose
    /// cards hold more of the model, the room's reading and the lever that gives it, and
    /// fewer slots only where there is more than one to drop. The card's words are the plain two
    /// (`gate_qwen3_serve` and `gate_qwen38_serve` read them as they are).
    fn advice(on: Side, slots: usize) -> String {
        match on {
            Side::Card => "ask fewer slots or a smaller model file".to_owned(),
            Side::Host => format!(
                "free host memory, load by a placement whose cards hold more of the model, {}or \
                 ask a smaller model file; a room read from the host is the reading less {} B, the \
                 host bytes the load's own start may take, and BLOOMERY_HOST_ROOM gives one",
                if slots > 1 { "ask fewer slots, " } else { "" },
                super::workstation::HOST_DRIFT
            ),
        }
    }
}

impl<P> From<Short> for Probe<P> {
    fn from(s: Short) -> Self {
        Probe::Short(s)
    }
}

/// A plan's violations read as a short card: some, and every one a card
/// over its usable bytes ([`Violation::CardOver`]) or the shared pool a
/// unified card allocates from ([`Violation::PoolOver`], the cards, the host
/// and what sits beside them against the pool); the one past by most. Any
/// other violation is a plan that is wrong, not short.
pub fn short_of(violations: &[Violation]) -> Option<Short> {
    let mut worst: Option<Short> = None;
    for v in violations {
        let (need, room) = match v {
            Violation::CardOver { total, limit, .. } => (*total, *limit),
            Violation::PoolOver {
                cards,
                host,
                beside,
                pool,
            } => (cards + host + beside, *pool),
            _ => return None,
        };
        let s = Short {
            on: Side::Card,
            need,
            room,
        };
        if worst.is_none_or(|w| s.need.saturating_sub(s.room) > w.need.saturating_sub(w.room)) {
            worst = Some(s);
        }
    }
    worst
}

impl PlacementError {
    /// This refusal as a short card: a card whose floor (its dense bytes,
    /// KV, context, scratch, reserves and margin) passes its budget or what
    /// its device had free, or a unified pool no card share of which leaves
    /// the host its NVMe tier's floor ([`PlacementError::PoolBudget`]: the
    /// card and the host read one memory, and a context's sequence state is
    /// part of it), short on the host by the first plan's floor and room; or
    /// a plan whose card leaves a layer under the experts a default context
    /// keeps for the residency rule ([`PlacementError::CardExpertsFloor`]).
    /// Every other refusal, the host's room and the NVMe tier's floor at one
    /// share among them, is `None`: a smaller context is not what it asks
    /// for.
    pub fn card_short(&self) -> Option<Short> {
        match self {
            Self::PoolBudget { room, floor, .. } => Some(Short {
                on: Side::Host,
                need: *floor,
                room: *room,
            }),
            Self::CardBudgetFloor { budget, floor, .. } => Some(Short {
                on: Side::Card,
                need: *floor,
                room: *budget,
            }),
            Self::CardFreeFloor(f) => Some(Short {
                on: Side::Card,
                need: f.floor,
                room: f.free,
            }),
            Self::CardExpertsFloor { need, room, .. } => Some(Short {
                on: Side::Card,
                need: *need,
                room: *room,
            }),
            Self::PoolFloor { need, room, .. } => Some(Short {
                on: Side::Host,
                need: *need,
                room: *room,
            }),
            _ => None,
        }
    }

    /// This refusal as a host room under a floor the plan's slots and draft
    /// raise and a smaller context does not lower: the NVMe expert tier's
    /// floor ([`PlacementError::HostRoomFloor`]), a set arena past what the
    /// room leaves over that floor ([`PlacementError::NvTierArena`]), an arena
    /// under its least ([`PlacementError::NvTierArenaUnder`]), or the draft's
    /// host experts past the room ([`PlacementError::DraftHostRoom`]). Every
    /// other refusal is `None`. [`PlanRefusal::short`] reads only the NVMe
    /// tier's floor among them, through [`PlacementError::host_room_short`]:
    /// the others are no context's.
    pub fn host_floor_short(&self) -> Option<Short> {
        let (need, room) = match self {
            Self::HostRoomFloor { floor, room, .. } => (*floor, *room),
            Self::NvTierArena { arena, room, floor } => (*arena, room.saturating_sub(*floor)),
            Self::NvTierArenaUnder { arena, least } => (least.bytes, *arena),
            Self::DraftHostRoom { room, draft } => (*draft, *room),
            _ => return None,
        };
        Some(Short {
            on: Side::Host,
            need,
            room,
        })
    }

    /// This refusal as the host room under the NVMe expert tier's floor
    /// ([`PlacementError::HostRoomFloor`]) at the context the plan was made,
    /// the numbers those of [`PlacementError::host_floor_short`].
    /// [`PlanRefusal::short`] folds it, for every family, so the search names
    /// the largest share that holds, or that not even the least does, where
    /// the plan's own refusal ended the load without it. The
    /// other floors that reading names (an arena, the draft's experts) are
    /// no share's, and `None` here.
    pub fn host_room_short(&self) -> Option<Short> {
        matches!(self, Self::HostRoomFloor { .. })
            .then(|| self.host_floor_short())
            .flatten()
    }

    /// This refusal as the host's K/V pages past its room
    /// ([`PlacementError::KvHostOverHost`]): the pages `BLOOMERY_KV_HOST`
    /// puts on the host are what a context's length takes, and they pass
    /// the room even with no routed expert left on it, so a smaller context
    /// is what it asks for. `need` is the pages' bytes and `room` what the
    /// host leaves them. Neither [`PlacementError::card_short`] nor
    /// [`PlacementError::host_floor_short`] reads it: a seat reads it through
    /// [`PlanRefusal::base_short`], and a refusal that reaches the start path
    /// unread is the memory's class all the same. Every other refusal is
    /// `None`.
    pub fn kv_host_short(&self) -> Option<Short> {
        match self {
            Self::KvHostOverHost {
                bytes, headroom, ..
            } => Some(Short {
                on: Side::Host,
                need: *bytes,
                room: *headroom,
            }),
            _ => None,
        }
    }
}

impl HostShort {
    /// This refusal as a short host: on a unified pool (the need counts the cards' share), the
    /// host's room is the pool a context's sequence state takes from, so a smaller context is
    /// what it asks for. Where each card has memory of its own, `None`.
    pub fn pool_short(&self) -> Option<Short> {
        (self.need.cards > 0).then(|| Short {
            on: Side::Host,
            need: self.need.bytes(),
            room: self.available,
        })
    }
}

/// A plan that pages routed experts to the NVMe expert tier, refused by a load that serves no
/// tier past the host (a part source's): the host would hold the paged experts too. A longer
/// context or more slots leave the host more experts, so a smaller one is what it asks for
/// ([`Unpaged::short`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unpaged {
    /// The routed-expert bytes the plan pages (`HostTotals::nvme_expert_bytes`).
    pub paged: u64,
    /// The plan's host need with them on the host and no NVMe tier arena. Its reserves are the
    /// paged plan's, the prompt run-ahead's page-cache window among them.
    pub need: u64,
    /// The host room the plan was made at.
    pub room: u64,
}

impl Unpaged {
    /// `plan`'s refusal by a load that serves no NVMe expert tier; `None` when it pages none.
    #[must_use]
    pub fn of(plan: &Plan<'_>) -> Option<Unpaged> {
        let paged = plan.host.nvme_expert_bytes;
        if paged == 0 {
            return None;
        }
        let held = HostNeed::of(plan, 0);
        let need = HostNeed {
            experts: held.experts.saturating_add(paged),
            arena: 0,
            ..held
        }
        .bytes();
        let room = plan.host.room.as_ref().map_or_else(
            || HostNeed::machine_room(plan.machine.host()),
            |(_, (room, _))| *room,
        );
        Some(Unpaged { paged, need, room })
    }

    /// This refusal as a short host.
    #[must_use]
    pub fn short(&self) -> Short {
        Short {
            on: Side::Host,
            need: self.need,
            room: self.room,
        }
    }
}

impl fmt::Display for Unpaged {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "the plan pages {} B of routed experts to the NVMe expert tier, which a load from a \
             part source does not serve: the host would hold {} B with them, in a room of {} B; \
             ask a shorter context or fewer slots, or free host memory",
            self.paged, self.need, self.room
        )
    }
}

impl std::error::Error for Unpaged {}

/// A family's plan refusal, read as a short memory ([`PlanRefusal::short`]):
/// each family's error says which of its variants carry a placement error
/// and a plan's violations, and the common reading is this one
/// ([`PlanRefusal::base_short`]); a family whose body serves no tier past
/// the host adds its host refusal through [`PlanRefusal::own_short`].
pub trait PlanRefusal {
    /// The placement error this refusal carries, if any.
    fn placement(&self) -> Option<&PlacementError>;
    /// The plan's violations this refusal carries, if any.
    fn violations(&self) -> Option<&[Violation]>;
    /// This refusal as a short card, else `None`.
    fn card_short(&self) -> Option<Short> {
        self.placement()
            .and_then(PlacementError::card_short)
            .or_else(|| self.violations().and_then(short_of))
    }
    /// This refusal as the short memory every family reads, else `None`: the
    /// card's reading, and the host's K/V pages past its room
    /// ([`PlacementError::kv_host_short`]). A plan that sends K/V pages to the
    /// host (`BLOOMERY_KV_HOST`) is refused by them at any context whose
    /// pages the room cannot hold, whatever the family, and a smaller context
    /// is what that asks for; a family whose plan counts none never meets it.
    fn base_short(&self) -> Option<Short> {
        self.card_short()
            .or_else(|| self.placement().and_then(PlacementError::kv_host_short))
    }
    /// A short memory only this family's error carries, else `None`: a host or card refusal its
    /// body raises itself (a load that serves no NVMe tier past the host, a prompt batch over its
    /// card). The one place a family adds a reading: [`PlanRefusal::short`] reads it beside the
    /// common arms, and is not overridden.
    fn own_short(&self) -> Option<Short> {
        None
    }
    /// This refusal as a short memory, else `None`: [`PlanRefusal::base_short`], the family's own
    /// ([`PlanRefusal::own_short`]), and the NVMe expert tier's floor over the host room
    /// ([`PlacementError::host_room_short`]), whose host terms carry the context's K/V pages and
    /// the slots' saved states, so a smaller context lowers it. A set context over the floor is a
    /// short host with the largest share that holds (or that none does), and the default steps
    /// down to it; without this reading the default asked the model's limit and the plan's own
    /// refusal ended the start before the search began. Every seat folds this one reading; a
    /// family that overrode it instead of [`PlanRefusal::own_short`] could drop one of these
    /// arms, and its seats would refuse where the others step down.
    fn short(&self) -> Option<Short> {
        self.base_short()
            .or_else(|| self.own_short())
            .or_else(|| self.placement().and_then(PlacementError::host_room_short))
    }
}

/// A seat's plan outcome as a probe: a refusal that reads as a short memory
/// ([`PlanRefusal::short`]) fits the default below; any other stays the
/// seat's error.
///
/// # Errors
/// The plan's refusal when it is not short.
pub fn probe_of<P, E: PlanRefusal>(planned: Result<P, E>) -> Result<Probe<P>, E> {
    match planned {
        Ok(plan) => Ok(Probe::Holds(plan)),
        Err(e) => e.short().map(Probe::Short).ok_or(e),
    }
}

/// A default context's floor on the card's experts: stage card `card` of
/// `plan` holds, in every layer its stage runs that has routed experts, at
/// least `least` of them (the layer's whole stack where that is fewer) — the
/// count the unset residency rule needs of the plan's fewest layer
/// (`bloomery_levers::residency38_least_fewest`), under which the word
/// resolves `off`. A plan under it is short on the card by the experts it
/// lacks ([`PlacementError::CardExpertsFloor`], read as a short card by
/// [`PlacementError::card_short`]), so a default that fits under it takes the
/// largest context that leaves them. A stage with no routed experts has none
/// to ask for.
///
/// # Errors
/// [`PlacementError::CardExpertsFloor`] for a plan under the floor;
/// [`PlacementError::Experts`] for a `card` the plan's machine has no stage
/// for, and the refusal of a routed stack that is not one of the model's
/// experts ([`per_expert`]).
pub fn card_experts_floor(plan: &Plan<'_>, card: usize, least: u64) -> Result<(), PlacementError> {
    let model = plan.model;
    let stage = plan.machine.cards.get(card).ok_or_else(|| {
        PlacementError::Experts(format!(
            "card {card} is no stage card of a plan of {} cards",
            plan.machine.cards.len()
        ))
    })?;
    let (mut need, mut room, mut layers) = (0u64, 0u64, 0usize);
    for l in stage.layers.clone() {
        // One expert of the layer: every routed stack's bytes of it.
        let mut stacks = model
            .tensors
            .iter()
            .filter(|t| t.role == Role::RoutedExperts && t.layer == Some(l))
            .peekable();
        if stacks.peek().is_none() {
            continue;
        }
        let mut per = 0u64;
        for t in stacks {
            per = per.saturating_add(per_expert(t, model.experts_of(t))?.1);
        }
        let want = least.min(model.layer_experts(l));
        let held = plan.n_l.get(l).copied().unwrap_or(0).min(want);
        need = need.saturating_add(want.saturating_mul(per));
        room = room.saturating_add(held.saturating_mul(per));
        layers += usize::from(held < want);
    }
    if layers == 0 {
        return Ok(());
    }
    Err(PlacementError::CardExpertsFloor {
        card: stage.name.clone(),
        least,
        layers,
        need,
        room,
    })
}

/// The floor ([`card_experts_floor`]) of a default context that keeps the
/// residency real room: `share` (a numerator and a denominator) of the
/// experts that stage card `card` of `plan`, the plan at the least context the
/// default tries, holds in the layer it gives the fewest, and never under
/// `fewest`, the count the residency word runs on. `None` where that layer
/// holds under `fewest`: no context gives the word its room, so the default
/// has none to keep. The plan it reads leaves the floor itself, so a default
/// under it always finds a context.
#[must_use]
pub fn experts_share(plan: &Plan<'_>, card: usize, share: (u64, u64), fewest: u64) -> Option<u64> {
    let routed = |l: usize| {
        (plan.model.tensors.iter()).any(|t| t.role == Role::RoutedExperts && t.layer == Some(l))
    };
    let stage = plan.machine.cards.get(card)?;
    let held = (stage.layers.clone())
        .filter(|&l| routed(l))
        .map(|l| plan.n_l.get(l).copied().unwrap_or(0))
        .min()?;
    let kept = held.saturating_mul(share.0).checked_div(share.1)?;
    (held >= fewest).then(|| kept.clamp(fewest, held))
}

/// A default context's floor on the host's room for the unset residency's
/// churn pool: the pool of stage card `card` of `plan` at the highest count of
/// pinned experts a layer its card slots hold
/// ([`bloomery_levers::residency38_pool_ceiling`] of the plan's fewest card
/// experts a layer; the pool shrinks as the count grows, so this is the least
/// it can take) fits the host's headroom less `beside` and, where the plan
/// was made at a room reading, what that room leaves past the plan's host
/// need ([`HostNeed::room_left`]). Where it fits neither, the word resolves
/// `off` at that context and the expert stream goes with it: the fit then
/// takes the largest context that leaves the pool its bytes, as
/// [`card_experts_floor`] leaves the card its experts. A plan that leaves the
/// host no routed expert (the pool would serve nothing), a stage with no routed
/// experts and a plan whose fewest card experts a layer leave the card's slots
/// none (the card's own floor) ask nothing here.
///
/// A seat that calls [`card_experts_floor`] for the unset residency calls this
/// beside it, with the same plan.
///
/// # Errors
/// [`PlacementError::PoolFloor`] for a plan whose host leaves the pool less
/// than it needs, read as a short host by [`PlacementError::card_short`];
/// [`PlacementError::Experts`] for a `card` the plan has no stage for, and
/// the refusal of a routed stack that is not one of the model's experts.
pub fn residency_pool_floor(
    plan: &Plan<'_>,
    card: usize,
    beside: u64,
) -> Result<(), PlacementError> {
    if plan.host.experts == 0 {
        return Ok(());
    }
    let model = plan.model;
    let stage = plan.machine.cards.get(card).ok_or_else(|| {
        PlacementError::Experts(format!(
            "card {card} is no stage card of a plan of {} cards",
            plan.machine.cards.len()
        ))
    })?;
    let fewest = stage
        .layers
        .clone()
        .filter(|&l| {
            (model.tensors.iter()).any(|t| t.role == Role::RoutedExperts && t.layer == Some(l))
        })
        .filter_map(|l| plan.n_l.get(l).copied().filter(|&n| n > 0))
        .min();
    let Some(ceiling) = fewest.and_then(bloomery_levers::residency38_pool_ceiling) else {
        return Ok(());
    };
    let pool = super::churn::ChurnPool::of(plan, card, ceiling)?.bytes;
    let headroom = super::churn::ChurnPool::room(plan, beside);
    let room = match &plan.host.room {
        Some((_, reading)) => headroom.min(HostNeed::of(plan, beside).room_left(reading)),
        None => headroom,
    };
    if i128::from(pool) <= room {
        return Ok(());
    }
    Err(PlacementError::PoolFloor {
        card: stage.name.clone(),
        ceiling,
        need: pool,
        room: u64::try_from(room.max(0)).unwrap_or(u64::MAX),
    })
}

/// What set the context.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rule {
    /// The user's `--ctx`.
    Set,
    /// The default: the target held, the model's limit or, past the bar,
    /// the bar ([`Cap`]; [`Chosen::capped`] says which).
    Target,
    /// The default fitted under `from`: the largest context that holds,
    /// the context one step above it `short`.
    Fitted {
        /// The target the default began at.
        from: u64,
        /// The plan one step above the context chosen.
        short: Short,
    },
}

/// The context chosen and the plan made at it.
pub struct Chosen<P> {
    /// The positions a slot serves.
    pub slot_ctx: u64,
    /// The slots.
    pub slots: usize,
    /// The positions served over every slot: `slot_ctx` × `slots`.
    pub total: u64,
    /// What set it.
    pub rule: Rule,
    /// The model's limit.
    pub limit: Limit,
    /// The seat's plan at `slot_ctx`.
    pub plan: P,
    /// Set when the default held at a bar under the model's limit
    /// ([`Cap`]): the bar and the largest context a set `--ctx-size` could
    /// take.
    pub capped: Option<Capped>,
}

impl Rule {
    /// The rule's word on the `ctx` line.
    #[must_use]
    pub fn word(&self) -> &'static str {
        match self {
            Self::Set => "set",
            Self::Target => "target",
            Self::Fitted { .. } => "fitted",
        }
    }
}

impl<P> Chosen<P> {
    /// The one stderr line that says why the load serves this context.
    pub fn line(&self) -> String {
        let word = self.rule.word();
        let line = format!(
            "ctx rule={word} ctx={} slots={} total={} limit={} ({})",
            self.slot_ctx, self.slots, self.total, self.limit.positions, self.limit.source
        );
        match (self.rule, self.capped) {
            (
                Rule::Fitted {
                    from,
                    short: Short { on, need, room },
                },
                _,
            ) => format!("{line} from={from} {on}-short need={need} room={room}"),
            (Rule::Target, Some(Capped { bar, max })) => format!("{line} bar={bar} max={max}"),
            _ => line,
        }
    }
}

/// Why no context was chosen.
#[derive(Debug, PartialEq, Eq)]
pub enum AskError<E> {
    /// `--parallel 0`.
    NoSlot,
    /// A set total smaller than the slot count: a slot gets no position.
    NoPosition {
        /// The asked total.
        total: u64,
        /// The slots.
        slots: usize,
    },
    /// A set context the machine cannot hold.
    DoesNotFit {
        /// The asked total.
        total: u64,
        /// Its share a slot.
        slot_ctx: u64,
        /// The slots.
        slots: usize,
        /// The plan at `slot_ctx`.
        short: Short,
        /// The largest share a slot holds, `None` when not even `floor`.
        largest: Option<u64>,
        /// The least share searched.
        floor: u64,
    },
    /// The default searched down to its floor and the machine still cannot
    /// hold it.
    FloorShort {
        /// The least context searched.
        floor: u64,
        /// The slots.
        slots: usize,
        /// The plan at `floor`.
        short: Short,
    },
    /// The seat's plan refused for a reason other than a short memory;
    /// never retried.
    Plan(E),
}

impl<E: fmt::Display> fmt::Display for AskError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoSlot => f.write_str("--parallel 0: the server serves no slot"),
            Self::NoPosition { total, slots } => write!(
                f,
                "--ctx {total} over {slots} slots gives a slot no position: ask at least {slots}"
            ),
            Self::DoesNotFit {
                total,
                slot_ctx,
                slots,
                short: Short { on, need, room },
                largest,
                floor,
            } => {
                write!(
                    f,
                    "--ctx {total} over {slots} slot(s) asks {slot_ctx} positions a slot, and \
                     the {on} holds {room} of the {need} bytes that takes: "
                )?;
                match largest {
                    Some(n) => write!(
                        f,
                        "a slot holds at most {n} here; ask {} or less, or fewer slots",
                        n.saturating_mul(u64::try_from(*slots).unwrap_or(u64::MAX))
                    ),
                    None => write!(
                        f,
                        "not even {floor} positions a slot fit; {}",
                        Short::advice(*on, *slots)
                    ),
                }
            }
            Self::FloorShort {
                floor,
                slots,
                short: Short { on, need, room },
            } => write!(
                f,
                "with --ctx unset, {slots} slot(s) at {floor} positions, the least the default \
                 tries, take {need} bytes on a {on} that holds {room}: {}",
                Short::advice(*on, *slots)
            ),
            Self::Plan(e) => write!(f, "{e}"),
        }
    }
}

impl<E: fmt::Debug + fmt::Display> std::error::Error for AskError<E> {}

/// The slot context for `ask` over `slots`, each candidate planned once by
/// `plan_at`, and the plan made at the one chosen: [`choose_capped`] with no
/// cap, the model's limit the default's first ask.
///
/// # Errors
/// [`AskError::NoSlot`] and [`AskError::NoPosition`] before any plan;
/// [`AskError::DoesNotFit`] for a set context the card cannot hold;
/// [`AskError::FloorShort`] for a default the card cannot hold even at
/// `steps.floor`; [`AskError::Plan`] for any refusal of the seat's own.
///
/// # Panics
/// On a `steps` with a zero floor or step: a seat's constants, not input.
pub fn choose<P, E>(
    ask: Ask,
    slots: usize,
    limit: Limit,
    steps: Steps,
    plan_at: impl FnMut(u64) -> Result<Probe<P>, E>,
) -> Result<Chosen<P>, AskError<E>> {
    choose_capped(ask, slots, limit, steps, None, plan_at)
}

/// [`choose`], with the unset default's ceiling `cap` ([`Cap`]): the default
/// asks the least of the model's limit and the bar first; where that holds it
/// is the context ([`Rule::Target`]) and the search above it names the
/// largest context a set `--ctx-size` could take ([`Capped::max`]), at most
/// [`MAX_ASKS`] more plans; where it is short the fit below it is as
/// [`choose`]'s, rounded down to a coarse grid ([`coarse_step`]) so a
/// machine whose room reads a few hundred MB differently one start to the
/// next takes the same context unless the reading crosses a cell. A set
/// context is the user's and no cap reads it.
///
/// # Errors
/// As [`choose`].
///
/// # Panics
/// On a `steps` with a zero floor or step, or a zero bar: a seat's constants,
/// not input.
pub fn choose_capped<P, E>(
    ask: Ask,
    slots: usize,
    limit: Limit,
    steps: Steps,
    cap: Option<Cap>,
    mut plan_at: impl FnMut(u64) -> Result<Probe<P>, E>,
) -> Result<Chosen<P>, AskError<E>> {
    assert!(
        steps.floor > 0 && steps.step > 0 && cap.is_none_or(|c| c.bar > 0),
        "ctx_ask::choose: a zero floor, step or bar ({steps:?}, {cap:?})"
    );
    if slots == 0 {
        return Err(AskError::NoSlot);
    }
    let n = u64::try_from(slots).unwrap_or(u64::MAX);
    let mut probe = |c: u64| plan_at(c).map_err(AskError::Plan);
    let chosen = |slot_ctx: u64, rule: Rule, plan: P, capped: Option<Capped>| Chosen {
        slot_ctx,
        slots,
        total: slot_ctx.saturating_mul(n),
        rule,
        limit,
        plan,
        capped,
    };
    match ask {
        Ask::Set { total } => {
            let slot_ctx = crate::slots::split_ctx(total, n, NonZeroU64::MIN)
                .map_err(|_| AskError::NoPosition { total, slots })?;
            let short = match probe(slot_ctx)? {
                Probe::Holds(plan) => return Ok(chosen(slot_ctx, Rule::Set, plan, None)),
                Probe::Short(s) => s,
            };
            let largest = match largest_held(steps, (slot_ctx, short), &mut probe)? {
                Below::Held { slot_ctx, .. } => Some(slot_ctx),
                Below::Nothing { .. } => None,
            };
            Err(AskError::DoesNotFit {
                total,
                slot_ctx,
                slots,
                short,
                largest,
                floor: steps.floor,
            })
        }
        Ask::Default => {
            let asked = cap.map_or(limit.positions, |c| c.bar.min(limit.positions));
            let target = round_down(asked, steps.step).max(steps.floor.min(asked));
            let short = match probe(target)? {
                Probe::Holds(plan) => {
                    let capped = match cap {
                        Some(c) if c.bar < limit.positions => Some(Capped {
                            bar: c.bar,
                            max: largest_above(steps, (target, limit.positions), &mut probe)?,
                        }),
                        _ => None,
                    };
                    return Ok(chosen(target, Rule::Target, plan, capped));
                }
                Probe::Short(s) => s,
            };
            match largest_held(steps, (target, short), &mut probe)? {
                Below::Held {
                    slot_ctx,
                    plan,
                    above,
                } => {
                    let (slot_ctx, plan) = match cap {
                        Some(_) => coarsen(steps, (slot_ctx, plan), &mut probe)?,
                        None => (slot_ctx, plan),
                    };
                    Ok(chosen(
                        slot_ctx,
                        Rule::Fitted {
                            from: target,
                            short: above,
                        },
                        plan,
                        None,
                    ))
                }
                Below::Nothing { least, short } => Err(AskError::FloorShort {
                    floor: least,
                    slots,
                    short,
                }),
            }
        }
    }
}

/// The most plans the search above a capped default's target takes: a
/// bisection over the steps from the bar to the model's limit (1,024 steps
/// at 1,048,576 positions over 262,144 and a step of 1,024 is 10; the
/// ceiling leaves room for a limit of 4M positions).
pub const MAX_ASKS: usize = 12;

/// The parts of a context's octave one cell of the coarse grid is
/// ([`coarse_step`]).
const COARSE_PARTS: u64 = 8;

/// The widest cell of the coarse grid, in positions.
const COARSE_MAX: u64 = 65_536;

/// The cell a fitted context rounds down to: a power of two of at most an
/// eighth of the context ([`COARSE_PARTS`]), never under `step` and never
/// over [`COARSE_MAX`]. The fit's room is read off the host a few hundred
/// MB wide from one start to the next, which moves the largest step that
/// holds by that many bytes' worth of positions; a cell of an eighth of the
/// context is the width at which that noise changes the context rarely
/// (at 21 KB a position, 65,536 positions are 1.4 GB) and the rounding costs
/// at most 12.5 %.
#[must_use]
pub fn coarse_step(ctx: u64, step: u64) -> u64 {
    let part = (ctx / COARSE_PARTS).max(1);
    (1u64 << part.ilog2()).clamp(step, COARSE_MAX.max(step))
}

/// A fitted context `c` and its plan, rounded down to its coarse cell
/// ([`coarse_step`]) and planned there: the rounded context's plan holds
/// wherever the fit's does (a plan holds below a point), and where it does
/// not (the room moved between the plans) the fit stands as it was.
fn coarsen<P, E>(
    steps: Steps,
    (c, plan): (u64, P),
    probe: &mut impl FnMut(u64) -> Result<Probe<P>, AskError<E>>,
) -> Result<(u64, P), AskError<E>> {
    let rounded = round_down(c, coarse_step(c, steps.step));
    if rounded == c || rounded < steps.floor {
        return Ok((c, plan));
    }
    Ok(match probe(rounded)? {
        Probe::Holds(at) => (rounded, at),
        Probe::Short(_) => (c, plan),
    })
}

/// The largest multiple of `steps.step` in `(target, top]` whose plan
/// holds, `target`'s holding, by bisection, at most [`MAX_ASKS`] plans; a
/// seat's own refusal at a context above ends the search there, that
/// context short for this purpose (the start is not refused for what a
/// larger ask would be). `target` when none above holds.
fn largest_above<P, E>(
    steps: Steps,
    (target, top): (u64, u64),
    probe: &mut impl FnMut(u64) -> Result<Probe<P>, AskError<E>>,
) -> Result<u64, AskError<E>> {
    let lo = usize::try_from(target / steps.step).expect("supported hosts have 64-bit usize");
    let hi = usize::try_from(top / steps.step).expect("supported hosts have 64-bit usize");
    let mut asks = 0;
    let k = super::ctx::largest(lo, hi, |k| {
        if asks == MAX_ASKS {
            return Ok::<_, AskError<E>>((false, None));
        }
        asks += 1;
        let c = k as u64 * steps.step;
        Ok((matches!(probe(c), Ok(Probe::Holds(_))), None))
    })?;
    Ok(k as u64 * steps.step)
}

/// `c` rounded down to a multiple of `step`.
fn round_down(c: u64, step: u64) -> u64 {
    c - c % step
}

/// What the search under a short context found ([`largest_held`]).
enum Below<P> {
    /// The largest context that holds, its plan, and the plan of the least
    /// context above it that was short.
    Held {
        slot_ctx: u64,
        plan: P,
        above: Short,
    },
    /// No context holds: the least one planned and its short plan.
    Nothing { least: u64, short: Short },
}

/// The steps a search under a short context asks by its shortfalls' line
/// ([`largest_held`]): the step under the first short plan, then on the
/// line the step past the fit and the fit.
const STEERED: usize = 3;

/// The largest multiple of `steps.step` in `[steps.floor, ctx)` whose plan
/// holds, `ctx` being a context whose plan is `short`, by bisection (a plan
/// holds below a point and not above it) steered by the shortfalls: the
/// first plan under `ctx` that is short has the step under it asked next,
/// and once two plans under `ctx` are short on one memory, the context
/// asked next is the step past the largest their line holds ([`fit_of`]),
/// then that one, at most [`STEERED`] asks in all. `ctx`'s own shortfall is not on the line: on
/// a unified pool its plan can be refused by the pool's share before the
/// host's need the plans under it are short by. The floor is planned only
/// when every context above it is short. Each context is planned at most
/// once.
fn largest_held<P, E>(
    steps: Steps,
    (ctx, short): (u64, Short),
    probe: &mut impl FnMut(u64) -> Result<Probe<P>, AskError<E>>,
) -> Result<Below<P>, AskError<E>> {
    let lo_k = steps.floor.div_ceil(steps.step);
    let hi_k = (ctx - 1) / steps.step;
    if lo_k > hi_k {
        return Ok(Below::Nothing { least: ctx, short });
    }
    let mut seen = BTreeSet::new();
    let mut held: Option<(u64, P)> = None;
    let mut ask = |c: u64| -> Result<Option<Short>, AskError<E>> {
        assert!(seen.insert(c), "ctx_ask: {c} planned twice");
        Ok(match probe(c)? {
            Probe::Holds(plan) => {
                if held.as_ref().is_none_or(|(h, _)| c > *h) {
                    held = Some((c, plan));
                }
                None
            }
            Probe::Short(s) => Some(s),
        })
    };
    // The short plans by context, the least first and `ctx`'s last.
    let mut shorts = vec![(ctx, short)];
    let lo = usize::try_from(lo_k).expect("supported hosts have 64-bit usize");
    let hi = usize::try_from(hi_k).expect("supported hosts have 64-bit usize");
    // The step named last, and the named steps asked.
    let (mut named, mut steered) = (None, 0);
    // The search takes its floor as held; it is planned here only when the
    // search ends on it.
    let k = super::ctx::largest(lo, hi, |k| {
        let c = k as u64 * steps.step;
        let short = ask(c)?;
        if let Some(s) = short {
            shorts.insert(shorts.partition_point(|&(h, _)| h < c), (c, s));
        }
        steered += usize::from(named == Some(k));
        let under = &shorts[..shorts.len() - 1];
        named = match fit_of(under, steps.step) {
            _ if steered >= STEERED => None,
            Some(fit) if under.iter().any(|&(h, _)| h == (fit + 1) * steps.step) => Some(fit),
            Some(fit) => Some(fit + 1),
            // One short plan under `ctx`: the step under it is the line's other point.
            None if under.len() == 1 => Some(under[0].0 / steps.step - 1),
            None => None,
        }
        .and_then(|n| usize::try_from(n).ok());
        Ok((short.is_none(), named))
    })?;
    if k == lo
        && let Some(s) = ask(lo_k * steps.step)?
    {
        shorts.insert(0, (lo_k * steps.step, s));
    }
    let (least, short) = shorts[0];
    Ok(match held {
        Some((slot_ctx, plan)) => Below::Held {
            slot_ctx,
            plan,
            above: short,
        },
        None => Below::Nothing { least, short },
    })
}

/// The steps in the largest context the line through the two least short
/// plans on the least one's memory holds, each plan's shortfall (`need`
/// past `room`) a point of it; `None` without such a pair or on a line
/// that does not fall with the context.
fn fit_of(shorts: &[(u64, Short)], step: u64) -> Option<u64> {
    let gap = |s: &Short| u128::from(s.need.saturating_sub(s.room));
    let (c1, s1) = shorts.first()?;
    let (c2, s2) = shorts[1..].iter().find(|(_, s)| s.on == s1.on)?;
    let (d1, d2) = (gap(s1), gap(s2));
    if d2 <= d1 {
        return None;
    }
    let back = (d1 * u128::from(c2 - c1)).div_ceil(d2 - d1);
    let fit = u128::from(*c1).checked_sub(back)?;
    u64::try_from(fit / u128::from(step)).ok()
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use super::super::workstation::{HostNeed, HostRead};
    use super::*;
    use bloomery_levers::KvHost;

    const STEPS: Steps = Steps {
        floor: 4096,
        step: 1024,
    };

    /// A card that holds `resident + c × per_pos` bytes up to `room`, and a
    /// seat error at `fails_at`; every context it is asked for is recorded.
    struct Card {
        resident: u64,
        per_pos: u64,
        room: u64,
        fails_at: Option<u64>,
        calls: RefCell<Vec<u64>>,
    }

    impl Card {
        fn holding(up_to: u64) -> Card {
            Card {
                resident: 1000,
                per_pos: 10,
                room: 1000 + up_to * 10,
                fails_at: None,
                calls: RefCell::new(Vec::new()),
            }
        }

        fn plan(&self, c: u64) -> Result<Probe<u64>, String> {
            self.calls.borrow_mut().push(c);
            if self.fails_at == Some(c) {
                return Err(format!("the seat's own refusal at {c}"));
            }
            let need = self.resident + c * self.per_pos;
            Ok(if need <= self.room {
                Probe::Holds(c)
            } else {
                Probe::Short(Short {
                    on: Side::Card,
                    need,
                    room: self.room,
                })
            })
        }

        fn calls(&self) -> Vec<u64> {
            self.calls.borrow().clone()
        }
    }

    const TRAINED: Limit = Limit {
        positions: 262_144,
        source: "trained",
    };

    /// [`run`] of the default on one slot, each short plan's [`Short`] as
    /// `short` reads it at its context; the context chosen.
    fn run_with(card: &Card, short: impl Fn(u64, Short) -> Short) -> u64 {
        choose(Ask::Default, 1, TRAINED, STEPS, |c| {
            Ok::<_, String>(match card.plan(c)? {
                Probe::Short(s) => Probe::Short(short(c, s)),
                held @ Probe::Holds(_) => held,
            })
        })
        .expect("holds")
        .slot_ctx
    }

    fn run(
        card: &Card,
        ask: Ask,
        slots: usize,
        limit: Limit,
    ) -> Result<Chosen<u64>, AskError<String>> {
        choose(ask, slots, limit, STEPS, |c| card.plan(c))
    }

    /// Unset, a slot is planned once at the target, the model's limit
    /// down to a step.
    #[test]
    fn the_default_is_the_target_when_it_holds() {
        let card = Card::holding(u64::MAX / 20);
        let got = run(&card, Ask::Default, 1, TRAINED).expect("holds");
        assert_eq!(
            (got.slot_ctx, got.rule, got.plan),
            (262_144, Rule::Target, 262_144)
        );
        assert_eq!(card.calls(), [262_144]);
        for (positions, target) in [
            (32_768, 32_768),
            (1_048_576, 1_048_576),
            (40_960 + 7, 40_960),
        ] {
            let limit = Limit {
                positions,
                source: "trained",
            };
            let card = Card::holding(u64::MAX / 20);
            let got = run(&card, Ask::Default, 1, limit).expect("holds");
            assert_eq!((got.slot_ctx, got.rule), (target, Rule::Target));
            assert_eq!(card.calls(), [target]);
        }
    }

    const MILLION: Limit = Limit {
        positions: 1_048_576,
        source: "trained",
    };

    const BAR: Cap = Cap { bar: 262_144 };

    fn run_capped(
        card: &Card,
        ask: Ask,
        slots: usize,
        limit: Limit,
    ) -> Result<Chosen<u64>, AskError<String>> {
        choose_capped(ask, slots, limit, STEPS, Some(BAR), |c| card.plan(c))
    }

    /// An unset context asks the bar, not the model's limit, where the bar
    /// holds, and the line names the bar and the largest context a set
    /// `--ctx-size` could take. Round ctxfit: the 0.4.3 candidate's default
    /// of 1,048,576 positions read 10-27 % under the same binary at 32,768 on
    /// one 5090, and the fitted ~1M default of a 12 GB card read 41.3 tok/s
    /// against 53.8 at 262,144.
    /// FAIL-first: the uncapped ask takes 1,048,576 (the old rule), and the
    /// assertion on 262,144 turns red.
    #[test]
    fn a_capped_default_asks_the_bar_and_names_the_most_a_set_ctx_could_take() {
        let card = Card::holding(u64::MAX / 20);
        let got = run_capped(&card, Ask::Default, 1, MILLION).expect("holds");
        assert_eq!(
            (got.slot_ctx, got.rule, got.plan),
            (262_144, Rule::Target, 262_144)
        );
        assert_eq!(
            got.capped,
            Some(Capped {
                bar: 262_144,
                max: 1_048_576
            })
        );
        assert_eq!(
            got.line(),
            "ctx rule=target ctx=262144 slots=1 total=262144 limit=1048576 (trained) \
             bar=262144 max=1048576"
        );
        let calls = card.calls();
        assert_eq!(calls[0], 262_144, "the bar is asked first");
        assert!(
            calls.len() <= 1 + MAX_ASKS,
            "{} plans: {calls:?}",
            calls.len()
        );
        let distinct: BTreeSet<u64> = calls.iter().copied().collect();
        assert_eq!(distinct.len(), calls.len(), "planned twice: {calls:?}");
        // The old rule, for the record: the limit.
        let card = Card::holding(u64::MAX / 20);
        let old = run(&card, Ask::Default, 1, MILLION).expect("holds");
        assert_eq!((old.slot_ctx, old.capped), (1_048_576, None));
    }

    /// The `max` of the line is the largest step the plan holds above the bar,
    /// and the bar itself where none above holds; a limit at or under the bar
    /// has no cap to name and its line is the old one.
    #[test]
    fn the_most_a_set_ctx_could_take_is_the_largest_step_that_holds() {
        for (up_to, max) in [
            (400_000, 399_360),
            (262_144, 262_144),
            (262_145, 262_144),
            (1_048_575, 1_047_552),
        ] {
            let card = Card::holding(up_to);
            let got = run_capped(&card, Ask::Default, 1, MILLION).expect("holds");
            assert_eq!(got.slot_ctx, 262_144, "up to {up_to}");
            assert_eq!(got.capped.map(|c| c.max), Some(max), "up to {up_to}");
        }
        for limit in [262_144, 131_072, 40_960 + 7] {
            let card = Card::holding(u64::MAX / 20);
            let limit = Limit {
                positions: limit,
                source: "trained",
            };
            let got = run_capped(&card, Ask::Default, 1, limit).expect("holds");
            assert_eq!(got.capped, None, "limit {}", limit.positions);
            assert_eq!(got.slot_ctx, limit.positions / 1024 * 1024);
            assert!(!got.line().contains("bar="), "{}", got.line());
            assert_eq!(card.calls(), [got.slot_ctx]);
        }
    }

    /// A card that cannot hold the bar fits below it as the uncapped rule
    /// does, then rounds the fit down to its coarse cell, so the same command
    /// takes the same context while the room's reading moves inside a cell:
    /// 16,384 positions wide at 200,000, which is 340 MB at the K/V's
    /// 21 KB a position [derived: rel043sih's plans, 21.1 KB a position
    /// between ctx 262,144 and 990,000].
    /// FAIL-first: no rounding, every reading takes its own step.
    #[test]
    fn a_fit_under_the_bar_takes_the_same_cell_while_the_room_moves_inside_it() {
        let cell = 196_608; // 12 cells of 16,384
        for up_to in [196_608, 200_000, 203_000, 212_991] {
            let card = Card::holding(up_to);
            let got = run_capped(&card, Ask::Default, 1, MILLION).expect("holds");
            assert_eq!((got.slot_ctx, got.plan), (cell, cell), "up to {up_to}");
            assert!(
                matches!(got.rule, Rule::Fitted { from: 262_144, .. }),
                "{:?}",
                got.rule
            );
            assert_eq!(got.capped, None);
            let calls = card.calls();
            assert!(
                calls.len() <= 1 + 9 + STEERED + 1,
                "{} plans: {calls:?}",
                calls.len()
            );
        }
        // The next cell starts at 212,992.
        let card = Card::holding(212_992);
        let got = run_capped(&card, Ask::Default, 1, MILLION).expect("holds");
        assert_eq!(got.slot_ctx, 212_992);
        // The uncapped rule's context is the step itself, which moves with
        // every reading: 200,000 and 203,000 differ.
        let old = |up_to| run(&Card::holding(up_to), Ask::Default, 1, TRAINED).expect("holds");
        assert_ne!(old(200_000).slot_ctx, old(203_000).slot_ctx);
    }

    /// The cell a fitted context rounds to: an eighth of the context's
    /// octave, a power of two, between the step and 65,536.
    #[test]
    fn the_coarse_cell_is_an_eighth_of_the_octave_between_the_step_and_65536() {
        for (ctx, cell) in [
            (262_143, 16_384),
            (262_144, 32_768),
            (1_011_712, 65_536),
            (30_000, 2_048),
            (5_000, 1_024),
            (4_096, 1_024),
            (1_048_576, 65_536),
        ] {
            assert_eq!(coarse_step(ctx, 1024), cell, "ctx {ctx}");
        }
    }

    /// A set context is the user's: no bar reads it, it is honoured above the
    /// bar with the plan made once, and refused as before, with the same
    /// largest share, where the card cannot hold it.
    #[test]
    fn a_set_ctx_above_the_bar_is_honoured_and_a_refused_one_names_the_same_largest() {
        let card = Card::holding(u64::MAX / 20);
        let got = run_capped(&card, Ask::Set { total: 524_288 }, 1, MILLION).expect("holds");
        assert_eq!(
            (got.slot_ctx, got.rule, got.capped),
            (524_288, Rule::Set, None)
        );
        assert_eq!(card.calls(), [524_288]);
        assert_eq!(
            got.line(),
            "ctx rule=set ctx=524288 slots=1 total=524288 limit=1048576 (trained)"
        );
        let capped = run_capped(
            &Card::holding(300_000),
            Ask::Set { total: 524_288 },
            1,
            MILLION,
        );
        let plain = run(
            &Card::holding(300_000),
            Ask::Set { total: 524_288 },
            1,
            MILLION,
        );
        let largest = |r: Result<Chosen<u64>, AskError<String>>| match r.map(|c| c.slot_ctx) {
            Err(AskError::DoesNotFit { largest, .. }) => largest,
            other => panic!("expected DoesNotFit, got {other:?}"),
        };
        assert_eq!(largest(capped), largest(plain));
    }

    /// A short card fits the default to the largest step that holds, each
    /// context planned once and at most a bisection's count; the rule names
    /// the target and the plan one step above the context chosen.
    ///
    /// PIN(2026-10-27): replaces `a_short_card_halves_only_the_default`; an
    /// unset context is fitted, not halved.
    #[test]
    fn a_short_card_fits_only_the_default() {
        for up_to in [70_000, 4096, 5119, 261_120, 262_143] {
            let card = Card::holding(up_to);
            let got = run(&card, Ask::Default, 1, TRAINED).expect("holds");
            let want = up_to / 1024 * 1024;
            assert_eq!((got.slot_ctx, got.plan), (want, want), "up to {up_to}");
            assert_eq!(
                got.rule,
                Rule::Fitted {
                    from: 262_144,
                    short: Short {
                        on: Side::Card,
                        need: 1000 + (want + 1024) * 10,
                        room: card.room,
                    },
                },
                "up to {up_to}"
            );
            let calls = card.calls();
            assert_eq!(calls[0], 262_144);
            let distinct: BTreeSet<u64> = calls.iter().copied().collect();
            assert_eq!(distinct.len(), calls.len(), "planned twice: {calls:?}");
            // The target, then a bisection over the 252 steps under it; the
            // first plan under the target that is short has the step under
            // it asked, and the line through the two names the step past the
            // fit and the fit itself (mutant: the short plans kept in the
            // order asked, so the line runs through the wrong pair).
            assert!(calls.len() <= 1 + 9, "{} plans: {calls:?}", calls.len());
            if up_to < 133_120 {
                assert!(calls.len() <= 5, "{calls:?}");
            }
        }
        // The target's shortfall stays off the line: a pool's share refused
        // there by a shortfall off the card's line takes the same plans.
        // Mutant: the target on the line, whose fit then is near 30,000.
        let card = Card::holding(70_000);
        let got = run_with(&card, |c, s| match c {
            262_144 => Short {
                need: 1000 + 133_120 * 10 + 789_760,
                ..s
            },
            _ => s,
        });
        assert_eq!(got, 69_632);
        assert_eq!(card.calls().len(), 5, "{:?}", card.calls());
    }

    /// Whatever the shortfalls' shape, the steered search ends on the
    /// largest step that holds, plans each context once and takes at most
    /// a bisection's plans and the steered ones. Mutant: the steered asks
    /// uncapped, so a quartic shortfall's line walks down a step at a time.
    #[test]
    fn a_steered_search_ends_on_the_largest_step_whatever_the_shortfalls() {
        type Need = fn(u64) -> u64;
        let needs: [(&str, Need); 4] = [
            ("line", |c| 1000 + c * 10),
            ("quartic", |c| 1000 + (c / 1024).pow(4)),
            ("concave", |c| 1000 + 300 * c.isqrt()),
            ("stepped", |c| {
                1000 + c * 10 + if c > 90_000 { 400_000 } else { 0 }
            }),
        ];
        for (word, need) in needs {
            // A fit at every third step, and one between steps.
            let rooms = (4..256).step_by(3).map(|k| need(k * 1024));
            for room in rooms.chain([need(50_000) + 7]) {
                let calls = RefCell::new(Vec::new());
                let got = choose(Ask::Default, 1, TRAINED, STEPS, |c| {
                    calls.borrow_mut().push(c);
                    let n = need(c);
                    Ok::<_, String>(if n <= room {
                        Probe::Holds(c)
                    } else {
                        Probe::Short(Short {
                            on: Side::Host,
                            need: n,
                            room,
                        })
                    })
                })
                .expect("the floor holds");
                let want = (4..256u64)
                    .map(|k| k * 1024)
                    .filter(|&c| need(c) <= room)
                    .max()
                    .expect("the floor holds");
                let calls = calls.into_inner();
                assert_eq!(got.slot_ctx, want, "{word} room {room}: {calls:?}");
                let distinct: BTreeSet<u64> = calls.iter().copied().collect();
                assert_eq!(
                    distinct.len(),
                    calls.len(),
                    "{word}: planned twice: {calls:?}"
                );
                assert!(
                    calls.len() <= 1 + 9 + STEERED,
                    "{word}: {} plans: {calls:?}",
                    calls.len()
                );
            }
        }
    }

    /// The default stops at its floor, naming it and the bytes.
    #[test]
    fn a_default_short_at_the_floor_is_refused() {
        let card = Card::holding(1000);
        let err = run(&card, Ask::Default, 2, TRAINED)
            .map(|c| c.slot_ctx)
            .expect_err("short");
        assert_eq!(*card.calls().last().expect("a call"), 4096);
        assert_eq!(
            err,
            AskError::FloorShort {
                floor: 4096,
                slots: 2,
                short: Short {
                    on: Side::Card,
                    need: 1000 + 4096 * 10,
                    room: card.room,
                },
            }
        );
        // A target that is no power of two searches down to the floor too.
        let limit = Limit {
            positions: 24_576,
            source: "trained",
        };
        let card = Card::holding(4096);
        let got = run(&card, Ask::Default, 1, limit).expect("holds at the floor");
        assert_eq!(*card.calls().last().expect("a call"), 4096);
        assert_eq!(got.slot_ctx, 4096);
        let card = Card::holding(4095);
        let err = run(&card, Ask::Default, 1, limit)
            .map(|c| c.slot_ctx)
            .expect_err("short at the floor");
        assert_eq!(*card.calls().last().expect("a call"), 4096);
        assert!(matches!(err, AskError::FloorShort { floor: 4096, .. }));
        // A limit under the floor is its own one context.
        let limit = Limit {
            positions: 2048,
            source: "trained",
        };
        let err = run(&Card::holding(1000), Ask::Default, 1, limit)
            .map(|c| c.slot_ctx)
            .expect_err("short under the floor");
        assert!(matches!(err, AskError::FloorShort { floor: 2048, .. }));
    }

    /// A seat's own refusal ends the default at once.
    #[test]
    fn a_seat_error_is_never_retried() {
        let mut card = Card::holding(70_000);
        // The search's first context under the target: the midpoint of the
        // steps 4 to 255.
        card.fails_at = Some(130 * 1024);
        let err = run(&card, Ask::Default, 1, TRAINED)
            .map(|c| c.slot_ctx)
            .expect_err("seat error");
        assert_eq!(
            err,
            AskError::Plan("the seat's own refusal at 133120".to_string())
        );
        assert_eq!(card.calls(), [262_144, 133_120]);
    }

    /// A set total is split over the slots and planned once.
    #[test]
    fn a_set_total_is_split_and_planned_once() {
        let card = Card::holding(u64::MAX / 20);
        let got = run(&card, Ask::Set { total: 524_288 }, 2, TRAINED).expect("holds");
        assert_eq!(
            (got.slot_ctx, got.total, got.rule),
            (262_144, 524_288, Rule::Set)
        );
        assert_eq!(card.calls(), [262_144]);
        let card = Card::holding(u64::MAX / 20);
        let got = run(&card, Ask::Set { total: 10_001 }, 2, TRAINED).expect("holds");
        assert_eq!((got.slot_ctx, got.total), (5000, 10_000));
    }

    /// A set context the card cannot hold is refused with the largest share
    /// that holds, each candidate planned once; none when the floor is short.
    #[test]
    fn a_set_context_that_does_not_fit_names_the_largest_that_does() {
        let card = Card::holding(100_000);
        let err = run(&card, Ask::Set { total: 262_144 }, 1, TRAINED)
            .map(|c| c.slot_ctx)
            .expect_err("short");
        let AskError::DoesNotFit {
            largest, slot_ctx, ..
        } = err
        else {
            panic!("{err:?}, not DoesNotFit");
        };
        assert_eq!((slot_ctx, largest), (262_144, Some(99_328)));
        let calls = card.calls();
        let distinct: BTreeSet<u64> = calls.iter().copied().collect();
        assert_eq!(
            distinct.len(),
            calls.len(),
            "a context planned twice: {calls:?}"
        );
        let card = Card::holding(1000);
        let err = run(&card, Ask::Set { total: 8192 }, 1, TRAINED)
            .map(|c| c.slot_ctx)
            .expect_err("short");
        assert!(
            matches!(err, AskError::DoesNotFit { largest: None, .. }),
            "{err:?}"
        );
    }

    /// No slot and no position are refused before any plan.
    #[test]
    fn no_slot_and_no_position_plan_nothing() {
        let card = Card::holding(1 << 20);
        let err = run(&card, Ask::Default, 0, TRAINED)
            .map(|c| c.slot_ctx)
            .expect_err("no slot");
        assert_eq!(err, AskError::NoSlot);
        let err = run(&card, Ask::Set { total: 1 }, 2, TRAINED)
            .map(|c| c.slot_ctx)
            .expect_err("none");
        assert_eq!(err, AskError::NoPosition { total: 1, slots: 2 });
        assert!(card.calls().is_empty());
    }

    /// The line names the rule, the context, the slots, the total and the
    /// limit with its source; a fitted default adds its target and the
    /// bytes one step above.
    #[test]
    fn the_line_says_why() {
        let chosen = |rule| Chosen {
            slot_ctx: 65_536,
            slots: 1,
            total: 65_536,
            rule,
            limit: TRAINED,
            plan: (),
            capped: None,
        };
        assert_eq!(
            chosen(Rule::Set).line(),
            "ctx rule=set ctx=65536 slots=1 total=65536 limit=262144 (trained)"
        );
        assert_eq!(
            chosen(Rule::Target).line(),
            "ctx rule=target ctx=65536 slots=1 total=65536 limit=262144 (trained)"
        );
        assert_eq!(
            chosen(Rule::Fitted {
                from: 262_144,
                short: Short {
                    on: Side::Card,
                    need: 9,
                    room: 8,
                },
            })
            .line(),
            "ctx rule=fitted ctx=65536 slots=1 total=65536 limit=262144 (trained) from=262144 \
             card-short need=9 room=8"
        );
        assert_eq!(
            chosen(Rule::Fitted {
                from: 262_144,
                short: Short {
                    on: Side::Host,
                    need: 9,
                    room: 8,
                },
            })
            .line(),
            "ctx rule=fitted ctx=65536 slots=1 total=65536 limit=262144 (trained) from=262144 \
             host-short need=9 room=8"
        );
    }

    /// Violations read as a short card only when every one is a card or its
    /// shared pool over its bytes, the one past by most; a placement error
    /// only when it is a card's floor.
    #[test]
    fn only_a_card_over_its_bytes_reads_as_short() {
        let over = |total, limit| Violation::CardOver {
            card: "c".to_string(),
            total,
            limit,
        };
        assert_eq!(
            short_of(&[over(110, 100), over(150, 120)]),
            Some(Short {
                on: Side::Card,
                need: 150,
                room: 120
            })
        );
        let other = Violation::WrongCard {
            tensor: "t".to_string(),
            card: "c".to_string(),
        };
        assert_eq!(short_of(&[over(110, 100), other]), None);
        // A unified pool's shortage alone is short too: the cards, the host and
        // what sits beside them against the pool.
        let pool = Violation::PoolOver {
            cards: 70,
            host: 50,
            beside: 10,
            pool: 100,
        };
        assert_eq!(
            short_of(&[over(110, 100), pool]),
            Some(Short {
                on: Side::Card,
                need: 130,
                room: 100
            })
        );
        assert_eq!(short_of(&[]), None);
        let floor = PlacementError::CardBudgetFloor {
            card: "c".to_string(),
            budget: 90,
            floor: 120,
            dense: 1,
            kv: 1,
            context: 1,
            scratch: 1,
            reserves: 1,
            margin: 1,
            beside: 1,
        };
        assert_eq!(
            floor.card_short(),
            Some(Short {
                on: Side::Card,
                need: 120,
                room: 90
            })
        );
        assert_eq!(PlacementError::Experts("e".to_string()).card_short(), None);
        let pool = PlacementError::PoolBudget {
            rounds: 3,
            budget: 80,
            last: Box::new(PlacementError::Experts("e".to_string())),
            room: 40,
            floor: 70,
        };
        assert_eq!(
            pool.card_short(),
            Some(Short {
                on: Side::Host,
                need: 70,
                room: 40
            })
        );
        // A host need past the reading is short where the cards share the pool, and stops
        // where each card has memory of its own.
        let need = HostNeed {
            experts: 0,
            tables: 0,
            shadows: 0,
            reserves: 20,
            extra: 0,
            read_ahead: 15,
            arena: 0,
            cards: 90,
            os: 0,
            card_budget: false,
        };
        let host = |need| HostShort {
            need,
            available: 120,
            read: Box::new(HostRead::MemAvailable),
            floor: None,
        };
        assert_eq!(
            host(need).pool_short(),
            Some(Short {
                on: Side::Host,
                need: 125,
                room: 120
            })
        );
        assert_eq!(host(HostNeed { cards: 0, ..need }).pool_short(), None);
    }

    /// A family refusal that keeps the trait's `short` and carries a placement error.
    #[derive(Debug)]
    struct Family(PlacementError);

    impl PlanRefusal for Family {
        fn placement(&self) -> Option<&PlacementError> {
            Some(&self.0)
        }

        fn violations(&self) -> Option<&[Violation]> {
            None
        }
    }

    /// The NVMe tier's floor over the host room is a short host for every family, so an unset
    /// context steps down to the largest whose floor the room holds, and a set one that does not
    /// fit names the largest that does. The machine is the 12 GB card with 32 GB of RAM whose
    /// no-flag start was refused `no-fit` at the model's limit: its room 19,841,970,176 B, the
    /// floor's heaviest layer 380,108,800 B, and the floor's host terms 26,077,838,272 B at
    /// 1,048,576 positions beside 1,439,219,520 B at 32,768 (the plan lines of that start and of
    /// `--ctx-size 32768`); the terms between them are taken as linear in the positions, 24,255 B
    /// a position [derived], so the largest context under the room is 744,448 [derived]. The
    /// heaviest layer grows with the context too, so that is the optimistic end: the same
    /// machine's plan, measured through the start, chose 675,840 (cgroup `MemoryMax` and
    /// `BLOOMERY_CARD_MARGIN` on the RTX 5090, Qwen4-35B-A3B UD-IQ4_NL).
    /// FAIL-first: a `short` that reads the card and the K/V pages alone (the refusal ends the
    /// search at the target as a plan error, `Err(Plan)`).
    #[test]
    fn the_nvme_tier_floor_steps_an_unset_context_down_and_names_a_set_ones_largest() {
        const ROOM: u64 = 19_841_970_176;
        const HEAVY: u64 = 380_108_800;
        const STATE_32K: u64 = 1_439_219_520;
        const PER_POSITION: u64 = 24_255;
        let limit = Limit {
            positions: 1_048_576,
            source: "trained",
        };
        let plan = |c: u64| -> Result<Probe<u64>, Family> {
            let base = STATE_32K + PER_POSITION * c.saturating_sub(32_768);
            let floor = base + 3 * HEAVY;
            if floor <= ROOM {
                return Ok(Probe::Holds(c));
            }
            probe_of(Err(Family(PlacementError::HostRoomFloor {
                room: ROOM,
                floor,
                base,
                layer: HEAVY,
                need: floor + ROOM,
                arena: None,
            })))
        };
        let got = choose(Ask::Default, 1, limit, STEPS, plan).map_err(|e| format!("{e:?}"));
        let got = got.expect("the default steps down to a context the floor holds");
        assert_eq!(got.slot_ctx, 744_448);
        let Rule::Fitted { from, short } = got.rule else {
            panic!("not a fitted default");
        };
        assert_eq!((from, short.on, short.room), (1_048_576, Side::Host, ROOM));
        assert!(short.need > ROOM, "the step above is short by its floor");
        assert!(got.line().contains("from=1048576 host-short need="));
        let set = choose(Ask::Set { total: 1_048_576 }, 1, limit, STEPS, plan)
            .err()
            .expect("a set context over the floor is refused");
        assert!(
            matches!(
                set,
                AskError::DoesNotFit {
                    largest: Some(744_448),
                    short: Short { on: Side::Host, .. },
                    ..
                }
            ),
            "{}",
            match &set {
                AskError::DoesNotFit { largest, .. } => format!("largest {largest:?}"),
                other => format!("{other:?}"),
            }
        );
        let nowhere = |c: u64| -> Result<Probe<u64>, Family> {
            probe_of(Err(Family(PlacementError::HostRoomFloor {
                room: 1,
                floor: 2 + c,
                base: 1,
                layer: 1,
                need: 3 + c,
                arena: None,
            })))
        };
        let least = choose(Ask::Default, 1, limit, STEPS, nowhere)
            .err()
            .expect("no context holds");
        assert!(matches!(least, AskError::FloorShort { floor: 4096, .. }));
    }

    /// A refusal where not even the least context holds the host keeps the advice of the
    /// refusal it replaces ([`PlacementError::HostRoomFloor`]): free host memory, a placement
    /// whose cards hold more of the model, the room's reading and drift, and the lever that gives
    /// the room; and it says "fewer slots" only over more than one slot, since one slot has none
    /// to drop. The card's words stay the plain two. FAIL-first: the host's words as the card's
    /// (a one-slot load told to ask fewer slots, no word of host memory or
    /// `BLOOMERY_HOST_ROOM`).
    #[test]
    fn a_host_short_refusal_keeps_the_floors_advice_and_names_fewer_slots_over_one_only() {
        let floor = |slots: usize, on: Side| -> String {
            AskError::<String>::FloorShort {
                floor: 4096,
                slots,
                short: Short {
                    on,
                    need: 9,
                    room: 4,
                },
            }
            .to_string()
        };
        let drift = super::super::workstation::HOST_DRIFT;
        let host_advice = |fewer: &str| {
            format!(
                "free host memory, load by a placement whose cards hold more of the model, \
                 {fewer}or ask a smaller model file; a room read from the host is the reading \
                 less {drift} B, the host bytes the load's own start may take, and \
                 BLOOMERY_HOST_ROOM gives one"
            )
        };
        assert_eq!(
            floor(1, Side::Host),
            format!(
                "with --ctx unset, 1 slot(s) at 4096 positions, the least the default tries, \
                 take 9 bytes on a host that holds 4: {}",
                host_advice("")
            )
        );
        assert!(
            floor(2, Side::Host).ends_with(&format!(": {}", host_advice("ask fewer slots, "))),
            "{}",
            floor(2, Side::Host)
        );
        // A set context no slot holds says the same, after the floor it searched.
        let does_not_fit = |slots: usize| -> String {
            AskError::<String>::DoesNotFit {
                total: 1 << 20,
                slot_ctx: 1 << 20,
                slots,
                short: Short {
                    on: Side::Host,
                    need: 9,
                    room: 4,
                },
                largest: None,
                floor: 4096,
            }
            .to_string()
        };
        assert!(
            does_not_fit(1).ends_with(&format!(
                "not even 4096 positions a slot fit; {}",
                host_advice("")
            )),
            "{}",
            does_not_fit(1)
        );
        assert!(!does_not_fit(1).contains("fewer slots"));
        assert!(does_not_fit(3).contains("ask fewer slots, or ask a smaller model file"));
        // The card's words are the seats' gates' (`gate_qwen3_serve`, `gate_qwen38_serve`).
        assert!(
            floor(2, Side::Card)
                .ends_with("on a card that holds 4: ask fewer slots or a smaller model file"),
            "{}",
            floor(2, Side::Card)
        );
    }

    /// The K/V pages the host cannot hold are a short host at the pages' bytes and what the
    /// room leaves them, and only [`PlacementError::kv_host_short`] reads them: the card's and
    /// the host floor's readings leave them `None`, and [`PlanRefusal::base_short`] folds the
    /// reading in for every family. FAIL-first: the reading on the card's side, the bytes and
    /// the room swapped, or `card_short` taking the arm (the card's reading then names the
    /// pages' side as a card's).
    #[test]
    fn kv_pages_over_the_host_read_as_a_short_host() {
        let over = PlacementError::KvHostOverHost {
            lever: KvHost::Spill,
            bytes: 100,
            headroom: 40,
        };
        assert_eq!(
            over.kv_host_short(),
            Some(Short {
                on: Side::Host,
                need: 100,
                room: 40
            })
        );
        assert_eq!(over.card_short(), None);
        assert_eq!(over.host_floor_short(), None);
        assert_eq!(
            PlacementError::Experts("e".to_string()).kv_host_short(),
            None
        );
        let floor = PlacementError::KvHostFloor { floor: 7 };
        assert_eq!(floor.kv_host_short(), None);
    }

    /// The NVMe tier's host floor reads as a short host through `host_room_short` alone, at the
    /// numbers `host_floor_short` gives, and only where the floor carries the slots' and the
    /// context's terms: the arena's and the draft's floors are no context's, and the card's
    /// reading leaves it `None`. FAIL-first: the arm taking the arena's floors too, the room and
    /// the floor swapped, or the reading on the card's side.
    #[test]
    fn the_host_room_floor_reads_as_a_short_host_through_host_room_short_alone() {
        let floor = PlacementError::HostRoomFloor {
            room: 40,
            floor: 100,
            base: 60,
            layer: 20,
            need: 100,
            arena: None,
        };
        assert_eq!(
            floor.host_room_short(),
            Some(Short {
                on: Side::Host,
                need: 100,
                room: 40
            })
        );
        assert_eq!(floor.host_room_short(), floor.host_floor_short());
        assert_eq!(floor.card_short(), None);
        for no_context in [
            PlacementError::NvTierArena {
                arena: 9,
                room: 16,
                floor: 8,
            },
            PlacementError::DraftHostRoom { room: 8, draft: 9 },
            PlacementError::KvHostFloor { floor: 7 },
        ] {
            assert_eq!(no_context.host_room_short(), None, "{no_context:?}");
        }
    }

    /// `--parallel auto` counts the most slots whose plan holds a slot's
    /// context, up to its most, each count planned once; one short slot is
    /// `None`, and a seat's own refusal is the error. Mutants: a linear
    /// search past the short count (a count planned twice or above the
    /// fit), the most ignored (nine slots on a card that holds more).
    #[test]
    fn auto_counts_the_most_slots_that_hold() {
        const SLOT: u64 = 4096;
        let holds = |card: &Card, n: usize| {
            card.plan(n as u64 * SLOT)
                .map(|p| matches!(p, Probe::Holds(_)))
        };
        for fits in 0..=10u64 {
            let card = Card::holding(fits * SLOT);
            let got = most_slots(AUTO_MOST, |n| holds(&card, n)).expect("no refusal");
            let want = (fits > 0).then(|| fits.min(AUTO_MOST as u64) as usize);
            assert_eq!(got, want, "a card that holds {fits} slots");
            let mut calls = card.calls();
            let asked = calls.len();
            calls.sort_unstable();
            calls.dedup();
            assert_eq!(calls.len(), asked, "a count planned twice: {calls:?}");
            assert!(asked <= 4, "{asked} plans for {fits} slots");
            assert!(calls.iter().all(|&c| c <= AUTO_MOST as u64 * SLOT));
        }
        let refusing = Card {
            fails_at: Some(5 * SLOT),
            ..Card::holding(8 * SLOT)
        };
        assert_eq!(
            most_slots(AUTO_MOST, |n| holds(&refusing, n)),
            Err(format!("the seat's own refusal at {}", 5 * SLOT))
        );
        assert_eq!(most_slots(0, |n| holds(&refusing, n)), Ok(None));
    }
}
