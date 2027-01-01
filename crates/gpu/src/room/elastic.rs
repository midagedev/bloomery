//! The elastic expert tenant's common owner: experts are what the card gives
//! up when a later allocation does not fit and takes back when it has room.
//! A body with a residency machine offers the two moves through
//! [`ElasticBody`]; [`with_room`] runs an allocating operation, asks the
//! machine for the shortfall on a refusal and runs it once more; and
//! [`settle_to_margin`] is the move a load makes after its warm-up, once
//! every buffer serving uses exists: give back what the card holds past its
//! margin, or fill what it has free. [`super::kv::fit_rooms`] is the K/V
//! rooms' own entry: it takes back what the fill holds before a fit would
//! leave the card under its margin, then runs the same retry loop.
//!
//! [`give_back`] is the K/V rooms' sequence-end move: a reset that drops a sequence which demoted
//! experts for its pages restores them to the plan the K/V floor made
//! ([`GiveBackRule`]), once the rooms gave the pages past the floor back; the rule's hold is an
//! argument, and the body copies the restored slots' experts in ([`ElasticBody::seed_filled`]).
//!
//! Every give-back and every fill is counted ([`ElasticStats`]) and reported
//! to the caller ([`Elastic`]) so a binary prints it as a record line; a gate's
//! steady state after warm-up holds the give-back count at zero. Nothing here
//! names a model: a family implements the trait by naming its machine parts.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

pub use ::model::placement::elastic::{ElasticStats, LentRoom};
use ::model::placement::elastic::{GiveBackRule, fill_allowed, fill_slots};

use super::is_out_of_memory;
use super::kv::{FreedBytes, KvRoomBody};
use crate::host::swap::{FillPhases, ResetPhases};
use crate::{FreeBytes, Gpu, GpuError, Memory};

/// Whether a reset restores what the sequence it ends demoted for its K/V pages past the floor.
/// The default is [`KvGiveback::Off`]: a demoted pool stays demoted until the load is dropped
/// (the machine's own reset moves content to the seed and leaves the withdrawn slots withdrawn).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvGiveback {
    /// A reset leaves the pool as the sequence left it.
    #[default]
    Off,
    /// A reset gives the rooms' pages past the floor back, then restores the withdrawn expert
    /// slots to the plan the floor made and copies their experts in, as the seed holds them
    /// ([`GiveBackRule::RESET`]).
    Reset,
}

impl KvGiveback {
    /// The positions whose pages a reset keeps backed for the next sequence
    /// (`Room::settle_within`), on a load whose plan reserved `floor` of them: every one the
    /// sequence reached, or under [`KvGiveback::Reset`] the floor's. A sequence that `ran_short`
    /// (a growth of it was refused) keeps no more than the floor in either mode: the pages past
    /// it are what another slot lacks, and a kept page of an idle slot is one no other slot can
    /// take.
    pub(crate) fn keeps(self, floor: Option<usize>, ran_short: bool) -> usize {
        match self {
            _ if ran_short => floor.unwrap_or(0),
            KvGiveback::Off => usize::MAX,
            KvGiveback::Reset => floor.unwrap_or(usize::MAX),
        }
    }
}

/// Where one reset's wall went (`kv_giveback_phases`, read after the reset): each phase's
/// host wall and what it handled. A measurement kept beside the reset, never an input to it, and
/// reset to zero at the start of every reset: a phase the reset did not reach reads 0.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GivePhases {
    /// The stores' rings cleared.
    pub clear: Duration,
    /// The K/V rooms' pages given back: the wall, with the context synchronized first, and the
    /// device bytes unmapped.
    pub unmap: Duration,
    pub unmap_bytes: u64,
    /// The host tier's settling check.
    pub settle: Duration,
    /// The card read the restore stands on: the engine stream drained and the free bytes read.
    pub card_read: Duration,
    /// The withdrawn slots' pages backed again ([`ElasticBody::fill_expert_bytes`]): the wall of
    /// the call and the machine's own split of it.
    pub fill: Duration,
    pub fill_phases: FillPhases,
    /// The restored slots' experts copied in ([`ElasticBody::seed_filled`]): the wall of the call
    /// and the machine's reset split of it.
    pub seed: Duration,
    pub seed_phases: ResetPhases,
    /// The body's whole reset: `ChainBody::reset`'s wall and `ChainBody::reset_tail`'s.
    pub body: Duration,
}

impl GivePhases {
    /// The phases as `key=value` words for the seat's `kv_giveback reset` line: milliseconds to a
    /// tenth, counts and bytes whole. The `m_` words are the machine's reset (the seed copy), the
    /// `f_` words its fill.
    #[must_use]
    pub fn words(&self) -> String {
        let ms = |d: Duration| d.as_secs_f64() * 1e3;
        let (f, m) = (&self.fill_phases, &self.seed_phases);
        format!(
            "body_ms={:.1} clear_ms={:.1} unmap_ms={:.1} unmap_bytes={} settle_ms={:.1} \
             card_read_ms={:.1} fill_ms={:.1} f_plan_ms={:.1} f_check_ms={:.1} f_back_ms={:.1} \
             f_back_calls={} f_back_bytes={} f_commit_ms={:.1} seed_ms={:.1} m_drain_in_ms={:.1} \
             m_send_ms={:.1} m_sent={} m_copy_issue_ms={:.1} m_copy_drain_ms={:.1} m_drains={} \
             m_copies={} m_copy_bytes={} m_lane_read_ms={:.1} m_commit_ms={:.1} m_released={} \
             m_total_ms={:.1}",
            ms(self.body),
            ms(self.clear),
            ms(self.unmap),
            self.unmap_bytes,
            ms(self.settle),
            ms(self.card_read),
            ms(self.fill),
            ms(f.plan),
            ms(f.check),
            ms(f.back),
            f.back_calls,
            f.back_bytes,
            ms(f.commit),
            ms(self.seed),
            ms(m.drain_in),
            ms(m.send_back),
            m.sent,
            ms(m.copy_issue),
            ms(m.copy_drain),
            m.drains,
            m.copies,
            m.copy_bytes,
            ms(m.lane_read),
            ms(m.commit),
            m.released,
            ms(m.total),
        )
    }
}

/// The moves a load keeps for its debug ring: a server that never drains them holds this many.
const GIVE_BACK_RING: usize = 32;

/// The give-back's state on a load: the setting, the counters ([`ElasticStats`]: give-backs, fills,
/// bytes, the quiet-boundary clock the hold counts in, the boundaries a restore was held) and the
/// last [`GIVE_BACK_RING`] moves, oldest first.
#[derive(Debug, Default)]
pub struct GiveBackState {
    mode: KvGiveback,
    stats: ElasticStats,
    moves: VecDeque<Elastic>,
    /// Experts the restores' seeds copied onto the card, over the load's life.
    seeded: u64,
    /// Where the last reset's wall went.
    pub phases: GivePhases,
}

impl GiveBackState {
    #[must_use]
    pub fn mode(&self) -> KvGiveback {
        self.mode
    }

    pub fn set_mode(&mut self, mode: KvGiveback) {
        self.mode = mode;
    }

    #[must_use]
    pub fn stats(&self) -> ElasticStats {
        self.stats
    }

    pub fn stats_mut(&mut self) -> &mut ElasticStats {
        &mut self.stats
    }

    #[must_use]
    pub fn seeded(&self) -> u64 {
        self.seeded
    }

    pub fn add_seeded(&mut self, copies: u64) {
        self.seeded += copies;
    }

    pub fn push(&mut self, e: Elastic) {
        if self.moves.len() == GIVE_BACK_RING {
            self.moves.pop_front();
        }
        self.moves.push_back(e);
    }

    pub fn extend(&mut self, moves: impl IntoIterator<Item = Elastic>) {
        for e in moves {
            self.push(e);
        }
    }

    pub fn take_moves(&mut self) -> Vec<Elastic> {
        std::mem::take(&mut self.moves).into()
    }
}

/// A body whose expert stacks a residency machine can shrink and grow: the
/// give-back is [`KvRoomBody::free_expert_bytes`], the one the K/V rooms'
/// fit already asks for, so the two loops move the same experts the same way.
pub trait ElasticBody: KvRoomBody {
    /// At most `room` device bytes of withdrawn expert slots backed again
    /// (`SwapMachine::fill_bytes`): the same `k` slots on every machine layer,
    /// the largest that fits.
    ///
    /// # Errors
    ///
    /// The machine's refusal, or a body with no machine.
    fn fill_expert_bytes(&mut self, room: u64) -> Result<FilledBytes, GpuError>;

    /// The machine's layer count and the bytes one slot takes on it: the
    /// quantum's terms. `None` for a body with no machine.
    fn expert_quantum(&self) -> Option<(u64, u64)>;

    /// The experts a fill's slots hold: [`ElasticBody::fill_expert_bytes`] backs the slots'
    /// pages and the machine's capacity grows, and a body whose only way to put an expert in
    /// them is a bulk copy (the machine's reset to the grown seed) runs it here; a body whose
    /// rule promotes into the slots by its own flips leaves the default, which does nothing.
    /// Called once, after a fill that restored at least one slot, by [`give_back`] (the K/V
    /// rooms' reset give-back: the inkling2 body's `Body::reset_tail` through
    /// `give_back_at_reset`); the quiet-boundary fill ([`settle_to_margin`]) does not call it.
    ///
    /// # Errors
    ///
    /// The machine's refusal; the slots were restored and not seeded, which breaks the machine
    /// as every error after a first change does.
    fn seed_filled(&mut self) -> Result<(), GpuError> {
        Ok(())
    }

    /// The slots the machine has withdrawn on every layer it holds stacks of:
    /// the fewest over those layers, which is what one fill can restore a
    /// layer. 0 for a body with no machine or nothing withdrawn.
    fn withdrawn_slots(&self) -> usize;

    /// The most slots any one layer has withdrawn: what is left to restore somewhere. It
    /// differs from [`ElasticBody::withdrawn_slots`] (the fewest) only while the layers differ,
    /// after a release that failed part way; a reset's give-back reads this one for whether it
    /// is due and for what a restore leaves, so a layer that still holds a withdrawn slot is
    /// never reported whole because another holds none. The default is the fewest.
    fn withdrawn_most(&self) -> usize {
        self.withdrawn_slots()
    }

    /// Why a reset's give-back must not run now, `None` when it may: a body whose host tier is
    /// poisoned (a refusal the model lifts only after the body's reset) holds the machine as it
    /// stands. [`give_back`] holds the restore with this reason and touches nothing.
    fn blocked(&self) -> Option<String> {
        None
    }

    /// The counters this body's moves are tallied in.
    fn elastic_stats(&mut self) -> &mut ElasticStats;

    /// The moves made where no caller had a record to print them
    /// ([`KvRoomBody::gave_back`], a K/V fit's give-back), oldest first,
    /// emptied by the call.
    fn take_moves(&mut self) -> Vec<Elastic>;
}

/// What a fill backed: slots a layer, their device bytes, layers filled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FilledBytes {
    pub bytes: u64,
    pub slots: usize,
    pub layers: usize,
}

/// Why a settle held when the free bytes above the margin hold no whole quantum past the
/// keep: the common case of a card that is full enough, which a quiet boundary does not print.
pub const HELD_NO_QUANTUM: &str = "the free bytes above the margin hold no quantum past the keep";

/// One move of the tenant, reported to the caller for its record line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Elastic {
    /// Expert bytes given back at `site` so `asked` bytes could be made.
    GiveBack {
        site: &'static str,
        asked: u64,
        freed: FreedBytes,
    },
    /// Withdrawn slots filled from `free` bytes above `margin`, by the settle
    /// at `site`.
    Fill {
        site: &'static str,
        boundary: u64,
        free: u64,
        margin: u64,
        filled: FilledBytes,
    },
    /// Nothing moved at the settle at `site`, and why (a quiet settle is not a failure).
    Held { site: &'static str, why: String },
}

impl Elastic {
    /// Where the move was made, or held.
    #[must_use]
    pub fn site(&self) -> &'static str {
        match self {
            Elastic::GiveBack { site, .. }
            | Elastic::Fill { site, .. }
            | Elastic::Held { site, .. } => site,
        }
    }
}

/// The site of the move that gives the experts back the card room they lent the K/V planes
/// ([`LentRoom`]).
pub const LENT_SITE: &str = "lent";

/// Default minimum bytes asked of an elastic residency machine when a lazy
/// non-K/V card allocation (a CUDA graph instantiation, a pass head, or a
/// best-logits buffer) runs out of card memory.
pub const CARD_ROOM_ASK: u64 = 64 << 20;

/// Whether `e` is the CUDA driver's out-of-memory error for want of the card's memory (for example
/// from `cuGraphInstantiateWithFlags`, `cuGraphUpload`, or `cuMemAlloc`). A call that does not say
/// whose memory ran out is taken for the card's, which most are. A refused buffer of the host's
/// page-locked memory ([`Memory::Host`]) is not the card's: no card byte given back cures it, so
/// it stays the error it is, which says whose memory it was.
#[must_use]
pub(crate) fn is_driver_oom(e: &GpuError) -> bool {
    match e {
        GpuError::Driver { source, .. } => is_out_of_memory(source),
        GpuError::NoBuffer { memory, .. } => match memory {
            Memory::Card | Memory::Unsaid => true,
            Memory::Host => false,
        },
        _ => false,
    }
}

/// The driver's refusal `source` of `bytes` of the card's memory to the entry point `what`, whose
/// context is current on the thread: out of memory is [`GpuError::NoBuffer`] with what the card
/// and the host have left, read now; any other refusal is the driver's error as it is.
/// [`is_card_oom`] and [`is_driver_oom`] know the first as the card's out-of-memory.
#[must_use]
pub(crate) fn no_buffer(
    what: &'static str,
    bytes: Option<usize>,
    source: cuda_core::DriverError,
) -> GpuError {
    match is_out_of_memory(&source) {
        true => refused(what, Memory::Card, bytes, source, left),
        false => GpuError::from(source),
    }
}

/// [`no_buffer`] of the host's memory, `bytes` of it page-locked for the card: the driver refuses
/// it with the card's own code, so the allocation says whose memory it was, and [`is_card_oom`]
/// and [`is_driver_oom`] do not take it for the card's. Any other refusal is the driver's error
/// with `what` as its call.
#[must_use]
pub(crate) fn no_pinned(
    what: &'static str,
    bytes: usize,
    source: cuda_core::DriverError,
) -> GpuError {
    match is_out_of_memory(&source) {
        true => refused(what, Memory::Host, Some(bytes), source, left),
        false => GpuError::Driver {
            op: Some(what),
            source,
        },
    }
}

/// What the card whose context is current on the thread and the host have left now.
fn left() -> FreeBytes {
    FreeBytes {
        card: crate::current_mem_info().ok().map(|(free, _)| free),
        host: os::host_memory().ok().map(|m| m.available_bytes),
    }
}

/// A refusal of `memory` over `left`, the reading of what there is.
fn refused(
    what: &'static str,
    memory: Memory,
    bytes: Option<usize>,
    source: cuda_core::DriverError,
    left: impl FnOnce() -> FreeBytes,
) -> GpuError {
    GpuError::NoBuffer {
        what,
        name: None,
        memory,
        bytes,
        free: left(),
        source,
    }
}

/// `e`, the error of the part `part` of a load, by name where it is the driver's memory running out
/// with no buffer named: a part's caches, scratch and graphs are allocated at many sites, some of
/// them cuda-core's own calls, so what no site named is at least named by its part, and said to be
/// the card's or the host's only where the site said so. Any other error, and one that names its
/// buffer, is returned as it is.
#[must_use]
pub(crate) fn load_oom(what: &'static str, part: &str, e: GpuError) -> GpuError {
    match e {
        GpuError::Driver { op, source } if is_out_of_memory(&source) => {
            refused(op.unwrap_or(what), Memory::Unsaid, None, source, left).for_buffer(part)
        }
        e @ GpuError::NoBuffer { .. } => e.for_buffer(part),
        other => other,
    }
}

/// Whether `e` is the card's own memory running out: a room's named refusal
/// on a card-class room, or the driver's out-of-memory on a plain allocation
/// of anything but the host's page-locked memory.
#[must_use]
pub fn is_card_oom(e: &GpuError) -> bool {
    matches!(e, GpuError::NoRoom { spill: false, .. }) || is_driver_oom(e)
}

/// Free at least `want` device bytes of elastic expert stacks so a non-K/V
/// card allocation at `site` (a lazy CUDA graph instantiation, an output head,
/// or a best-logits buffer) can fit, tallying the give-back in `body`'s
/// elastic counters and passing the [`Elastic::GiveBack`] record to `on_move`.
/// Returns `Ok(false)` when `body` holds no residency machine
/// (`expert_quantum().is_none()`), leaving the original allocation error to
/// stand; `Ok(true)` once bytes were freed.
///
/// # Errors
///
/// The residency machine's refusal when freeing `want` bytes fails.
pub fn free_for_card<B: ElasticBody>(
    body: &mut B,
    site: &'static str,
    want: u64,
    on_move: impl FnOnce(&mut B, Elastic),
) -> Result<bool, GpuError> {
    if body.expert_quantum().is_none() {
        return Ok(false);
    }
    let freed = body.free_expert_bytes(want)?;
    body.elastic_stats().gave_back(freed.bytes);
    on_move(
        body,
        Elastic::GiveBack {
            site,
            asked: want,
            freed,
        },
    );
    Ok(true)
}

/// `op` on `body`, once more after the machine gave `ask` bytes back when
/// the first run ran out of card memory ([`is_card_oom`]); `site`
/// names the allocation for the record and the refusal. A second refusal, a
/// refusing machine or none is the first refusal, noting what was freed.
/// Never inside a capture or an open prompt call (the machine refuses the
/// give-back by name there and names the next boundary). `report` receives
/// the give-back, when one ran, for the caller's record line.
///
/// # Errors
///
/// As above; an error of `op` that is not the card's memory is returned as it
/// is.
pub fn with_room<B: ElasticBody, T>(
    body: &mut B,
    site: &'static str,
    ask: u64,
    mut op: impl FnMut(&mut B) -> Result<T, GpuError>,
    mut report: impl FnMut(Elastic),
) -> Result<T, GpuError> {
    let first = match op(body) {
        Ok(t) => return Ok(t),
        Err(e) if is_card_oom(&e) => e,
        Err(e) => return Err(e),
    };
    let freed = match body.free_expert_bytes(ask) {
        Ok(f) => f,
        Err(e) => {
            return Err(GpuError::shape(
                B::WHAT,
                format!(
                    "{site}: {ask} B would not fit ({first}) and the residency machine freed 0 B \
                     of it: {e}"
                ),
            ));
        }
    };
    body.elastic_stats().gave_back(freed.bytes);
    report(Elastic::GiveBack {
        site,
        asked: ask,
        freed,
    });
    op(body).map_err(|e| {
        GpuError::shape(
            B::WHAT,
            format!(
                "{site}: {ask} B would not fit after the residency machine freed {} B of expert \
                 stacks ({} slots a layer over {} layers): {e}",
                freed.bytes, freed.slots, freed.layers
            ),
        )
    })
}

/// The card settled to its margin once every buffer serving uses exists
/// (after the warm-up, and at a quiet residency boundary): with `free` card
/// bytes and a `margin` to keep, a card below the margin gives the shortfall
/// back (`site` names the settle) and a card above it fills the withdrawn
/// slots the room past the margin and the keep allows
/// (`placement::elastic::fill_slots`), the fill held for the boundaries
/// after a give-back (`fill_allowed`), on the body's own boundary clock
/// ([`ElasticStats::boundary`]). The move, or why none ran, goes to `report`
/// and the counters; the card counts as read ([`ElasticStats::settled`]).
///
/// # Errors
///
/// The machine's refusal of a give-back the margin needs (a fill that is
/// refused is reported, not an error: the card keeps what it has).
pub fn settle_to_margin<B: ElasticBody>(
    body: &mut B,
    site: &'static str,
    free: u64,
    margin: u64,
    mut report: impl FnMut(Elastic),
) -> Result<(), GpuError> {
    body.elastic_stats().settled();
    if free < margin {
        let want = margin - free;
        let freed = body.free_expert_bytes(want)?;
        body.elastic_stats().gave_back(freed.bytes);
        report(Elastic::GiveBack {
            site,
            asked: want,
            freed,
        });
        return Ok(());
    }
    let Some((layers, slot_bytes)) = body.expert_quantum() else {
        report(Elastic::Held {
            site,
            why: "no residency machine".to_owned(),
        });
        return Ok(());
    };
    let stats = *body.elastic_stats();
    if !fill_allowed(stats.boundary, stats.last_give_back) {
        report(Elastic::Held {
            site,
            why: "a give-back ran within the fill's hold".to_owned(),
        });
        return Ok(());
    }
    let slots = fill_slots(free, margin, layers, slot_bytes, usize::MAX);
    if slots == 0 {
        report(Elastic::Held {
            site,
            why: HELD_NO_QUANTUM.to_owned(),
        });
        return Ok(());
    }
    let room = (slots as u64).saturating_mul(layers.saturating_mul(slot_bytes));
    match body.fill_expert_bytes(room) {
        Ok(filled) => {
            if filled.slots > 0 {
                body.elastic_stats().filled(filled.bytes);
            }
            report(Elastic::Fill {
                site,
                boundary: stats.boundary,
                free,
                margin,
                filled,
            });
        }
        Err(e) => report(Elastic::Held {
            site,
            why: format!("the residency machine refused the fill: {e}"),
        }),
    }
    Ok(())
}

/// Whether a reset has something to give back: a layer holds a withdrawn slot and `rule`'s
/// hold after the last give-back is over. False costs nothing: the caller reads no card and
/// syncs no stream.
pub fn give_back_due<B: ElasticBody>(body: &mut B, rule: GiveBackRule) -> bool {
    let withdrawn = body.withdrawn_most();
    rule.due(body.elastic_stats(), withdrawn)
}

/// The give-back of a sequence's end (`site` names the reset): the withdrawn slots `rule`
/// allows restored from `free` card bytes less `keep` (the plan's own unbacked pages, which
/// the next sequence backs), the rooms having given their pages past the floor back first.
/// The slots the room holds are backed ([`ElasticBody::fill_expert_bytes`]) and their experts
/// copied in ([`ElasticBody::seed_filled`]), and the move goes to `report` and the counters
/// ([`Elastic::Fill`], `margin` carrying `keep`). A room that holds no slot, a machine that
/// refuses the restore (unchanged) and a restore that leaves slots withdrawn are
/// [`Elastic::Held`] with the numbers, counted in [`ElasticStats::held`]: the card keeps the
/// plan it has and says why, never a pool that looks whole and is not (what a restore leaves
/// withdrawn is read as the most any layer holds, [`ElasticBody::withdrawn_most`]). A body that
/// is [`ElasticBody::blocked`] is held the same way before anything is read or moved.
///
/// The driver may report a page free that it does not hand out. A restore refused for memory (the
/// machine unchanged) is asked once more with one slot a layer less.
///
/// # Errors
///
/// The seed's failure after a restore: the slots are backed and hold no expert.
pub fn give_back<B: ElasticBody>(
    body: &mut B,
    site: &'static str,
    (free, keep): (u64, u64),
    rule: GiveBackRule,
    mut report: impl FnMut(Elastic),
) -> Result<(), GpuError> {
    body.elastic_stats().settled();
    let withdrawn = body.withdrawn_most();
    if let Some(why) = body.blocked() {
        body.elastic_stats().held();
        report(Elastic::Held {
            site,
            why: format!("{why} ({withdrawn} slots a layer withdrawn)"),
        });
        return Ok(());
    }
    let room = rule.room(free, keep);
    if room == 0 {
        body.elastic_stats().held();
        report(Elastic::Held {
            site,
            why: format!(
                "the card holds {free} B free and the floor's pages keep {keep} B: no byte for a \
                 slot ({withdrawn} slots a layer withdrawn)"
            ),
        });
        return Ok(());
    }
    let mut tried = body.fill_expert_bytes(room);
    if let (Err(e), Some((layers, slot))) = (&tried, body.expert_quantum())
        && is_driver_oom(e)
        && room > layers.saturating_mul(slot)
    {
        tried = body.fill_expert_bytes(room - layers * slot);
    }
    let filled = match tried {
        Ok(f) => f,
        Err(e) => {
            body.elastic_stats().held();
            report(Elastic::Held {
                site,
                why: format!("the residency machine refused the restore of {room} B: {e}"),
            });
            return Ok(());
        }
    };
    if filled.slots == 0 {
        body.elastic_stats().held();
        report(Elastic::Held {
            site,
            why: format!(
                "{room} B hold no whole slot of the {withdrawn} withdrawn ({} on every layer)",
                body.withdrawn_slots()
            ),
        });
        return Ok(());
    }
    body.seed_filled()?;
    let boundary = body.elastic_stats().boundary;
    body.elastic_stats().filled(filled.bytes);
    report(Elastic::Fill {
        site,
        boundary,
        free,
        margin: keep,
        filled,
    });
    let left = body.withdrawn_most();
    if left > 0 {
        body.elastic_stats().held();
        report(Elastic::Held {
            site,
            why: format!(
                "{} of {withdrawn} slots a layer restored by {room} B: {left} stay withdrawn",
                filled.slots
            ),
        });
    }
    Ok(())
}

/// Common `reset_tail` runner for a body with K/V rooms and a residency machine: ticks the
/// quiet-boundary clock, checks [`give_back_due`] under [`GiveBackRule::RESET`], drains the
/// engine stream and reads the card's free bytes, runs [`give_back`], and hands the card-read
/// duration and moves back to the body's [`GiveBackState`]. Costs nothing (no sync, no driver
/// read) when nothing is withdrawn.
///
/// # Errors
///
/// The card's free bytes unreadable, and the seed's failure after a restore.
pub fn give_back_at_reset<B: ElasticBody>(
    body: &mut B,
    gpu: &Gpu,
    keep: u64,
    on_read: impl FnOnce(&mut B, Duration),
    on_moves: impl FnOnce(&mut B, Vec<Elastic>),
) -> Result<(), GpuError> {
    body.elastic_stats().tick();
    if !give_back_due(body, GiveBackRule::RESET) {
        return Ok(());
    }
    let t = Instant::now();
    gpu.stream().synchronize()?;
    let (free, _) = gpu.mem_info()?;
    on_read(body, t.elapsed());
    let mut moved = Vec::new();
    let done = give_back(
        body,
        "reset",
        (free as u64, keep),
        GiveBackRule::RESET,
        |e| {
            moved.push(e);
        },
    );
    on_moves(body, moved);
    done
}

#[cfg(test)]
mod tests {
    use super::*;
    use ::model::placement::elastic::FILL_HOLD;

    struct Body {
        calls: Vec<String>,
        refuse: usize,
        machine: bool,
        stats: ElasticStats,
        quantum: Option<(u64, u64)>,
        withdrawn: usize,
        /// Slots a fill restores a layer (0: the room holds none), and whether it is refused.
        fills: usize,
        fill_refused: bool,
        /// Fills the driver still refuses for memory.
        fill_ooms: usize,
        seeded: usize,
        /// Slots the layer that withdrew the most holds beyond the fewest (`withdrawn`): the
        /// layers differ after a release that failed part way.
        extra: usize,
        /// Why a reset's give-back must wait ([`ElasticBody::blocked`]).
        blocked: Option<String>,
    }

    fn oom() -> GpuError {
        GpuError::NoRoom {
            what: "test rooms",
            detail: "a fit".to_owned(),
            source: Box::new(GpuError::state("test", "refused")),
            asked: 10,
            free: Some(3),
            page: 4,
            spill: false,
        }
    }

    fn driver_oom() -> GpuError {
        GpuError::Driver {
            op: Some("cuMemCreate"),
            source: cuda_core::DriverError(cuda_core::sys::cudaError_enum_CUDA_ERROR_OUT_OF_MEMORY),
        }
    }

    impl KvRoomBody for Body {
        const WHAT: &'static str = "test body";

        fn fit_each(&mut self, _pos: usize, _through: usize) -> Result<(), GpuError> {
            Ok(())
        }

        fn asks(&self, _through: usize) -> usize {
            0
        }

        fn free_expert_bytes(&mut self, want: u64) -> Result<FreedBytes, GpuError> {
            self.calls.push(format!("free {want}"));
            if !self.machine {
                return Err(GpuError::state("test", "no machine"));
            }
            Ok(FreedBytes {
                bytes: want,
                slots: 1,
                layers: 3,
            })
        }
    }

    impl ElasticBody for Body {
        fn fill_expert_bytes(&mut self, room: u64) -> Result<FilledBytes, GpuError> {
            self.calls.push(format!("fill {room}"));
            if self.fill_refused {
                return Err(GpuError::state("test", "a prompt call is open"));
            }
            if self.fill_ooms > 0 {
                self.fill_ooms -= 1;
                return Err(driver_oom());
            }
            let slots = self.fills.min(self.withdrawn);
            self.withdrawn -= slots;
            Ok(FilledBytes {
                bytes: room,
                slots,
                layers: 3,
            })
        }

        fn seed_filled(&mut self) -> Result<(), GpuError> {
            self.calls.push("seed".to_owned());
            self.seeded += 1;
            Ok(())
        }

        fn expert_quantum(&self) -> Option<(u64, u64)> {
            self.quantum
        }

        fn withdrawn_slots(&self) -> usize {
            self.withdrawn
        }

        fn withdrawn_most(&self) -> usize {
            self.withdrawn + self.extra
        }

        fn blocked(&self) -> Option<String> {
            self.blocked.clone()
        }

        fn elastic_stats(&mut self) -> &mut ElasticStats {
            &mut self.stats
        }

        fn take_moves(&mut self) -> Vec<Elastic> {
            Vec::new()
        }
    }

    fn body(refuse: usize, machine: bool) -> Body {
        Body {
            calls: Vec::new(),
            refuse,
            machine,
            stats: ElasticStats::default(),
            quantum: Some((3, 100)),
            withdrawn: 4,
            fills: 1,
            fill_refused: false,
            fill_ooms: 0,
            seeded: 0,
            extra: 0,
            blocked: None,
        }
    }

    fn op(b: &mut Body) -> Result<(), GpuError> {
        b.calls.push("op".to_owned());
        if b.refuse > 0 {
            b.refuse -= 1;
            return Err(oom());
        }
        Ok(())
    }

    /// The retry order: op, the machine asked for the bytes, op once more; the give-back counted
    /// and reported with its site.
    ///
    /// FAIL-first: a loop that skips the second `op` ends with two calls and the first assertion
    /// goes red; one that forgets the counter leaves `give_backs` at 0.
    #[test]
    fn a_refused_op_asks_the_machine_once_and_runs_again() {
        let mut b = body(1, true);
        let mut seen = Vec::new();
        with_room(&mut b, "slot", 11, op, |e| seen.push(e)).expect("the second op holds");
        assert_eq!(b.calls, ["op", "free 11", "op"]);
        assert_eq!(b.stats.give_backs, 1);
        assert_eq!(b.stats.give_back_bytes, 11);
        assert!(matches!(
            seen.as_slice(),
            [Elastic::GiveBack {
                site: "slot",
                asked: 11,
                ..
            }]
        ));
    }

    /// An error that is not the card's memory is returned as it is, the machine not asked.
    #[test]
    fn another_error_is_not_retried() {
        let mut b = body(0, true);
        let e = with_room(
            &mut b,
            "slot",
            11,
            |_| Err::<(), _>(GpuError::state("test", "a shape")),
            |_| {},
        )
        .expect_err("the error stands");
        assert!(e.to_string().contains("a shape"), "{e}");
        assert!(b.calls.is_empty());
    }

    /// The host's page-locked memory running out gives no expert back: the error stands as it is,
    /// says it was the host's, and the machine is not asked.
    ///
    /// FAIL-first: an `is_driver_oom` that takes every `NoBuffer` calls `free 11` and runs the op
    /// again, and the error says 11 B of the card's would not fit.
    #[test]
    fn a_host_refusal_gives_no_expert_back() {
        let mut b = body(0, true);
        let pinned = |b: &mut Body| {
            b.calls.push("op".to_owned());
            let full = cuda_core::sys::cudaError_enum_CUDA_ERROR_OUT_OF_MEMORY;
            Err::<(), _>(no_pinned(
                "cuMemAllocHost (the best logits)",
                4096,
                cuda_core::DriverError(full),
            ))
        };
        let e = with_room(&mut b, "best", 11, pinned, |_| {}).expect_err("the host's refusal");
        assert_eq!(b.calls, ["op"], "{e}");
        assert_eq!(b.stats.give_backs, 0);
        assert!(
            e.to_string()
                .starts_with("cuMemAllocHost (the best logits): no page-locked host memory"),
            "{e}"
        );
    }

    /// A second refusal and a refusing machine are the named refusal, each noting what the
    /// machine did and the site.
    #[test]
    fn a_second_refusal_and_a_refusing_machine_are_named() {
        let mut twice = body(2, true);
        let e = with_room(&mut twice, "batch", 11, op, |_| {}).expect_err("two refusals");
        assert!(
            e.to_string().contains("batch: 11 B would not fit after"),
            "{e}"
        );
        assert!(e.to_string().contains("freed 11 B"), "{e}");
        let mut none = body(1, false);
        let e = with_room(&mut none, "batch", 11, op, |_| {}).expect_err("no machine");
        assert!(e.to_string().contains("freed 0 B"), "{e}");
        assert_eq!(none.stats.give_backs, 0);
    }

    /// A settle below the margin gives the shortfall back and marks the boundary; one above it
    /// fills what the room past the margin and the keep allows, in whole quanta; one within the
    /// hold after a give-back holds.
    ///
    /// FAIL-first: a settle that fills below the margin shows `fill` in the first calls; one
    /// that ignores the keep fills 12 quanta, not 10.
    #[test]
    fn a_settle_gives_back_below_the_margin_and_fills_above_it() {
        let mut b = body(0, true);
        let mut seen = Vec::new();
        settle_to_margin(&mut b, "warm", 90, 100, |e| seen.push(e)).expect("the give-back");
        assert_eq!(b.calls, ["free 10"]);
        assert_eq!(b.stats.last_give_back, Some(0));
        let mut b = body(0, true);
        settle_to_margin(&mut b, "warm", 100 + 12 * 300, 100, |e| seen.push(e)).expect("the fill");
        assert_eq!(b.calls, [format!("fill {}", 10 * 300)]);
        assert_eq!(b.stats.fills, 1);
        let mut held = body(0, true);
        held.stats.boundary = 6;
        held.stats.last_give_back = Some(5);
        settle_to_margin(&mut held, "warm", 100 + 12 * 300, 100, |e| seen.push(e))
            .expect("the hold");
        assert!(held.calls.is_empty());
        assert!(matches!(seen.last(), Some(Elastic::Held { .. })));
    }

    /// A reset's give-back restores at the boundary the demotion was made at (the rule's hold
    /// is the argument, 0), asks the room the card holds past the floor's keep, copies the
    /// restored experts in after the fill, and counts and reports the move with its keep.
    ///
    /// FAIL-first: a give-back that waits `FILL_HOLD` (the const for the rule's hold) restores
    /// nothing on the first assertion; one that skips `seed_filled` shows no `seed` call.
    #[test]
    fn a_reset_give_back_fills_at_once_and_seeds_the_slots() {
        let mut b = body(0, true);
        b.fills = 4;
        b.stats.tick();
        b.stats.gave_back(1_000);
        b.stats.tick();
        assert!(
            give_back_due(&mut b, GiveBackRule::RESET),
            "no hold after the demotion"
        );
        let mut seen = Vec::new();
        give_back(&mut b, "reset", (5_000, 800), GiveBackRule::RESET, |e| {
            seen.push(e)
        })
        .expect("the give-back");
        assert_eq!(b.calls, ["fill 4200", "seed"]);
        assert_eq!(
            (b.stats.fills, b.stats.fill_bytes, b.stats.held),
            (1, 4_200, 0)
        );
        assert_eq!(b.withdrawn, 0);
        assert!(matches!(
            seen.as_slice(),
            [Elastic::Fill {
                site: "reset",
                boundary: 2,
                free: 5_000,
                margin: 800,
                ..
            }]
        ));
        let held = GiveBackRule {
            hold: FILL_HOLD,
            ..GiveBackRule::RESET
        };
        let mut c = body(0, true);
        c.stats.tick();
        c.stats.gave_back(1_000);
        c.stats.tick();
        assert!(
            !give_back_due(&mut c, held),
            "a hold of FILL_HOLD waits for the 16th reset"
        );
    }

    /// A room that holds no byte past the keep, a restore the machine refuses and a restore of
    /// some slots only are held with the numbers, counted, the pool never reported whole; a
    /// refused restore seeds nothing.
    ///
    /// FAIL-first: a give-back that seeds after a refusal shows `seed` in the second calls; one
    /// that does not report the slots left withdrawn leaves the last report out.
    #[test]
    fn a_reset_give_back_that_cannot_restore_says_why_and_keeps_the_plan() {
        let mut none = body(0, true);
        let mut seen = Vec::new();
        give_back(&mut none, "reset", (700, 800), GiveBackRule::RESET, |e| {
            seen.push(e)
        })
        .expect("held");
        assert!(none.calls.is_empty(), "no byte past the keep: no fill");
        assert_eq!(none.stats.held, 1);
        assert!(matches!(
            seen.as_slice(),
            [Elastic::Held { why, .. }] if why.contains("keep 800 B")
        ));
        let mut refused = body(0, true);
        refused.fill_refused = true;
        seen.clear();
        give_back(
            &mut refused,
            "reset",
            (5_000, 800),
            GiveBackRule::RESET,
            |e| seen.push(e),
        )
        .expect("held");
        assert_eq!(refused.calls, ["fill 4200"]);
        assert_eq!(
            (refused.seeded, refused.stats.held, refused.stats.fills),
            (0, 1, 0)
        );
        assert!(matches!(
            seen.as_slice(),
            [Elastic::Held { why, .. }] if why.contains("a prompt call is open")
        ));
        let mut some = body(0, true);
        some.fills = 3;
        seen.clear();
        give_back(&mut some, "reset", (5_000, 800), GiveBackRule::RESET, |e| {
            seen.push(e)
        })
        .expect("a partial");
        assert_eq!(
            (
                some.withdrawn,
                some.seeded,
                some.stats.fills,
                some.stats.held
            ),
            (1, 1, 1, 1)
        );
        assert!(matches!(
            seen.as_slice(),
            [Elastic::Fill { .. }, Elastic::Held { why, .. }] if why.contains("1 stay withdrawn")
        ));
        let mut empty = body(0, true);
        empty.fills = 0;
        seen.clear();
        give_back(
            &mut empty,
            "reset",
            (5_000, 800),
            GiveBackRule::RESET,
            |e| seen.push(e),
        )
        .expect("held");
        assert_eq!((empty.seeded, empty.stats.held), (0, 1));
        assert!(matches!(
            seen.as_slice(),
            [Elastic::Held { why, .. }] if why.contains("no whole slot")
        ));
    }

    /// A restore the driver refuses for memory is asked once more with a slot a layer less, and what that
    /// restores is seeded. Refused again, or where the room is one slot a layer, it is held.
    ///
    /// FAIL-first: a give-back that asks once holds the first case.
    #[test]
    fn a_restore_out_of_memory_is_asked_again_with_a_slot_a_layer_less() {
        for (ooms, free, calls, fills, held) in [
            (1, 5_000, &["fill 4200", "fill 3900", "seed"][..], 1, 1),
            (2, 5_000, &["fill 4200", "fill 3900"][..], 0, 1),
            (1, 1_100, &["fill 300"][..], 0, 1),
        ] {
            let mut b = body(0, true);
            b.fill_ooms = ooms;
            b.fills = 3;
            let mut seen = Vec::new();
            give_back(&mut b, "cut", (free, 800), GiveBackRule::RESET, |e| {
                seen.push(e)
            })
            .expect("the give-back");
            assert_eq!(b.calls, calls, "{ooms} refusals");
            assert_eq!((b.stats.fills, b.stats.held), (fills, held), "{ooms}");
            assert!(matches!(seen.last(), Some(Elastic::Held { .. })));
        }
    }

    /// One reset of the give-back as the body runs it: the boundary ticks, a restore that is due
    /// runs ([`give_back_due`], [`give_back`]), the moves go to the returned list.
    fn reset_once(b: &mut Body, free: u64) -> Vec<Elastic> {
        let mut seen = Vec::new();
        b.stats.tick();
        if give_back_due(b, GiveBackRule::RESET) {
            give_back(b, "reset", (free, 800), GiveBackRule::RESET, |e| {
                seen.push(e)
            })
            .expect("the give-back");
        }
        seen
    }

    /// A long request, a reset, a second long request and a reset: each long request demotes
    /// (the K/V fit's give-back stamps the counters, `withdrawn` rises), each reset restores
    /// the pool at once and seeds it, and the counters add up over the cycles; a reset right
    /// after a reset has nothing withdrawn and reads no card, fills nothing and holds nothing.
    ///
    /// FAIL-first: a give-back that fills once only (a hold the first fill leaves standing)
    /// ends the second cycle on `fills` 1; one that is due with nothing withdrawn calls `fill`
    /// in the reset twice; a seed that is skipped on the second cycle leaves `seed` out.
    #[test]
    fn every_long_request_is_restored_by_its_reset_and_a_second_reset_restores_nothing() {
        let mut b = body(0, true);
        b.fills = 4;
        b.withdrawn = 0;
        for cycle in 1..=2u64 {
            b.withdrawn = 4;
            b.stats.gave_back(1_000);
            let seen = reset_once(&mut b, 5_000);
            assert_eq!(b.withdrawn, 0, "cycle {cycle}: the reset restored the pool");
            assert_eq!(
                (b.stats.fills, b.stats.fill_bytes, b.stats.held, b.seeded),
                (cycle, cycle * 4_200, 0, cycle as usize),
                "cycle {cycle}"
            );
            assert!(matches!(
                seen.as_slice(),
                [Elastic::Fill { site: "reset", .. }]
            ));
            let calls = b.calls.len();
            let again = reset_once(&mut b, 5_000);
            assert!(
                again.is_empty(),
                "cycle {cycle}: a second reset has nothing to restore"
            );
            assert_eq!(b.calls.len(), calls, "cycle {cycle}: no fill and no seed");
            assert_eq!(
                b.stats.held, 0,
                "cycle {cycle}: nothing was due, nothing is held"
            );
        }
        assert_eq!(b.calls, ["fill 4200", "seed", "fill 4200", "seed"]);
    }

    /// A restore the machine refuses is held with its reason and the pool stays demoted; the
    /// next reset restores it (the refusal was the call open or a card short of bytes, not the
    /// pool's state), and the counters say one held and one fill. A body that is blocked (its
    /// tier poisoned until the model's lift after this reset) is held the same way with
    /// nothing read, filled or seeded, and restores at the reset after.
    ///
    /// FAIL-first: a give-back that marks the pool done after a hold (no second attempt) ends
    /// with `withdrawn` 4; one that ignores `blocked` calls `fill` in the first reset of the
    /// second half.
    #[test]
    fn a_held_restore_is_tried_again_at_the_next_reset() {
        let mut b = body(0, true);
        b.fills = 4;
        b.stats.gave_back(1_000);
        b.fill_refused = true;
        let first = reset_once(&mut b, 5_000);
        assert!(matches!(
            first.as_slice(),
            [Elastic::Held { why, .. }] if why.contains("a prompt call is open")
        ));
        assert_eq!((b.withdrawn, b.stats.held, b.stats.fills), (4, 1, 0));
        b.fill_refused = false;
        let second = reset_once(&mut b, 5_000);
        assert!(matches!(second.as_slice(), [Elastic::Fill { .. }]));
        assert_eq!(
            (b.withdrawn, b.stats.held, b.stats.fills, b.seeded),
            (0, 1, 1, 1)
        );
        let mut c = body(0, true);
        c.fills = 4;
        c.stats.gave_back(1_000);
        c.blocked = Some("the host tier is poisoned".to_owned());
        let held = reset_once(&mut c, 5_000);
        assert!(
            c.calls.is_empty(),
            "a blocked body is neither filled nor seeded"
        );
        assert!(matches!(
            held.as_slice(),
            [Elastic::Held { why, .. }] if why.contains("poisoned") && why.contains("4 slots")
        ));
        assert_eq!((c.withdrawn, c.stats.held, c.stats.fills), (4, 1, 0));
        c.blocked = None;
        let after = reset_once(&mut c, 5_000);
        assert!(matches!(after.as_slice(), [Elastic::Fill { .. }]));
        assert_eq!(
            (c.withdrawn, c.stats.held, c.stats.fills, c.seeded),
            (0, 1, 1, 1)
        );
    }

    /// Layers that withdrew different counts (a release that failed part way): a layer that
    /// still holds a withdrawn slot makes the give-back due though the fewest is 0, and a
    /// restore that leaves it so says it, never reading the pool whole.
    ///
    /// FAIL-first: a `give_back_due` that reads the fewest is false on the first assertion;
    /// a `give_back` that reads the fewest after the fill reports no `Held` for the slots
    /// that stay.
    #[test]
    fn a_layer_that_still_holds_a_withdrawn_slot_keeps_the_give_back_due_and_is_reported() {
        let mut b = body(0, true);
        b.withdrawn = 0;
        b.extra = 2;
        b.stats.tick();
        assert!(
            give_back_due(&mut b, GiveBackRule::RESET),
            "the layer that withdrew 2 more is not whole"
        );
        let mut seen = Vec::new();
        give_back(&mut b, "reset", (5_000, 800), GiveBackRule::RESET, |e| {
            seen.push(e)
        })
        .expect("held");
        assert!(matches!(
            seen.as_slice(),
            [Elastic::Held { why, .. }] if why.contains("no whole slot") && why.contains("2 withdrawn")
        ));
        assert_eq!((b.seeded, b.stats.held, b.stats.fills), (0, 1, 0));
        let mut c = body(0, true);
        c.withdrawn = 3;
        c.extra = 2;
        c.fills = 3;
        let mut seen = Vec::new();
        give_back(&mut c, "reset", (5_000, 800), GiveBackRule::RESET, |e| {
            seen.push(e)
        })
        .expect("a partial");
        assert!(matches!(
            seen.as_slice(),
            [Elastic::Fill { .. }, Elastic::Held { why, .. }] if why.contains("2 stay withdrawn")
        ));
    }

    /// A body with no machine settles to a held report, never an error.
    #[test]
    fn a_body_without_a_machine_holds() {
        let mut b = body(0, false);
        b.quantum = None;
        let mut seen = Vec::new();
        settle_to_margin(&mut b, "warm", 1_000, 100, |e| seen.push(e)).expect("held");
        assert!(matches!(
            seen.as_slice(),
            [Elastic::Held { why, .. }] if why == "no residency machine"
        ));
    }

    /// `free_for_card` is a no-op (`Ok(false)`) when the body has no residency machine,
    /// and otherwise frees expert bytes, tallies the give-back, and emits the record.
    #[test]
    fn free_for_card_skips_without_machine_and_records_with_one() {
        let mut bare = body(0, false);
        bare.quantum = None;
        let mut seen = Vec::new();
        let freed = free_for_card(&mut bare, "capture", 64, |_, e| seen.push(e))
            .expect("no machine is Ok(false)");
        assert!(!freed);
        assert!(seen.is_empty());
        assert!(bare.calls.is_empty());

        let mut b = body(0, true);
        let freed =
            free_for_card(&mut b, "capture", 64, |_, e| seen.push(e)).expect("machine frees");
        assert!(freed);
        assert_eq!(b.calls, ["free 64"]);
        assert_eq!((b.stats.give_backs, b.stats.give_back_bytes), (1, 64));
        assert!(matches!(
            seen.as_slice(),
            [Elastic::GiveBack {
                site: "capture",
                asked: 64,
                freed: FreedBytes {
                    bytes: 64,
                    slots: 1,
                    layers: 3
                },
            }]
        ));
    }

    /// The pages a reset keeps: what the sequence reached, or the plan's floor under the reset's
    /// give-back; a sequence whose growth was refused leaves at most the floor in both modes, and
    /// nothing without one.
    ///
    /// FAIL-first: `keeps` without its `ran_short` arm leaves a refused sequence's pages with an
    /// idle slot, and the last three assertions go red.
    #[test]
    fn a_refused_sequence_keeps_no_page_past_the_floor() {
        let (off, reset) = (KvGiveback::Off, KvGiveback::Reset);
        assert_eq!(off.keeps(Some(4_096), false), usize::MAX);
        assert_eq!(reset.keeps(Some(4_096), false), 4_096);
        assert_eq!(reset.keeps(None, false), usize::MAX);
        assert_eq!(off.keeps(Some(4_096), true), 4_096);
        assert_eq!(off.keeps(None, true), 0);
        assert_eq!(reset.keeps(None, true), 0);
    }

    /// A refused buffer of a load says whose memory it asked, the tensor, the bytes asked and what
    /// the card and the host have left; the first name given stays; a part of the load names what
    /// no site named and claims neither memory for a refusal that did not say; and a driver error
    /// that is not the memory running out keeps its kind and its call.
    ///
    /// FAIL-first: a `no_pinned` that says `Memory::Card` names the host's refusal the card's; a
    /// `for_buffer` that renames puts the part over the tensor; a `load_oom` that returns the
    /// driver's error as it is prints no name.
    #[test]
    fn a_refused_load_buffer_says_whose_memory_its_name_its_bytes_and_what_is_left() {
        use cuda_core::DriverError;
        use cuda_core::sys::{
            cudaError_enum_CUDA_ERROR_INVALID_VALUE as INVALID,
            cudaError_enum_CUDA_ERROR_OUT_OF_MEMORY as FULL,
        };
        const LOAD: &str = "GpuModel::load_placed";
        let some = || FreeBytes {
            card: Some(70_254_592),
            host: Some(199_175_996_544),
        };
        let joint = || {
            refused(
                "DeviceTensor::unfilled",
                Memory::Card,
                Some(113_836_032),
                DriverError(FULL),
                some,
            )
        };
        let starts = |e: GpuError, want: &str| {
            assert!(e.to_string().starts_with(want), "{e}, not {want}");
        };
        let named = joint().for_buffer("derived.blk.13.gdp_in.weight");
        starts(
            load_oom(LOAD, "a derived weight", named),
            "DeviceTensor::unfilled: no card memory for derived.blk.13.gdp_in.weight: \
             113836032 B asked; after the refusal the card has 70254592 B free and the host \
             199175996544 B available: ",
        );
        starts(
            load_oom(LOAD, "a derived weight", joint()),
            "DeviceTensor::unfilled: no card memory for a derived weight: 113836032 B asked; ",
        );
        starts(
            no_pinned("cuMemAllocHost (a ring)", 4096, DriverError(FULL)).for_buffer("a ring"),
            "cuMemAllocHost (a ring): no page-locked host memory for a ring: 4096 B asked; ",
        );
        let bare = || GpuError::from(DriverError(FULL));
        starts(
            load_oom(LOAD, "the body", bare()),
            "GpuModel::load_placed: no memory (the card's or the host's, the driver does not \
             say) for the body: its bytes are not known here; after the refusal ",
        );
        let called = no_pinned("cuMemAllocHost (a ring)", 8, DriverError(INVALID));
        assert!(
            matches!(
                load_oom(LOAD, "the body", called),
                GpuError::Driver {
                    op: Some("cuMemAllocHost (a ring)"),
                    ..
                }
            ),
            "another refusal stays the driver's, with its call"
        );
        assert!(matches!(
            no_buffer("test", Some(8), DriverError(INVALID)),
            GpuError::Driver { .. }
        ));
        let roomed = oom().for_buffer("blk.3.ffn_down_exps.weight").to_string();
        assert!(
            roomed.contains("for blk.3.ffn_down_exps.weight"),
            "{roomed}"
        );
    }

    /// `is_card_oom` matches card `NoRoom` and driver OOM; `is_driver_oom` matches only driver OOM,
    /// a load's refused buffer included. Neither matches a refusal of the host's page-locked memory,
    /// and a part of a load whose refusal did not say whose memory it was stays the card's.
    ///
    /// FAIL-first: an `is_driver_oom` that takes every `NoBuffer` has the experts given back for
    /// memory no card byte frees.
    #[test]
    fn oom_classifiers_separate_driver_card_and_host_spill() {
        let drv = driver_oom();
        let full =
            || cuda_core::DriverError(cuda_core::sys::cudaError_enum_CUDA_ERROR_OUT_OF_MEMORY);
        let buffer = no_buffer("test", Some(8), full());
        let pinned = no_pinned("test", 8, full());
        assert!(!is_card_oom(&pinned) && !is_driver_oom(&pinned), "{pinned}");
        assert!(is_card_oom(&buffer) && is_driver_oom(&buffer));
        let unsaid = load_oom("test", "the body", GpuError::from(full()));
        assert!(is_card_oom(&unsaid) && is_driver_oom(&unsaid), "{unsaid}");
        let card_nr = oom();
        let spill_nr = GpuError::NoRoom {
            what: "test",
            detail: "host".to_owned(),
            source: Box::new(GpuError::state("test", "host")),
            asked: 10,
            free: None,
            page: 4,
            spill: true,
        };
        let other = GpuError::state("test", "other");
        assert!(is_card_oom(&drv) && is_driver_oom(&drv));
        assert!(is_card_oom(&card_nr) && !is_driver_oom(&card_nr));
        assert!(!is_card_oom(&spill_nr) && !is_driver_oom(&spill_nr));
        assert!(!is_card_oom(&other) && !is_driver_oom(&other));
    }
}
