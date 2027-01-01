//! The adaptive expert residency rule: which routed experts each layer keeps
//! on the card, as a pure function of the routing history.
//!
//! The rule counts every kept row's routed ids per layer, and the other rows
//! the pass ran too where its parameters say so ([`SwapParams::rows`]). Every
//! [`SwapParams::every`] kept rows (the clock counts kept rows, not passes,
//! so a drafted pass of several kept rows swaps at the same kept-token rate
//! a plain one does) it pairs each layer's most-used experts off the
//! card with its least-used ones on it and admits a pair when the admitted
//! count clears [`SwapParams::min_count`] and the victim's count by
//! [`SwapParams::margin`]; at most [`SwapParams::cap`] pairs a planning pass
//! over all layers, largest gain first, then every count decays.
//!
//! The counts are per stream: each stream the rule serves ([`SwapRule::with_streams`],
//! [`SwapRule::stream_open`]) keeps a heat vector of its own, an end of pass
//! folds each kept row into its stream's ([`SwapRule::end_pass_by`]), and a
//! planning pass pairs from the blend of the live streams' heats, each weighted
//! by its expected tokens over the largest live stream's, summed in stream
//! order. A rule with its one stream counts as a rule with one vector does.
//!
//! A pair is a [`Flip`]: admit-then-flip into one of the layer's
//! [`SwapParams::spares`] spare slots. The victim stays on the card until the
//! flip goes live, `delay` passes after the boundary that made it, and both
//! change at that boundary; a layer never has more flips in flight than it has
//! spares. [`SwapRule::open`] is the other way a map moves: an in-place
//! relayout at a quiet boundary from a whole prompt's counts. A layer's first
//! pinned seed experts ([`SwapRule::new_pinned`]) stay on the card through
//! both: they are never a victim. A layer's away experts
//! ([`SwapRule::new_placed`]) run on another device for the rule's life: never
//! admitted, never a victim, never in its card set. A rule built
//! [`SwapRule::with_lend`] lends them: its planning passes admit an away expert
//! like any other off the card, and an away expert on the card is a victim
//! like any resident, going back to its device; a prompt call's pick and the
//! opening relayout leave it where it is, off the card.
//!
//! One pass is driven as `observe`* → [`SwapRule::end_pass`] →
//! [`SwapRule::plan`] at the boundary it ends at; anything else is refused by
//! name. Flips are made in (gain descending, layer ascending, rank ascending)
//! order, and each layer ranks its candidates and victims by a total order
//! (see [`SwapRule::plan`] and [`SwapRule::open`]), so the same history gives
//! the same flips in the same order.

use std::cmp::{Ordering, Reverse};
use std::fmt;

/// The rule's constants.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SwapParams {
    /// How often a planning pass runs, in kept rows, 1 or more: at the first
    /// boundary whose ended passes have kept this many rows past the last
    /// plan's ([`SwapRule::plan`]). A pass of one kept row plans at every
    /// boundary that is a multiple of this.
    pub every: u64,
    /// The most flips one planning pass makes over all layers, 1 or more.
    pub cap: usize,
    /// How far an admitted count must clear its victim's; finite, 0 or more.
    pub margin: f64,
    /// The least count an admitted expert has; finite, 0 or more.
    pub min_count: f64,
    /// What every count is multiplied by after a planning pass, 0 to 1.
    pub decay: f64,
    /// Spare slots per layer: the most flips a layer has in flight, 1 or more.
    pub spares: usize,
    /// Passes from the boundary that makes a flip to the one it goes live at.
    pub delay: u64,
    /// Which rows of a pass the counts take.
    pub rows: CountRows,
    /// Whether the counts outlive the sequence they were made on: a call at
    /// position 0 keeps them ([`SwapRule::call_history`]) in place of
    /// clearing them, so the next sequence's first plans rank the card's
    /// experts by what the sequences before it used.
    pub carry: bool,
}

/// Which rows of a pass the rule counts ([`SwapParams::rows`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CountRows {
    /// The kept rows alone.
    Kept,
    /// Every row the pass ran: a drafted row the verify turned down was served
    /// by the same experts at the same cost, so what it routed to counts.
    /// [`SwapRule::usage`] and the planning clock stay the kept rows'.
    Ran,
}

impl SwapParams {
    /// The parameters the replay chose (every 4 kept rows, cap 24, margin 3,
    /// min count 2, decay 0.9, one spare) at a model's live delay.
    #[must_use]
    pub const fn mid(delay: u64) -> Self {
        SwapParams {
            every: 4,
            cap: 24,
            margin: 3.0,
            min_count: 2.0,
            decay: 0.9,
            spares: 1,
            delay,
            rows: CountRows::Kept,
            carry: false,
        }
    }
}

/// The routing a rule observes: experts per layer, ids a row routes, and the
/// most rows one pass runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub experts: usize,
    pub top_k: usize,
    pub max_rows: usize,
}

/// The rows a pass keeps, as [`SwapRule::end_pass`] folds them: a set of
/// rows below the shape's `max_rows`, one bit a row. Every pass's kept rows
/// are a prefix ([`KeptRows::prefix`]) but a drafted slots pass's, each
/// slot's accepted rows ([`KeptRows::of`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeptRows {
    /// Bit `r`: row `r` kept.
    mask: u64,
}

impl KeptRows {
    /// The first `k` rows, `k` at most the mask's 64.
    #[must_use]
    pub fn prefix(k: usize) -> KeptRows {
        assert!(
            k <= 64,
            "a pass keeps at most 64 rows: a KeptRows mask's width"
        );
        KeptRows {
            mask: if k == 0 { 0 } else { u64::MAX >> (64 - k) },
        }
    }

    /// Exactly `rows`, each below 64; a row twice keeps the row once.
    #[must_use]
    pub fn of(rows: impl IntoIterator<Item = usize>) -> KeptRows {
        let mut mask = 0u64;
        for row in rows {
            assert!(row < 64, "a kept row is below 64: a KeptRows mask's width");
            mask |= 1u64 << row;
        }
        KeptRows { mask }
    }

    /// How many rows it keeps.
    #[must_use]
    pub fn count(self) -> usize {
        self.mask.count_ones() as usize
    }

    /// Whether row `row` is one it keeps; a row past the mask's width never
    /// is.
    #[must_use]
    pub fn keeps(self, row: usize) -> bool {
        row < 64 && self.mask & (1u64 << row) != 0
    }

    /// The lowest kept row at or past `rows`, when there is one: the row a
    /// caller that holds a pass's own bound refuses by name. A mask holds
    /// rows 0..64 alone, so a bound of 64 or more holds no kept row.
    #[must_use]
    pub fn past(self, rows: usize) -> Option<usize> {
        if rows >= 64 {
            return None;
        }
        let over = self.mask >> rows;
        (over != 0).then(|| rows + over.trailing_zeros() as usize)
    }

    /// The mask itself, bit `r` = row `r` kept: a report field.
    #[must_use]
    pub fn mask(self) -> u64 {
        self.mask
    }
}

/// One expert admitted to a layer's card set in place of another, live from
/// boundary `live_at` on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Flip {
    pub layer: usize,
    pub admit: u32,
    pub evict: u32,
    pub live_at: u64,
}

/// A call the rule refuses, by name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SwapRuleError {
    /// A parameter outside its range.
    Param {
        name: &'static str,
        range: &'static str,
    },
    /// A shape outside its range, or a seed and a capacity list of another
    /// length.
    Shape {
        what: &'static str,
        value: usize,
    },
    /// A layer's seed list naming fewer experts than its card slots: the rule
    /// swaps and never fills an empty slot.
    SeedUnderCapacity {
        layer: usize,
        seed: usize,
        capacity: usize,
    },
    /// A layer pinning more of its seed list than its card slots.
    PinnedOverCapacity {
        layer: usize,
        pinned: usize,
        capacity: usize,
    },
    /// A layer's seed list naming an expert twice.
    SeedDuplicate {
        layer: usize,
        id: u32,
    },
    /// An away expert its layer's seed list also ranks.
    AwayInSeed {
        layer: usize,
        id: u32,
    },
    /// A layer's away list naming an expert twice.
    AwayDuplicate {
        layer: usize,
        id: u32,
    },
    LayerOutOfRange {
        layer: usize,
        layers: usize,
    },
    ExpertOutOfRange {
        layer: usize,
        id: u32,
        experts: usize,
    },
    RowOutOfRange {
        row: usize,
        max_rows: usize,
    },
    /// A row with another count of ids than the shape's `top_k`.
    RowLength {
        layer: usize,
        row: usize,
        len: usize,
        top_k: usize,
    },
    /// A row routing one expert twice.
    DuplicateId {
        layer: usize,
        row: usize,
        id: u32,
    },
    /// A (layer, row) observed twice in one pass.
    RowObservedTwice {
        layer: usize,
        row: usize,
    },
    /// An end of pass keeping more rows than the pass observed.
    KeptPastRows {
        kept: usize,
        rows: usize,
    },
    /// A kept row a layer never observed.
    RowMissing {
        layer: usize,
        row: usize,
    },
    /// A row observed at a layer no pass routes ([`SwapRule::with_unrouted`]).
    UnroutedObserved {
        layer: usize,
        row: usize,
    },
    /// A layer listed as routed by no pass that holds card slots.
    UnroutedWithSlots {
        layer: usize,
        capacity: usize,
    },
    /// An end of pass while the boundary the last pass ended at is unplanned.
    PlanSkipped {
        boundary: u64,
    },
    /// A plan with no pass ended since the last one.
    PassNotEnded {
        boundary: u64,
    },
    /// A plan at another boundary than the one the last pass ended at.
    Boundary {
        got: u64,
        expected: u64,
    },
    /// An opening relayout while observed rows wait for their end of pass.
    RowsPending {
        rows: usize,
    },
    /// Opening counts of another length than layers × experts.
    CountsShape {
        len: usize,
        want: usize,
    },
    /// A call pick's counts of another length than the layer's experts.
    PickCountsShape {
        layer: usize,
        len: usize,
        want: usize,
    },
    /// A settled flip admitting an expert that is not off the card: live,
    /// pinned, away, or in a flip in flight.
    SettleAdmit {
        layer: usize,
        id: u32,
    },
    /// A settled flip evicting an expert that is not a live, unpinned
    /// resident outside every flip in flight.
    SettleEvict {
        layer: usize,
        id: u32,
    },
    /// A coldest-victim ask for more experts than the layer's live,
    /// unpinned residents outside every flip in flight hold.
    ColdestUnder {
        layer: usize,
        want: usize,
        live: usize,
    },
    /// An expert taken off the card that is not a live, unpinned resident
    /// outside every flip in flight.
    TakeNotLive {
        layer: usize,
        id: u32,
    },
    /// An expert put into an empty card slot that is not off the card: live,
    /// away, or in a flip in flight.
    AdmitNotOff {
        layer: usize,
        id: u32,
    },
    /// More experts put into a layer's empty card slots than its bound leaves.
    AdmitPastCapacity {
        layer: usize,
        want: usize,
        room: usize,
    },
    /// A stream index past the rule's streams.
    StreamOutOfRange {
        stream: usize,
        streams: usize,
    },
    /// Opening a stream that is live.
    StreamLive {
        stream: usize,
    },
    /// A call that needs a live stream, made on one that is not.
    StreamNotLive {
        stream: usize,
    },
    /// A prior heat of another length than layers × experts.
    PriorShape {
        len: usize,
        want: usize,
    },
    /// A prior heat cell that is not finite or is negative.
    PriorCell {
        index: usize,
    },
    /// An expected token count that is not finite or not over 0.
    ExpectedTokens {
        stream: usize,
    },
    /// An end of pass with no row→stream map while several streams are live.
    StreamsAmbiguous {
        live: usize,
    },
    /// A row→stream map shorter than the pass's rows.
    RowStreamLength {
        len: usize,
        rows: usize,
    },
    /// Streams set on a rule that is not as built: another stream count,
    /// a pass ended, or a heat held.
    StreamsLate {
        streams: usize,
        passes: u64,
    },
}

impl fmt::Display for SwapRuleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            SwapRuleError::Param { name, range } => {
                write!(f, "swap rule parameter {name} must be {range}")
            }
            SwapRuleError::Shape { what, value } => {
                write!(f, "swap rule shape: {what} (got {value})")
            }
            SwapRuleError::SeedUnderCapacity {
                layer,
                seed,
                capacity,
            } => write!(
                f,
                "layer {layer}'s seed list names {seed} experts, fewer than its {capacity} card \
                 slots: the rule never fills an empty slot"
            ),
            SwapRuleError::PinnedOverCapacity {
                layer,
                pinned,
                capacity,
            } => write!(
                f,
                "layer {layer} pins {pinned} seed experts, more than its {capacity} card slots"
            ),
            SwapRuleError::SeedDuplicate { layer, id } => {
                write!(f, "layer {layer}'s seed list names expert {id} twice")
            }
            SwapRuleError::AwayInSeed { layer, id } => write!(
                f,
                "layer {layer}'s expert {id} is away (on another device) and in its seed list"
            ),
            SwapRuleError::AwayDuplicate { layer, id } => {
                write!(f, "layer {layer}'s away list names expert {id} twice")
            }
            SwapRuleError::LayerOutOfRange { layer, layers } => {
                write!(f, "layer {layer} of a rule over {layers} layers")
            }
            SwapRuleError::ExpertOutOfRange { layer, id, experts } => {
                write!(f, "expert {id} at layer {layer} of {experts} experts")
            }
            SwapRuleError::RowOutOfRange { row, max_rows } => {
                write!(f, "row {row} of a pass of at most {max_rows} rows")
            }
            SwapRuleError::RowLength {
                layer,
                row,
                len,
                top_k,
            } => write!(
                f,
                "row {row} at layer {layer} routes {len} ids, not the {top_k} a row routes"
            ),
            SwapRuleError::DuplicateId { layer, row, id } => {
                write!(f, "row {row} at layer {layer} routes expert {id} twice")
            }
            SwapRuleError::RowObservedTwice { layer, row } => {
                write!(f, "row {row} at layer {layer} observed twice in one pass")
            }
            SwapRuleError::KeptPastRows { kept, rows } => {
                write!(f, "a pass keeping {kept} rows of the {rows} it observed")
            }
            SwapRuleError::RowMissing { layer, row } => {
                write!(f, "kept row {row} was never observed at layer {layer}")
            }
            SwapRuleError::UnroutedObserved { layer, row } => write!(
                f,
                "row {row} observed at layer {layer}, which no pass routes: its routing is not \
                 the rule's"
            ),
            SwapRuleError::UnroutedWithSlots { layer, capacity } => write!(
                f,
                "layer {layer} is listed as routed by no pass but holds {capacity} card slots"
            ),
            SwapRuleError::PlanSkipped { boundary } => write!(
                f,
                "a pass ended while boundary {boundary} is unplanned: plan it first"
            ),
            SwapRuleError::PassNotEnded { boundary } => write!(
                f,
                "a plan at boundary {boundary} with no pass ended since the last plan"
            ),
            SwapRuleError::Boundary { got, expected } => write!(
                f,
                "a plan at boundary {got}: the last pass ended at boundary {expected}"
            ),
            SwapRuleError::RowsPending { rows } => write!(
                f,
                "an opening relayout while {rows} observed rows wait for their end of pass"
            ),
            SwapRuleError::CountsShape { len, want } => {
                write!(f, "{len} opening counts, not layers × experts = {want}")
            }
            SwapRuleError::PickCountsShape { layer, len, want } => {
                write!(
                    f,
                    "{len} call pick counts at layer {layer}, not its {want} experts"
                )
            }
            SwapRuleError::SettleAdmit { layer, id } => write!(
                f,
                "a settled flip admits layer {layer}'s expert {id}, which is not off the card \
                 (live, pinned, away or in a flip in flight)"
            ),
            SwapRuleError::SettleEvict { layer, id } => write!(
                f,
                "a settled flip evicts layer {layer}'s expert {id}, which is not a live unpinned \
                 resident outside every flip in flight"
            ),
            SwapRuleError::ColdestUnder { layer, want, live } => write!(
                f,
                "layer {layer}'s {want} coldest victims over its {live} live, unpinned residents"
            ),
            SwapRuleError::TakeNotLive { layer, id } => write!(
                f,
                "layer {layer}'s expert {id} taken off the card, which is not a live unpinned \
                 resident outside every flip in flight"
            ),
            SwapRuleError::AdmitNotOff { layer, id } => write!(
                f,
                "layer {layer}'s expert {id} put into an empty card slot, which is not off the \
                 card and outside every flip in flight"
            ),
            SwapRuleError::AdmitPastCapacity { layer, want, room } => write!(
                f,
                "{want} experts put into layer {layer}'s empty card slots, of which its bound \
                 leaves {room}"
            ),
            SwapRuleError::StreamOutOfRange { stream, streams } => {
                write!(f, "stream {stream} of a rule over {streams} streams")
            }
            SwapRuleError::StreamLive { stream } => {
                write!(f, "stream {stream} is live: close it before opening it")
            }
            SwapRuleError::StreamNotLive { stream } => write!(f, "stream {stream} is not live"),
            SwapRuleError::PriorShape { len, want } => {
                write!(f, "{len} prior heat cells, not layers × experts = {want}")
            }
            SwapRuleError::PriorCell { index } => write!(
                f,
                "prior heat cell {index} is not finite or is negative: no fold writes one"
            ),
            SwapRuleError::ExpectedTokens { stream } => write!(
                f,
                "stream {stream}'s expected tokens must be finite and over 0"
            ),
            SwapRuleError::StreamsAmbiguous { live } => write!(
                f,
                "an end of pass with {live} streams live and no row→stream map: name each row's \
                 stream"
            ),
            SwapRuleError::RowStreamLength { len, rows } => write!(
                f,
                "a row→stream map of {len} entries for a pass of {rows} rows"
            ),
            SwapRuleError::StreamsLate { streams, passes } => write!(
                f,
                "streams set on a rule that is not as built ({streams} streams, {passes} passes \
                 ended, stream 0 changed or a heat held): set them once, before anything else"
            ),
        }
    }
}

impl std::error::Error for SwapRuleError {}

/// Where an expert stands with respect to its layer's card set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Slot {
    Off,
    Live,
    /// Live from the seed on and never a victim.
    Pinned,
    /// On another device for the rule's life: never admitted, never a victim,
    /// not in the card set.
    Away,
    /// Admitted by a flip in flight: not on the card yet.
    Filling,
    /// The victim of a flip in flight: still on the card.
    Leaving,
}

/// One admissible pair of a planning pass.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Pair {
    gain: f64,
    layer: usize,
    rank: usize,
    admit: u32,
    evict: u32,
}

/// The adaptive residency rule over a model's card layers.
///
/// Every buffer the steady path touches is sized at [`SwapRule::new`]:
/// observing, ending a pass and planning allocate nothing. Two rules are equal
/// when everything their next calls read is: scratch and unobserved row cells
/// do not count.
#[derive(Clone, Debug)]
pub struct SwapRule {
    params: SwapParams,
    shape: Shape,
    layers: usize,
    /// `layer * experts + id`: the expert's place in its layer's seed list,
    /// [`UNRANKED`] when the list does not name it.
    rank: Vec<u32>,
    /// Each layer's card slots: the first this many of its seed list.
    capacity: Vec<usize>,
    /// Each layer's pinned experts: the first this many of its seed list,
    /// never a victim.
    pinned: Vec<usize>,
    /// `layer * experts + id`: the expert is away ([`SwapRule::new_placed`]).
    away: Vec<bool>,
    /// The away experts may be admitted by a planning pass and evicted back
    /// ([`SwapRule::with_lend`]).
    lend: bool,
    /// `layer * experts + id`.
    slot: Vec<Slot>,
    /// `stream * layers * experts + layer * experts + id`: each stream's own
    /// decayed counts, what an end of pass folds into and a planning pass
    /// decays. A stream that is not live holds zeros. The NVMe tier's arena
    /// ranks its victims by counts of its own (`gpu::host::nvtier`'s
    /// `Books::counts`): every column it serves, a prompt's too, on one clock a
    /// layer, where these are a stream's kept decode rows.
    heat: Vec<f64>,
    /// Per stream: its heat counts toward the blend.
    live: Vec<bool>,
    /// Per stream: the tokens it is expected to run, its weight's numerator
    /// ([`SwapRule::stream_open`]); 1.0 while the stream is not live.
    expected: Vec<f64>,
    /// `layer * experts + id`: the live streams' blend `Σ ω_s · heat_s`, in
    /// ascending stream order. Scratch: written at a planning pass right
    /// before `make_pairs` reads it, and read nowhere else.
    counts: Vec<f64>,
    /// Per layer: no pass routes it ([`SwapRule::with_unrouted`]).
    unrouted: Vec<bool>,
    /// `layer * experts + id`: the kept rows that routed the expert since
    /// the rule was made, every stream's, undecayed; a reset keeps them
    /// ([`SwapRule::usage`]).
    usage: Vec<u64>,
    /// `layer * experts + id`: how often a kept row routed the expert, as the
    /// heat the last call at position 0 cleared had it ([`SwapRule::prior`]);
    /// empty while no such call found any.
    prior: Vec<f64>,
    in_flight: Vec<usize>,
    pending: Vec<Flip>,
    /// `(row * layers + layer) * top_k`.
    rows: Vec<u32>,
    /// Per (row, layer): how many leading ids of `rows` the observed cell
    /// weighs; the rest were cut and are no heat.
    weighed: Vec<usize>,
    seen: Vec<bool>,
    /// `(row * layers + layer, id)`: the ids the later visits of a looped
    /// layer routed in this pass ([`SwapRule::observe_again`]).
    again: Vec<(usize, u32)>,
    /// One past the last row observed in this pass.
    pass_rows: usize,
    /// Passes ended since the seed.
    passes: u64,
    /// Kept rows the ended passes have kept past the last plan's.
    since: u64,
    /// A row was kept, or a stream opened on a prior, since the last call at
    /// position 0: the sequence the counts belong to has decoded, where the
    /// counts outlive one ([`SwapParams::carry`]).
    decoded: bool,
    /// The last boundary planned.
    planned: u64,
    cand: Vec<(f64, u32)>,
    vict: Vec<(f64, u32)>,
    pairs: Vec<Pair>,
    flips: Vec<Flip>,
}

impl PartialEq for SwapRule {
    /// Every field but `usage` and `prior`, which record the rule's past and
    /// decide no plan.
    fn eq(&self, o: &Self) -> bool {
        self.params == o.params
            && self.shape == o.shape
            && self.layers == o.layers
            && self.rank == o.rank
            && self.capacity == o.capacity
            && self.pinned == o.pinned
            && self.away == o.away
            && self.lend == o.lend
            && self.slot == o.slot
            && self.heat == o.heat
            && self.live == o.live
            && self.expected == o.expected
            && self.unrouted == o.unrouted
            && self.in_flight == o.in_flight
            && self.pending == o.pending
            && self.pass_rows == o.pass_rows
            && self.passes == o.passes
            && self.since == o.since
            && (self.decoded == o.decoded || !self.params.carry)
            && self.planned == o.planned
            && self.flips == o.flips
            && self.observed().eq(o.observed())
    }
}

/// The seed rank of an expert its layer's seed list does not name: after every
/// named one.
const UNRANKED: u32 = u32::MAX;

/// Whether candidate `a` ranks before `b`: more uses first, then the lower id.
fn cand_before(a: (f64, u32), b: (f64, u32)) -> bool {
    match a.0.total_cmp(&b.0) {
        Ordering::Greater => true,
        Ordering::Less => false,
        Ordering::Equal => a.1 < b.1,
    }
}

/// Whether victim `a` ranks before `b`: fewer uses first, then the lower id.
fn vict_before(a: (f64, u32), b: (f64, u32)) -> bool {
    match a.0.total_cmp(&b.0) {
        Ordering::Less => true,
        Ordering::Greater => false,
        Ordering::Equal => a.1 < b.1,
    }
}

/// Keep in `best` the first `q` entries by `before`, ranked. Entries arrive in
/// ascending id, so an equal one never displaces an earlier one.
fn keep_best(
    best: &mut Vec<(f64, u32)>,
    q: usize,
    e: (f64, u32),
    before: fn((f64, u32), (f64, u32)) -> bool,
) {
    let at = best
        .iter()
        .position(|&b| before(e, b))
        .unwrap_or(best.len());
    if at < q {
        if best.len() == q {
            best.pop();
        }
        best.insert(at, e);
    }
}

/// The highest count of a layer's experts off the card and the lowest of its
/// victims to be, each infinitely far from admitting a pair where there is none.
/// The counts are finite and 0 or more, never the negative zero ([`SwapRule::blend`]
/// sums them from 0), so they order as their bits do, and a most and a least of
/// integers with no branch on a slot is a loop the compiler makes vector code of.
fn ends(slots: &[Slot], counts: &[f64]) -> (f64, f64) {
    const NONE: (i64, i64) = (
        f64::NEG_INFINITY.to_bits().cast_signed(),
        f64::INFINITY.to_bits().cast_signed(),
    );
    let (mut hottest, mut coldest) = NONE;
    for (&s, &c) in slots.iter().zip(counts) {
        let bits = c.to_bits().cast_signed();
        hottest = hottest.max(if s == Slot::Off { bits } else { NONE.0 });
        coldest = coldest.min(if s == Slot::Live { bits } else { NONE.1 });
    }
    let count = |bits: i64| f64::from_bits(bits.cast_unsigned());
    (count(hottest), count(coldest))
}

/// The order flips are made in: gain descending, then layer, then rank.
fn pair_order(a: &Pair, b: &Pair) -> Ordering {
    b.gain
        .total_cmp(&a.gain)
        .then(a.layer.cmp(&b.layer))
        .then(a.rank.cmp(&b.rank))
}

fn check_params(p: &SwapParams) -> Result<(), SwapRuleError> {
    let param = |name, range| Err(SwapRuleError::Param { name, range });
    if p.every == 0 {
        return param("every", "1 or more");
    }
    if p.cap == 0 {
        return param("cap", "1 or more");
    }
    if p.spares == 0 {
        return param("spares", "1 or more");
    }
    if !(p.margin.is_finite() && p.margin >= 0.0) {
        return param("margin", "finite, 0 or more");
    }
    if !(p.min_count.is_finite() && p.min_count >= 0.0) {
        return param("min_count", "finite, 0 or more");
    }
    if !(0.0..=1.0).contains(&p.decay) {
        return param("decay", "0 to 1");
    }
    Ok(())
}

/// Whether `c` can be a heat cell: a fold adds 1.0 and a decay multiplies by a
/// factor in 0 to 1, so no cell is NaN, infinite or negative.
pub(crate) fn valid_heat_cell(c: f64) -> bool {
    c.is_finite() && c >= 0.0
}

fn check_expected(stream: usize, expected: f64) -> Result<(), SwapRuleError> {
    if !(expected.is_finite() && expected > 0.0) {
        return Err(SwapRuleError::ExpectedTokens { stream });
    }
    Ok(())
}

impl SwapRule {
    /// A rule at its seed. Layer `l`'s seed list `seed[l]` ranks its experts,
    /// best first; its first `capacity[l]` are the layer's card set, and an
    /// expert the list does not name ranks after every one it does.
    pub fn new(
        params: SwapParams,
        shape: Shape,
        seed: &[&[u32]],
        capacity: &[usize],
    ) -> Result<Self, SwapRuleError> {
        SwapRule::new_pinned(params, shape, seed, capacity, &vec![0; capacity.len()])
    }

    /// [`SwapRule::new`] with layer `l`'s first `pinned[l]` seed experts
    /// pinned: on the card from the seed on, never a victim of a planning pass
    /// or of an opening relayout. A pinned count past the layer's capacity, or
    /// a list of another length, is refused by name.
    pub fn new_pinned(
        params: SwapParams,
        shape: Shape,
        seed: &[&[u32]],
        capacity: &[usize],
        pinned: &[usize],
    ) -> Result<Self, SwapRuleError> {
        let away = vec![&[][..]; seed.len()];
        SwapRule::new_placed(params, shape, seed, capacity, pinned, &away)
    }

    /// [`SwapRule::new_pinned`] with layer `l`'s experts `away[l]` on another
    /// device for the rule's life: counted when routed, never admitted, never
    /// a victim, never in the card set. An away list of another length, an
    /// away expert its seed list ranks, one named twice and one past the
    /// experts are refused by name.
    pub fn new_placed(
        params: SwapParams,
        shape: Shape,
        seed: &[&[u32]],
        capacity: &[usize],
        pinned: &[usize],
        away: &[&[u32]],
    ) -> Result<Self, SwapRuleError> {
        check_params(&params)?;
        let shape_err = |what, value| Err(SwapRuleError::Shape { what, value });
        if shape.experts == 0 || u32::try_from(shape.experts).is_err() {
            return shape_err("experts must be 1 to u32::MAX", shape.experts);
        }
        if shape.top_k == 0 || shape.top_k > shape.experts {
            return shape_err("top_k must be 1 to experts", shape.top_k);
        }
        if shape.max_rows == 0 {
            return shape_err("max_rows must be 1 or more", shape.max_rows);
        }
        if shape.max_rows > 64 {
            return shape_err(
                "max_rows must be 1 to 64 (a KeptRows mask's width)",
                shape.max_rows,
            );
        }
        let layers = seed.len();
        if layers == 0 {
            return shape_err("a rule needs 1 or more layers", layers);
        }
        if capacity.len() != layers {
            return shape_err(
                "capacity must list one entry per seed layer",
                capacity.len(),
            );
        }
        if pinned.len() != layers {
            return shape_err("pinned must list one entry per seed layer", pinned.len());
        }
        for (layer, (&p, &cap)) in pinned.iter().zip(capacity).enumerate() {
            if p > cap {
                return Err(SwapRuleError::PinnedOverCapacity {
                    layer,
                    pinned: p,
                    capacity: cap,
                });
            }
        }
        let e = shape.experts;
        let mut slot = vec![Slot::Off; layers * e];
        let mut rank = vec![UNRANKED; layers * e];
        for (layer, (&list, &cap)) in seed.iter().zip(capacity).enumerate() {
            if list.len() < cap {
                return Err(SwapRuleError::SeedUnderCapacity {
                    layer,
                    seed: list.len(),
                    capacity: cap,
                });
            }
            for (r, &id) in list.iter().enumerate() {
                let i = Self::index_of(layer, id, e)?;
                if rank[i] != UNRANKED {
                    return Err(SwapRuleError::SeedDuplicate { layer, id });
                }
                rank[i] = u32::try_from(r)
                    .expect("a list naming no expert twice is at most experts <= u32::MAX long");
                if r < pinned[layer] {
                    slot[i] = Slot::Pinned;
                } else if r < cap {
                    slot[i] = Slot::Live;
                }
            }
        }
        if away.len() != layers {
            return shape_err("away must list one entry per seed layer", away.len());
        }
        let mut is_away = vec![false; layers * e];
        for (layer, &list) in away.iter().enumerate() {
            for &id in list {
                let i = Self::index_of(layer, id, e)?;
                if rank[i] != UNRANKED {
                    return Err(SwapRuleError::AwayInSeed { layer, id });
                }
                if is_away[i] {
                    return Err(SwapRuleError::AwayDuplicate { layer, id });
                }
                is_away[i] = true;
                slot[i] = Slot::Away;
            }
        }
        let most = layers * params.spares;
        Ok(SwapRule {
            params,
            shape,
            layers,
            rank,
            capacity: capacity.to_vec(),
            pinned: pinned.to_vec(),
            away: is_away,
            lend: false,
            slot,
            heat: vec![0.0; layers * e],
            live: vec![true],
            expected: vec![1.0],
            counts: vec![0.0; layers * e],
            unrouted: vec![false; layers],
            usage: vec![0; layers * e],
            prior: Vec::new(),
            in_flight: vec![0; layers],
            pending: Vec::with_capacity(most),
            rows: vec![0; shape.max_rows * layers * shape.top_k],
            weighed: vec![0; shape.max_rows * layers],
            seen: vec![false; shape.max_rows * layers],
            again: Vec::new(),
            pass_rows: 0,
            passes: 0,
            since: 0,
            decoded: false,
            planned: 0,
            cand: Vec::with_capacity(params.spares),
            vict: Vec::with_capacity(params.spares),
            pairs: Vec::with_capacity(most),
            flips: Vec::with_capacity(most.min(params.cap)),
        })
    }

    /// The rule lending its away experts: each is an ordinary expert off the
    /// card to a planning pass, which may admit it, and an ordinary resident
    /// once admitted, which may be its victim, a reset taking it off the card
    /// again. A prompt call's pick ([`SwapRule::call_pick`]) and the opening
    /// relayout ([`SwapRule::open`]) never admit one. Refused by name: a
    /// rule that is not as built (a pass ended, a flip in flight, a row
    /// observed).
    pub fn with_lend(mut self) -> Result<Self, SwapRuleError> {
        if self.passes != 0 || self.pass_rows != 0 || !self.pending.is_empty() {
            return Err(SwapRuleError::Shape {
                what: "a rule is made to lend before any pass or flip",
                value: usize::try_from(self.passes).unwrap_or(usize::MAX),
            });
        }
        self.lend = true;
        for (s, &away) in self.slot.iter_mut().zip(&self.away) {
            if away {
                *s = Slot::Off;
            }
        }
        Ok(self)
    }

    /// Whether this rule lends its away experts ([`SwapRule::with_lend`]).
    #[must_use]
    pub fn lends(&self) -> bool {
        self.lend
    }

    /// The rule with `layers` routed by no pass: layers a pass never
    /// observes (a draft layer its host serves beside the chain), each with no
    /// card slot. Such a layer's rows are refused ([`SwapRule::observe`]), a
    /// kept row needs none of it ([`SwapRule::end_pass`]), and its counts stay
    /// 0. Refused by name: a layer past the rule's, and one with card slots.
    pub fn with_unrouted(mut self, layers: &[usize]) -> Result<Self, SwapRuleError> {
        for &layer in layers {
            self.check_layer(layer)?;
            let capacity = self.capacity[layer];
            if capacity != 0 {
                return Err(SwapRuleError::UnroutedWithSlots { layer, capacity });
            }
            self.unrouted[layer] = true;
        }
        Ok(self)
    }

    /// Per layer, whether no pass routes it ([`SwapRule::with_unrouted`]).
    #[must_use]
    pub fn unrouted(&self) -> &[bool] {
        &self.unrouted
    }

    /// The rule with `n` streams, each with a heat vector of its own, sized
    /// here once: stream 0 is live, expecting 1.0 tokens, as in a rule built
    /// with one stream, and the others are closed until
    /// [`SwapRule::stream_open`]. Refused by name: no stream, more than a
    /// row→stream map names (`u32::MAX`), more heat cells than `usize`
    /// counts, and a rule that is not as built (another stream count, stream 0
    /// closed or re-weighted, a pass ended, a heat held).
    pub fn with_streams(mut self, n: usize) -> Result<Self, SwapRuleError> {
        let shape_err = |what| Err(SwapRuleError::Shape { what, value: n });
        if n == 0 || u32::try_from(n).is_err() {
            return shape_err("streams must be 1 to u32::MAX");
        }
        if self.live != [true] || self.expected != [1.0] || self.passes != 0 || self.has_history() {
            return Err(SwapRuleError::StreamsLate {
                streams: self.live.len(),
                passes: self.passes,
            });
        }
        let Some(cells) = self.cells().checked_mul(n) else {
            return shape_err("streams × layers × experts heat cells must fit usize");
        };
        self.heat.resize(cells, 0.0);
        self.live.resize(n, false);
        self.expected.resize(n, 1.0);
        Ok(self)
    }

    /// Cells in one stream's heat: layers × experts.
    fn cells(&self) -> usize {
        self.layers * self.shape.experts
    }

    /// Stream `stream`'s heat.
    fn heat_of(&self, stream: usize) -> &[f64] {
        let cells = self.cells();
        &self.heat[stream * cells..(stream + 1) * cells]
    }

    /// Whether stream `stream` is live and holds a count over 0.
    fn holds_rows(&self, stream: usize) -> bool {
        self.live[stream] && self.heat_of(stream).iter().any(|&c| c > 0.0)
    }

    fn check_stream(&self, stream: usize) -> Result<(), SwapRuleError> {
        if stream >= self.live.len() {
            return Err(SwapRuleError::StreamOutOfRange {
                stream,
                streams: self.live.len(),
            });
        }
        Ok(())
    }

    /// Open stream `stream`, live from here, with `prior` as its heat (zeros
    /// when `None`) and `expected` tokens ahead of it: its weight in the
    /// blend is `expected` over the largest live stream's. The heat is
    /// the stream's own, copied: a prior is not another stream's history.
    /// Refused by name, the rule unchanged: a stream past the rule's, one
    /// already live, a prior of another length than layers × experts or with
    /// a cell that is not finite or is negative, and an `expected` that is not
    /// finite and over 0.
    pub fn stream_open(
        &mut self,
        stream: usize,
        prior: Option<&[f64]>,
        expected: f64,
    ) -> Result<(), SwapRuleError> {
        self.check_stream(stream)?;
        if self.live[stream] {
            return Err(SwapRuleError::StreamLive { stream });
        }
        if let Some(p) = prior {
            let want = self.cells();
            if p.len() != want {
                return Err(SwapRuleError::PriorShape { len: p.len(), want });
            }
            if let Some(index) = p.iter().position(|&c| !valid_heat_cell(c)) {
                return Err(SwapRuleError::PriorCell { index });
            }
        }
        check_expected(stream, expected)?;
        let cells = self.cells();
        let heat = &mut self.heat[stream * cells..(stream + 1) * cells];
        match prior {
            Some(p) => heat.copy_from_slice(p),
            None => heat.fill(0.0),
        }
        self.live[stream] = true;
        self.expected[stream] = expected;
        self.decoded |= self.holds_rows(stream);
        Ok(())
    }

    /// Close stream `stream`: its heat goes into `out`, a buffer the caller
    /// owns (cleared, then extended), and the stream leaves the blend, its
    /// slice zeroed and its expected tokens back to 1.0. The blend moves at
    /// the next planning pass, which sums the streams still live from
    /// scratch. Refused by name, the rule unchanged: a stream past the
    /// rule's and one that is not live.
    pub fn stream_close(&mut self, stream: usize, out: &mut Vec<f64>) -> Result<(), SwapRuleError> {
        self.check_stream(stream)?;
        if !self.live[stream] {
            return Err(SwapRuleError::StreamNotLive { stream });
        }
        let cells = self.cells();
        let heat = &mut self.heat[stream * cells..(stream + 1) * cells];
        out.clear();
        out.extend_from_slice(heat);
        heat.fill(0.0);
        self.live[stream] = false;
        self.expected[stream] = 1.0;
        Ok(())
    }

    /// Stream `stream`'s expected tokens, from the next planning pass on.
    /// Refused by name, the rule unchanged: a stream past the rule's, one that
    /// is not live, and an `expected` that is not finite and over 0.
    pub fn set_expected(&mut self, stream: usize, expected: f64) -> Result<(), SwapRuleError> {
        self.check_stream(stream)?;
        if !self.live[stream] {
            return Err(SwapRuleError::StreamNotLive { stream });
        }
        check_expected(stream, expected)?;
        self.expected[stream] = expected;
        Ok(())
    }

    /// Whether a live stream other than `stream` holds a count over 0: the
    /// rows a call's placement would take from it.
    ///
    /// # Panics
    ///
    /// When `stream` is past the rule's streams.
    #[must_use]
    pub fn others_hold_rows(&self, stream: usize) -> bool {
        assert!(
            stream < self.live.len(),
            "stream {stream} of a rule over {} streams",
            self.live.len()
        );
        (0..self.live.len()).any(|t| t != stream && self.holds_rows(t))
    }

    /// Stream `stream`'s weight in the blend: its expected tokens over the
    /// largest live stream's, so one live stream, or equal ones, weigh exactly
    /// 1.0; 0.0 for a stream that is not live.
    fn weight(&self, stream: usize) -> f64 {
        if !self.live[stream] {
            return 0.0;
        }
        let top = (0..self.live.len())
            .filter(|&t| self.live[t])
            .fold(0.0, |top, t| f64::max(top, self.expected[t]));
        self.expected[stream] / top
    }

    /// `counts` from the live streams' heats, from zero, in ascending stream
    /// order: the sum's bits are the stream index's, never the order streams
    /// were opened in.
    fn blend(&mut self) {
        self.counts.fill(0.0);
        for stream in 0..self.live.len() {
            if !self.live[stream] {
                continue;
            }
            let w = self.weight(stream);
            let cells = self.cells();
            let heat = &self.heat[stream * cells..(stream + 1) * cells];
            for (c, &h) in self.counts.iter_mut().zip(heat) {
                *c += w * h;
            }
        }
    }

    /// This pass's observed cells and their ids.
    fn observed(&self) -> impl Iterator<Item = (usize, &[u32])> {
        let k = self.shape.top_k;
        self.seen
            .iter()
            .enumerate()
            .filter(|(_, s)| **s)
            .map(move |(cell, _)| (cell, &self.rows[cell * k..cell * k + self.weighed[cell]]))
    }

    fn index_of(layer: usize, id: u32, experts: usize) -> Result<usize, SwapRuleError> {
        let i = usize::try_from(id).map_err(|_| SwapRuleError::ExpertOutOfRange {
            layer,
            id,
            experts,
        })?;
        if i >= experts {
            return Err(SwapRuleError::ExpertOutOfRange { layer, id, experts });
        }
        Ok(layer * experts + i)
    }

    fn check_layer(&self, layer: usize) -> Result<(), SwapRuleError> {
        if layer >= self.layers {
            return Err(SwapRuleError::LayerOutOfRange {
                layer,
                layers: self.layers,
            });
        }
        Ok(())
    }

    /// The layers the rule covers.
    #[must_use]
    pub fn layers(&self) -> usize {
        self.layers
    }

    /// Layer `layer`'s card set at the seed, in seed order: the first
    /// capacity entries of its seed list, what [`SwapRule::reset`] returns
    /// to.
    pub fn seed(&self, layer: usize) -> Result<Vec<u32>, SwapRuleError> {
        self.check_layer(layer)?;
        let e = self.shape.experts;
        let cap = self.capacity[layer];
        let mut ranked: Vec<(u32, u32)> = self.rank[layer * e..(layer + 1) * e]
            .iter()
            .zip(0u32..)
            .filter(|&(&r, _)| (r as usize) < cap)
            .map(|(&r, id)| (r, id))
            .collect();
        ranked.sort_unstable();
        Ok(ranked.into_iter().map(|(_, id)| id).collect())
    }

    /// Layer `layer`'s pinned count: the first this many of its seed are
    /// never a victim.
    pub fn pinned(&self, layer: usize) -> Result<usize, SwapRuleError> {
        self.check_layer(layer)?;
        Ok(self.pinned[layer])
    }

    /// `layer * experts + id`: the kept rows that routed each expert since
    /// the rule was made, every stream's, undecayed and kept across resets:
    /// what a persisted profile folds ([`crate::warmprof::WarmProfile::fold`]).
    #[must_use]
    pub fn usage(&self) -> &[u64] {
        &self.usage
    }

    /// A new seed, `order[l]` layer `l`'s ranking (its first the most
    /// wanted): each layer keeps its pinned experts, the first of its seed
    /// list, and ranks after them `order[l]`'s experts that are neither pinned
    /// nor away, in order; a rule that lends ([`SwapRule::with_lend`]) ranks
    /// its away experts too, and a seed that names one puts it on the card.
    /// The card set stays until [`SwapRule::reset`], which returns to the new
    /// seed. Refused by name, the rule unchanged: an
    /// order of another length, an expert past the experts or named twice in
    /// a layer's order, and a layer whose new list names fewer experts than
    /// its card slots.
    pub fn reseed(&mut self, order: &[&[u32]]) -> Result<(), SwapRuleError> {
        if order.len() != self.layers {
            return Err(SwapRuleError::Shape {
                what: "a reseed must list one order per layer",
                value: order.len(),
            });
        }
        let e = self.shape.experts;
        let mut rank = vec![UNRANKED; self.layers * e];
        for (layer, &list) in order.iter().enumerate() {
            let pinned = self.seed(layer)?;
            let mut next = 0u32;
            for &id in &pinned[..self.pinned[layer]] {
                rank[layer * e + id as usize] = next;
                next += 1;
            }
            let mut named = vec![false; e];
            for &id in list {
                let i = Self::index_of(layer, id, e)?;
                if std::mem::replace(&mut named[id as usize], true) {
                    return Err(SwapRuleError::SeedDuplicate { layer, id });
                }
                if rank[i] == UNRANKED && (!self.away[i] || self.lend) {
                    rank[i] = next;
                    next += 1;
                }
            }
            if (next as usize) < self.capacity[layer] {
                return Err(SwapRuleError::SeedUnderCapacity {
                    layer,
                    seed: next as usize,
                    capacity: self.capacity[layer],
                });
            }
        }
        self.rank = rank;
        Ok(())
    }

    /// Passes ended since the seed: the boundary the next pass starts at.
    #[must_use]
    pub fn passes(&self) -> u64 {
        self.passes
    }

    /// Whether expert `id` is on layer `layer`'s card for the pass that starts
    /// at the current boundary: live, or the victim of a flip in flight.
    pub fn is_live(&self, layer: usize, id: u32) -> Result<bool, SwapRuleError> {
        self.check_layer(layer)?;
        let i = Self::index_of(layer, id, self.shape.experts)?;
        Ok(matches!(
            self.slot[i],
            Slot::Live | Slot::Pinned | Slot::Leaving
        ))
    }

    /// Layer `layer`'s card set, ascending ids.
    pub fn live(&self, layer: usize) -> Result<impl Iterator<Item = u32> + '_, SwapRuleError> {
        self.check_layer(layer)?;
        let e = self.shape.experts;
        Ok(self.slot[layer * e..(layer + 1) * e]
            .iter()
            .zip(0u32..)
            .filter(|(s, _)| matches!(s, Slot::Live | Slot::Pinned | Slot::Leaving))
            .map(|(_, id)| id))
    }

    /// The flips made and not yet live, in the order they were made.
    #[must_use]
    pub fn in_flight(&self) -> &[Flip] {
        &self.pending
    }

    /// Buffer row `row`'s routed `ids` at layer `layer` for this pass.
    pub fn observe(&mut self, layer: usize, row: usize, ids: &[u32]) -> Result<(), SwapRuleError> {
        if ids.len() != self.shape.top_k {
            self.check_layer(layer)?;
            if row >= self.shape.max_rows {
                return Err(SwapRuleError::RowOutOfRange {
                    row,
                    max_rows: self.shape.max_rows,
                });
            }
            return Err(SwapRuleError::RowLength {
                layer,
                row,
                len: ids.len(),
                top_k: self.shape.top_k,
            });
        }
        self.observe_weighed(layer, row, ids)
    }

    /// [`SwapRule::observe`] for a row whose router picks beyond the first
    /// `ids.len()` were cut: `ids` holds the weighed picks, 1 to `top_k` of
    /// them, and only those are heat. A cut slot is not a pick.
    pub fn observe_weighed(
        &mut self,
        layer: usize,
        row: usize,
        ids: &[u32],
    ) -> Result<(), SwapRuleError> {
        self.check_layer(layer)?;
        let Shape {
            experts,
            top_k,
            max_rows,
        } = self.shape;
        if row >= max_rows {
            return Err(SwapRuleError::RowOutOfRange { row, max_rows });
        }
        if ids.is_empty() || ids.len() > top_k {
            return Err(SwapRuleError::RowLength {
                layer,
                row,
                len: ids.len(),
                top_k,
            });
        }
        for (k, &id) in ids.iter().enumerate() {
            Self::index_of(layer, id, experts)?;
            if ids[..k].contains(&id) {
                return Err(SwapRuleError::DuplicateId { layer, row, id });
            }
        }
        if self.unrouted[layer] {
            return Err(SwapRuleError::UnroutedObserved { layer, row });
        }
        let cell = row * self.layers + layer;
        if self.seen[cell] {
            return Err(SwapRuleError::RowObservedTwice { layer, row });
        }
        self.seen[cell] = true;
        self.rows[cell * top_k..cell * top_k + ids.len()].copy_from_slice(ids);
        self.weighed[cell] = ids.len();
        self.pass_rows = self.pass_rows.max(row + 1);
        Ok(())
    }

    /// Row `row` routed expert `id` at a further visit of layer `layer` in
    /// this pass, after [`SwapRule::observe_weighed`] took the layer's first:
    /// a looped trunk runs a stored layer once a loop, and each run that
    /// routes an expert is a use of it. Counted with the row at the end of the
    /// pass. Refused by name: a layer or an id outside the rule and a layer
    /// the row has not been observed at.
    pub fn observe_again(
        &mut self,
        layer: usize,
        row: usize,
        id: u32,
    ) -> Result<(), SwapRuleError> {
        self.check_layer(layer)?;
        if row >= self.shape.max_rows {
            return Err(SwapRuleError::RowOutOfRange {
                row,
                max_rows: self.shape.max_rows,
            });
        }
        Self::index_of(layer, id, self.shape.experts)?;
        let cell = row * self.layers + layer;
        if !self.seen[cell] {
            return Err(SwapRuleError::RowMissing { layer, row });
        }
        self.again.push((cell, id));
        Ok(())
    }

    /// End the pass: fold `kept`'s rows into stream 0's heat and drop the
    /// rest, so a rejected row leaves no trace. Every layer but the ones no
    /// pass routes must have observed every kept row. Refused by name while
    /// more than one stream is live: whose rows these are is
    /// [`SwapRule::end_pass_by`]'s to say.
    pub fn end_pass(&mut self, kept: KeptRows) -> Result<(), SwapRuleError> {
        let live = self.live.iter().filter(|&&l| l).count();
        if live > 1 {
            return Err(SwapRuleError::StreamsAmbiguous { live });
        }
        self.fold_pass(kept, None)
    }

    /// [`SwapRule::end_pass`] for a pass whose row `row` belongs to stream
    /// `row_stream[row]`: each kept row folds into its own stream's heat.
    /// Refused by name, the rule unchanged: a map shorter than the pass's
    /// rows, and a row, kept or dropped, whose stream is past the rule's or
    /// not live.
    pub fn end_pass_by(&mut self, kept: KeptRows, row_stream: &[u32]) -> Result<(), SwapRuleError> {
        self.fold_pass(kept, Some(row_stream))
    }

    /// The end of a pass, `row_stream` mapping each row to its stream, or every
    /// row to stream 0 when `None`. Every refusal comes before the first fold.
    fn fold_pass(
        &mut self,
        kept: KeptRows,
        row_stream: Option<&[u32]>,
    ) -> Result<(), SwapRuleError> {
        if self.planned != self.passes {
            return Err(SwapRuleError::PlanSkipped {
                boundary: self.passes,
            });
        }
        if kept.past(self.pass_rows).is_some() {
            return Err(SwapRuleError::KeptPastRows {
                kept: kept.count(),
                rows: self.pass_rows,
            });
        }
        if let Some(map) = row_stream
            && map.len() < self.pass_rows
        {
            return Err(SwapRuleError::RowStreamLength {
                len: map.len(),
                rows: self.pass_rows,
            });
        }
        let stream_of = |row: usize| row_stream.map_or(0, |map| map[row] as usize);
        for row in 0..self.pass_rows {
            let stream = stream_of(row);
            self.check_stream(stream)?;
            if !self.live[stream] {
                return Err(SwapRuleError::StreamNotLive { stream });
            }
        }
        let (l_n, top_k, e, cells) = (
            self.layers,
            self.shape.top_k,
            self.shape.experts,
            self.cells(),
        );
        for row in 0..self.shape.max_rows {
            if !kept.keeps(row) {
                continue;
            }
            for layer in 0..l_n {
                if !self.seen[row * l_n + layer] && !self.unrouted[layer] {
                    return Err(SwapRuleError::RowMissing { layer, row });
                }
            }
        }
        // A row the pass ran and did not keep counts as heat alone, and only
        // where a layer observed it: nothing refuses a pass for such a row.
        let ran = self.params.rows == CountRows::Ran;
        let counts = |row: usize| ran || kept.keeps(row);
        for row in (0..self.pass_rows).filter(|&row| counts(row)) {
            let heat = stream_of(row) * cells;
            for layer in 0..l_n {
                let cell = row * l_n + layer;
                if self.unrouted[layer] || !self.seen[cell] {
                    continue;
                }
                for &id in &self.rows[cell * top_k..cell * top_k + self.weighed[cell]] {
                    self.heat[heat + layer * e + id as usize] += 1.0;
                    self.usage[layer * e + id as usize] += u64::from(kept.keeps(row));
                }
            }
        }
        for &(cell, id) in &self.again {
            let (row, layer) = (cell / l_n, cell % l_n);
            if counts(row) {
                self.heat[stream_of(row) * cells + layer * e + id as usize] += 1.0;
                self.usage[layer * e + id as usize] += u64::from(kept.keeps(row));
            }
        }
        self.decoded |= kept.count() > 0;
        self.again.clear();
        self.seen[..self.pass_rows * l_n].fill(false);
        self.pass_rows = 0;
        self.passes += 1;
        self.since += kept.count() as u64;
        Ok(())
    }

    /// The boundary `boundary` the last pass ended at: the flips going live
    /// there land, and when the ended passes have kept
    /// [`SwapParams::every`] rows past the last plan's, a planning pass blends
    /// the live streams' heats, makes new flips from the blend, live at
    /// `boundary + delay`, then every live stream's heat decays. The
    /// kept rows past `every` carry to the next plan, so plans come every
    /// `every` kept rows whatever rows a pass keeps; a boundary plans once at
    /// most, and what a pass of more than `every` rows keeps past that carries
    /// below `every`. Returns the flips made here, in the order they were made.
    ///
    /// Ties: candidates by (count descending, id ascending), victims by (count ascending, id ascending).
    pub fn plan(&mut self, boundary: u64) -> Result<&[Flip], SwapRuleError> {
        let expected = self.planned + 1;
        if self.passes < expected {
            return Err(SwapRuleError::PassNotEnded { boundary });
        }
        if boundary != expected {
            return Err(SwapRuleError::Boundary {
                got: boundary,
                expected,
            });
        }
        self.land(boundary);
        self.flips.clear();
        if self.since >= self.params.every {
            self.since %= self.params.every;
            self.blend();
            self.make_pairs();
            self.issue(boundary);
            let decay = self.params.decay;
            let cells = self.cells();
            for (heat, &live) in self.heat.chunks_exact_mut(cells).zip(&self.live) {
                if live {
                    for h in heat.iter_mut() {
                        *h *= decay;
                    }
                }
            }
            if self.params.delay == 0 {
                self.land(boundary);
            }
        }
        self.planned = boundary;
        Ok(&self.flips)
    }

    /// Apply the flips live at or before `boundary`.
    fn land(&mut self, boundary: u64) {
        let SwapRule {
            pending,
            slot,
            in_flight,
            shape,
            ..
        } = self;
        let e = shape.experts;
        pending.retain(|f| {
            if f.live_at > boundary {
                return true;
            }
            slot[f.layer * e + f.admit as usize] = Slot::Live;
            slot[f.layer * e + f.evict as usize] = Slot::Off;
            in_flight[f.layer] -= 1;
            false
        });
    }

    /// Each layer's admissible pairs, as many as its free spares take, into
    /// `pairs` in the order flips are made. A layer whose hottest expert off the
    /// card is under [`SwapParams::min_count`] or within the margin of its coldest
    /// victim has none and is not ranked.
    fn make_pairs(&mut self) {
        let SwapParams {
            margin,
            min_count,
            spares,
            ..
        } = self.params;
        let e = self.shape.experts;
        self.pairs.clear();
        for layer in 0..self.layers {
            let q = spares - self.in_flight[layer];
            if q == 0 {
                continue;
            }
            self.cand.clear();
            self.vict.clear();
            let slots = &self.slot[layer * e..(layer + 1) * e];
            let counts = &self.counts[layer * e..(layer + 1) * e];
            // The least count an admissible candidate has: no victim is under the coldest. Infinite
            // when the layer has no victim.
            let (hottest, coldest) = ends(slots, counts);
            let least = min_count.max(coldest + margin);
            if hottest < least {
                continue;
            }
            let at = || slots.iter().zip(counts).zip(0u32..);
            for ((&s, &c), id) in at() {
                if s == Slot::Off && c >= least {
                    keep_best(&mut self.cand, q, (c, id), cand_before);
                }
            }
            // A victim for each candidate; an equal count never displaces an earlier one.
            let want = self.cand.len();
            let mut under = f64::INFINITY;
            for ((&s, &c), id) in at() {
                if s == Slot::Live && c < under {
                    keep_best(&mut self.vict, want, (c, id), vict_before);
                    if let Some(last) = self.vict.get(want - 1) {
                        under = last.0;
                    }
                }
            }
            for (rank, (&(c, admit), &(v, evict))) in self.cand.iter().zip(&self.vict).enumerate() {
                if !(c >= min_count && c >= v + margin) {
                    break;
                }
                self.pairs.push(Pair {
                    gain: c - v,
                    layer,
                    rank,
                    admit,
                    evict,
                });
            }
        }
        self.pairs.sort_unstable_by(pair_order);
    }

    /// Make the first [`SwapParams::cap`] pairs flips live at `boundary + delay`.
    fn issue(&mut self, boundary: u64) {
        let live_at = boundary
            .checked_add(self.params.delay)
            .expect("a boundary plus the live delay stays under 2^64 passes");
        let e = self.shape.experts;
        for p in self.pairs.iter().take(self.params.cap) {
            let f = Flip {
                layer: p.layer,
                admit: p.admit,
                evict: p.evict,
                live_at,
            };
            self.slot[p.layer * e + p.admit as usize] = Slot::Filling;
            self.slot[p.layer * e + p.evict as usize] = Slot::Leaving;
            self.in_flight[p.layer] += 1;
            self.pending.push(f);
            self.flips.push(f);
        }
    }

    /// The opening relayout at a quiet boundary, from the undecayed routing
    /// `counts` of a whole prompt (`layer * experts + id`): per layer, the
    /// most-used experts off the card against the least-used on it, kept
    /// while the admitted count is higher, at most `m` over all layers in the
    /// order flips are made. The flips are live at once (in place, no spare);
    /// flips in flight keep their experts out of it. The rule's own counts do
    /// not move.
    ///
    /// Ties: candidates by (count descending, seed rank ascending, id ascending), victims by
    /// (count ascending, seed rank descending, id ascending): the better-ranked seed expert
    /// enters or stays first.
    pub fn open(&mut self, counts: &[u32], m: usize) -> Result<Vec<Flip>, SwapRuleError> {
        if self.pass_rows > 0 {
            return Err(SwapRuleError::RowsPending {
                rows: self.pass_rows,
            });
        }
        let e = self.shape.experts;
        let want = self.layers * e;
        if counts.len() != want {
            return Err(SwapRuleError::CountsShape {
                len: counts.len(),
                want,
            });
        }
        let mut pairs = Vec::new();
        let mut cand = Vec::with_capacity(e);
        let mut vict = Vec::with_capacity(e);
        for layer in 0..self.layers {
            cand.clear();
            vict.clear();
            let slots = &self.slot[layer * e..(layer + 1) * e];
            let ranks = &self.rank[layer * e..(layer + 1) * e];
            let away = &self.away[layer * e..(layer + 1) * e];
            let layer_counts = &counts[layer * e..(layer + 1) * e];
            for (((&s, &c), &r), id) in slots.iter().zip(layer_counts).zip(ranks).zip(0u32..) {
                match s {
                    Slot::Off if away[id as usize] => {}
                    Slot::Off => cand.push((c, r, id)),
                    Slot::Live => vict.push((c, r, id)),
                    Slot::Pinned | Slot::Away | Slot::Filling | Slot::Leaving => {}
                }
            }
            cand.sort_unstable_by_key(|&(c, r, id)| (Reverse(c), r, id));
            vict.sort_unstable_by_key(|&(c, r, id)| (c, Reverse(r), id));
            for (rank, (&(c, _, admit), &(v, _, evict))) in cand.iter().zip(&vict).enumerate() {
                if c <= v {
                    break;
                }
                pairs.push(Pair {
                    gain: f64::from(c - v),
                    layer,
                    rank,
                    admit,
                    evict,
                });
            }
        }
        pairs.sort_by(pair_order);
        pairs.truncate(m);
        let flips = pairs
            .iter()
            .map(|p| Flip {
                layer: p.layer,
                admit: p.admit,
                evict: p.evict,
                live_at: self.passes,
            })
            .collect::<Vec<_>>();
        for f in &flips {
            self.slot[f.layer * e + f.admit as usize] = Slot::Live;
            self.slot[f.layer * e + f.evict as usize] = Slot::Off;
        }
        Ok(flips)
    }

    /// A prompt call's pick at layer `layer` from `counts`, the ids its
    /// batch routes there (one count per expert): the pool — the layer's
    /// live, unpinned residents outside every flip in flight — and the
    /// experts off the card whose count is at least `floor` rank together by
    /// (count descending, id ascending); the first `cap`, at most the pool's
    /// size, are the pool the call wants. Its off-card experts are admitted,
    /// hottest first, each in place of the coldest pool resident it leaves
    /// out (count ascending, id ascending), while the admitted count is
    /// higher than the victim's. The flips are live at the rule's current
    /// boundary; the rule does not move ([`SwapRule::settle`] applies them).
    /// Returns the pool residents the wanted pool keeps. Away experts, pinned
    /// ones and those in a flip in flight take no part.
    pub fn call_pick(
        &self,
        layer: usize,
        counts: &[u32],
        cap: usize,
        floor: u32,
        flips: &mut Vec<Flip>,
    ) -> Result<usize, SwapRuleError> {
        self.check_layer(layer)?;
        let e = self.shape.experts;
        if counts.len() != e {
            return Err(SwapRuleError::PickCountsShape {
                layer,
                len: counts.len(),
                want: e,
            });
        }
        flips.clear();
        let slots = &self.slot[layer * e..(layer + 1) * e];
        let away = &self.away[layer * e..(layer + 1) * e];
        // (count, pool resident, id), wanted order first.
        let mut ranked: Vec<(u32, bool, u32)> = slots
            .iter()
            .zip(counts)
            .zip(0u32..)
            .filter_map(|((&s, &c), id)| match s {
                Slot::Live => Some((c, true, id)),
                Slot::Off if c >= floor && !away[id as usize] => Some((c, false, id)),
                _ => None,
            })
            .collect();
        let pool = ranked.iter().filter(|r| r.1).count();
        ranked.sort_unstable_by_key(|&(c, _, id)| (Reverse(c), id));
        let (wanted, left) = ranked.split_at(cap.min(pool).min(ranked.len()));
        let kept = wanted.iter().filter(|r| r.1).count();
        let mut victims: Vec<(u32, u32)> = left
            .iter()
            .filter(|r| r.1)
            .map(|&(c, _, id)| (c, id))
            .collect();
        victims.sort_unstable();
        let admits = wanted.iter().filter(|r| !r.1);
        for (&(c, _, admit), &(v, evict)) in admits.zip(&victims) {
            if c <= v {
                break;
            }
            flips.push(Flip {
                layer,
                admit,
                evict,
                live_at: self.passes,
            });
        }
        Ok(kept)
    }

    /// Apply `flips`, moves the rule did not make (a prompt call's picks),
    /// live at once: each admit joins its layer's card set and each evict
    /// leaves it. All or nothing: each admit must be off the card, each evict
    /// a live unpinned resident outside every flip in flight, in the state
    /// the flips before it leave; else refused by name, the rule unchanged.
    /// The counts do not move.
    pub fn settle(&mut self, flips: &[Flip]) -> Result<(), SwapRuleError> {
        let e = self.shape.experts;
        let mut done: Vec<(usize, Slot)> = Vec::with_capacity(2 * flips.len());
        let mut r = Ok(());
        for f in flips {
            let (a, v) = match (
                self.check_layer(f.layer)
                    .and_then(|()| Self::index_of(f.layer, f.admit, e)),
                Self::index_of(f.layer, f.evict, e),
            ) {
                (Ok(a), Ok(v)) => (a, v),
                (Err(x), _) | (_, Err(x)) => {
                    r = Err(x);
                    break;
                }
            };
            if self.slot[a] != Slot::Off {
                r = Err(SwapRuleError::SettleAdmit {
                    layer: f.layer,
                    id: f.admit,
                });
                break;
            }
            if self.slot[v] != Slot::Live {
                r = Err(SwapRuleError::SettleEvict {
                    layer: f.layer,
                    id: f.evict,
                });
                break;
            }
            done.push((a, Slot::Off));
            done.push((v, Slot::Live));
            self.slot[a] = Slot::Live;
            self.slot[v] = Slot::Off;
        }
        if r.is_err() {
            for &(i, s) in done.iter().rev() {
                self.slot[i] = s;
            }
        }
        r
    }

    /// Layer `layer`'s `k` coldest residents in the order a planning pass
    /// evicts in — the live streams' blended heat, fewest uses first, then
    /// the lower id — pinned and in-flight experts never one, nor an away
    /// expert unless the rule lends ([`SwapRule::with_lend`]) and has admitted
    /// it, exactly the victims [`SwapRule::plan`] ranks. The blend is the
    /// planning pass's own; the rule does not move. Refused by name: a layer past the
    /// rule's, and `k` past the layer's live, unpinned residents.
    pub fn coldest(&mut self, layer: usize, k: usize) -> Result<Vec<u32>, SwapRuleError> {
        self.check_layer(layer)?;
        let e = self.shape.experts;
        self.blend();
        let mut vict: Vec<(f64, u32)> = Vec::with_capacity(k);
        let mut live = 0usize;
        for ((&s, &c), id) in self.slot[layer * e..(layer + 1) * e]
            .iter()
            .zip(&self.counts[layer * e..(layer + 1) * e])
            .zip(0u32..)
        {
            if s == Slot::Live {
                live += 1;
                keep_best(&mut vict, k, (c, id), vict_before);
            }
        }
        if k > live {
            return Err(SwapRuleError::ColdestUnder {
                layer,
                want: k,
                live,
            });
        }
        Ok(vict.into_iter().map(|(_, id)| id).collect())
    }

    /// Layer `layer`'s experts `ids` off its card set for good, a move the
    /// rule did not make (a tail release the machine over the rule makes):
    /// each must be a live, unpinned resident outside every flip in flight,
    /// in the state the takes before it leave, and the layer's card set
    /// bound — its capacity, so the seed its reset returns to — shrinks by
    /// `ids.len()`. All or nothing; the counts do not move.
    /// [`SwapRule::give`] grows the bound back.
    pub fn take(&mut self, layer: usize, ids: &[u32]) -> Result<(), SwapRuleError> {
        self.check_layer(layer)?;
        let cap = self.capacity[layer].saturating_sub(ids.len());
        if cap < self.pinned[layer] {
            return Err(SwapRuleError::PinnedOverCapacity {
                layer,
                pinned: self.pinned[layer],
                capacity: cap,
            });
        }
        let e = self.shape.experts;
        let mut done: Vec<usize> = Vec::with_capacity(ids.len());
        let mut r = Ok(());
        for &id in ids {
            let i = match Self::index_of(layer, id, e) {
                Ok(i) => i,
                Err(x) => {
                    r = Err(x);
                    break;
                }
            };
            if self.slot[i] != Slot::Live {
                r = Err(SwapRuleError::TakeNotLive { layer, id });
                break;
            }
            done.push(i);
            self.slot[i] = Slot::Off;
        }
        match r {
            Ok(()) => self.capacity[layer] = cap,
            Err(_) => {
                for &i in done.iter().rev() {
                    self.slot[i] = Slot::Live;
                }
            }
        }
        r
    }

    /// Layer `layer`'s card set bound `k` more, a tail restored: its seed
    /// and its reset target grow back with it, and no expert moves. Refused
    /// by name: a layer past the rule's, and a bound past the experts the
    /// layer's seed list ranks.
    pub fn give(&mut self, layer: usize, k: usize) -> Result<(), SwapRuleError> {
        self.capacity[layer] = self.give_cap(layer, k)?;
        Ok(())
    }

    /// The card set bound layer `layer` has after [`SwapRule::give`]`(layer, k)`, or the refusal
    /// `give` makes, the rule unchanged either way: a caller that restores several layers
    /// checks every one before it changes the first, so a refusal leaves no layer restored.
    pub fn give_cap(&self, layer: usize, k: usize) -> Result<usize, SwapRuleError> {
        self.check_layer(layer)?;
        let e = self.shape.experts;
        let ranked = self.rank[layer * e..(layer + 1) * e]
            .iter()
            .filter(|&&r| r != UNRANKED)
            .count();
        let cap = self.capacity[layer]
            .checked_add(k)
            .ok_or(SwapRuleError::Shape {
                what: "a card set bound below usize::MAX",
                value: k,
            })?;
        if cap > ranked {
            return Err(SwapRuleError::SeedUnderCapacity {
                layer,
                seed: ranked,
                capacity: cap,
            });
        }
        Ok(cap)
    }

    /// The experts that fill layer `layer`'s empty card slots, as many as its
    /// bound leaves past its card set ([`SwapRule::give`] grows the bound and
    /// moves none): those off the card with the most uses by the live streams'
    /// blended heat, the blend a planning pass's own, then in the seed's order,
    /// then by id. Away experts and those in a flip in flight are none of them.
    /// The rule does not move ([`SwapRule::admit`] does).
    pub fn warmest_off(&mut self, layer: usize) -> Result<Vec<u32>, SwapRuleError> {
        let room = self.room(layer)?;
        self.blend();
        let e = self.shape.experts;
        let at = layer * e..(layer + 1) * e;
        let mut off: Vec<(f64, u32, u32)> = (self.slot[at.clone()].iter())
            .zip(&self.counts[at.clone()])
            .zip(&self.rank[at.clone()])
            .zip(&self.away[at])
            .zip(0u32..)
            .filter(|&((((&s, _), _), &away), _)| s == Slot::Off && !away)
            .map(|((((_, &c), &rank), _), id)| (c, rank, id))
            .collect();
        off.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then((a.1, a.2).cmp(&(b.1, b.2))));
        off.truncate(room);
        Ok(off.into_iter().map(|(_, _, id)| id).collect())
    }

    /// Layer `layer`'s experts `ids` into its card set, each in an empty slot:
    /// the other half of a [`SwapRule::take`] whose bound [`SwapRule::give`]
    /// put back. All or nothing; the counts do not move. Refused by name: an
    /// expert that is not off the card, and more than the layer's bound leaves.
    pub fn admit(&mut self, layer: usize, ids: &[u32]) -> Result<(), SwapRuleError> {
        let room = self.room(layer)?;
        if ids.len() > room {
            return Err(SwapRuleError::AdmitPastCapacity {
                layer,
                want: ids.len(),
                room,
            });
        }
        let e = self.shape.experts;
        let mut done: Vec<usize> = Vec::with_capacity(ids.len());
        for &id in ids {
            let at = Self::index_of(layer, id, e).and_then(|i| {
                let off = self.slot[i] == Slot::Off && !self.away[i];
                off.then_some(i)
                    .ok_or(SwapRuleError::AdmitNotOff { layer, id })
            });
            match at {
                Ok(i) => {
                    self.slot[i] = Slot::Live;
                    done.push(i);
                }
                Err(x) => {
                    for i in done {
                        self.slot[i] = Slot::Off;
                    }
                    return Err(x);
                }
            }
        }
        Ok(())
    }

    /// The experts layer `layer`'s bound leaves past its card set.
    fn room(&self, layer: usize) -> Result<usize, SwapRuleError> {
        let held = self.live(layer)?.count();
        Ok(self.capacity[layer].saturating_sub(held))
    }

    /// Whether the rule holds any decode history of the sequence at hand: a
    /// live stream's heat over 0, which only an ended pass's fold writes
    /// ([`SwapRule::end_pass`]; a prompt call's rows are not counted, and its
    /// picks move no count), a stream's prior opens with
    /// ([`SwapRule::stream_open`]) and a reset or a stream's close clears.
    /// Counts carried over from the sequences before
    /// ([`SwapParams::carry`]) are no history of this one: there a row must
    /// have been kept since the last call at position 0 too.
    pub fn has_history(&self) -> bool {
        (self.decoded || !self.params.carry)
            && (0..self.live.len()).any(|stream| self.holds_rows(stream))
    }

    /// Cancel every flip currently in flight: each admitting expert stays `Slot::Off` and each
    /// victim stays `Slot::Live`, leaving heat, passes, and capacities untouched. Returns the
    /// cancelled flips.
    pub fn cancel_in_flight(&mut self) -> Vec<Flip> {
        let e = self.shape.experts;
        let cancelled = std::mem::take(&mut self.pending);
        for f in &cancelled {
            self.slot[f.layer * e + f.admit as usize] = Slot::Off;
            self.slot[f.layer * e + f.evict as usize] = Slot::Live;
            self.in_flight[f.layer] -= 1;
        }
        cancelled
    }

    /// Zero every stream's heat and the blend, leaving the placement, the
    /// streams' liveness and expected tokens, and the flips in flight as
    /// they are: the decode routing of the sequence that ran before is
    /// forgotten, the pool it shaped is not moved.
    pub fn clear_heat(&mut self) {
        self.heat.fill(0.0);
        self.counts.fill(0.0);
    }

    /// Whether a prompt call that starts at position `start` ends with its
    /// placement returned to where it began (true) or kept for the decode
    /// after it (false): what a call's end reads, once, at its start. A call
    /// at position 0 begins a sequence, and the heat the rule holds is
    /// another sequence's, so the call keeps its pick and the heat is cleared,
    /// or kept as what the card's experts are ranked by until this sequence
    /// has decoded ([`SwapParams::carry`]); a call past 0 continues a sequence
    /// whose decode routing is its own, so the call returns its pick when the
    /// rule holds any heat of it ([`SwapRule::has_history`]).
    pub fn call_history(&mut self, start: u32) -> bool {
        if start == 0 {
            self.keep_prior();
            self.decoded = false;
            if !self.params.carry {
                self.clear_heat();
            }
        }
        self.has_history()
    }

    /// [`SwapRule::prior`] from the heat as it stands, which a call at position
    /// 0 takes before it clears it; a body whose calls keep the heat takes it
    /// ahead of its own pick. A stream's heat is its
    /// kept rows' picks, times `decay` every `every` rows: an expert every row
    /// routes to settles at `every / (1 - decay)`, which a count is divided by.
    /// One that fewer rows made reads low, as less is known of it. The streams
    /// that hold rows weigh the same. A rule that never decays has no such
    /// number and keeps none.
    pub fn keep_prior(&mut self) {
        self.prior.clear();
        let settled = self.params.every as f64 / (1.0 - self.params.decay);
        let held = (0..self.live.len()).filter(|&s| self.holds_rows(s));
        let held: Vec<usize> = held.collect();
        if held.is_empty() || !settled.is_finite() {
            return;
        }
        let per = 1.0 / (settled * held.len() as f64);
        let mut prior = vec![0.0; self.cells()];
        for s in held {
            for (p, &h) in prior.iter_mut().zip(self.heat_of(s)) {
                *p += h * per;
            }
        }
        self.prior = prior;
    }

    /// Layer `layer`'s experts by the share of the kept rows that routed to
    /// each when the heat was last taken ([`SwapRule::keep_prior`]), 0 to 1 an
    /// expert for each time a row reads the layer. `None` where there was no
    /// heat, and before any was taken. The placement was shaped by those rows,
    /// so a pick behind a prompt weighs them beside the prompt's own
    /// ([`crate::reseat`]).
    /// Refused by name: a layer outside the rule.
    pub fn prior(&self, layer: usize) -> Result<Option<&[f64]>, SwapRuleError> {
        self.check_layer(layer)?;
        let e = self.shape.experts;
        Ok(self.prior.get(layer * e..(layer + 1) * e))
    }

    /// Back to the seed: every layer's card set, its away experts away, no
    /// count, no flip in flight, no observed row, boundary 0, and the streams
    /// as built: stream 0 live and the others closed, every heat zero and every
    /// expected token count 1.0.
    pub fn reset(&mut self) {
        let e = self.shape.experts;
        self.slot.fill(Slot::Off);
        self.prior.clear();
        for layer in 0..self.layers {
            let (cap, pin) = (self.capacity[layer], self.pinned[layer]);
            for i in layer * e..(layer + 1) * e {
                let r = self.rank[i] as usize;
                if self.away[i] && !self.lend {
                    self.slot[i] = Slot::Away;
                } else if r < pin {
                    self.slot[i] = Slot::Pinned;
                } else if r < cap {
                    self.slot[i] = Slot::Live;
                }
            }
        }
        self.heat.fill(0.0);
        self.live.fill(false);
        self.live[0] = true;
        self.expected.fill(1.0);
        self.counts.fill(0.0);
        self.in_flight.fill(0);
        self.pending.clear();
        self.seen.fill(false);
        self.again.clear();
        self.pass_rows = 0;
        self.passes = 0;
        self.since = 0;
        self.decoded = false;
        self.planned = 0;
        self.cand.clear();
        self.vict.clear();
        self.pairs.clear();
        self.flips.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CountRows, Flip, KeptRows, Pair, Shape, Slot, SwapParams, SwapRule, SwapRuleError,
        pair_order,
    };

    // The residency rule's hand-computed cases, its protocol, and its refusals.
    //
    // The first seven traces are the adaptive policy's hand cases of the replay's
    // self-test, each at the parameters its call ran with (the policy's defaults
    // where the call named none: margin 1.5, min count 2, cap 96); every layer
    // there holds one card slot, so one spare stands in for no per-layer limit,
    // and the replay's link delay is the live delay `d`.
    fn params(every: u64, cap: usize, margin: f64, min_count: f64, decay: f64) -> SwapParams {
        SwapParams {
            every,
            cap,
            margin,
            min_count,
            decay,
            spares: 1,
            delay: 0,
            rows: CountRows::Kept,
            carry: false,
        }
    }

    fn rule(p: SwapParams, experts: usize, top_k: usize, seed: &[&[u32]]) -> SwapRule {
        let cap: Vec<usize> = seed.iter().map(|s| s.len()).collect();
        let shape = Shape {
            experts,
            top_k,
            max_rows: 4,
        };
        SwapRule::new(p, shape, seed, &cap).expect("a valid rule")
    }

    /// One row a pass: hits per layer counted on the map each pass starts with,
    /// then observe, end the pass, plan its boundary. Returns hits per layer and
    /// every flip made.
    fn replay(r: &mut SwapRule, x: &[Vec<Vec<u32>>]) -> (Vec<usize>, Vec<Flip>) {
        let mut hits = vec![0; r.layers()];
        let mut flips = Vec::new();
        for (s, row) in x.iter().enumerate() {
            for (layer, ids) in row.iter().enumerate() {
                hits[layer] += ids
                    .iter()
                    .filter(|&&id| r.is_live(layer, id).unwrap())
                    .count();
                r.observe(layer, 0, ids).unwrap();
            }
            r.end_pass(KeptRows::prefix(1)).unwrap();
            flips.extend_from_slice(r.plan(s as u64 + 1).unwrap());
        }
        (hits, flips)
    }

    /// Steps of one-layer rows, each row the ids given.
    fn steps(rows: &[&[u32]]) -> Vec<Vec<Vec<u32>>> {
        rows.iter().map(|r| vec![r.to_vec()]).collect()
    }

    /// `n` one-layer steps routing `id` alone.
    fn repeat(id: u32, n: usize) -> Vec<Vec<Vec<u32>>> {
        vec![vec![vec![id]]; n]
    }

    /// Steps of two-layer rows of one id each.
    fn steps2(rows: &[(u32, u32)]) -> Vec<Vec<Vec<u32>>> {
        rows.iter().map(|&(a, b)| vec![vec![a], vec![b]]).collect()
    }

    fn flip(layer: usize, admit: u32, evict: u32, live_at: u64) -> Flip {
        Flip {
            layer,
            admit,
            evict,
            live_at,
        }
    }

    /// A row whose tail picks were cut is heat for the weighed picks alone, and
    /// a weighed row of no pick or of more than `top_k` is refused by name.
    #[test]
    fn a_cut_tail_is_no_heat() {
        let mut r = rule(params(2, 96, 1.5, 2.0, 1.0), 6, 3, &[&[0, 1]]);
        r.observe_weighed(0, 0, &[4, 5]).unwrap();
        r.end_pass(KeptRows::prefix(1)).unwrap();
        assert_eq!(r.usage(), [0, 0, 0, 0, 1, 1]);
        assert!(matches!(
            r.observe_weighed(0, 0, &[]),
            Err(SwapRuleError::RowLength {
                len: 0,
                top_k: 3,
                ..
            })
        ));
        assert!(matches!(
            r.observe_weighed(0, 0, &[0, 1, 2, 3]),
            Err(SwapRuleError::RowLength {
                len: 4,
                top_k: 3,
                ..
            })
        ));
        assert!(matches!(
            r.observe(0, 0, &[0, 1]),
            Err(SwapRuleError::RowLength {
                len: 2,
                top_k: 3,
                ..
            })
        ));
    }

    /// A looped layer's later visits are heat as its first is, dropped with
    /// their row, and refused by name before the row's first.
    #[test]
    fn a_later_visit_counts_with_its_row() {
        let mut r = rule(params(9, 96, 1.5, 2.0, 1.0), 4, 2, &[&[0], &[0]]);
        assert!(matches!(
            r.observe_again(1, 0, 2),
            Err(SwapRuleError::RowMissing { layer: 1, row: 0 })
        ));
        for row in 0..2 {
            r.observe(0, row, &[0, 1]).unwrap();
            r.observe(1, row, &[2, 3]).unwrap();
            r.observe_again(1, row, 2).unwrap();
            r.observe_again(1, row, 1).unwrap();
        }
        assert!(r.observe_again(1, 0, 4).is_err() && r.observe_again(2, 0, 0).is_err());
        r.end_pass(KeptRows::prefix(1)).unwrap();
        assert_eq!(r.usage(), [1, 1, 0, 0, 0, 1, 2, 1]);
        r.plan(1).unwrap();
        r.observe(0, 0, &[0, 1]).unwrap();
        r.observe(1, 0, &[2, 3]).unwrap();
        r.end_pass(KeptRows::prefix(1)).unwrap();
        assert_eq!(
            r.usage(),
            [2, 2, 0, 0, 0, 1, 3, 2],
            "a visit outlived its pass"
        );
    }

    /// Case 1: expert 2 used every step clears min count 2 and margin 1.5 over the
    /// unused resident at the first pass (boundary 2) and serves steps 2..6.
    #[test]
    fn a_hot_expert_is_admitted_at_the_first_pass() {
        let mut r = rule(params(2, 96, 1.5, 2.0, 1.0), 4, 1, &[&[0]]);
        let (hits, flips) = replay(&mut r, &repeat(2, 6));
        assert_eq!(hits, [4]);
        assert_eq!(flips, [flip(0, 2, 0, 2)]);
    }

    /// Case 2: two experts used once a pass each, with every count dropped at the
    /// pass, never reach min count 2.
    #[test]
    fn decay_keeps_alternating_experts_under_min_count() {
        let mut r = rule(params(2, 96, 1.5, 2.0, 0.0), 4, 1, &[&[0]]);
        let (hits, flips) = replay(&mut r, &steps(&[&[2], &[3], &[2], &[3], &[2], &[3]]));
        assert_eq!(hits, [0]);
        assert_eq!(flips, []);
    }

    /// Case 3: the replay's link (a copy of two and a half steps, issued after the
    /// second step) serves from step 5: made at boundary 2, live at 5, so d = 3;
    /// the victim stays on the card until then and the admitted expert is not on
    /// it before.
    #[test]
    fn a_flip_goes_live_after_the_delay() {
        let mut p = params(2, 96, 1.5, 2.0, 1.0);
        p.delay = 3;
        let mut r = rule(p, 4, 1, &[&[0]]);
        let (hits, flips) = replay(&mut r, &repeat(2, 8));
        assert_eq!(hits, [3], "steps 5, 6, 7");
        assert_eq!(flips, [flip(0, 2, 0, 5)]);

        let mut r = rule(p, 4, 1, &[&[0]]);
        let (_, flips) = replay(&mut r, &repeat(2, 4));
        assert_eq!(flips, [flip(0, 2, 0, 5)]);
        assert_eq!(r.in_flight(), [flip(0, 2, 0, 5)]);
        assert!(r.is_live(0, 0).unwrap() && !r.is_live(0, 2).unwrap());
    }

    /// Cases 4 and 5: at the pass after 4 steps expert 2 has 3 uses and the
    /// resident 0 one; 3 >= 1 + 1.5 admits it (inclusive), 3 >= 1 + 3 does not.
    #[test]
    fn the_margin_is_over_the_victims_count() {
        let x = steps(&[&[2], &[2], &[2], &[0], &[2], &[2]]);
        let mut r = rule(params(4, 96, 1.5, 2.0, 1.0), 4, 1, &[&[0]]);
        let (hits, flips) = replay(&mut r, &x);
        assert_eq!(hits, [3], "step 3 (0) and steps 4-5 (2)");
        assert_eq!(flips, [flip(0, 2, 0, 4)]);

        let mut r = rule(params(4, 96, 3.0, 2.0, 1.0), 4, 1, &[&[0]]);
        let (hits, flips) = replay(&mut r, &x);
        assert_eq!(hits, [1]);
        assert_eq!(flips, []);
    }

    /// Case 6: two uses clear margin 1.5 over an unused resident but not a
    /// minimum count of 3.
    #[test]
    fn min_count_holds_back_a_small_count() {
        let mut r = rule(params(2, 96, 1.5, 3.0, 1.0), 4, 1, &[&[0]]);
        let (_, flips) = replay(&mut r, &repeat(2, 3));
        assert_eq!(flips, []);
    }

    /// Case 7: two layers both want a flip at boundary 3; a cap of 1 over all
    /// layers admits the larger gain only (layer 1: 3 uses against layer 0's 2).
    #[test]
    fn the_cap_is_over_all_layers() {
        let p = params(3, 1, 1.5, 2.0, 1.0);
        let mut r = rule(p, 4, 1, &[&[0], &[0]]);
        let (hits, flips) = replay(&mut r, &steps2(&[(2, 2), (2, 2), (1, 2), (3, 3)]));
        assert_eq!(hits, [0, 0]);
        assert_eq!(flips, [flip(1, 2, 0, 3)]);

        let mut r = rule(p, 4, 1, &[&[0], &[0]]);
        let (hits, flips) = replay(&mut r, &steps2(&[(2, 2), (2, 2), (1, 2), (3, 2)]));
        assert_eq!(hits, [0, 1]);
        assert_eq!(flips, [flip(1, 2, 0, 3)]);
    }

    /// One layer with three spares wants three flips; a cap of 2 takes the first
    /// two by rank.
    #[test]
    fn the_cap_binds_inside_one_layer() {
        let mut p = params(2, 2, 1.5, 2.0, 1.0);
        p.spares = 3;
        let mut r = rule(p, 8, 3, &[&[0, 1, 2]]);
        let (_, flips) = replay(&mut r, &steps(&[&[5, 6, 7], &[5, 6, 7]]));
        assert_eq!(flips, [flip(0, 5, 0, 2), flip(0, 6, 1, 2)]);
    }

    /// Equal counts rank the lower id first: the candidate 3 before 5, the victim
    /// 1 before 2 (both unused). Equal gains across layers go to the lower layer
    /// first.
    #[test]
    fn ties_break_to_the_lower_id_then_the_lower_layer() {
        let mut r = rule(params(2, 96, 1.5, 2.0, 1.0), 8, 2, &[&[2, 1], &[2, 1]]);
        let row = vec![vec![5, 3], vec![3, 5]];
        let (_, flips) = replay(&mut r, &[row.clone(), row]);
        assert_eq!(flips, [flip(0, 3, 1, 2), flip(1, 3, 1, 2)]);
    }

    /// A verify pass's rejected rows never count: a history of 3-row passes that
    /// keep row 0 equals the history of those rows alone, flips and state.
    #[test]
    fn rejected_rows_leave_no_trace() {
        let p = params(1, 96, 1.5, 2.0, 1.0);
        let mut a = rule(p, 8, 1, &[&[0]]);
        let mut b = rule(p, 8, 1, &[&[0]]);
        let mut fa = Vec::new();
        let mut fb = Vec::new();
        for s in 1..=2u64 {
            a.observe(0, 0, &[2]).unwrap();
            a.observe(0, 1, &[3]).unwrap();
            a.observe(0, 2, &[4]).unwrap();
            a.end_pass(KeptRows::prefix(1)).unwrap();
            fa.extend_from_slice(a.plan(s).unwrap());
            b.observe(0, 0, &[2]).unwrap();
            b.end_pass(KeptRows::prefix(1)).unwrap();
            fb.extend_from_slice(b.plan(s).unwrap());
        }
        assert_eq!(fa, [flip(0, 2, 0, 2)]);
        assert_eq!(fa, fb);
        assert_eq!(a, b);
    }

    /// A drafted slots pass keeps each slot's accepted rows, a set that is no
    /// prefix: two slots of two rows, one row accepted each, keeps {0, 2}.
    /// The fold counts the kept rows alone — rows 1 and 3 leave no trace —
    /// while the two wrong prefix folds (all the pass's rows, a prefix of
    /// the kept count) each count a row the pass rejected or drop a kept
    /// one.
    #[test]
    fn a_set_of_kept_rows_counts_alone() {
        let counts = |end: fn(&mut SwapRule) -> Result<(), SwapRuleError>| {
            let mut r = rule(params(1, 96, 1.5, 2.0, 1.0), 8, 1, &[&[0]]);
            for (row, &id) in [2u32, 3, 4, 5].iter().enumerate() {
                r.observe(0, row, &[id]).unwrap();
            }
            end(&mut r).unwrap();
            r.heat_of(0).to_vec()
        };
        let mut want = vec![0.0; 8];
        want[2] = 1.0;
        want[4] = 1.0;
        assert_eq!(
            counts(|r| r.end_pass(KeptRows::of([0, 2]))),
            want.clone(),
            "the set {{0, 2}} counts rows 0 and 2 alone"
        );
        assert_ne!(
            counts(|r| r.end_pass(KeptRows::prefix(4))),
            want.clone(),
            "all the pass's rows is the wrong fold"
        );
        assert_ne!(
            counts(|r| r.end_pass(KeptRows::prefix(2))),
            want.clone(),
            "a prefix of the kept count is the wrong fold"
        );
    }

    /// The same kept rows, as passes of 3 kept rows and as passes of 1, plan
    /// at the same kept-row counts and make the same flips there: the rule's
    /// clock counts kept rows, not passes, so a drafted reply (a pass of
    /// several kept rows) swaps at the same kept-token rate a plain one
    /// does. Mutant: a clock that counts passes, under which the 3-row shape
    /// plans every 3 × `every` kept rows.
    #[test]
    fn the_same_kept_rows_plan_at_the_same_kept_row_counts() {
        // Every 3 kept rows a new expert takes all the routing.
        let rows: Vec<Vec<u32>> = (0..15u32).map(|i| vec![10 + i / 3]).collect();
        let p = params(3, 96, 1.5, 2.0, 0.9);
        let shape = Shape {
            experts: 32,
            top_k: 1,
            max_rows: 3,
        };
        let seed: [&[u32]; 1] = [&[0, 1, 2, 3]];
        // Drive the same kept-row sequence at a pass shape: `per` kept rows
        // a pass, each pass observed at its rows and ended at a prefix, every
        // boundary planned. Returns each flip as (kept rows so far, admit,
        // evict).
        let run = |per: usize| {
            let mut r = SwapRule::new(p, shape, &seed, &[4]).unwrap();
            let mut flips = Vec::new();
            let mut kept_rows = 0usize;
            for (b, chunk) in rows.chunks(per).enumerate() {
                for (row, ids) in chunk.iter().enumerate() {
                    r.observe(0, row, ids).unwrap();
                }
                r.end_pass(KeptRows::prefix(per)).unwrap();
                kept_rows += per;
                for &f in r.plan(b as u64 + 1).unwrap() {
                    flips.push((kept_rows, f.admit, f.evict));
                }
            }
            (flips, r.live(0).unwrap().collect::<Vec<_>>())
        };
        let (wide, wide_set) = run(3);
        let (narrow, narrow_set) = run(1);
        assert!(!wide.is_empty(), "the history makes flips");
        assert_eq!(wide, narrow);
        assert_eq!(wide_set, narrow_set);
    }

    /// Drive `passes` (kept rows a pass, every row of a pass kept) over a
    /// history in which every row routes a fresh expert, with cap 1, margin
    /// 0 and min count 1 against eight unrouted seed experts: each planning
    /// pass makes exactly one flip, so the flips stamp the plans. Returns the
    /// kept rows ended at each plan.
    fn plan_stamps(every: u64, passes: &[usize]) -> Vec<usize> {
        let p = params(every, 1, 0.0, 1.0, 0.9);
        let max_rows = passes.iter().copied().max().unwrap_or(1);
        let rows: usize = passes.iter().sum();
        let shape = Shape {
            experts: 16 + rows,
            top_k: 1,
            max_rows,
        };
        let seed: [&[u32]; 1] = [&[0, 1, 2, 3, 4, 5, 6, 7]];
        let mut r = SwapRule::new(p, shape, &seed, &[8]).unwrap();
        let (mut kept_rows, mut stamps) = (0usize, Vec::new());
        for (b, &per) in passes.iter().enumerate() {
            for row in 0..per {
                r.observe(0, row, &[16 + (kept_rows + row) as u32]).unwrap();
            }
            r.end_pass(KeptRows::prefix(per)).unwrap();
            kept_rows += per;
            let made = r.plan(b as u64 + 1).unwrap().len();
            assert!(made <= 1, "cap 1 makes one flip a plan at most");
            if made == 1 {
                stamps.push(kept_rows);
            }
        }
        stamps
    }

    /// Plans come every `every` kept rows whatever rows a pass keeps: the
    /// k-th plan is at the first boundary whose ended passes have kept
    /// k × `every` rows, for passes of 1, 2 and 3 rows at `every` 4, so a
    /// drafted reply plans as often a kept row as a plain one. A pass of
    /// one kept row plans at every boundary that is a multiple of `every`,
    /// the boundaries a clock that counts passes plans at: plain decode is
    /// the same under either. Mutants: a plan that drops the rows past
    /// `every` (3-row passes plan at 6, 12, 18 and 24), a clock that counts
    /// passes (3-row passes plan at 12 and 24).
    #[test]
    fn plans_come_every_every_kept_rows_whatever_a_pass_keeps() {
        let every = 4usize;
        for per in [1usize, 2, 3] {
            let passes = vec![per; 24 / per];
            let want: Vec<usize> = (1..=6).map(|k| (k * every).div_ceil(per) * per).collect();
            assert_eq!(plan_stamps(every as u64, &passes), want, "passes of {per}");
        }
        assert_eq!(plan_stamps(4, &[3; 8]), [6, 9, 12, 18, 21, 24]);
        assert_eq!(plan_stamps(4, &[1; 24]), [4, 8, 12, 16, 20, 24]);
    }

    /// A boundary plans once at most: a pass that keeps 9 rows at `every` 4
    /// plans at its boundary, and the rows past two `every`s carry below
    /// `every` (1), so the next plans come at 12 and 16 kept rows. Mutants: a
    /// carry with no bound (a second plan at 10), a plan that drops the rows
    /// past `every` (the next plan at 13).
    #[test]
    fn a_wide_pass_plans_once_and_carries_the_rest_below_every() {
        let mut passes = vec![9usize];
        passes.extend([1; 7]);
        assert_eq!(plan_stamps(4, &passes), [9, 12, 16]);
    }

    /// A mask holds rows 0..64 alone, so a pass bound of 64 or more holds no
    /// kept row at or past it: a legal keep checked against one is granted
    /// ([`SwapRule::end_pass`]'s `KeptPastRows` refusal names a row the pass
    /// observed).
    #[test]
    fn a_pass_bound_of_64_holds_no_kept_row() {
        assert_eq!(KeptRows::of([0, 63]).past(64), None);
        assert_eq!(KeptRows::prefix(64).past(64), None);
        // A bound under 64 still names its lowest kept row at or past it.
        assert_eq!(KeptRows::of([2, 40]).past(3), Some(40));
        assert_eq!(KeptRows::of([2, 40]).past(2), Some(2));
        assert_eq!(KeptRows::of([2, 40]).past(41), None);
    }

    /// A small deterministic history: 3 layers of 16 experts, top-2, passes of 1
    /// to 3 rows keeping 1 to all of them.
    fn history(r: &mut SwapRule, passes: u64) -> Vec<Flip> {
        let mut x: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let mut flips = Vec::new();
        for b in 1..=passes {
            let rows = (next() % 3 + 1) as usize;
            for row in 0..rows {
                for layer in 0..3 {
                    let a = (next() % 6 + 4 * layer as u64 % 10) as u32;
                    let c = (a + 1 + (next() % 5) as u32) % 16;
                    r.observe(layer, row, &[a, c]).unwrap();
                }
            }
            let kept = (next() as usize) % rows + 1;
            r.end_pass(KeptRows::prefix(kept)).unwrap();
            flips.extend_from_slice(r.plan(b).unwrap());
        }
        flips
    }

    fn history_rule() -> SwapRule {
        let seed: [&[u32]; 3] = [&[0, 1, 2, 3], &[4, 5, 6, 7], &[8, 9, 10, 11]];
        let shape = Shape {
            experts: 16,
            top_k: 2,
            max_rows: 3,
        };
        SwapRule::new(SwapParams::mid(2), shape, &seed, &[4, 4, 4]).unwrap()
    }

    #[test]
    fn the_same_history_gives_the_same_flips() {
        let mut a = history_rule();
        let mut b = history_rule();
        let fa = history(&mut a, 200);
        assert!(!fa.is_empty(), "the history makes flips");
        assert_eq!(fa, history(&mut b, 200));
        assert_eq!(a, b);
    }

    #[test]
    fn reset_is_a_fresh_rule() {
        let mut a = history_rule();
        let first = history(&mut a, 200);
        a.reset();
        assert_eq!(a, history_rule());
        assert_eq!(history(&mut a, 200), first);
    }

    /// Two layers of 8 experts, 3 card slots each, the first pinned; layer
    /// 1's expert 7 away.
    fn placed(seed: [&[u32]; 2]) -> SwapRule {
        let shape = Shape {
            experts: 8,
            top_k: 1,
            max_rows: 4,
        };
        let p = params(100, 96, 1.5, 2.0, 0.9);
        SwapRule::new_placed(p, shape, &seed, &[3, 3], &[1, 1], &[&[], &[7]]).expect("a valid rule")
    }

    /// The usage counts every kept row and a reset keeps it; a reseed keeps
    /// each layer's pinned expert first, skips the away one, leaves the card
    /// set until the reset, which lands the rule a fresh one from the new
    /// lists would be. Each refusal leaves the rule unchanged.
    #[test]
    fn a_reseed_lands_at_the_reset_and_keeps_the_pinned() {
        let mut r = placed([&[0, 1, 2, 3], &[0, 1, 2, 3]]);
        replay(&mut r, &steps2(&[(5, 6), (5, 6), (4, 6)]));
        let used = |r: &SwapRule, layer: usize, id: usize| r.usage()[layer * 8 + id];
        assert_eq!((used(&r, 0, 5), used(&r, 0, 4), used(&r, 1, 6)), (2, 1, 3));
        let before = r.clone();
        for (order, want) in [
            (vec![&[5u32, 4, 0, 3][..]], "Shape"),
            (vec![&[5, 5, 0, 3][..], &[6, 1, 2]], "SeedDuplicate"),
            (vec![&[5, 8][..], &[6, 1, 2]], "ExpertOutOfRange"),
            (vec![&[5][..], &[6, 1, 2]], "SeedUnderCapacity"),
            (vec![&[5, 4][..], &[6, 7]], "SeedUnderCapacity"),
        ] {
            let e = r.reseed(&order).unwrap_err();
            assert!(format!("{e:?}").starts_with(want), "{e:?}");
            assert_eq!(r, before);
        }
        r.reseed(&[&[5, 4, 0, 3], &[6, 7, 1, 2]]).unwrap();
        assert!(r.is_live(0, 1).unwrap() && !r.is_live(0, 5).unwrap());
        assert_eq!(
            (r.seed(0).unwrap(), r.seed(1).unwrap()),
            (vec![0, 5, 4], vec![0, 6, 1])
        );
        r.reset();
        assert_eq!(r, placed([&[0, 5, 4, 3], &[0, 6, 1, 2]]));
        assert_eq!(used(&r, 1, 6), 3);
    }

    /// Flips made at a boundary where earlier flips go live see the map after
    /// them: at d = every the victim of the second flip is the first's admit.
    #[test]
    fn flips_land_before_the_pass_plans() {
        let mut p = params(2, 96, 1.5, 2.0, 0.0);
        p.delay = 2;
        let mut r = rule(p, 4, 1, &[&[0]]);
        let (_, flips) = replay(&mut r, &steps(&[&[2], &[2], &[3], &[3]]));
        assert_eq!(flips, [flip(0, 2, 0, 4), flip(0, 3, 2, 6)]);
    }

    /// Every 4 steps a new expert, 10, 11, 12, …, takes all a layer's routing.
    fn a_new_hot_expert_every_pass() -> Vec<Vec<Vec<u32>>> {
        (0..24u32).map(|s| vec![vec![10 + s / 4]]).collect()
    }

    /// A layer never has more flips in flight than spares: at the mid rule with
    /// d = 8 = 2 × every and one spare, a layer flips at every other planning
    /// pass.
    #[test]
    fn one_spare_holds_one_flip_in_flight() {
        let mut r = rule(SwapParams::mid(8), 32, 1, &[&[0, 1, 2, 3]]);
        let (_, flips) = replay(&mut r, &a_new_hot_expert_every_pass());
        assert_eq!(
            flips,
            [flip(0, 10, 0, 12), flip(0, 12, 1, 20), flip(0, 14, 2, 28)]
        );
    }

    /// Two spares at d = 8 flip at every planning pass while the victims'
    /// counts leave the margin, and never hold a third flip.
    #[test]
    fn two_spares_hold_two_flips_in_flight() {
        let mut p = SwapParams::mid(8);
        p.spares = 2;
        let mut r = rule(p, 32, 1, &[&[0, 1, 2, 3]]);
        let (_, flips) = replay(&mut r, &a_new_hot_expert_every_pass());
        assert_eq!(
            flips,
            [
                flip(0, 10, 0, 12),
                flip(0, 11, 1, 16),
                flip(0, 12, 2, 20),
                flip(0, 13, 3, 24)
            ]
        );
    }

    /// The opening relayout: per layer the most-used off-card experts against
    /// the least-used on it while the admitted count is higher; gains across
    /// layers largest first, ties to the lower layer; live at once. Layer 1's
    /// residents tie at 1 use: the worse-ranked seed expert 5 leaves first.
    #[test]
    fn open_relays_out_from_whole_prompt_counts() {
        let seed: [&[u32]; 2] = [&[0, 1], &[4, 5]];
        let fresh = || rule(params(4, 24, 3.0, 2.0, 0.9), 6, 1, &seed);
        let counts = [1, 5, 3, 3, 0, 2, 4, 4, 0, 0, 1, 1];
        let mut r = fresh();
        assert_eq!(
            r.open(&counts, 2).unwrap(),
            [flip(1, 0, 5, 0), flip(1, 1, 4, 0)]
        );
        assert_eq!(r.live(1).unwrap().collect::<Vec<_>>(), [0, 1]);
        assert_eq!(r.live(0).unwrap().collect::<Vec<_>>(), [0, 1]);
        let mut r = fresh();
        assert_eq!(
            r.open(&counts, usize::MAX).unwrap(),
            [flip(1, 0, 5, 0), flip(1, 1, 4, 0), flip(0, 2, 0, 0)]
        );
        assert_eq!(r.live(0).unwrap().collect::<Vec<_>>(), [1, 2]);
    }

    /// A 512-row prompt that routes only 5 and 6 leaves the residents 3, 1, 2
    /// and 0 tied at 0 uses: the worst-ranked resident leaves first (0, then 2),
    /// and of the tied 5 and 6 the better-ranked 6 enters first; by id alone it
    /// would be 5 for 0, then 6 for 1.
    #[test]
    fn open_breaks_raw_zero_ties_by_seed_rank() {
        let seed: [&[u32]; 1] = [&[3, 1, 2, 0, 6, 5]];
        let shape = Shape {
            experts: 8,
            top_k: 2,
            max_rows: 1,
        };
        let mut r = SwapRule::new(SwapParams::mid(0), shape, &seed, &[4]).unwrap();
        let mut counts = [0u32; 8];
        for _ in 0..512 {
            for id in [5, 6] {
                counts[id] += 1;
            }
        }
        assert_eq!(
            r.open(&counts, usize::MAX).unwrap(),
            [flip(0, 6, 0, 0), flip(0, 5, 2, 0)]
        );
        assert_eq!(r.live(0).unwrap().collect::<Vec<_>>(), [1, 3, 5, 6]);
    }

    /// Pinned seed experts are never a victim: an opening relayout that would
    /// swap out every resident leaves the pinned one, and a reset brings the
    /// pinned rule back to its own fresh state, not the unpinned one's.
    #[test]
    fn a_pinned_expert_is_never_a_victim() {
        let seed: [&[u32]; 1] = [&[0, 1, 2, 3]];
        let shape = Shape {
            experts: 8,
            top_k: 1,
            max_rows: 1,
        };
        let pinned =
            |p: usize| SwapRule::new_pinned(SwapParams::mid(0), shape, &seed, &[3], &[p]).unwrap();
        let counts = [0, 0, 0, 0, 9, 9, 9, 9];
        let mut r = pinned(1);
        assert_eq!(
            r.open(&counts, usize::MAX).unwrap(),
            [flip(0, 4, 2, 0), flip(0, 5, 1, 0)]
        );
        assert_eq!(r.live(0).unwrap().collect::<Vec<_>>(), [0, 4, 5]);
        r.reset();
        assert_eq!(r, pinned(1));
        assert_ne!(r, pinned(0));

        let mut r = pinned(2);
        let (_, flips) = replay(&mut r, &repeat(6, 8));
        assert_eq!(flips, [flip(0, 6, 2, 4)], "the unpinned resident 2 leaves");
        let mut r = pinned(3);
        let (_, flips) = replay(&mut r, &repeat(6, 8));
        assert_eq!(flips, [], "every resident pinned: no victim");
        assert_eq!(
            SwapRule::new_pinned(SwapParams::mid(0), shape, &seed, &[3], &[4]).unwrap_err(),
            SwapRuleError::PinnedOverCapacity {
                layer: 0,
                pinned: 4,
                capacity: 3
            }
        );
        assert!(matches!(
            SwapRule::new_pinned(SwapParams::mid(0), shape, &seed, &[3], &[1, 1]).unwrap_err(),
            SwapRuleError::Shape { .. }
        ));
    }

    /// A tail release's rule half: the coldest are the victims a planning
    /// pass would evict (fewest uses first, then the lower id, the pinned
    /// never one), `take` empties the card set of exactly those with the
    /// layer's bound — so its seed, the target its reset returns to —
    /// shrinking by as many, all or nothing; `give` grows the bound back and
    /// past the ranked seed is refused. Mutant: a coldest that includes the
    /// pinned.
    #[test]
    fn a_tail_release_takes_the_coldest_and_shrinks_the_bound() {
        let shape = Shape {
            experts: 8,
            top_k: 1,
            max_rows: 2,
        };
        let seed: [&[u32]; 1] = [&[0, 1, 2, 3, 4]];
        let mut r = SwapRule::new_pinned(params(2, 96, 1.5, 2.0, 1.0), shape, &seed, &[5], &[1])
            .expect("a valid rule");
        r.observe(0, 0, &[1]).expect("a row");
        r.observe(0, 1, &[2]).expect("a row");
        r.end_pass(KeptRows::of([0, 1])).expect("both kept");
        r.plan(1).expect("boundary 1");
        // 1 and 2 are warm, 3 and 4 cold at 0 uses, 0 pinned: the coldest
        // two are 3 and 4, the order a planning pass evicts in.
        assert_eq!(r.coldest(0, 2).expect("two coldest"), [3, 4]);
        assert_eq!(
            r.coldest(0, 5).expect_err("past the pool").to_string(),
            "layer 0's 5 coldest victims over its 4 live, unpinned residents"
        );
        r.take(0, &[3, 4]).expect("two off the card");
        assert_eq!(r.live(0).expect("a layer").collect::<Vec<_>>(), [0, 1, 2]);
        assert_eq!(r.seed(0).expect("a layer"), [0, 1, 2]);
        let before = r.clone();
        assert_eq!(
            r.take(0, &[0]).expect_err("the pinned one").to_string(),
            "layer 0's expert 0 taken off the card, which is not a live unpinned resident \
             outside every flip in flight"
        );
        assert_eq!(r, before, "a refused take leaves the rule unchanged");
        r.give(0, 2).expect("the bound back");
        assert_eq!(r.seed(0).expect("a layer"), [0, 1, 2, 3, 4]);
        assert_eq!(
            r.give(0, 4).expect_err("past the seed").to_string(),
            "layer 0's seed list names 5 experts, fewer than its 9 card slots: the rule never \
             fills an empty slot"
        );
        r.reset();
        assert_eq!(
            r.live(0).expect("a layer").collect::<Vec<_>>(),
            [0, 1, 2, 3, 4],
            "the reset returns to the grown bound's seed"
        );
    }

    /// Empty slots a grown bound leaves are filled with the experts off the card the streams used
    /// most, then in the seed's order, never an away one; each refusal leaves the rule unchanged.
    ///
    /// FAIL-first: a `warmest_off` by id alone answers [1, 2] on the first assertion, one that
    /// ignores the heat [4, 3]; an `admit` that skips the bound takes the third expert.
    #[test]
    fn empty_slots_take_the_warmest_experts_off_the_card() {
        let shape = Shape {
            experts: 8,
            top_k: 1,
            max_rows: 2,
        };
        let seed: [&[u32]; 1] = [&[0, 5, 4, 3, 2, 1, 6]];
        let p = params(100, 96, 1.5, 2.0, 1.0);
        let mut r =
            SwapRule::new_placed(p, shape, &seed, &[4], &[1], &[&[7]]).expect("a valid rule");
        assert_eq!(r.warmest_off(0).expect("a layer"), [0u32; 0], "a full set");
        r.take(0, &[4, 3]).expect("two off the card");
        assert_eq!(r.warmest_off(0).expect("a layer"), [0u32; 0], "its bound");
        r.give(0, 2).expect("the bound back");
        assert_eq!(r.warmest_off(0).expect("a layer"), [4, 3], "the seed's");
        for (pass, id) in [(1, 2), (2, 7)] {
            r.observe(0, 0, &[id]).expect("a row");
            r.end_pass(KeptRows::prefix(1)).expect("kept");
            r.plan(pass).expect("a boundary");
        }
        assert_eq!(r.warmest_off(0).expect("a layer"), [2, 4], "the used one");

        let before = r.clone();
        for (ids, why) in [
            (
                &[2, 5][..],
                "layer 0's expert 5 put into an empty card slot, which is not off the card and \
                 outside every flip in flight",
            ),
            (
                &[7],
                "layer 0's expert 7 put into an empty card slot, which is not off the card and \
                 outside every flip in flight",
            ),
            (
                &[2, 4, 3],
                "3 experts put into layer 0's empty card slots, of which its bound leaves 2",
            ),
        ] {
            assert_eq!(r.admit(0, ids).expect_err("refused").to_string(), why);
            assert_eq!(r, before, "a refused admit leaves the rule unchanged");
        }
        r.admit(0, &[2, 4]).expect("both slots");
        assert_eq!(
            r.live(0).expect("a layer").collect::<Vec<_>>(),
            [0, 2, 4, 5]
        );
        assert_eq!(r.warmest_off(0).expect("a layer"), [0u32; 0]);
    }

    /// A fill past the seed's own experts needs the seed list to rank them: a layer of 8
    /// experts whose card set is 3 grows by 5 when the list names all 8 (the machine's
    /// reserve for an elastic load, `seed_tail`), the reset returns to the grown seed, and a
    /// list that names only the 3 refuses the same growth.
    ///
    /// FAIL-first: a rule that took the 3-expert list's growth would pass the second half; a
    /// seed that did not carry the tail would make the first `give` fail.
    #[test]
    fn a_seed_list_that_ranks_the_reserve_lets_the_card_set_grow_past_it() {
        let p = params(1, 4, 1.5, 2.0, 0.5);
        let shape = Shape {
            experts: 8,
            top_k: 2,
            max_rows: 4,
        };
        let mut wide = SwapRule::new(p, shape, &[&[0, 1, 2, 3, 4, 5, 6, 7]], &[3]).expect("rule");
        wide.give(0, 5).expect("the reserve ranked");
        assert_eq!(wide.seed(0).expect("a layer"), [0, 1, 2, 3, 4, 5, 6, 7]);
        wide.reset();
        assert_eq!(
            wide.live(0).expect("a layer").collect::<Vec<_>>(),
            [0, 1, 2, 3, 4, 5, 6, 7],
            "the reset returns to the grown seed"
        );
        let mut narrow = SwapRule::new(p, shape, &[&[0, 1, 2]], &[3]).expect("rule");
        assert!(
            narrow.give(0, 1).is_err(),
            "a seed that ranks only the live experts has nothing to grow into"
        );
    }

    /// `give_cap` answers what `give` would set and the refusal it would make, and changes
    /// nothing: a caller that restores several layers asks it of every layer before it gives
    /// the first, so a layer the seed list cannot grow leaves none restored.
    ///
    /// FAIL-first: a `give_cap` that sets the bound (the old `give` body) fails the unchanged
    /// rule assertion; one that skips the ranked-list check returns `Ok` on the narrow layer.
    #[test]
    fn give_cap_reads_the_bound_and_the_refusal_and_changes_nothing() {
        let p = params(1, 4, 1.5, 2.0, 0.5);
        let shape = Shape {
            experts: 8,
            top_k: 2,
            max_rows: 4,
        };
        let mut r = SwapRule::new(p, shape, &[&[0, 1, 2, 3, 4, 5, 6, 7], &[0, 1, 2]], &[3, 3])
            .expect("rule");
        let before = r.clone();
        assert_eq!(r.give_cap(0, 5).expect("the reserve ranked"), 8);
        assert!(
            r.give_cap(1, 1).is_err(),
            "layer 1's list ranks only its live"
        );
        assert!(r.give_cap(2, 1).is_err(), "no layer 2");
        assert_eq!(r, before, "a read changes nothing");
        r.give(0, 5).expect("give agrees with give_cap");
        assert_eq!(r.seed(0).expect("a layer").len(), 8);
        assert!(r.give(1, 1).is_err(), "and refuses what give_cap refused");
    }

    /// An away expert is never admitted, however hot, and never in the card
    /// set: the opening relayout and a planning pass take the next candidate,
    /// a reset keeps it away, and the seed and pinned accessors read the
    /// rule's own lists.
    #[test]
    fn an_away_expert_is_never_admitted() {
        let seed: [&[u32]; 1] = [&[0, 1, 2, 3]];
        let shape = Shape {
            experts: 8,
            top_k: 1,
            max_rows: 1,
        };
        let placed = |away: &[u32]| {
            SwapRule::new_placed(SwapParams::mid(0), shape, &seed, &[3], &[1], &[away]).unwrap()
        };
        let counts = [0, 0, 0, 0, 9, 8, 0, 0];
        let mut r = placed(&[4]);
        assert_eq!(
            r.open(&counts, usize::MAX).unwrap(),
            [flip(0, 5, 2, 0)],
            "4 is away: 5 enters, and only one victim goes"
        );
        assert_eq!(r.live(0).unwrap().collect::<Vec<_>>(), [0, 1, 5]);
        assert!(!r.is_live(0, 4).unwrap());
        r.reset();
        assert_eq!(r, placed(&[4]));
        assert_ne!(r, placed(&[]));
        assert_eq!(r.seed(0).unwrap(), [0, 1, 2]);
        assert_eq!(r.pinned(0).unwrap(), 1);
        assert!(r.seed(1).is_err() && r.pinned(1).is_err());

        let mut r = placed(&[6]);
        let (_, flips) = replay(&mut r, &repeat(6, 12));
        assert_eq!(flips, [], "the only routed expert is away");
        assert!(r.live(0).unwrap().all(|id| id != 6));
        let mut r = placed(&[]);
        let (_, flips) = replay(&mut r, &repeat(6, 12));
        assert!(
            !flips.is_empty(),
            "the same trace admits 6 when it is not away"
        );

        let refused = |away: &[u32]| {
            SwapRule::new_placed(SwapParams::mid(0), shape, &seed, &[3], &[0], &[away]).unwrap_err()
        };
        assert_eq!(refused(&[3]), SwapRuleError::AwayInSeed { layer: 0, id: 3 });
        assert_eq!(
            refused(&[5, 5]),
            SwapRuleError::AwayDuplicate { layer: 0, id: 5 }
        );
        assert!(matches!(
            refused(&[8]),
            SwapRuleError::ExpertOutOfRange { .. }
        ));
        assert!(matches!(
            SwapRule::new_placed(SwapParams::mid(0), shape, &seed, &[3], &[0], &[&[], &[]])
                .unwrap_err(),
            SwapRuleError::Shape { .. }
        ));
    }

    /// A rule that lends its away experts admits one in a planning pass and
    /// takes it off the card again as an ordinary victim, never admits one in
    /// the opening relayout or a call's pick, and returns to the seed with it
    /// off the card. Mutants: `with_lend` leaving the experts `Away` — the
    /// planning pass admits none; the call's pick and the relayout dropping
    /// the away filter — both admit 6; `reseed` or `reset` keeping the away
    /// filter under a lend — the seed names 6 and the card set lacks it.
    #[test]
    fn a_lending_rule_admits_an_away_expert_in_a_plan_only() {
        let seed: [&[u32]; 1] = [&[0, 1, 2, 3]];
        let shape = Shape {
            experts: 8,
            top_k: 1,
            max_rows: 1,
        };
        let lending = || {
            SwapRule::new_placed(SwapParams::mid(0), shape, &seed, &[3], &[1], &[&[6]])
                .unwrap()
                .with_lend()
                .unwrap()
        };
        let mut r = lending();
        assert!(r.lends());
        let trace = [repeat(6, 12), repeat(7, 40), repeat(5, 40)].concat();
        let (_, flips) = replay(&mut r, &trace);
        let admitted = flips.iter().position(|f| f.admit == 6);
        let evicted = flips.iter().position(|f| f.evict == 6);
        assert!(
            admitted.is_some(),
            "6 is away and the only routed expert: a planning pass lends it"
        );
        assert!(
            evicted > admitted,
            "6 went cold on the card: it is a victim like any resident, after its admit"
        );

        let mut r = lending();
        let counts = [0, 0, 0, 0, 0, 0, 9, 0];
        assert_eq!(
            r.open(&counts, usize::MAX).unwrap(),
            [],
            "the opening relayout leaves an away expert off the card"
        );
        let mut picks = Vec::new();
        r.call_pick(0, &counts, 3, 1, &mut picks).unwrap();
        assert_eq!(picks, [], "so does a call's pick");

        let mut r = lending();
        replay(&mut r, &repeat(6, 12));
        r.reset();
        assert_eq!(r, lending(), "a reset takes 6 off the card, still lent");
        assert_ne!(r, placed_not_lending(&seed, shape));

        let mut started = lending();
        replay(&mut started, &repeat(6, 1));
        assert!(matches!(
            started.with_lend(),
            Err(SwapRuleError::Shape { .. })
        ));

        // A seed names a lent expert: after the reset it is on the card, in
        // the place of the seed's last; a rule that does not lend leaves 6
        // unranked and away.
        let mut r = lending();
        r.reseed(&[&[0, 1, 6]]).unwrap();
        r.reset();
        assert_eq!(r.live(0).unwrap().collect::<Vec<_>>(), [0, 1, 6]);
        let mut r = placed_not_lending(&seed, shape);
        r.reseed(&[&[0, 1, 6, 2]]).unwrap();
        r.reset();
        assert_eq!(r.live(0).unwrap().collect::<Vec<_>>(), [0, 1, 2]);
    }

    fn placed_not_lending(seed: &[&[u32]; 1], shape: Shape) -> SwapRule {
        SwapRule::new_placed(SwapParams::mid(0), shape, seed, &[3], &[1], &[&[6]]).unwrap()
    }

    #[test]
    fn undefined_input_is_refused_by_name() {
        use SwapRuleError as E;
        let shape = Shape {
            experts: 4,
            top_k: 2,
            max_rows: 2,
        };
        let p = params(2, 4, 1.5, 2.0, 0.9);
        let new =
            |p, seed: &[&[u32]], cap: &[usize]| SwapRule::new(p, shape, seed, cap).unwrap_err();
        let ranked = SwapRule::new(p, shape, &[&[2, 0, 3]], &[2]).unwrap();
        assert_eq!(ranked.live(0).unwrap().collect::<Vec<_>>(), [0, 2]);
        assert_eq!(
            new(p, &[&[0]], &[2]),
            E::SeedUnderCapacity {
                layer: 0,
                seed: 1,
                capacity: 2
            }
        );
        assert_eq!(
            new(p, &[&[1, 1]], &[2]),
            E::SeedDuplicate { layer: 0, id: 1 }
        );
        assert_eq!(
            new(p, &[&[0, 4]], &[2]),
            E::ExpertOutOfRange {
                layer: 0,
                id: 4,
                experts: 4
            }
        );
        assert!(matches!(
            SwapRule::new(
                p,
                Shape {
                    experts: 4,
                    top_k: 2,
                    max_rows: 65
                },
                &[&[0]],
                &[1]
            )
            .unwrap_err(),
            E::Shape { .. }
        ));
        let mut bad = p;
        bad.decay = 1.5;
        assert!(matches!(
            new(bad, &[&[0]], &[1]),
            E::Param { name: "decay", .. }
        ));
        let mut bad = p;
        bad.margin = f64::NAN;
        assert!(matches!(
            new(bad, &[&[0]], &[1]),
            E::Param { name: "margin", .. }
        ));
        let mut bad = p;
        bad.spares = 0;
        assert!(matches!(
            new(bad, &[&[0]], &[1]),
            E::Param { name: "spares", .. }
        ));

        let mut r = SwapRule::new(p, shape, &[&[0], &[1]], &[1, 1]).unwrap();
        assert_eq!(
            r.observe(2, 0, &[0, 1]),
            Err(E::LayerOutOfRange {
                layer: 2,
                layers: 2
            })
        );
        assert_eq!(
            r.observe(0, 2, &[0, 1]),
            Err(E::RowOutOfRange {
                row: 2,
                max_rows: 2
            })
        );
        assert_eq!(
            r.observe(0, 0, &[0]),
            Err(E::RowLength {
                layer: 0,
                row: 0,
                len: 1,
                top_k: 2
            })
        );
        assert_eq!(
            r.observe(0, 0, &[0, 7]),
            Err(E::ExpertOutOfRange {
                layer: 0,
                id: 7,
                experts: 4
            })
        );
        assert_eq!(
            r.observe(0, 0, &[3, 3]),
            Err(E::DuplicateId {
                layer: 0,
                row: 0,
                id: 3
            })
        );
        assert_eq!(
            r.is_live(0, 4),
            Err(E::ExpertOutOfRange {
                layer: 0,
                id: 4,
                experts: 4
            })
        );
        assert_eq!(r.plan(1), Err(E::PassNotEnded { boundary: 1 }));
        r.observe(0, 0, &[0, 1]).unwrap();
        assert_eq!(
            r.observe(0, 0, &[2, 3]),
            Err(E::RowObservedTwice { layer: 0, row: 0 })
        );
        assert_eq!(r.open(&[0; 8], 1), Err(E::RowsPending { rows: 1 }));
        assert_eq!(
            r.end_pass(KeptRows::prefix(2)),
            Err(E::KeptPastRows { kept: 2, rows: 1 })
        );
        assert_eq!(
            r.end_pass(KeptRows::prefix(1)),
            Err(E::RowMissing { layer: 1, row: 0 })
        );
        assert_eq!(
            r.end_pass(KeptRows::of([1])),
            Err(E::KeptPastRows { kept: 1, rows: 1 })
        );
        r.observe(0, 1, &[2, 3]).unwrap();
        assert_eq!(
            r.end_pass(KeptRows::of([1])),
            Err(E::RowMissing { layer: 1, row: 1 })
        );
        r.observe(1, 0, &[0, 1]).unwrap();
        r.end_pass(KeptRows::prefix(1)).unwrap();
        assert_eq!(
            r.end_pass(KeptRows::prefix(0)),
            Err(E::PlanSkipped { boundary: 1 })
        );
        assert_eq!(
            r.plan(2),
            Err(E::Boundary {
                got: 2,
                expected: 1
            })
        );
        assert_eq!(r.plan(1).unwrap(), []);
        assert_eq!(r.open(&[0; 7], 1), Err(E::CountsShape { len: 7, want: 8 }));
    }

    mod fixture {
        use super::super::{CountRows, Flip, KeptRows, Shape, SwapParams, SwapRule};

        // The residency rule against the fixtures of `tools/ref/router-residency.py`
        // (`tests/data/swaprule-fixture.json` for `plan`, `swaprule-open-fixture.json`
        // for `open`, `-pinned-` and `-away-` for those states; each
        // `header.command` names the command that wrote it).
        /// Just enough JSON for the fixture: objects, arrays, numbers, strings.
        #[derive(Debug)]
        enum Json {
            Num(f64),
            Str(String),
            Arr(Vec<Json>),
            Obj(Vec<(String, Json)>),
        }

        struct Parser<'a> {
            s: &'a [u8],
            at: usize,
        }

        impl Parser<'_> {
            fn ws(&mut self) {
                while self.s.get(self.at).is_some_and(u8::is_ascii_whitespace) {
                    self.at += 1;
                }
            }

            fn eat(&mut self, c: u8) {
                self.ws();
                assert_eq!(
                    self.s.get(self.at),
                    Some(&c),
                    "fixture: '{}' at byte {}",
                    c as char,
                    self.at
                );
                self.at += 1;
            }

            fn value(&mut self) -> Json {
                self.ws();
                match self.s[self.at] {
                    b'{' => {
                        self.at += 1;
                        let mut kv = Vec::new();
                        self.ws();
                        if self.s[self.at] == b'}' {
                            self.at += 1;
                            return Json::Obj(kv);
                        }
                        loop {
                            let Json::Str(k) = self.value() else {
                                panic!("fixture: a key at byte {}", self.at)
                            };
                            self.eat(b':');
                            kv.push((k, self.value()));
                            self.ws();
                            self.at += 1;
                            match self.s[self.at - 1] {
                                b',' => {}
                                b'}' => return Json::Obj(kv),
                                c => panic!("fixture: '{}' at byte {}", c as char, self.at - 1),
                            }
                        }
                    }
                    b'[' => {
                        self.at += 1;
                        let mut v = Vec::new();
                        self.ws();
                        if self.s[self.at] == b']' {
                            self.at += 1;
                            return Json::Arr(v);
                        }
                        loop {
                            v.push(self.value());
                            self.ws();
                            self.at += 1;
                            match self.s[self.at - 1] {
                                b',' => {}
                                b']' => return Json::Arr(v),
                                c => panic!("fixture: '{}' at byte {}", c as char, self.at - 1),
                            }
                        }
                    }
                    b'"' => {
                        let start = self.at + 1;
                        let len = self.s[start..]
                            .iter()
                            .position(|&c| c == b'"')
                            .expect("fixture: an unterminated string");
                        assert!(
                            !self.s[start..start + len].contains(&b'\\'),
                            "fixture: an escaped string"
                        );
                        self.at = start + len + 1;
                        Json::Str(String::from_utf8(self.s[start..start + len].to_vec()).unwrap())
                    }
                    _ => {
                        let start = self.at;
                        while self
                            .s
                            .get(self.at)
                            .is_some_and(|c| c.is_ascii_digit() || b"+-.eE".contains(c))
                        {
                            self.at += 1;
                        }
                        let text = std::str::from_utf8(&self.s[start..self.at]).unwrap();
                        Json::Num(
                            text.parse()
                                .unwrap_or_else(|_| panic!("fixture: number {text:?}")),
                        )
                    }
                }
            }
        }

        impl Json {
            fn find(&self, key: &str) -> Option<&Json> {
                let Json::Obj(kv) = self else {
                    panic!("fixture: {key} of a non-object")
                };
                kv.iter().find(|(k, _)| k == key).map(|(_, v)| v)
            }

            fn get(&self, key: &str) -> &Json {
                self.find(key)
                    .unwrap_or_else(|| panic!("fixture: no key {key}"))
            }

            fn num(&self) -> f64 {
                let Json::Num(n) = *self else {
                    panic!("fixture: a number, got {self:?}")
                };
                n
            }

            fn int(&self) -> u64 {
                let n = self.num();
                assert!(n >= 0.0 && n.fract() == 0.0, "fixture: an integer, got {n}");
                n as u64
            }

            fn arr(&self) -> &[Json] {
                let Json::Arr(v) = self else {
                    panic!("fixture: an array, got {self:?}")
                };
                v
            }

            fn ints(&self) -> Vec<u64> {
                self.arr().iter().map(Json::int).collect()
            }
        }

        fn parse(text: &[u8]) -> Json {
            let mut p = Parser { s: text, at: 0 };
            let v = p.value();
            p.ws();
            assert_eq!(p.at, text.len(), "fixture: bytes after the value");
            v
        }

        fn fixture() -> Json {
            parse(include_bytes!("../tests/data/swaprule-fixture.json"))
        }

        fn pinned_fixture() -> Json {
            parse(include_bytes!("../tests/data/swaprule-pinned-fixture.json"))
        }

        fn away_fixture() -> Json {
            parse(include_bytes!("../tests/data/swaprule-away-fixture.json"))
        }

        fn open_fixture() -> Json {
            parse(include_bytes!("../tests/data/swaprule-open-fixture.json"))
        }

        fn ints_u32(v: &Json) -> Vec<u32> {
            v.ints().into_iter().map(|x| x as u32).collect()
        }

        fn usizes(v: &Json) -> Vec<usize> {
            v.ints().into_iter().map(|x| x as usize).collect()
        }

        /// Each layer's seed list, ranked best first.
        fn seed_of(f: &Json) -> Vec<Vec<u32>> {
            f.get("seed").arr().iter().map(ints_u32).collect()
        }

        /// One plan case: passes of 1 to 3 rows, the first `kept[p]` of pass
        /// `p` counted, every flip in the order the rule makes it.
        fn plan_case(f: &Json) {
            let p = f.get("params");
            // The rule plans by kept rows; a file the replay wrote on its pass
            // clock holds another rule's flips.
            match *p.get("clock") {
                Json::Str(ref w) if w == "kept" => {}
                ref v => panic!("fixture: params' clock is {v:?}, not the rule's \"kept\""),
            }
            let params = SwapParams {
                every: p.get("every").int(),
                cap: p.get("cap").int() as usize,
                margin: p.get("margin").num(),
                min_count: p.get("min_count").num(),
                decay: p.get("decay").num(),
                spares: p.get("spares").int() as usize,
                delay: p.get("d").int(),
                rows: CountRows::Kept,
                carry: false,
            };
            let trace = f.get("trace").arr();
            let kept = usizes(f.get("kept"));
            let layers = trace.len();
            let max_rows = trace
                .iter()
                .flat_map(|l| l.arr().iter().map(|pass| pass.arr().len()))
                .max()
                .unwrap();
            let shape = Shape {
                experts: p.get("n_expert").int() as usize,
                top_k: p.get("top_k").int() as usize,
                max_rows,
            };
            let seed = seed_of(f);
            let seed_refs: Vec<&[u32]> = seed.iter().map(Vec::as_slice).collect();
            let capacity = usizes(p.get("capacity"));
            let pinned = p
                .find("pinned")
                .map_or_else(|| vec![0; capacity.len()], usizes);
            let away: Vec<Vec<u32>> = p.find("away").map_or_else(
                || vec![Vec::new(); capacity.len()],
                |a| a.arr().iter().map(ints_u32).collect(),
            );
            let away_refs: Vec<&[u32]> = away.iter().map(Vec::as_slice).collect();
            let mut r =
                SwapRule::new_placed(params, shape, &seed_refs, &capacity, &pinned, &away_refs)
                    .unwrap();
            let mut got = Vec::new();
            for (pass, &k) in kept.iter().enumerate() {
                for (layer, l) in trace.iter().enumerate() {
                    for (row, ids) in l.arr()[pass].arr().iter().enumerate() {
                        r.observe(layer, row, &ints_u32(ids)).unwrap();
                    }
                }
                r.end_pass(KeptRows::prefix(k)).unwrap();
                let b = pass as u64 + 1;
                got.extend(r.plan(b).unwrap().iter().map(|&fl| (b, fl)));
            }
            assert_eq!(layers, capacity.len());
            let want: Vec<(u64, Flip)> = f
                .get("flips")
                .arr()
                .iter()
                .map(|x| {
                    let flip = Flip {
                        layer: x.get("layer").int() as usize,
                        admit: x.get("in").int() as u32,
                        evict: x.get("out").int() as u32,
                        live_at: x.get("live_at").int(),
                    };
                    (x.get("boundary").int(), flip)
                })
                .collect();
            assert!(!want.is_empty());
            let first = got.iter().zip(&want).position(|(g, w)| g != w);
            assert!(
                first.is_none() && got.len() == want.len(),
                "the first differing flip, index {first:?}: rule {:?}, fixture {:?} ({} flips against {})",
                first.map(|j| got[j]),
                first.map(|j| want[j]),
                got.len(),
                want.len()
            );
        }

        /// The plan fixture's main case: d = 8, one spare, in-flight flips
        /// blocking a layer.
        #[test]
        fn the_plan_replay() {
            plan_case(&fixture());
        }

        /// The case where the cap over all layers binds, at two spares.
        #[test]
        fn the_cap_binding_replay() {
            let f = fixture();
            let case = f.get("cap_case");
            assert!(
                case.get("header").get("cap_bound").int() > 0,
                "the cap binds somewhere"
            );
            assert_eq!(case.get("params").get("spares").int(), 2);
            plan_case(case);
        }

        /// The pinned fixture: the plan fixture's seed and trace with every
        /// layer's first 8 seed experts pinned, in both its cases; the file
        /// moves flips against the unpinned rule (its header's `pinned_moved`).
        #[test]
        fn the_pinned_replay() {
            let f = pinned_fixture();
            assert!(
                f.get("header").get("pinned_moved").int() > 0,
                "pinning moves some flip"
            );
            plan_case(&f);
            plan_case(f.get("cap_case"));
        }

        /// The away fixture: the plan fixture's seed and trace with one id a layer
        /// away (on another device), in both its cases; the file moves flips
        /// against the rule with none away (its header's `away_moved`), and no
        /// flip admits an away id.
        #[test]
        fn the_away_replay() {
            let f = away_fixture();
            assert!(
                f.get("header").get("away_moved").int() > 0,
                "an away id moves some flip"
            );
            for case in [&f, f.get("cap_case")] {
                let away: Vec<Vec<u32>> = case
                    .get("params")
                    .get("away")
                    .arr()
                    .iter()
                    .map(ints_u32)
                    .collect();
                assert!(case.get("flips").arr().iter().all(|x| {
                    !away[x.get("layer").int() as usize].contains(&(x.get("in").int() as u32))
                }));
                plan_case(case);
            }
        }

        /// The open fixture: a prompt's whole counts, ties to the seed rank; the
        /// first `m` flips, then every flip on a fresh rule.
        #[test]
        fn the_opening_replay() {
            let f = open_fixture();
            let p = f.get("params");
            let e = p.get("n_expert").int() as usize;
            let shape = Shape {
                experts: e,
                top_k: p.get("top_k").int() as usize,
                max_rows: 1,
            };
            let seed = seed_of(&f);
            let seed_refs: Vec<&[u32]> = seed.iter().map(Vec::as_slice).collect();
            let capacity = usizes(p.get("capacity"));
            let fresh = || SwapRule::new(SwapParams::mid(0), shape, &seed_refs, &capacity).unwrap();
            let counts: Vec<u32> = f.get("counts").arr().iter().flat_map(ints_u32).collect();
            let mut tally = vec![0u32; counts.len()];
            for (layer, rows) in f.get("prompt").arr().iter().enumerate() {
                for ids in rows.arr() {
                    for id in ints_u32(ids) {
                        tally[layer * e + id as usize] += 1;
                    }
                }
            }
            assert_eq!(tally, counts, "the fixture's counts are its prompt's");
            let flips = |key: &str| -> Vec<Flip> {
                f.get(key)
                    .arr()
                    .iter()
                    .map(|x| Flip {
                        layer: x.get("layer").int() as usize,
                        admit: x.get("in").int() as u32,
                        evict: x.get("out").int() as u32,
                        live_at: 0,
                    })
                    .collect()
            };
            let m = p.get("m").int() as usize;
            let want = flips("flips");
            assert_eq!(want.len(), m);
            assert_eq!(fresh().open(&counts, m).unwrap(), want);
            let all = flips("flips_all");
            assert!(all.len() > m, "m cuts the pairs");
            assert_eq!(fresh().open(&counts, usize::MAX).unwrap(), all);
        }
    }

    /// A call pick over a pool of four (seed ranks 1..5, rank 0 pinned):
    /// the pool the call wants is the top of pool and off-card experts at or
    /// over the floor, by count then id; its off-card experts come in, the
    /// hottest first, each for the coldest resident left out, ties by id; a
    /// hot resident stays; an expert under the floor never ranks.
    #[test]
    fn a_call_pick_wants_the_hottest_pool_and_evicts_the_coldest() {
        let seed: [&[u32]; 1] = [&[0, 1, 2, 3, 4]];
        let shape = Shape {
            experts: 10,
            top_k: 1,
            max_rows: 1,
        };
        let r = SwapRule::new_pinned(SwapParams::mid(0), shape, &seed, &[5], &[1]).unwrap();
        //            0   1  2  3  4   5  6   7  8  9
        let counts = [99, 40, 0, 7, 0, 50, 7, 30, 3, 0];
        let mut flips = Vec::new();
        let kept = r.call_pick(0, &counts, usize::MAX, 5, &mut flips).unwrap();
        // wanted: 5 (50), 1 (40), 7 (30), 3 (7, resident, id before 6); 6 left out.
        assert_eq!(kept, 2, "residents 1 and 3 stay");
        assert_eq!(flips, [flip(0, 5, 2, 0), flip(0, 7, 4, 0)]);
        // A cap of two: only 5 and 1 wanted; 7 comes in for the next coldest.
        r.call_pick(0, &counts, 2, 5, &mut flips).unwrap();
        assert_eq!(flips, [flip(0, 5, 2, 0)]);
        // The floor over 50: nothing comes in, every resident stays.
        let kept = r.call_pick(0, &counts, usize::MAX, 51, &mut flips).unwrap();
        assert_eq!((kept, flips.len()), (4, 0));
        // An admitted count must beat its victim's: 6 ties 3 at 7 and stays out.
        let tied = [0, 9, 9, 7, 9, 0, 7, 0, 0, 0];
        r.call_pick(0, &tied, usize::MAX, 1, &mut flips).unwrap();
        assert_eq!(flips, []);
    }

    /// The pick reads only its arguments and the rule's card set: the same
    /// (counts, set, cap, floor) gives the same flips, and the rule does not
    /// move until the flips are settled.
    #[test]
    fn a_call_pick_is_a_function_of_counts_set_and_cap() {
        let seed: [&[u32]; 2] = [&[0, 1, 2], &[3, 4, 5]];
        let fresh = || rule(params(4, 24, 3.0, 2.0, 0.9), 8, 1, &seed);
        let r = fresh();
        let counts = [0, 0, 0, 0, 0, 0, 12, 11];
        let (mut a, mut b) = (Vec::new(), Vec::new());
        r.call_pick(1, &counts, 3, 1, &mut a).unwrap();
        r.call_pick(1, &counts, 3, 1, &mut b).unwrap();
        assert_eq!(a, b);
        assert_eq!(r, fresh(), "a pick moves nothing");
        // A cap of three keeps resident 3 (the tie at 0 goes to the lower id).
        assert_eq!(a, [flip(1, 6, 4, 0), flip(1, 7, 5, 0)]);
    }

    /// A rule holds history once a kept row's routes are folded into its
    /// counts, and a reset clears it: what a prompt call's end reads to put
    /// the pool back for the decode that follows (mutants: the predicate
    /// always false — every call then keeps its placement; always true — a
    /// fresh server's call restores, losing its gain).
    #[test]
    fn history_is_any_count_and_a_reset_clears_it() {
        let seed: [&[u32]; 1] = [&[0, 1, 2]];
        let mut r = rule(params(4, 24, 3.0, 2.0, 0.9), 8, 1, &seed);
        assert!(!r.has_history(), "a fresh rule holds none");
        r.observe(0, 0, &[1]).unwrap();
        r.end_pass(KeptRows::prefix(1)).unwrap();
        assert!(r.has_history(), "one kept row is history");
        r.reset();
        assert!(!r.has_history(), "a reset clears the history");
    }

    /// A call at position 0 begins a sequence: the heat the rule holds is
    /// another sequence's, so the call keeps its pick (no history) and the
    /// placement stays as it was; a call past 0 continues one and returns its
    /// pick while heat is held (mutant: the position ignored, as
    /// `.mutants/callkeep-history-ignores-pos.patch`).
    #[test]
    fn a_call_at_position_zero_keeps_its_pick_past_another_sequences_heat() {
        let seed: [&[u32]; 1] = [&[0, 1, 2]];
        let mut r = rule(params(4, 24, 3.0, 2.0, 0.9), 8, 1, &seed);
        assert!(!r.call_history(0), "a fresh server's first call keeps");
        r.observe(0, 0, &[1]).unwrap();
        r.end_pass(KeptRows::prefix(1)).unwrap();
        assert!(r.has_history(), "a decode left heat");
        assert!(r.call_history(7), "a call past 0 continues: it returns");
        assert!(r.has_history(), "and leaves the heat");
        let placed = r.slot.clone();
        assert!(!r.call_history(0), "a second sequence's call keeps");
        assert!(!r.has_history(), "the other sequence's heat is gone");
        assert_eq!(r.slot, placed, "the placement is not moved");
    }

    /// Settled flips move the card set at once and nothing else; a flip
    /// whose admit is on the card or whose evict is pinned, away, off or in
    /// a flip in flight is refused by name with the rule unchanged, even
    /// after earlier flips of the same call applied.
    #[test]
    fn settle_moves_the_card_set_all_or_nothing() {
        let seed: [&[u32]; 1] = [&[0, 1, 2, 3]];
        let shape = Shape {
            experts: 8,
            top_k: 1,
            max_rows: 1,
        };
        let fresh =
            || SwapRule::new_placed(SwapParams::mid(0), shape, &seed, &[3], &[1], &[&[7]]).unwrap();
        let mut r = fresh();
        r.settle(&[flip(0, 5, 2, 0)]).unwrap();
        assert_eq!(r.live(0).unwrap().collect::<Vec<_>>(), [0, 1, 5]);
        let before = r.clone();
        for (bad, want) in [
            (
                flip(0, 5, 2, 0),
                SwapRuleError::SettleAdmit { layer: 0, id: 5 },
            ),
            (
                flip(0, 0, 5, 0),
                SwapRuleError::SettleAdmit { layer: 0, id: 0 },
            ),
            (
                flip(0, 7, 5, 0),
                SwapRuleError::SettleAdmit { layer: 0, id: 7 },
            ),
            (
                flip(0, 4, 0, 0),
                SwapRuleError::SettleEvict { layer: 0, id: 0 },
            ),
            (
                flip(0, 4, 2, 0),
                SwapRuleError::SettleEvict { layer: 0, id: 2 },
            ),
        ] {
            assert_eq!(r.settle(&[flip(0, 6, 1, 0), bad]).unwrap_err(), want);
            assert_eq!(r, before, "{bad:?}: the rule moved");
        }
        assert!(matches!(
            r.settle(&[flip(1, 6, 1, 0)]).unwrap_err(),
            SwapRuleError::LayerOutOfRange { .. }
        ));
        assert!(matches!(
            r.settle(&[flip(0, 8, 1, 0)]).unwrap_err(),
            SwapRuleError::ExpertOutOfRange { .. }
        ));
        let mut counts = vec![0; 7];
        assert_eq!(
            r.call_pick(0, &counts, 1, 1, &mut Vec::new()).unwrap_err(),
            SwapRuleError::PickCountsShape {
                layer: 0,
                len: 7,
                want: 8
            }
        );
        counts.push(0);
        assert!(r.call_pick(1, &counts, 1, 1, &mut Vec::new()).is_err());
        // A settled flip is the rule's from here: a planning pass may evict it.
        r.settle(&[flip(0, 2, 5, 0)]).unwrap();
        assert_eq!(r.live(0).unwrap().collect::<Vec<_>>(), [0, 1, 2]);
    }

    /// A rule over a routed layer with card slots, a trunk layer with none
    /// (routed, all its experts on the host) and a layer with none that no
    /// pass routes; its counts are read at stream 0's heat.
    fn unrouted_rule(listed: &[usize]) -> Result<SwapRule, SwapRuleError> {
        let shape = Shape {
            experts: 4,
            top_k: 2,
            max_rows: 2,
        };
        let seed: [&[u32]; 3] = [&[0, 1], &[], &[]];
        SwapRule::new(SwapParams::mid(2), shape, &seed, &[2, 0, 0])?.with_unrouted(listed)
    }

    /// A listed layer needs no kept row and gains no count; a kept row
    /// missing at a layer with no card slot that is not listed is still
    /// refused (mutants: the end without the listed skip, the fold without
    /// it).
    #[test]
    fn a_layer_no_pass_routes_needs_no_row_and_gains_no_count() {
        let mut r = unrouted_rule(&[2]).unwrap();
        assert_eq!(r.unrouted(), [false, false, true]);
        for row in 0..2 {
            r.observe(0, row, &[0, 2]).unwrap();
            r.observe(1, row, &[1, 3]).unwrap();
        }
        r.end_pass(KeptRows::prefix(2))
            .expect("the listed layer needs no kept row");
        assert!(r.heat_of(0)[2 * 4..3 * 4].iter().all(|&c| c == 0.0));
        assert_eq!(r.heat_of(0)[4..8], [0.0, 2.0, 0.0, 2.0]);
        let mut unlisted = unrouted_rule(&[]).unwrap();
        unlisted.observe(0, 0, &[0, 2]).unwrap();
        unlisted.observe(1, 0, &[1, 3]).unwrap();
        assert_eq!(
            unlisted.end_pass(KeptRows::prefix(1)),
            Err(SwapRuleError::RowMissing { layer: 2, row: 0 })
        );
    }

    /// A row at a listed layer is refused by name and leaves the pass as it
    /// was; a listed layer with card slots, or past the rule's, is refused
    /// (mutant: observe without the listed refusal).
    #[test]
    fn a_row_at_a_layer_no_pass_routes_is_refused() {
        let mut r = unrouted_rule(&[2]).unwrap();
        assert_eq!(
            r.observe(2, 0, &[0, 1]),
            Err(SwapRuleError::UnroutedObserved { layer: 2, row: 0 })
        );
        assert_eq!(r.observed().count(), 0);
        assert_eq!(
            unrouted_rule(&[0]).unwrap_err(),
            SwapRuleError::UnroutedWithSlots {
                layer: 0,
                capacity: 2
            }
        );
        assert_eq!(
            unrouted_rule(&[3]).unwrap_err(),
            SwapRuleError::LayerOutOfRange {
                layer: 3,
                layers: 3
            }
        );
    }

    // Streams: one heat vector each, blended at a planning pass.
    //
    // The multi-stream cases run 2 layers × 8 experts with one resident each, a
    // plan at every pass and no margin, so a pass's blend decides flips at once.
    // A pass has one row per entry of its row→stream map, each routed to the
    // expert `1 + (boundary + stream) % 7` at both layers: the hot expert
    // moves every pass, so the resident is overtaken and flips go on.

    fn bits(v: &[f64]) -> Vec<u64> {
        v.iter().map(|c| c.to_bits()).collect()
    }

    fn streams_rule(n: usize, decay: f64) -> SwapRule {
        rule(params(1, 96, 0.0, 0.5, decay), 8, 1, &[&[0], &[0]])
            .with_streams(n)
            .unwrap()
    }

    /// Stream `s`'s prior: 0.1, 0.2 and 0.3 rotated over the cells, so that
    /// the cells sum to different bits in different orders.
    fn prior(s: usize) -> Vec<f64> {
        (0..16).map(|c| [0.1, 0.2, 0.3][(s + c) % 3]).collect()
    }

    /// A rule over the streams `order` names (a permutation of 0..n), each
    /// opened with its prior and `expected` tokens, in that order.
    fn primed(order: &[usize], decay: f64, expected: f64) -> SwapRule {
        let mut r = streams_rule(order.len(), decay);
        r.stream_close(0, &mut Vec::new()).unwrap();
        for &s in order {
            r.stream_open(s, Some(&prior(s)), expected).unwrap();
        }
        r
    }

    /// The pairs of a planning pass over the blend as it stands, by ranking every
    /// expert of every layer: what [`SwapRule::make_pairs`] must leave in `pairs`.
    fn pairs_by_ranking_all(r: &SwapRule) -> Vec<Pair> {
        let (e, p) = (r.shape.experts, r.params);
        let mut pairs = Vec::new();
        for layer in 0..r.layers {
            let q = p.spares - r.in_flight[layer];
            let of = |slot: Slot| -> Vec<(f64, u32)> {
                (0..e)
                    .filter(|id| r.slot[layer * e + id] == slot)
                    .map(|id| (r.counts[layer * e + id], id as u32))
                    .collect()
            };
            let (mut cand, mut vict) = (of(Slot::Off), of(Slot::Live));
            cand.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            vict.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            let ranked = cand.into_iter().zip(vict).take(q).enumerate();
            pairs.extend(
                ranked
                    .take_while(|(_, (c, v))| c.0 >= p.min_count && c.0 >= v.0 + p.margin)
                    .map(|(rank, (c, v))| Pair {
                        gain: c.0 - v.0,
                        layer,
                        rank,
                        admit: c.1,
                        evict: v.1,
                    }),
            );
        }
        pairs.sort_by(pair_order);
        pairs
    }

    /// A planning pass that ranks only the layers with a pair to make leaves the pairs,
    /// their order and their gains of one that ranks every expert: over random routes
    /// that drift, with ties, pinned experts, one to four spares, one or two live
    /// streams, layers whose experts are and are not a whole number of vectors,
    /// and a card set of none or all of a layer. Mutants: a tie at the bar left out
    /// (`hottest <= least`), the last expert dropped from `ends`, one victim kept for
    /// several candidates.
    #[test]
    fn a_plan_that_skips_a_layer_makes_the_pairs_of_one_that_ranks_all() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut draw = |n: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % n as u64) as usize
        };
        let (mut plans, mut pairs, mut skipped) = (0usize, 0usize, 0usize);
        for case in 0..240 {
            let experts = [8, 13, 16, 21, 40][case % 5];
            let (layers, top_k) = (3, 3);
            let cards: Vec<usize> = (0..layers)
                .map(|l| match (case + l) % 7 {
                    0 => 0,
                    1 => experts,
                    _ => 1 + draw(experts - 1),
                })
                .collect();
            let pinned: Vec<usize> = cards.iter().map(|&c| draw(c / 2 + 1)).collect();
            let seed: Vec<Vec<u32>> = (0..layers)
                .map(|_| {
                    let mut v: Vec<u32> = (0..experts as u32).collect();
                    (1..experts).for_each(|i| v.swap(i, draw(i + 1)));
                    v
                })
                .collect();
            let seed: Vec<&[u32]> = seed.iter().map(Vec::as_slice).collect();
            let p = SwapParams {
                every: 1 + (case as u64 % 3),
                cap: 1 + draw(6),
                margin: [0.0, 1.0, 3.0][draw(3)],
                min_count: [0.0, 1.0, 2.0][draw(3)],
                // A decay of 1 keeps the counts whole, so they tie.
                decay: [1.0, 0.98, 0.5][draw(3)],
                spares: 1 + draw(4),
                delay: draw(3) as u64,
                rows: CountRows::Kept,
                carry: false,
            };
            let shape = Shape {
                experts,
                top_k,
                max_rows: 4,
            };
            let mut r = SwapRule::new_pinned(p, shape, &seed, &cards, &pinned)
                .unwrap()
                .with_streams(2)
                .unwrap();
            if case % 2 == 1 {
                r.stream_open(1, None, 3.0).unwrap();
            }
            for boundary in 1..=60u64 {
                let rows = 1 + draw(4);
                let hot = (boundary as usize / 15) * 5;
                for row in 0..rows {
                    for layer in 0..layers {
                        let mut ids: Vec<u32> = Vec::new();
                        while ids.len() < top_k {
                            let id = ((hot + draw(6) * draw(experts)) % experts) as u32;
                            if !ids.contains(&id) {
                                ids.push(id);
                            }
                        }
                        r.observe(layer, row, &ids).unwrap();
                    }
                }
                let of: Vec<u32> = (0..rows).map(|_| draw(1 + case % 2) as u32).collect();
                r.end_pass_by(KeptRows::prefix(1 + draw(rows)), &of)
                    .unwrap();
                let mut want = r.clone();
                want.land(boundary);
                let planned = want.since >= p.every;
                r.plan(boundary).unwrap();
                if !planned {
                    continue;
                }
                want.blend();
                let want = pairs_by_ranking_all(&want);
                assert_eq!(r.pairs, want, "case {case}, boundary {boundary}: {p:?}");
                plans += 1;
                pairs += want.len();
                skipped += layers
                    - (0..layers)
                        .filter(|l| want.iter().any(|w| w.layer == *l))
                        .count();
            }
        }
        assert!(
            plans > 5_000 && pairs > 5_000 && skipped > 5_000,
            "{plans} plans, {pairs} pairs, {skipped} layers without one"
        );
    }

    /// A pass of one row per entry of `row_stream`, ended by stream and
    /// planned at `boundary`: the flips it made.
    fn pass_by(r: &mut SwapRule, boundary: u64, row_stream: &[u32]) -> Vec<Flip> {
        for (row, &s) in row_stream.iter().enumerate() {
            for layer in 0..2 {
                r.observe(layer, row, &[1 + (boundary as u32 + s) % 7])
                    .unwrap();
            }
        }
        r.end_pass_by(KeptRows::prefix(row_stream.len()), row_stream)
            .unwrap();
        r.plan(boundary).unwrap().to_vec()
    }

    /// Main's rule before streams: one vector of counts, +1.0 for each id of a
    /// kept row, and every `every` kept rows the whole vector times `decay`.
    /// One kept row a pass.
    struct Single {
        counts: Vec<f64>,
        since: u64,
        every: u64,
        decay: f64,
        experts: usize,
    }

    impl Single {
        fn of(r: &SwapRule) -> Single {
            Single {
                counts: vec![0.0; r.cells()],
                since: 0,
                every: r.params.every,
                decay: r.params.decay,
                experts: r.shape.experts,
            }
        }

        fn pass(&mut self, row: &[Vec<u32>]) {
            for (layer, ids) in row.iter().enumerate() {
                for &id in ids {
                    self.counts[layer * self.experts + id as usize] += 1.0;
                }
            }
            self.since += 1;
            if self.since >= self.every {
                self.since %= self.every;
                self.counts.iter_mut().for_each(|c| *c *= self.decay);
            }
        }
    }

    /// The default rule `make` builds, a `with_streams(4)` rule with only
    /// stream 0 live and one whose stream 0 was closed and reopened at 7.0
    /// expected tokens, over `x` one pass a step: the same flips at every
    /// boundary, and each one's stream 0 heat is `Single`'s bit for bit.
    fn lockstep(make: &dyn Fn() -> SwapRule, x: &[Vec<Vec<u32>>]) {
        let mut a = make();
        let mut b = make().with_streams(4).unwrap();
        let mut c = make().with_streams(4).unwrap();
        c.stream_close(0, &mut Vec::new()).unwrap();
        c.stream_open(0, None, 7.0).unwrap();
        let mut model = Single::of(&a);
        for (step, row) in x.iter().enumerate() {
            let boundary = step as u64 + 1;
            for r in [&mut a, &mut b, &mut c] {
                for (layer, ids) in row.iter().enumerate() {
                    r.observe(layer, 0, ids).unwrap();
                }
                r.end_pass(KeptRows::prefix(1)).unwrap();
            }
            model.pass(row);
            let want = a.plan(boundary).unwrap().to_vec();
            assert_eq!(b.plan(boundary).unwrap(), want, "boundary {boundary}");
            assert_eq!(c.plan(boundary).unwrap(), want, "boundary {boundary}");
            for r in [&a, &b, &c] {
                assert_eq!(
                    bits(r.heat_of(0)),
                    bits(&model.counts),
                    "stream 0's heat at boundary {boundary}"
                );
            }
            for r in [&b, &c] {
                assert!(
                    r.heat[r.cells()..].iter().all(|&h| h == 0.0),
                    "streams 1 to 3 stay empty at boundary {boundary}"
                );
            }
        }
    }

    type Make = Box<dyn Fn() -> SwapRule>;

    /// A rule with its one stream is the rule before streams: over the
    /// vectors of every replay test (their parameters, seeds, pins and away
    /// lists), flips and stream 0's heat match main's single vector, whether
    /// the rule has 1 stream or 4 and whether stream 0 was reopened. A
    /// multi-row history with kept subsets matches the default rule's.
    /// Mutants: the decay skips stream 0's heat; the fold adds to stream 1.
    #[test]
    fn a_rule_with_one_live_stream_is_the_rule_before_streams() {
        const SEED: [&[u32]; 1] = [&[0, 1, 2, 3]];
        const SHAPE: Shape = Shape {
            experts: 8,
            top_k: 1,
            max_rows: 1,
        };
        let delayed = |delay: u64, decay: f64| -> Make {
            Box::new(move || {
                let mut p = params(2, 96, 1.5, 2.0, decay);
                p.delay = delay;
                rule(p, 4, 1, &[&[0]])
            })
        };
        let margin = |every: u64, margin: f64, min: f64| -> Make {
            Box::new(move || rule(params(every, 96, margin, min, 1.0), 4, 1, &[&[0]]))
        };
        let capped =
            || -> Make { Box::new(|| rule(params(3, 1, 1.5, 2.0, 1.0), 4, 1, &[&[0], &[0]])) };
        let spared = |spares: usize, cap: usize, experts: usize, top_k: usize| -> Make {
            Box::new(move || {
                let mut p = params(2, cap, 1.5, 2.0, 1.0);
                p.spares = spares;
                rule(p, experts, top_k, &[&[0, 1, 2]])
            })
        };
        let mid = |spares: usize| -> Make {
            Box::new(move || {
                let mut p = SwapParams::mid(8);
                p.spares = spares;
                rule(p, 32, 1, &[&[0, 1, 2, 3]])
            })
        };
        let pinned = |p: usize| -> Make {
            Box::new(move || {
                SwapRule::new_pinned(SwapParams::mid(0), SHAPE, &SEED, &[3], &[p]).unwrap()
            })
        };
        let placed = |away: &'static [u32]| -> Make {
            Box::new(move || {
                SwapRule::new_placed(SwapParams::mid(0), SHAPE, &SEED, &[3], &[1], &[away]).unwrap()
            })
        };
        let ties = vec![vec![vec![5, 3], vec![3, 5]]; 2];
        let hot_every_pass: Vec<Vec<Vec<u32>>> =
            (0..24u32).map(|s| vec![vec![10 + s / 4]]).collect();
        let marginal = steps(&[&[2], &[2], &[2], &[0], &[2], &[2]]);
        let cases: Vec<(Make, Vec<Vec<Vec<u32>>>)> = vec![
            (margin(2, 1.5, 2.0), repeat(2, 6)),
            (
                delayed(0, 0.0),
                steps(&[&[2], &[3], &[2], &[3], &[2], &[3]]),
            ),
            (delayed(3, 1.0), repeat(2, 8)),
            (delayed(3, 1.0), repeat(2, 4)),
            (margin(4, 1.5, 2.0), marginal.clone()),
            (margin(4, 3.0, 2.0), marginal),
            (margin(2, 1.5, 3.0), repeat(2, 3)),
            (capped(), steps2(&[(2, 2), (2, 2), (1, 2), (3, 3)])),
            (capped(), steps2(&[(2, 2), (2, 2), (1, 2), (3, 2)])),
            (spared(3, 2, 8, 3), steps(&[&[5, 6, 7], &[5, 6, 7]])),
            (
                Box::new(|| rule(params(2, 96, 1.5, 2.0, 1.0), 8, 2, &[&[2, 1], &[2, 1]])),
                ties,
            ),
            (delayed(2, 0.0), steps(&[&[2], &[2], &[3], &[3]])),
            (mid(1), hot_every_pass.clone()),
            (mid(2), hot_every_pass),
            (pinned(2), repeat(6, 8)),
            (pinned(3), repeat(6, 8)),
            (placed(&[6]), repeat(6, 12)),
            (placed(&[]), repeat(6, 12)),
        ];
        let flips_made: usize = cases
            .iter()
            .map(|(make, x)| {
                lockstep(&**make, x);
                replay(&mut make(), x).1.len()
            })
            .sum();
        assert!(flips_made > 10, "the vectors make flips to compare");

        let mut a = history_rule();
        let mut b = history_rule().with_streams(4).unwrap();
        assert_eq!(history(&mut a, 200), history(&mut b, 200));
        assert_eq!(bits(a.heat_of(0)), bits(b.heat_of(0)));
    }

    /// The blend sums the live streams in ascending stream index from 0.0,
    /// never in the order they were opened: three streams at equal expected
    /// tokens, primed with cells whose sums differ in bits by order, give the
    /// index-order sum, and a rule that opened them in order 1, 2, 0 gives the
    /// same counts bits and the same flips. Mutant: the sum in the order the
    /// streams were opened.
    #[test]
    fn the_blend_sums_in_stream_index_order() {
        let heats: Vec<Vec<f64>> = (0..3).map(prior).collect();
        let sum_in = |order: &[usize], heats: &[Vec<f64>]| {
            let mut sum = vec![0.0; 16];
            for &s in order {
                sum.iter_mut().zip(&heats[s]).for_each(|(c, &h)| *c += h);
            }
            sum
        };
        assert_ne!(
            bits(&sum_in(&[0, 1, 2], &heats)),
            bits(&sum_in(&[1, 2, 0], &heats)),
            "the primed cells tell the two orders apart"
        );
        let mut a = primed(&[0, 1, 2], 1.0, 100.0);
        let mut b = primed(&[1, 2, 0], 1.0, 100.0);
        let (mut fa, mut fb) = (Vec::new(), Vec::new());
        for boundary in 1..=2 {
            fa.extend(pass_by(&mut a, boundary, &[0, 1, 2]));
            fb.extend(pass_by(&mut b, boundary, &[0, 1, 2]));
        }
        let folded: Vec<Vec<f64>> = (0..3).map(|s| a.heat_of(s).to_vec()).collect();
        assert_eq!(
            bits(&a.counts),
            bits(&sum_in(&[0, 1, 2], &folded)),
            "the index-order sum"
        );
        assert_eq!(
            bits(&b.counts),
            bits(&a.counts),
            "opening in another order leaves the counts' bits"
        );
        assert_eq!(fa, fb);
        assert!(!fa.is_empty(), "the blend makes flips to compare");
        assert_eq!(a, b);
    }

    /// A stream closed and reopened with its own heat, no plan between, is
    /// the stream that never closed: the rule is equal, and over three more
    /// plans it makes the same flips. Mutant: `stream_open` copies the prior
    /// into `counts` instead of the heat.
    #[test]
    fn a_stream_reopened_with_its_heat_is_the_stream_that_never_closed() {
        let mut a = primed(&[0, 1], 0.9, 40.0);
        a.set_expected(0, 20.0).unwrap();
        for boundary in 1..=4 {
            pass_by(&mut a, boundary, &[0, 1]);
        }
        let mut b = a.clone();
        let mut heat = Vec::new();
        b.stream_close(1, &mut heat).unwrap();
        assert_ne!(a, b, "the close is a change");
        assert_eq!(bits(&heat), bits(a.heat_of(1)));
        b.stream_open(1, Some(&heat), 40.0).unwrap();
        assert_eq!(
            bits(b.heat_of(1)),
            bits(a.heat_of(1)),
            "the prior is the stream's heat"
        );
        assert_eq!(a, b);
        let (mut fa, mut fb) = (Vec::new(), Vec::new());
        for boundary in 5..=7 {
            fa.extend(pass_by(&mut a, boundary, &[0, 1]));
            fb.extend(pass_by(&mut b, boundary, &[0, 1]));
        }
        assert_eq!(fa, fb);
        assert!(!fa.is_empty(), "the plans make flips to compare");
        assert_eq!(a, b);
    }

    /// A stream that closes leaves no residue: the next plan's counts are the
    /// one heat left times 1.0, bit for bit (a decrement of the closed
    /// stream's share would leave `(a + b) - a`, which is not `b`), and
    /// `others_hold_rows` is false for the only live stream, true for any
    /// stream when another live one holds rows. Mutant: the close decrements
    /// `counts` and the plan keeps them rather than summing the heats again.
    #[test]
    fn a_closed_stream_leaves_no_residue_in_the_blend() {
        let mut r = primed(&[0, 1, 2], 1.0, 5.0);
        r.stream_close(2, &mut Vec::new()).unwrap();
        for boundary in 1..=2 {
            pass_by(&mut r, boundary, &[0, 1]);
        }
        assert!(r.others_hold_rows(0) && r.others_hold_rows(1));
        r.stream_close(1, &mut Vec::new()).unwrap();
        assert!(!r.others_hold_rows(0), "stream 1 is closed");
        assert!(
            r.others_hold_rows(1),
            "stream 0 is live, holds rows, and is not stream 1"
        );
        pass_by(&mut r, 3, &[0]);
        assert_eq!(
            bits(&r.counts),
            bits(r.heat_of(0)),
            "the blend is stream 0's heat alone"
        );
        assert!(
            r.counts.iter().any(|&c| c > 0.0 && c.fract() != 0.0),
            "the cells carry the primed fractions"
        );
        r.stream_open(2, None, 5.0).unwrap();
        assert!(
            !r.others_hold_rows(0),
            "a live stream with no rows holds none"
        );
        pass_by(&mut r, 4, &[0, 2]);
        assert!(r.others_hold_rows(0) && r.others_hold_rows(2));
    }

    /// A stream's weight is its expected tokens over the largest live one's:
    /// equal tokens weigh exactly 1.0, 20 and 40 weigh 0.5 and 1.0, one live
    /// stream weighs 1.0 at any tokens, a stream that closes leaves the
    /// largest to the others, and the blend applies the weights. Mutant: the
    /// raw expected tokens without the division.
    #[test]
    fn a_streams_weight_is_its_expected_tokens_over_the_largest() {
        let weights = |expected: &[f64]| {
            let mut r = streams_rule(expected.len(), 1.0);
            r.set_expected(0, expected[0]).unwrap();
            for (s, &e) in expected.iter().enumerate().skip(1) {
                r.stream_open(s, None, e).unwrap();
            }
            (0..expected.len()).map(|s| r.weight(s)).collect::<Vec<_>>()
        };
        assert_eq!(weights(&[7.0, 7.0, 7.0]), [1.0; 3]);
        assert_eq!(weights(&[0.3, 0.3]), [1.0; 2]);
        assert_eq!(weights(&[20.0, 40.0]), [0.5, 1.0]);
        assert_eq!(weights(&[40.0, 20.0]), [1.0, 0.5]);
        assert_eq!(weights(&[10.0, 40.0, 20.0]), [0.25, 1.0, 0.5]);
        for e in [1e-9, 1.0, 123.456, 1e12] {
            assert_eq!(weights(&[e]), [1.0], "one live stream at {e}");
        }
        let mut r = primed(&[0, 1], 1.0, 40.0);
        r.set_expected(0, 20.0).unwrap();
        assert_eq!((r.weight(0), r.weight(1)), (0.5, 1.0));
        r.stream_close(1, &mut Vec::new()).unwrap();
        assert_eq!(
            (r.weight(0), r.weight(1)),
            (1.0, 0.0),
            "the closed stream has no weight and the largest left is stream 0"
        );
        r.stream_open(1, Some(&prior(1)), 40.0).unwrap();
        pass_by(&mut r, 1, &[0, 1]);
        let want: Vec<f64> = (0..16)
            .map(|c| 0.0 + 0.5 * r.heat_of(0)[c] + 1.0 * r.heat_of(1)[c])
            .collect();
        assert_eq!(bits(&r.counts), bits(&want));
    }

    /// The stream calls refuse by name and leave the rule as it was; the same
    /// calls take valid input.
    #[test]
    fn the_stream_calls_refuse_by_name() {
        let mut r = streams_rule(2, 0.9);
        let at = r.clone();
        let mut out = vec![1.0];
        let past = SwapRuleError::StreamOutOfRange {
            stream: 2,
            streams: 2,
        };
        assert_eq!(r.stream_open(2, None, 1.0), Err(past.clone()));
        assert_eq!(
            r.stream_open(0, None, 1.0),
            Err(SwapRuleError::StreamLive { stream: 0 })
        );
        assert_eq!(
            r.stream_open(1, Some(&[0.0; 15]), 1.0),
            Err(SwapRuleError::PriorShape { len: 15, want: 16 })
        );
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0] {
            let mut p = vec![0.0; 16];
            p[3] = bad;
            assert_eq!(
                r.stream_open(1, Some(&p), 1.0),
                Err(SwapRuleError::PriorCell { index: 3 }),
                "prior cell {bad:?}"
            );
        }
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                r.stream_open(1, None, bad),
                Err(SwapRuleError::ExpectedTokens { stream: 1 }),
                "expected {bad:?}"
            );
            assert_eq!(
                r.set_expected(0, bad),
                Err(SwapRuleError::ExpectedTokens { stream: 0 }),
                "expected {bad:?}"
            );
        }
        assert_eq!(r.stream_close(2, &mut out), Err(past.clone()));
        assert_eq!(
            r.stream_close(1, &mut out),
            Err(SwapRuleError::StreamNotLive { stream: 1 })
        );
        assert_eq!(out, [1.0], "a refused close leaves the buffer");
        assert_eq!(r.set_expected(2, 1.0), Err(past));
        assert_eq!(
            r.set_expected(1, 1.0),
            Err(SwapRuleError::StreamNotLive { stream: 1 })
        );
        assert_eq!(r, at);
        r.stream_open(1, Some(&prior(1)), 3.0).unwrap();
        r.set_expected(1, 4.0).unwrap();
        out.push(2.0);
        r.stream_close(1, &mut out).unwrap();
        assert_eq!(
            bits(&out),
            bits(&prior(1)),
            "the buffer is cleared, then filled"
        );
    }

    /// Streams are set once, on the rule as built: no stream, another count
    /// after the first, and a rule that has ended a pass or holds a heat are
    /// refused by name.
    #[test]
    fn streams_are_set_once_on_the_rule_as_built() {
        let base = || rule(params(1, 96, 0.0, 0.5, 1.0), 8, 1, &[&[0], &[0]]);
        assert!(matches!(
            base().with_streams(0),
            Err(SwapRuleError::Shape { value: 0, .. })
        ));
        assert_eq!(base().with_streams(1).unwrap(), base());
        assert_eq!(
            base().with_streams(2).unwrap().with_streams(3),
            Err(SwapRuleError::StreamsLate {
                streams: 2,
                passes: 0
            })
        );
        let mut used = base();
        replay(&mut used, &steps2(&[(2, 2)]));
        assert_eq!(
            used.with_streams(2),
            Err(SwapRuleError::StreamsLate {
                streams: 1,
                passes: 1
            })
        );
        let mut primed = base();
        primed.stream_close(0, &mut Vec::new()).unwrap();
        primed.stream_open(0, Some(&prior(0)), 1.0).unwrap();
        let late = Err(SwapRuleError::StreamsLate {
            streams: 1,
            passes: 0,
        });
        assert_eq!(primed.with_streams(2), late, "a heat held");
        let mut closed = base();
        closed.stream_close(0, &mut Vec::new()).unwrap();
        assert_eq!(closed.with_streams(2), late, "stream 0 closed");
        let mut weighed = base();
        weighed.set_expected(0, 3.0).unwrap();
        assert_eq!(weighed.with_streams(2), late, "stream 0 re-weighted");
    }

    /// An end of pass says whose rows they are once several streams are live:
    /// `end_pass` refuses, `end_pass_by` refuses a map shorter than the
    /// pass's rows and a kept row of a stream that is closed or past the
    /// rule's, kept or dropped, the rule unchanged each time. `end_pass` into
    /// a closed stream 0 is refused too.
    #[test]
    fn an_end_of_pass_names_whose_rows_they_are() {
        let mut r = streams_rule(3, 1.0);
        r.stream_open(1, None, 1.0).unwrap();
        for row in 0..2 {
            r.observe(0, row, &[5 + row as u32]).unwrap();
            r.observe(1, row, &[5 + row as u32]).unwrap();
        }
        let at = r.clone();
        let two = KeptRows::prefix(2);
        assert_eq!(
            r.end_pass(two),
            Err(SwapRuleError::StreamsAmbiguous { live: 2 })
        );
        assert_eq!(
            r.end_pass_by(two, &[0]),
            Err(SwapRuleError::RowStreamLength { len: 1, rows: 2 })
        );
        assert_eq!(
            r.end_pass_by(two, &[0, 2]),
            Err(SwapRuleError::StreamNotLive { stream: 2 })
        );
        assert_eq!(
            r.end_pass_by(two, &[0, 3]),
            Err(SwapRuleError::StreamOutOfRange {
                stream: 3,
                streams: 3
            })
        );
        assert_eq!(r, at);
        assert_eq!(
            r.end_pass_by(KeptRows::of([0]), &[1, 9]),
            Err(SwapRuleError::StreamOutOfRange {
                stream: 9,
                streams: 3
            }),
            "a dropped row names a stream too"
        );
        assert_eq!(r, at);
        r.end_pass_by(KeptRows::of([0]), &[1, 1]).unwrap();
        assert!(r.heat_of(0).iter().all(|&h| h == 0.0));
        assert_eq!(r.heat_of(1)[5], 1.0);
        assert_eq!(r.heat_of(1)[8 + 5], 1.0);
        assert_eq!(r.heat_of(1).iter().sum::<f64>(), 2.0);

        let mut r = streams_rule(2, 1.0);
        r.stream_open(1, None, 1.0).unwrap();
        r.stream_close(0, &mut Vec::new()).unwrap();
        r.observe(0, 0, &[5]).unwrap();
        r.observe(1, 0, &[5]).unwrap();
        assert_eq!(
            r.end_pass(KeptRows::prefix(1)),
            Err(SwapRuleError::StreamNotLive { stream: 0 })
        );
        r.end_pass_by(KeptRows::prefix(1), &[1]).unwrap();
    }

    /// `has_history` reads the live heats: false at the seed and for a stream
    /// that closed with its rows, true for a prior open or a pass folded.
    #[test]
    fn history_is_a_live_streams_heat_over_zero() {
        let mut r = streams_rule(2, 0.9);
        assert!(!r.has_history());
        pass_by(&mut r, 1, &[0]);
        assert!(r.has_history());
        r.stream_close(0, &mut Vec::new()).unwrap();
        assert!(!r.has_history(), "a closed stream's rows are not history");
        r.stream_open(1, Some(&prior(1)), 1.0).unwrap();
        assert!(r.has_history());
    }

    /// A reset is the rule as built: stream 0 live and the others closed,
    /// every heat zero and every expected count 1.0.
    #[test]
    fn a_reset_streams_rule_is_a_fresh_one() {
        let mut r = primed(&[2, 0, 1], 0.9, 8.0);
        for boundary in 1..=3 {
            pass_by(&mut r, boundary, &[0, 1, 2]);
        }
        r.stream_close(1, &mut Vec::new()).unwrap();
        r.reset();
        assert_eq!(r, streams_rule(3, 0.9));
        assert_eq!(r.live, [true, false, false]);
        assert_eq!(r.expected, [1.0; 3]);
        assert!(r.heat.iter().all(|&h| h == 0.0) && !r.has_history());
    }

    /// Equality reads each stream's heat, whether it is live and its expected
    /// tokens, and not the blend scratch.
    #[test]
    fn equality_reads_each_streams_heat_live_and_expected() {
        let a = primed(&[0, 1], 1.0, 5.0);
        let mut b = a.clone();
        assert_eq!(a, b);
        b.set_expected(1, 6.0).unwrap();
        assert_ne!(a, b, "expected tokens");
        let mut b = a.clone();
        b.stream_close(1, &mut Vec::new()).unwrap();
        b.stream_open(1, None, 5.0).unwrap();
        assert_ne!(a, b, "heat");
        let mut b = a.clone();
        b.stream_close(1, &mut Vec::new()).unwrap();
        assert_ne!(a, b, "live");
        let mut b = a.clone();
        b.counts[0] = 99.0;
        assert_eq!(a, b, "the blend is scratch");
    }

    /// A row the pass ran and did not keep is heat under [`CountRows::Ran`] and nothing under
    /// [`CountRows::Kept`], later visits of a looped layer included; the usage a profile is made of
    /// and the planning clock are the kept rows' under both. A layer that did not observe such a row
    /// refuses nothing. Mutants: the rows counted whatever `rows` says; the usage counting every row
    /// that ran; the clock moved by the rows that ran.
    #[test]
    fn rows_the_verify_turned_down_count_only_where_asked() {
        for (rows, heat) in [
            (CountRows::Kept, [0.0, 1.0, 1.0, 0.0, 0.0, 0.0]),
            (CountRows::Ran, [0.0, 1.0, 1.0, 2.0, 2.0, 0.0]),
        ] {
            let p = SwapParams {
                rows,
                ..params(2, 2, 1.0, 1.0, 1.0)
            };
            let mut r = rule(p, 6, 2, &[&[0, 1], &[0, 1]]);
            for layer in 0..2 {
                r.observe(layer, 0, &[1, 2]).unwrap();
            }
            // Two rows of a drafted window the verify turned down, the second seen by layer 0 alone.
            r.observe(0, 1, &[3, 4]).unwrap();
            r.observe(1, 1, &[3, 4]).unwrap();
            r.observe(0, 2, &[3, 4]).unwrap();
            r.observe_again(1, 1, 5).unwrap();
            r.end_pass(KeptRows::prefix(1)).unwrap();
            assert_eq!(r.heat[..6], heat, "{rows:?}");
            let again = f64::from(u8::from(rows == CountRows::Ran));
            assert_eq!(r.heat[6 + 3..], [again, again, again], "{rows:?}");
            assert_eq!(r.usage()[..6], [0, 1, 1, 0, 0, 0], "{rows:?}");
            assert_eq!(r.usage()[6..], [0, 1, 1, 0, 0, 0], "{rows:?}");
            // One kept row of the two a plan waits for.
            assert_eq!(r.plan(1).unwrap(), [], "{rows:?}");
        }
    }

    /// Counts kept from one sequence to the next ([`SwapParams::carry`]) rank the card's experts and
    /// are no history of the new sequence: its first call keeps its pick and so does a later piece of
    /// the prompt, until a row of its own is kept. Cleared counts answer the same. Mutants: a call at
    /// position 0 clearing the counts whatever `carry` says; `has_history` reading the counts alone; a
    /// reset leaving the sequence's mark.
    #[test]
    fn carried_counts_rank_and_are_no_history_of_a_new_sequence() {
        for carry in [false, true] {
            let p = SwapParams {
                carry,
                ..params(1, 1, 1.5, 2.0, 1.0)
            };
            let mut r = rule(p, 6, 2, &[&[0, 1]]);
            let pass = |r: &mut SwapRule| {
                r.observe(0, 0, &[4, 5]).unwrap();
                r.end_pass(KeptRows::prefix(1)).unwrap();
                let b = r.passes();
                r.plan(b).unwrap().len()
            };
            assert_eq!(pass(&mut r), 0, "one use is under the least count");
            assert!(r.has_history());
            assert!(!r.call_history(0), "carry {carry}: a new sequence");
            assert!(!r.call_history(64), "carry {carry}: a prompt's next piece");
            assert_eq!(r.heat[4], f64::from(u8::from(carry)));
            // The second use reaches the least count only on counts that were kept.
            assert_eq!(pass(&mut r), usize::from(carry));
            assert!(r.call_history(65), "carry {carry}: after its own decode");
            r.reset();
            assert!(!r.has_history());
            assert_eq!(r.heat[4], 0.0);
            assert!(
                r == rule(p, 6, 2, &[&[0, 1]]),
                "carry {carry}: a reset is a fresh rule"
            );
        }
    }

    /// Cancelling in-flight flips restores every admitting expert to `Slot::Off` and every
    /// victim to `Slot::Live` without disturbing heat, passes, or capacities.
    #[test]
    fn cancel_in_flight_reverses_issue() {
        let p = SwapParams {
            delay: 2,
            ..params(1, 2, 1.0, 1.0, 1.0)
        };
        let mut r = rule(p, 6, 2, &[&[0, 1, 2]]);
        r.observe(0, 0, &[4, 5]).unwrap();
        r.end_pass(KeptRows::prefix(1)).unwrap();
        let made = r.plan(1).unwrap().to_vec();
        assert!(!made.is_empty(), "boundary 1 issues at least one flip");
        assert_eq!(r.in_flight().len(), made.len());
        let cancelled = r.cancel_in_flight();
        assert_eq!(cancelled, made);
        assert!(r.in_flight().is_empty());
        assert_eq!(r.in_flight[0], 0);
        for f in &cancelled {
            assert!(!r.is_live(0, f.admit).unwrap());
            assert!(r.is_live(0, f.evict).unwrap());
        }
        assert!(r.take(0, &[cancelled[0].evict]).is_ok());
    }
}
