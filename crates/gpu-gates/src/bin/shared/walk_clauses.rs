//! What a body on the common prompt walk ([`PromptBody`]) is held to against itself, one owner for every
//! family's gate: units of any width and walks of any group leave the bits the units alone do, the residency
//! machine's history repeats, the expert stream answers within a band of the host's leg, a long prompt's
//! whole-layer copies read as the card's own slots, and a walk that shares them with the host sums every
//! expert once.
//!
//! A gate opens its loads and names its cases; what a family stores of a sequence is its
//! [`WalkBody::held_rows`].

use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use bloomery_gpu::checkpoint::Marked;
use bloomery_gpu::host::PassKind;
use bloomery_gpu::host::bulk::LoanStep;
use bloomery_gpu::host::bulk_layers::Seats;
use bloomery_gpu::host::bulk_share::ShareStats;
use bloomery_gpu::host::served::prompt_pass;
use bloomery_gpu::host::swap::{PassReport, SwapSource};
use bloomery_gpu::host::xstream::{Costs, XLayer, XMode};
use bloomery_gpu::hybrid::Slot;
use bloomery_gpu::imatrix::Collector;
use bloomery_gpu::routed_block::RouterEntry;
use bloomery_gpu::tier_rooms::TierRooms;
use bloomery_gpu::{Gpu, GpuError, GpuModel};
use bloomery_gpu_deepseek41::prompt_body::{
    BulkArm, PromptBody, prompt as feed, prompt_call, set_xstream, xstream_word,
};
use bloomery_gpu_deepseek41::prompt_walk::{BulkTook, ShareArm};
use bloomery_gpu_gates::imatrix_walk;
use bloomery_gpu_gates::rel::rel;
use bloomery_gpu_gates::tier::{self, Tag};
use bloomery_gpu_gates::{GateError, bits_equal, verdict};
use model::moe::{UNION_MAX_COLS, UNION_TAIL_MAX_COLS};
use runtime::reseat::ROWS;
use runtime::xsplit::Constants;

use crate::residency_clauses::{
    c1_clause, c7_clause, layer_seeds, passes_clause, seeds, transform_check, transform_verdict,
};

/// A store's rows as a later step reads them.
pub struct Held {
    pub name: String,
    /// The rows `bits` holds, so a parted value names its row.
    pub rows: usize,
    pub bits: Vec<u16>,
}

/// What a gate names of its family beside the common walk's own.
pub trait WalkBody: PromptBody + TierRooms + Marked {
    /// The gate, as a refusal names it.
    const GATE: &'static str;
    /// The experts a layer routes over.
    const N_EXPERT: usize;

    /// Every row the stores hold of a sequence of `n` positions. Blocking.
    fn held_rows(&self, gpu: &Gpu, n: usize) -> Result<Vec<Held>, GpuError>;

    /// The units a prompt walk takes from here on.
    fn set_group(m: &mut GpuModel<Self>, g: usize) -> Result<bool, GpuError>;

    /// The stored layer of each routed visit of a unit, in order.
    fn routed(&self) -> Vec<usize>;

    /// Arm or disarm the taps [`WalkBody::unit_picks`] reads.
    fn arm_unit_picks(m: &mut GpuModel<Self>, on: bool) -> Result<(), GpuError>;

    /// The experts each of [`WalkBody::routed`]'s visits picked over the rows of the last unit, as many a
    /// row. Blocking.
    fn unit_picks(&self, gpu: &Gpu) -> Result<Vec<Vec<u32>>, GpuError>;
}

/// The greedy steps of a residency history: 16 planning passes of the rule, which plans every 4
/// kept rows.
pub const HIST_STEPS: usize = 64;

/// The stream rule's costs that send host experts to the card at any width: the clause is of the
/// stream, whatever this machine's own prices are for the cut's experts.
pub const STREAM_COSTS: Costs = Costs {
    host_us_per_col: 1.0e5,
    host_us_fixed: 45.0,
    card_us_fixed: 90.0,
    card_us_per_col: 2.0,
};

/// The steps that leave heat before the prompt that clears it.
pub const HEAT_STEPS: usize = 8;

/// The tokens a move behind a prompt pays back within in [`reseats`], and the lead in picks of the last
/// [`ROWS`] rows it takes then: a copy costs 4.5 picks.
const RESEAT_TOKENS: u32 = 4096;
const RESEAT_LEAD: f64 = 4.5 * ROWS as f64 / 4096.0;
/// The ids of the second of two calls there, fewer than a bulk walk takes.
const RESEAT_REST: usize = 800;
/// The picks a bulk walk's rows may part from the units' in at one expert: its card kernel and the host's
/// round a routed row's sum apart.
pub const BULK_SLACK: f64 = 16.0;

/// The units a prompt of `n` ids is fed in: `first`, then as many of the widest as fit.
pub fn unit_widths(first: &[usize], n: usize) -> Vec<usize> {
    let (mut out, mut left) = (Vec::new(), n);
    let widths = first
        .iter()
        .copied()
        .chain(std::iter::repeat(UNION_MAX_COLS));
    for w in widths {
        if left == 0 {
            break;
        }
        out.push(w.min(left));
        left -= w.min(left);
    }
    out
}

/// The first row of each store that is not the other's bits.
pub fn first_parted(ours: &[Held], theirs: &[Held]) -> Vec<String> {
    let mut out = Vec::new();
    for (a, b) in ours.iter().zip(theirs) {
        let cols = a.bits.len() / a.rows.max(1);
        if let Some(i) = a.bits.iter().zip(&b.bits).position(|(x, y)| x != y) {
            out.push(format!("{} row {}", a.name, i / cols.max(1)));
        }
    }
    if ours.len() != theirs.len() {
        out.push(format!("{} stores of {}", ours.len(), theirs.len()));
    }
    out
}

/// A row's bits are not its unit's width's: a prompt whose first units end at other positions leaves the
/// same stores and logits. A unit too short for the shared expert's GEMM runs the step's launches there, so
/// `first` names none.
pub fn units_of_any_width<B: WalkBody>(
    m: &mut GpuModel<B>,
    prompt: &[u32],
    first: &[usize],
) -> Result<bool, GateError> {
    if !tier::run_clause("units_of_any_width", Tag::SelfConsistency)? {
        return Ok(true);
    }
    let mut in_units = |first: &[usize]| -> Result<_, GateError> {
        m.reset()?;
        let mut at = 0;
        for w in unit_widths(first, prompt.len()) {
            feed(m, &prompt[at..at + w])?;
            at += w;
        }
        let logits = m.logits()?;
        let (gpu, _, body) = m.body_parts(B::GATE)?;
        Ok((logits, body.held_rows(gpu, at)?))
    };
    let (want, stores) = in_units(&[])?;
    let (got, others) = in_units(first)?;
    let parted = first_parted(&others, &stores);
    let pass = parted.is_empty() && bits_equal(&got, &want);
    println!(
        "units_of_any_width ids={} first={first:?} parted={parted:?} {}",
        prompt.len(),
        verdict(pass)
    );
    m.reset()?;
    Ok(pass)
}

/// A prompt walk of several units is the units run alone: at each of `groups`, the last
/// logits and every row a later step reads are the bits a group of one leaves.
pub fn groups_are_units<B: WalkBody>(
    m: &mut GpuModel<B>,
    ids: &[u32],
    groups: &[usize],
) -> Result<bool, GateError> {
    if !tier::run_clause("groups_are_units", Tag::SelfConsistency)? {
        return Ok(true);
    }
    let mut in_groups = |g: usize| -> Result<_, GateError> {
        B::set_group(m, g)?;
        m.reset()?;
        m.residency_reset()?;
        prompt_pass(m, |m| feed(m, ids))?;
        let logits = m.logits()?;
        let (gpu, _, body) = m.body_parts(B::GATE)?;
        Ok((logits, body.held_rows(gpu, ids.len())?))
    };
    let (want, stores) = in_groups(1)?;
    let mut pass = true;
    for &g in groups {
        let (got, others) = in_groups(g)?;
        let parted = first_parted(&others, &stores);
        let same = parted.is_empty() && bits_equal(&got, &want);
        println!(
            "groups_are_units ids={} group={g} parted={parted:?} logits_rel={:.2e} {}",
            ids.len(),
            rel(&got, &want),
            verdict(same)
        );
        pass &= same;
    }
    Ok(pass)
}

/// One history of a residency load: its ids, its last logits, each boundary's pass kind and kept
/// rows, and the flips that landed.
#[derive(PartialEq)]
pub struct Hist {
    pub ids: Vec<u32>,
    pub logits: Vec<u32>,
    pub passes: Vec<(PassKind, usize)>,
    pub landed: usize,
}

/// `ids` as one prompt call from the seed, then [`HIST_STEPS`] greedy steps.
pub fn history<B: WalkBody>(m: &mut GpuModel<B>, ids: &[u32]) -> Result<Hist, GateError> {
    let take = |m: &mut GpuModel<B>| -> Result<Vec<(PassKind, PassReport)>, GateError> {
        Ok(m.body_parts(B::GATE)?.2.take_residency_passes())
    };
    m.reset()?;
    m.residency_reset()?
        .ok_or("the load runs no residency machine")?;
    take(m)?;
    let mut out = vec![prompt_pass(m, |m| feed(m, ids))?];
    for i in 0..HIST_STEPS {
        out.push(m.step(&[out[i]])?);
    }
    let ended = take(m)?;
    Ok(Hist {
        ids: out,
        logits: m.logits()?.into_iter().map(f32::to_bits).collect(),
        passes: ended.iter().map(|(k, r)| (*k, r.kept)).collect(),
        landed: ended.iter().map(|(_, r)| r.landed).sum(),
    })
}

/// The common residency machine on `m`: every kept row ends in a pass, a flip moves the expert's own bytes,
/// the history repeats from the seed, and a reset stands on the seeds.
pub fn resident<B: WalkBody>(m: &mut GpuModel<B>, ids: &[u32]) -> Result<bool, GateError> {
    tier::sc("residency")?;
    m.body_parts(B::GATE)?.2.log_residency(2 * HIST_STEPS);
    let first = history(m, ids)?;
    let mut ok = passes_clause(&first.passes, HIST_STEPS);
    {
        let body = m.body(B::GATE)?;
        let machine = body.hybrid().swap().ok_or("the load runs no machine")?;
        let source = body.residency_source().ok_or("the load holds no source")?;
        let layers = layer_seeds(machine, body.hybrid().slots().layers())?;
        let (checked, bad) = transform_check(m.gpu(), machine, source, &layers)?;
        ok &= transform_verdict(checked, &bad);
    }
    let again = history(m, ids)?;
    ok &= c1_clause(first.ids.len(), first.landed, first == again);
    let reset = m
        .residency_reset()?
        .ok_or("the load runs no residency machine")?;
    let body = m.body(B::GATE)?;
    let machine = body.hybrid().swap().ok_or("the load runs no machine")?;
    let lists = seeds(machine, body.hybrid().slots().layers())?;
    Ok(ok && c7_clause(&reset, machine, &lists))
}

/// A prompt's last logits and every row a later step reads.
pub type PromptRead = (Vec<f32>, Vec<Held>);

/// One prompt call under a stream mode: its last logits, each streamed layer's record with its walk, and
/// the host slots the batch services left out.
pub struct Streamed {
    pub logits: Vec<f32>,
    pub layers: Vec<(usize, XLayer)>,
    pub left_out: u64,
}

pub fn stream_call<B: WalkBody>(
    m: &mut GpuModel<B>,
    ids: &[u32],
    mode: XMode,
    call: fn(&mut GpuModel<B>, &[u32]) -> Result<u32, GpuError>,
) -> Result<Streamed, GateError> {
    m.reset()?;
    m.residency_reset()?;
    let left = |m: &GpuModel<B>| -> Result<u64, GateError> {
        Ok(m.body(B::GATE)?.hybrid().stats().batch_excluded_slots)
    };
    let (gpu, _, body) = m.body_parts(B::GATE)?;
    set_xstream(body, gpu, mode)?;
    body.take_xstream_records();
    let before = left(m)?;
    call(m, ids)?;
    let logits = m.logits()?;
    let left_out = left(m)? - before;
    let (layers, _) = m.body_parts(B::GATE)?.2.take_xstream_records();
    Ok(Streamed {
        logits,
        layers,
        left_out,
    })
}

/// `split` over the family's walk, in groups of `group`: some of its host experts run on the card, as many
/// columns as the host leg left out; the same call twice is the same bits; the logits stand within `band`
/// of the call that streams nothing, and so does a session's own call. `looped` visits are of a layer the
/// walk reads twice, whose record comes twice.
pub fn streams<B: WalkBody>(
    m: &mut GpuModel<B>,
    ids: &[u32],
    (group, band, looped): (usize, f64, usize),
) -> Result<bool, GateError> {
    if !tier::run_clause("streams", Tag::SelfConsistency)? {
        return Ok(true);
    }
    B::set_group(m, group)?;
    let one_pass = |m: &mut GpuModel<B>, ids: &[u32]| prompt_pass(m, |m| feed(m, ids));
    let off = stream_call(m, ids, XMode::Off, one_pass)?;
    let (gpu, _, body) = m.body_parts(B::GATE)?;
    set_xstream(body, gpu, XMode::Split)?;
    body.set_xstream_costs(STREAM_COSTS)?;
    let word = xstream_word(body);
    let visits = body.routed();
    let one = stream_call(m, ids, XMode::Split, one_pass)?;
    let two = stream_call(m, ids, XMode::Split, one_pass)?;
    let served = stream_call(m, ids, XMode::Split, prompt_call)?;
    let did: Vec<(usize, usize, usize)> = one
        .layers
        .iter()
        .filter(|(_, x)| x.streamed > 0)
        .map(|(w, x)| (*w, x.layer, x.streamed))
        .collect();
    // A loop layer's record comes twice a walk, once a visit.
    let twice = did
        .iter()
        .enumerate()
        .filter(|(i, d)| did[..*i].iter().any(|e| (e.0, e.1) == (d.0, d.1)))
        .count();
    let columns: u64 = one.layers.iter().map(|(_, x)| x.streamed_columns).sum();
    let counted = columns == one.left_out && off.left_out == 0 && off.layers.is_empty();
    let same = bits_equal(&one.logits, &two.logits) && one.layers.len() == two.layers.len();
    let far = rel(&one.logits, &off.logits);
    let served_far = rel(&served.logits, &off.logits);
    let pass = !did.is_empty()
        && twice == looped
        && counted
        && same
        && far <= band
        && served.left_out > 0
        && served_far <= band;
    println!(
        "streams {word} visits={visits:?} routed={:?} did={did:?} twice={twice} of {looped} columns={columns} \
         left_out={} repeats={same} logits_rel={far:.2e} served_left_out={} served_rel={served_far:.2e} band={band:.1e} {}",
        one.layers.iter().map(|(_, x)| x.host).collect::<Vec<_>>(),
        one.left_out,
        served.left_out,
        verdict(pass)
    );
    let (gpu, _, body) = m.body_parts(B::GATE)?;
    set_xstream(body, gpu, XMode::Off)?;
    Ok(pass)
}

/// A prompt pass over `ids` from the seed: its last logits and every row a later step reads.
pub fn from_seed<B: WalkBody>(m: &mut GpuModel<B>, ids: &[u32]) -> Result<PromptRead, GateError> {
    m.reset()?;
    m.residency_reset()?;
    prompt_pass(m, |m| feed(m, ids))?;
    let logits = m.logits()?;
    let (gpu, _, body) = m.body_parts(B::GATE)?;
    Ok((logits, body.held_rows(gpu, ids.len())?))
}

/// The picks of each layer's experts over the last [`ROWS`] rows of `ids`, off the taps of units fed
/// one a call from the seed.
fn last_picks<B: WalkBody>(m: &mut GpuModel<B>, ids: &[u32]) -> Result<Vec<Vec<u32>>, GateError> {
    B::arm_unit_picks(m, true)?;
    m.reset()?;
    m.residency_reset()?;
    let visits = m.body(B::GATE)?.routed();
    let mut counts = vec![vec![0u32; B::N_EXPERT]; m.layers().len()];
    let (mut at, from) = (0, ids.len().saturating_sub(ROWS));
    for w in unit_widths(&[], ids.len()) {
        prompt_pass(m, |m| feed(m, &ids[at..at + w]))?;
        let (gpu, _, body) = m.body_parts(B::GATE)?;
        for (&l, picks) in visits.iter().zip(body.unit_picks(gpu)?) {
            let used = picks.len() / w;
            for &e in &picks[from.saturating_sub(at).min(w) * used..] {
                counts[l][e as usize] += 1;
            }
        }
        at += w;
    }
    B::arm_unit_picks(m, false)?;
    Ok(counts)
}

/// The pick behind a prompt over the walk `how` names, which copies whole layers for its first `long`
/// ids (the module's doc). A count may stand `slack` picks from the units'.
pub fn reseats<B: WalkBody>(
    (how, long): (&str, usize),
    m: &mut GpuModel<B>,
    ids: &[u32],
    slack: f64,
) -> Result<bool, GateError> {
    if !tier::run_clause("reseats", Tag::SelfConsistency)? {
        return Ok(true);
    }
    let counts = last_picks(m, ids)?;
    let (plain, _) = from_seed(m, ids)?;
    let on_card = |m: &GpuModel<B>| -> Result<BTreeSet<(usize, u32)>, GateError> {
        let slots = m.body(B::GATE)?.hybrid().slots();
        let all = slots
            .layers()
            .flat_map(|l| (0..B::N_EXPERT as u32).map(move |e| (l, e)));
        Ok(all
            .filter(|&(l, e)| matches!(slots.slot(l, e), Some(Slot::Card(_))))
            .collect())
    };
    m.reset()?;
    m.residency_reset()?;
    let start = on_card(m)?;
    let arm = |m: &mut GpuModel<B>, tokens: u32| -> Result<(), GateError> {
        let (gpu, _, body) = m.body_parts(B::GATE)?;
        Ok(body.arm_reseat(gpu, Some(tokens))?)
    };
    arm(m, RESEAT_TOKENS)?;
    let mut pass = true;
    for cuts in [vec![ids.len()], vec![ids.len() - RESEAT_REST, RESEAT_REST]] {
        m.reset()?;
        m.residency_reset()?;
        m.body_parts(B::GATE)?.2.take_bulk();
        let (mut at, mut last) = (0, None);
        for &n in &cuts {
            prompt_pass(m, |m| feed(m, &ids[at..at + n]))?;
            at += n;
            last = m.body_parts(B::GATE)?.2.parts().units.take_reseat();
        }
        let did = last.ok_or("a prompt from position 0 ended in no pick")?;
        let walked = m.body_parts(B::GATE)?.2.take_bulk().map_or(0, |t| t.ids);
        let end = on_card(m)?;
        let moved = end.difference(&start).count();
        // The widest lead of a host expert over a card expert of its layer.
        let lead = (0..counts.len())
            .filter_map(|l| {
                let side = |card: bool| {
                    let of = &end;
                    (0..B::N_EXPERT).filter(move |&e| of.contains(&(l, e as u32)) == card)
                };
                let hot = side(false).map(|e| counts[l][e]).max()?;
                let cold = side(true).map(|e| counts[l][e]).min()?;
                Some(f64::from(hot) - f64::from(cold))
            })
            .fold(f64::NEG_INFINITY, f64::max);
        let one = cuts.len() == 1;
        let ok = did.rows as usize == ROWS
            && did.dropped == 0
            && !did.prior
            && moved > 0
            && lead < RESEAT_LEAD + slack
            && walked == if one { long } else { long.min(cuts[0]) }
            && (!one || (did.moved == moved && bits_equal(&m.logits()?, &plain)));
        println!(
            "reseats {how} calls={cuts:?} walked={walked} rows={} moved={moved} last={} dropped={} \
             lead={lead} (under {:.2}) {}",
            did.rows,
            did.moved,
            did.dropped,
            RESEAT_LEAD + slack,
            verdict(ok)
        );
        pass &= ok;
    }
    // Decoded ids behind the prompt: a call that goes on keeps the card, the next sequence's weighs them.
    for id in &ids[..HEAT_STEPS] {
        m.step(&[*id])?;
    }
    prompt_pass(m, |m| feed(m, &ids[..64]))?;
    let went_on = m.body_parts(B::GATE)?.2.parts().units.take_reseat();
    m.reset()?;
    prompt_pass(m, |m| feed(m, ids))?;
    let next = m.body_parts(B::GATE)?.2.parts().units.take_reseat();
    m.step(&ids[..1])?;
    let (checked, bad) = {
        let body = m.body(B::GATE)?;
        let machine = body.hybrid().swap().ok_or("the load runs no machine")?;
        let source = body.residency_source().ok_or("the load holds no source")?;
        let layers = layer_seeds(machine, body.hybrid().slots().layers())?;
        transform_check(m.gpu(), machine, source, &layers)?
    };
    let ok = went_on.is_none() && next.is_some_and(|d| d.prior) && checked > 0 && bad.is_empty();
    println!(
        "reseats {how} behind a decode={went_on:?} the next sequence={next:?} seats checked={checked} \
         other bytes={bad:?} {}",
        verdict(ok)
    );
    arm(m, 0)?;
    Ok(pass && ok)
}

/// The sizes of [`bulk_prompt`]'s calls.
pub struct BulkCase {
    /// The units of a walk.
    pub group: usize,
    /// The fewest ids a walk streams whole layers for, and the arm's own rule, which says the same.
    pub least: usize,
    pub least_of: fn(XMode) -> usize,
    /// The last card slots a layer streams as if they were lent.
    pub past: usize,
    /// The calls in more than one walk, in groups of `part_group`: the ids fed, and those their long walks take.
    pub parts: [(usize, usize); 2],
    pub part_group: usize,
    /// What staging an expert waits, so the copies come slower than the walk reads them.
    pub pace: Duration,
    /// Logits through the bulk walk's kernels against the units', relative L2.
    pub band: f64,
}

/// The bulk walk of `m` over `seats` at `case`'s sizes, every layer copied whole; its line. The copies go slower than the walk reads
/// them: a layer read before its copies landed reads other bytes.
pub fn arm_bulk<B: WalkBody>(
    m: &mut GpuModel<B>,
    case: &BulkCase,
    seats: Seats,
) -> Result<String, GateError> {
    let (gpu, w, body) = m.body_parts(B::GATE)?;
    let mut arm = BulkArm {
        seats,
        least: case.least_of,
        share: None,
        ..B::bulk_arm()
    };
    (arm.lane.fill_threads, arm.lane.pace) = (1, case.pace);
    Ok(body.arm_bulk_at(gpu, w, arm)?)
}

/// A prompt whose routed layers read whole layers of copied experts, on two loads `open` makes: every expert
/// on the card (`true`), then a few of each layer (`false`).
///
/// On the first the walk reads the card's own slots, within `band` of the units' walk; the same walk with
/// the slots lent and their experts copied back leaves its bits, gives every slot back (after a refused call
/// too), and does so for the calls of `parts`, which take several walks; and a loan the card refuses leaves
/// the call to the units and says why once. On the second the copies come slower than the walk reads them and
/// it leaves the first load's bits with no expert served by the host; under the least length, in the rest
/// of a call and in groups of one unit the units' way runs; and a long prompt clears the heat of the
/// sequence before it.
pub fn bulk_prompt<B: WalkBody>(
    open: &dyn Fn(&'static str, bool) -> Result<GpuModel<B>, GateError>,
    ids: &[u32],
    case: &BulkCase,
) -> Result<bool, GateError> {
    if !tier::run_clause("bulk_prompt", Tag::SelfConsistency)? {
        return Ok(true);
    }
    let band = case.band;
    let short = &ids[..case.least - 1];
    // Every expert's slot on the card, by its bytes, from the load's own seats.
    let slots = |m: &mut GpuModel<B>| -> Result<BTreeMap<(usize, u32), u64>, GateError> {
        m.reset()?;
        m.residency_reset()?;
        let (gpu, _, body) = m.body_parts(B::GATE)?;
        Ok(body.card_digests(gpu)?)
    };
    let longer: Vec<u32> = ids.iter().chain(ids).copied().collect();
    // What each call of `case.parts` leaves, with the ids and the copies of its long walks.
    let parts = |m: &mut GpuModel<B>| -> Result<Vec<(PromptRead, usize, u64)>, GateError> {
        B::set_group(m, case.part_group)?;
        let mut reads = Vec::new();
        for (n, _) in case.parts {
            let read = from_seed(m, &longer[..n])?;
            let took = m.body_parts(B::GATE)?.2.take_bulk().unwrap_or_default();
            reads.push((read, took.ids, took.lane.experts));
        }
        B::set_group(m, case.group)?;
        Ok(reads)
    };
    // The card's own slots through the bulk walk's GEMMs, which the units' walk does not run there.
    let ((want, stores), want_tailed, route_far, still, lent) = {
        let mut m = open("bulk-card", true)?;
        B::set_group(&mut m, case.group)?;
        let units = from_seed(&mut m, ids)?;
        let units_short = from_seed(&mut m, short)?;
        let units_parts = parts(&mut m)?;
        arm_bulk(&mut m, case, Seats::Own { past: 0 })?;
        let own_parts = parts(&mut m)?;
        // The whole of `ids` in walks of `part_group` units, what a load that streams is held to there.
        B::set_group(&mut m, case.part_group)?;
        let tailed = from_seed(&mut m, ids)?;
        m.body_parts(B::GATE)?.2.take_bulk();
        B::set_group(&mut m, case.group)?;
        let want = from_seed(&mut m, ids)?;
        let took = m.body_parts(B::GATE)?.2.take_bulk().unwrap_or_default();
        let far = rel(&want.0, &units.0);
        // The machine's landing slot leaves a layer one expert to copy.
        let visits = m.body(B::GATE)?.routed().len() as u64;
        let still = took.ids == ids.len() && took.lane.experts <= visits;
        // The same walk with the segments lent of the stacks' upper halves, whose experts cross the
        // link, and the units' walk over the slots they came back to.
        let word = arm_bulk(&mut m, case, Seats::Lent)?;
        let stood = slots(&mut m)?;
        // A call refused while its slots are lent gives them back: the next call borrows them again.
        let refused = prompt_pass(&mut m, |m| {
            let (gpu, _, body) = m.body_parts(B::GATE)?;
            body.refused_bulk_call(gpu)
        })?
        .to_string();
        let got = from_seed(&mut m, ids)?;
        let took = m.body_parts(B::GATE)?.2.take_bulk().unwrap_or_default();
        let set = took.ids == ids.len() && took.lane.experts > visits;
        let gave = slots(&mut m)? == stood && !stood.is_empty();
        // Under the least length: the units' walk over the same slots.
        let back = from_seed(&mut m, short)?;
        let moved = first_parted(&got.1, &want.1);
        let same = moved.is_empty() && bits_equal(&got.0, &want.0);
        let gave = gave
            && bits_equal(&back.0, &units_short.0)
            && first_parted(&back.1, &units_short.1).is_empty();
        let lent = set && same && gave && refused.contains("routes to no expert");
        println!(
            "bulk_prompt_lent {word} ids={} copied={} parted={moved:?} slots={} slots_back={gave} \
             refused={refused:?} {}",
            ids.len(),
            took.lane.experts,
            stood.len(),
            verdict(lent)
        );
        let mut alike = true;
        for (i, (got, walked, copied)) in parts(&mut m)?.iter().enumerate() {
            let ((n, long), (plain, none, _), (own, ..)) =
                (case.parts[i], &units_parts[i], &own_parts[i]);
            let (far, moved) = (rel(&got.0, &plain.0), first_parted(&got.1, &own.1));
            let ok = *none == 0
                && *walked == long
                && *copied > visits
                && far <= band
                && bits_equal(&got.0, &own.0)
                && moved.is_empty();
            println!(
                "bulk_prompt_parts ids={n} walked={walked} (want {long}) copied={copied} parted={moved:?} \
                 units_rel={far:.2e} band={band:.1e} {}",
                verdict(ok)
            );
            alike &= ok;
        }
        // The card refuses the span's mapping: nothing is lent, and the call is the units' own.
        let planted = m.body_parts(B::GATE)?.2.fail_next_loan(LoanStep::Fit, 0);
        let shared = from_seed(&mut m, ids)?;
        let (_, _, body) = m.body_parts(B::GATE)?;
        let none = body.take_bulk().unwrap_or_default().ids;
        let why = body.bulk_went().unwrap_or_default();
        let told = body.bulk_went().is_none();
        let again = from_seed(&mut m, ids)?;
        let walked = m.body_parts(B::GATE)?.2.take_bulk().unwrap_or_default().ids;
        let unmapped = planted
            && none == 0
            && bits_equal(&shared.0, &units.0)
            && first_parted(&shared.1, &units.1).is_empty()
            && why.contains("map into no span")
            && told
            && walked == ids.len()
            && bits_equal(&again.0, &want.0);
        println!(
            "bulk_prompt_unmapped walked={none} (want 0) then={walked} (want {}) why={why:?} once={told} {}",
            ids.len(),
            verdict(unmapped)
        );
        alike &= unmapped;
        (want, tailed.0, far, still, lent && alike)
    };
    let mut m = open("bulk-few", false)?;
    B::set_group(&mut m, case.group)?;
    let units = from_seed(&mut m, short)?;
    let word = arm_bulk(&mut m, case, Seats::Own { past: case.past })?;
    let left = |m: &GpuModel<B>| -> Result<u64, GateError> {
        Ok(m.body(B::GATE)?.hybrid().stats().batch_host_slots)
    };
    let under = from_seed(&mut m, short)?;
    let idle = m.body_parts(B::GATE)?.2.take_bulk().unwrap_or_default();
    let before = left(&m)?;
    let (got, others) = from_seed(&mut m, ids)?;
    let host_slots = left(&m)? - before;
    let took = m.body_parts(B::GATE)?.2.take_bulk().unwrap_or_default();
    let after = from_seed(&mut m, short)?;
    // Five units in groups of three: a bulk walk, then two units too short for one.
    B::set_group(&mut m, case.part_group)?;
    let tail_far = rel(&from_seed(&mut m, ids)?.0, &want_tailed);
    let tail = m.body_parts(B::GATE)?.2.take_bulk().unwrap_or_default().ids;
    // A sequence's heat, then another's long prompt.
    B::set_group(&mut m, case.group)?;
    let mut id = {
        m.reset()?;
        prompt_pass(&mut m, |m| feed(m, short))?
    };
    for _ in 0..HEAT_STEPS {
        id = m.step(&[id])?;
    }
    let holds_heat = |m: &GpuModel<B>| -> Result<bool, GateError> {
        let machine = m.body(B::GATE)?.hybrid().swap();
        Ok(machine
            .ok_or("the load runs no machine")?
            .rule()
            .has_history())
    };
    let heated = holds_heat(&m)?;
    m.reset()?;
    prompt_pass(&mut m, |m| feed(m, ids))?;
    let fresh = m.body_parts(B::GATE)?.2.take_bulk().unwrap_or_default().ids;
    let cleared = heated && fresh == ids.len() && !holds_heat(&m)?;
    // No group of one unit is long enough, so the whole call goes by the units' way.
    B::set_group(&mut m, 1)?;
    let lone_far = rel(&from_seed(&mut m, ids)?.0, &want_tailed);
    let lone = m.body_parts(B::GATE)?.2.take_bulk().unwrap_or_default().ids;
    let alike =
        |r: &PromptRead| bits_equal(&r.0, &units.0) && first_parted(&r.1, &units.1).is_empty();
    let parted = first_parted(&others, &stores);
    let copied = took.ids == ids.len() && took.lane.experts > 0 && idle.ids == 0;
    let part = (case.least..ids.len()).contains(&tail) && tail_far <= band;
    let none = lone == 0 && lone_far <= band;
    let same = parted.is_empty() && bits_equal(&got, &want);
    let (under, after) = (alike(&under), alike(&after));
    let routed = still && route_far <= band;
    let pass = copied
        && host_slots == 0
        && same
        && under
        && after
        && part
        && none
        && routed
        && lent
        && cleared;
    println!(
        "bulk_prompt {word} ids={} walked={} copied={} host_slots={host_slots} parted={parted:?} logits_rel={:.2e} \
         card_keeps={still} card_route_rel={route_far:.2e} under_least={under} after={after} tail_walked={tail} tail_rel={tail_far:.2e} \
         lone_walked={lone} lone_rel={lone_far:.2e} heat_cleared={cleared} band={band:.1e} {}",
        ids.len(),
        took.ids,
        took.lane.experts,
        rel(&got, &want),
        verdict(pass)
    );
    Ok(pass)
}

/// The sizes of [`bulk_share`]'s calls.
pub struct ShareCase {
    /// The units of a walk.
    pub group: usize,
    /// The last card slots a layer streams as if they were lent.
    pub past: usize,
    /// The ids of a walk on the load whose experts the card holds, few enough past the first unit that every
    /// expert its rows pick was picked there.
    pub card_ids: usize,
    /// The ids of a shared walk of several units, and the rows of the narrower of its two unions.
    pub ids: usize,
    pub narrow: usize,
    /// A call in walks of `part.1` units whose first is longer than `part.2` ids and its last is not: the
    /// ids fed.
    pub part: (usize, usize, usize),
    /// What staging an expert waits, so the copies come slower than the walk reads them.
    pub pace: Duration,
    /// Logits through the host's kernels and the card's against the card's alone, relative L2.
    pub band: f64,
}

/// How a walk of [`bulk_share`] weighs an expert's copy against the host's sums of it.
#[derive(Clone, Copy)]
enum Weigh {
    /// A pick costs the host more than the copy: what the first unit picks crosses.
    Copies,
    /// The picks of an expert `n` rows route to evenly cost the host its copy: both sides take some.
    Even(usize),
}

/// The bulk walk of `m` over its own seats, walks of `most` ids or fewer shared by `weigh` in unions of
/// `rows` rows, none where that is `None`.
fn arm_share<B: WalkBody>(
    m: &mut GpuModel<B>,
    (case, seats): (&ShareCase, Seats),
    share: Option<(Weigh, usize, usize)>,
) -> Result<(), GateError> {
    let (gpu, w, body) = m.body_parts(B::GATE)?;
    let layer = *body.routed().first().ok_or("the load routes no layer")?;
    let source = body.residency_source().ok_or("the load holds no source")?;
    let expert = source.part_bytes(layer).iter().sum::<usize>() as f64;
    let used = <B::Router as RouterEntry>::N_USED;
    let share = share.map(|(weigh, most, rows)| {
        // The lane takes a byte a us, so a copy's price is the expert's bytes.
        let (host_us_per_col, host_us_fixed) = match weigh {
            Weigh::Copies => (4.0 * expert, 0.0),
            Weigh::Even(n) => {
                let picks = (n * used) as f64 / B::N_EXPERT as f64;
                (expert / picks, expert / 4.0)
            }
        };
        ShareArm {
            prices: Constants {
                lane_b_per_us: 1.0,
                host_us_per_col,
                host_us_fixed,
                card_us_fixed: 0.0,
                card_us_per_col: 0.0,
                union_burst_share: 0.0,
                card_tail_us: 0.0,
                expert_b: 0,
                experts: B::N_EXPERT,
                top_k: used,
            },
            front_us_per_row: 0.0,
            least: 1,
            most,
            union: (rows, 2),
        }
    });
    let mut arm = BulkArm {
        seats,
        least: |_| 1,
        share,
        ..B::bulk_arm()
    };
    (arm.lane.fill_threads, arm.lane.pace) = (1, case.pace);
    let word = body.arm_bulk_at(gpu, w, arm)?;
    if share.is_some() == word.contains("bulk_share=off") {
        return Err(format!("the load line says {word:?}").into());
    }
    Ok(())
}

/// What one prompt of [`bulk_share`] left, what its walks took and the slots the host served.
fn shared_seed<B: WalkBody>(
    m: &mut GpuModel<B>,
    ids: &[u32],
) -> Result<(PromptRead, BulkTook, u64), GateError> {
    let served = |m: &GpuModel<B>| -> Result<u64, GateError> {
        Ok(m.body(B::GATE)?.hybrid().stats().batch_host_slots)
    };
    let before = served(m)?;
    let read = from_seed(m, ids)?;
    let took = m.body_parts(B::GATE)?.2.take_bulk().unwrap_or_default();
    Ok((read, took, served(m)? - before))
}

/// A bulk walk whose experts the host shares against the walk that copies every layer whole, on two loads
/// `open` makes: every expert on the card (`true`), then a few of each layer (`false`).
///
/// On the first, where a copy is cheaper than any pick, the host sums nothing and the walk leaves the whole
/// one's bits. That asks for ids whose first unit reaches every expert the others do: the balance then sends
/// none, and each layer's products are one sum as the whole walk's are; a balance's are a second sum over
/// the first, held to the band alone. On the second both sides take some of every layer, the lane some by the
/// balance: the logits stay within `band` of the whole
/// walk's; each host expert is on one side or reached by no row, the lane copies those of its side and the
/// lent slots' alone, and the host serves the slots of its own alone; the same prompt again and the same rows
/// in narrower unions leave the same bits; and a call whose first walk is too long to share copies that one
/// whole and shares the rest.
pub fn bulk_share<B: WalkBody>(
    open: &dyn Fn(&'static str, bool) -> Result<GpuModel<B>, GateError>,
    ids: &[u32],
    case: &ShareCase,
) -> Result<bool, GateError> {
    if !tier::run_clause("bulk_share", Tag::SelfConsistency)? {
        return Ok(true);
    }
    const WIDE: usize = UNION_TAIL_MAX_COLS;
    let alike = |a: &PromptRead, b: &PromptRead| {
        bits_equal(&a.0, &b.0) && first_parted(&a.1, &b.1).is_empty()
    };
    let mut pass = {
        let mut m = open("share-card", true)?;
        B::set_group(&mut m, case.group)?;
        let on = (case, Seats::Lent);
        let ids = &ids[..case.card_ids];
        arm_share(&mut m, on, None)?;
        let (want, whole, _) = shared_seed(&mut m, ids)?;
        arm_share(&mut m, on, Some((Weigh::Copies, ids.len(), WIDE)))?;
        let (got, took, served) = shared_seed(&mut m, ids)?;
        let s = took.share.unwrap_or_default();
        let visits = m.body(B::GATE)?.routed().len() as u64;
        let ok = whole.ids == ids.len()
            && took.ids == ids.len()
            && s.layers == visits
            && (s.hosted, s.balanced, served) == (0, 0, 0)
            && alike(&got, &want);
        println!(
            "bulk_share_card ids={} walked={} split={} (want {visits}) hosted={} balanced={} served={served} \
             parted={:?} logits_rel={:.2e} {}",
            ids.len(),
            took.ids,
            s.layers,
            s.hosted,
            s.balanced,
            first_parted(&got.1, &want.1),
            rel(&got.0, &want.0),
            verdict(ok)
        );
        ok
    };
    let mut m = open("share-few", false)?;
    let on = (case, Seats::Own { past: case.past });
    m.reset()?;
    m.residency_reset()?;
    // Over the visits of a walk, the experts on the host and those of the slots streamed as if lent.
    let (visits, host, lent) = {
        let (_, _, body) = m.body_parts(B::GATE)?;
        let visits = body.routed();
        let parts = body.parts();
        let (mut host, mut lent) = (0, 0);
        for &l in &visits {
            let keeps = parts.ffn.n_card(l).saturating_sub(case.past);
            for id in 0..B::N_EXPERT as u32 {
                match parts.shell.hybrid().slots().slot(l, id) {
                    Some(Slot::Host) => host += 1,
                    Some(Slot::Card(s)) if s as usize >= keeps => lent += 1,
                    _ => {}
                }
            }
        }
        (visits.len() as u64, host, lent)
    };
    let sided = |s: &ShareStats, served: u64| {
        s.layers == visits
            && s.idle + s.hosted + s.copied == host
            && s.hosted > 0
            && s.copied > 0
            && served == s.host_slots
    };
    B::set_group(&mut m, case.group)?;
    let some = &ids[..case.ids];
    arm_share(&mut m, on, None)?;
    let (want, whole, _) = shared_seed(&mut m, some)?;
    let weigh = Weigh::Even(case.ids);
    arm_share(&mut m, on, Some((weigh, case.ids, WIDE)))?;
    let (got, took, served) = shared_seed(&mut m, some)?;
    let (again, _, _) = shared_seed(&mut m, some)?;
    arm_share(&mut m, on, Some((weigh, case.ids, case.narrow)))?;
    let (narrow, cut, _) = shared_seed(&mut m, some)?;
    let (s, c) = (
        took.share.unwrap_or_default(),
        cut.share.unwrap_or_default(),
    );
    let far = rel(&got.0, &want.0);
    let same = [alike(&again, &got), alike(&narrow, &got)];
    let ok = whole.lane.experts == host + lent
        && took.ids == case.ids
        && sided(&s, served)
        && s.balanced > 0
        && took.lane.experts == lent + s.copied
        && c.later > 0
        && same == [true; 2]
        && far <= case.band;
    println!(
        "bulk_share ids={} walked={} split={} (want {visits}) idle={} hosted={} copied={} (of {host}) balanced={} \
         crossed={} (want {}, whole {}) host_slots={} served={served} again={} narrow={} logits_rel={far:.2e} \
         band={:.1e} {}",
        case.ids,
        took.ids,
        s.layers,
        s.idle,
        s.hosted,
        s.copied,
        s.balanced,
        took.lane.experts,
        lent + s.copied,
        whole.lane.experts,
        s.host_slots,
        same[0],
        same[1],
        case.band,
        verdict(ok)
    );
    pass &= ok;
    // A walk too long to share, then the rest of the call, short enough.
    let (n, group, most) = case.part;
    let longer: Vec<u32> = ids.iter().copied().cycle().take(n).collect();
    B::set_group(&mut m, group)?;
    arm_share(&mut m, on, None)?;
    let (want, ..) = shared_seed(&mut m, &longer)?;
    arm_share(&mut m, on, Some((weigh, most, WIDE)))?;
    let (got, took, served) = shared_seed(&mut m, &longer)?;
    let s = took.share.unwrap_or_default();
    let far = rel(&got.0, &want.0);
    let crossed = (host + lent) + (lent + s.copied);
    let ok = took.ids == n && sided(&s, served) && took.lane.experts == crossed && far <= case.band;
    println!(
        "bulk_share_rest ids={n} walked={} split={} (want {visits}) hosted={} copied={} crossed={} \
         (want {crossed}) host_slots={} served={served} logits_rel={far:.2e} band={:.1e} {}",
        took.ids,
        s.layers,
        s.hosted,
        s.copied,
        took.lane.experts,
        s.host_slots,
        case.band,
        verdict(ok)
    );
    Ok(pass && ok)
}

/// The entries the collector holds, written as its file is and read back.
pub fn collected(
    collector: &Collector,
    (gate, set): (&str, &str),
    prompt: &[u32],
) -> Result<Vec<imatrix_walk::Entry>, GateError> {
    let dir = std::env::temp_dir().join(format!("{gate}.{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let out = dir.join("imatrix.gguf");
    collector.write(&out, (prompt.len() as u32, 1), set)?;
    let (_, entries) = imatrix_walk::read(&out)?;
    std::fs::remove_dir_all(&dir)?;
    Ok(entries)
}

/// The entries that do not count what they were fed over `n` positions: each dense weight
/// `rows_a_position` of its name and layer, each expert its picks.
pub fn miscounted(
    entries: &[imatrix_walk::Entry],
    rows_a_position: impl Fn(&str, usize) -> usize,
    n: usize,
    picks: &[Vec<u32>],
) -> Result<Vec<String>, GateError> {
    let mut wrong = Vec::new();
    for (name, _, n_mat, _, counts) in entries {
        let layer = name.strip_prefix("blk.").and_then(|r| r.split('.').next());
        let l: usize = layer
            .ok_or_else(|| format!("{name}: no layer's"))?
            .parse()?;
        let rows = rows_a_position(name, l);
        let as_fed = if *n_mat == 1 {
            f64::from(counts[0]) == (rows * n) as f64
        } else {
            counts.len() == picks[l].len()
                && counts
                    .iter()
                    .zip(&picks[l])
                    .all(|(c, p)| f64::from(*c) == f64::from(*p))
        };
        if !as_fed {
            wrong.push(name.clone());
        }
    }
    Ok(wrong)
}
