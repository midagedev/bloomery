//! Checkpoints of a model's recurrent state, as pure rules: where a prompt
//! call takes them ([`marks`]), which prefix a cut keeps ([`Ledger::keep`]),
//! what a cut restores ([`Ledger::cut`]), which slot a new one fills
//! ([`Ledger::take`]) under a host budget ([`capacity`]), and which points a
//! save carries away ([`save_points`]).
//!
//! A layer with a recurrent store ([`crate::state::copied`]) holds one state
//! written in place by every position: a cut behind the current position
//! finds that history only in a copy taken at the cut's position. Every other
//! store is cut by position, so a checkpoint is the recurrent layers' stores
//! alone, and the positions it serves are exactly the ones it was taken at.
//!
//! The ledger knows positions, never ids: after a cut to `n` the points past
//! `n` belong to the branch the cut abandoned, and they are dropped (a later
//! branch may reach their positions with other ids). The position itself is
//! the caller's: every call takes the position the model stands at.
//!
//! A cut is planned here and carried out by the caller at its next device
//! call ([`Ledger::pending`]): the restore's copy, or the zeroed stores of an
//! empty model. A point the ledger drops or evicts may still be the source
//! of that pending restore only until the caller applies it, which it does
//! before any take ([`Ledger::take`] refuses while a cut waits).
//!
//! Every outcome is named: [`Kept`] says what a cut keeps and why in a stable
//! code and a sentence with the positions ([`Why::code`], `Display`), and an
//! evicted point stays listed so that a miss it caused reads as an eviction.
//!
//! A verify pass takes positions back without a checkpoint. Its rows run from
//! the position the model stands at, and the commit keeps the first `k` of
//! them, row 0 always. Two rules say what the stores hold after it: [`Lanes`]
//! for a recurrent state written row by row into lanes, and [`Rewind`] for a
//! host history of the last tokens. A pass is begun with the position and its
//! rows and committed with `k`; each refusal is a [`PassError`].

use std::fmt;
use std::num::NonZeroUsize;

use crate::prompt::{call_batches, groups};
use crate::stores::PASS_ROWS;

/// The host bytes one model's checkpoints may hold unless its load names
/// another budget: exllamav3's recurrent cache default.
pub const HOST_BUDGET: u64 = 4 << 30;

/// The checkpoint budget's lever: bytes (`_` separators, `M` and `G` binary units) in place
/// of [`HOST_BUDGET`] for every price of this process ([`host_budget`]).
pub const CKPT_BUDGET: &str = "BLOOMERY_CKPT_BUDGET";

/// The process's checkpoint budget: fixed once, by [`set_host_budget`] or by the first
/// [`host_budget`] read, whichever comes first.
static BUDGET: std::sync::OnceLock<u64> = std::sync::OnceLock::new();

/// The host bytes one sequence's checkpoints may hold: what `--checkpoint-budget` set
/// ([`set_host_budget`]), else `BLOOMERY_CKPT_BUDGET` when set, else [`HOST_BUDGET`], fixed at the
/// first read of a process, so the plan's reserve and the body's ledger, which both price through
/// [`Price`], take the same figure. A lever value that is no byte count, or 0, is a named panic.
#[must_use]
pub fn host_budget() -> u64 {
    *BUDGET.get_or_init(|| match lever() {
        Ok(Some(bytes)) => bytes,
        Ok(None) => HOST_BUDGET,
        Err(e) => panic!("{e}"),
    })
}

/// `BLOOMERY_CKPT_BUDGET` as the process's environment holds it: bytes when set, `None` unset,
/// refused by name otherwise ([`budget_of_lever`]).
fn lever() -> Result<Option<u64>, String> {
    match std::env::var(CKPT_BUDGET) {
        Err(std::env::VarError::NotPresent) => budget_of_lever(None),
        Ok(v) => budget_of_lever(Some(&v)),
        Err(e) => Err(format!("{CKPT_BUDGET}: {e}")),
    }
}

/// The lever's value `v` (`None` unset) as bytes, refused by name: the start asks it
/// ([`check_lever`]) so a value the lever's kind took and this read does not (a 0) ends the start,
/// not the first price read.
fn budget_of_lever(v: Option<&str>) -> Result<Option<u64>, String> {
    v.map(|v| {
        budget_bytes(v).ok_or_else(|| {
            format!("{CKPT_BUDGET}={v:?}: expected bytes above 0, a count with an optional M or G")
        })
    })
    .transpose()
}

/// Reads `BLOOMERY_CKPT_BUDGET` at the start, so a value the lever's own check
/// (`bloomery_levers`, kind `Bytes`) lets through and [`host_budget`] cannot read ends the
/// start with the variable's name; the figure is not fixed (a flag may still set it,
/// [`set_host_budget`]).
///
/// # Errors
/// The variable is set to anything but bytes above 0 with an optional `M` or `G`.
pub fn check_lever() -> Result<(), String> {
    lever().map(drop)
}

/// Fixes the process's checkpoint budget at `bytes`, for a flag that stands for
/// `BLOOMERY_CKPT_BUDGET`: it replaces the lever without writing the environment. It must come
/// before the first [`host_budget`] read, which fixes the figure for the process; after that it
/// is refused by name with the figure in force, unless that figure is `bytes` itself. 0 is
/// refused.
///
/// # Errors
/// `bytes` is 0, or the budget was fixed at another figure already.
pub fn set_host_budget(bytes: u64) -> Result<(), String> {
    fix(&BUDGET, bytes)
}

/// [`set_host_budget`] over `cell`: the first figure that reaches it stays.
fn fix(cell: &std::sync::OnceLock<u64>, bytes: u64) -> Result<(), String> {
    if bytes == 0 {
        return Err("the checkpoint budget is bytes above 0".to_owned());
    }
    let held = *cell.get_or_init(|| bytes);
    if held == bytes {
        Ok(())
    } else {
        Err(format!(
            "the checkpoint budget is {held} bytes already, fixed by an earlier setting or by the \
             first price read in this process; {bytes} came too late"
        ))
    }
}

/// `v` as bytes: digits with optional `_` separators, optionally followed by `M` (MiB) or `G`
/// (GiB); none for anything else and for 0. The grammar of `BLOOMERY_CKPT_BUDGET` and of
/// `--checkpoint-budget`: the lever's own (`bloomery_levers::parse_bytes`, the registry's
/// `Kind::Bytes`, which the start checks the variable by), less the 0 it takes. A grammar that
/// is narrower than the lever's lets a value through the start and ends the first price read.
#[must_use]
pub fn budget_bytes(v: &str) -> Option<u64> {
    let (digits, unit) = match (v.strip_suffix('G'), v.strip_suffix('M')) {
        (Some(d), _) => (d, 1u64 << 30),
        (_, Some(d)) => (d, 1u64 << 20),
        _ => (v, 1),
    };
    let digits: String = digits.chars().filter(|&c| c != '_').collect();
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits
        .parse::<u64>()
        .ok()
        .and_then(|n| n.checked_mul(unit))
        .filter(|&b| b > 0)
}

/// The positions a prompt call from `from` to `to` (`to` > `from`) takes a
/// checkpoint at, ascending: its start when the model holds any position
/// there, every multiple of `every` inside it (none when `every` is 0), and
/// its end. Multiples of `every` fall on the same positions whichever call
/// reaches them, so a prompt sent again takes the same points.
#[must_use]
pub fn marks(from: u32, to: u32, every: u32) -> Vec<u32> {
    let mut v = Vec::new();
    if to <= from {
        return v;
    }
    if from > 0 {
        v.push(from);
    }
    if let Some(q) = from.checked_div(every) {
        let mut p = (q + 1).saturating_mul(every);
        while p < to {
            v.push(p);
            p = p.saturating_add(every);
        }
    }
    v.push(to);
    v
}

/// `marks` ([`marks`]' of a prompt call from `from`) with a point `tail` positions before the call's end
/// beside them: a request that shares all but the call's last `tail` ids or fewer feeds those again and
/// no others, and the call walks them alone. As they are where the ids past the last mark before the end
/// are one unit of `unit` or less, which such a point would make two walks of.
///
/// `walk` is the units a walk runs together ([`groups`]) where a walk costs the same however few its ids.
/// There the point is the start of the call's last unit where that is reached in a walk fewer.
#[must_use]
pub fn with_tail(
    mut marks: Vec<u32>,
    from: u32,
    (unit, tail): (u32, u32),
    walk: Option<usize>,
) -> Vec<u32> {
    let Some(to) = marks.pop() else {
        return marks;
    };
    let unit = unit.max(1);
    let last = marks.last().copied().unwrap_or(from);
    let n = to.saturating_sub(last);
    if n > unit.max(tail) {
        let walks = |n: u32| walk.map_or(0, |g| groups(n.div_ceil(unit) as usize, g).len());
        let (tail_at, unit_at) = (n - tail, (n - 1) / unit * unit);
        let fewer = walks(unit_at) < walks(tail_at);
        marks.push(last + if fewer { unit_at } else { tail_at });
    }
    marks.push(to);
    marks
}

/// Where [`with_tail`]'s point is taken inside the call's last walk, for a body whose walks take points of
/// their own ([`turn_marks`], `turns` here): `tail` positions before the end of `marks` ([`marks`]' of a call
/// from `from`), whose ids past the last mark before that end are `least` or more, one walk's worth. The tail
/// is then a unit of its own there, and no call. `None` where [`with_tail`] leaves its point elsewhere or
/// none, for fewer ids, and where the unit more takes a walk of `walk` units more than the ids before it.
#[must_use]
pub fn tail_inside(
    marks: &[u32],
    from: u32,
    turns: &[u32],
    (unit, tail): (u32, u32),
    (least, walk): (usize, usize),
) -> Option<u32> {
    let (&to, before) = marks.split_last()?;
    let last = before.last().copied().unwrap_or(from);
    let (n, at) = (to.saturating_sub(last), to.checked_sub(tail)?);
    if n <= unit.max(tail) || (n as usize) < least {
        return None;
    }
    let apart = with_tail(marks.to_vec(), from, (unit, tail), Some(walk));
    if apart.iter().rev().nth(1) != Some(&at) {
        return None;
    }
    let mut cuts: Vec<u32> = turns.iter().copied().filter(|&p| p < at).collect();
    cuts.push(at);
    let walks = |to: u32, cuts: &[u32]| {
        groups(call_batches(last, to, cuts, unit as usize).len(), walk).len()
    };
    let without = walks(at, &cuts);
    cuts.push(to);
    (walks(to, &cuts) == without).then_some(at)
}

/// The message starts a prompt call from `from` to `to` takes a point at inside its walk, ascending, of
/// `starts` (ascending): the last, then each before it that lies `least` positions or more under the next
/// one taken. None within `least` of the call's start, where a point stands already, and none in the
/// call's last `tail` ids, which [`with_tail`]'s point is taken before.
#[must_use]
pub fn turn_marks(starts: &[u32], (from, to): (u32, u32), (least, tail): (u32, u32)) -> Vec<u32> {
    let mut v: Vec<u32> = Vec::new();
    for &at in starts.iter().rev() {
        let under = v
            .last()
            .is_none_or(|&next| next.saturating_sub(at) >= least.max(1));
        if at > from && at - from >= least && at.saturating_add(tail) <= to && under {
            v.push(at);
        }
    }
    v.reverse();
    v
}

/// Whether one of `starts` lies less than `least` positions past `from`: the call then opens with a user's
/// message, whose turn the point at the call's start is the first of.
#[must_use]
pub fn opens_turn(starts: &[u32], from: u32, least: u32) -> bool {
    starts
        .iter()
        .any(|&at| at >= from && at - from < least.max(1))
}

/// Whether a point at `pos` is an anchor of checkpoints spaced `every`
/// positions: `every` times a power of two (`every`, 2·`every`, 4·`every`,
/// …). None when `every` is 0.
#[must_use]
pub fn anchor(pos: u32, every: u32) -> bool {
    pos.checked_div(every)
        .is_some_and(|q| pos.is_multiple_of(every) && q.is_power_of_two())
}

/// The points a save at `pos` carries, ascending, of the `held` points a
/// ledger spaced `every` positions holds: the first point, every anchor
/// ([`anchor`]) below `pos`, and the last point below `pos`. A request that
/// shares only the first `n` positions of the saved prompt restores at the
/// nearest carried point at or below `n`. When the ledger retains every
/// anchor, that point is within a factor of 2 of `n` once `n` reaches the
/// first anchor. The save carries at most two points besides the anchors.
/// A position the ledger does not hold is skipped, never made up. `held` is
/// ascending.
#[must_use]
pub fn save_points(held: &[u32], pos: u32, every: u32) -> Vec<u32> {
    let below = held.partition_point(|&p| p < pos);
    let last = below.checked_sub(1);
    held[..below]
        .iter()
        .enumerate()
        .filter(|&(i, &p)| i == 0 || anchor(p, every) || Some(i) == last)
        .map(|(_, &p)| p)
        .collect()
}

/// Which of the points a state carries (`carried`, ascending, [`Ledger::save_points`]) is the start of a
/// user's turn: the one that is neither the first, nor an anchor, nor the last.
#[must_use]
pub fn carried_turn(carried: &[u32], every: u32) -> Option<u32> {
    let between = carried.get(1..carried.len().max(2) - 1)?;
    between.iter().rev().find(|&&p| !anchor(p, every)).copied()
}

/// How many checkpoints of `bytes` each fit `budget`: refused by name when
/// not one does, or when a checkpoint copies nothing.
pub fn capacity(budget: u64, bytes: u64) -> Result<usize, CheckpointError> {
    if bytes == 0 || budget < bytes {
        return Err(CheckpointError::Budget { budget, bytes });
    }
    usize::try_from(budget / bytes).map_err(|_| CheckpointError::Budget { budget, bytes })
}

/// What one checkpoint of a model costs on the host and how a prompt call
/// spaces them: the family's own facts, one derivation read by the body that
/// makes the sequences' `Checkpoints` and by the plan that reserves their
/// bytes, so the two cannot differ.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Price {
    /// The host bytes one checkpoint copies.
    pub point_bytes: u64,
    /// The spacing of a prompt call's inner checkpoints ([`marks`]).
    pub every: u32,
}

impl Price {
    /// The most inner points a save can carry at `positions`: the first,
    /// anchors and last below it, capped by the slots the context's budget
    /// holds. A stateless body (`point_bytes == 0`) carries none. The current
    /// recurrent state is separate from these points.
    #[must_use]
    pub fn saved_points(self, positions: u64) -> u64 {
        let below = positions.saturating_sub(1);
        let multiples = below.checked_div(u64::from(self.every)).unwrap_or(0);
        let anchors = multiples.checked_ilog2().map_or(0, |n| u64::from(n) + 1);
        let fit = host_budget().checked_div(self.point_bytes).unwrap_or(0);
        below.min(anchors + 2).min(fit)
    }

    /// The host bytes one sequence's checkpoints hold at most in a load of
    /// `ctx` positions: the points one prompt call over the whole context
    /// takes ([`marks`] from 0 to `ctx`) and one more, no more than
    /// [`host_budget`] fits ([`capacity`]). The one more keeps the previous
    /// call's end: two calls that share the context take at most the inner
    /// multiples below `ctx` (one fewer than the whole call's points) and the
    /// two ends, so the point a resumed prefix needs, where the call before
    /// ended, is never the one displaced. A ledger of this budget is made of
    /// exactly that many slots, so it is the bound on what the sequence pins;
    /// later points use [`Ledger::take`]'s order, preserving the first prefix
    /// and anchors before later marks, and never grow the pin. Refused by name
    /// for a context of no positions or past the u32 positions, and a
    /// checkpoint [`capacity`] refuses.
    pub fn budget(self, ctx: u64) -> Result<u64, CheckpointError> {
        let at = u32::try_from(ctx).map_err(|_| CheckpointError::Context { ctx })?;
        budget_for(at, self.every, self.point_bytes)
    }
}

/// [`Price::budget`] over a context of `ctx` u32 positions.
fn budget_for(ctx: u32, every: u32, point_bytes: u64) -> Result<u64, CheckpointError> {
    let fit = capacity(host_budget(), point_bytes)?;
    let whole = marks(0, ctx, every).len();
    let held = if whole == 0 { 0 } else { fit.min(whole + 1) };
    u64::try_from(held)
        .ok()
        .and_then(|n| n.checked_mul(point_bytes))
        .filter(|&bytes| bytes > 0)
        .ok_or(CheckpointError::Budget {
            budget: 0,
            bytes: point_bytes,
        })
}

/// The host bytes `slots` sequences pin at most when each holds `budget`
/// ([`Price::budget`]); `u64::MAX` past u64, which no host holds.
#[must_use]
pub fn pinned(slots: usize, budget: u64) -> u64 {
    u64::try_from(slots).map_or(u64::MAX, |n| n.saturating_mul(budget))
}

/// A ledger of `capacity` points of `point_bytes` against the `budget` it was
/// made for: refused by name unless its slots are exactly the budget's
/// bytes, the figure a plan reserved the host for.
pub fn check_ledger(budget: u64, capacity: usize, point_bytes: u64) -> Result<(), CheckpointError> {
    let held = u64::try_from(capacity)
        .ok()
        .and_then(|n| n.checked_mul(point_bytes));
    if held != Some(budget) {
        return Err(CheckpointError::Held {
            capacity,
            bytes: point_bytes,
            budget,
        });
    }
    Ok(())
}

/// What a cut to at most `asked` positions keeps of the `held` the model
/// stands at, and why.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Kept {
    pub asked: u32,
    pub held: u32,
    /// The positions the cut keeps: at most `asked` and `held`.
    pub at: u32,
    pub why: Why,
}

/// Why a cut keeps what it keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    /// `asked` reaches every held position: nothing is taken back.
    Current,
    /// A cut to 0: the empty model, which needs no copy.
    Empty,
    /// The checkpoint at `at` is copied back. `lost` is the point an
    /// eviction removed between `at` and `asked`, if one did.
    Checkpoint { lost: Option<u32> },
    /// No checkpoint lies at or below `asked`: the cut keeps nothing. `lost`
    /// is the point an eviction removed at or below `asked`, if one did.
    Missed { lost: Option<u32> },
    /// A body's own rule, which states no reason of its own.
    Rule,
    /// The checkpoint at `point` lies at or below `asked`, but the body's window rings were
    /// written on past the keys a restore there reads ([`Floors::restore`]): the cut keeps
    /// nothing.
    Overrun { point: u32 },
}

impl Why {
    /// The reason as one stable word, for records and metrics.
    #[must_use]
    pub fn code(self) -> &'static str {
        match self {
            Why::Current => "current",
            Why::Empty => "empty",
            Why::Checkpoint { .. } => "checkpoint",
            Why::Missed { lost: None } => "no-checkpoint",
            Why::Missed { lost: Some(_) } => "evicted",
            Why::Rule => "rule",
            Why::Overrun { .. } => "overrun",
        }
    }
}

impl Kept {
    /// What a body's own rule keeps, with no reason of its own.
    #[must_use]
    pub fn rule(asked: u32, held: u32, at: u32) -> Kept {
        Kept {
            asked,
            held,
            at,
            why: Why::Rule,
        }
    }

    /// How far past the restored point a body's stores were written, `written` being the one
    /// past the highest position any step or pass wrote to them: where the cut restores a
    /// checkpoint ([`Why::Checkpoint`]), `written` less the point (0 when the last write was the
    /// point's own); `None` where it restores none. Debuggability only: it moves nothing.
    #[must_use]
    pub fn past(&self, written: u32) -> Option<u32> {
        matches!(self.why, Why::Checkpoint { .. }).then(|| written.saturating_sub(self.at))
    }
}

impl fmt::Display for Kept {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Kept {
            asked, held, at, ..
        } = *self;
        write!(f, "{}: ", self.why.code())?;
        match self.why {
            Why::Current => write!(f, "the {held} held positions stand (asked {asked})"),
            Why::Empty => write!(f, "a cut to the empty model (asked {asked}, held {held})"),
            Why::Checkpoint { lost } => {
                write!(
                    f,
                    "the recurrent state copied back at {at} for {asked} of {held} held"
                )?;
                match lost {
                    Some(e) => write!(f, "; the checkpoint at {e} was evicted by the host budget"),
                    None => Ok(()),
                }
            }
            Why::Missed { lost: None } => write!(
                f,
                "the recurrent state stands at {held} and no checkpoint lies at or below {asked}"
            ),
            Why::Missed { lost: Some(e) } => write!(
                f,
                "the checkpoint at {e} (at or below {asked}) was evicted by the host budget and \
                 none lies below it; the recurrent state stands at {held}"
            ),
            Why::Rule => write!(f, "the body's rule keeps {at} of {asked} (held {held})"),
            Why::Overrun { point } => write!(
                f,
                "the checkpoint at {point} (at or below {asked}) cannot be restored: the window \
                 rings were written on past the keys it reads; the state stands at {held}"
            ),
        }
    }
}

/// The two floors of a body that takes positions back by position and from checkpoints
/// ([`Ledger::keep_floored`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Floors {
    /// The lowest position a cut takes back to by position.
    pub by_position: u32,
    /// The lowest checkpoint a cut restores from.
    pub restore: u32,
}

/// What a cut does to the stores the ledger copies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cut {
    /// Nothing: the cut is at the held position.
    Stay,
    /// Every copied store back to zero.
    Empty,
    /// Every copied store from slot `slot`, which holds position `at`.
    Restore { slot: usize, at: u32 },
}

/// Where a checkpoint at the held position goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Take {
    /// Position 0: the empty model needs no copy.
    Empty,
    /// A checkpoint already stands there.
    Held,
    /// Copy the stores into slot `slot`, which the caller makes first when
    /// `new`; `evicted` is the position whose point gave the slot up.
    Copy {
        slot: usize,
        new: bool,
        evicted: Option<u32>,
    },
}

/// A call the ledger refuses, by name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CheckpointError {
    /// Not one checkpoint of `bytes` fits `budget`, or a checkpoint copies
    /// nothing.
    Budget { budget: u64, bytes: u64 },
    /// A cut past the held position.
    Past { n: u32, held: u32 },
    /// A cut to a position nothing restores; what a cut there keeps instead.
    NotKept(Kept),
    /// A take while a cut waits for its copy.
    Pending { at: u32 },
    /// A take at `at` while a point stands past it: the model was cut
    /// without the ledger.
    Behind { at: u32, point: u32 },
    /// A restore of position `at` from slot `slot`, whose last finished copy
    /// holds `holds` (none: never copied, or a copy that failed).
    Unwritten {
        slot: usize,
        at: u32,
        holds: Option<u32>,
    },
    /// A forget of position `at`, where no checkpoint stands.
    Unknown { at: u32 },
    /// A budget asked at a context past the u32 positions the marks are.
    Context { ctx: u64 },
    /// A ledger of `capacity` slots of `bytes` that is not the `budget` it
    /// was made for.
    Held {
        capacity: usize,
        bytes: u64,
        budget: u64,
    },
}

impl fmt::Display for CheckpointError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CheckpointError::Budget { budget, bytes } => write!(
                f,
                "a checkpoint of {bytes} bytes and a host budget of {budget}: not one fits"
            ),
            CheckpointError::Past { n, held } => {
                write!(f, "a cut to {n} past the {held} held positions")
            }
            CheckpointError::NotKept(k) => write!(
                f,
                "a cut to {}: no checkpoint restores it; a cut keeps {} ({k})",
                k.asked, k.at
            ),
            CheckpointError::Pending { at } => write!(
                f,
                "a checkpoint at {at} while a cut waits for its copy: apply the cut first"
            ),
            CheckpointError::Behind { at, point } => write!(
                f,
                "a checkpoint at {at} while one stands at {point}: the model was cut without \
                 the ledger"
            ),
            CheckpointError::Unwritten { slot, at, holds } => match holds {
                Some(h) => write!(
                    f,
                    "a restore of position {at} from slot {slot}, whose last finished copy holds \
                     position {h}"
                ),
                None => write!(
                    f,
                    "a restore of position {at} from slot {slot}, which no copy has finished"
                ),
            },
            CheckpointError::Unknown { at } => {
                write!(f, "a forget of position {at}, where no checkpoint stands")
            }
            CheckpointError::Context { ctx } => write!(
                f,
                "a context of {ctx} positions passes the u32 positions a checkpoint stands at"
            ),
            CheckpointError::Held {
                capacity,
                bytes,
                budget,
            } => write!(
                f,
                "the checkpoints hold {capacity} slots of {bytes} bytes; the budget is {budget} \
                 bytes"
            ),
        }
    }
}

impl std::error::Error for CheckpointError {}

/// Whether slot `slot`, whose last finished copy holds `holds`, may be read
/// back as position `at`: only when it holds exactly that. The slot's own
/// record, apart from the ledger's point, so a point that names a slot no
/// copy filled is refused by name instead of restoring its zeros.
pub fn restorable(slot: usize, holds: Option<u32>, at: u32) -> Result<(), CheckpointError> {
    if holds == Some(at) {
        Ok(())
    } else {
        Err(CheckpointError::Unwritten { slot, at, holds })
    }
}

/// What the ledger has done since its model's load.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Checkpoints copied.
    pub taken: u64,
    /// Points given up for a new one under the budget.
    pub evicted: u64,
    /// Cuts that copied a checkpoint back.
    pub restored: u64,
    /// Points a cut or a reset dropped as another branch's.
    pub dropped: u64,
}

/// One checkpoint: its position, its slot, when it was last used, whether
/// a call that began after steps took it ([`Ledger::call`]), and whether a
/// user's turn starts there ([`Ledger::turn`]).
#[derive(Clone, Copy, Debug)]
struct Point {
    pos: u32,
    slot: usize,
    used: u64,
    reply: bool,
    turn: bool,
}

/// The points a ledger keeps free of its turns' starts ([`Ledger::turn`]): the first, the newest prompt
/// end, and the four one call takes at most beside them (its start, a multiple of the spacing, its tail's
/// start, its end). A call that found fewer would give up a point it took itself.
const TURN_ROOM: usize = 6;

/// The checkpoints of one model's recurrent state: at most `cap` slots,
/// the least recently used point giving its slot up to a new one. With
/// nonzero spacing, the first point leaves last, and later anchors
/// ([`anchor`] at the spacing `every`) stay before later non-anchor marks.
/// A save carries the first point and the doubling ones ([`save_points`]).
///
/// A prompt call that begins where a point stands, or at 0, continues a
/// request's prompt; one that begins elsewhere began after steps, a reply's
/// own ([`Ledger::call`]). The newest point a continuing call took, where the
/// request's prompt ended, is the one the next request restores: it leaves
/// last once a reply's points stand past it, and the points a reply's calls
/// take leave before any other.
///
/// A caller that knows where the user's turns start says so ([`Ledger::turn`]), and the newest of those
/// points stay beside the anchors, as many as the slots spare; a caller that never says has none.
#[derive(Clone, Debug)]
pub struct Ledger {
    cap: usize,
    /// The spacing of the points the anchors are of; 0 has no anchor.
    every: u32,
    /// Ascending by position, every one at or below the held position.
    points: Vec<Point>,
    /// Slots made and holding no point.
    free: Vec<usize>,
    made: usize,
    clock: u64,
    /// Positions whose points an eviction removed, ascending, on the
    /// current branch.
    evicted: Vec<u32>,
    /// Whether the call in progress began after steps.
    reply: bool,
    pending: Option<Cut>,
    stats: Stats,
}

impl Ledger {
    /// An empty ledger of `cap` slots, at least one, of points spaced
    /// `every` positions.
    pub fn new(cap: usize, every: u32) -> Result<Ledger, CheckpointError> {
        if cap == 0 {
            return Err(CheckpointError::Budget {
                budget: 0,
                bytes: 0,
            });
        }
        Ok(Ledger {
            cap,
            every,
            points: Vec::new(),
            free: Vec::new(),
            made: 0,
            clock: 0,
            evicted: Vec::new(),
            reply: false,
            pending: None,
            stats: Stats::default(),
        })
    }

    #[must_use]
    pub fn capacity(&self) -> usize {
        self.cap
    }

    #[must_use]
    pub fn stats(&self) -> Stats {
        self.stats
    }

    /// The checkpoints' positions, ascending.
    #[must_use]
    pub fn positions(&self) -> Vec<u32> {
        self.points.iter().map(|p| p.pos).collect()
    }

    /// A prompt call begins at `from`, the position the model stands at,
    /// before its takes. It continues a request's prompt at 0 or where a
    /// point stands, taking that point's kind; anywhere else steps ran since
    /// the last point, and the call is a reply's own: the points it takes
    /// leave before every point a request's prompt took, and never displace
    /// the newest of those. A caller that never says keeps every call a
    /// request's, and the points leave least recently used first.
    pub fn call(&mut self, from: u32) {
        self.reply = from != 0 && self.points.last().is_none_or(|p| p.pos != from || p.reply);
    }

    /// A user's turn starts at `at`, where a point stands: a request that edits that message, or drops
    /// what a turn since then said, goes back to it, so it stays beside the anchors while it is one of
    /// the newest the slots spare ([`TURN_ROOM`]). The points the turn before took
    /// are worth less from here on: they leave as a reply's do. Refused by name where no point stands.
    pub fn turn(&mut self, at: u32) -> Result<(), CheckpointError> {
        let i = self
            .points
            .iter()
            .position(|p| p.pos == at)
            .ok_or(CheckpointError::Unknown { at })?;
        for p in self.points[..i].iter_mut().filter(|p| !p.turn) {
            p.reply = true;
        }
        self.points[i].turn = true;
        self.points[i].reply = false;
        Ok(())
    }

    /// The points a save at `pos` carries: [`save_points`]' of those held and, for a caller that says where
    /// the user's turns start ([`Ledger::turn`]), the newest of those below `pos`. A session another one
    /// interrupted then comes back to its last message as one still in the slot does, and not to its opening.
    #[must_use]
    pub fn save_points(&self, pos: u32) -> Vec<u32> {
        let held: Vec<u32> = self.points.iter().map(|p| p.pos).collect();
        let mut carried = save_points(&held, pos, self.every);
        let turn = self.points.iter().rev().find(|p| p.turn && p.pos < pos);
        if let Some(Err(i)) = turn.map(|t| carried.binary_search(&t.pos)) {
            carried.extend(turn.map(|t| t.pos));
            carried[i..].rotate_right(1);
        }
        carried
    }

    /// The turns' starts that stay beside the anchors: the newest, as many as the slots hold past
    /// [`TURN_ROOM`] and the anchors, one at least where the ledger has five slots or more.
    fn turns_kept(&self) -> usize {
        if self.cap + 1 < TURN_ROOM {
            return 0;
        }
        let anchors = self
            .points
            .iter()
            .skip(1)
            .filter(|p| anchor(p.pos, self.every))
            .count();
        self.cap.saturating_sub(TURN_ROOM + anchors).max(1)
    }

    /// The cut waiting for the caller's copy.
    #[must_use]
    pub fn pending(&self) -> Option<Cut> {
        self.pending
    }

    /// The caller carried out the pending cut.
    pub fn applied(&mut self) {
        self.pending = None;
    }

    /// The longest prefix of at most `n` positions a cut keeps of the
    /// `held` the model stands at: all of them when `n` reaches `held`, the
    /// empty model at 0, else the checkpoint at or below `n` nearest to it.
    #[must_use]
    pub fn keep(&self, n: u32, held: u32) -> Kept {
        let asked = n;
        let n = n.min(held);
        let at = |at, why| Kept {
            asked,
            held,
            at,
            why,
        };
        if n == held {
            return at(held, Why::Current);
        }
        if n == 0 {
            return at(0, Why::Empty);
        }
        let point = self.points.iter().rev().find(|p| p.pos <= n).map(|p| p.pos);
        let lost = self
            .evicted
            .iter()
            .rev()
            .find(|&&e| e <= n && point.is_none_or(|p| e > p))
            .copied();
        match point {
            Some(p) => at(p, Why::Checkpoint { lost }),
            None => at(0, Why::Missed { lost }),
        }
    }

    /// [`Ledger::keep`] for a body that takes a position back two ways: by position, with no
    /// copy, from `floors.by_position` up to `held` (`Why::Rule`), and from a checkpoint at or
    /// above `floors.restore`. A checkpoint below that floor is no checkpoint: the nearest one
    /// at or below `n` being the highest candidate, the cut keeps nothing and says so
    /// ([`Why::Overrun`]).
    #[must_use]
    pub fn keep_floored(&self, n: u32, held: u32, floors: Floors) -> Kept {
        let kept = self.keep(n, held);
        match kept.why {
            Why::Current | Why::Empty => kept,
            _ if n >= floors.by_position => Kept::rule(n, held, n),
            Why::Checkpoint { .. } if kept.at < floors.restore => Kept {
                at: 0,
                why: Why::Overrun { point: kept.at },
                ..kept
            },
            _ => kept,
        }
    }

    /// A cut to `n` of the `held` the model stands at that the body takes by position, the
    /// copied stores holding what a step at `n` reads: every point past `n` is dropped as
    /// another branch's, and no copy waits for it. A cut already waiting stays. Refused by name
    /// past `held`.
    pub fn by_position(&mut self, n: u32, held: u32) -> Result<(), CheckpointError> {
        if n > held {
            return Err(CheckpointError::Past { n, held });
        }
        self.drop_past(n);
        Ok(())
    }

    /// Plan a cut to `n` of the `held` the model stands at: nothing at
    /// `held`, the empty model at 0, the copy back of the checkpoint at `n`;
    /// any other `n` is refused by name. Every point past `n` is dropped,
    /// and the cut waits in [`Ledger::pending`] — a later cut replaces it,
    /// a cut at the held position leaves it.
    pub fn cut(&mut self, n: u32, held: u32) -> Result<Cut, CheckpointError> {
        if n > held {
            return Err(CheckpointError::Past { n, held });
        }
        if n == held {
            return Ok(Cut::Stay);
        }
        let cut = if n == 0 {
            Cut::Empty
        } else {
            let i = self
                .points
                .iter()
                .position(|p| p.pos == n)
                .ok_or_else(|| CheckpointError::NotKept(self.keep(n, held)))?;
            self.clock += 1;
            self.points[i].used = self.clock;
            self.points[i].reply = false;
            self.stats.restored += 1;
            Cut::Restore {
                slot: self.points[i].slot,
                at: n,
            }
        };
        self.drop_past(n);
        self.pending = Some(cut);
        Ok(cut)
    }

    /// A checkpoint at `at`, the position the model stands at: nothing at 0
    /// or where one stands; else a free slot, a new one while fewer than the
    /// capacity are made, or the least recently used point's that is neither
    /// the first point nor an anchor. With nonzero spacing, anchors leave
    /// next and the first point only when it is the sole slot. A ledger
    /// without spacing uses least recent order. A point taken in a reply's
    /// call ([`Ledger::call`]) leaves before any other, and the newest point
    /// a request's prompt took, while a reply's point stands past it or
    /// takes the slot, leaves
    /// after all of them, the first point too. A turn's start the ledger keeps ([`Ledger::turn`]) leaves
    /// with the anchors. Refused while a cut waits, and when a point stands past `at`.
    pub fn take(&mut self, at: u32) -> Result<Take, CheckpointError> {
        if self.pending.is_some() {
            return Err(CheckpointError::Pending { at });
        }
        if let Some(p) = self.points.last()
            && p.pos > at
        {
            return Err(CheckpointError::Behind { at, point: p.pos });
        }
        if at == 0 {
            return Ok(Take::Empty);
        }
        self.clock += 1;
        if let Some(p) = self.points.last_mut()
            && p.pos == at
        {
            p.used = self.clock;
            return Ok(Take::Held);
        }
        let (slot, new, evicted) = if let Some(s) = self.free.pop() {
            (s, false, None)
        } else if self.made < self.cap {
            self.made += 1;
            (self.made - 1, true, None)
        } else {
            let prompt_end = self
                .points
                .iter()
                .rposition(|p| !p.reply)
                .filter(|&i| self.reply || self.points[i + 1..].iter().any(|p| p.reply));
            let turns = self.points.iter().skip(1).filter(|p| p.turn);
            let newest = turns.map(|p| p.pos).rev().take(self.turns_kept()).last();
            let (i, _) = self
                .points
                .iter()
                .enumerate()
                .min_by_key(|(i, p)| {
                    (
                        Some(*i) == prompt_end,
                        self.every > 0 && *i == 0,
                        anchor(p.pos, self.every) || p.turn && newest.is_some_and(|k| p.pos >= k),
                        !p.reply,
                        p.used,
                    )
                })
                .ok_or(CheckpointError::Budget {
                    budget: 0,
                    bytes: 0,
                })?;
            let p = self.points.remove(i);
            if let Err(k) = self.evicted.binary_search(&p.pos) {
                self.evicted.insert(k, p.pos);
            }
            self.stats.evicted += 1;
            (p.slot, false, Some(p.pos))
        };
        self.evicted.retain(|&e| e != at);
        self.points.push(Point {
            pos: at,
            slot,
            used: self.clock,
            reply: self.reply,
            turn: false,
        });
        self.stats.taken += 1;
        Ok(Take::Copy { slot, new, evicted })
    }

    /// The point at `at` given back, its slot free and its take uncounted:
    /// a take whose copy never finished. Every other point stays, and a
    /// point the take evicted stays evicted. Refused by name where no point
    /// stands.
    pub fn forget(&mut self, at: u32) -> Result<(), CheckpointError> {
        let i = self
            .points
            .iter()
            .position(|p| p.pos == at)
            .ok_or(CheckpointError::Unknown { at })?;
        let p = self.points.remove(i);
        self.free.push(p.slot);
        self.stats.taken = self.stats.taken.saturating_sub(1);
        Ok(())
    }

    /// Every point dropped and no cut waiting: the model is empty.
    pub fn clear(&mut self) {
        self.drop_past(0);
        self.evicted.clear();
        self.pending = None;
    }

    /// Drop every point past `n` (another branch's), their slots freed.
    fn drop_past(&mut self, n: u32) {
        let keep = self.points.partition_point(|p| p.pos <= n);
        for p in self.points.drain(keep..) {
            self.free.push(p.slot);
            self.stats.dropped += 1;
        }
        self.evicted.retain(|&e| e <= n);
    }
}

/// A pass a rule refuses, by name. `what` names the rule: `lanes` or
/// `history`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PassError {
    /// A pass of `rows` rows over `lanes` lanes: row `lanes` would write the
    /// lane row 0 wrote, and a pass runs at least one row.
    LaneRows { rows: usize, lanes: usize },
    /// The lane a pass reads, or a commit keeps, was never written: no state
    /// stands in it, not even the zero one.
    LaneUnwritten { lane: usize, want: u32 },
    /// The lane stands at another position than the one asked.
    LaneStale { lane: usize, stands: u32, want: u32 },
    /// A history pass of `rows` rows: it keeps 1 to `PASS_ROWS`.
    ReplayRows { rows: usize },
    /// A commit keeping no row: row 0 is always kept.
    NoRowKept { what: &'static str },
    /// A commit keeping more rows than the pass ran.
    KeptPastRows {
        what: &'static str,
        kept: usize,
        rows: usize,
    },
    /// A commit or a rewind with no pass begun.
    NoPass { what: &'static str },
    /// A pass begun while the last one waits for its commit.
    PassOpen {
        what: &'static str,
        from: u32,
        rows: usize,
    },
    /// A rewind to before the pass's first position: the history kept nothing
    /// older than the pass's start.
    RewindBefore { to: u32, from: u32 },
    /// A rewind past the pass's last row.
    RewindPast { to: u32, end: u32 },
}

impl fmt::Display for PassError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            PassError::LaneRows { rows, lanes } => write!(
                f,
                "lanes: a pass of {rows} rows over {lanes} lanes; a pass writes 1 to {lanes} \
                 rows, one lane each"
            ),
            PassError::LaneUnwritten { lane, want } => write!(
                f,
                "lanes: lane {lane} was never written, and position {want} is asked of it: an \
                 unwritten lane is not a zero state"
            ),
            PassError::LaneStale { lane, stands, want } => write!(
                f,
                "lanes: lane {lane} stands at position {stands}, and position {want} is asked \
                 of it"
            ),
            PassError::ReplayRows { rows } => write!(
                f,
                "history: a pass of {rows} rows; a pass keeps 1 to {PASS_ROWS}"
            ),
            PassError::NoRowKept { what } => {
                write!(f, "{what}: a commit of 0 rows; row 0 is always kept")
            }
            PassError::KeptPastRows { what, kept, rows } => {
                write!(f, "{what}: a commit of {kept} rows of a pass of {rows}")
            }
            PassError::NoPass { what } => write!(f, "{what}: a commit with no pass begun"),
            PassError::PassOpen { what, from, rows } => write!(
                f,
                "{what}: a pass begun while the pass of {rows} rows from {from} waits for its \
                 commit"
            ),
            PassError::RewindBefore { to, from } => write!(
                f,
                "history: a rewind to {to}, before the pass's start {from}: nothing older is kept"
            ),
            PassError::RewindPast { to, end } => {
                write!(f, "history: a rewind to {to}, past the pass's end {end}")
            }
        }
    }
}

impl std::error::Error for PassError {}

/// A pass begun and not yet committed: its first position and its rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Open {
    from: u32,
    rows: usize,
}

impl Open {
    /// Begin a pass of `rows` from `from` in `slot`, refused while one is open.
    fn begin(
        slot: &mut Option<Open>,
        what: &'static str,
        from: u32,
        rows: usize,
    ) -> Result<(), PassError> {
        if let Some(o) = *slot {
            return Err(PassError::PassOpen {
                what,
                from: o.from,
                rows: o.rows,
            });
        }
        *slot = Some(Open { from, rows });
        Ok(())
    }

    /// The open pass, checked to keep `kept` of its rows (1 to its rows); it
    /// stays open when refused.
    fn kept(slot: Option<Open>, what: &'static str, kept: usize) -> Result<Open, PassError> {
        let o = slot.ok_or(PassError::NoPass { what })?;
        if kept == 0 {
            return Err(PassError::NoRowKept { what });
        }
        if kept > o.rows {
            return Err(PassError::KeptPastRows {
                what,
                kept,
                rows: o.rows,
            });
        }
        Ok(o)
    }

    /// The position `rows` rows past the pass's start.
    fn at(self, rows: usize) -> u32 {
        self.from + u32::try_from(rows).expect("a pass's rows are at most PASS_ROWS")
    }
}

/// The lane ledger of a recurrent state kept in `L` lanes. A pass from
/// position `p` reads the current lane `c` and writes row `j`'s state, the
/// state standing at `p + j + 1`, into lane `(c + j) mod L`; a commit of `k`
/// rows makes lane `(c + k − 1) mod L` current. No state is copied: the
/// commit moves the lane word.
///
/// Each lane's stamp is the position its state stands at, or none for a
/// lane never written. A pass reads, and a commit keeps, only a lane whose
/// stamp is the position asked: a lane never written is refused by name,
/// never read as a zero state.
#[derive(Clone, Debug)]
pub struct Lanes {
    stamps: Vec<Option<u32>>,
    current: usize,
    open: Option<Open>,
}

impl Lanes {
    const WHAT: &'static str = "lanes";

    /// `lanes` lanes, none written; lane 0 current.
    #[must_use]
    pub fn new(lanes: NonZeroUsize) -> Lanes {
        Lanes {
            stamps: vec![None; lanes.get()],
            current: 0,
            open: None,
        }
    }

    /// The lane count.
    #[must_use]
    pub fn count(&self) -> usize {
        self.stamps.len()
    }

    /// The current lane: the lane word a pass reads.
    #[must_use]
    pub fn current(&self) -> usize {
        self.current
    }

    /// The position lane `lane`'s state stands at; `None` if never written.
    ///
    /// # Panics
    ///
    /// When `lane` is not one of the ledger's.
    #[must_use]
    pub fn stamp(&self, lane: usize) -> Option<u32> {
        *self
            .stamps
            .get(lane)
            .unwrap_or_else(|| panic!("lane {lane} of a ledger of {} lanes", self.count()))
    }

    /// The current lane now holds the state at `at`, written in place and
    /// not by a pass: the zero state at 0 once the caller has zeroed it, or
    /// a checkpoint copied back. Every other lane holds another branch's
    /// state and is unwritten from here. Refused while a pass is open.
    pub fn restored(&mut self, at: u32) -> Result<(), PassError> {
        self.idle()?;
        self.stamps.fill(None);
        self.stamps[self.current] = Some(at);
        Ok(())
    }

    /// A call that runs positions `from .. to` in place on the current lane,
    /// the prompt call's: refused unless the lane stands at `from`.
    pub fn ran(&mut self, from: u32, to: u32) -> Result<(), PassError> {
        self.idle()?;
        self.stands(self.current, from)?;
        self.stamps[self.current] = Some(to);
        Ok(())
    }

    /// Begin a pass of `rows` rows from `from`: refused unless the current
    /// lane stands at `from` and `rows` is 1 to the lane count. The lane
    /// word the pass reads is [`Lanes::current`]; row `j` writes lane
    /// [`Lanes::lane_of`]`(j)` and stands at `from + j + 1`.
    pub fn begin(&mut self, from: u32, rows: usize) -> Result<(), PassError> {
        if rows == 0 || rows > self.count() {
            return Err(PassError::LaneRows {
                rows,
                lanes: self.count(),
            });
        }
        self.idle()?;
        self.stands(self.current, from)?;
        let o = Open { from, rows };
        self.open = Some(o);
        for j in 0..rows {
            let lane = self.lane_of(j);
            self.stamps[lane] = Some(o.at(j + 1));
        }
        Ok(())
    }

    /// The lane row `j` of a pass from the current lane writes.
    #[must_use]
    pub fn lane_of(&self, j: usize) -> usize {
        (self.current + j) % self.count()
    }

    /// Keep the first `kept` rows of the open pass: lane `(c + kept − 1) mod
    /// L` becomes current, and is returned. Refused with no pass open, for 0
    /// rows or more than the pass ran, and when that lane does not stand at
    /// the pass's start plus `kept`.
    pub fn commit(&mut self, kept: usize) -> Result<usize, PassError> {
        let o = Open::kept(self.open, Self::WHAT, kept)?;
        let lane = self.lane_of(kept - 1);
        self.stands(lane, o.at(kept))?;
        self.open = None;
        self.current = lane;
        Ok(lane)
    }

    /// Refused while a pass waits for its commit.
    fn idle(&self) -> Result<(), PassError> {
        match self.open {
            Some(o) => Err(PassError::PassOpen {
                what: Self::WHAT,
                from: o.from,
                rows: o.rows,
            }),
            None => Ok(()),
        }
    }

    /// Refused unless lane `lane` stands at `want`.
    fn stands(&self, lane: usize, want: u32) -> Result<(), PassError> {
        match self.stamps[lane] {
            None => Err(PassError::LaneUnwritten { lane, want }),
            Some(stands) if stands != want => Err(PassError::LaneStale { lane, stands, want }),
            Some(_) => Ok(()),
        }
    }
}

/// The rewind of a host history of the last tokens (the PLE hash's), which
/// a pass moves one push a row. The history before the pass is kept with the
/// pass's rows; after a commit of `k` rows it is that history with rows `0 ..
/// k` pushed, standing at the pass's start plus `k` — what `k` steps would
/// have left. Nothing older than the pass's start is kept.
#[derive(Clone, Debug)]
pub struct Rewind<H> {
    open: Option<Open>,
    before: Option<H>,
    rows: [u32; PASS_ROWS],
}

impl<H> Default for Rewind<H> {
    fn default() -> Rewind<H> {
        Rewind {
            open: None,
            before: None,
            rows: [0; PASS_ROWS],
        }
    }
}

impl<H> Rewind<H> {
    const WHAT: &'static str = "history";

    /// No pass begun.
    #[must_use]
    pub fn new() -> Rewind<H> {
        Rewind::default()
    }

    /// Begin a pass of `rows` from position `from`, where `before` is the
    /// history standing. Refused unless `rows` holds 1 to `PASS_ROWS` ids.
    pub fn begin(&mut self, from: u32, before: H, rows: &[u32]) -> Result<(), PassError> {
        if rows.is_empty() || rows.len() > PASS_ROWS {
            return Err(PassError::ReplayRows { rows: rows.len() });
        }
        Open::begin(&mut self.open, Self::WHAT, from, rows.len())?;
        self.rows[..rows.len()].copy_from_slice(rows);
        self.before = Some(before);
        Ok(())
    }

    /// The history standing at `to`, the pass's start to its end: the one
    /// before the pass with the rows before `to` pushed by `push`, one call
    /// a row. Ends the pass. Refused with no pass begun and for a `to`
    /// outside the pass; the pass stays open then.
    pub fn rewind(&mut self, to: u32, mut push: impl FnMut(&mut H, u32)) -> Result<H, PassError> {
        let o = self.open.ok_or(PassError::NoPass { what: Self::WHAT })?;
        if to < o.from {
            return Err(PassError::RewindBefore { to, from: o.from });
        }
        let end = o.at(o.rows);
        if to > end {
            return Err(PassError::RewindPast { to, end });
        }
        let mut h = self
            .before
            .take()
            .expect("an open pass holds the history before it");
        self.open = None;
        for &id in &self.rows[..(to - o.from) as usize] {
            push(&mut h, id);
        }
        Ok(h)
    }
}

#[cfg(test)]
mod tests {
    use super::{Kept, Why};

    /// A restore says how far past its point the stores were written: the written end less the
    /// point where a checkpoint is copied back, none for every other cut (all held, empty, a miss,
    /// a rule, an overrun), and 0 rather than a wrap where the end is at the point. Mutants:
    /// `Why::Rule` or `Why::Missed` counted too; the point added to the end in place of taken
    /// from it; the subtraction unsaturated.
    #[test]
    fn a_restores_past_is_the_written_end_less_its_point() {
        let kept = |at, why| Kept {
            asked: 4_119,
            held: 4_120,
            at,
            why,
        };
        let restore = kept(1_636, Why::Checkpoint { lost: None });
        assert_eq!(restore.past(4_120), Some(2_484));
        assert_eq!(restore.past(1_636), Some(0));
        assert_eq!(restore.past(1_000), Some(0));
        for why in [
            Why::Current,
            Why::Empty,
            Why::Missed { lost: None },
            Why::Missed { lost: Some(900) },
            Why::Rule,
            Why::Overrun { point: 1_636 },
        ] {
            assert_eq!(kept(1_636, why).past(4_120), None, "{why:?}");
        }
    }

    /// The checkpoint budget's lever reads bytes, MiB and GiB, and refuses
    /// the rest and 0 (a named panic at [`super::host_budget`]). Mutant: a
    /// unit dropped (`1G` read as 1) or 0 taken.
    #[test]
    fn the_budget_lever_reads_bytes() {
        for (v, want) in [
            ("1G", Some(1u64 << 30)),
            ("512M", Some(512u64 << 20)),
            ("4096", Some(4096)),
            ("0", None),
            ("0G", None),
            ("", None),
            ("G", None),
            ("1.5G", None),
            ("-1G", None),
            ("1T", None),
            // The lever's grammar (`bloomery_levers::parse_bytes`, the registry's `Kind::Bytes`)
            // takes `_` separators between digits, which the start checked and this read refused.
            ("1_024M", Some(1u64 << 30)),
            ("4_096", Some(4096)),
            ("1_0G", Some(10u64 << 30)),
            ("_", None),
            ("_M", None),
            ("0_0", None),
        ] {
            assert_eq!(super::budget_bytes(v), want, "{v:?}");
        }
    }

    /// The lever's value is read at the start by name, not at the first price: `1_024M` is a
    /// figure, a 0 is refused naming the variable, and an unset lever reads as none. Mutants: the
    /// 0 taken, the variable's name dropped from the refusal.
    #[test]
    fn the_lever_is_read_at_the_start_by_name() {
        assert_eq!(super::budget_of_lever(None), Ok(None));
        assert_eq!(super::budget_of_lever(Some("1_024M")), Ok(Some(1 << 30)));
        for v in ["0", "0M", "", "G", "1.5G", "1T"] {
            let e = super::budget_of_lever(Some(v)).expect_err(v);
            assert!(e.starts_with("BLOOMERY_CKPT_BUDGET="), "{v:?}: {e}");
            assert!(e.contains("expected bytes above 0"), "{v:?}: {e}");
        }
    }

    /// A flag's budget is fixed once: the first figure stays, the same figure again is no
    /// error, another one is refused naming the figure in force, and 0 is refused. Mutants: the
    /// later figure replacing the first, the refusal dropped, 0 taken.
    #[test]
    fn the_budget_is_fixed_once() {
        let cell = std::sync::OnceLock::new();
        assert_eq!(
            super::fix(&cell, 0),
            Err("the checkpoint budget is bytes above 0".to_owned())
        );
        assert_eq!(cell.get(), None, "a refused 0 fixes nothing");
        assert_eq!(super::fix(&cell, 1 << 30), Ok(()));
        assert_eq!(super::fix(&cell, 1 << 30), Ok(()), "the same figure again");
        let e = super::fix(&cell, 2 << 30).unwrap_err();
        assert!(
            e.starts_with("the checkpoint budget is 1073741824 bytes already")
                && e.ends_with("2147483648 came too late"),
            "{e}"
        );
        assert_eq!(cell.get(), Some(&(1 << 30)), "the first figure stays");
    }

    use super::*;

    fn lanes(n: usize) -> Lanes {
        Lanes::new(NonZeroUsize::new(n).unwrap())
    }

    /// Four lanes, lane 2 current at position 10: lanes 0 and 1 hold the
    /// rejected rows of the pass that got there (8 and 9).
    fn lane_2_at_10() -> Lanes {
        let mut l = lanes(4);
        l.restored(0).unwrap();
        l.ran(0, 7).unwrap();
        l.begin(7, 3).unwrap();
        assert_eq!(l.commit(3), Ok(2));
        l
    }

    /// The lane table from lane 2 at position 10, every T of 1 to 4 and
    /// every k of 1 to T: the stamps the pass leaves (row j at 11 + j in lane
    /// (2 + j) mod 4, the other lanes as they were), the lane the commit
    /// keeps, and the next pass reading it at 10 + k.
    #[test]
    fn lane_table() {
        let n = None;
        // (T, k, stamps after the pass, lane kept)
        let table: [(usize, usize, [Option<u32>; 4], usize); 10] = [
            (1, 1, [Some(8), Some(9), Some(11), n], 2),
            (2, 1, [Some(8), Some(9), Some(11), Some(12)], 2),
            (2, 2, [Some(8), Some(9), Some(11), Some(12)], 3),
            (3, 1, [Some(13), Some(9), Some(11), Some(12)], 2),
            (3, 2, [Some(13), Some(9), Some(11), Some(12)], 3),
            (3, 3, [Some(13), Some(9), Some(11), Some(12)], 0),
            (4, 1, [Some(13), Some(14), Some(11), Some(12)], 2),
            (4, 2, [Some(13), Some(14), Some(11), Some(12)], 3),
            (4, 3, [Some(13), Some(14), Some(11), Some(12)], 0),
            (4, 4, [Some(13), Some(14), Some(11), Some(12)], 1),
        ];
        for (t, k, stamps, lane) in table {
            let mut l = lane_2_at_10();
            assert_eq!(l.current(), 2);
            l.begin(10, t).unwrap();
            let got: Vec<Option<u32>> = (0..4).map(|i| l.stamp(i)).collect();
            assert_eq!(got, stamps, "T {t}");
            assert_eq!(l.commit(k), Ok(lane), "T {t} k {k}");
            assert_eq!(l.current(), lane);
            assert_eq!(l.stamp(lane), Some(10 + k as u32));
            l.begin(10 + k as u32, 1).unwrap();
            assert_eq!(l.commit(1), Ok(lane), "a one-row pass stays on its lane");
        }
    }

    /// The lane count is the caller's: two lanes carry a two-row pass and
    /// refuse a third row; one lane is a state written in place.
    #[test]
    fn lane_count_is_a_parameter() {
        let mut l = lanes(2);
        l.restored(0).unwrap();
        l.begin(0, 2).unwrap();
        assert_eq!(l.commit(2), Ok(1));
        l.begin(2, 2).unwrap();
        assert_eq!(l.commit(1), Ok(1));
        assert_eq!(
            l.begin(3, 3),
            Err(PassError::LaneRows { rows: 3, lanes: 2 })
        );
        let mut one = lanes(1);
        one.restored(0).unwrap();
        for p in 0..5 {
            one.begin(p, 1).unwrap();
            assert_eq!(one.commit(1), Ok(0));
        }
        assert_eq!(one.stamp(0), Some(5));
    }

    /// Every lane refusal by name: a lane never written (a fresh ledger, and
    /// the lanes a restore drops), a lane at another position, a pass of no
    /// rows or of more than the lanes, a commit of none, of too many, or
    /// with no pass, and a pass, a restore or a call begun over an open pass.
    /// A refused commit leaves the pass open.
    #[test]
    fn lane_refusals() {
        let mut l = lanes(4);
        assert_eq!(
            l.begin(0, 1),
            Err(PassError::LaneUnwritten { lane: 0, want: 0 })
        );
        assert_eq!(
            l.ran(0, 5),
            Err(PassError::LaneUnwritten { lane: 0, want: 0 })
        );
        l.restored(0).unwrap();
        assert_eq!(
            l.begin(5, 1),
            Err(PassError::LaneStale {
                lane: 0,
                stands: 0,
                want: 5
            })
        );
        assert_eq!(
            l.begin(0, 0),
            Err(PassError::LaneRows { rows: 0, lanes: 4 })
        );
        assert_eq!(
            l.begin(0, 5),
            Err(PassError::LaneRows { rows: 5, lanes: 4 })
        );
        assert_eq!(l.commit(1), Err(PassError::NoPass { what: "lanes" }));
        l.begin(0, 3).unwrap();
        let open = PassError::PassOpen {
            what: "lanes",
            from: 0,
            rows: 3,
        };
        assert_eq!(l.begin(0, 1), Err(open.clone()));
        assert_eq!(l.restored(0), Err(open.clone()));
        assert_eq!(l.ran(0, 1), Err(open));
        assert_eq!(l.commit(0), Err(PassError::NoRowKept { what: "lanes" }));
        assert_eq!(
            l.commit(4),
            Err(PassError::KeptPastRows {
                what: "lanes",
                kept: 4,
                rows: 3
            })
        );
        assert_eq!(l.commit(2), Ok(1));
        // A restore drops the other branch's lanes: lane 2 held row 2.
        assert_eq!(l.stamp(2), Some(3));
        l.restored(2).unwrap();
        assert_eq!((l.stamp(1), l.stamp(2)), (Some(2), None));
        l.begin(2, 2).unwrap();
        assert_eq!(l.commit(2), Ok(2));
        assert_eq!(
            PassError::LaneUnwritten { lane: 3, want: 7 }.to_string(),
            "lanes: lane 3 was never written, and position 7 is asked of it: an unwritten lane \
             is not a zero state"
        );
    }

    /// The PLE hash's history as `engram::hash::History` keeps it: the last
    /// `n − 1` tokens, the sequence's start read as `eos`, and the next
    /// position; one push a token.
    #[derive(Clone, Debug, PartialEq)]
    struct Tail {
        prev: Vec<u32>,
        next: u64,
    }

    const EOS: u32 = 99;

    impl Tail {
        fn new(n_gram: usize) -> Tail {
            Tail {
                prev: vec![EOS; n_gram - 1],
                next: 0,
            }
        }

        fn push(&mut self, t: u32) {
            self.prev.rotate_left(1);
            let last = self.prev.len() - 1;
            self.prev[last] = t;
            self.next += 1;
        }

        fn of(n_gram: usize, ids: &[u32]) -> Tail {
            let mut h = Tail::new(n_gram);
            for &t in ids {
                h.push(t);
            }
            h
        }
    }

    /// After a pass of T rows from p and a commit of k, the history is the
    /// one k steps would have left — the sequence's tokens through row k − 1,
    /// standing at p + k — for T of 1 to a pass's rows, every k of 0 to T,
    /// from near the start (the eos fill) and from past it.
    #[test]
    fn rewind_is_the_steps() {
        let seq: Vec<u32> = (0..40).map(|i| (i * 7 + 3) % 23).collect();
        for n_gram in [2, 3, 4] {
            for p in [0usize, 1, 9] {
                for t in 1..=PASS_ROWS {
                    let rows = &seq[p..p + t];
                    for k in 0..=t {
                        let before = Tail::of(n_gram, &seq[..p]);
                        let mut r = Rewind::new();
                        r.begin(p as u32, before.clone(), rows).unwrap();
                        let got = r.rewind((p + k) as u32, Tail::push).unwrap();
                        let want = Tail::of(n_gram, &seq[..p + k]);
                        assert_eq!(got, want, "n {n_gram} p {p} T {t} k {k}");
                        assert_eq!(got.next, (p + k) as u64);
                    }
                }
            }
        }
    }

    /// Every rewind refusal by name: a pass of no rows or of more than a
    /// pass holds, a rewind with no pass, to before the pass's start (nothing
    /// older is kept) or past its end, and a pass begun over an open one. A
    /// refused rewind leaves the pass open.
    #[test]
    fn rewind_refusals() {
        let mut r: Rewind<Tail> = Rewind::new();
        let h = Tail::of(3, &[1, 2, 3, 4, 5]);
        assert_eq!(
            r.rewind(5, Tail::push),
            Err(PassError::NoPass { what: "history" })
        );
        assert_eq!(
            r.begin(5, h.clone(), &[]),
            Err(PassError::ReplayRows { rows: 0 })
        );
        let wide = [0u32; PASS_ROWS + 1];
        assert_eq!(
            r.begin(5, h.clone(), &wide),
            Err(PassError::ReplayRows {
                rows: PASS_ROWS + 1
            })
        );
        r.begin(5, h.clone(), &[6, 7, 8]).unwrap();
        assert_eq!(
            r.begin(5, h.clone(), &[6]),
            Err(PassError::PassOpen {
                what: "history",
                from: 5,
                rows: 3
            })
        );
        assert_eq!(
            r.rewind(4, Tail::push),
            Err(PassError::RewindBefore { to: 4, from: 5 })
        );
        assert_eq!(
            r.rewind(9, Tail::push),
            Err(PassError::RewindPast { to: 9, end: 8 })
        );
        assert_eq!(r.rewind(5, Tail::push), Ok(h));
    }

    /// A call's points are its start where the model holds a position, the start of its tail and its end,
    /// whatever its length; a call of one unit has none inside it, and neither has the last stretch past a
    /// multiple of the spacing where it is one. Where a walk of 8 units has its price, a stretch that
    /// passes a whole walk and its joined unit by no more than one ends that walk there, and its last unit
    /// is the tail. Mutants: the start of the call's last unit in place of its tail's, and a walk's price
    /// left out.
    #[test]
    fn a_call_marks_its_tail() {
        let by = |from, to, every, walk| with_tail(marks(from, to, every), from, (512, 32), walk);
        let of = |from, to, every| by(from, to, every, None);
        assert_eq!(of(0, 120, 0), [120]);
        assert_eq!(of(0, 512, 0), [512]);
        assert_eq!(of(0, 513, 0), [481, 513]);
        assert_eq!(of(0, 1_024, 0), [992, 1_024]);
        assert_eq!(of(0, 2_300, 0), [2_268, 2_300]);
        assert_eq!(of(100, 700, 0), [100, 668, 700]);
        assert_eq!(of(0, 17_000, 16_384), [16_384, 16_968, 17_000]);
        assert_eq!(of(0, 16_400, 16_384), [16_384, 16_400]);
        assert_eq!(of(7, 7, 0), []);
        for to in 513..6_000 {
            assert_eq!(of(0, to, 0), [to - 32, to]);
            let at = if (4_641..=5_120).contains(&to) {
                4_608
            } else {
                to - 32
            };
            assert_eq!(by(0, to, 0, Some(8)), [at, to]);
        }
        assert_eq!(by(0, 21_100, 16_384, Some(8)), [16_384, 20_992, 21_100]);
    }

    /// A tail is a point inside the walk where its call would have been one of its own and the unit more
    /// takes no walk more: not in a call of one unit, nor under the least, nor where the walk with its joined
    /// unit is full, by the ids or by a turn that cuts a unit in two; past the last mark alone. Mutants: the
    /// unit more left out of the count, the least held to the whole call, the turns' cuts left out, and the
    /// walks held against those of the call uncut.
    #[test]
    fn a_tail_goes_inside_a_walk_that_has_room() {
        let by = |from, to, every, turns: &[u32], least| {
            let marks = marks(from, to, every);
            tail_inside(&marks, from, turns, (512, 32), (least, 32))
        };
        let of = |from, to, every, least| by(from, to, every, &[], least);
        assert_eq!(of(0, 512, 0, 256), None);
        assert_eq!(of(0, 513, 0, 256), Some(481));
        assert_eq!(of(0, 1_349, 0, 256), Some(1_317));
        assert_eq!(of(0, 1_349, 0, 1_350), None);
        assert_eq!(of(100, 1_449, 0, 1_349), Some(1_417));
        assert_eq!(of(0, 16_384, 0, 256), Some(16_352));
        assert_eq!(of(0, 16_416, 0, 256), Some(16_384));
        // 33 units before the tail are one walk, 34 two.
        for to in [16_417, 16_896, 16_897, 17_000, 17_408] {
            assert_eq!(of(0, to, 0, 256), None, "{to}");
        }
        assert_eq!(of(0, 17_409, 0, 256), Some(17_377));
        assert_eq!(by(0, 16_385, 0, &[], 256), Some(16_353));
        assert_eq!(by(0, 16_385, 0, &[700], 256), None);
        assert_eq!(by(0, 1_349, 0, &[700], 256), Some(1_317));
        assert_eq!(of(0, 17_000, 16_384, 700), None);
        assert_eq!(of(0, 17_000, 16_384, 600), Some(16_968));
        assert_eq!(of(7, 7, 0, 1), None);
    }

    /// A family whose calls also mark their tail's start, and whose cuts by position leave a chat's later
    /// turn to start where no point stands, makes its ledger at the budget of a context two spacings
    /// longer: such a turn's points are a reply's, which leave first, and beside the first point and the
    /// first prompt's end its tail's start and its end then both stand, turn after turn, so a cut under
    /// the rings' reach returns to that start. With a slot less the turn's end displaces it.
    #[test]
    fn a_later_turns_tail_stands_in_a_ledger_two_spacings_longer() {
        const EVERY: u32 = 16_384;
        let kept = |positions: u32| {
            let cap = capacity(budget_for(positions, EVERY, 1).expect("a budget"), 1);
            let mut l = Ledger::new(cap.expect("a capacity"), EVERY).expect("a ledger");
            let mut kept = Vec::new();
            for (from, to) in [(0, 600), (700, 2_235), (2_300, 3_900)] {
                l.call(from);
                for at in with_tail(marks(from, to, EVERY), from, (512, 32), None) {
                    l.take(at).expect("a point");
                }
                let floors = Floors {
                    by_position: to,
                    restore: 0,
                };
                kept.push(l.keep_floored(to - 1, to + 50, floors).at);
            }
            kept
        };
        assert_eq!(kept(4_096 + 2 * EVERY), [568, 2_203, 3_868]);
        assert_eq!(kept(4_096 + EVERY), [568, 600, 600]);
    }

    /// The call's start (when the model holds any position), the multiples
    /// of the spacing strictly inside, and the end.
    #[test]
    fn marks_start_multiples_end() {
        assert_eq!(marks(0, 1500, 512), [512, 1024, 1500]);
        assert_eq!(marks(0, 512, 512), [512]);
        assert_eq!(marks(0, 64, 512), [64]);
        assert_eq!(marks(700, 1100, 512), [700, 1024, 1100]);
        assert_eq!(marks(1024, 1030, 512), [1024, 1030]);
        assert_eq!(marks(100, 900, 0), [100, 900]);
        assert!(marks(9, 9, 512).is_empty());
        assert!(marks(9, 3, 512).is_empty());
    }

    /// An anchor is the spacing times a power of two; no spacing, no anchor.
    #[test]
    fn anchors_are_the_spacing_times_a_power_of_two() {
        for p in [512, 1_024, 2_048, 4_096, 16_384] {
            assert!(anchor(p, 512), "{p}");
        }
        for p in [0, 256, 1_536, 2_560, 3_072, 2_049] {
            assert!(!anchor(p, 512), "{p}");
        }
        assert!(anchor(4_096, 4_096) && anchor(8_192, 4_096) && anchor(16_384, 4_096));
        assert!(!anchor(2_048, 4_096) && !anchor(12_288, 4_096));
        assert!(!anchor(512, 0) && !anchor(0, 0));
    }

    /// (a) A save of 2,200 positions over the marks of its prompt call carries
    /// the anchors below it; the last point below it is the anchor at 2,048
    /// already. One position more and the prompt's end is the last point.
    #[test]
    fn a_save_carries_the_anchors_below_it_and_the_last_point() {
        let held = marks(0, 2_200, 512);
        assert_eq!(held, [512, 1_024, 1_536, 2_048, 2_200]);
        assert_eq!(save_points(&held, 2_200, 512), [512, 1_024, 2_048]);
        assert_eq!(save_points(&held, 2_201, 512), [512, 1_024, 2_048, 2_200]);
        assert_eq!(save_points(&held, 2_048, 512), [512, 1_024, 1_536]);
        assert_eq!(save_points(&held, 512, 512), Vec::<u32>::new());
        assert_eq!(save_points(&[], 2_200, 512), Vec::<u32>::new());
        // The ubatch spacing of the Qwen3.8 seat: a short prompt has the end
        // alone, a long one the doubling multiples of 4,096.
        assert_eq!(save_points(&[2_200], 2_201, 4_096), [2_200]);
        let long = marks(0, 20_000, 4_096);
        assert_eq!(
            save_points(&long, 20_001, 4_096),
            [4_096, 8_192, 16_384, 20_000]
        );
    }

    /// (b) A save of 32,000 positions: the six anchors and the last mark, at
    /// most log2(pos / every) + 2 points.
    #[test]
    fn a_long_save_carries_log_many_points() {
        let held = marks(0, 32_000, 512);
        let got = save_points(&held, 32_000, 512);
        assert_eq!(got, [512, 1_024, 2_048, 4_096, 8_192, 16_384, 31_744]);
        for pos in [600u32, 2_200, 8_000, 32_000, 1 << 20] {
            let held = marks(0, pos, 512);
            let n = save_points(&held, pos, 512).len();
            assert!(n <= (pos / 512).ilog2() as usize + 2, "pos {pos}: {n}");
        }
    }

    /// (c) A ledger that lacks an anchor carries the others: the point is
    /// skipped, never made up.
    #[test]
    fn a_save_skips_a_point_the_ledger_lacks() {
        let held = [512, 1_536, 2_048, 2_200];
        assert_eq!(save_points(&held, 2_200, 512), [512, 2_048]);
        assert_eq!(save_points(&[1_536, 2_200], 2_200, 512), [1_536]);
    }

    /// (d) A prompt of 32,000 positions through a ledger of 23 slots
    /// (`HOST_BUDGET` over 179,372,032 bytes): the later marks give their
    /// slots up and every anchor stays, so the save carries the same points
    /// as one with room for them all. The ledger made of exactly the anchors
    /// and the end gives an anchor up only when every point is one.
    #[test]
    fn a_full_ledger_gives_up_later_marks_before_an_anchor() {
        let mut l = Ledger::new(23, 512).unwrap();
        for at in marks(0, 32_000, 512) {
            copy(l.take(at).unwrap());
        }
        let held = l.positions();
        assert_eq!(held.len(), 23);
        for a in [512, 1_024, 2_048, 4_096, 8_192, 16_384] {
            assert!(held.contains(&a), "{a} in {held:?}");
        }
        assert_eq!(held[held.len() - 2..], [31_744, 32_000]);
        assert_eq!(
            save_points(&held, 32_000, 512),
            [512, 1_024, 2_048, 4_096, 8_192, 16_384, 31_744]
        );
        assert_eq!(l.stats().evicted, 63 - 23);

        // PIN(2026-10-23): a full ledger preserves its first prefix before later anchors.
        let mut only = Ledger::new(2, 512).unwrap();
        for at in [512, 1_024] {
            copy(only.take(at).unwrap());
        }
        assert_eq!(
            only.take(1_536),
            Ok(Take::Copy {
                slot: 1,
                new: false,
                evicted: Some(1_024)
            }),
            "the first anchor stays"
        );
        assert_eq!(
            only.take(2_048),
            Ok(Take::Copy {
                slot: 1,
                new: false,
                evicted: Some(1_536)
            }),
            "a later non-anchor goes before the first anchor"
        );
    }

    #[test]
    fn saved_point_bound_counts_anchors_and_the_budget() {
        let price = Price {
            point_bytes: 148_065_344,
            every: 4096,
        };
        assert_eq!(price.saved_points(1), 0);
        assert_eq!(price.saved_points(16_384), 4);
        assert_eq!(save_points(&marks(0, 16_384, 4096), 16_384, 4096).len(), 3);
        assert_eq!(price.saved_points(262_144), 8);
        assert_eq!(
            Price {
                point_bytes: HOST_BUDGET / 2,
                ..price
            }
            .saved_points(262_144),
            2
        );
        assert_eq!(
            Price {
                point_bytes: 0,
                ..price
            }
            .saved_points(262_144),
            0
        );
        for every in [0, 1, 2, 4] {
            let price = Price {
                point_bytes: HOST_BUDGET / 4,
                every,
            };
            for pos in 1..=12 {
                for bits in 0u32..(1 << (pos - 1)) {
                    let held: Vec<u32> = (1..pos).filter(|p| bits & (1 << (p - 1)) != 0).collect();
                    let slots = (u64::from(pos - 1)
                        .checked_div(u64::from(every))
                        .unwrap_or(0)
                        + 2)
                    .min(4);
                    if held.len() as u64 <= slots {
                        assert!(
                            save_points(&held, pos, every).len() as u64
                                <= price.saved_points(u64::from(pos))
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn capacity_by_budget() {
        assert_eq!(capacity(HOST_BUDGET, 179_372_032), Ok(23));
        assert_eq!(capacity(HOST_BUDGET, 73_728_000), Ok(58));
        assert!(matches!(
            capacity(100, 101),
            Err(CheckpointError::Budget { .. })
        ));
        assert!(matches!(
            capacity(100, 0),
            Err(CheckpointError::Budget { .. })
        ));
        assert!(Ledger::new(0, 0).is_err());
    }

    /// Two prompt calls that share a short context keep the first call's end:
    /// the point a resumed prefix of the first call comes back to stands
    /// after the second call took its own end.
    #[test]
    fn a_second_call_keeps_the_first_calls_end() {
        let price = Price {
            point_bytes: 1 << 20,
            every: 4_096,
        };
        for ctx in [64u64, 4_096, 10_240] {
            let budget = price.budget(ctx).expect("a budget");
            let mut l = Ledger::new(
                capacity(budget, price.point_bytes).expect("a capacity"),
                price.every,
            )
            .expect("a ledger");
            let (first, end) = (
                u32::try_from(ctx / 2).expect("a position"),
                u32::try_from(ctx).expect("a position"),
            );
            for at in marks(0, first, price.every)
                .into_iter()
                .chain(marks(first, end, price.every))
            {
                l.take(at).expect("a point");
                l.applied();
            }
            assert!(
                l.positions().contains(&first),
                "ctx {ctx}: {:?}",
                l.positions()
            );
            assert!(
                l.positions().contains(&end),
                "ctx {ctx}: {:?}",
                l.positions()
            );
        }
    }

    /// A sequence's budget at a context is the points one prompt call over
    /// the whole of it takes and the previous call's end, `HOST_BUDGET`'s fit
    /// the ceiling: a point is 179,372,032 bytes (34 recurrent layers), so a
    /// context of 4,096 holds the marks 512 to 3,584, its end and one more (9
    /// points), the cap of 23 binds from 10,753 positions, and the ledger made
    /// of the budget has that capacity.
    #[test]
    fn budget_follows_the_points_a_whole_prompt_takes() {
        const POINT: u64 = 179_372_032;
        for (ctx, points) in [
            (1, 2),
            (512, 2),
            (513, 3),
            (4_096, 9),
            (10_752, 22),
            (10_753, 23),
            (16_384, 23),
        ] {
            let budget = budget_for(ctx, 512, POINT).expect("a budget");
            assert_eq!(budget, points * POINT, "ctx {ctx}");
            assert_eq!(capacity(budget, POINT), Ok(points as usize), "ctx {ctx}");
        }
        assert_eq!(budget_for(4_096, 512, POINT), Ok(1_614_348_288));
        assert_eq!(budget_for(16_384, 512, POINT), Ok(4_125_556_736));
        assert_eq!(
            budget_for(2_048, 0, POINT),
            Ok(2 * POINT),
            "no inner marks: the end and the previous call's"
        );
        assert_eq!(budget_for(100_000, 512, 73_728_000), Ok(58 * 73_728_000));
    }

    /// A deeper context never reserves less, and none passes what the host
    /// budget fits: the budget at the deepest context a plan's search can
    /// probe bounds the budget of every context the load is granted.
    #[test]
    fn budget_never_falls_with_the_context() {
        const POINT: u64 = 179_372_032;
        let cap = capacity(HOST_BUDGET, POINT).expect("a capacity") as u64 * POINT;
        let mut last = 0;
        for ctx in 1..=20_000 {
            let budget = budget_for(ctx, 512, POINT).expect("a budget");
            assert!(budget >= last, "ctx {ctx}: {budget} B under {last} B");
            assert!(budget <= cap, "ctx {ctx}: {budget} B over {cap} B");
            last = budget;
        }
    }

    /// A context of no positions and a checkpoint that copies nothing or
    /// outgrows the host budget are refused by name.
    #[test]
    fn budget_refuses_by_name() {
        for (ctx, bytes) in [(0, 179_372_032), (4_096, 0), (4_096, HOST_BUDGET + 1)] {
            assert!(
                matches!(
                    budget_for(ctx, 512, bytes),
                    Err(CheckpointError::Budget { .. })
                ),
                "ctx {ctx} bytes {bytes}"
            );
        }
    }

    /// A Qwen3.6 point (30 delta layers of 32 value heads: the state's
    /// 2,097,152 B and the conv ring's 360,448 B each) and a Qwen3.8 point
    /// (36 delta layers of 48 value heads with their chunk carry, and the PLE
    /// ring), both spaced at the 4,096-token default ubatch: a slot of 2,048
    /// positions holds the one point its whole prompt takes, of 10,240 the
    /// three (4,096, 8,192 and the end), and the host budget's fit caps them
    /// at 58 and 28.
    #[test]
    fn a_slots_budget_counts_the_points_of_its_prompt() {
        const Q35: Price = Price {
            point_bytes: 30 * (2_097_152 + 360_448),
            every: 4_096,
        };
        const Q38: Price = Price {
            point_bytes: 36 * (3_145_728 + 450_560 + 530_448) + 696_320,
            every: 4_096,
        };
        assert_eq!(Q35.point_bytes, 73_728_000);
        assert_eq!(Q38.point_bytes, 149_258_816);
        for (price, points) in [(Q35, [2, 2, 3, 4, 58]), (Q38, [2, 2, 3, 4, 28])] {
            for (ctx, want) in [2_048, 4_096, 4_097, 10_240, 1 << 20]
                .into_iter()
                .zip(points)
            {
                let budget = price.budget(ctx).expect("a budget");
                assert_eq!(budget, want * price.point_bytes, "ctx {ctx}");
                assert_eq!(
                    capacity(budget, price.point_bytes),
                    Ok(want as usize),
                    "ctx {ctx}"
                );
            }
        }
        assert_eq!(pinned(2, Q35.budget(2_048).expect("a budget")), 294_912_000);
        assert_eq!(
            pinned(2, Q38.budget(10_240).expect("a budget")),
            1_194_070_528
        );
    }

    #[test]
    fn message_boundaries_keep_the_first_prefix_with_two_slots() {
        let price = Price {
            point_bytes: 73_728_000,
            every: 4_096,
        };
        let budget = price.budget(4_096).expect("a budget");
        let mut ledger = Ledger::new(
            capacity(budget, price.point_bytes).expect("two slots"),
            price.every,
        )
        .expect("a ledger");
        for at in [1_024, 2_048, 2_999] {
            ledger.take(at).expect("a message boundary");
        }
        assert_eq!(ledger.keep(1_024, 2_999).at, 1_024);
        assert_eq!(
            save_points(&ledger.positions(), 2_999, price.every),
            [1_024]
        );
        assert_eq!(
            save_points(&[1_024, 2_048, 2_999], 3_000, price.every),
            [1_024, 2_999]
        );
    }

    /// A deeper context never reserves less for either example price, and a
    /// reserve of slots, each at its share, follows: the plan's search at one
    /// probe bounds what every shallower load pins.
    #[test]
    fn a_priced_reserve_never_falls_with_the_context() {
        for point_bytes in [73_728_000, 148_065_344] {
            let price = Price {
                point_bytes,
                every: 4_096,
            };
            let mut last = 0;
            for ctx in 1..=140_000u64 {
                let reserve = pinned(2, price.budget(ctx).expect("a budget"));
                assert!(reserve >= last, "{point_bytes} B ctx {ctx}");
                last = reserve;
            }
        }
    }

    /// A budget at a context past the u32 positions and a slot count past u64
    /// are named, not wrapped.
    #[test]
    fn a_price_refuses_a_context_past_the_positions() {
        let price = Price {
            point_bytes: 1 << 20,
            every: 512,
        };
        let past = u64::from(u32::MAX) + 1;
        assert_eq!(
            price.budget(past),
            Err(CheckpointError::Context { ctx: past })
        );
        assert!(price.budget(u64::from(u32::MAX)).is_ok());
        assert_eq!(pinned(0, 7), 0);
        assert_eq!(pinned(3, 7), 21);
        assert_eq!(pinned(usize::MAX, 7), u64::MAX);
    }

    /// A ledger is held to the budget it was made for: a capacity of the
    /// budget's own points passes, any other is refused by name with the slots,
    /// their bytes and the budget.
    #[test]
    fn a_ledger_of_another_budget_is_refused_by_name() {
        const POINT: u64 = 73_728_000;
        let price = Price {
            point_bytes: POINT,
            every: 4_096,
        };
        for ctx in [1, 2_048, 4_097, 10_240, 1 << 20] {
            let budget = price.budget(ctx).expect("a budget");
            let slots = capacity(budget, POINT).expect("a capacity");
            assert_eq!(check_ledger(budget, slots, POINT), Ok(()), "ctx {ctx}");
            let wrong = check_ledger(budget, slots + 1, POINT);
            assert_eq!(
                wrong,
                Err(CheckpointError::Held {
                    capacity: slots + 1,
                    bytes: POINT,
                    budget,
                }),
                "ctx {ctx}"
            );
        }
        let e = check_ledger(2 * POINT + 1, 2, POINT).expect_err("a budget off a slot");
        assert_eq!(
            e.to_string(),
            "the checkpoints hold 2 slots of 73728000 bytes; the budget is 147456001 bytes"
        );
        assert!(check_ledger(u64::MAX, usize::MAX, 2).is_err());
    }

    fn copy(t: Take) -> usize {
        match t {
            Take::Copy { slot, .. } => slot,
            other => panic!("a copy expected, got {other:?}"),
        }
    }

    /// The keep rule: all at or past the held position, 0 empty, else the
    /// nearest checkpoint at or below, else nothing — each with its code.
    #[test]
    fn keep_is_the_nearest_checkpoint_below() {
        let mut l = Ledger::new(4, 0).unwrap();
        copy(l.take(512).unwrap());
        copy(l.take(640).unwrap());
        let k = |n| l.keep(n, 700);
        assert_eq!((k(700).at, k(700).why), (700, Why::Current));
        assert_eq!((k(900).at, k(900).why), (700, Why::Current));
        assert_eq!((k(0).at, k(0).why), (0, Why::Empty));
        assert_eq!(k(600).at, 512);
        assert_eq!(k(640).at, 640);
        assert_eq!(k(699).at, 640);
        assert_eq!(k(600).why, Why::Checkpoint { lost: None });
        assert_eq!((k(511).at, k(511).why), (0, Why::Missed { lost: None }));
        assert_eq!(k(511).why.code(), "no-checkpoint");
        assert_eq!(
            k(600).to_string(),
            "checkpoint: the recurrent state copied back at 512 for 600 of 700 held"
        );
        assert_eq!(
            k(511).to_string(),
            "no-checkpoint: the recurrent state stands at 700 and no checkpoint lies at or below \
             511"
        );
    }

    /// A body that takes positions back by position and from checkpoints keeps `n` from its
    /// position floor up, else the nearest checkpoint at or above its restore floor, and a
    /// checkpoint below that floor keeps nothing and names why. Inkling 2's shape on a
    /// coding job: points at the prefix mark 1,817 and the call's end 1,977, the conv ring taking back
    /// 8 positions of 2,071 written (floor 2,063), its window rings 513 (restore floor 1,558);
    /// after a long reply (2,400 written) the restore floor is 1,887 and the mark is overrun.
    /// Mutants: the restore floor not applied (the 2,400 row keeps 1,817), or the position floor
    /// not applied (2,065 keeps the point at 1,977).
    #[test]
    fn a_floored_keep_grants_a_position_or_a_checkpoint_the_window_rings_still_serve() {
        let mut l = Ledger::new(2, 0).unwrap();
        copy(l.take(1_817).unwrap());
        copy(l.take(1_977).unwrap());
        let near = Floors {
            by_position: 2_063,
            restore: 1_558,
        };
        let k = |n, held, floors| l.keep_floored(n, held, floors);
        assert_eq!(
            (k(2_071, 2_071, near).at, k(2_071, 2_071, near).why),
            (2_071, Why::Current)
        );
        assert_eq!(
            (k(2_065, 2_071, near).at, k(2_065, 2_071, near).why),
            (2_065, Why::Rule)
        );
        assert_eq!(
            (k(2_063, 2_071, near).at, k(2_063, 2_071, near).why),
            (2_063, Why::Rule)
        );
        assert_eq!(k(2_062, 2_071, near).at, 1_977);
        assert_eq!(k(1_900, 2_071, near).at, 1_817);
        assert_eq!(k(1_900, 2_071, near).why, Why::Checkpoint { lost: None });
        assert_eq!(
            (k(1_700, 2_071, near).at, k(1_700, 2_071, near).why),
            (0, Why::Missed { lost: None })
        );
        assert_eq!(
            (k(0, 2_071, near).at, k(0, 2_071, near).why),
            (0, Why::Empty)
        );
        let far = Floors {
            by_position: 2_392,
            restore: 1_887,
        };
        let over = k(1_900, 2_400, far);
        assert_eq!((over.at, over.why), (0, Why::Overrun { point: 1_817 }));
        assert_eq!(over.why.code(), "overrun");
        assert_eq!(
            over.to_string(),
            "overrun: the checkpoint at 1817 (at or below 1900) cannot be restored: the window \
             rings were written on past the keys it reads; the state stands at 2400"
        );
        assert_eq!(k(2_000, 2_400, far).at, 1_977);
        assert_eq!(k(2_395, 2_400, far).at, 2_395);
    }

    /// A cut by position drops the points past it as another branch's and leaves the ones at or
    /// below, so the take that follows is not refused as behind a point; it plans no copy and
    /// leaves a restore already waiting. Past the held position it is refused by name. Mutant: no
    /// point dropped, and the take at 1,990 is refused.
    #[test]
    fn a_cut_by_position_drops_the_points_past_it() {
        let mut l = Ledger::new(3, 0).unwrap();
        copy(l.take(1_817).unwrap());
        copy(l.take(1_977).unwrap());
        l.by_position(1_990, 2_000).unwrap();
        assert_eq!(l.positions(), [1_817, 1_977]);
        l.by_position(1_970, 2_000).unwrap();
        assert_eq!(l.positions(), [1_817]);
        assert_eq!(l.pending(), None);
        assert!(
            matches!(l.take(1_990), Ok(Take::Copy { .. })),
            "{:?}",
            l.positions()
        );
        assert_eq!(l.stats().dropped, 1);
        assert_eq!(
            l.by_position(2_001, 2_000),
            Err(CheckpointError::Past {
                n: 2_001,
                held: 2_000
            })
        );
        let mut w = Ledger::new(3, 0).unwrap();
        copy(w.take(100).unwrap());
        copy(w.take(200).unwrap());
        assert_eq!(w.cut(100, 200), Ok(Cut::Restore { slot: 0, at: 100 }));
        w.by_position(100, 100).unwrap();
        assert_eq!(w.pending(), Some(Cut::Restore { slot: 0, at: 100 }));
    }

    /// A take where one stands copies nothing; at 0 nothing; slots are made
    /// up to the capacity, then the least recently used point gives its up
    /// and stays listed, so the miss it causes reads as an eviction.
    #[test]
    fn take_fills_then_evicts_the_least_recent() {
        let mut l = Ledger::new(2, 0).unwrap();
        assert_eq!(l.take(0), Ok(Take::Empty));
        assert_eq!(
            l.take(100),
            Ok(Take::Copy {
                slot: 0,
                new: true,
                evicted: None
            })
        );
        assert_eq!(l.take(100), Ok(Take::Held));
        assert_eq!(
            l.take(200),
            Ok(Take::Copy {
                slot: 1,
                new: true,
                evicted: None
            })
        );
        // 100's last use is before 200's: 100 goes.
        assert_eq!(
            l.take(300),
            Ok(Take::Copy {
                slot: 0,
                new: false,
                evicted: Some(100)
            })
        );
        assert_eq!(l.positions(), [200, 300]);
        let k = l.keep(150, 300);
        assert_eq!((k.at, k.why), (0, Why::Missed { lost: Some(100) }));
        assert_eq!(k.why.code(), "evicted");
        assert_eq!(
            l.keep(250, 300).why,
            Why::Checkpoint { lost: None },
            "the eviction at 100 lies below the point that serves 250"
        );
        assert_eq!(l.stats().evicted, 1);
        assert_eq!(l.stats().taken, 3);
    }

    /// A prompt call takes the marks of its span, as a body does.
    fn call_takes(l: &mut Ledger, from: u32, to: u32, every: u32) {
        l.call(from);
        for at in marks(from, to, every) {
            l.take(at).expect("a point");
            l.applied();
        }
    }

    /// The prompt's end survives the reply's own prompt calls: a prompt call
    /// from 0 to 5297, a reply of steps between five short prompt calls (the
    /// ids a forced tool call feeds), then a request sharing 5302 positions
    /// keeps the point at 5297, with the two slots a spacing of 0 grants.
    #[test]
    fn the_prompt_end_survives_the_replys_prompt_calls() {
        let mut l = Ledger::new(2, 0).expect("a ledger");
        call_takes(&mut l, 0, 5_297, 0);
        let mut held = 5_297;
        for run in [4, 3, 7, 2, 5] {
            let from = held + 3;
            call_takes(&mut l, from, from + run, 0);
            held = from + run + 2;
        }
        let k = l.keep(5_302, held);
        assert!(
            k.at == 5_297 && matches!(k.why, Why::Checkpoint { .. }),
            "{k}"
        );
    }

    /// A call that begins at the point the last call ended continues it, of
    /// that point's kind: a reply's call cut in two takes points of a reply
    /// both times, and the prompt's end stays.
    #[test]
    fn a_call_continues_the_kind_of_the_point_it_begins_at() {
        let mut l = Ledger::new(2, 0).expect("a ledger");
        call_takes(&mut l, 0, 100, 0);
        call_takes(&mut l, 110, 120, 0);
        call_takes(&mut l, 120, 130, 0);
        call_takes(&mut l, 140, 150, 0);
        assert!(l.positions().contains(&100), "{:?}", l.positions());
    }

    /// A cut that restores a point makes it a request's: the prompt call that
    /// continues from it ends in a point that a reply's calls leave standing.
    #[test]
    fn a_restored_point_continues_as_a_requests() {
        let mut l = Ledger::new(3, 0).expect("a ledger");
        call_takes(&mut l, 0, 100, 0);
        call_takes(&mut l, 110, 120, 0);
        l.cut(110, 120).expect("a restore");
        l.applied();
        call_takes(&mut l, 110, 200, 0);
        call_takes(&mut l, 210, 220, 0);
        call_takes(&mut l, 230, 240, 0);
        assert!(l.positions().contains(&200), "{:?}", l.positions());
    }

    /// A coding agent's requests on a ledger of `cap` slots, `user_turns` of `calls` tool calls each, the
    /// shape of `tools/ref/turns-serve.py`'s long session: the most ids a request that parts from the
    /// slot reads again, for a new conversation under the same system prompt and tools, the last user
    /// message edited, and a request that drops what the turn before said. `kept` is whether a client
    /// hands the reasoning back; `turns`, whether the body takes a point where a user's turn starts.
    fn agent_rereads(
        cap: usize,
        (user_turns, calls): (u32, u32),
        kept: bool,
        turns: bool,
    ) -> [u32; 3] {
        const EVERY: u32 = 65_536;
        const UNIT: u32 = 512;
        const TAIL: u32 = 32;
        let (system, user, reply, tool, header) = (16_000, 300, 600, 2_500, 6);
        let mut l = Ledger::new(cap, EVERY).expect("a ledger");
        let (mut end, mut held, mut shared) = (system, 0, 0);
        let (mut starts, mut prompt_ends) = (Vec::new(), Vec::new());
        let mut worst = [0; 3];
        for call in 0..user_turns * (calls + 1) {
            let opens = call % (calls + 1) == 0;
            if opens {
                starts.push(end);
            }
            end += if opens { user } else { tool };
            let to = end + header - 1;
            let from = l.keep(if kept { held } else { shared }, held).at;
            l.cut(from, held).expect("a cut to what it keeps");
            l.applied();
            l.call(from);
            let mut at = with_tail(marks(from, to, EVERY), from, (UNIT, TAIL), Some(32));
            let mut begun = Vec::new();
            if turns {
                begun = turn_marks(&starts, (from, to), (UNIT, TAIL));
                at.extend(&begun);
                if from > 0 && opens_turn(&starts, from, UNIT) {
                    begun.push(from);
                }
            }
            at.sort_unstable();
            at.dedup();
            for p in at {
                l.take(p).expect("a take in order");
                if begun.contains(&p) {
                    l.turn(p).expect("a point stands");
                }
            }
            (held, shared) = (to, to);
            if opens {
                prompt_ends.push(to);
            }
            let last = *starts.last().expect("a user turn");
            let before = prompt_ends.iter().rev().nth(1).filter(|_| opens);
            for (w, n) in worst
                .iter_mut()
                .zip([Some(system), Some(last), before.copied()])
            {
                *w = n.map_or(*w, |n| (n - l.keep(n, held).at).max(*w));
            }
            held = to + 1 + reply;
            end += header + reply;
        }
        worst
    }

    /// Over an agent's tool calls a turn's start stays: a new conversation and an edited last message
    /// read nothing again, and one that drops the turn before reads that turn's message alone. Mutant:
    /// a turn's start that leaves in the order of any other mark ([`Ledger::turn`] that marks nothing),
    /// which the call without turns shows: tens of thousands of ids.
    #[test]
    fn a_turns_start_outlives_the_turns_tool_calls() {
        for kept in [true, false] {
            for shape in [(4, 12), (6, 20), (12, 2), (3, 40)] {
                for cap in [7, 10] {
                    let [new, edited, older] = agent_rereads(cap, shape, kept, true);
                    assert_eq!([new, edited], [0, 0], "{shape:?} kept={kept} cap={cap}");
                    // Seven slots have no room for two turns' starts beside the anchors of a long one.
                    assert!(cap == 7 || older <= 305, "{shape:?} kept={kept}: {older}");
                }
            }
            let [new, edited, older] = agent_rereads(10, (4, 12), kept, false);
            assert_eq!(new, 16_000);
            assert!(edited > 30_000 && older > 20_000, "{edited} {older}");
        }
    }

    /// The starts a call takes points at: the last, those a unit apart before it, none where the call
    /// starts or in its tail.
    #[test]
    fn a_calls_turn_marks_keep_the_last_and_a_unit_between() {
        let at = |starts: &[u32], from, to| turn_marks(starts, (from, to), (512, 32));
        assert_eq!(at(&[16_000], 0, 16_305), [16_000]);
        assert_eq!(at(&[9_000, 9_100, 9_700], 0, 10_000), [9_100, 9_700]);
        assert_eq!(at(&[600, 9_000], 200, 9_020), Vec::<u32>::new());
        assert_eq!(at(&[600, 9_000], 80, 9_032), [600, 9_000]);
        assert_eq!(at(&[], 0, 9_000), Vec::<u32>::new());
        assert!(opens_turn(&[16_001], 16_000, 512) && !opens_turn(&[16_512], 16_000, 512));
        assert!(!opens_turn(&[15_999], 16_000, 512));
    }

    /// A ledger of few slots keeps no turn's start past its own points, and a turn where no point stands
    /// is refused by name.
    #[test]
    fn a_turn_needs_a_point_and_room() {
        let mut l = Ledger::new(4, 64).expect("a ledger");
        assert_eq!(l.turn(5), Err(CheckpointError::Unknown { at: 5 }));
        for p in [3, 5, 7, 9] {
            l.take(p).expect("a take");
        }
        l.turn(5).expect("a point stands");
        l.take(11).expect("a take");
        assert_eq!(l.turns_kept(), 0);
        assert_eq!(Ledger::new(5, 64).expect("a ledger").turns_kept(), 1);
        assert_eq!(Ledger::new(10, 64).expect("a ledger").turns_kept(), 4);
    }

    /// A save carries the newest turn's start beside the first point, the anchors and the last, whatever the
    /// turn's calls took after it, and a put-back finds which one it was. A ledger never told of a turn
    /// carries what it always has. Mutant: a save of [`save_points`]' alone.
    #[test]
    fn a_save_carries_the_newest_turns_start() {
        let mut l = Ledger::new(10, 100).unwrap();
        for (at, turn) in [
            (20, true),
            (60, false),
            (100, false),
            (150, true),
            (170, false),
            (180, false),
        ] {
            copy(l.take(at).unwrap());
            if turn {
                l.turn(at).unwrap();
            }
        }
        assert_eq!(l.save_points(190), [20, 100, 150, 180]);
        assert_eq!(l.save_points(180), [20, 100, 150, 170]);
        assert_eq!(
            l.save_points(150),
            [20, 100],
            "below the newest turn, the one before"
        );
        assert_eq!(carried_turn(&[20, 100, 150, 180], 100), Some(150));
        for none in [&[][..], &[20], &[20, 180], &[20, 100, 180]] {
            assert_eq!(carried_turn(none, 100), None, "{none:?}");
        }
        let mut plain = Ledger::new(10, 100).unwrap();
        for at in [20, 60, 100, 150] {
            copy(plain.take(at).unwrap());
        }
        assert_eq!(
            plain.save_points(190),
            save_points(&[20, 60, 100, 150], 190, 100)
        );
    }

    /// A cut frees the slots of the points it drops, and a take fills a
    /// freed slot before it makes a new one.
    #[test]
    fn dropped_slots_are_reused() {
        let mut l = Ledger::new(3, 0).unwrap();
        copy(l.take(100).unwrap());
        copy(l.take(200).unwrap());
        assert_eq!(l.cut(100, 250), Ok(Cut::Restore { slot: 0, at: 100 }));
        l.applied();
        assert_eq!(
            l.take(180),
            Ok(Take::Copy {
                slot: 1,
                new: false,
                evicted: None
            })
        );
        assert_eq!(
            l.take(190),
            Ok(Take::Copy {
                slot: 2,
                new: true,
                evicted: None
            })
        );
    }

    /// A cut drops every point past it — another branch's — and a later
    /// keep never returns one: the stale point below `n` of a longer branch.
    #[test]
    fn cut_drops_the_abandoned_branch() {
        let mut l = Ledger::new(8, 0).unwrap();
        copy(l.take(512).unwrap());
        copy(l.take(640).unwrap());
        assert_eq!(l.cut(512, 643), Ok(Cut::Restore { slot: 0, at: 512 }));
        l.applied();
        assert_eq!(l.positions(), [512]);
        assert_eq!(l.take(512), Ok(Take::Held));
        copy(l.take(712).unwrap());
        let k = l.keep(700, 712);
        assert_eq!(k.at, 512, "640 was the abandoned branch's");
        assert_eq!(l.stats().dropped, 1);
        assert_eq!(l.stats().restored, 1);
    }

    /// Cuts refused by name: past the held position, and to a position no
    /// checkpoint restores (naming what a cut keeps instead); a cut at the
    /// held position is nothing; a cut to 0 is the empty model and drops
    /// every point.
    #[test]
    fn cuts_named() {
        let mut l = Ledger::new(4, 0).unwrap();
        copy(l.take(512).unwrap());
        assert_eq!(
            l.cut(701, 700),
            Err(CheckpointError::Past { n: 701, held: 700 })
        );
        let Err(CheckpointError::NotKept(k)) = l.cut(600, 700) else {
            panic!("a cut between checkpoints was not refused");
        };
        assert_eq!(k.at, 512);
        assert!(
            CheckpointError::NotKept(k)
                .to_string()
                .starts_with("a cut to 600: no checkpoint restores it; a cut keeps 512")
        );
        assert_eq!(l.positions(), [512], "a refused cut drops nothing");
        assert_eq!(l.pending(), None);
        assert_eq!(l.cut(700, 700), Ok(Cut::Stay));
        assert_eq!(l.cut(0, 700), Ok(Cut::Empty));
        assert!(l.positions().is_empty());
    }

    /// The pending cut: a take waits for it, a cut at the held position
    /// keeps it, a deeper cut replaces it, a reset drops it.
    #[test]
    fn pending_cut_rules() {
        let mut l = Ledger::new(4, 0).unwrap();
        copy(l.take(100).unwrap());
        copy(l.take(200).unwrap());
        assert_eq!(l.cut(200, 300), Ok(Cut::Restore { slot: 1, at: 200 }));
        assert_eq!(l.take(200), Err(CheckpointError::Pending { at: 200 }));
        assert_eq!(l.cut(200, 200), Ok(Cut::Stay));
        assert_eq!(l.pending(), Some(Cut::Restore { slot: 1, at: 200 }));
        assert_eq!(l.cut(100, 200), Ok(Cut::Restore { slot: 0, at: 100 }));
        assert_eq!(l.pending(), Some(Cut::Restore { slot: 0, at: 100 }));
        l.clear();
        assert_eq!(l.pending(), None);
        assert!(l.positions().is_empty());
        assert_eq!(l.take(0), Ok(Take::Empty));
    }

    /// A take behind a standing point is refused: the model was cut without
    /// the ledger.
    /// A slot is read back only as the position its last finished copy
    /// holds: never copied, another position, or that position.
    #[test]
    fn restore_reads_only_the_copied_position() {
        assert_eq!(
            restorable(0, None, 512),
            Err(CheckpointError::Unwritten {
                slot: 0,
                at: 512,
                holds: None
            })
        );
        assert!(
            restorable(1, Some(100), 512)
                .unwrap_err()
                .to_string()
                .contains("holds position 100")
        );
        assert_eq!(restorable(1, Some(512), 512), Ok(()));
    }

    /// A forget gives back the point at its position alone: the slot is free
    /// for the next take, every earlier point stands, and a position where no
    /// point stands is refused by name.
    #[test]
    fn forget_gives_back_one_take() {
        let mut l = Ledger::new(4, 0).unwrap();
        let a = copy(l.take(512).unwrap());
        let b = copy(l.take(1024).unwrap());
        assert_ne!(a, b);
        assert_eq!(l.stats().taken, 2);
        assert_eq!(l.forget(1024), Ok(()));
        assert_eq!(l.positions(), vec![512]);
        assert_eq!(l.stats().taken, 1);
        assert_eq!(l.keep(1000, 1100).at, 512);
        assert_eq!(
            l.take(1024),
            Ok(Take::Copy {
                slot: b,
                new: false,
                evicted: None
            })
        );
        assert_eq!(l.forget(700), Err(CheckpointError::Unknown { at: 700 }));
        assert_eq!(
            CheckpointError::Unknown { at: 700 }.to_string(),
            "a forget of position 700, where no checkpoint stands"
        );
        assert_eq!(l.positions(), vec![512, 1024]);
    }

    #[test]
    fn take_behind_refused() {
        let mut l = Ledger::new(4, 0).unwrap();
        copy(l.take(300).unwrap());
        assert_eq!(
            l.take(200),
            Err(CheckpointError::Behind {
                at: 200,
                point: 300
            })
        );
    }

    // ------------------------------------------------ a recurrent model

    /// A host model with a recurrent state and a conv ring of eleven slots
    /// by position, driven through the ledger as a body drives its stores:
    /// the prefix it keeps must continue exactly as a fresh run of the same
    /// ids does.
    struct Rec {
        state: u64,
        ring: [u32; 11],
        fed: u32,
        slots: Vec<(u64, [u32; 11])>,
        ledger: Ledger,
    }

    impl Rec {
        fn new(cap: usize) -> Rec {
            Rec {
                state: 0,
                ring: [0; 11],
                fed: 0,
                slots: Vec::new(),
                ledger: Ledger::new(cap, 0).unwrap(),
            }
        }

        fn apply(&mut self) {
            match self.ledger.pending() {
                Some(Cut::Restore { slot, .. }) => (self.state, self.ring) = self.slots[slot],
                Some(Cut::Empty) => (self.state, self.ring) = (0, [0; 11]),
                Some(Cut::Stay) | None => {}
            }
            self.ledger.applied();
        }

        /// One position: the state folds the id and the three before it
        /// the ring holds; the output is a function of the state.
        fn step(&mut self, id: u32) -> u64 {
            self.apply();
            let p = self.fed as usize;
            let conv = (1..=3).fold(u64::from(id), |a, d| {
                let back = if p >= d { self.ring[(p - d) % 11] } else { 0 };
                a.wrapping_mul(31).wrapping_add(u64::from(back))
            });
            self.ring[p % 11] = id;
            self.state = self
                .state
                .rotate_left(7)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                ^ conv;
            self.fed += 1;
            self.state ^ (self.state >> 29)
        }

        fn take(&mut self) {
            self.apply();
            if let Take::Copy { slot, new, .. } = self.ledger.take(self.fed).unwrap() {
                if new {
                    assert_eq!(slot, self.slots.len());
                    self.slots.push((0, [0; 11]));
                }
                self.slots[slot] = (self.state, self.ring);
            }
        }

        /// A prompt call with the checkpoints of `marks`.
        fn prompt(&mut self, ids: &[u32], every: u32) -> u64 {
            let from = self.fed;
            let mut out = 0;
            let mut at = from;
            for m in marks(from, from + ids.len() as u32, every) {
                for &id in &ids[(at - from) as usize..(m - from) as usize] {
                    out = self.step(id);
                }
                at = m;
                self.take();
            }
            out
        }

        fn cut(&mut self, n: u32) {
            self.ledger.cut(n, self.fed).unwrap();
            self.fed = n;
        }

        fn reset(&mut self) {
            (self.state, self.ring, self.fed) = (0, [0; 11], 0);
            self.ledger.clear();
        }
    }

    fn fresh(ids: &[u32]) -> u64 {
        let mut r = Rec::new(1);
        let mut out = 0;
        for &id in ids {
            out = r.step(id);
        }
        out
    }

    fn ids(seed: u32, n: usize) -> Vec<u32> {
        (0..n as u32)
            .map(|i| i.wrapping_mul(2_654_435_761).wrapping_add(seed) % 1000)
            .collect()
    }

    /// Chat turns whose next request diverges right after the last prompt
    /// call (the dropped reasoning): each keeps the prompt's end, and the
    /// continuation equals a fresh run of the whole conversation.
    #[test]
    fn rec_turns_keep_the_prompt_end() {
        let mut r = Rec::new(23);
        let mut conv: Vec<u32> = ids(1, 200);
        r.prompt(&conv[..199], 512);
        for t in 0..6u32 {
            // The reply as the model fed it, then the request that renders
            // it otherwise.
            let reply = ids(100 + t, 30);
            for &id in &reply {
                r.step(id);
            }
            let keep = conv.len() as u32 - 1;
            let mut next = conv.clone();
            next.extend(ids(200 + t, 25));
            next.extend(ids(300 + t, 60));
            let k = r.ledger.keep(keep, r.fed);
            assert_eq!(
                (k.at, k.why),
                (keep, Why::Checkpoint { lost: None }),
                "turn {t}"
            );
            r.cut(k.at);
            let out = r.prompt(&next[k.at as usize..next.len() - 1], 512);
            assert_eq!(out, fresh(&next[..next.len() - 1]), "turn {t}");
            conv = next;
        }
    }

    /// The stale branch: a restore below a point the cut abandoned, then a
    /// longer branch — the next keep must not reach the abandoned point.
    #[test]
    fn rec_branch_restores_bit_for_bit() {
        let a = ids(7, 640);
        let d = ids(8, 200);
        let e = ids(9, 64);
        let mut r = Rec::new(23);
        r.prompt(&a, 512);
        r.step(1);
        r.step(2);
        assert_eq!(r.ledger.positions(), [512, 640]);
        let k = r.ledger.keep(600, r.fed);
        assert_eq!(k.at, 512);
        r.cut(512);
        r.prompt(&d, 512);
        assert_eq!(r.ledger.positions(), [512, 712]);
        r.step(3);
        r.step(4);
        // Back to the point taken on the restored branch.
        r.cut(712);
        let got = r.prompt(&e, 512);
        let want: Vec<u32> = [&a[..512], &d, &e].concat();
        assert_eq!(got, fresh(&want));
        // And to the branch's start, below the abandoned 640.
        let k = r.ledger.keep(700, r.fed);
        assert_eq!(k.at, 512);
        r.cut(k.at);
        let got = r.prompt(&e, 512);
        assert_eq!(got, fresh(&[&a[..512], &e[..]].concat()));
        // A reset and a cut to 0 lose every point.
        r.reset();
        assert!(r.ledger.positions().is_empty());
        assert_eq!(r.prompt(&e, 512), fresh(&e));
        r.cut(0);
        assert_eq!(r.prompt(&e, 512), fresh(&e));
    }
}
