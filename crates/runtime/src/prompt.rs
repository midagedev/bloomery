//! The prompt walk's common owner: what every engine that feeds a prompt as
//! batches decides the same way, once — the feed's two modes
//! ([`PrefillMode`]), what a call's last row is for ([`CallEnd`]), how a
//! call is cut into batches ([`batches`], [`call_batches`]), units
//! ([`call_units`], [`fold_units`], [`fold_marks`]) and chunks ([`chunks`]), how a call's batches are walked together ([`group_sets`], [`groups`],
//! [`check_group`], [`refuse_dense_after_routed`]), the order a call's groups
//! run in ([`call_groups`]), the call's end ([`end_of`], [`call_end`]) and its
//! host streaming's frame by the residency rule's heat ([`heat_call`]), which a
//! call in pieces reads once ([`CallHeat`]).
//!
//! Host only, and no device error type: a refusal comes back as a
//! [`Refusal`], whose detail the engine crate puts in its own error beside
//! the name it prints, so each engine's error text stays its own.

use std::collections::BTreeMap;
use std::fmt;
use std::ops::Range;

/// How a prompt is fed: in batches or one decode step per id — the
/// same-binary arm, which is the decode step and not a second
/// implementation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillMode {
    Batch,
    Steps,
}

impl PrefillMode {
    /// The mode [`PrefillMode::name`] names; `None` for any other word.
    #[must_use]
    pub fn from_name(name: &str) -> Option<PrefillMode> {
        [PrefillMode::Batch, PrefillMode::Steps]
            .into_iter()
            .find(|m| m.name() == name)
    }

    /// The name a `load` line prints and a `--prefill` flag or
    /// `BLOOMERY_PREFILL` takes.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            PrefillMode::Batch => "batch",
            PrefillMode::Steps => "steps",
        }
    }
}

/// What a prompt call's last row is for: the one plan every seat's prompt
/// call reads, whatever the body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallEnd {
    /// A part of a prompt before its last call: nothing reads a token after
    /// it, so the call runs no head and reads no argmax back. Its fault word
    /// is still read at its end.
    Unread,
    /// The argmax after the last id: the head over the call's last row.
    Argmax,
    /// A prompt's last call whose last id is the one a server steps after
    /// it: that id is the call's last row and its head gives the argmax, and
    /// the call's checkpoints are those of the call less that id, so a later request keeps of it what it keeps
    /// of that call and a step.
    Close,
}

impl CallEnd {
    /// Whether the call runs the head over its last row.
    #[must_use]
    pub fn head(self) -> bool {
        self != CallEnd::Unread
    }
}

/// A prompt call or a group refused by name: the detail of the caller's own
/// error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal(String);

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Refusal {}

/// The lever whose value [`check_group`] refuses: the name an error of it
/// prints.
pub const GROUP_LEVER: &str = "BLOOMERY_PREFILL_GROUP";

/// The batches of a run of `n` positions from `first`: `⌈n / t_max⌉` of
/// near-equal size, the first `n mod k` one position longer. Each layer
/// reads every host expert its batch's tokens route to once, so a short last
/// batch would pay that read for few tokens. Panics on a `t_max` of 0.
#[must_use]
pub fn batches(first: usize, n: usize, t_max: usize) -> Vec<Range<usize>> {
    assert!(t_max > 0, "a batch holds at least one position");
    let k = n.div_ceil(t_max);
    let mut out = Vec::with_capacity(k);
    let mut p = first;
    for j in 0..k {
        let len = n / k + usize::from(j < n % k);
        out.push(p..p + len);
        p += len;
    }
    out
}

/// The batches of a call from `from` to `to` whose checkpoint marks are
/// `marks`: each run between two marks cut by [`batches`] at `t_max`
/// positions. A body that takes no checkpoint passes the call's end as the
/// one mark.
#[must_use]
pub fn call_batches(from: u32, to: u32, marks: &[u32], t_max: usize) -> Vec<Range<u32>> {
    let pos = |p: usize| u32::try_from(p).expect("a position inside a u32 call");
    let mut out = Vec::new();
    let mut at = from;
    for &mark in marks.iter().filter(|&&k| k > from && k <= to) {
        out.extend(
            batches(at as usize, (mark - at) as usize, t_max)
                .into_iter()
                .map(|r| pos(r.start)..pos(r.end)),
        );
        at = mark;
    }
    out
}

/// The units of a prompt call of `n` ids from position `from` on a path of
/// units of at most `width` rows: each run up to the next of the call's
/// checkpoint marks past `from` (`marks`, ascending, the call's end the last
/// of them; none on a load that takes none), else up to the call's end, cut
/// as [`chunks`] cuts it. A unit's rows, and whether a checkpoint is taken
/// after it.
#[must_use]
pub fn call_units(from: u32, n: usize, width: usize, marks: &[u32]) -> Vec<(usize, bool)> {
    let (from, end) = (from as usize, from as usize + n);
    let mut stops: Vec<(usize, bool)> = marks
        .iter()
        .map(|&p| (p as usize, true))
        .filter(|&(p, _)| p > from)
        .collect();
    if stops.last().is_none_or(|&(p, _)| p < end) {
        stops.push((end, false));
    }
    let (mut units, mut at) = (Vec::new(), from);
    for (stop, marked) in stops {
        let k = (stop - at).div_ceil(width);
        units.extend(
            chunks(stop - at, width)
                .enumerate()
                .map(|(i, (_, m))| (m, marked && i + 1 == k)),
        );
        at = stop;
    }
    units
}

/// The units of a closing call ([`CallEnd::Close`]) of `n` ids from `from`
/// whose marks (as [`call_units`] takes them) end at its last id's position,
/// that id folded into the call's last unit: [`call_units`] without that end
/// mark, when the last unit then holds a row before the id. `None`
/// otherwise: the mark cuts the call there as any mark does, and the id is a
/// unit of its own. A body runs the fold only where it can take the end mark
/// inside the unit.
#[must_use]
pub fn fold_units(from: u32, n: usize, width: usize, marks: &[u32]) -> Option<Vec<(usize, bool)>> {
    let units = call_units(from, n, width, fold_marks(from, n, marks)?);
    units.last().is_some_and(|&(m, _)| m >= 2).then_some(units)
}

/// The marks a closing call ([`CallEnd::Close`]) of `n` ids from `from`
/// takes before its last unit when that id folds into it: `marks` (the
/// call's less its last id, ascending) without the last, when that one is
/// the last id's position. `None` otherwise. Which units can take the end
/// mark inside them is the body's ([`fold_units`] for units of `width`).
#[must_use]
pub fn fold_marks(from: u32, n: usize, marks: &[u32]) -> Option<&[u32]> {
    let (&end, inner) = marks.split_last()?;
    (end as usize + 1 == from as usize + n).then_some(inner)
}

/// The chunks of a batch of `t` tokens: runs of `chunk` from its first, the
/// last one shorter; `(first token, tokens)` each. Panics on a `chunk` of 0.
pub fn chunks(t: usize, chunk: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..t).step_by(chunk).map(move |c0| (c0, chunk.min(t - c0)))
}

/// The call's end, `from + n`, refused by name for no id or past `u32`.
pub fn end_of(from: u32, n: usize) -> Result<u32, Refusal> {
    u32::try_from(n)
        .ok()
        .and_then(|n| from.checked_add(n))
        .filter(|&to| to > from)
        .ok_or_else(|| Refusal(format!("a prompt of {n} ids from {from}")))
}

/// The end of a call of `n` ids from `from` over stores of `ctx` positions:
/// [`end_of`], refused by name too when it passes the stores, so the model
/// then stands where it stood.
pub fn call_end(from: u32, n: usize, ctx: usize) -> Result<u32, Refusal> {
    let to = end_of(from, n)?;
    if to as usize > ctx {
        return Err(Refusal(format!(
            "a prompt of {n} ids from position {from} ends at {to}, past the {ctx} positions \
             the stores hold (the load's ctx)"
        )));
    }
    Ok(to)
}

/// `group`, the batches a group holds (a lever's value; 1 runs each batch
/// alone, every layer of it before the next batch's first), refused by name
/// with its value unless it is from 1 to `max`. The error prints as
/// [`GROUP_LEVER`].
pub fn check_group(group: usize, max: usize) -> Result<(), Refusal> {
    if (1..=max).contains(&group) {
        Ok(())
    } else {
        Err(Refusal(format!(
            "{group} batches, where a group holds 1 to {max}"
        )))
    }
}

/// Batches a prompt group holds at most under a group lever of `g`: `g`, and
/// one more from 2 on — a call's lone last batch joins the group before it
/// ([`groups`]). The prompt batch's per-unit buffers are made for this many.
#[must_use]
pub const fn group_sets(g: usize) -> usize {
    if g >= 2 { g + 1 } else { 1 }
}

/// The groups of a call of `k` batches under a lever of `g`: runs of `g`
/// consecutive batches, where a lone last batch joins the run before it —
/// a group of one runs no route under another batch's union. A call of one
/// batch is one group of one.
#[must_use]
pub fn groups(k: usize, g: usize) -> Vec<Range<usize>> {
    let g = g.max(1);
    let mut out: Vec<Range<usize>> = (0..k).step_by(g).map(|s| s..(s + g).min(k)).collect();
    if g >= 2
        && out.len() >= 2
        && out.last().is_some_and(|r| r.len() == 1)
        && let Some(tail) = out.pop()
        && let Some(prev) = out.last_mut()
    {
        prev.end = tail.end;
    }
    out
}

/// One group of a prompt call's units ([`call_groups`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CallGroup {
    /// The group's units, as indices into the call's units.
    pub units: Range<usize>,
    /// The ids the group runs, as offsets into the call's ids.
    pub ids: Range<usize>,
    /// Whether the group holds the call's last position: the group whose
    /// walk runs the head.
    pub last: bool,
}

/// The groups of a call from `from` to `to` cut into `units` (consecutive,
/// the first starting at `from`), under a group lever of `group`
/// ([`groups`]): each group's units, the ids it runs, and whether it holds
/// the call's last position. The one walk order every group-walking prompt
/// call runs its units in.
#[must_use]
pub fn call_groups(units: &[Range<u32>], from: u32, to: u32, group: usize) -> Vec<CallGroup> {
    groups(units.len(), group)
        .into_iter()
        .filter_map(|g| {
            let first = units.get(g.start)?;
            let end = units.get(g.end.checked_sub(1)?)?;
            Some(CallGroup {
                ids: (first.start - from) as usize..(end.end - from) as usize,
                last: end.end == to,
                units: g,
            })
        })
        .collect()
}

/// A prompt call `run` inside its host streaming, by the residency rule's
/// heat: `history` is whether the call continues a sequence holding decode
/// heat, read once before the call (the call keeps no row, so it does not
/// move until the end). `begin` opens the streaming, returning each layer to
/// the set it started with when `history`; `run` runs only when it opened.
/// `end` runs whatever happened, told whether the call's placement is kept
/// (it succeeded and starts a sequence) and whether it succeeded. The call's
/// own error comes first: an end refused after a failed call is its echo.
pub fn heat_call<S, T, E>(
    s: &mut S,
    history: bool,
    begin: impl FnOnce(&mut S, bool) -> Result<(), E>,
    run: impl FnOnce(&mut S) -> Result<T, E>,
    end: impl FnOnce(&mut S, bool, bool) -> Result<(), E>,
) -> Result<T, E> {
    let r = begin(s, history).and_then(|()| run(s));
    let ok = r.is_ok();
    let ended = end(s, ok && !history, ok);
    let v = r?;
    ended?;
    Ok(v)
}

/// The `history` of [`heat_call`] for the walks of a prompt call that runs in
/// pieces with other sequences' work between them. The call's first piece
/// reads the residency rule's heat, and every later piece of it, whichever
/// walk it is of, runs by that reading, as each walk of the call run whole
/// does: a prompt's rows lay no heat, so there the later walks read what the
/// first read. Between two pieces they would not: another sequence's decode
/// lays heat, and another call at position 0 clears it. One reading a slot,
/// since the calls of several slots may be in pieces at once.
#[derive(Debug, Default)]
pub struct CallHeat {
    /// Per slot: the first position of its last call in pieces, and what that
    /// call read there.
    calls: BTreeMap<usize, (u32, bool)>,
}

impl CallHeat {
    /// Whether the walk from `from` continues a sequence holding decode heat.
    /// `piece` is the slot and the first position of the call it is a piece
    /// of; `None`, a call run whole, whose walks each `read` it. `read` is
    /// `SwapRule::call_history` ([`crate::swaprule`]), which at position 0
    /// clears the heat of the sequence before.
    ///
    /// # Errors
    /// By name, a later piece of a call whose first piece never read.
    pub fn read(
        &mut self,
        piece: Option<(usize, u32)>,
        from: u32,
        read: impl FnOnce(u32) -> bool,
    ) -> Result<bool, Refusal> {
        let Some((slot, first)) = piece else {
            return Ok(read(from));
        };
        if from == first {
            let history = read(from);
            self.calls.insert(slot, (first, history));
            return Ok(history);
        }
        match self.calls.get(&slot) {
            Some(&(call, history)) if call == first => Ok(history),
            other => Err(Refusal(format!(
                "a piece from {from} of slot {slot}'s prompt call from {first}, whose start read \
                 no decode heat (the slot's last reading: {other:?})"
            ))),
        }
    }
}

/// Refused by name for a group of 2 or more on a load with a dense layer
/// past a routed one: a dense front writes the shared buffers the previous
/// routed item's back still reads (the shared-buffer rule holds only for a
/// dense prefix). `host_leg` is each layer's, in layer order: whether a host
/// tier serves its experts.
pub fn refuse_dense_after_routed(
    host_leg: impl IntoIterator<Item = bool>,
    g: usize,
) -> Result<(), Refusal> {
    if g < 2 {
        return Ok(());
    }
    let mut routed = false;
    for (l, leg) in host_leg.into_iter().enumerate() {
        if leg {
            routed = true;
        } else if routed {
            return Err(Refusal(format!(
                "a prompt group of {g} batches on a load whose dense layer {l} comes after a \
                 routed one: a group's units share buffers only behind a dense prefix"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A call's batches cut into groups: runs of `g`, a lone last batch
    /// joining the run before it (never at a lever of 1, never a call of one
    /// batch), and no group past `group_sets(g)` batches.
    #[test]
    fn groups_join_a_lone_last_batch() {
        assert_eq!(groups(1, 2), vec![0..1]);
        assert_eq!(groups(2, 2), vec![0..2]);
        assert_eq!(groups(3, 2), vec![0..3]);
        assert_eq!(groups(5, 2), vec![0..2, 2..5]);
        assert_eq!(groups(4, 2), vec![0..2, 2..4]);
        assert_eq!(groups(5, 4), vec![0..5]);
        assert_eq!(groups(6, 4), vec![0..4, 4..6]);
        assert_eq!(groups(3, 1), vec![0..1, 1..2, 2..3]);
        assert_eq!(groups(0, 2), Vec::<Range<usize>>::new());
        assert_eq!((group_sets(1), group_sets(2), group_sets(8)), (1, 3, 9));
        for g in 1..=8 {
            for k in 1..=20 {
                let cut = groups(k, g);
                assert_eq!(cut.first().map(|r| r.start), Some(0));
                assert_eq!(cut.last().map(|r| r.end), Some(k));
                assert!(cut.windows(2).all(|w| w[0].end == w[1].start));
                assert!(
                    cut.iter()
                        .all(|r| !r.is_empty() && r.len() <= group_sets(g)),
                    "{k} batches at {g}: {cut:?}"
                );
            }
        }
    }

    /// A run of positions cut into `⌈n / t_max⌉` near-equal batches, the
    /// longer ones first, none past `t_max`.
    #[test]
    fn batches_are_near_equal() {
        assert_eq!(batches(7, 0, 512), Vec::<Range<usize>>::new());
        assert_eq!(batches(7, 512, 512), vec![7..519]);
        assert_eq!(batches(0, 513, 512), vec![0..257, 257..513]);
        assert_eq!(batches(0, 4096, 512).len(), 8);
        assert_eq!(batches(0, 1025, 512), vec![0..342, 342..684, 684..1025]);
        for n in 1..=2000 {
            let cut = batches(3, n, 512);
            assert_eq!(cut.len(), n.div_ceil(512));
            assert_eq!(cut.first().map(|r| r.start), Some(3));
            assert_eq!(cut.last().map(|r| r.end), Some(3 + n));
            assert!(cut.windows(2).all(|w| w[0].end == w[1].start));
            let lens: Vec<usize> = cut.iter().map(Range::len).collect();
            assert!(lens.iter().all(|&l| (1..=512).contains(&l)));
            assert!(lens.windows(2).all(|w| w[0] >= w[1] && w[0] - w[1] <= 1));
        }
    }

    /// A call's runs between its marks are cut apart: a mark never falls
    /// inside a batch; marks outside the call are ignored.
    #[test]
    fn call_batches_cut_at_the_marks() {
        assert_eq!(call_batches(0, 700, &[700], 512), vec![0..350, 350..700]);
        assert_eq!(
            call_batches(10, 1100, &[0, 600, 1100, 2000], 512),
            vec![10..305, 305..600, 600..1100]
        );
        assert_eq!(call_batches(5, 6, &[6], 512), vec![5..6]);
        assert_eq!(call_batches(5, 9, &[], 512), Vec::<Range<u32>>::new());
    }

    /// A prompt call's units: its runs cut at the checkpoint marks past its
    /// start, each as the unit cut, the unit before each mark marked; with
    /// no marks one run of the whole call. A closing call folds its last id
    /// into its last unit only when that unit holds a row before it.
    #[test]
    fn a_call_cuts_its_units_at_its_marks() {
        let (t, f) = (true, false);
        for (from, n, width, marks, want) in [
            (
                0,
                8192,
                4096,
                &[4096, 8192][..],
                &[(4096, t), (4096, t)][..],
            ),
            (0, 8192, 4096, &[], &[(4096, f), (4096, f)]),
            (100, 5000, 4096, &[100, 4096, 5100], &[(3996, t), (1004, t)]),
            (
                0,
                9000,
                4096,
                &[4096, 8192, 9000],
                &[(4096, t), (4096, t), (808, t)],
            ),
            (4090, 10, 8, &[4090, 4096, 4100], &[(6, t), (4, t)]),
            (0, 10, 8, &[10], &[(8, f), (2, t)]),
        ] {
            assert_eq!(
                call_units(from, n, width, marks),
                want,
                "{n} ids from {from}, {width} wide, marks {marks:?}"
            );
        }
        assert_eq!(
            fold_units(0, 10, 8, &[9]),
            Some(vec![(8, f), (2, f)]),
            "the end mark before the last id folds into the last unit"
        );
        assert_eq!(fold_units(0, 9, 8, &[8]), None, "a last id alone");
        assert_eq!(fold_units(0, 10, 8, &[10]), None, "a mark past the last id");
        assert_eq!(
            fold_units(0, 10, 4, &[4, 9]),
            Some(vec![(4, t), (4, f), (2, f)])
        );
        assert!(!CallEnd::Unread.head() && CallEnd::Argmax.head() && CallEnd::Close.head());
    }

    /// Chunks of a batch: runs of the chunk size, the last one shorter.
    #[test]
    fn chunks_cover_a_batch() {
        let c: Vec<_> = chunks(19, 8).collect();
        assert_eq!(c, vec![(0, 8), (8, 8), (16, 3)]);
        assert_eq!(chunks(8, 8).collect::<Vec<_>>(), vec![(0, 8)]);
        assert_eq!(chunks(0, 8).count(), 0);
        assert_eq!(
            chunks(40, 16).collect::<Vec<_>>(),
            vec![(0, 16), (16, 16), (32, 8)]
        );
    }

    /// The call's end is refused for no id, for a sum past `u32` and for a
    /// count past `u32`, each naming the call.
    #[test]
    fn end_of_refuses_by_name() {
        assert_eq!(end_of(5, 3), Ok(8));
        let text = |r: Result<u32, Refusal>| r.unwrap_err().to_string();
        assert_eq!(text(end_of(5, 0)), "a prompt of 0 ids from 5");
        assert_eq!(
            text(end_of(u32::MAX, 1)),
            format!("a prompt of 1 ids from {}", u32::MAX)
        );
        assert!(text(end_of(0, usize::MAX)).starts_with("a prompt of "));
        assert_eq!(call_end(5, 3, 8), Ok(8));
        assert_eq!(
            call_end(5, 4, 8).unwrap_err().to_string(),
            "a prompt of 4 ids from position 5 ends at 9, past the 8 positions the stores hold \
             (the load's ctx)"
        );
    }

    /// A group is refused by name with its value outside 1 to the most.
    #[test]
    fn group_lever_is_checked() {
        assert!(check_group(1, 8).is_ok() && check_group(8, 8).is_ok());
        assert_eq!(
            check_group(0, 8).unwrap_err().to_string(),
            "0 batches, where a group holds 1 to 8"
        );
        assert!(check_group(9, 8).is_err());
    }

    /// Groups of 2 or more need a dense prefix; a lone batch group never
    /// refuses.
    #[test]
    fn dense_after_routed_is_refused() {
        let prefix = [false, true, true];
        assert!(refuse_dense_after_routed(prefix, 4).is_ok());
        let late = [false, true, false, true];
        assert!(refuse_dense_after_routed(late, 1).is_ok());
        let e = refuse_dense_after_routed(late, 2).unwrap_err().to_string();
        assert!(e.starts_with("a prompt group of 2 batches on a load whose dense layer 2 "));
        assert!(refuse_dense_after_routed([true, true], 3).is_ok());
        assert!(refuse_dense_after_routed([false, false], 3).is_ok());
    }

    /// A call's groups: each group's units and the ids they run, laid end to
    /// end from the call's first id, and the head on the group holding the
    /// call's last position alone.
    #[test]
    fn call_groups_slice_the_ids_and_head_the_last() {
        let units = call_batches(10, 17, &[17], 2);
        assert_eq!(units, vec![10..12, 12..14, 14..16, 16..17]);
        let g = call_groups(&units, 10, 17, 2);
        assert_eq!(
            g,
            vec![
                CallGroup {
                    units: 0..2,
                    ids: 0..4,
                    last: false
                },
                CallGroup {
                    units: 2..4,
                    ids: 4..7,
                    last: true
                },
            ]
        );
        let one = call_groups(&units, 10, 17, 1);
        assert_eq!(one.len(), 4);
        assert_eq!(one[1].ids, 2..4);
        assert_eq!(one.iter().filter(|g| g.last).count(), 1);
        assert!(one[3].last);
        assert_eq!(call_groups(&[], 10, 10, 2), Vec::<CallGroup>::new());
    }

    /// The heat frame: the run only after an opened streaming, the end
    /// always, the placement kept only by a call that succeeded and starts a
    /// sequence, and the call's error before the end's.
    #[test]
    fn heat_call_keeps_only_a_fresh_sequence() {
        type Log = Vec<String>;
        let call = |history: bool, begin_ok: bool, run_ok: bool, end_ok: bool| {
            let mut log: Log = Vec::new();
            let r = heat_call(
                &mut log,
                history,
                |l: &mut Log, returns| {
                    l.push(format!("begin returns={returns}"));
                    if begin_ok { Ok(()) } else { Err("begin") }
                },
                |l: &mut Log| {
                    l.push("run".to_string());
                    if run_ok { Ok(7) } else { Err("run") }
                },
                |l: &mut Log, kept, ok| {
                    l.push(format!("end kept={kept} ok={ok}"));
                    if end_ok { Ok(()) } else { Err("end") }
                },
            );
            (r, log)
        };
        let (r, log) = call(false, true, true, true);
        assert_eq!(r, Ok(7));
        assert_eq!(log, ["begin returns=false", "run", "end kept=true ok=true"]);
        let (r, log) = call(true, true, true, true);
        assert_eq!(r, Ok(7));
        assert_eq!(log, ["begin returns=true", "run", "end kept=false ok=true"]);
        let (r, log) = call(false, false, true, true);
        assert_eq!(r, Err("begin"));
        assert_eq!(log, ["begin returns=false", "end kept=false ok=false"]);
        let (r, log) = call(false, true, false, false);
        assert_eq!(r, Err("run"));
        assert_eq!(
            log,
            ["begin returns=false", "run", "end kept=false ok=false"]
        );
        assert_eq!(call(false, true, true, false).0, Err("end"));
    }

    /// The walks of a call in pieces run by what its first piece read,
    /// whatever other slots do between them. The first at 0 clears the heat of
    /// the sequence before, as a whole call's does; its walk from 65,536 still
    /// reads none after another slot's decode laid some, where the rule itself
    /// answers that there is some. A call that continues a sequence with heat
    /// keeps that after another slot's call at 0 cleared the rule. Two slots'
    /// calls hold a reading each. Mutants: a later piece reading the rule
    /// again (`from == first` as `true`); the first piece at 0 not reading it
    /// (`first > 0 && read(from)`).
    #[test]
    fn every_walk_of_a_call_in_pieces_runs_by_its_first_reading() {
        use crate::swaprule::{KeptRows, Shape, SwapParams, SwapRule};

        /// The walk's start behind the call's first message mark.
        const WALK: u32 = 65_536;
        let shape = Shape {
            experts: 8,
            top_k: 2,
            max_rows: 4,
        };
        let order: Vec<u32> = (0..8).collect();
        let mut rule = SwapRule::new(SwapParams::mid(1), shape, &[&order], &[4]).expect("the rule");
        let mut pass = 0;
        let mut decode = |rule: &mut SwapRule| {
            for row in 0..4 {
                rule.observe(0, row, &[2, 3]).expect("a row");
            }
            rule.end_pass(KeptRows::prefix(4)).expect("the pass");
            pass += 1;
            rule.plan(pass).expect("a boundary");
            assert!(rule.has_history(), "a decode lays heat");
        };
        let mut heat = CallHeat::default();

        decode(&mut rule);
        let begins = Some((0, 0));
        assert_eq!(heat.read(begins, 0, |p| rule.call_history(p)), Ok(false));
        assert!(!rule.has_history(), "a call at 0 clears the heat");
        decode(&mut rule);
        assert_eq!(heat.read(begins, WALK, |p| rule.call_history(p)), Ok(false));
        assert!(rule.call_history(WALK), "what the rule answers there");

        // Slot 1 continues a sequence; slot 0's next call at 0 clears the rule between its pieces.
        let goes_on = Some((1, 40));
        assert_eq!(heat.read(goes_on, 40, |p| rule.call_history(p)), Ok(true));
        assert_eq!(heat.read(begins, 0, |p| rule.call_history(p)), Ok(false));
        assert!(!rule.call_history(WALK), "what the rule answers there");
        assert_eq!(heat.read(goes_on, WALK, |p| rule.call_history(p)), Ok(true));
        assert_eq!(heat.read(begins, WALK, |p| rule.call_history(p)), Ok(false));

        // A call run whole asks the rule at each walk.
        assert_eq!(heat.read(None, WALK, |p| rule.call_history(p)), Ok(false));
        decode(&mut rule);
        assert_eq!(heat.read(None, WALK, |p| rule.call_history(p)), Ok(true));

        // A later piece with no reading of its call, on a slot of none and of another call's.
        for piece in [(2, 0), (1, 41)] {
            let r = heat.read(Some(piece), WALK, |_| unreachable!("no reading there"));
            assert!(r.is_err(), "{piece:?}: {r:?}");
        }
    }

    /// The feed's two words round-trip, and no other word is a mode.
    #[test]
    fn prefill_mode_names() {
        for m in [PrefillMode::Batch, PrefillMode::Steps] {
            assert_eq!(PrefillMode::from_name(m.name()), Some(m));
        }
        assert_eq!(PrefillMode::from_name("both"), None);
    }
}
