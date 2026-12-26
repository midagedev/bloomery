//! The draft's context ring: the slots its layers' KV rows stand in, and
//! which positions they hold.
//!
//! The context row of target position `p` sits in ring slot `p % window`
//! ([`Positions::slot`]) and turns at rope position `p`; a block after the
//! last committed position sees the ring's first `min(committed, window)`
//! rows. A draft with no window keeps every position and its slot is the
//! position. [`Positions`] holds the positions' rules, one owner for every
//! family's layers: the rows appended in order from the committed position,
//! the positions a reader skipped without their rows, and the refusal of a
//! block that would read a slot no row of its own has filled.

use std::ops::Range;

use runtime::stores::window_rows;

use crate::GpuError;

const WHAT: &str = "dspark::ring";

/// The most positions a draft goes back without starting over ([`Positions::takes_back`]). The rows
/// the positions past the cut wrote over are the oldest of the window; a draft that has fewer new rows
/// than it took back reads the rest of them as its oldest context, which a proposal's quality may
/// show and no kept token does. A prompt call feeds this many rows past a window
/// (`app::dspark::CardDspark::feed_call`), so a cut this deep still has a whole window behind it.
pub const CUT_REACH: usize = 512;

/// Which positions the draft's context holds.
#[derive(Clone, Debug)]
pub struct Positions {
    /// How far back a block reads its context: `None` is the whole context.
    window: Option<usize>,
    /// Positions appended or skipped so far: the next committed position.
    committed: u32,
    /// The greatest `committed` since the reset: the rows written over reach to it, whatever a cut
    /// took back.
    end: u32,
    /// The latest positions [`Positions::skip`] passed without a row: a block
    /// that would read one of their slots is refused.
    skipped: Option<Range<u32>>,
    /// The first position of a context that starts late ([`Positions::start`]): nothing stands before it,
    /// as nothing stands before 0, and the slots count from it.
    from: u32,
}

impl Positions {
    /// No position committed. A window of 0 positions is refused by name.
    pub fn new(window: Option<usize>) -> Result<Positions, GpuError> {
        if window == Some(0) {
            return Err(GpuError::shape(WHAT, "a context window of 0 positions"));
        }
        Ok(Positions {
            window,
            committed: 0,
            end: 0,
            skipped: None,
            from: 0,
        })
    }

    /// Positions committed so far.
    #[must_use]
    pub fn committed(&self) -> u32 {
        self.committed
    }

    /// The window the ring keeps, `None` for the whole context.
    #[must_use]
    pub fn window(&self) -> Option<usize> {
        self.window
    }

    /// The ring slot of position `pos`: the positions from the context's first
    /// to it, modulo the window where there is one.
    #[must_use]
    pub fn slot(&self, pos: u32) -> u32 {
        let past = pos - self.from;
        match self.window.and_then(|w| u32::try_from(w).ok()) {
            Some(w) => past % w,
            None => past,
        }
    }

    /// Context rows a block after the committed position reads: the ring's
    /// rows once the positions from the context's first are in it
    /// ([`window_rows`]).
    #[must_use]
    pub fn ring_rows(&self) -> usize {
        let held = (self.committed - self.from) as usize;
        self.window.map_or(held, |w| window_rows(w, held))
    }

    /// The first position whose row a block after the committed position
    /// reads.
    fn seen_from(&self) -> usize {
        self.committed as usize - self.ring_rows()
    }

    /// The committed position after `n` rows appended at `first`, with the
    /// append checked and nothing changed: `first` is the committed position
    /// (a row appended elsewhere leaves a gap or overwrites one), `n` at
    /// least 1, and the next position fits a `u32`.
    pub fn check_append(&self, first: u32, n: usize) -> Result<u32, GpuError> {
        if first != self.committed {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "an append at position {first} after {} committed positions",
                    self.committed
                ),
            ));
        }
        let next = u32::try_from(n)
            .ok()
            .filter(|&n| n > 0)
            .and_then(|n| first.checked_add(n));
        next.ok_or_else(|| {
            GpuError::shape(
                WHAT,
                format!("an append of {n} rows at position {first}: 1.. rows that fit a u32"),
            )
        })
    }

    /// Commit `n` rows appended at `first` ([`Positions::check_append`]).
    pub fn append(&mut self, first: u32, n: usize) -> Result<(), GpuError> {
        self.committed = self.check_append(first, n)?;
        self.end = self.end.max(self.committed);
        Ok(())
    }

    /// Commit positions `committed .. to` without their rows: a reader that
    /// keeps only a window's rows skips the older ones. Their ring slots hold
    /// nothing of theirs, and a block that would read one before appended rows
    /// overwrite it is refused ([`Positions::check_block`]). Refused for a
    /// `to` below the committed position.
    pub fn skip(&mut self, to: u32) -> Result<(), GpuError> {
        if to < self.committed {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "a skip to position {to} after {} committed positions",
                    self.committed
                ),
            ));
        }
        if to > self.committed {
            self.skipped = Some(self.committed..to);
            self.committed = to;
            self.end = self.end.max(to);
        }
        Ok(())
    }

    /// The context starts at `to`: a block after rows from there reads those
    /// rows alone, as one early in a sequence does. For layers whose slots
    /// count from the first row after a reset, with nothing committed.
    pub fn start(&mut self, to: u32) -> Result<(), GpuError> {
        if self.committed != 0 {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "a context started at position {to} after {} committed positions",
                    self.committed
                ),
            ));
        }
        (self.committed, self.end, self.from) = (to, to, to);
        Ok(())
    }

    /// Whether a block at position `pos` may run: after at least one
    /// committed position, at the committed position, and reading no slot of
    /// a skipped position.
    pub fn check_block(&self, pos: u32) -> Result<(), GpuError> {
        if self.committed == self.from {
            return Err(GpuError::State {
                what: WHAT,
                missing: "a committed position before the first block",
            });
        }
        if pos != self.committed {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "a block at position {pos}, the ring holds {} committed positions",
                    self.committed
                ),
            ));
        }
        let seen = self.seen_from();
        if let Some(gap) = self.skipped.as_ref().filter(|g| g.end as usize > seen) {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "a block after position {} reads the ring rows of positions {seen}.., and \
                     positions {gap:?} were skipped without their rows",
                    self.committed
                ),
            ));
        }
        Ok(())
    }

    /// Whether a draft can go on from `to` after a cut: at most [`CUT_REACH`] positions below the greatest
    /// position ever committed, whose rows are the ones written over, and with
    /// a window of rows before the first one a later block can read, or every row from the context's first.
    #[must_use]
    pub fn takes_back(&self, to: u32) -> bool {
        let held = self.skipped.as_ref().map_or(0, |g| g.end as usize);
        let to_row = to as usize;
        to <= self.committed
            && self.end as usize - to_row <= CUT_REACH
            && to_row > held.max(self.from as usize)
            && (held == 0 || self.window.is_some_and(|w| to_row - held >= w))
    }

    /// Whether rows appended now can be cut back to the first of them: what [`Positions::takes_back`] asks of that position.
    #[must_use]
    pub fn runs_ahead(&self) -> bool {
        let held = self.skipped.as_ref().map_or(0, |g| g.end as usize);
        let to = self.committed as usize + 1;
        held == 0 || self.window.is_some_and(|w| to - held >= w)
    }

    /// Take back the positions from `to` on. A cut to where the draft stands is nothing; any other is
    /// refused where [`Positions::takes_back`] says no.
    pub fn cut(&mut self, to: u32) -> Result<(), GpuError> {
        if to != self.committed && !self.takes_back(to) {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "a cut to position {to} of {}..{} committed, {:?} skipped, rows written to {}",
                    self.from, self.committed, self.skipped, self.end
                ),
            ));
        }
        self.committed = to;
        Ok(())
    }

    /// No committed position and nothing skipped.
    pub fn reset(&mut self) {
        self.committed = 0;
        self.end = 0;
        self.skipped = None;
        self.from = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::Positions;

    /// The ring's rules, with no card: rows append in order at the committed
    /// position; a skip leaves a gap that a block is refused while its slots
    /// are still read, and takes back a step backwards; a block needs a
    /// committed position and runs at it; a context without a window never
    /// forgets a gap.
    #[test]
    fn positions_keep_the_ring_rules() {
        assert!(Positions::new(Some(0)).is_err());

        let mut p = Positions::new(Some(4)).expect("a window of 4");
        assert!(p.check_block(0).is_err(), "no block before a committed row");
        assert_eq!((p.slot(5), p.ring_rows()), (1, 0));

        p.append(0, 3).expect("rows 0..3");
        assert_eq!((p.committed(), p.ring_rows()), (3, 3));
        assert!(p.append(2, 1).is_err(), "an overlap");
        assert!(p.append(4, 1).is_err(), "a gap");
        assert!(p.append(3, 0).is_err(), "no rows");
        assert!(
            p.check_block(2).is_err(),
            "a block elsewhere than committed"
        );
        p.check_block(3).expect("a block at the committed position");

        p.skip(10).expect("a skip forward");
        assert_eq!(p.committed(), 10);
        assert!(p.skip(9).is_err(), "a skip backwards");
        assert!(
            p.check_block(10).is_err(),
            "the window reads positions 6.. and the gap ends at 10"
        );
        assert!(!p.runs_ahead(), "one row after the gap is no window");
        p.append(10, 3).expect("three rows after the gap");
        assert!(
            p.check_block(13).is_err(),
            "the window reads from position 9, and 9 was skipped"
        );
        assert!(p.runs_ahead(), "the fourth row fills the window");
        p.append(13, 1).expect("a fourth row");
        assert_eq!(p.ring_rows(), 4);
        p.check_block(14)
            .expect("the window holds only appended rows");

        p.append(14, 4).expect("four more");
        assert!(p.cut(19).is_err(), "a cut forward");
        assert!(p.cut(10).is_err(), "a cut into the gap");
        p.cut(15).expect("a cut back");
        assert_eq!(p.committed(), 15);
        p.append(15, 1).expect("a row after the cut");
        assert_eq!(
            (p.committed(), p.end),
            (16, 18),
            "a cut keeps the written end"
        );

        // A second cut counts from the greatest position written, not from where the first one left.
        let mut deep = Positions::new(Some(8)).expect("a window");
        deep.append(0, 2000).expect("rows");
        assert!(deep.takes_back(1488) && !deep.takes_back(1487), "the reach");
        deep.cut(1600).expect("a cut");
        deep.append(1600, 10).expect("rows after it");
        assert!(!deep.takes_back(1487), "past the reach below 2000");
        assert!(deep.cut(1487).is_err(), "a cut past it");
        assert_eq!(deep.committed(), 1610, "a refused cut moves nothing");
        assert!(!deep.takes_back(1611), "a position never committed");

        p.reset();
        assert_eq!(p.committed(), 0);
        p.append(0, 1).expect("rows again from 0");
        p.check_block(1).expect("a block with no gap");

        let mut whole = Positions::new(None).expect("no window");
        whole.skip(1).expect("a skip");
        whole.append(1, 8).expect("rows");
        assert_eq!((whole.slot(7), whole.ring_rows()), (7, 9));
        assert!(
            whole.check_block(9).is_err(),
            "the whole context keeps the gap"
        );
    }

    /// A context that starts late is one that starts at 0, moved: the same slots, rows and refusals at every
    /// position, over a window's edge and under cuts. Mutants: a slot or a row count from position 0 (a block
    /// reads slots no row filled), a cut allowed before the start, or to it, where no row is left and the next
    /// start would keep the layers' first slot.
    #[test]
    fn a_late_start_is_a_start_at_zero_moved() {
        for window in [None, Some(1), Some(4), Some(7)] {
            for from in [1u32, 5, 6, 4096] {
                let mut early = Positions::new(window).expect("a window");
                let mut late = early.clone();
                late.start(from).expect("nothing committed");
                assert!(late.check_block(from).is_err(), "no row yet");
                assert!(late.takes_back(from) == early.takes_back(0));
                for (n, back) in [(1, 0), (2, 1), (3, 2), (9, 4), (1, 0)] {
                    let p = early.committed();
                    early.append(p, n).expect("rows");
                    late.append(from + p, n).expect("rows");
                    let to = early.committed() - back;
                    assert_eq!(late.takes_back(from + to), early.takes_back(to));
                    early.cut(to).expect("a cut");
                    late.cut(from + to).expect("a cut");
                    assert_eq!(late.committed(), from + to);
                    assert_eq!(late.ring_rows(), early.ring_rows());
                    assert_eq!(late.slot(from + to), early.slot(to));
                    assert!(late.check_block(from + to).is_ok() && early.check_block(to).is_ok());
                }
                assert!(late.cut(from - 1).is_err(), "before the start");
                assert!(late.cut(from).is_err() && early.cut(0).is_err(), "to it");
                assert!(late.start(from).is_err(), "after rows");
                late.reset();
                assert_eq!((late.committed(), late.slot(0)), (0, 0));
            }
        }
    }

    /// The rule `DsparkBody::skip` starts the layers' context over by: after rows `0..appended`
    /// and a skip to `to` past them, every block the ring lets run reads from `to` on, so no
    /// row before the gap is read and starting the context over at the skip loses none. Rows
    /// are then appended one at a time well past a window. A check that let a block read across
    /// the gap turns this red.
    #[test]
    fn a_block_after_a_skip_reads_no_row_before_it() {
        for window in [None, Some(1), Some(4), Some(7), Some(64)] {
            for appended in 1u32..=12 {
                for gap in 1u32..=12 {
                    let mut p = Positions::new(window).expect("a window of 1 or more");
                    p.append(0, appended as usize).expect("rows from 0");
                    let to = appended + gap;
                    p.skip(to).expect("a skip forward");
                    let mut ran = 0;
                    for _ in 0..80 {
                        let c = p.committed();
                        if p.check_block(c).is_ok() {
                            ran += 1;
                            assert!(
                                p.seen_from() >= to as usize,
                                "window {window:?}, rows 0..{appended}, skip to {to}: a block \
                                 at {c} reads from {}",
                                p.seen_from()
                            );
                        }
                        p.append(c, 1).expect("a row");
                    }
                    // A window reaches past the gap within the 80 rows; the whole context
                    // never does.
                    assert_eq!(ran > 0, window.is_some(), "window {window:?}");
                }
            }
        }
    }

    /// The rows a block reads are the last `window` committed positions, or
    /// all of them with no window: counted out as the length of that range
    /// over every window and committed count around the fill point. A ring
    /// one row long or short at the fill point turns this red.
    #[test]
    fn ring_rows_are_the_last_window_positions() {
        for window in [None, Some(1), Some(2), Some(7), Some(8), Some(9), Some(64)] {
            for committed in 0u32..=80 {
                let mut p = Positions::new(window).expect("a window of 1 or more");
                if committed > 0 {
                    p.append(0, committed as usize).expect("rows from 0");
                }
                let kept = window.map_or(0, |w| (committed as usize).saturating_sub(w));
                assert_eq!(
                    p.ring_rows(),
                    committed as usize - kept,
                    "window {window:?}, {committed} committed"
                );
            }
        }
    }
}
