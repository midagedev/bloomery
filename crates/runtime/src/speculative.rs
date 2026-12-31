//! Drafts: a proposal of the next ids, verified by one pass of the target.
//!
//! A proposal holds 0 to [`Draft::WIDTH`] ids. None is one step of the
//! target, the plain pass's own call; `n` ids are one verify of `n + 1` rows,
//! dispatched by width ([`Window`]) so that a target's `verify::<R>` is
//! instantiated only for the widths its draft can ask.

use std::fmt;

use models::{BlockDraft, DraftSpec};

use crate::stores::PASS_ROWS;
use crate::{Advance, Committed, Plain, Target, Verify, Want};

/// Which hidden rows of the target a draft reads. The rows themselves — which
/// layers, how wide — are the draft file's and the target's to agree on at
/// load; this is only the kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TapNeed {
    /// The token history alone.
    None,
    /// The final hidden row before the head, per position (an MTP draft).
    Final,
    /// The rows entering the layers the draft names, per position (a block
    /// draft's target layers).
    Layers,
}

/// A target whose calls leave hidden rows a draft reads ([`TapNeed`]).
pub trait Tapped: Verify {
    /// Floats one position's tapped row holds.
    fn tap_width(&self) -> usize;

    /// The tapped rows of the last call's first `rows` positions, one
    /// [`Tapped::tap_width`] row each: a verify's rows, or a step's one.
    fn taps(&mut self, rows: usize) -> Result<&[f32], Self::Error>;
}

/// Where [`TappedPrompt::prompt_tapped`] hands its rows: the first position
/// they hold, then one tapped row a position.
pub type TapSink<'a, E> = &'a mut dyn FnMut(u32, &[f32]) -> Result<(), E>;

/// A target whose prompt calls hand a block draft its tapped rows.
pub trait TappedPrompt: Tapped {
    /// Tap the rows entering these layers from the next call on;
    /// [`Tapped::tap_width`] becomes `layers.len()` times the hidden width.
    /// A target whose taps are fixed at its open (a captured model) only
    /// checks that they are these layers. Refused by name past the target's
    /// layer count, or against fixed taps that differ.
    fn set_taps(&mut self, layers: &[usize]) -> Result<(), Self::Error>;

    /// [`Target::prompt`] with the tapped rows of the call's last `window`
    /// positions handed to `sink` (the first position they hold, then one
    /// row a position) as each batch or step finishes. The argmax after the
    /// last id.
    fn prompt_tapped(
        &mut self,
        ids: &[u32],
        window: usize,
        sink: TapSink<'_, Self::Error>,
    ) -> Result<u32, Self::Error>;
}

/// A source of proposals for a target `T`.
pub trait Draft<T: Verify> {
    /// The most ids a proposal holds; a verify of `n` of them runs `n + 1`
    /// rows, the token at the target's position first.
    const WIDTH: usize;

    /// What the draft reads of the target besides the tokens.
    const TAPS: TapNeed;

    /// Whether each id of a proposal is a walk of the draft's own after the
    /// one before it (a chain draft), so a proposal into less room than
    /// [`Draft::WIDTH`] stops at the room and runs only its walks. The width
    /// chooser hands such a draft the width it plans to verify; a draft that
    /// makes its whole proposal in one call (a block draft, a lookup) is
    /// handed its whole width, as every draft is by default.
    const CHAIN: bool = false;

    /// The most ids this draft proposes as it was opened: [`Draft::WIDTH`], or 1 to it where what the
    /// draft reads holds fewer (a block draft whose head reads a part of its block). Fixed for the
    /// draft's life: the width chooser is made for it, and no verify of more rows is captured.
    fn widest(&self) -> usize {
        Self::WIDTH
    }

    /// Holds when a proposal and the token before it fit one verify of `T`.
    /// [`Speculative`]'s pass reads it, so a draft wider than
    /// `T::WINDOW_ROWS − 1` fails to compile where it is driven.
    const FITS: () = assert!(
        Self::WIDTH >= 1 && Self::WIDTH < T::WINDOW_ROWS,
        "a draft's WIDTH + 1 rows must fit one verify window of the target (Verify::WINDOW_ROWS)"
    );

    /// Feed the prompt `ids` through `t` from where it stands, with whatever
    /// the draft takes of it; the argmax after the last id. A draft that reads
    /// only tokens takes nothing from the call: the target's own prompt.
    fn prompt(&mut self, t: &mut T, ids: &[u32]) -> Result<u32, T::Error> {
        Ok(t.prompt(ids, Want::Argmax)?.argmax())
    }

    /// Generation begins after `prompt`, whose argmax `first` is generated
    /// token 0. A generation is its own: `prompt` then `begin` start the draft
    /// over, and after `begin` it holds what this prompt call and `first` gave
    /// it and nothing of the positions before the call — a target that
    /// continues from earlier turns is drafted from this turn alone, which
    /// changes how many rows a pass keeps and never a token.
    fn begin(&mut self, t: &T, prompt: &[u32], first: u32) -> Result<(), T::Error>;

    /// Write up to [`Draft::WIDTH`] ids to follow `last`, the token at the
    /// target's position, into the front of `out` (`WIDTH` long, or for a
    /// [`Draft::CHAIN`] draft the room it is handed) and return how many: 0
    /// is no proposal, and the pass is then one step; `n` is a verify of
    /// `n + 1` rows. A draft may run its own program on the
    /// target's buffers, and leaves the target at the position it found it:
    /// a draft that moves it, or proposes more than `WIDTH` ids, is broken,
    /// and the pass panics by name.
    fn propose(&mut self, t: &mut T, last: u32, out: &mut [u32]) -> Result<usize, T::Error>;

    /// [`Draft::propose`] with each proposed id's own probability under the
    /// draft, written to the front of `p` (`out.len()` long at least) in the
    /// proposal's order: the id the draft most believes in and how much. A
    /// draft with no probabilities of its own reports certainty, `p` every
    /// 1 — the caller's calibration then carries the estimate alone. The
    /// default runs [`Draft::propose`] and reports certainty.
    fn propose_p(
        &mut self,
        t: &mut T,
        last: u32,
        out: &mut [u32],
        p: &mut [f32],
    ) -> Result<usize, T::Error> {
        let n = self.propose(t, last, out)?;
        if let Some(p) = p.get_mut(..n) {
            p.fill(1.0);
        }
        Ok(n)
    }

    /// The last proposal was never verified and never will be (the width
    /// chooser's shadow: scored against the target's own tokens only): a
    /// draft that kept anything of it — a window record, a pending
    /// probability — drops it here, so its next accept reads the window
    /// that ran. The default keeps nothing, so does nothing.
    fn unproposed(&mut self) {}

    /// A verify of `rows` rows is launched and none of its ids are read yet ([`Verify::verify_behind`]): work of the draft
    /// that takes every row as if it were kept goes behind it here, and [`Draft::accept`], which follows, takes the rest
    /// back. Not called by a target that has no such moment. The default does nothing.
    fn launched(&mut self, _t: &mut T, _rows: usize) -> Result<(), T::Error> {
        Ok(())
    }

    /// The verify of `rows` keeps its first `accepted` rows; `out` holds one
    /// id a row, the id the pass took at each kept row ([`Pick`]: the
    /// argmax on a greedy pass, the draw on a sampled one, the stream's id
    /// on a [`Forced`] one) and the argmax past them. Runs before [`Verify::commit`] takes the rest back, so the
    /// target's taps still hold every row. `rows` is the proposal's `n + 1`,
    /// fewer than `WIDTH + 1` when the draft proposed fewer.
    fn accept(
        &mut self,
        t: &mut T,
        rows: &[u32],
        out: &[u32],
        accepted: usize,
    ) -> Result<(), T::Error>;

    /// A pass with no proposal stepped `last`; the id it took after it is
    /// `next`.
    fn stepped(&mut self, t: &mut T, last: u32, next: u32) -> Result<(), T::Error>;

    /// [`Draft::stepped`] of a pass whose proposal was held back (the width
    /// chooser's cut of 0): the draft still takes in the position — a window it
    /// keeps cannot be rebuilt — but may queue the work, as long as its next
    /// [`Draft::propose`] sees every position before it. The default is
    /// [`Draft::stepped`].
    fn held(&mut self, t: &mut T, last: u32, next: u32) -> Result<(), T::Error> {
        self.stepped(t, last, next)
    }

    /// The pass about to run is a plain step of `last` at the target's
    /// position with no proposal: a draft whose waiting rows read the arena
    /// the step overwrites walks them now, before it runs. The width
    /// chooser's held pass reaches the target's step without a proposal of
    /// the draft's ([`Draft::held`]) and calls this first; a draft that
    /// keeps nothing waiting does nothing.
    fn before_plain(&mut self, _t: &mut T, _last: u32) -> Result<(), T::Error> {
        Ok(())
    }
}

/// The most rows a captured pass of any target runs. A target's own bound is
/// its [`Verify::MAX_ROWS`]: [`PASS_ROWS`] for most, up to this for one whose
/// verify reads each weight once for that many rows.
pub const CHAIN_ROWS: usize = 16;

/// The verify widths of a window of at most `M` rows, the rows of a proposal
/// of 1 to `M − 1` ids. A window of up to [`PASS_ROWS`] rows keys every
/// width 2 to `M`, each a captured pass, and one of [`CHAIN_ROWS`] those of
/// [`PASS_ROWS`] and every second width past them: a row more costs such a
/// pass little, and each width holds a graph and a head of its own. A wider
/// window ([`Window<24>`], [`Window<32>`]) keys the widths up to [`PASS_ROWS`]
/// and its own widest, which the target walks as one wide pass
/// ([`Verify::verify_wide`]): the widths between are not keyed.
/// [`Widths`] is implemented for these `M` and no other, so another window
/// does not compile.
#[derive(Clone, Copy, Debug)]
pub struct Window<const M: usize>;

/// What a caller does with a verify of `R` rows, `R` one width of a
/// [`Window`]: run it, or capture it.
pub trait Width {
    type Error;

    /// Act on the captured width `R`: 2 to [`CHAIN_ROWS`] rows.
    fn run<const R: usize>(&mut self) -> Result<(), Self::Error>;

    /// Act on the wide width `R`: more than [`CHAIN_ROWS`] rows, which the
    /// target walks as one pass and never captures.
    fn run_wide<const R: usize>(&mut self) -> Result<(), Self::Error>;
}

/// A window's widths, each an instance of [`Width::run`] or
/// [`Width::run_wide`] of its own.
#[diagnostic::on_unimplemented(
    message = "`{Self}`: a verify window holds 2 to `runtime::stores::PASS_ROWS` rows, `runtime::CHAIN_ROWS`, 24 or 32",
    label = "no window of this many rows"
)]
pub trait Widths {
    /// The window's widest pass.
    const ROWS: usize;

    /// `w` of every width the window keys, ascending: the captured ones by
    /// [`Width::run`], then the wide one by [`Width::run_wide`].
    fn each<W: Width>(w: &mut W) -> Result<(), W::Error>;

    /// `w` of the width `rows`; `None` when `rows` is not one of the window's.
    fn one<W: Width>(rows: usize, w: &mut W) -> Option<Result<(), W::Error>>;

    /// Whether `rows` is one of the window's widths: [`Widths::one`] asks
    /// the same, and the width chooser reads it to keep every pass it forces
    /// at a width the window runs.
    fn has(rows: usize) -> bool;

    /// The front ids of a proposal of `ids` that a pass of the window verifies: all of them where it
    /// keys that width, else as many as its widest width below; 0 for no proposal alone, every window
    /// keying 2 rows.
    #[must_use]
    fn front(ids: usize) -> usize {
        (1..=ids).rev().find(|&k| Self::has(k + 1)).unwrap_or(0)
    }
}

/// `Widths` for each window, its widths listed in full: the captured ones,
/// then after `|` the wide ones. An arm names only widths up to its own `M`;
/// a window wider than [`CHAIN_ROWS`] compiles for the targets whose
/// [`Verify::WINDOW_ROWS`] reaches `M` (the draft's [`Draft::FITS`]).
macro_rules! widths {
    ($($m:literal: $($r:literal)+ $(| $($w:literal)+)?;)+) => {$(
        const _: () = {
            assert!([$($r),+][0] == 2, "a window runs a proposal of one id");
            $(assert!($r <= CHAIN_ROWS && $r <= $m, "a captured width past the captured pass");)+
            $($(assert!(
                $w > CHAIN_ROWS && $w <= $m,
                "a wide width is past the captured pass and within its window"
            );)+)?
        };

        impl Widths for Window<$m> {
            const ROWS: usize = $m;

            fn each<W: Width>(w: &mut W) -> Result<(), W::Error> {
                $(w.run::<$r>()?;)+
                $($(w.run_wide::<$w>()?;)+)?
                Ok(())
            }

            fn one<W: Width>(rows: usize, w: &mut W) -> Option<Result<(), W::Error>> {
                match rows {
                    $($r => Some(w.run::<$r>()),)+
                    $($($w => Some(w.run_wide::<$w>()),)+)?
                    _ => None,
                }
            }

            fn has(rows: usize) -> bool {
                [$($r,)+ $($($w,)+)?].contains(&rows)
            }
        }
    )+

    /// Whether the window of `window` rows keys a verify of `rows` ([`Widths::has`]); `None` where no
    /// window holds `window` rows. The width chooser reads its own window's by it, from its draft's
    /// width.
    pub(crate) fn window_has(window: usize, rows: usize) -> Option<bool> {
        match window {
            $($m => Some(<Window<$m> as Widths>::has(rows)),)+
            _ => None,
        }
    }
    };
}

widths! {
    2: 2;
    3: 2 3;
    4: 2 3 4;
    5: 2 3 4 5;
    6: 2 3 4 5 6;
    7: 2 3 4 5 6 7;
    8: 2 3 4 5 6 7 8;
    16: 2 3 4 5 6 7 8 10 12 14 16;
    24: 2 3 4 5 6 7 8 | 24;
    32: 2 3 4 5 6 7 8 | 32;
}

/// The windows of a pass's own width and of the widest captured one.
const _: () = assert!(<Window<{ PASS_ROWS }> as Widths>::ROWS == PASS_ROWS);
const _: () = assert!(<Window<{ CHAIN_ROWS }> as Widths>::ROWS == CHAIN_ROWS);

/// A draft's proposals, verified in passes of at most `M` rows: `M` is the
/// draft's [`Draft::WIDTH`] + 1, which its pass checks at compile time.
#[derive(Debug)]
pub struct Speculative<D, const M: usize> {
    draft: D,
}

impl<D, const M: usize> Speculative<D, M> {
    /// Verify `draft`'s proposals in passes of `M` rows.
    pub fn new(draft: D) -> Speculative<D, M> {
        Speculative { draft }
    }

    /// The draft.
    pub fn draft(&self) -> &D {
        &self.draft
    }

    /// See [`Speculative::draft`].
    pub fn draft_mut(&mut self) -> &mut D {
        &mut self.draft
    }
}

/// The rows of a greedy verify that are kept: row 0 always, and row `r + 1`
/// while row `r`'s argmax is the proposal's id at `r + 1`. `rows` and `out`
/// have one entry a row; `rows` holds at least row 0 (an empty one panics).
/// [`kept_rows`] with no id that ends the answer.
pub fn accepted_rows(rows: &[u32], out: &[u32]) -> usize {
    kept_rows(rows, out, |_| false)
}

/// The rows of a greedy verify a window keeps: [`accepted_rows`]' rule,
/// stopped at the first row whose id ends the answer (`ends`,
/// [`crate::Verify::ends_answer`]) — that id is the window's last kept, the
/// row that would feed it is never run as a kept row, so the sequence an
/// answer leaves is its steps' (its last id never fed) wherever the window
/// reached.
pub fn kept_rows(rows: &[u32], out: &[u32], ends: impl Fn(u32) -> bool) -> usize {
    1 + rows[1..]
        .iter()
        .zip(out)
        .take_while(|&(d, o)| d == o && !ends(*o))
        .count()
}

/// One compact `(token_id, logit)` pair returned by [`RowLogits::row_best_pairs`].
pub type BestPair = (u32, f32);

/// Whether a window stops after row `r`, whose taken id is `id`: a row past
/// it is in the window (`rows`) and its id is not `id`, or `id` ends the
/// answer (`ends`, as [`kept_rows`]). The rule every window that takes its
/// ids row by row reads.
pub fn stops_after(rows: &[u32], r: usize, id: u32, ends: impl Fn(u32) -> bool) -> bool {
    rows.get(r + 1).is_some_and(|&d| d != id || ends(id))
}

/// A target that reads back the logits of its last call's rows.
pub trait RowLogits: Target {
    /// Row `r`'s logits (one a vocabulary id): a step's or a prompt call's
    /// row 0, or row `r` of a verify waiting for its commit. Refused by name
    /// for a row the call did not run, and for a row holding a NaN.
    fn row_logits(&mut self, r: usize) -> Result<&[f32], Self::Error>;

    /// Row `r` as a pick that reads only the row's best logits reads it: the
    /// target may keep its best logits in place and every other at -inf, a
    /// read of a few words in place of the row. Refused as
    /// [`RowLogits::row_logits`] refuses. The default is the whole row.
    fn row_best(&mut self, r: usize) -> Result<&[f32], Self::Error> {
        self.row_logits(r)
    }

    /// Row `r`'s best `(id, logit)` pairs, best first, when the target
    /// produces them directly without scattering into a vocabulary row.
    /// `None` (the default) asks the caller to read [`RowLogits::row_best`].
    fn row_best_pairs(&mut self, _r: usize) -> Result<Option<&[BestPair]>, Self::Error> {
        Ok(None)
    }
}

/// Which id a pass takes at each row it ran, asked row by row in position
/// order and never past the first row whose id is not the proposal's next.
pub trait Pick<T: Target> {
    /// The id taken at row `r` of `t`'s last call (a step's row 0, or row
    /// `r` of a verify waiting for its commit), whose argmax is `argmax`.
    fn pick(&mut self, t: &mut T, r: usize, argmax: u32) -> Result<u32, T::Error>;

    /// Whether the pass ends with the id just taken, whatever the proposal
    /// holds after it: that id is the pass's last kept, as one that ends the
    /// answer is ([`stops_after`]). Asked once after each pick. The default
    /// ends none.
    fn ends_pass(&mut self) -> bool {
        false
    }
}

/// The greedy pick: each row's argmax. It reads nothing back.
#[derive(Clone, Copy, Debug, Default)]
pub struct Argmax;

impl<T: Target> Pick<T> for Argmax {
    #[inline]
    fn pick(&mut self, _t: &mut T, _r: usize, argmax: u32) -> Result<u32, T::Error> {
        Ok(argmax)
    }
}

/// The greedy pick told to a closure: each row's argmax, handed to `hear`,
/// which says whether the pass ends with it ([`Pick::ends_pass`]). It reads
/// nothing back, so a verify that keeps no row's logits takes it too.
pub struct Told<F> {
    hear: F,
    ends: bool,
}

impl<F: FnMut(u32) -> bool> Told<F> {
    /// The pick told to `hear`.
    pub fn to(hear: F) -> Told<F> {
        Told { hear, ends: false }
    }
}

impl<T: Target, F: FnMut(u32) -> bool> Pick<T> for Told<F> {
    fn pick(&mut self, _t: &mut T, _r: usize, argmax: u32) -> Result<u32, T::Error> {
        self.ends = (self.hear)(argmax);
        Ok(argmax)
    }

    fn ends_pass(&mut self) -> bool {
        self.ends
    }
}

/// The sampled pick: each row's id drawn by the closure from that row's
/// logits ([`RowLogits::row_logits`]), one call a taken id.
pub struct Sample<F>(pub F);

impl<T: RowLogits, F: FnMut(&[f32]) -> u32> Pick<T> for Sample<F> {
    fn pick(&mut self, t: &mut T, r: usize, _argmax: u32) -> Result<u32, T::Error> {
        Ok((self.0)(t.row_logits(r)?))
    }
}

/// A row picker that takes the row's argmax unread where that is its pick
/// ([`BestPick::take_argmax`]), can draw directly from compact best
/// `(id, logit)` pairs ([`BestPick::pick_best`]) and falls back to a full
/// logits row ([`BestPick::pick_row`], [`BestPick::pick_whole`]). The caller asks
/// them in [`take_row`]'s order.
pub trait BestPick {
    /// Whether the next id is its row's argmax, no logit read: the caller
    /// takes it and tells the picker ([`BestPick::took`]). The default reads
    /// the row.
    fn takes_argmax(&self) -> bool {
        false
    }

    /// The row's argmax was taken as the next id. Called only while
    /// [`BestPick::takes_argmax`] holds.
    fn took(&mut self, argmax: u32) {
        let _ = argmax;
    }

    /// Whether the next id is `argmax`, its row's own, with no logit read; the
    /// picker has then taken it. The default is [`BestPick::takes_argmax`] and
    /// then [`BestPick::took`].
    fn take_argmax(&mut self, argmax: u32) -> bool {
        let takes = self.takes_argmax();
        if takes {
            self.took(argmax);
        }
        takes
    }

    /// Whether the pass ends with the id just taken ([`Pick::ends_pass`]).
    /// The default ends none.
    fn ends_pass(&mut self) -> bool {
        false
    }

    /// Draw an id from a full vocabulary-sized logits row.
    fn pick_row(&mut self, row: &[f32]) -> u32;

    /// Draw directly from compact best `(id, logit)` pairs (best first),
    /// returning `None` when a full row is needed.
    fn pick_best(&mut self, pairs: &[(u32, f32)]) -> Option<u32> {
        let _ = pairs;
        None
    }

    /// Whether the next id, which the row's best pairs did not decide, is drawn
    /// from the row whole ([`BestPick::pick_whole`]) and not from its best alone.
    /// The default draws from the best ([`BestPick::pick_row`]).
    fn reads_whole(&mut self) -> bool {
        false
    }

    /// Draw an id from a row the caller knows to be whole: every logit the
    /// target's. The default is [`BestPick::pick_row`].
    fn pick_whole(&mut self, row: &[f32]) -> u32 {
        self.pick_row(row)
    }
}

impl<F: FnMut(&[f32]) -> u32> BestPick for F {
    fn pick_row(&mut self, row: &[f32]) -> u32 {
        self(row)
    }
}

/// The reads of one row a call ran, each of that row and no other however many
/// of them [`take_row`] makes.
pub trait RowReads {
    /// Why a read is refused.
    type Error;

    /// Every logit of the row ([`RowLogits::row_logits`]).
    fn whole(&mut self) -> Result<&[f32], Self::Error>;

    /// The row's best logits in place, every other id at -inf, or the whole row
    /// ([`RowLogits::row_best`]).
    fn best(&mut self) -> Result<&[f32], Self::Error>;

    /// The row's best pairs, where the caller has them
    /// ([`RowLogits::row_best_pairs`]).
    fn pairs(&mut self) -> Result<Option<&[BestPair]>, Self::Error>;
}

/// The id `draw` takes at a row whose argmax is `argmax`, from as little of the
/// row as it needs, the one order every pass asks it in. A row whose argmax the
/// draw takes ([`BestPick::take_argmax`]) is not read. Of any other a draw that
/// reads only its `best` logits is handed the compact pairs
/// ([`RowReads::pairs`]); where there are none or it declines them, the same row
/// whole if its id needs that ([`BestPick::reads_whole`]), else the row's best
/// ([`RowReads::best`]). A draw that reads its rows whole is handed each so.
pub fn take_row<R: RowReads, P: BestPick + ?Sized>(
    draw: &mut P,
    best: bool,
    argmax: u32,
    row: &mut R,
) -> Result<u32, R::Error> {
    if draw.take_argmax(argmax) {
        return Ok(argmax);
    }
    if best {
        if let Some(pairs) = row.pairs()?
            && let Some(id) = draw.pick_best(pairs)
        {
            return Ok(id);
        }
        if !draw.reads_whole() {
            return Ok(draw.pick_row(row.best()?));
        }
    }
    Ok(draw.pick_whole(row.whole()?))
}

/// Row `r` of a target's last call.
struct RowOf<'a, T> {
    t: &'a mut T,
    r: usize,
}

impl<T: RowLogits> RowReads for RowOf<'_, T> {
    type Error = T::Error;

    fn whole(&mut self) -> Result<&[f32], T::Error> {
        self.t.row_logits(self.r)
    }

    fn best(&mut self) -> Result<&[f32], T::Error> {
        self.t.row_best(self.r)
    }

    fn pairs(&mut self) -> Result<Option<&[BestPair]>, T::Error> {
        self.t.row_best_pairs(self.r)
    }
}

/// The pick of a request's draw ([`take_row`]), `best` whether it reads only a
/// row's best logits.
pub struct Drawn<'a, P: BestPick + ?Sized> {
    pub draw: &'a mut P,
    pub best: bool,
}

impl<T: RowLogits, P: BestPick + ?Sized> Pick<T> for Drawn<'_, P> {
    fn pick(&mut self, t: &mut T, r: usize, argmax: u32) -> Result<u32, T::Error> {
        take_row(self.draw, self.best, argmax, &mut RowOf { t, r })
    }

    fn ends_pass(&mut self) -> bool {
        self.draw.ends_pass()
    }
}

/// A [`Forced`] stream asked for an id past its end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Exhausted {
    /// The ids the stream held.
    pub ids: usize,
}

impl fmt::Display for Exhausted {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "the forced id stream holds {} ids and a pass took one more",
            self.ids
        )
    }
}

impl std::error::Error for Exhausted {}

/// The forced pick: each row's id is the next of a fixed stream, whatever the
/// row's argmax. A draft's proposal is then kept exactly while it matches the
/// stream, so a drafted run and a plain run take one id stream and differ in
/// the passes they run. The verify rows past the first mismatch still run
/// and are taken back. A stream that runs out is an [`Exhausted`], which
/// `fail` makes the target's own error (as [`Sample`]'s closure is the
/// target's draw); no default id is ever taken.
pub struct Forced<'a, F> {
    ids: &'a [u32],
    cursor: usize,
    fail: F,
}

impl<'a, F> Forced<'a, F> {
    /// The pick over `ids`, none taken yet.
    pub fn new(ids: &'a [u32], fail: F) -> Forced<'a, F> {
        Forced {
            ids,
            cursor: 0,
            fail,
        }
    }

    /// The next id of the stream, then the cursor one on: the one owner of
    /// the cursor, for the pick and for a loop that has no [`Target`].
    pub fn take(&mut self) -> Result<u32, Exhausted> {
        let id = *self.ids.get(self.cursor).ok_or(Exhausted {
            ids: self.ids.len(),
        })?;
        self.cursor += 1;
        Ok(id)
    }

    /// The ids taken so far.
    pub fn taken(&self) -> usize {
        self.cursor
    }
}

impl<T: Target, F: FnMut(Exhausted) -> T::Error> Pick<T> for Forced<'_, F> {
    fn pick(&mut self, _t: &mut T, _r: usize, _argmax: u32) -> Result<u32, T::Error> {
        self.take().map_err(&mut self.fail)
    }
}

/// A line of an id file that is no id.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NotAnId {
    /// The line's number in the file, counted from 1.
    pub line: usize,
    pub text: String,
}

impl fmt::Display for NotAnId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "line {} ({:?}) is no id", self.line, self.text)
    }
}

impl std::error::Error for NotAnId {}

/// The ids of `text`, one a line, from the line `from` on (counted from 0;
/// the lines before it are not read): the stream a [`Forced`] pick takes.
pub fn ids_from(text: &str, from: usize) -> Result<Vec<u32>, NotAnId> {
    text.lines()
        .enumerate()
        .skip(from)
        .map(|(i, l)| {
            l.parse().map_err(|_| NotAnId {
                line: i + 1,
                text: l.to_string(),
            })
        })
        .collect()
}

/// An [`Advance`] whose pass takes its ids by any [`Pick`], not only the
/// argmax: [`Plain`] and [`Speculative`].
pub trait Picking<T: Target>: Advance<T> {
    /// [`Advance::pass`] with the ids taken by `pick`, one call a row.
    fn pass_with<P: Pick<T>>(
        &mut self,
        t: &mut T,
        last: u32,
        pick: &mut P,
        out: &mut Vec<u32>,
    ) -> Result<Committed, T::Error>;
}

impl<T: Target> Picking<T> for Plain {
    fn pass_with<P: Pick<T>>(
        &mut self,
        t: &mut T,
        last: u32,
        pick: &mut P,
        out: &mut Vec<u32>,
    ) -> Result<Committed, T::Error> {
        let pos = t.pos();
        let argmax = t.step(last, Want::Argmax)?.argmax();
        out.push(pick.pick(t, 0, argmax)?);
        Ok(Committed {
            pos,
            kept: 1,
            rows: 1,
            proposed: false,
        })
    }
}

impl<T: Verify, D: Draft<T>, const M: usize> Picking<T> for Speculative<D, M>
where
    Window<M>: Widths,
{
    fn pass_with<P: Pick<T>>(
        &mut self,
        t: &mut T,
        last: u32,
        pick: &mut P,
        out: &mut Vec<u32>,
    ) -> Result<Committed, T::Error> {
        self.pass_picking(t, last, pick, out)
    }
}

/// An advance driven by a pick of its own: [`generate`](crate::generate)
/// over it takes every id the pick gives, the passes' and, through
/// [`Picked::first`], generated token 0's.
pub struct Picked<'a, A, P> {
    advance: &'a mut A,
    pick: P,
}

impl<'a, A, P> Picked<'a, A, P> {
    /// `advance`, its ids taken by `pick`.
    pub fn new(advance: &'a mut A, pick: P) -> Picked<'a, A, P> {
        Picked { advance, pick }
    }

    /// The pick, for what it counts.
    pub fn pick(&self) -> &P {
        &self.pick
    }

    /// Generated token 0: the prompt call's `argmax`, taken by the pick as
    /// every later id is; pass it to [`generate`](crate::generate) as `first`.
    pub fn first<T: Target>(&mut self, t: &mut T, argmax: u32) -> Result<u32, T::Error>
    where
        P: Pick<T>,
    {
        self.pick.pick(t, 0, argmax)
    }
}

impl<T: Target, A: Picking<T>, P: Pick<T>> Advance<T> for Picked<'_, A, P> {
    const ROWS: usize = <A as Advance<T>>::ROWS;

    fn prompt(&mut self, t: &mut T, ids: &[u32]) -> Result<u32, T::Error> {
        self.advance.prompt(t, ids)
    }

    fn begin(&mut self, t: &T, prompt: &[u32], first: u32) -> Result<(), T::Error> {
        self.advance.begin(t, prompt, first)
    }

    fn pass(&mut self, t: &mut T, last: u32, out: &mut Vec<u32>) -> Result<Committed, T::Error> {
        self.advance.pass_with(t, last, &mut self.pick, out)
    }
}

/// One verify of the proposal in `rows`, [`Width::run`] at the proposal's
/// width: each row's id taken by `pick` in position order, the rows through
/// the first whose id is not the proposal's next, or ends the answer
/// ([`stops_after`]) or the pass ([`Pick::ends_pass`]), kept, the draft
/// hearing of them before the rest is taken back.
struct VerifyRows<'a, T, D, P> {
    t: &'a mut T,
    draft: &'a mut D,
    pick: &'a mut P,
    /// The token at the target's position, then the proposal; at least the
    /// width's rows.
    rows: &'a [u32],
    out: &'a mut Vec<u32>,
    kept: usize,
}

impl<T: Verify, D: Draft<T>, P: Pick<T>> Width for VerifyRows<'_, T, D, P> {
    type Error = T::Error;

    fn run<const R: usize>(&mut self) -> Result<(), T::Error> {
        let rows: [u32; R] = self.rows[..R]
            .try_into()
            .expect("a slice of R ids is an array of R");
        let draft = &mut *self.draft;
        let argmax = self.t.verify_behind(rows, &mut |t| draft.launched(t, R))?;
        self.keep(rows, argmax)
    }

    fn run_wide<const R: usize>(&mut self) -> Result<(), T::Error> {
        let rows: [u32; R] = self.rows[..R]
            .try_into()
            .expect("a slice of R ids is an array of R");
        let argmax = self.t.verify_wide(rows)?;
        self.keep(rows, argmax)
    }
}

impl<T: Verify, D: Draft<T>, P: Pick<T>> VerifyRows<'_, T, D, P> {
    /// The verify of `rows` ran and gave each row's `argmax`: the rows kept
    /// are taken, the draft told, the rest taken back.
    fn keep<const R: usize>(&mut self, rows: [u32; R], argmax: [u32; R]) -> Result<(), T::Error> {
        let mut taken = argmax;
        let mut kept = R;
        for (r, (id, &a)) in taken.iter_mut().zip(&argmax).enumerate() {
            *id = self.pick.pick(self.t, r, a)?;
            let ends = self.pick.ends_pass();
            if ends || stops_after(&rows, r, *id, |i| self.t.ends_answer(i)) {
                kept = r + 1;
                break;
            }
        }
        self.draft.accept(self.t, &rows, &taken, kept)?;
        self.t.commit(kept)?;
        self.out.extend_from_slice(&taken[..kept]);
        self.kept = kept;
        Ok(())
    }
}

impl<T: Verify, D: Draft<T>, const M: usize> Advance<T> for Speculative<D, M>
where
    Window<M>: Widths,
{
    const ROWS: usize = M;

    fn prompt(&mut self, t: &mut T, ids: &[u32]) -> Result<u32, T::Error> {
        self.draft.prompt(t, ids)
    }

    fn begin(&mut self, t: &T, prompt: &[u32], first: u32) -> Result<(), T::Error> {
        self.draft.begin(t, prompt, first)
    }

    /// Propose, verify the `n` ids behind `last` in one pass of `n + 1`
    /// rows, keep the rows the target agrees with, the draft hearing of them
    /// before the rest is taken back; with no proposal, one step: the greedy
    /// pass, [`Speculative::pass_picking`] by [`Argmax`].
    ///
    /// # Panics
    ///
    /// As [`Speculative::pass_picking`].
    fn pass(&mut self, t: &mut T, last: u32, out: &mut Vec<u32>) -> Result<Committed, T::Error> {
        self.pass_picking(t, last, &mut Argmax, out)
    }
}

impl<D, const M: usize> Speculative<D, M>
where
    Window<M>: Widths,
{
    /// One pass whose ids `pick` takes, by llama.cpp's
    /// `common_sampler_sample_and_accept_n`: propose `n` ids behind `last`
    /// and verify them in one pass of `n + 1` rows; then, row by row in
    /// position order, the id `pick` takes is appended to `out`, until the
    /// first that is not the proposal's next id or that ends the pass
    /// ([`Pick::ends_pass`]), or the last row. Those rows
    /// are kept, the draft hearing of the taken ids before the rest is taken
    /// back. A proposal of a width the window does not key is verified up to
    /// the widest it does ([`Widths::front`]), and the draft hears of those
    /// rows alone. With no proposal, one step and its row's id. Each row is picked
    /// once, before the draft hears of it.
    ///
    /// # Panics
    ///
    /// When the draft proposes more than its [`Draft::WIDTH`] ids, or moves
    /// the target's position.
    pub fn pass_picking<T: Verify, P: Pick<T>>(
        &mut self,
        t: &mut T,
        last: u32,
        pick: &mut P,
        out: &mut Vec<u32>,
    ) -> Result<Committed, T::Error>
    where
        D: Draft<T>,
    {
        let () = D::FITS;
        const {
            assert!(
                M == D::WIDTH + 1,
                "Speculative<D, M> verifies D::WIDTH + 1 rows"
            );
        }
        let pos = t.pos();
        let mut rows = [0u32; M];
        rows[0] = last;
        let n = self.draft.propose(t, last, &mut rows[1..])?;
        let now = t.pos();
        assert!(
            now == pos,
            "a draft's proposal moved the target from position {pos} to {now}"
        );
        assert!(
            n < M,
            "a draft of width {} proposed {n} ids: a window of {M} rows holds {} of them",
            D::WIDTH,
            M - 1
        );
        let n = Window::<M>::front(n);
        if n == 0 {
            let argmax = t.step(last, Want::Argmax)?.argmax();
            let next = pick.pick(t, 0, argmax)?;
            self.draft.stepped(t, last, next)?;
            out.push(next);
            return Ok(Committed {
                pos,
                kept: 1,
                rows: 1,
                proposed: false,
            });
        }
        let mut v = VerifyRows {
            t,
            draft: &mut self.draft,
            pick,
            rows: &rows,
            out,
            kept: 0,
        };
        let Some(ran) = Window::<M>::one(n + 1, &mut v) else {
            unreachable!("a window of {M} rows keys the {} it named", n + 1);
        };
        ran?;
        Ok(Committed {
            pos,
            kept: v.kept,
            rows: n + 1,
            proposed: true,
        })
    }
}

/// The program a draft's description is driven by, by its kind.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Program<'a> {
    /// A block draft on a card of its own, fed the target's layer taps.
    Block(&'a BlockDraft),
}

/// A draft kind whose program is not built: refused by name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NotBuilt {
    /// The kind, as the description names it.
    pub kind: &'static str,
}

impl fmt::Display for NotBuilt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "the {} draft program is not built yet", self.kind)
    }
}

impl std::error::Error for NotBuilt {}

/// The program `spec` is driven by: a block draft's, and a next-token
/// (MTP) draft refused by name.
pub fn program(spec: &DraftSpec) -> Result<Program<'_>, NotBuilt> {
    match spec {
        DraftSpec::Block(b) => Ok(Program::Block(b)),
        DraftSpec::Mtp(_) => Err(NotBuilt { kind: "MTP" }),
    }
}

#[cfg(test)]
mod tests {
    use super::{
        NotBuilt, Program, Width, Widths, Window, accepted_rows, kept_rows, program, stops_after,
    };
    use crate::mock::{Call, Mock, MockError, Quiet};
    use crate::{
        Advance, Argmax, Committed, Draft, Forced, GenOutcome, Lookup, Out, PassSink, Picked,
        Picking, Plain, RowLogits, Sample, Speculative, Stop, StopReason, TapNeed, Verify, Want,
        generate, ids_from,
    };

    /// Row 0 always; then while the argmax of row r is row r + 1's id.
    #[test]
    fn accepted_rows_arithmetic() {
        assert_eq!(accepted_rows(&[5, 7], &[7, 3]), 2);
        assert_eq!(accepted_rows(&[5, 7], &[8, 3]), 1);
        assert_eq!(accepted_rows(&[5, 7, 9, 2], &[7, 9, 1, 4]), 3);
        assert_eq!(accepted_rows(&[5, 7, 9, 2], &[7, 9, 2, 4]), 4);
        assert_eq!(accepted_rows(&[5, 7, 9, 2], &[6, 9, 2, 4]), 1);
    }

    /// A window keeps no row past an id that ends the answer: the proposal
    /// `[5, 7, 9, 2]` accepted whole by the argmax `[7, 9, 2, 4]` keeps its
    /// four rows, but with 9 an end id the row of 9 is past the answer, so
    /// two rows are kept (5 and 7; 9 the last id taken, never fed), as
    /// [`stops_after`] stops after row 1. An end id at the last row changes
    /// nothing; one that is not taken changes nothing. Mutant: `kept_rows`
    /// without its `ends` test keeps four.
    #[test]
    fn a_window_keeps_no_row_past_an_end_id() {
        let ends = |id| id == 9;
        assert_eq!(kept_rows(&[5, 7, 9, 2], &[7, 9, 2, 4], ends), 2);
        assert_eq!(kept_rows(&[5, 7, 9, 2], &[7, 9, 2, 4], |_| false), 4);
        assert_eq!(kept_rows(&[5, 7, 9], &[7, 3, 9], ends), 2);
        assert_eq!(kept_rows(&[5, 7, 2], &[7, 2, 9], ends), 3);
        assert_eq!(kept_rows(&[5, 9, 2], &[9, 2, 4], ends), 1);
        assert!(stops_after(&[5, 7, 9, 2], 1, 9, ends));
        assert!(!stops_after(&[5, 7, 9, 2], 0, 7, ends));
        assert!(stops_after(&[5, 7, 9, 2], 0, 8, ends));
        assert!(
            !stops_after(&[5, 7, 9], 2, 9, ends),
            "the last row: nothing past it"
        );
    }

    /// Lossless: the lookup's passes emit the plain run's tokens, and every
    /// kept token is the target's own argmax at its position.
    #[test]
    fn lookup_emits_the_plain_tokens() {
        let prompt = [1, 2, 3, 1, 2];
        let stop = Stop::new(60, 1000).unwrap();
        let plain = run(&mut Plain, &prompt, &stop);
        let mut spec = Speculative::<Lookup, 2>::new(Lookup::new());
        let drafted = run(&mut spec, &prompt, &stop);
        assert_eq!(plain.0.stop, StopReason::Length);
        assert_eq!(drafted.0.tokens[..60], plain.0.tokens[..]);
        assert!(drafted.0.tokens.len() <= 61);
        // Both branches ran: some proposals kept, some taken back.
        let verifies = drafted
            .1
            .iter()
            .filter(|c| matches!(c, Call::Verify(..)))
            .count();
        let commits: Vec<usize> = drafted
            .1
            .iter()
            .filter_map(|c| match c {
                Call::Commit(k) => Some(*k),
                _ => None,
            })
            .collect();
        assert_eq!(commits.len(), verifies);
        assert!(commits.contains(&1) && commits.contains(&2), "{commits:?}");
    }

    /// Only kept tokens enter the lookup's context: after the run it holds
    /// the prompt and exactly the tokens the passes kept.
    #[test]
    fn lookup_context_is_the_kept_tokens() {
        let prompt = [4, 4, 1, 2, 4];
        let stop = Stop::new(40, 1000).unwrap();
        let mut spec = Speculative::<Lookup, 2>::new(Lookup::new());
        let (out, _) = run(&mut spec, &prompt, &stop);
        let want: Vec<u32> = prompt.iter().copied().chain(out.tokens).collect();
        assert_eq!(spec.draft().context(), &want[..]);
    }

    /// A rejected row is taken back: the target stands one position past
    /// each kept token, and the commit follows every verify at once.
    #[test]
    fn reject_takes_the_row_back() {
        let prompt = [1, 2, 3, 1, 2];
        let stop = Stop::new(50, 1000).unwrap();
        let mut spec = Speculative::<Lookup, 2>::new(Lookup::new());
        let (out, calls) = run(&mut spec, &prompt, &stop);
        let mut pos = prompt.len();
        for c in &calls[1..] {
            match *c {
                Call::Step(p) => {
                    assert_eq!(p as usize, pos);
                    pos += 1;
                }
                Call::Verify(p, m) => {
                    assert_eq!(p as usize, pos);
                    pos += m;
                }
                Call::Commit(k) => pos = pos - 2 + k,
                Call::Prompt(..) => panic!("a second prompt call"),
            }
        }
        // Every kept token after token 0 advanced one position.
        assert_eq!(pos, prompt.len() + out.tokens.len() - 1);
        for w in calls.windows(2) {
            if matches!(w[0], Call::Verify(..)) {
                assert!(matches!(w[1], Call::Commit(_)), "{w:?}");
            }
        }
    }

    /// A failed prompt call is returned once, not fed again: the advance
    /// makes one call and passes the error on.
    #[test]
    fn failed_prompt_is_not_refed() {
        let mut t = Mock::new().fail_prompt();
        assert!(Plain.prompt(&mut t, &[1, 2, 3]).is_err());
        assert_eq!(t.calls(), &[Call::Prompt(0, 3)]);
        let mut t = Mock::new().fail_prompt();
        let mut spec = Speculative::<Lookup, 2>::new(Lookup::new());
        assert!(spec.prompt(&mut t, &[1, 2, 3]).is_err());
        assert_eq!(t.calls(), &[Call::Prompt(0, 3)]);
    }

    /// A pass that fails ends the loop: no call after it.
    #[test]
    fn failed_pass_ends_the_loop() {
        let mut t = Mock::new().fail_at(9);
        let first = Plain.prompt(&mut t, &[1, 2, 3]).unwrap();
        let stop = Stop::new(50, 1000).unwrap();
        let r = generate(&mut t, &mut Plain, &[1, 2, 3], first, &stop, &mut Quiet);
        assert!(r.is_err());
        assert_eq!(t.calls().last(), Some(&Call::Step(9)));
        assert_eq!(t.pos(), 9);
    }

    /// An end-of-generation id kept at a pass's first row ends the
    /// generation there: the tokens stop at it, as the plain run's do.
    #[test]
    fn eog_inside_a_pass_ends_it() {
        let prompt = [1, 2, 3, 1, 2];
        let (plain, _) = run(&mut Plain, &prompt, &Stop::new(60, 1000).unwrap());
        // Every oracle pass keeps two rows, tokens 2k + 1 and 2k + 2: an id
        // first seen at an odd index is kept one row before its pass's end.
        let t = &plain.tokens;
        let (j, eog) = (1..t.len())
            .step_by(2)
            .map(|j| (j, t[j]))
            .find(|&(j, id)| !t[..j].contains(&id))
            .expect("an id first seen at an odd index");
        let stop = Stop::new(60, 1000).unwrap().with_eog(&[eog]);
        let (want, _) = run(&mut Plain, &prompt, &stop);
        assert_eq!((want.stop, want.tokens.len()), (StopReason::Eog, j + 1));
        let mut spec = Speculative::<Oracle, 2>::new(Oracle);
        let (got, calls) = run(&mut spec, &prompt, &stop);
        assert!(calls.contains(&Call::Commit(2)), "{calls:?}");
        assert_eq!(got.stop, StopReason::Eog);
        assert_eq!(got.tokens, want.tokens);
    }

    /// A pass whose rows would pass the caches' end is not run: the
    /// generation stops at the context, where the plain loop stops one
    /// position later.
    #[test]
    fn a_pass_past_the_context_is_not_run() {
        let prompt = [1, 2, 3, 1, 2];
        let stop = Stop::new(1000, 20).unwrap();
        let mut t = Mock::new().with_ctx(20);
        let mut spec = Speculative::<Oracle, 2>::new(Oracle);
        let first = spec.prompt(&mut t, &prompt).unwrap();
        let out = generate(&mut t, &mut spec, &prompt, first, &stop, &mut Quiet)
            .expect("the loop stops before the target refuses");
        assert_eq!((out.stop, t.pos()), (StopReason::Ctx, 19));
        let mut t = Mock::new().with_ctx(20);
        let first = Plain.prompt(&mut t, &prompt).unwrap();
        let out = generate(&mut t, &mut Plain, &prompt, first, &stop, &mut Quiet).unwrap();
        assert_eq!((out.stop, t.pos()), (StopReason::Ctx, 20));
    }

    /// A new prompt starts the lookup over: after a reset target's second
    /// generation its context is that generation's prompt and kept tokens.
    #[test]
    fn a_new_prompt_starts_the_lookup_over() {
        let stop = Stop::new(30, 1000).unwrap();
        let mut t = Mock::new();
        let mut spec = Speculative::<Lookup, 2>::new(Lookup::new());
        for prompt in [[4, 4, 1, 2, 4], [3, 0, 3, 1, 1]] {
            t.reset().unwrap();
            let first = spec.prompt(&mut t, &prompt).unwrap();
            let out = generate(&mut t, &mut spec, &prompt, first, &stop, &mut Quiet).unwrap();
            let want: Vec<u32> = prompt.iter().copied().chain(out.tokens).collect();
            assert_eq!(spec.draft().context(), &want[..]);
        }
    }

    /// A draft that proposes the mock's own next token: every pass verifies
    /// two rows and keeps both.
    struct Oracle;

    impl Draft<Mock> for Oracle {
        const WIDTH: usize = 1;
        const TAPS: TapNeed = TapNeed::None;

        fn begin(&mut self, _t: &Mock, _prompt: &[u32], _first: u32) -> Result<(), MockError> {
            Ok(())
        }

        fn propose(
            &mut self,
            t: &mut Mock,
            last: u32,
            out: &mut [u32],
        ) -> Result<usize, MockError> {
            out[0] = t.next_after(last);
            Ok(1)
        }

        fn accept(
            &mut self,
            _t: &mut Mock,
            _rows: &[u32],
            _out: &[u32],
            _accepted: usize,
        ) -> Result<(), MockError> {
            Ok(())
        }

        fn stepped(&mut self, _t: &mut Mock, _last: u32, _next: u32) -> Result<(), MockError> {
            Ok(())
        }
    }

    /// A draft of width 3 whose proposals hold, pass by pass, the counts of
    /// `plan` in turn: the target's own next token first, then ids the
    /// target may or may not agree with.
    struct Scripted {
        plan: Vec<usize>,
        next: usize,
        stepped: usize,
    }

    impl Scripted {
        fn new(plan: &[usize]) -> Scripted {
            Scripted {
                plan: plan.to_vec(),
                next: 0,
                stepped: 0,
            }
        }
    }

    impl Draft<Mock> for Scripted {
        const WIDTH: usize = 3;
        const TAPS: TapNeed = TapNeed::None;

        fn begin(&mut self, _t: &Mock, _prompt: &[u32], _first: u32) -> Result<(), MockError> {
            Ok(())
        }

        fn propose(
            &mut self,
            t: &mut Mock,
            last: u32,
            out: &mut [u32],
        ) -> Result<usize, MockError> {
            let n = self.plan[self.next % self.plan.len()];
            self.next += 1;
            let first = t.next_after(last);
            for (i, o) in out.iter_mut().enumerate().take(n) {
                *o = (first + u32::try_from(i).unwrap()) % 5;
            }
            Ok(n)
        }

        fn accept(
            &mut self,
            _t: &mut Mock,
            _rows: &[u32],
            _out: &[u32],
            _accepted: usize,
        ) -> Result<(), MockError> {
            Ok(())
        }

        fn stepped(&mut self, _t: &mut Mock, _last: u32, _next: u32) -> Result<(), MockError> {
            self.stepped += 1;
            Ok(())
        }
    }

    /// A draft of width 3 whose proposals are the target's own greedy ids
    /// after `last`, counts by `plan` in turn, that keeps every id it hears:
    /// each accept's kept ids and each step's next, and how many windows it
    /// heard kept whole and cut short.
    struct Heard {
        plan: Vec<usize>,
        next: usize,
        heard: Vec<u32>,
        whole: usize,
        cut: usize,
        /// Each accept's rows (the token at the target's position, then the
        /// proposal) and the rows it kept.
        accepts: Vec<(Vec<u32>, usize)>,
        /// The rows of a launched verify no accept has followed, and how many accepts followed one of their rows.
        launched: Option<usize>,
        behind: usize,
    }

    impl Heard {
        fn new(plan: &[usize]) -> Heard {
            Heard {
                plan: plan.to_vec(),
                next: 0,
                heard: Vec::new(),
                whole: 0,
                cut: 0,
                accepts: Vec::new(),
                launched: None,
                behind: 0,
            }
        }
    }

    impl Draft<Mock> for Heard {
        const WIDTH: usize = 3;
        const TAPS: TapNeed = TapNeed::None;

        fn begin(&mut self, _t: &Mock, _prompt: &[u32], _first: u32) -> Result<(), MockError> {
            Ok(())
        }

        fn propose(
            &mut self,
            t: &mut Mock,
            last: u32,
            out: &mut [u32],
        ) -> Result<usize, MockError> {
            let n = self.plan[self.next % self.plan.len()];
            self.next += 1;
            out[..n].copy_from_slice(&t.greedy_after(last, n));
            Ok(n)
        }

        fn launched(&mut self, _t: &mut Mock, rows: usize) -> Result<(), MockError> {
            assert_eq!(self.launched.replace(rows), None, "a launch heard twice");
            Ok(())
        }

        fn accept(
            &mut self,
            _t: &mut Mock,
            rows: &[u32],
            out: &[u32],
            accepted: usize,
        ) -> Result<(), MockError> {
            self.behind += usize::from(self.launched.take() == Some(rows.len()));
            self.heard.extend_from_slice(&out[..accepted]);
            self.accepts.push((rows.to_vec(), accepted));
            if accepted == rows.len() {
                self.whole += 1;
            } else {
                self.cut += 1;
            }
            Ok(())
        }

        fn stepped(&mut self, _t: &mut Mock, _last: u32, next: u32) -> Result<(), MockError> {
            self.heard.push(next);
            Ok(())
        }
    }

    /// One seeded draw from `row` at temperature 0.8, a repeat of the
    /// history's last id held back by 0.5, so a draw reads the ids before it:
    /// xorshift, one step of the generator a call.
    fn draw(rng: &mut u64, row: &[f32], history: &[u32]) -> u32 {
        *rng ^= *rng << 13;
        *rng ^= *rng >> 7;
        *rng ^= *rng << 17;
        let u = (*rng >> 40) as f32 / (1u64 << 24) as f32;
        let last = history.last().copied();
        let w: Vec<f32> = (0u32..)
            .zip(row)
            .map(|(v, &l)| ((l - if Some(v) == last { 0.5 } else { 0.0 }) / 0.8).exp())
            .collect();
        let total: f32 = w.iter().sum();
        let mut acc = 0.0;
        for (v, &x) in (0u32..).zip(&w) {
            acc += x / total;
            if u < acc {
                return v;
            }
        }
        u32::try_from(w.len() - 1).unwrap()
    }

    /// The generator's state for `seed`: never the fixed point 0.
    fn rng_of(seed: u64) -> u64 {
        seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1
    }

    /// The prompt's row's draw, then plain steps, each step's row drawn,
    /// until `n` ids.
    fn plain_sampled(prompt: &[u32], seed: u64, n: usize) -> Vec<u32> {
        let mut t = Mock::new();
        let mut rng = rng_of(seed);
        let mut ids = Vec::new();
        t.prompt(prompt, Want::Argmax).unwrap();
        while ids.len() < n {
            if let Some(&last) = ids.last() {
                t.step(last, Want::Argmax).unwrap();
            }
            let id = draw(&mut rng, t.row_logits(0).unwrap(), &ids);
            ids.push(id);
        }
        ids
    }

    /// The prompt's row's draw, then sampled passes of `spec` until `n` ids
    /// at least: the ids, the draws made, and the target.
    fn drafted_sampled<D: Draft<Mock>, const M: usize>(
        spec: &mut Speculative<D, M>,
        prompt: &[u32],
        seed: u64,
        n: usize,
    ) -> (Vec<u32>, usize, Mock)
    where
        Window<M>: Widths,
    {
        let mut t = Mock::new();
        let mut rng = rng_of(seed);
        let mut ids = Vec::new();
        spec.prompt(&mut t, prompt).unwrap();
        let first = draw(&mut rng, t.row_logits(0).unwrap(), &ids);
        ids.push(first);
        spec.begin(&t, prompt, first).unwrap();
        let mut draws = 1;
        while ids.len() < n {
            let (from, last) = (ids.len(), ids[ids.len() - 1]);
            let mut out = Vec::new();
            let mut pick = Sample(|row: &[f32]| {
                draws += 1;
                let id = draw(&mut rng, row, &ids);
                ids.push(id);
                id
            });
            spec.pass_picking(&mut t, last, &mut pick, &mut out)
                .unwrap();
            assert_eq!(out, ids[from..], "a pass's ids are the ones it took");
        }
        (ids, draws, t)
    }

    /// Identity: over many seeds, sampled passes take the ids plain sampled
    /// steps take, one draw a taken id, with windows both kept whole and
    /// cut short at a draw that is not the proposal's id.
    #[test]
    fn a_sampled_pass_takes_the_plain_steps_ids() {
        let prompt = [1, 2, 3, 1, 2];
        let (mut whole, mut cut, mut off_greedy) = (0, 0, 0);
        let greedy = run(&mut Plain, &prompt, &Stop::new(48, 1000).unwrap())
            .0
            .tokens;
        for seed in 0..64 {
            let want = plain_sampled(&prompt, seed, 48);
            let mut spec = Speculative::<Heard, 4>::new(Heard::new(&[3, 1, 0, 2]));
            let (got, draws, _) = drafted_sampled(&mut spec, &prompt, seed, 48);
            assert_eq!(got[..48], want[..], "seed {seed}");
            assert_eq!(draws, got.len(), "seed {seed}: one draw a taken id");
            whole += spec.draft().whole;
            cut += spec.draft().cut;
            off_greedy += usize::from(got[..48] != greedy[..]);
        }
        assert!(whole > 0 && cut > 0, "whole {whole}, cut {cut}");
        assert!(off_greedy > 0, "no seed drew off the greedy ids");
    }

    /// The draft hears the taken ids: every accept's kept ids and every
    /// step's next, in order, are the ids the passes took after the first —
    /// a cut window's last kept id the draw, not its row's argmax. Each accept follows the launch of its own rows.
    #[test]
    fn a_draft_hears_the_taken_ids() {
        let prompt = [1, 2, 3, 1, 2];
        for seed in 0..16 {
            let mut spec = Speculative::<Heard, 4>::new(Heard::new(&[3, 1, 0, 2]));
            let (got, _, _) = drafted_sampled(&mut spec, &prompt, seed, 40);
            assert!(spec.draft().cut > 0, "seed {seed}: no window was cut");
            assert_eq!(spec.draft().heard, got[1..], "seed {seed}");
            let d = spec.draft();
            assert_eq!(
                (d.behind, d.launched),
                (d.accepts.len(), None),
                "seed {seed}"
            );
        }
    }

    /// The greedy pick is the pass by each row's argmax and reads no row:
    /// [`Advance::pass`] gives the ids, the target's calls and what the draft
    /// hears that a sampled pick taking each row's largest logit gives, and
    /// reads nothing back while that one reads every row it takes.
    #[test]
    fn the_greedy_pick_reads_no_row() {
        let prompt = [1, 2, 3, 1, 2];
        let drive = |sampled: bool| {
            let mut t = Mock::new();
            let mut spec = Speculative::<Heard, 4>::new(Heard::new(&[3, 1, 0, 2]));
            let mut ids = vec![spec.prompt(&mut t, &prompt).unwrap()];
            spec.begin(&t, &prompt, ids[0]).unwrap();
            let mut largest = Sample(|row: &[f32]| {
                (0u32..)
                    .zip(row)
                    .fold(
                        (0, f32::NEG_INFINITY),
                        |b, (v, &l)| if l > b.1 { (v, l) } else { b },
                    )
                    .0
            });
            while ids.len() < 40 {
                let last = ids[ids.len() - 1];
                if sampled {
                    spec.pass_picking(&mut t, last, &mut largest, &mut ids)
                } else {
                    Advance::pass(&mut spec, &mut t, last, &mut ids)
                }
                .unwrap();
            }
            let reads = t.logit_reads();
            (ids, t.calls().to_vec(), spec.draft().heard.clone(), reads)
        };
        let (ids, calls, heard, reads) = drive(false);
        let (s_ids, s_calls, s_heard, s_reads) = drive(true);
        assert_eq!((&ids, &calls, &heard), (&s_ids, &s_calls, &s_heard));
        assert_eq!(reads, 0, "the greedy pass read {reads} rows back");
        assert!(
            s_reads >= ids.len() - 1,
            "{s_reads} reads for {} ids",
            ids.len()
        );
    }

    /// A draw that takes every row's argmax and ends the pass with each id
    /// of `ends`; the rows it would read fail the test.
    struct Ending<'a> {
        ends: &'a [u32],
        took: Option<u32>,
    }

    impl BestPick for Ending<'_> {
        fn takes_argmax(&self) -> bool {
            true
        }
        fn took(&mut self, argmax: u32) {
            self.took = Some(argmax);
        }
        fn ends_pass(&mut self) -> bool {
            self.took.is_some_and(|id| self.ends.contains(&id))
        }
        fn pick_row(&mut self, _: &[f32]) -> u32 {
            panic!("the draw takes the argmax unread")
        }
    }

    /// A pick that ends the pass at an id keeps nothing after it, whatever
    /// the proposal held there: the target's commit is of the rows through
    /// that id and the draft hears of those alone, so the passes after it go
    /// on to the ids the greedy passes take, no row read. The ending id sits
    /// at a window's first row, inside it and at its last. Mutants: `keep`
    /// blind to `ends_pass` keeps ids past the ending one; `Drawn` blind to
    /// `takes_argmax` reads rows.
    #[test]
    fn a_pick_that_ends_the_pass_keeps_nothing_after_its_id() {
        let prompt = [1, 2, 3, 1, 2];
        let want = run(&mut Plain, &prompt, &Stop::new(60, 1000).unwrap())
            .0
            .tokens;
        let ends = [2, 4];
        let drive = |drawn: bool| {
            let mut t = Mock::new();
            let mut spec = Speculative::<Heard, 4>::new(Heard::new(&[3, 1, 0, 2]));
            let mut ids = vec![spec.prompt(&mut t, &prompt).unwrap()];
            spec.begin(&t, &prompt, ids[0]).unwrap();
            let mut at = [0; 4];
            while ids.len() < 60 {
                let last = ids[ids.len() - 1];
                let mut out = Vec::new();
                let c = if drawn {
                    let mut draw = Ending {
                        ends: &ends,
                        took: None,
                    };
                    let mut pick = Drawn {
                        draw: &mut draw,
                        best: true,
                    };
                    spec.pass_picking(&mut t, last, &mut pick, &mut out)
                } else {
                    let mut pick = Told::to(|id| ends.contains(&id));
                    spec.pass_picking(&mut t, last, &mut pick, &mut out)
                }
                .unwrap();
                let (_, before) = out.split_last().unwrap();
                assert!(
                    before.iter().all(|id| !ends.contains(id)),
                    "a pass kept {out:?} past an id that ends it"
                );
                if c.rows == 4 && ends.contains(&out[out.len() - 1]) {
                    at[out.len() - 1] += 1;
                }
                ids.extend(out);
                assert_eq!(t.pos() as usize, prompt.len() + ids.len() - 1);
            }
            assert_eq!(t.logit_reads(), 0, "a pass that reads no row read one");
            assert_eq!(spec.draft().heard, ids[1..], "the draft heard other ids");
            assert!(
                at[0] > 0 && at[1] + at[2] > 0 && at[3] > 0,
                "the ending ids stood at {at:?} of the four-row windows"
            );
            ids
        };
        assert_eq!(drive(true)[..60], want[..]);
        assert_eq!(drive(false)[..60], want[..]);
    }

    /// `n` ids over `prompt` that follow the mock's own argmax at about
    /// half the positions and leave it at the others (seeded), so a draft
    /// that proposes the target's argmax is right on some rows and wrong on
    /// others.
    fn forced_stream(prompt: &[u32], seed: u64, n: usize) -> Vec<u32> {
        let mut t = Mock::new();
        let mut rng = rng_of(seed);
        let mut argmax = t.prompt(prompt, Want::Argmax).unwrap().argmax();
        let mut ids = Vec::new();
        while ids.len() < n {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let off = u32::try_from((rng >> 40) % 4).unwrap();
            let id = if rng >> 61 < 4 {
                argmax
            } else {
                (argmax + 1 + off) % 5
            };
            ids.push(id);
            argmax = t.step(id, Want::Argmax).unwrap().argmax();
        }
        ids
    }

    /// A run over `stream` through [`Picked`] and [`Forced`]: the prompt,
    /// generated token 0 from the pick, then [`generate`] until `n` ids at
    /// least; the outcome, each pass, the target's calls and the ids the
    /// stream gave.
    fn forced_run<A: Picking<Mock>>(
        adv: &mut A,
        prompt: &[u32],
        stream: &[u32],
        n: usize,
    ) -> Result<(GenOutcome, Vec<Committed>, Vec<Call>, usize), MockError> {
        let mut t = Mock::new();
        let argmax = adv.prompt(&mut t, prompt)?;
        let mut picked = Picked::new(adv, Forced::new(stream, MockError::Forced));
        let first = picked.first(&mut t, argmax)?;
        let mut sink = Kept::default();
        let stop = Stop::new(n, 1000).unwrap();
        let out = generate(&mut t, &mut picked, prompt, first, &stop, &mut sink)?;
        Ok((out, sink.0, t.calls().to_vec(), picked.pick().taken()))
    }

    /// Identity under the forced pick: a plain run and a drafted run over one
    /// stream emit that stream, token 0 included, one pick a token; the
    /// drafted run keeps on a proposed pass the rows whose proposal matches
    /// the stream and no more (the correcting row is kept, taken from the
    /// stream, and the rows past it taken back), with windows both kept
    /// whole and cut short.
    #[test]
    fn forced_passes_emit_the_stream() {
        let prompt = [1, 2, 3, 1, 2];
        let n = 60;
        let (mut whole, mut cut) = (0, 0);
        for seed in 0..16 {
            let stream = forced_stream(&prompt, seed, n + 3);
            let (plain, _, calls, taken) = forced_run(&mut Plain, &prompt, &stream, n).unwrap();
            assert_eq!(plain.tokens[..], stream[..n], "seed {seed}");
            assert_eq!(taken, n, "seed {seed}: one pick a token");
            assert!(
                calls
                    .iter()
                    .all(|c| matches!(c, Call::Prompt(..) | Call::Step(_)))
            );

            let mut spec = Speculative::<Heard, 4>::new(Heard::new(&[3, 1, 0, 2]));
            let (got, passes, _, taken) = forced_run(&mut spec, &prompt, &stream, n).unwrap();
            assert_eq!(got.tokens[..n], stream[..n], "seed {seed}");
            assert_eq!(taken, got.tokens.len(), "seed {seed}: one pick a token");
            let mut at = 1;
            let mut accepts = spec.draft().accepts.iter();
            for c in &passes {
                if !c.proposed {
                    assert_eq!(c.kept, 1, "seed {seed}: a step keeps its row");
                    at += 1;
                    continue;
                }
                let (rows, accepted) = accepts.next().expect("an accept a proposed pass");
                assert_eq!(rows[0], stream[at - 1], "seed {seed}: the row 0 token");
                let matched = (0..rows.len() - 1)
                    .take_while(|&r| rows[r + 1] == stream[at + r])
                    .count();
                let want = rows.len().min(1 + matched);
                assert_eq!((c.kept, *accepted), (want, want), "seed {seed} at {at}");
                if want == rows.len() {
                    whole += 1;
                } else {
                    cut += 1;
                }
                at += c.kept;
            }
            assert!(accepts.next().is_none());
            assert_eq!(at, got.tokens.len(), "seed {seed}");
            assert_eq!(
                spec.draft().heard,
                stream[1..got.tokens.len()],
                "seed {seed}"
            );
        }
        assert!(whole > 0 && cut > 0, "whole {whole}, cut {cut}");
    }

    /// A stream shorter than the run needs is a named error from the
    /// pick, on a plain pass and on a drafted one, and no id past it is
    /// taken.
    #[test]
    fn a_short_forced_stream_is_a_named_error() {
        let prompt = [1, 2, 3, 1, 2];
        let stream = forced_stream(&prompt, 3, 10);
        let plain = forced_run(&mut Plain, &prompt, &stream, 30).unwrap_err();
        assert!(
            matches!(plain, MockError::Forced(e) if e.ids == 10),
            "{plain}"
        );
        let mut spec = Speculative::<Heard, 4>::new(Heard::new(&[3, 1, 0, 2]));
        let drafted = forced_run(&mut spec, &prompt, &stream, 30).unwrap_err();
        assert!(
            matches!(drafted, MockError::Forced(e) if e.ids == 10),
            "{drafted}"
        );
        assert_eq!(
            drafted.to_string(),
            "the forced id stream holds 10 ids and a pass took one more"
        );
        let mut forced = Forced::new(&stream, MockError::Forced);
        for want in &stream {
            assert_eq!(forced.take().unwrap(), *want);
        }
        assert_eq!((forced.taken(), forced.take().is_err()), (10, true));
        assert_eq!(forced.taken(), 10, "a refused take moves nothing");
    }

    /// An id file is one id a line from the offset on: the lines before it
    /// are not read, and a line that is no id is refused with its number in
    /// the file.
    #[test]
    fn an_id_file_is_read_from_its_offset() {
        assert_eq!(ids_from("5\n6\n7\n", 0).unwrap(), [5, 6, 7]);
        assert_eq!(ids_from("x\n6\r\n7", 1).unwrap(), [6, 7]);
        assert_eq!(ids_from("5\n6\n", 2).unwrap(), Vec::<u32>::new());
        let e = ids_from("5\n6\nx3\n7", 1).unwrap_err();
        assert_eq!((e.line, e.text.as_str()), (3, "x3"));
        assert_eq!(e.to_string(), "line 3 (\"x3\") is no id");
        let blank = ids_from("5\n\n7", 0).unwrap_err();
        assert_eq!((blank.line, blank.text.as_str()), (2, ""));
    }

    /// The argmax pick through [`Picked`] is the pass itself: the same calls
    /// and tokens as the advance alone, plain and drafted.
    #[test]
    fn the_argmax_pick_through_picked_changes_nothing() {
        let prompt = [1, 2, 3, 1, 2];
        let stop = Stop::new(40, 1000).unwrap();
        let (plain, plain_calls) = run(&mut Plain, &prompt, &stop);
        let mut p = Plain;
        let (got, calls) = run(&mut Picked::new(&mut p, Argmax), &prompt, &stop);
        assert_eq!((got, calls), (plain, plain_calls));
        let mut spec = Speculative::<Heard, 4>::new(Heard::new(&[3, 1, 0, 2]));
        let (want, want_calls) = run(&mut spec, &prompt, &stop);
        let mut spec = Speculative::<Heard, 4>::new(Heard::new(&[3, 1, 0, 2]));
        let (got, calls) = run(&mut Picked::new(&mut spec, Argmax), &prompt, &stop);
        assert_eq!((got, calls), (want, want_calls));
    }

    /// A sink that keeps every pass's [`Committed`].
    #[derive(Default)]
    struct Kept(Vec<Committed>);

    impl PassSink<Mock> for Kept {
        type Error = MockError;

        fn begin(&mut self, _t: &Mock) -> Result<(), MockError> {
            Ok(())
        }

        fn pass(
            &mut self,
            _t: &Mock,
            c: &Committed,
            _tokens: &[u32],
            _wall: std::time::Duration,
        ) -> Result<(), MockError> {
            self.0.push(*c);
            Ok(())
        }
    }

    /// The rows each pass ran, read off the target's calls: a step's 1, a
    /// verify's `M`.
    fn pass_rows(calls: &[Call]) -> Vec<usize> {
        calls
            .iter()
            .filter_map(|c| match *c {
                Call::Step(_) => Some(1),
                Call::Verify(_, m) => Some(m),
                Call::Prompt(..) | Call::Commit(_) => None,
            })
            .collect()
    }

    /// A proposal of n ids is one verify of n + 1 rows, whatever the
    /// window's widest: n = 3, 1, 0, 2 in turn run 4, 2, 1 and 3 rows, each
    /// pass's `Committed` says so, and the tokens are the plain run's.
    #[test]
    fn a_proposal_of_n_verifies_n_plus_one_rows() {
        let prompt = [1, 2, 3, 1, 2];
        let stop = Stop::new(40, 1000).unwrap();
        let (plain, _) = run(&mut Plain, &prompt, &stop);
        let plan = [3, 1, 0, 2];
        let mut spec = Speculative::<Scripted, 4>::new(Scripted::new(&plan));
        let mut t = Mock::new();
        let first = spec.prompt(&mut t, &prompt).unwrap();
        let mut sink = Kept::default();
        let out = generate(&mut t, &mut spec, &prompt, first, &stop, &mut sink).unwrap();
        assert_eq!(out.tokens[..40], plain.tokens[..]);
        let want: Vec<usize> = (0..sink.0.len()).map(|i| plan[i % 4] + 1).collect();
        assert_eq!(pass_rows(t.calls()), want);
        let rows: Vec<usize> = sink.0.iter().map(|c| c.rows).collect();
        assert_eq!(rows, want);
        assert!(sink.0.iter().all(|c| c.proposed == (c.rows > 1)));
        assert!(sink.0.iter().all(|c| (1..=c.rows).contains(&c.kept)));
    }

    /// No proposal is the plain pass itself: the same calls in the same
    /// order and the same tokens as [`Plain`], every token heard by
    /// [`Draft::stepped`], and no verify of one row.
    #[test]
    fn no_proposal_is_the_plain_pass() {
        let prompt = [1, 2, 3, 1, 2];
        let stop = Stop::new(30, 1000).unwrap();
        let (plain, plain_calls) = run(&mut Plain, &prompt, &stop);
        let mut spec = Speculative::<Scripted, 4>::new(Scripted::new(&[0]));
        let (got, calls) = run(&mut spec, &prompt, &stop);
        assert_eq!(calls, plain_calls);
        assert_eq!(got, plain);
        assert_eq!(spec.draft().stepped, plain.tokens.len() - 1);
    }

    /// A draft that proposes a count of its own each pass, every id right.
    struct Counts<const W: usize>(usize);

    impl<const W: usize> Draft<Mock> for Counts<W> {
        const WIDTH: usize = W;
        const TAPS: TapNeed = TapNeed::None;

        fn begin(&mut self, _t: &Mock, _p: &[u32], _f: u32) -> Result<(), MockError> {
            Ok(())
        }

        fn propose(
            &mut self,
            t: &mut Mock,
            last: u32,
            out: &mut [u32],
        ) -> Result<usize, MockError> {
            out[..self.0].copy_from_slice(&t.greedy_after(last, self.0));
            Ok(self.0)
        }

        fn accept(
            &mut self,
            _t: &mut Mock,
            rows: &[u32],
            _out: &[u32],
            accepted: usize,
        ) -> Result<(), MockError> {
            assert_eq!(rows.len(), accepted, "every id the pass ran is right");
            Ok(())
        }

        fn stepped(&mut self, _t: &mut Mock, _l: u32, _n: u32) -> Result<(), MockError> {
            Ok(())
        }
    }

    /// Every count a draft can propose, 0 to its width, runs a pass its window keys, over every window there is: the
    /// whole proposal where the window keys it, else its front, the ids kept the plain run's either way. Mutant:
    /// [`Widths::front`] left out of the pass (`Window<16>` asked for 9 rows).
    #[test]
    fn every_count_proposed_runs_a_width_of_the_window() {
        fn all<const W: usize, const M: usize>(short: &mut Vec<(usize, usize, usize)>)
        where
            Window<M>: Widths,
        {
            for n in 0..=W {
                let mut t = Mock::new();
                t.prompt(&[1, 2, 3, 1, 2], Want::Argmax).unwrap();
                let want = t.greedy_after(4, n + 1);
                let mut out = Vec::new();
                let ran = Speculative::<Counts<W>, M>::new(Counts(n))
                    .pass(&mut t, 4, &mut out)
                    .unwrap();
                assert!(ran.rows == 1 || Window::<M>::has(ran.rows), "{M}: {n} ids");
                assert_eq!((ran.kept, ran.rows == 1), (ran.rows, n == 0));
                assert_eq!(out, want[..ran.rows], "{M}: {n} ids");
                if ran.rows != n + 1 {
                    short.push((M, n, ran.rows - 1));
                }
            }
        }
        let mut short = Vec::new();
        all::<1, 2>(&mut short);
        all::<2, 3>(&mut short);
        all::<3, 4>(&mut short);
        all::<4, 5>(&mut short);
        all::<5, 6>(&mut short);
        all::<6, 7>(&mut short);
        all::<7, 8>(&mut short);
        assert_eq!(
            short,
            [],
            "a window of a pass's rows runs every count whole"
        );
        all::<15, 16>(&mut short);
        assert_eq!(short, [(16, 8, 7), (16, 10, 9), (16, 12, 11), (16, 14, 13)]);
        short.clear();
        all::<23, 24>(&mut short);
        all::<31, 32>(&mut short);
        let wide = |m: usize| (8..m - 1).map(move |n| (m, n, 7));
        assert_eq!(short, wide(24).chain(wide(32)).collect::<Vec<_>>());
    }

    /// A draft that proposes past its width is broken, and the pass says so
    /// by name instead of verifying some other number of rows.
    #[test]
    #[should_panic(expected = "a draft of width 3 proposed 4 ids")]
    fn a_proposal_past_the_width_panics() {
        let prompt = [1, 2, 3, 1, 2];
        let mut spec = Speculative::<Scripted, 4>::new(Scripted::new(&[4]));
        run(&mut spec, &prompt, &Stop::new(10, 1000).unwrap());
    }

    /// A draft that runs the target's step while proposing leaves it a
    /// position on: the pass says so by name instead of verifying from there.
    #[test]
    #[should_panic(expected = "a draft's proposal moved the target from position 5 to 6")]
    fn a_proposal_that_moves_the_target_panics() {
        struct Mover;
        impl Draft<Mock> for Mover {
            const WIDTH: usize = 1;
            const TAPS: TapNeed = TapNeed::None;
            fn begin(&mut self, _t: &Mock, _p: &[u32], _f: u32) -> Result<(), MockError> {
                Ok(())
            }
            fn propose(
                &mut self,
                t: &mut Mock,
                last: u32,
                out: &mut [u32],
            ) -> Result<usize, MockError> {
                out[0] = t.step(last, Want::Argmax)?.argmax();
                Ok(1)
            }
            fn accept(
                &mut self,
                _t: &mut Mock,
                _rows: &[u32],
                _out: &[u32],
                _accepted: usize,
            ) -> Result<(), MockError> {
                Ok(())
            }
            fn stepped(&mut self, _t: &mut Mock, _l: u32, _n: u32) -> Result<(), MockError> {
                Ok(())
            }
        }
        let mut spec = Speculative::<Mover, 2>::new(Mover);
        run(&mut spec, &[1, 2, 3, 1, 2], &Stop::new(10, 1000).unwrap());
    }

    /// The widths a window visits: every one from 2 to its widest for a
    /// capture, the one asked for a pass, none outside it.
    #[test]
    fn a_window_visits_its_widths() {
        struct Seen(Vec<usize>);
        impl Width for Seen {
            type Error = ();
            fn run<const R: usize>(&mut self) -> Result<(), ()> {
                self.0.push(R);
                Ok(())
            }
            fn run_wide<const R: usize>(&mut self) -> Result<(), ()> {
                self.0.push(R);
                Ok(())
            }
        }
        let mut s = Seen(Vec::new());
        Window::<4>::each(&mut s).unwrap();
        assert_eq!(s.0, [2, 3, 4]);
        let mut s = Seen(Vec::new());
        Window::<2>::each(&mut s).unwrap();
        assert_eq!(s.0, [2]);
        let mut s = Seen(Vec::new());
        assert_eq!(Window::<4>::one(3, &mut s), Some(Ok(())));
        assert_eq!(s.0, [3]);
        assert!(Window::<4>::one(1, &mut s).is_none());
        assert!(Window::<4>::one(5, &mut s).is_none());
        assert_eq!(s.0, [3]);
    }

    /// The window of [`CHAIN_ROWS`] rows keys every width of a pass's own and
    /// each second one past them, all captured: a proposal of 15 ids runs
    /// whole, and a width between runs no pass.
    #[test]
    fn the_widest_captured_window_keys_every_second_width_past_a_pass() {
        struct Seen(Vec<usize>);
        impl Width for Seen {
            type Error = ();
            fn run<const R: usize>(&mut self) -> Result<(), ()> {
                self.0.push(R);
                Ok(())
            }
            fn run_wide<const R: usize>(&mut self) -> Result<(), ()> {
                Err(())
            }
        }
        let mut s = Seen(Vec::new());
        Window::<16>::each(&mut s).unwrap();
        assert_eq!(s.0, [2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16]);
        for rows in 0..20 {
            let ran = Window::<16>::one(rows, &mut Seen(Vec::new()));
            assert_eq!(ran.is_some(), Window::<16>::has(rows), "{rows} rows");
            assert_eq!(ran.is_some(), s.0.contains(&rows), "{rows} rows");
        }
        assert_eq!(Window::<16>::ROWS, 16);
    }

    /// A wide window keys the captured widths and its own widest and no
    /// width between: a capture visits those, a pass of a width between is
    /// no pass, and `has` agrees with `one` on every row count.
    #[test]
    fn a_wide_window_keys_the_captured_widths_and_its_own() {
        struct Seen(Vec<(usize, bool)>);
        impl Width for Seen {
            type Error = ();
            fn run<const R: usize>(&mut self) -> Result<(), ()> {
                self.0.push((R, false));
                Ok(())
            }
            fn run_wide<const R: usize>(&mut self) -> Result<(), ()> {
                self.0.push((R, true));
                Ok(())
            }
        }
        let mut s = Seen(Vec::new());
        Window::<32>::each(&mut s).unwrap();
        let want: Vec<(usize, bool)> = (2..=8).map(|r| (r, false)).chain([(32, true)]).collect();
        assert_eq!(s.0, want);
        let mut s = Seen(Vec::new());
        Window::<24>::each(&mut s).unwrap();
        assert_eq!(s.0.last(), Some(&(24, true)));
        assert_eq!(s.0.len(), 8);
        for rows in 0..40 {
            let mut s = Seen(Vec::new());
            let ran = Window::<32>::one(rows, &mut s);
            assert_eq!(ran.is_some(), Window::<32>::has(rows), "{rows} rows");
            assert_eq!(ran.is_some(), (2..=8).contains(&rows) || rows == 32);
            let mut s = Seen(Vec::new());
            let ran = Window::<4>::one(rows, &mut s);
            assert_eq!(ran.is_some(), Window::<4>::has(rows), "{rows} rows");
        }
        let mut s = Seen(Vec::new());
        assert_eq!(Window::<32>::one(32, &mut s), Some(Ok(())));
        assert_eq!(s.0, [(32, true)]);
        assert_eq!(Window::<32>::ROWS, 32);
    }

    /// A target whose passes hold two rows at most, refusing a wider one at
    /// compile time as the card's bodies do: a draft of width 1 drives it,
    /// which compiles only when the pass instantiates no verify wider than
    /// the draft's own.
    struct Pair(Mock);

    impl Target for Pair {
        type Error = MockError;

        fn pos(&self) -> u32 {
            self.0.pos()
        }

        fn ctx(&self) -> u32 {
            self.0.ctx()
        }

        fn prompt(&mut self, ids: &[u32], want: Want) -> Result<Out<'_>, MockError> {
            self.0.prompt(ids, want)
        }

        fn step(&mut self, id: u32, want: Want) -> Result<Out<'_>, MockError> {
            self.0.step(id, want)
        }

        fn keepable(&self, n: u32) -> u32 {
            self.0.keepable(n)
        }

        fn cut(&mut self, n: u32) -> Result<(), MockError> {
            self.0.cut(n)
        }

        fn reset(&mut self) -> Result<(), MockError> {
            self.0.reset()
        }
    }

    impl Verify for Pair {
        const MAX_ROWS: usize = 2;

        fn verify<const M: usize>(&mut self, rows: [u32; M]) -> Result<[u32; M], MockError> {
            const { assert!(M <= 2, "a pair target verifies two rows at most") };
            self.0.verify(rows)
        }

        fn commit(&mut self, accepted: usize) -> Result<(), MockError> {
            self.0.commit(accepted)
        }
    }

    impl PassSink<Pair> for Quiet {
        type Error = MockError;

        fn begin(&mut self, _t: &Pair) -> Result<(), MockError> {
            Ok(())
        }

        fn pass(
            &mut self,
            _t: &Pair,
            _c: &Committed,
            _tokens: &[u32],
            _wall: std::time::Duration,
        ) -> Result<(), MockError> {
            Ok(())
        }
    }

    /// A pair target runs a lookup: the pass instantiates the widths of its
    /// draft's window alone, so the build of this test is the proof.
    #[test]
    fn a_pair_target_compiles_only_its_width() {
        let prompt = [1, 2, 3, 1, 2];
        let stop = Stop::new(20, 1000).unwrap();
        let (plain, _) = run(&mut Plain, &prompt, &stop);
        let mut t = Pair(Mock::new());
        let mut spec = Speculative::<Lookup, 2>::new(Lookup::new());
        let first = spec.prompt(&mut t, &prompt).unwrap();
        let out = generate(&mut t, &mut spec, &prompt, first, &stop, &mut Quiet).unwrap();
        assert_eq!(out.tokens[..20], plain.tokens[..]);
    }

    /// A block draft is driven by its program; an MTP draft is refused by
    /// name, not taken for a block draft.
    #[test]
    fn a_draft_program_by_kind() {
        use models::headpick::HeadSet;
        use models::{
            Act, BlockDraft, DraftSpec, Ffn, Gqa, HcKind, HcSpec, LayerSpec, Mixer, MtpDraft,
            MtpHeadNorm, MtpInput, MtpSource, OutGate, Residual, Rope, RopeMode,
        };
        let block = BlockDraft {
            hidden: 64,
            vocab: 100,
            rms_eps: 1e-6,
            hc: HcSpec {
                streams: 4,
                kind: HcKind::Gated { rank: 8 },
            },
            layers: Vec::new(),
            width: 2,
            target_layers: vec![1],
            mask_token: 99,
            markov_rank: 4,
        };
        let spec = DraftSpec::Block(block.clone());
        assert_eq!(program(&spec), Ok(Program::Block(&block)));
        let layer = LayerSpec {
            mixer: Mixer::Gqa(Gqa {
                heads: 4,
                kv_heads: 2,
                head_dim: 16,
                value_dim: 16,
                rope: Rope {
                    mode: RopeMode::Neox,
                    dims: 16,
                    base: 10_000.0,
                    yarn: None,
                    factors: false,
                },
                qk_norm: true,
                o_norm: false,
                out_gate: OutGate::Packed,
                select: None,
                window: None,
                sinks: false,
                value_scale: None,
            }),
            ffn: Ffn::Dense {
                ff: 128,
                act: Act::SwiGlu { limit: None },
            },
            residual: Residual::Plain,
            extras: Vec::new(),
        };
        let mtp = DraftSpec::Mtp(Box::new(MtpDraft {
            source: MtpSource::InFile { layer: 2 },
            layer,
            index: 2,
            hidden: 64,
            vocab: 100,
            rms_eps: 1e-6,
            hc: None,
            input: MtpInput::HeadRow,
            head_norm: MtpHeadNorm::Rms,
            head_rows: HeadSet::Full,
        }));
        let e = program(&mtp).unwrap_err();
        assert_eq!(e, NotBuilt { kind: "MTP" });
        assert_eq!(e.to_string(), "the MTP draft program is not built yet");
    }

    use crate::{BestPick, Drawn, Pick, Target, Told};

    /// A target whose rows' best pairs a draw may read: `pairs` for each row, or the best
    /// two of the row where the call's `rows` are given.
    struct PairsTarget {
        mock: Mock,
        pairs: Option<Vec<(u32, f32)>>,
        rows: Vec<Vec<f32>>,
        full_reads: usize,
        /// The rows read, each with whether whole.
        read: Vec<(usize, bool)>,
        /// A row of `rows` cut to its best two.
        cut: Vec<f32>,
    }
    impl Target for PairsTarget {
        type Error = MockError;
        fn pos(&self) -> u32 {
            self.mock.pos()
        }
        fn ctx(&self) -> u32 {
            self.mock.ctx()
        }
        fn prompt(&mut self, ids: &[u32], want: Want) -> Result<Out<'_>, MockError> {
            self.mock.prompt(ids, want)
        }
        fn step(&mut self, id: u32, want: Want) -> Result<Out<'_>, MockError> {
            self.mock.step(id, want)
        }
        fn keepable(&self, n: u32) -> u32 {
            self.mock.keepable(n)
        }
        fn cut(&mut self, n: u32) -> Result<(), MockError> {
            self.mock.cut(n)
        }
        fn reset(&mut self) -> Result<(), MockError> {
            self.mock.reset()
        }
    }
    impl RowLogits for PairsTarget {
        fn row_logits(&mut self, r: usize) -> Result<&[f32], MockError> {
            self.full_reads += 1;
            self.read.push((r, true));
            match self.rows.get(r) {
                Some(row) => Ok(row),
                None => self.mock.row_logits(r),
            }
        }
        fn row_best(&mut self, r: usize) -> Result<&[f32], MockError> {
            if self.rows.is_empty() {
                return self.row_logits(r);
            }
            self.row_best_pairs(r)?;
            self.cut = vec![f32::NEG_INFINITY; self.rows[r].len()];
            for &(id, logit) in self.pairs.iter().flatten() {
                self.cut[id as usize] = logit;
            }
            Ok(&self.cut)
        }
        fn row_best_pairs(&mut self, r: usize) -> Result<Option<&[super::BestPair]>, MockError> {
            self.read.push((r, false));
            if let Some(row) = self.rows.get(r) {
                let mut best: Vec<(u32, f32)> = (0..).zip(row.iter().copied()).collect();
                best.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                best.truncate(2);
                self.pairs = Some(best);
            }
            Ok(self.pairs.as_deref())
        }
    }

    #[test]
    fn a_draw_reads_pairs_when_available_and_falls_back() {
        struct PairPicker {
            use_pairs: bool,
            fallback: u32,
        }
        impl BestPick for PairPicker {
            fn pick_row(&mut self, row: &[f32]) -> u32 {
                if self.fallback != 0 {
                    self.fallback
                } else {
                    u32::try_from(row.len()).expect("row len fits u32")
                }
            }
            fn pick_best(&mut self, pairs: &[(u32, f32)]) -> Option<u32> {
                self.use_pairs.then(|| pairs[0].0)
            }
        }

        let mut t = PairsTarget {
            mock: Mock::new(),
            pairs: Some(vec![(3, 9.0), (1, 2.0)]),
            rows: Vec::new(),
            full_reads: 0,
            read: Vec::new(),
            cut: Vec::new(),
        };
        t.prompt(&[1, 2], Want::Argmax).expect("prompt succeeds");

        // Direct best-pairs path avoids reading the full row.
        let mut picker = PairPicker {
            use_pairs: true,
            fallback: 99,
        };
        let mut p = Drawn {
            draw: &mut picker,
            best: true,
        };
        assert_eq!(p.pick(&mut t, 0, 0).expect("direct pair pick"), 3);
        assert_eq!(t.full_reads, 0, "direct pair pick must not read full row");

        // When pick_best returns None, falls back to row_best.
        let mut picker = PairPicker {
            use_pairs: false,
            fallback: 0,
        };
        let mut p = Drawn {
            draw: &mut picker,
            best: true,
        };
        let got = p.pick(&mut t, 0, 0).expect("fallback on pick_best None");
        assert!(got > 0, "fallback must read non-empty full row");
        assert_eq!(t.full_reads, 1, "fallback must read row_best once");

        // When target returns None, falls back to row_best.
        t.pairs = None;
        let mut picker = PairPicker {
            use_pairs: true,
            fallback: 42,
        };
        let mut p = Drawn {
            draw: &mut picker,
            best: true,
        };
        assert_eq!(p.pick(&mut t, 0, 0).expect("fallback on target None"), 42);
        assert_eq!(t.full_reads, 2, "target None must read row_best");
    }

    /// A draw whose ids are the largest logits among those it allows, wherever they lie: a row
    /// whose best pairs hold one is read no further, and one whose pairs hold none is read
    /// whole, that same row, before the row after it, whichever of the pass it is. A row whose
    /// argmax it takes is not read, and one that reads its rows whole asks for no pairs.
    /// Mutants: `take_row` without the whole read (the row's best, handed as whole: the id is
    /// one the pairs left); `RowOf::whole` reading the row after, or row 0.
    #[test]
    fn a_row_its_pairs_leave_open_is_read_whole_and_no_other() {
        /// The ids from `from` on.
        struct Allowed {
            from: u32,
            unread: bool,
        }
        impl BestPick for Allowed {
            fn take_argmax(&mut self, argmax: u32) -> bool {
                self.unread && argmax >= self.from
            }
            fn pick_best(&mut self, pairs: &[(u32, f32)]) -> Option<u32> {
                pairs.iter().map(|p| p.0).find(|&id| id >= self.from)
            }
            fn reads_whole(&mut self) -> bool {
                true
            }
            fn pick_row(&mut self, _: &[f32]) -> u32 {
                panic!("a row that may be cut to its best")
            }
            fn pick_whole(&mut self, row: &[f32]) -> u32 {
                let allowed = (0..).zip(row.iter().copied()).skip(self.from as usize);
                allowed.max_by(|a, b| a.1.total_cmp(&b.1)).expect("an id").0
            }
        }
        // The pick of each is the argmax; third, so past the pairs; second; fourth.
        let rows = [
            [0.0, 0.0, 1.0, 9.0, 2.0, 3.0, 4.0],
            [9.0, 8.0, 0.0, 1.0, 7.0, 2.0, 3.0],
            [0.0, 9.0, 1.0, 2.0, 3.0, 4.0, 8.0],
            [7.0, 8.0, 9.0, 6.0, 1.0, 2.0, 3.0],
        ];
        let argmaxes = [3, 0, 1, 2];
        let (listed, whole) = (|r| (r, false), |r| (r, true));
        let cases = [
            (
                true,
                true,
                [listed(1), whole(1), listed(2), listed(3), whole(3)].to_vec(),
            ),
            (
                false,
                true,
                [
                    listed(0),
                    listed(1),
                    whole(1),
                    listed(2),
                    listed(3),
                    whole(3),
                ]
                .to_vec(),
            ),
            (false, false, (0..4).map(whole).collect()),
        ];
        for (unread, best, read) in cases {
            let mut t = PairsTarget {
                mock: Mock::new(),
                pairs: None,
                rows: rows.map(|r| r.to_vec()).to_vec(),
                full_reads: 0,
                read: Vec::new(),
                cut: Vec::new(),
            };
            let mut draw = Allowed { from: 3, unread };
            let mut pick = Drawn {
                draw: &mut draw,
                best,
            };
            let ids: Vec<u32> = (0..4)
                .map(|r| pick.pick(&mut t, r, argmaxes[r]).expect("a pick"))
                .collect();
            assert_eq!(ids, [3, 4, 6, 3], "unread {unread}, best {best}");
            assert_eq!(t.read, read, "unread {unread}, best {best}");
        }
    }

    fn run<A: Advance<Mock>>(
        a: &mut A,
        prompt: &[u32],
        stop: &Stop,
    ) -> (crate::GenOutcome, Vec<Call>) {
        let mut t = Mock::new();
        let first = a.prompt(&mut t, prompt).unwrap();
        let out = generate(&mut t, a, prompt, first, stop, &mut Quiet).unwrap();
        (out, t.calls().to_vec())
    }
}
