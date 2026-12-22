//! The logits band one f32 reassociation of a routed pass is held to
//! against another: the V4.1 prompt batch's card experts run the grouped
//! GEMM (`bloomery_gpu::gemm::enqueue_gemm_batch`) while the decode steps
//! (and the streamed passes' tile path) keep the steps' order, and both
//! fold the same exact integer block sums save where a requantized code of
//! the down's input moved ([`seam_verdict`]), so a batched call's logits sit
//! at a pinned distance from the other order's, not on its bits. The band
//! is `gate_deepseek41_prefill`'s rule (its module doc); the gates that
//! compare a batched call with another order of the same call defer to it
//! here rather than carrying a copy. A comparison of two whole runs, the
//! call's last position and the steps that follow it, is [`walk`]: the
//! one walk over their positions in order that the tier and two-card gates
//! share. Two runs a server answered, which hold their generated ids and each
//! row's top-2 gap but not the rows, compare through [`parted`], by the same
//! clarity rule ([`gap_is_clear`]).

use crate::prompts::MARGIN_FLOOR;

/// Clear-position top-1 disagreements the band admits between a batched
/// call's logits and the steps' run — a compared position whose
/// steps' top1−top2 margin is at least `MARGIN_FLOOR` (the e2e clarity
/// rule) where the two top-1s differ. Clear-position top-1 equality is
/// the band's hard clause: both paths reassociate the same exact integer
/// block sums save a requantized code, and the derived band is the first
/// routed seam clause's ([`seam_verdict`]).
pub const LOGITS_CLEAR_PIN: usize = 0;
/// The largest |Δlogit| the band admits between a batched call's logits
/// and the steps' run, over every compared value. The last logits
/// compound the first routed seam's distance through the remaining
/// layers, past what the sum-order model derives (the first routed seam
/// clause carries the derived band), so this pin carries the measured
/// distance with twice its headroom; it catches a broken call, not a
/// value bug (the seam clause and the clear top-1 do).
// PIN(2026-10-30): the grouped GEMM's sum order; the largest of 16 cases a tier, real 7.852 (P=1), fixture
// 1.375, x2. Not derived: attention and requantization compound the first routed seam's sum-order distance.
pub const LOGITS_MAX_PIN: f64 = 16.0;
/// The RMS |Δlogit| the band admits, over the same values. The last
/// logits compound the first routed seam's distance through the
/// remaining layers, past what the sum-order model derives, so this pin
/// carries the measured distance with twice its headroom.
// PIN(2026-10-30): the grouped GEMM's sum order; the largest of 16 cases a tier, real 1.245 (P=1), fixture
// 0.184, x2. Not derived, as the max pin.
pub const LOGITS_RMS_PIN: f64 = 2.5;

/// The three pins a band is held to: clear top-1 disagreements, the largest and the RMS
/// |Δlogit|. [`Pins::SHARED`] is the shared band's; a walk between two runs whose distance a
/// gate derives for its own pair carries that pair's ([`walk_pinned`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pins {
    pub clear: usize,
    pub max: f64,
    pub rms: f64,
}

impl Pins {
    /// [`LOGITS_CLEAR_PIN`], [`LOGITS_MAX_PIN`] and [`LOGITS_RMS_PIN`].
    pub const SHARED: Pins = Pins {
        clear: LOGITS_CLEAR_PIN,
        max: LOGITS_MAX_PIN,
        rms: LOGITS_RMS_PIN,
    };
}

/// The first routed seam's reading of its tokens (`gate_deepseek41_prefill`'s clause): each
/// token's largest |Δ| against the steps', judged by [`seam_verdict`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SeamVerdict {
    /// Tokens over the sum-order band.
    pub over: usize,
    /// Tokens the seam admits over it: [`seam_step_tokens`] of its count.
    pub allowed: usize,
    /// The largest token distance; infinite for a token whose distance is not a number.
    pub max: f64,
    /// The largest distance of the tokens within the sum-order band.
    pub rest: f64,
    pub ok: bool,
}

/// The tokens of a seam of `n` that may carry a requantized code over the sum-order band: an
/// eighth, rounded up. A code the two paths quantize to either side of its half step moves one
/// token (the FFN is per token) and a seam holds one about once in five (one of the five
/// recorded `P = 64` seams of the fixture and the real file on two card generations); eight
/// in one seam is a Poisson tail under 2e-6 even at five times that rate. A path off by a
/// fold, a scale or a format moves every token.
pub fn seam_step_tokens(n: usize) -> usize {
    n.div_ceil(8)
}

/// The first routed seam's verdict on `per_token`, each token's largest |Δ| (a NaN read as
/// infinite): at most [`seam_step_tokens`] tokens over the sum-order band `sum`, and every
/// token within `sum + step`, one requantized code of the down's input more. A seam with no
/// token is red.
pub fn seam_verdict(per_token: &[f64], sum: f64, step: f64) -> SeamVerdict {
    let d = |x: f64| if x.is_nan() { f64::INFINITY } else { x };
    let allowed = seam_step_tokens(per_token.len());
    let over = per_token.iter().filter(|&&x| d(x) > sum).count();
    let max = per_token.iter().map(|&x| d(x)).fold(0.0, f64::max);
    let rest = per_token
        .iter()
        .map(|&x| d(x))
        .filter(|&x| x <= sum)
        .fold(0.0, f64::max);
    let ok = !per_token.is_empty() && over <= allowed && max <= sum + step;
    SeamVerdict {
        over,
        allowed,
        max,
        rest,
        ok,
    }
}

/// How far `got` lies from `want`, two paths' rows of `width` values a token, as a share of
/// `want`'s own size: `‖got − want‖ / ‖want‖` a token. A NaN, or a row of `want` that is all
/// zeros, is infinite. The two are one length, or it panics: a zip would drop the rest.
pub fn row_distances(got: &[f32], want: &[f32], width: usize) -> Vec<f64> {
    assert_eq!(got.len(), want.len(), "row_distances: two paths' rows");
    let rows = got.chunks_exact(width).zip(want.chunks_exact(width));
    rows.map(|(g, w)| {
        let (mut d2, mut w2) = (0.0f64, 0.0f64);
        for (&a, &b) in g.iter().zip(w) {
            d2 += (f64::from(a) - f64::from(b)).powi(2);
            w2 += f64::from(b).powi(2);
        }
        let d = (d2 / w2).sqrt();
        if d.is_nan() { f64::INFINITY } else { d }
    })
    .collect()
}

/// A batch's rows against a bound, [`rows_within`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowsVerdict {
    /// Tokens over the bound.
    pub over: usize,
    /// Units of tokens with every one over it.
    pub whole: usize,
    pub ok: bool,
}

/// `per_token` against `bound`: at most `allowed` of the tokens over it, and no `unit` of them,
/// counted from the first, with every one over. The second is for a path that loses one launch's
/// tokens, too few for an `allowed` of an eighth ([`seam_step_tokens`]): tokens over the bound one
/// by one, even an eighth of them, fill a unit of 8 once in 8^8. A batch with no token is red.
pub fn rows_within(per_token: &[f64], bound: f64, allowed: usize, unit: usize) -> RowsVerdict {
    let over = |of: &[f64]| of.iter().filter(|&&d| d > bound).count();
    let whole = per_token.chunks(unit).filter(|of| over(of) == of.len());
    let (over, whole) = (over(per_token), whole.count());
    RowsVerdict {
        over,
        whole,
        ok: !per_token.is_empty() && over <= allowed && whole == 0,
    }
}

/// Whether a row whose top-1 leads its top-2 by `gap` is clear at the margin `floor`: the one
/// clarity rule of the band's positions ([`LogitsBand::add_at`]) and of [`parted`]'s.
pub fn gap_is_clear(gap: f32, floor: f32) -> bool {
    gap >= floor
}

/// The band one order's logits are held to against the other's (the
/// module doc): the largest and RMS |Δlogit| over every compared
/// value, and the top-1 disagreements over the positions the reference
/// is clear about. A compared pair of unequal width, or a position one
/// side holds and the other does not, is red whatever the values — the
/// two runs read the same head over the same ids.
pub struct LogitsBand {
    /// Whether every compared position was held by both sides at the
    /// same width.
    pub aligned: bool,
    /// Positions whose reference top1−top2 margin is at least
    /// `MARGIN_FLOOR`.
    pub clear: usize,
    /// Clear positions whose top-1 is not the reference's.
    pub disagree: usize,
    /// The compared values: the two sides' overlapping positions.
    values: usize,
    /// The largest |Δlogit| over the compared values.
    pub max: f64,
    sq: f64,
}

impl LogitsBand {
    /// An empty band: nothing compared yet.
    pub fn new() -> LogitsBand {
        LogitsBand {
            aligned: true,
            clear: 0,
            disagree: 0,
            values: 0,
            max: 0.0,
            sq: 0.0,
        }
    }

    /// Fold one position in: the reference's `want` decides the clarity
    /// margin and the top-1, the other order's `got` its distance from
    /// the reference's values. Both rows are f32 bits; the top two are
    /// [`crate::kld::top2`]'s, ties to the lower id.
    pub fn add(&mut self, got: &[u32], want: &[u32]) {
        self.add_at(got, want, MARGIN_FLOOR);
    }

    /// [`LogitsBand::add`] with the clarity margin `floor` in place of `MARGIN_FLOOR`.
    pub fn add_at(&mut self, got: &[u32], want: &[u32], floor: f32) {
        if got.len() != want.len() || got.len() < 2 {
            self.aligned = false;
            return;
        }
        let got: Vec<f32> = got.iter().copied().map(f32::from_bits).collect();
        let want: Vec<f32> = want.iter().copied().map(f32::from_bits).collect();
        let (got_id, _, _, _) = crate::kld::top2(&got);
        let (want_id, top1, _, top2) = crate::kld::top2(&want);
        let clear = gap_is_clear(top1 - top2, floor);
        self.clear += usize::from(clear);
        self.disagree += usize::from(clear && got_id != want_id);
        for (&g, &w) in got.iter().zip(&want) {
            let d = (f64::from(g) - f64::from(w)).abs();
            self.max = self.max.max(d);
            self.sq += d * d;
        }
        self.values += got.len();
    }

    /// The RMS |Δlogit| over the compared values.
    pub fn rms(&self) -> f64 {
        (self.sq / self.values.max(1) as f64).sqrt()
    }

    /// Whether the measured band sits within the shared pins.
    pub fn ok(&self) -> bool {
        self.ok_at(Pins::SHARED)
    }

    /// Whether the measured band sits within `pins`.
    pub fn ok_at(&self, pins: Pins) -> bool {
        self.aligned
            && self.disagree.saturating_sub(pins.clear) == 0
            && self.max <= pins.max
            && self.rms() <= pins.rms
    }
}

impl Default for LogitsBand {
    fn default() -> Self {
        Self::new()
    }
}

/// One run's positions in order: the token each position took and the
/// logits row it took it from, one of each a position.
#[derive(Clone, Copy)]
pub struct Positions<'a> {
    pub tokens: &'a [u32],
    pub rows: &'a [Vec<f32>],
}

/// What [`walk`] compared.
pub struct Walk {
    /// The band over the compared positions' rows.
    pub band: LogitsBand,
    /// The positions whose rows are in the band: each one whose earlier
    /// tokens agree, through the first whose own token differs.
    pub compared: usize,
    /// The leading positions whose tokens agree: a span that ends inside
    /// them ran on the same context in both runs.
    pub agreed: usize,
    /// Whether the band sits within its pins and neither run ends before
    /// the other while their tokens agree.
    pub ok: bool,
}

/// Walk `got` against the reference `want`, two runs of the same ids read
/// in order, and print one `ok` or `FAIL` line.
///
/// A position's row joins the band while every earlier token agrees: both
/// runs fed it the same context, so the rows differ by the reassociation
/// alone. At the first position whose tokens differ the walk stops after
/// folding that row in. It is red when the reference was clear there (a
/// disagree, held to [`LOGITS_CLEAR_PIN`]); otherwise the two orders
/// resolved a near-tie differently, the positions after it ran on other
/// contexts, and the line says how many were left. Red by name: rows of
/// unequal width, a run that ends before the other while every token
/// agrees, runs with no position.
///
/// # Panics
/// A run whose tokens and rows are not as many as each other.
pub fn walk(what: &str, want: Positions<'_>, got: Positions<'_>) -> Walk {
    walk_at(what, want, got, MARGIN_FLOOR)
}

/// [`walk`] with the clarity margin `floor` in place of `MARGIN_FLOOR`: a position is clear when
/// the reference's top1−top2 is at least `floor`, and only a clear one's flipped top-1 is a
/// disagree. A gate whose two orders differ by more than the e2e clarity rule assumes passes the
/// floor its own measured gap shift derives.
///
/// # Panics
/// As [`walk`].
pub fn walk_at(what: &str, want: Positions<'_>, got: Positions<'_>, floor: f32) -> Walk {
    walk_pinned(what, want, got, floor, Pins::SHARED)
}

/// [`walk_at`] with the band held to `pins` in place of [`Pins::SHARED`]: a walk whose pair's
/// distance its gate derives.
///
/// # Panics
/// As [`walk`].
pub fn walk_pinned(
    what: &str,
    want: Positions<'_>,
    got: Positions<'_>,
    floor: f32,
    pins: Pins,
) -> Walk {
    walk_floors(
        what,
        want,
        got,
        &|_| floor,
        &format!("margin >= {floor}"),
        pins,
    )
}

/// [`walk`]'s comparison with the clarity margin of position `i` from `floor_of`, its print's
/// clarity note `note`, and the band held to `pins`.
///
/// # Panics
/// As [`walk`].
fn walk_floors(
    what: &str,
    want: Positions<'_>,
    got: Positions<'_>,
    floor_of: &dyn Fn(usize) -> f32,
    note: &str,
    pins: Pins,
) -> Walk {
    for (name, run) in [("reference", want), ("compared run", got)] {
        assert_eq!(
            run.tokens.len(),
            run.rows.len(),
            "{what}: the {name} holds {} tokens and {} logits rows, one of each a position",
            run.tokens.len(),
            run.rows.len()
        );
    }
    let shared = want.tokens.len().min(got.tokens.len());
    let mut band = LogitsBand::new();
    let (mut compared, mut agreed, mut apart_clear) = (0, shared, false);
    let mut shifts = Shifts::default();
    let runs = want
        .tokens
        .iter()
        .zip(want.rows)
        .zip(got.tokens.iter().zip(got.rows));
    for (i, ((wt, wr), (gt, gr))) in runs.enumerate() {
        let (clear, disagree) = (band.clear, band.disagree);
        band.add_at(&bits(gr), &bits(wr), floor_of(i));
        shifts.add(i, gr, wr, floor_of(i), band.disagree > disagree);
        compared += 1;
        if wt != gt {
            apart_clear = band.clear > clear;
            // A token apart at a clear position is a disagree whatever the
            // rows' argmax reads.
            if apart_clear && band.disagree == disagree {
                band.disagree += 1;
            }
            agreed = i;
            break;
        }
    }
    let stopped = agreed < shared;
    let ends = !stopped && want.tokens.len() != got.tokens.len();
    let ok = shared > 0 && !ends && band.ok_at(pins);
    let mut red: Vec<String> = Vec::new();
    if shared == 0 {
        red.push("no position to compare".into());
    }
    if !band.aligned {
        red.push("rows of unequal width".into());
    }
    if apart_clear {
        red.push(format!(
            "tokens apart at position {agreed}, where the reference is clear"
        ));
    }
    if ends {
        red.push(format!(
            "a run ends at {shared} positions with every token agreeing, the other holds {}",
            want.tokens.len().max(got.tokens.len())
        ));
    }
    if band.disagree.saturating_sub(pins.clear) > 0 {
        red.push("clear top-1 disagreements over the pin".into());
    }
    if band.max > pins.max {
        red.push("max |Δlogit| over the pin".into());
    }
    if band.rms().is_nan() || band.rms() > pins.rms {
        red.push("rms |Δlogit| over the pin".into());
    }
    let left = if stopped && !apart_clear {
        format!(
            ", the tokens part at position {agreed} where the reference is not clear, so the {} \
             after it, on other contexts, are not compared",
            want.tokens.len() - agreed - 1
        )
    } else {
        String::new()
    };
    println!(
        "{} {what}: {compared} of the reference's {} positions compared{left}: band clear top-1 \
         {} of {} (pin {}, clear = {note}), max |Δlogit| {:.3e} (pin {}), rms {:.3e} (pin {}){}{}",
        if ok { "ok" } else { "FAIL" },
        want.tokens.len(),
        band.disagree,
        band.clear,
        pins.clear,
        band.max,
        pins.max,
        band.rms(),
        pins.rms,
        shifts.note(),
        if red.is_empty() {
            String::new()
        } else {
            format!("; red: {}", red.join("; "))
        }
    );
    Walk {
        band,
        compared,
        agreed,
        ok,
    }
}

/// How far the compared rows move the reference's top-2 gaps over a walk: the largest |shift| at
/// the head (positions 0–1) and beyond it, with its position, and each clear position whose top-1
/// the compared row flips. A shift is the reference's top1−top2 minus the compared row's logit
/// difference at the same two ids, so a clarity margin derived as twice the largest shift reads
/// off one run's line.
#[derive(Default)]
struct Shifts {
    head: f32,
    beyond: Option<(usize, f32)>,
    flips: Vec<(usize, f32, f32)>,
}

impl Shifts {
    fn add(&mut self, i: usize, got: &[f32], want: &[f32], floor: f32, flipped: bool) {
        if got.len() != want.len() || want.len() < 2 {
            return;
        }
        let (w1, top1, w2, top2) = crate::kld::top2(want);
        let gap = top1 - top2;
        let shift = gap - (got[w1] - got[w2]);
        if i < 2 {
            self.head = self.head.max(shift.abs());
        } else if self.beyond.is_none_or(|(_, s)| shift.abs() > s) {
            self.beyond = Some((i, shift.abs()));
        }
        if flipped && gap_is_clear(gap, floor) {
            self.flips.push((i, gap, shift));
        }
    }

    fn note(&self) -> String {
        let mut out = format!("; largest top-2 gap shift {:.4} at 0–1", self.head);
        if let Some((i, s)) = self.beyond {
            out += &format!(", {s:.4} beyond (position {i})");
        }
        for (i, gap, shift) in &self.flips {
            out += &format!(
                "; clear top-1 flipped at position {i} (margin {gap:.4}, shift {shift:.4})"
            );
        }
        out
    }
}

/// A generated token and the gap between the top two logits of the row it was taken from: what a
/// server's per-token probabilities give of a run (the top-2 log-probabilities differ by the
/// logits' gap, the normalizer cancels). `alt` is the row's runner-up id, which a derived clarity
/// floor reads to hold both runs compared to the same two ids at a position; [`parted`] does not
/// read it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pick {
    pub id: u32,
    pub gap: f32,
    pub alt: u32,
}

/// How two runs of one prompt compare, token for token, when each summed it in a split of its own
/// (a batched call sums by its row count, so two splits of one prompt are not bit-identical).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Parted {
    /// Every token equal, and as many.
    Same,
    /// The first position whose tokens differ, where neither run's row is clear: the two orders
    /// resolved a near-tie differently, and the positions after it ran on other contexts.
    Near { at: usize, want: Pick, got: Pick },
    /// The first position whose tokens differ, where a run's row is clear: not a re-lottery.
    Clear { at: usize, want: Pick, got: Pick },
    /// One run ends with every token of the shorter agreeing: `shared` positions, the longer
    /// holds `longer`.
    Ends { shared: usize, longer: usize },
}

impl Parted {
    /// Whether the runs are the same or part at a near-tie.
    pub fn ok(&self) -> bool {
        matches!(self, Parted::Same | Parted::Near { .. })
    }
}

/// Compare the runs `want` and `got` of the same ids, each a batched call of its own split, at
/// their first differing position: a position is clear when either run's row leads by `floor`
/// ([`gap_is_clear`]), and only a differing token at a clear position is red. The tokens after the
/// first difference ran on other contexts and are not compared.
///
/// # Panics
/// A gap that is not a number at the differing position: a row with no distribution has no gap to
/// read the position's clarity from.
pub fn parted(want: &[Pick], got: &[Pick], floor: f32) -> Parted {
    for (at, (&w, &g)) in want.iter().zip(got).enumerate() {
        if w.id != g.id {
            assert!(
                !w.gap.is_nan() && !g.gap.is_nan(),
                "position {at}: the tokens differ and a gap is not a number ({} and {})",
                w.gap,
                g.gap
            );
            return if gap_is_clear(w.gap, floor) || gap_is_clear(g.gap, floor) {
                Parted::Clear {
                    at,
                    want: w,
                    got: g,
                }
            } else {
                Parted::Near {
                    at,
                    want: w,
                    got: g,
                }
            };
        }
    }
    if want.len() == got.len() {
        Parted::Same
    } else {
        Parted::Ends {
            shared: want.len().min(got.len()),
            longer: want.len().max(got.len()),
        }
    }
}

/// What the leading passes of a DSpark run kept: how many passes lie inside the compared span and
/// how many of them kept every row (the draft's proposal was the target's next token).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Accepts {
    pub passes: usize,
    pub accepted: usize,
}

/// The passes of `kept` (rows kept a pass, in order, the first pass starting after position 0)
/// that end within the first `agreed` positions of [`walk`]: a pass past them ran on contexts the
/// walk found apart. `full` is the rows a pass keeps when the proposal is right.
pub fn accepts_in(kept: &[usize], full: usize, agreed: usize) -> Accepts {
    let (mut end, mut passes, mut accepted) = (1, 0, 0);
    for &k in kept {
        end += k;
        if end > agreed {
            break;
        }
        passes += 1;
        accepted += usize::from(k == full);
    }
    Accepts { passes, accepted }
}

/// An f32 row as the bits [`LogitsBand::add`] takes.
fn bits(row: &[f32]) -> Vec<u32> {
    row.iter().map(|v| v.to_bits()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rows a rounding apart are held and rows another token wrote are not: 16 rows a thousandth
    /// off pass a bound of 0.05; the same rows two places on are √2 of a row away, near enough,
    /// each of them, and red by the count; two of 16 such rows are held and three red, and one is
    /// where none is allowed; a NaN and a row that does not move are infinite; no row is red.
    #[test]
    fn a_row_a_rounding_away_is_held_and_another_tokens_is_not() {
        const W: usize = 512;
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut draw = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 40) as f32 / (1u32 << 23) as f32 - 1.0
        };
        let want: Vec<f32> = (0..16 * W).map(|_| draw()).collect();
        let near: Vec<f32> = want.iter().map(|v| v * 1.001).collect();
        let d = row_distances(&near, &want, W);
        assert!(
            d.len() == 16 && d.iter().all(|&d| (d - 1e-3).abs() < 1e-5),
            "{d:?}"
        );
        let judged = |d: &[f64]| {
            let v = rows_within(d, 0.05, seam_step_tokens(d.len()), 8);
            (v.over, v.whole, v.ok)
        };
        // Where none is allowed, one is red.
        let one = [&[1.0][..], &d[1..]].concat();
        assert!(rows_within(&d, 0.05, 0, 8).ok && judged(&one).2);
        assert!(!rows_within(&one, 0.05, 0, 8).ok);
        assert_eq!(judged(&d), (0, 0, true));
        let mut other = want.clone();
        other.rotate_left(2 * W);
        let apart = row_distances(&other, &want, W);
        assert!(apart.iter().all(|&d| (1.2..1.6).contains(&d)), "{apart:?}");
        assert_eq!(judged(&apart), (16, 2, false));
        let some = |n: usize| [&apart[..n], &d[n..]].concat();
        assert_eq!(judged(&some(2)), (2, 0, true));
        assert_eq!(judged(&some(3)), (3, 0, false));
        // Eight of 128, where 16 pass: one unit's, or across two.
        let run = |at: usize| -> Vec<f64> {
            let of = |i| if (at..at + 8).contains(&i) { 1.0 } else { 0.0 };
            (0..128).map(of).collect()
        };
        assert_eq!(judged(&run(40)), (8, 1, false));
        assert_eq!(judged(&run(44)), (8, 0, true));
        assert_eq!(row_distances(&[f32::NAN], &[1.0], 1), [f64::INFINITY]);
        assert_eq!(row_distances(&[0.0], &[0.0], 1), [f64::INFINITY]);
        assert_eq!(judged(&[]), (0, 0, false));
    }

    /// The seam verdict admits a requantized code in a few tokens and nothing systematic: one
    /// token over the sum-order band within the step (the RTX 5090's istaglue reading, 1.135 of
    /// the band) is held; every token at twice the band, under the step, is red by the count;
    /// one token past band and step is red by the size; an eighth plus one is red; a NaN token
    /// is red. Mutants: the count clause dropped (the systematic row passes), the size clause
    /// dropped (the far row passes), `NaN` read through `f64::max` (the NaN row passes).
    #[test]
    fn the_seam_admits_a_requantized_code_not_a_shift() {
        let (sum, step) = (5.865e-4, 5.85e-2);
        let mut flip = vec![7.0e-7; 64];
        flip[17] = 6.658e-4;
        let v = seam_verdict(&flip, sum, step);
        assert!(v.ok && v.over == 1 && v.allowed == 8, "{v:?}");
        assert!((v.max - 6.658e-4).abs() < 1e-12 && (v.rest - 7.0e-7).abs() < 1e-12);
        let shifted = vec![2.0 * sum; 64];
        let v = seam_verdict(&shifted, sum, step);
        assert!(!v.ok && v.over == 64 && v.max <= sum + step, "{v:?}");
        let mut far = vec![7.0e-7; 64];
        far[3] = 1.01 * (sum + step);
        assert!(!seam_verdict(&far, sum, step).ok);
        let mut nine = vec![7.0e-7; 64];
        for t in nine.iter_mut().take(9) {
            *t = 2.0 * sum;
        }
        let v = seam_verdict(&nine, sum, step);
        assert!(!v.ok && v.over == 9, "{v:?}");
        assert!(
            seam_verdict(&[2.0 * sum], sum, step).ok,
            "a one-token seam admits its token"
        );
        let mut nan = vec![7.0e-7; 64];
        nan[0] = f64::NAN;
        assert!(!seam_verdict(&nan, sum, step).ok);
        assert!(!seam_verdict(&[], sum, step).ok);
    }

    /// A four-wide row whose top-1 is `top`: over a margin the band reads
    /// as clear, or, unless `clear`, under it.
    fn row(top: usize, clear: bool) -> Vec<f32> {
        let mut r = vec![0.0; 4];
        r[top] = if clear { 5.0 } else { MARGIN_FLOOR / 2.0 };
        r
    }

    fn run<'a>(tokens: &'a [u32], rows: &'a [Vec<f32>]) -> Positions<'a> {
        Positions { tokens, rows }
    }

    /// Two runs that agree compare every position; a pin overrun is red
    /// whatever the tokens say.
    #[test]
    fn walk_compares_agreeing_runs_to_their_end_within_the_pins() {
        let rows = [row(1, true), row(2, true)];
        let w = walk("same", run(&[1, 2], &rows), run(&[1, 2], &rows));
        assert!(w.ok && w.compared == 2 && w.agreed == 2 && w.band.clear == 2);
        let mut far = rows.clone();
        far[1][2] += 2.0 * LOGITS_MAX_PIN as f32;
        assert!(!walk("far", run(&[1, 2], &rows), run(&[1, 2], &far)).ok);
    }

    /// A token apart where the reference is not clear ends the walk
    /// without a red: the row at that position is in the band, the ones
    /// after it are not.
    #[test]
    fn walk_stops_at_a_token_apart_where_the_reference_is_not_clear() {
        let want = [row(1, true), row(2, false), row(3, true)];
        let got = [row(1, true), row(0, false), row(0, true)];
        let w = walk("near-tie", run(&[1, 2, 3], &want), run(&[1, 0, 0], &got));
        assert!(w.ok && w.compared == 2 && w.agreed == 1);
        assert_eq!((w.band.clear, w.band.disagree), (1, 0));
    }

    /// A token apart where the reference is clear is a disagree.
    #[test]
    fn walk_is_red_at_a_token_apart_where_the_reference_is_clear() {
        let want = [row(1, true), row(2, true)];
        let got = [row(1, true), row(0, true)];
        let w = walk("clear", run(&[1, 2], &want), run(&[1, 0], &got));
        assert!(!w.ok && w.compared == 2 && w.agreed == 1 && w.band.disagree == 1);
    }

    /// A four-wide row whose top-1 is `top`, `gap` over every other value.
    fn gapped(top: usize, gap: f32) -> Vec<f32> {
        let mut r = vec![0.0; 4];
        r[top] = gap;
        r
    }

    /// A flip at a margin over `MARGIN_FLOOR` and under a wider floor is a disagree for `walk` and
    /// none for `walk_at` at that floor, which ends the walk there without a red; a flip over the
    /// wider floor is red for both.
    #[test]
    fn walk_at_reads_clarity_at_its_own_floor() {
        let floor = 4.0;
        let want = [gapped(1, 3.0)];
        let got = [gapped(2, 3.0)];
        let (tw, tg) = ([1u32], [2u32]);
        assert!(!walk("floor", run(&tw, &want), run(&tg, &got)).ok);
        let near = walk_at("floor", run(&tw, &want), run(&tg, &got), floor);
        assert!(near.ok && near.band.clear == 0 && near.band.disagree == 0);
        let want = [gapped(1, 5.0)];
        let got = [gapped(2, 5.0)];
        let far = walk_at("floor", run(&tw, &want), run(&tg, &got), floor);
        assert!(!far.ok && far.band.clear == 1 && far.band.disagree == 1);
    }

    /// A walk held to its own pins reds a distance the shared pins take, and keeps the shared
    /// walk's clarity and top-1 reading: a row moved by 1 in every lane (rms 1, max 1) stands
    /// in the shared band and over a narrower band's rms 0.51.
    #[test]
    fn walk_pinned_holds_its_own_pins() {
        let narrow = Pins {
            clear: LOGITS_CLEAR_PIN,
            max: 5.2,
            rms: 0.51,
        };
        let want = [gapped(1, 3.0)];
        let got = [gapped(1, 3.0).iter().map(|x| x + 1.0).collect::<Vec<f32>>()];
        let t = [1u32];
        assert!(walk_at("pins", run(&t, &want), run(&t, &got), MARGIN_FLOOR).ok);
        let own = walk_pinned("pins", run(&t, &want), run(&t, &got), MARGIN_FLOOR, narrow);
        assert!(!own.ok && own.band.clear == 1 && own.band.disagree == 0);
        assert!((own.band.rms() - 1.0).abs() < 1e-9 && own.band.max <= narrow.max);
        let near = [gapped(1, 3.0).iter().map(|x| x + 0.5).collect::<Vec<f32>>()];
        let held = walk_pinned("pins", run(&t, &want), run(&t, &near), MARGIN_FLOOR, narrow);
        assert!(held.ok);
    }

    fn picks(run: &[(u32, f32)]) -> Vec<Pick> {
        run.iter()
            .map(|&(id, gap)| Pick { id, gap, alt: id })
            .collect()
    }

    /// Two runs compare at their first differing position alone: equal ids are the same whatever the
    /// gaps; a split where both rows lead by less than the floor is a near tie, and a run's row that
    /// leads by the floor (either side) makes it clear; a shorter run with every token agreeing is
    /// red by name; the tokens after the first difference are not read.
    #[test]
    fn parted_reads_clarity_at_the_first_difference() {
        let f = MARGIN_FLOOR;
        let a = picks(&[(1, 5.0), (2, 0.1), (3, 4.0)]);
        assert_eq!(
            parted(&a, &picks(&[(1, 0.0), (2, 9.0), (3, 0.0)]), f),
            Parted::Same
        );
        let b = picks(&[(1, 5.0), (7, 0.2), (9, 4.0)]);
        let near = parted(&a, &b, f);
        assert_eq!(
            near,
            Parted::Near {
                at: 1,
                want: a[1],
                got: b[1]
            }
        );
        assert!(near.ok());
        // Either run's clear row is a clear position; a gap at the floor is clear.
        let c = picks(&[(1, 5.0), (7, f), (9, 4.0)]);
        assert!(matches!(parted(&a, &c, f), Parted::Clear { at: 1, .. }));
        assert!(matches!(parted(&c, &a, f), Parted::Clear { at: 1, .. }));
        assert!(!parted(&a, &c, f).ok());
        // The same split is a near tie at a wider floor and clear at a zero floor.
        assert!(parted(&a, &c, 2.0 * f).ok());
        assert!(matches!(parted(&a, &b, 0.0), Parted::Clear { at: 1, .. }));
        let short = picks(&[(1, 5.0), (2, 0.1)]);
        let ends = parted(&a, &short, f);
        assert_eq!(
            ends,
            Parted::Ends {
                shared: 2,
                longer: 3
            }
        );
        assert!(!ends.ok());
    }

    /// The passes counted are the ones ending inside the span, and an accept is a pass that kept
    /// every row.
    #[test]
    fn accepts_in_counts_the_passes_inside_the_span() {
        let kept = [2, 1, 2, 2, 1];
        assert_eq!(
            accepts_in(&kept, 2, 100),
            Accepts {
                passes: 5,
                accepted: 3
            }
        );
        // Positions 0..8 agree: the passes end at 3, 4, 6, 8, 9; the last is outside.
        assert_eq!(
            accepts_in(&kept, 2, 8),
            Accepts {
                passes: 4,
                accepted: 3
            }
        );
        assert_eq!(
            accepts_in(&kept, 2, 2),
            Accepts {
                passes: 0,
                accepted: 0
            }
        );
    }

    /// A run that ends first while the tokens agree, and rows of another
    /// width, are red by name.
    #[test]
    fn walk_is_red_on_a_run_that_ends_first_and_on_unequal_widths() {
        let rows = [row(1, true), row(2, true), row(3, true)];
        let short = walk("short", run(&[1, 2, 3], &rows), run(&[1, 2], &rows[..2]));
        assert!(!short.ok && short.compared == 2 && short.agreed == 2);
        let narrow = [vec![5.0, 0.0, 0.0]];
        let width = walk("width", run(&[1], &rows[..1]), run(&[1], &narrow));
        assert!(!width.ok && !width.band.aligned);
    }
}
