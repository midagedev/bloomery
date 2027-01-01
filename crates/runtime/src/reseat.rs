//! Which experts the card holds behind a prompt's last row, from the rows' own routing: the counts a
//! layer's pick ranks by ([`SwapRule::call_pick`]). The text after a prompt routes much as the prompt's
//! end does, so a load fresh from its file, whose card holds an id prefix, is far from the set it needs,
//! and a server that has run is near it.
//!
//! - **What an expert is worth.** The share of the call's last [`ROWS`] rows that routed to it, and where
//!   a decode ran before this sequence ([`SwapRule::prior`]), half that share and half the decode's: the
//!   set a decode made serves most texts, and one prompt says little of the next. Counts of the prompt
//!   alone lose to doing nothing on a warm server (`docs/perf-tried.md`).
//! - **What a move costs.** The host reads an expert's bytes from its memory at 110 to 127 GB/s and the
//!   link carries them at 25 to 28, so a copy costs what the host spends on [`PAY`] picks of the expert,
//!   whatever the expert's bytes. A move from an expert worth `v` to one worth `c` saves `c - v` picks a
//!   token, and pays back within `H` tokens where `(c - v) H >= PAY`.
//! - **How the bar enters.** A layer's pick moves while the candidate's count is above the victim's. The
//!   counts here are the worth in [`UNIT`]s, a resident's with the bar on top: the pick of the most used
//!   is then the pick of the moves that pay back.
//!
//! [`SwapRule::call_pick`]: crate::swaprule::SwapRule::call_pick
//! [`SwapRule::prior`]: crate::swaprule::SwapRule::prior

use std::cmp::Reverse;
use std::num::NonZeroU32;

/// The rows of a call a pick counts, its last: the text after a prompt routes as its end does, not as the
/// whole of it (`docs/perf-tried.md`).
pub const ROWS: usize = 2048;

/// The host bytes a call's last [`ROWS`] rows take, a routed id a word: `planes` visits of a layer, `used`
/// experts a row.
#[must_use]
pub const fn tail_bytes(planes: usize, used: usize) -> usize {
    planes * ROWS * used * size_of::<u32>()
}

/// The picks of an expert the host serves in the time the link carries its bytes: 110 to 127 GB/s against
/// 25 to 28, four and a half times.
pub const PAY: f64 = 4.5;

/// The tokens after a call within which a move has to pay back, where a family picks by default: the best
/// of 32, 64 and 128 on a warm server (`docs/perf-tried.md`).
pub const TOKENS: NonZeroU32 = NonZeroU32::new(32).unwrap();

/// A worth of 1: an expert every row routes to.
const UNIT: f64 = 65_536.0;

/// How a call's pick chooses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    /// The most used of the call's last rows take the pool, whatever a move costs.
    Replace,
    /// The moves that pay back within so many tokens (the module doc).
    Pays { tokens: NonZeroU32 },
}

impl Policy {
    /// `counts`, how many of the `rows` rows routed to each expert of a layer, made what the layer's pick
    /// ranks by; `on_card` says which experts it holds, `prior` what a decode before the sequence used.
    pub fn worth(
        self,
        counts: &mut [u32],
        rows: u32,
        prior: Option<&[f64]>,
        on_card: impl Fn(u32) -> bool,
    ) {
        let Policy::Pays { tokens } = self else {
            return;
        };
        let bar = PAY / f64::from(tokens.get());
        let per = 1.0 / f64::from(rows.max(1));
        for (id, count) in (0u32..).zip(counts.iter_mut()) {
            let now = f64::from(*count) * per;
            let was = prior.and_then(|p| p.get(id as usize));
            let worth = was.map_or(now, |was| 0.5 * now + 0.5 * was);
            let held = if on_card(id) { bar } else { 0.0 };
            // At most 1 + PAY of units, far inside the word.
            *count = ((worth + held) * UNIT).round() as u32;
        }
    }
}

/// Ready `counts`, what a layer's pick ranks by, for a pick that leaves the residents `stays` names where they
/// are: their words, and those of the residents (`seated`) a pick of every seat keeps, go past any count, which a
/// pick ranks first and never takes for a victim. Nothing changes where no resident stays.
///
/// Such a pick, then one with the same counts and nobody held, makes the moves one pick of every seat makes, but
/// for which of two equal counts gets the seat: the first gives the seats it may use to the hottest that come in,
/// the second gives the held ones to the rest of them, and neither moves an expert the other moved.
pub fn hold(counts: &mut [u32], seated: impl Fn(u32) -> bool, stays: impl Fn(u32) -> bool) {
    // (count, resident, id) in a pick's order: hottest first, then the lower id.
    let mut ranked: Vec<(u32, bool, u32)> = (0u32..)
        .zip(counts.iter())
        .map(|(id, &c)| (c, seated(id), id))
        .filter(|&(c, resident, _)| resident || c > 0)
        .collect();
    if !ranked
        .iter()
        .any(|&(_, resident, id)| resident && stays(id))
    {
        return;
    }
    let seats = ranked.iter().filter(|r| r.1).count();
    ranked.sort_unstable_by_key(|&(c, _, id)| (Reverse(c), id));
    for (rank, &(_, resident, id)) in ranked.iter().enumerate() {
        if resident && (rank < seats || stays(id)) {
            counts[id as usize] = u32::MAX;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::swaprule::{Flip, KeptRows, Shape, SwapParams, SwapRule};

    /// One layer of eight experts, 0 to 3 on the card.
    fn rule() -> SwapRule {
        let shape = Shape {
            experts: 8,
            top_k: 2,
            max_rows: 4,
        };
        let order: Vec<u32> = (0..8).collect();
        SwapRule::new(SwapParams::mid(1), shape, &[&order], &[4]).expect("the rule")
    }

    /// The moves of `policy` by `counts` over `rows` rows.
    fn moves(r: &SwapRule, policy: Policy, counts: &[u32], rows: u32) -> Vec<(u32, u32)> {
        let (mut counts, mut flips) = (counts.to_vec(), Vec::new());
        let prior = r.prior(0).expect("layer 0");
        policy.worth(&mut counts, rows, prior, |id| id < 4);
        r.call_pick(0, &counts, usize::MAX, 1, &mut flips)
            .expect("the pick");
        flips.iter().map(|f: &Flip| (f.admit, f.evict)).collect()
    }

    fn pays(tokens: u32) -> Policy {
        Policy::Pays {
            tokens: NonZeroU32::new(tokens).expect("a token"),
        }
    }

    /// 100 rows; the card's 0 to 3 routed 30, 2, 0, 20 times, the host's 4 to 7 routed 40, 15, 14, 1.
    /// Over 32 tokens a move pays from .140625 on: 4 over 2 (.40) and 5 over 1 (.13) no more. Over 64
    /// (.0703) both, and 6 finds no victim left it clears (.14 - .20). The most used take all they can.
    #[test]
    fn a_move_pays_back_or_is_not_made() {
        let (r, counts) = (rule(), [30, 2, 0, 20, 40, 15, 14, 1]);
        assert_eq!(moves(&r, pays(32), &counts, 100), [(4, 2)]);
        assert_eq!(moves(&r, pays(64), &counts, 100), [(4, 2), (5, 1)]);
        assert_eq!(moves(&r, Policy::Replace, &counts, 100), [(4, 2), (5, 1)]);
        // The rows count, not the count: the same share of 2,048 rows moves the same.
        let many = counts.map(|c| c * 20);
        assert_eq!(moves(&r, pays(32), &many, 2000), [(4, 2)]);
    }

    /// A decode before the sequence routed every row to the card's 2 and 3, and the prompt none of its
    /// rows: 2 is worth .5 + the bar and stays where the prompt alone would send it to the host, while 1,
    /// used by neither, goes.
    #[test]
    fn what_a_decode_used_before_keeps_its_seat() {
        let mut r = rule();
        // 400 kept rows: ten times over what a heat settles at.
        for pass in 1..=100 {
            for row in 0..4 {
                r.observe(0, row, &[2, 3]).expect("a row");
            }
            r.end_pass(KeptRows::prefix(4)).expect("the pass");
            let plan = r.plan(pass).expect("a boundary");
            assert!(plan.is_empty(), "nothing off the card was routed");
        }
        assert!(!r.call_history(0), "a call at 0 clears the heat");
        let prior = r.prior(0).expect("layer 0").expect("a decode ran");
        assert!(
            (prior[2] - 1.0).abs() < 0.11 && prior[1] == 0.0,
            "{prior:?}"
        );
        let counts = [30, 0, 0, 20, 40, 45, 0, 0];
        assert_eq!(moves(&r, pays(32), &counts, 100), [(5, 1)]);
        assert_eq!(moves(&rule(), pays(32), &counts, 100), [(5, 1), (4, 2)]);
        // The next sequence's call at 0 finds no decode behind it: the prompt speaks alone again.
        assert!(!r.call_history(0));
        assert_eq!(r.prior(0), Ok(None));
        assert!(r.prior(1).is_err());
    }

    /// 96 experts, 40 of them on the card, over 200 draws of counts without ties: a pick with 12 residents
    /// held moves none of those, and the pick after it with none held leaves the card one pick leaves, in as
    /// many moves.
    #[test]
    fn a_pick_with_seats_held_then_one_without_is_one_pick() {
        const EXPERTS: u32 = 96;
        const CARD: u32 = 40;
        let shape = Shape {
            experts: EXPERTS as usize,
            top_k: 2,
            max_rows: 4,
        };
        let order: Vec<u32> = (0..EXPERTS).collect();
        let fresh = || {
            SwapRule::new(SwapParams::mid(1), shape, &[&order], &[CARD as usize]).expect("the rule")
        };
        let picked = |r: &mut SwapRule, counts: &[u32]| -> Vec<(u32, u32)> {
            let mut flips = Vec::new();
            r.call_pick(0, counts, usize::MAX, 1, &mut flips)
                .expect("the pick");
            r.settle(&flips).expect("the moves");
            flips.iter().map(|f| (f.admit, f.evict)).collect()
        };
        let card = |r: &SwapRule| -> Vec<u32> {
            let mut ids: Vec<u32> = r.live(0).expect("layer 0").collect();
            ids.sort_unstable();
            ids
        };
        let held = |id: u32| (28..CARD).contains(&id);
        let mut seed = 0x2545_f491_u32;
        let (mut first, mut second) = (0, 0);
        for draw in 0..200 {
            // A shuffle of 1 ..= 96: no two counts are equal.
            let mut counts: Vec<u32> = (1..=EXPERTS).collect();
            for i in (1..counts.len()).rev() {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                counts.swap(i, (seed >> 8) as usize % (i + 1));
            }
            let (mut one, mut two) = (fresh(), fresh());
            let whole = picked(&mut one, &counts);
            let mut some = counts.clone();
            let resident = card(&two);
            hold(&mut some, |id| resident.contains(&id), held);
            let under = picked(&mut two, &some);
            assert!(
                under.iter().all(|&(_, evict)| !held(evict)),
                "draw {draw}: a held resident left: {under:?}"
            );
            let after = picked(&mut two, &counts);
            assert!(
                after.iter().all(|&(_, evict)| held(evict)),
                "draw {draw}: the second pick moved a seat the first had filled: {after:?}"
            );
            assert_eq!(card(&two), card(&one), "draw {draw}");
            assert_eq!(
                under.len() + after.len(),
                whole.len(),
                "draw {draw}: {under:?} then {after:?} for {whole:?}"
            );
            (first, second) = (first + under.len(), second + after.len());
        }
        assert!(first > 0 && second > 0, "{first} and {second} moves");
    }
}
