//! How a prompt call splits into bulk passes: chunks of thousands of rows that walk the layers
//! together, so a layer's off-card experts cross the link once a pass
//! (`bloomery_gpu::host::bulk`).
//!
//! A pass costs the link the same copies whatever its rows, and the card a time that grows with
//! them. Up to the rows where the two meet a longer pass is almost free; past them the prompt is
//! the card's. A pass's rows take card memory (their carry between layers) and a chunk's rows more
//! of it (the scratch of one layer), so both have a limit.

use std::ops::Range;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};

/// The limits of a family's bulk passes on one load.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BulkLimits {
    /// Rows a chunk takes at most.
    pub chunk_rows: usize,
    /// Rows a pass takes at most.
    pub pass_rows: usize,
    /// Rows a chunk is a multiple of, but for a pass's last: the batch tile of the products.
    pub grain: usize,
    /// The fewest ids a bulk pass is worth: a shorter prompt, and the ids past the last bulk pass
    /// when they are fewer, run as the family's small passes.
    pub least: usize,
}

/// One bulk pass: `rows` rows as chunks of `chunk` rows, the last holding the rest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BulkPass {
    pub rows: usize,
    pub chunk: usize,
}

impl BulkPass {
    /// A pass of `rows` rows under `l`: one chunk where it holds them, else as few chunks of whole
    /// tiles as the limit allows, of even size.
    #[must_use]
    pub fn of(rows: usize, l: &BulkLimits) -> BulkPass {
        if rows <= l.chunk_rows {
            return BulkPass { rows, chunk: rows };
        }
        let grain = l.grain.clamp(1, l.chunk_rows.max(1));
        let chunks = rows.div_ceil(l.chunk_rows / grain * grain);
        BulkPass {
            rows,
            chunk: rows.div_ceil(chunks).next_multiple_of(grain),
        }
    }

    /// The chunks the rows fill.
    #[must_use]
    pub fn chunks(&self) -> usize {
        self.rows.div_ceil(self.chunk)
    }
}

/// The bulk passes of a prompt of `n` ids, in order; the ids they leave at its end run as small
/// passes. Empty for a prompt under [`BulkLimits::least`]. Passes are of even size, so none pays a
/// layer's copies for a few rows; a rest shorter than the least pass is left over instead, when
/// that saves a pass.
#[must_use]
pub fn passes(n: usize, l: &BulkLimits) -> Vec<BulkPass> {
    if n == 0 || n < l.least || l.pass_rows == 0 {
        return Vec::new();
    }
    let rest = n % l.pass_rows;
    let whole = if n > l.pass_rows && rest < l.least {
        n - rest
    } else {
        n
    };
    let count = whole.div_ceil(l.pass_rows);
    let each = whole.div_ceil(count).next_multiple_of(l.grain.max(1));
    let each = each.min(l.pass_rows);
    // One chunk size for the call: its room is cut once.
    let chunk = BulkPass::of(each.min(whole), l).chunk;
    let mut left = whole;
    let mut out = Vec::with_capacity(count);
    while left > 0 {
        let rows = left.min(each);
        out.push(BulkPass { rows, chunk });
        left -= rows;
    }
    out
}

/// The walks of a call whose units hold `units` rows each, in order, where a walk takes whole units of at
/// most `most` rows in all: as few walks as hold them, and of those the cut whose widest walk is the
/// narrowest, so no walk pays a layer's copies for the few rows the others left. A unit of more rows than
/// `most` is a walk of its own.
#[must_use]
pub fn even_walks(units: &[usize], most: usize) -> Vec<Range<usize>> {
    let pack = |cap: usize| {
        let mut walks: Vec<Range<usize>> = Vec::new();
        let mut held = 0;
        for (i, &rows) in units.iter().enumerate() {
            match walks.last_mut() {
                Some(walk) if held + rows <= cap => {
                    walk.end = i + 1;
                    held += rows;
                }
                _ => {
                    walks.push(i..i + 1);
                    held = rows;
                }
            }
        }
        walks
    };
    let fewest = pack(most).len();
    // The narrowest cap that still packs them in as few.
    let (mut under, mut cap) = (0, most);
    while under + 1 < cap {
        let mid = under + (cap - under) / 2;
        if pack(mid).len() == fewest {
            cap = mid;
        } else {
            under = mid;
        }
    }
    pack(cap)
}

/// What the walks of a call cost past what every cut of it costs alike, in ns: what [`walk_widths`] orders
/// the cuts by.
#[derive(Clone, Copy, Debug)]
pub struct WalkPrice {
    /// The crossing of one walk's copies. They cross under its rows' work, so a walk takes the longer.
    pub copies: u64,
    /// The work of a row.
    pub row: u64,
    /// What a run of a walk's rows through the experts costs whatever it holds: every expert's last tile.
    pub run: u64,
    /// The most rows a run holds.
    pub run_rows: usize,
    /// The way back of what a walk borrows a row. The call's walks share one loan, the widest's.
    pub back: u64,
}

impl WalkPrice {
    /// The price of `n` rows as `walks` walks of at most `width`.
    #[must_use]
    pub fn of(&self, n: usize, (walks, width): (usize, usize)) -> u64 {
        let (n, walks, width) = (n as u64, walks.max(1) as u64, width.min(n) as u64);
        let runs = width.div_ceil(self.run_rows.max(1) as u64);
        let work = n * self.row / walks + runs * self.run;
        walks * self.copies.max(work) + width * self.back
    }
}

/// The widths the walks of a call of `n` rows in units of `unit` may have, each the most rows a walk takes
/// ([`even_walks`]) and none past `most`: the cheapest first, of two that cost the same the one of fewer
/// walks. A wider walk saves a run through the experts for each walk it spares and borrows more, so the best
/// width grows with the square root of the call.
#[must_use]
pub fn walk_widths(n: usize, (unit, most): (usize, usize), price: &WalkPrice) -> Vec<usize> {
    let units = n.div_ceil(unit.max(1));
    let mut cuts: Vec<(usize, usize)> = (1..=units)
        .map(|walks| (walks, units.div_ceil(walks) * unit))
        .filter(|&(_, width)| width <= most)
        .collect();
    // Of the counts that cut the units as wide, the walks are the fewest.
    cuts.dedup_by_key(|&mut (_, width)| width);
    cuts.sort_by_key(|&(walks, width)| (price.of(n, (walks, width)), walks));
    cuts.into_iter().map(|(_, width)| width).collect()
}

/// The widest of the widths the calls of up to `n` rows ask first ([`walk_widths`]): what a load makes room
/// for. `None` where no unit is within `most`.
#[must_use]
pub fn widest_walk(n: usize, (unit, most): (usize, usize), price: &WalkPrice) -> Option<usize> {
    (1..=n.div_ceil(unit.max(1)))
        .filter_map(|units| {
            let first = walk_widths(units * unit, (unit, most), price);
            first.first().copied()
        })
        .max()
}

/// The widest walk of whole units of `unit` rows, at most `most`, whose room is within the `lends` bytes a load
/// can borrow, `room` the bytes of a walk of so many rows; `None` where not a unit's is.
///
/// # Errors
/// `room`'s.
pub fn widest_lent<E>(
    (unit, most): (usize, usize),
    lends: usize,
    mut room: impl FnMut(usize) -> Result<usize, E>,
) -> Result<Option<usize>, E> {
    let unit = unit.max(1);
    for units in (1..=most / unit).rev() {
        if room(units * unit)? <= lends {
            return Ok(Some(units * unit));
        }
    }
    Ok(None)
}

/// The load line's words of the fewest ids a walk of whole layers pays from: `least`, over a link of `b_per_ms`
/// bytes a ms. Where the load's calls take no walk of as many rows, `widest` at the most, they say `none` and what
/// holds the walks under it: the link, where not one of `cap` rows, the most any takes, is enough; else the width
/// the lever `set` names; else the calls the load's context holds.
#[must_use]
pub fn least_words(
    (least, b_per_ms): (usize, u64),
    (widest, cap): (usize, usize),
    set: Option<&str>,
) -> String {
    let gbs = b_per_ms as f64 / 1e6;
    if least <= widest {
        return format!("least={least} link_gbs={gbs:.2}");
    }
    let why = match set {
        _ if least > cap => format!("no walk takes more than {cap}: the link is too slow"),
        Some(lever) => format!("the set width is {widest} rows ({lever})"),
        None => format!("the calls of this context ask walks of {widest} rows at most"),
    };
    format!("least=none link_gbs={gbs:.2} (a walk pays from {least} ids, and {why})")
}

/// `run` over `body` and the part of it that `at` names, out of it meanwhile and back in it whatever `run`
/// comes to, an unwind with it: what the part records of a call, a loan above all, is there for the calls
/// after. `None`, and `run` not called, where `body` has no such part.
pub fn beside<B, T, R>(
    body: &mut B,
    at: impl Fn(&mut B) -> &mut Option<T>,
    run: impl FnOnce(&mut B, &mut T) -> R,
) -> Option<R> {
    let mut part = at(body).take()?;
    // Nobody reads on past the unwind here: the part goes back as it stands and the unwind goes on.
    let ran = catch_unwind(AssertUnwindSafe(|| run(body, &mut part)));
    *at(body) = Some(part);
    match ran {
        Ok(r) => Some(r),
        Err(unwind) => resume_unwind(unwind),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WALK: usize = 16_384;

    fn rows(units: &[usize], walks: &[Range<usize>]) -> Vec<usize> {
        walks
            .iter()
            .map(|w| units[w.clone()].iter().sum())
            .collect()
    }

    /// 38,987 ids in units of 4,096 are ten units: three walks of 12,288 to 16,384 rows, none of them the
    /// two units a greedy cut leaves. Mutant: `pack(most)` gives 16,384, 16,384 and 6,219.
    #[test]
    fn a_calls_walks_are_as_even_as_its_units_allow() {
        let units: Vec<usize> = [4_096; 9].into_iter().chain([2_123]).collect();
        let walks = even_walks(&units, WALK);
        assert_eq!(walks, [0..3, 3..6, 6..10]);
        assert_eq!(rows(&units, &walks), [12_288, 12_288, 14_411]);
    }

    /// Every unit is in one walk, in order, no walk passes the most, and there are as few as a greedy cut
    /// makes, whatever the units' sizes.
    #[test]
    fn walks_cover_the_units_in_as_few_as_hold_them() {
        for seed in 1..400usize {
            let units: Vec<usize> = (0..seed % 23 + 1)
                .map(|i| (seed * 7_919 + i * 104_729) % 4_096 + 1)
                .collect();
            let walks = even_walks(&units, WALK);
            let mut at = 0;
            for w in &walks {
                assert_eq!(w.start, at, "{units:?}: {walks:?}");
                at = w.end;
            }
            assert_eq!(at, units.len());
            assert!(rows(&units, &walks).iter().all(|&r| r <= WALK), "{units:?}");
            let (mut greedy, mut held) = (1, 0);
            for &u in &units {
                if held + u > WALK {
                    (greedy, held) = (greedy + 1, 0);
                }
                held += u;
            }
            assert_eq!(walks.len(), greedy, "{units:?}");
        }
        assert!(even_walks(&[], WALK).is_empty());
        assert_eq!(even_walks(&[20_000, 1], WALK), [0..1, 1..2]);
    }

    /// An RTX 5090's walks of Flash-Next's GSQ-RCO file: 18.4 GB of copies at 21.41 GB/s, 48 layers of 512
    /// experts at 2 us each a run, 170.2 kB borrowed a row.
    const PRICE: WalkPrice = WalkPrice {
        copies: 859_000_000,
        row: 150_000,
        run: 49_152_000,
        run_rows: usize::MAX,
        back: 7_950,
    };
    const UNIT: usize = 4_096;
    const MOST: usize = 40_960;

    /// The walks of a call of `n` rows cut at `width`.
    fn cut(n: usize, width: usize) -> usize {
        let units: Vec<usize> = (0..n).step_by(UNIT).map(|at| UNIT.min(n - at)).collect();
        even_walks(&units, width).len()
    }

    /// A short call is one walk, a longer one a few wide ones: 9,535 rows one walk, 38,987 two of five units,
    /// 129,736 four of eight. Mutants: the price without the way back makes one walk of 38,987, and without the
    /// run's cost five.
    #[test]
    fn a_longer_call_takes_wider_walks_as_far_as_their_room_pays() {
        let first = |n| walk_widths(n, (UNIT, MOST), &PRICE)[0];
        assert_eq!((first(9_535), cut(9_535, first(9_535))), (12_288, 1));
        assert_eq!((first(38_987), cut(38_987, first(38_987))), (20_480, 2));
        assert_eq!((first(129_736), cut(129_736, first(129_736))), (32_768, 4));
        assert_eq!(widest_walk(131_072, (UNIT, MOST), &PRICE), Some(32_768));
        assert_eq!(widest_walk(131_072, (UNIT, UNIT - 1), &PRICE), None);
    }

    /// The price of 38,987 rows at three walks in runs of 8,192 rows and at two in one run each: four runs
    /// fewer less 4,096 rows more room. Mutant: one run a walk whatever `run_rows` prices the first three.
    #[test]
    fn a_run_of_fewer_rows_is_paid_for_as_often_as_a_walk_needs_it() {
        let narrow = WalkPrice {
            run_rows: 8_192,
            ..PRICE
        };
        let (was, now) = (narrow.of(38_987, (3, WALK)), PRICE.of(38_987, (2, 20_480)));
        assert_eq!(was - now, 4 * PRICE.run - 4_096 * PRICE.back);
    }

    /// Where the copies take longer than the rows' work, a call takes fewer walks: 65,536 rows are four at
    /// 21.41 GB/s, whose copies lie under the work, and three at 6 GB/s. Mutant: the copies beside the work and
    /// not under it make two on the fast link.
    #[test]
    fn a_slow_link_asks_fewer_walks() {
        let slow = WalkPrice {
            copies: 3_065_000_000,
            back: 28_400,
            ..PRICE
        };
        let first = |price| walk_widths(65_536, (UNIT, MOST), price)[0];
        assert_eq!((first(&PRICE), cut(65_536, first(&PRICE))), (WALK, 4));
        assert_eq!((first(&slow), cut(65_536, first(&slow))), (24_576, 3));
    }

    /// A load takes the next walk down that its card lends room for: 170,216 bytes a row, 10.4 GB lend the
    /// widest asked, 4 GB one of five units and 0.5 GB not a unit. Mutant: the widest asked whatever is lent.
    #[test]
    fn a_load_short_of_room_takes_the_next_walk_down() {
        let lent = |lends| widest_lent((UNIT, 32_768), lends, |rows| Ok::<_, ()>(rows * 170_216));
        assert_eq!(lent(10_400_000_000), Ok(Some(32_768)));
        assert_eq!(lent(4_000_000_000), Ok(Some(20_480)));
        assert_eq!(lent(500_000_000), Ok(None));
        assert_eq!(
            widest_lent((UNIT, 32_768), 1, |_| Err("no room")),
            Err("no room")
        );
    }

    /// Each of the three that hold a load's walks under the least is named as itself: a width set to 4,096 rows on a
    /// link whose walks pay from 8,192 ids is the lever's doing, and no slow link; a walk of just as many rows pays.
    /// Mutant: `least > cap` as `least > widest` blames the link of 21.41 GB/s for the set width.
    #[test]
    fn a_load_without_a_walk_that_pays_says_what_holds_them_under_it() {
        const LEVER: Option<&str> = Some("BLOOMERY_BULK_WALK");
        let fast = |widest, set| least_words((8_192, 21_410_000), (widest, MOST), set);
        for (widest, set) in [(32_768, None), (16_384, LEVER), (8_192, LEVER)] {
            assert_eq!(fast(widest, set), "least=8192 link_gbs=21.41");
        }
        assert_eq!(
            fast(4_096, LEVER),
            "least=none link_gbs=21.41 (a walk pays from 8192 ids, and the set width is 4096 rows \
             (BLOOMERY_BULK_WALK))"
        );
        assert_eq!(
            fast(4_096, None),
            "least=none link_gbs=21.41 (a walk pays from 8192 ids, and the calls of this context ask walks of \
             4096 rows at most)"
        );
        for (widest, set) in [(MOST, None), (4_096, LEVER)] {
            assert_eq!(
                least_words((45_056, 3_000_000), (widest, MOST), set),
                "least=none link_gbs=3.00 (a walk pays from 45056 ids, and no walk takes more than 40960: the \
                 link is too slow)"
            );
        }
    }

    /// Every width is whole units within the most, named once, and cuts the call into as many walks as it was
    /// priced for; the prices ascend.
    #[test]
    fn the_widths_are_whole_units_in_the_order_of_their_price() {
        for n in (1..200_000).step_by(3_001) {
            let widths = walk_widths(n, (UNIT, MOST), &PRICE);
            let mut seen = widths.clone();
            seen.sort_unstable();
            seen.dedup();
            assert_eq!(seen.len(), widths.len(), "{n}: {widths:?}");
            assert!(!widths.is_empty(), "{n}");
            assert!(widths.iter().all(|w| w.is_multiple_of(UNIT) && *w <= MOST));
            let prices: Vec<u64> = (widths.iter())
                .map(|&w| PRICE.of(n, (cut(n, w), w)))
                .collect();
            assert!(prices.is_sorted(), "{n}: {widths:?} {prices:?}");
        }
        assert!(walk_widths(0, (UNIT, MOST), &PRICE).is_empty());
    }

    const L: BulkLimits = BulkLimits {
        chunk_rows: 4096,
        pass_rows: 20_160,
        grain: 192,
        least: 1536,
    };

    #[test]
    fn a_short_prompt_has_no_bulk_pass() {
        assert!(passes(0, &L).is_empty());
        assert!(passes(1535, &L).is_empty());
        assert_eq!(
            passes(1536, &L),
            [BulkPass {
                rows: 1536,
                chunk: 1536
            }]
        );
    }

    #[test]
    fn one_chunk_holds_4096_rows_and_a_row_more_makes_two_even_ones() {
        assert_eq!(passes(4096, &L)[0].chunks(), 1);
        let two = passes(4097, &L);
        assert_eq!((two.len(), two[0].chunks(), two[0].chunk), (1, 2, 2112));
    }

    /// Every id is in one pass or in the rest, the rest is under the least pass, no chunk or pass
    /// passes its limit, and every chunk but a pass's last is whole tiles.
    #[test]
    fn every_length_is_covered_inside_the_limits() {
        for n in (1..90_000).step_by(37) {
            let p = passes(n, &L);
            let rows: usize = p.iter().map(|p| p.rows).sum();
            assert!(rows <= n && n - rows < L.least, "{n}: {rows}");
            assert!(
                p.iter()
                    .all(|q| q.chunk == p[0].chunk && q.rows <= p[0].rows),
                "{n}"
            );
            for p in &p {
                assert!(
                    p.rows <= L.pass_rows && p.chunk <= L.chunk_rows,
                    "{n}: {p:?}"
                );
                assert!(p.chunks() == 1 || p.chunk % L.grain == 0, "{n}: {p:?}");
                assert!(p.rows > (p.chunks() - 1) * p.chunk, "{n}: {p:?}");
            }
        }
    }

    /// A few ids past a whole pass run as small passes, not as a second set of copies.
    #[test]
    fn a_small_rest_is_left_over() {
        let p = passes(20_160 + 256, &L);
        assert_eq!((p.len(), p[0].rows), (1, 20_160));
        let p = passes(20_160 + 4_000, &L);
        assert_eq!(p.len(), 2);
        assert!(p[0].rows.abs_diff(p[1].rows) <= 192);
    }

    /// A loan two owners deep is still on the record behind a walk that unwinds, and behind one that ends.
    /// Mutant: `run` outside `catch_unwind` loses the record, so a later call finds nothing owed.
    #[test]
    fn a_walk_that_unwinds_leaves_its_loan_on_the_record() {
        #[derive(Default)]
        struct Body {
            bulk: Option<Owner>,
            walked: usize,
        }
        #[derive(Default)]
        struct Owner {
            loan: Option<u32>,
        }
        let walk = |body: &mut Body, unwinds: bool| {
            beside(
                body,
                |b| &mut b.bulk,
                |body, bulk| {
                    beside(
                        bulk,
                        |b| &mut b.loan,
                        |_, lent| {
                            (*lent, body.walked) = (*lent + 1, body.walked + 1);
                            assert!(!unwinds, "planted");
                            *lent
                        },
                    )
                },
            )
        };
        let mut body = Body::default();
        assert_eq!(walk(&mut body, true), None);
        body.bulk = Some(Owner { loan: Some(7) });
        assert_eq!(walk(&mut body, false), Some(Some(8)));
        let unwound = catch_unwind(AssertUnwindSafe(|| walk(&mut body, true)));
        let said = unwound.expect_err("the walk unwinds");
        assert_eq!(said.downcast_ref::<&str>(), Some(&"planted"));
        assert_eq!(body.walked, 2);
        assert_eq!(body.bulk.and_then(|b| b.loan), Some(9));
    }
}
