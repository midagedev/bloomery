//! Shared pieces of the `_prefetch` twins' tests: a small generator, and the
//! read-set check that ties a twin's prefetch span to the units its plain
//! entry's row walk reads. A prefetch moves no value, so a span off by a row
//! or a line changes no result and no equality test sees it; the walk's own
//! read set does.

/// A linear congruential generator: the tests' fixed seeds make every case
/// reproducible.
pub(crate) struct Lcg(pub u32);

impl Lcg {
    pub(crate) fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0
    }

    /// A value in `[0.5, 1.5)`: never zero, so a perturbed term shows in a sum.
    pub(crate) fn half_to_one_and_a_half(&mut self) -> f32 {
        0.5 + (self.next_u32() >> 8) as f32 / (1u32 << 24) as f32
    }

    /// The bits of a finite f16 in `[1, 2)` whose mantissa bits 0 and 8 are
    /// clear: a scale a [`FLIP`] raises, never to an infinity or a NaN.
    pub(crate) fn f16_scale_bits(&mut self) -> u16 {
        0x3c00 | ((self.next_u32() >> 16) as u16 & 0x03ff & !(FLIP as u16))
    }

    /// A random word with the low bit of every byte clear, so a [`FLIP`] of it
    /// raises each of its four bytes by one: every perturbed term moves the
    /// same way and none cancels another.
    pub(crate) fn word_before_flip(&mut self) -> u32 {
        self.next_u32() & !FLIP
    }
}

/// The mask a read-set flip XORs into a unit: bits 0 and 8 of each 16-bit half
/// of a word, mantissa bits of an f16 scale (a large, finite change) and the
/// low bit of every code byte (a change of one in every code). A unit of a test
/// stack has these bits clear before the flip ([`Lcg::word_before_flip`]).
pub(crate) const FLIP: u32 = 0x0101_0101;

/// Checks that the units the walk of row `r` reads are exactly the units
/// `span(r)` names. `rows` rows of `row_units` units lie back to back; `span(r)`
/// is the half-open unit range `[first, end)` the prefetch of row `r` covers;
/// `run(flips)` flips ([`FLIP`]) the listed units of a fresh copy of the stack
/// and returns the walk's output for each row. For each offset `i` from
/// `margin` units before a row to `margin` after it (four, or the row's width
/// where that is less), every even row has its unit `i` flipped (so the flip
/// falls in that row's own units, or in an odd neighbour's, never in another
/// even row's); an even row's output must change exactly when the flipped unit
/// is in its span.
pub(crate) fn check_read_set(
    what: &str,
    (rows, row_units): (usize, usize),
    span: impl Fn(usize) -> (usize, usize),
    mut run: impl FnMut(&[usize]) -> Vec<f32>,
) {
    assert!(
        rows >= 5,
        "{what}: the check wants two even rows with an odd row between"
    );
    let base = run(&[]);
    assert_eq!(base.len(), rows, "{what}: one output a row");
    let mut failures = Vec::new();
    let margin = row_units.min(4) as i64;
    for i in -margin..row_units as i64 + margin {
        let flips: Vec<usize> = (0..rows)
            .step_by(2)
            .filter_map(|r| usize::try_from(r as i64 * row_units as i64 + i).ok())
            .filter(|&u| u < rows * row_units)
            .collect();
        let got = run(&flips);
        for r in (0..rows).step_by(2) {
            let Ok(unit) = usize::try_from(r as i64 * row_units as i64 + i) else {
                continue;
            };
            if unit >= rows * row_units {
                continue;
            }
            let (first, end) = span(r);
            let want = (first..end).contains(&unit);
            let changed = got[r].to_bits() != base[r].to_bits();
            if changed != want {
                failures.push(format!(
                    "row {r} offset {i} (unit {unit}): the walk {} it, the span {} it",
                    if changed { "reads" } else { "does not read" },
                    if want { "covers" } else { "does not cover" },
                ));
            }
        }
    }
    println!(
        "{what}: {} read-set disagreements over {rows} rows of {row_units} units",
        failures.len()
    );
    assert!(
        failures.is_empty(),
        "{what}: {} disagreements; first: {:?}",
        failures.len(),
        &failures[..failures.len().min(4)]
    );
}
