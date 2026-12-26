//! The record rule against the step's, on the host's transcription of both: whatever a verify ran and
//! refused, the state and every output are the steps' of the rows that stand, bit for bit.

use super::super::HEAD;
use super::super::delta::column_dot_host as dot;
use super::twin::{Faulted, Row, Twin};
use super::{RECORD_ROWS, UNWRITTEN};

/// Position `p`'s row, or the row a draft put there in its place (`wrong`): values with rounding in every
/// product.
fn row(p: u32, wrong: bool, n_v: usize) -> Row {
    let mut x = u64::from(p) * 2 + u64::from(wrong) + 11;
    let mut next = |scale: f32, base: f32| {
        x = x
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        base + scale * ((x >> 40) as f32 / (1u64 << 24) as f32 - 0.5)
    };
    let mut rows = |n: usize, scale: f32, base: f32| (0..n).map(|_| next(scale, base)).collect();
    Row {
        q: rows(n_v * HEAD, 0.2, 0.0),
        k: rows(n_v * HEAD, 0.2, 0.0),
        v: rows(n_v * HEAD, 2.0, 0.0),
        beta: rows(n_v, 0.5, 0.5),
        decay: rows(n_v * HEAD, 0.1, 0.93),
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Verifies of every shape the walk takes, each keeping from one row to all, against the steps of the kept
/// rows. The refused rows' positions run again with their own rows, over the refused rows' records.
///
/// Mutants: the second unit's launch with `commit` (a refused row of the first unit is in the state);
/// the update recorded before β or the decay left out of the fold (the state drifts); the state stamped
/// past `pos` (the next launch faults).
#[test]
fn what_a_verify_leaves_is_what_the_kept_rows_steps_leave() {
    const NV: usize = 2;
    let (mut steps, mut verify) = (Twin::new(NV, RECORD_ROWS), Twin::new(NV, RECORD_ROWS));
    // The rows the state stands at, and the rows kept.
    let (mut from, mut pos) = (0u32, 0u32);
    let shapes = [(1usize, 1usize), (1, 2), (2, 2)];
    for pass in 0..12usize {
        let (a, b) = shapes[pass % shapes.len()];
        let kept = 1 + (pass * 5 + 2) % (a + b);
        let rows: Vec<Row> = (0..a + b)
            .map(|t| row(pos + t as u32, t >= kept, NV))
            .collect();
        let first = verify.records((from, pos), &rows[..a], true, dot).unwrap();
        let second = verify
            .records((pos, pos + a as u32), &rows[a..], false, dot)
            .unwrap();
        from = pos;
        for (t, out) in first.iter().chain(&second).take(kept).enumerate() {
            let want = steps.step(&row(pos + t as u32, false, NV), dot);
            assert_eq!(bits(out), bits(&want), "pass {pass} row {t} of {a}|{b}");
        }
        pos += kept as u32;
        let mut settled = verify.clone();
        settled.records((from, pos), &[], true, dot).unwrap();
        assert_eq!(bits(&settled.state), bits(&steps.state), "pass {pass}");
        assert_eq!((settled.stamp, steps.stamp), (pos, pos));
    }
}

/// A launch on a state that stands elsewhere, over a slot of another position, or past the ring faults.
#[test]
fn a_launch_out_of_place_faults() {
    let mut t = Twin::new(1, RECORD_ROWS);
    assert_eq!(t.marks, [UNWRITTEN; RECORD_ROWS]);
    let rows: Vec<Row> = (0..RECORD_ROWS as u32).map(|p| row(p, false, 1)).collect();
    assert_eq!(
        t.records((1, 1), &rows[..1], true, dot),
        Err(Faulted),
        "the stamp is 0"
    );
    assert_eq!(
        t.records((0, 2), &rows[..1], true, dot),
        Err(Faulted),
        "no record of 0"
    );
    t.records((0, 0), &rows[..4], true, dot).unwrap();
    assert_eq!(
        t.records((0, 4), &rows[..5], true, dot),
        Err(Faulted),
        "past the ring"
    );
    t.records((0, 4), &rows[..4], true, dot).unwrap();
    assert_eq!(
        t.records((0, 4), &rows[..1], true, dot),
        Err(Faulted),
        "the state moved on"
    );
}
