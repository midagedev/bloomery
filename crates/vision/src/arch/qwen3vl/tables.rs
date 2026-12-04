//! The host tables the Qwen3-VL tower's kernels read: the patches of a grid in the tower's merge
//! order, the `(cos, sin)` rows of its 2D rotary embedding and the bilinear resize of its learned
//! position table. Host rules and nothing else — no device code and no encoder arithmetic live in
//! this crate ([`crate`]). The Metal tower (`metal`'s `vision`) holds its kernels to these
//! builders. The CUDA tower keeps copies of its own — `gpu-vision`'s `rope2d` (`merge_order`,
//! `RopeTable72`) and `pos_bilinear` (`pos_bilinear_ref`) — and no test compares them with
//! these.
//!
//! The rotary rows are llama.cpp's vision RoPE cache (`ggml_rope_cache_init` /
//! `ggml_mrope_cache_init`, vision mode): a head of [`HEAD_DIM`] values turns in [`PAIRS`] pairs,
//! the first half of the pairs by the patch's row, the second half by its column; the scale
//! `theta^(−2/pairs)`, an angle the position times the scale to the pair's power, formed by
//! multiplying the running angle by the scale after every pair; `cos` and `sin` of the f32 angle,
//! correctly rounded.
//!
//! The position rows are llama.cpp's `resize_position_embeddings` (`ggml_interpolate`, bilinear with
//! align-corners) and the merge reorder after it: per output row the patch `(y, x)` of the grid in
//! merge order; per axis the scale `(n − 1) / (side − 1)` in f32 (`n / side` when the grid or the
//! table is one wide), the source coordinate `i / scale`, its floor and the next, both clamped to
//! the table, the weight of the second; then `a·(1−dx)·(1−dy) + b·dx·(1−dy) + c·(1−dx)·dy + d·dx·dy`
//! over the table values `a, b, c, d`, each product left to right and the four terms added left to
//! right, every operation rounded on its own.

/// Values in one attention head of the Qwen3-VL tower.
pub const HEAD_DIM: usize = 72;

/// Pairs one such head turns: half the head, each pair `(x[j], x[j + 36])`.
pub const PAIRS: usize = HEAD_DIM / 2;

/// Angles per axis: the rows take half the pairs, the columns the rest.
const PER_AXIS: usize = PAIRS / 2;

/// Patches per side of a merge group: the tower's output rows come in groups of [`MERGE`]².
pub const MERGE: usize = 2;

/// Rows of the learned position table, a side: a `side × side` grid.
pub const POS_SIDE: usize = 48;

/// The RoPE base of the tower's vision RoPE: a constant of llama.cpp's graph
/// (`ggml_rope_multi(…, 10000, …)`), not a key of the file.
pub const ROPE_BASE: f32 = 10_000.0;

/// The patches `(row, column)` of an `n_h × n_w` grid in raster order.
pub fn raster(n_h: usize, n_w: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..n_h).flat_map(move |h| (0..n_w).map(move |w| (h, w)))
}

/// The patches `(row, column)` of an `n_h × n_w` grid in merge order: groups of `merge × merge`
/// patches in raster order, the patches of a group in raster order inside it — the order of the
/// crate's `PatchLayout` with a `merge` above one.
///
/// # Panics
/// On a grid a side of which is not a multiple of `merge`: a partial merge group has no place in
/// the order, and dropping it would leave a table shorter than its grid.
pub fn merge_order(n_h: usize, n_w: usize, merge: usize) -> impl Iterator<Item = (usize, usize)> {
    assert!(
        merge > 0 && n_h.is_multiple_of(merge) && n_w.is_multiple_of(merge),
        "a {n_h}x{n_w} grid is not whole {merge}x{merge} merge groups"
    );
    (0..n_h / merge).flat_map(move |gy| {
        (0..n_w / merge).flat_map(move |gx| {
            (0..merge)
                .flat_map(move |dy| (0..merge).map(move |dx| (gy * merge + dy, gx * merge + dx)))
        })
    })
}

/// The angles of one axis of the rotary table: per position `p` of `n`, the [`PER_AXIS`]
/// `(cos, sin)` pairs of the angles `p · theta_scale^k`, patch-major — pair `k` of position `p`
/// at `[2 (p · PER_AXIS + k)]`. The row axis's table is built over the grid's rows, the column
/// axis's over its columns.
#[derive(Clone, Debug, PartialEq)]
pub struct RopeAxis {
    pub positions: usize,
    pub cs: Vec<f32>,
}

impl RopeAxis {
    /// The angles of `n` positions `0 .. n` at RoPE base `theta`.
    #[must_use]
    pub fn new(n: usize, theta: f32) -> RopeAxis {
        let theta_scale = f64::from(theta).powf(f64::from(-2.0f32 / PAIRS as f32)) as f32;
        let mut cs = Vec::with_capacity(n * 2 * PER_AXIS);
        for pos in 0..n {
            let mut angle = pos as f32;
            for _ in 0..PER_AXIS {
                cs.push(f64::from(angle).cos() as f32);
                cs.push(f64::from(angle).sin() as f32);
                angle *= theta_scale;
            }
        }
        RopeAxis { positions: n, cs }
    }
}

/// Per patch, the `(cos, sin)` of its [`PAIRS`] angles in the order the table was built over:
/// pair `j` of patch `p` at `cs[2·(p·PAIRS + j) ..]`.
#[derive(Clone, Debug, PartialEq)]
pub struct RopeTable72 {
    pub n_h: usize,
    pub n_w: usize,
    pub cs: Vec<f32>,
}

impl RopeTable72 {
    /// The table of the patches `coords` (each `(row, column)` of an `n_h × n_w` grid, in the
    /// order the rows are wanted) at RoPE base `theta`, each patch's row by the module's rule.
    #[must_use]
    pub fn in_order(
        n_h: usize,
        n_w: usize,
        coords: impl IntoIterator<Item = (usize, usize)>,
        theta: f32,
    ) -> RopeTable72 {
        let theta_scale = theta_scale(theta);
        let mut cs = Vec::with_capacity(n_h * n_w * 2 * PAIRS);
        for (y, x) in coords {
            for pos in [y, x] {
                let mut angle = pos as f32;
                for _ in 0..PER_AXIS {
                    cs.push(f64::from(angle).cos() as f32);
                    cs.push(f64::from(angle).sin() as f32);
                    angle *= theta_scale;
                }
            }
        }
        RopeTable72 { n_h, n_w, cs }
    }

    /// The table of an `n_h × n_w` patch grid at RoPE base `theta` in raster order.
    #[must_use]
    pub fn new(n_h: usize, n_w: usize, theta: f32) -> RopeTable72 {
        RopeTable72::in_order(n_h, n_w, raster(n_h, n_w), theta)
    }

    /// The table of an `n_h × n_w` patch grid at RoPE base `theta` in merge order (groups of
    /// `merge × merge` patches in raster order), from one axis table a side: the row of patch
    /// `(y, x)` is the row axis's `y` followed by the column axis's `x`, bit for bit what
    /// [`RopeTable72::in_order`] builds over [`merge_order`].
    ///
    /// # Panics
    /// On a grid a side of which is not a multiple of `merge` ([`merge_order`]).
    #[must_use]
    pub fn in_merge_order(n_h: usize, n_w: usize, merge: usize, theta: f32) -> RopeTable72 {
        let order = merge_order(n_h, n_w, merge);
        let (rows, cols) = (RopeAxis::new(n_h, theta), RopeAxis::new(n_w, theta));
        let axis = 2 * PER_AXIS;
        let mut cs = Vec::with_capacity(n_h * n_w * 2 * PAIRS);
        for (y, x) in order {
            cs.extend_from_slice(&rows.cs[y * axis..][..axis]);
            cs.extend_from_slice(&cols.cs[x * axis..][..axis]);
        }
        RopeTable72 { n_h, n_w, cs }
    }

    /// Patches the table covers.
    #[must_use]
    pub fn patches(&self) -> usize {
        self.cs.len() / (2 * PAIRS)
    }
}

/// The running angle's factor a pair: `theta^(−2/pairs)`.
fn theta_scale(theta: f32) -> f32 {
    f64::from(theta).powf(f64::from(-2.0f32 / PAIRS as f32)) as f32
}

/// ggml's per-axis scale of the bilinear resize: `(dst − 1) / (src − 1)` when both are wider
/// than one, else `dst / src`.
#[must_use]
pub fn pos_scale(dst: usize, src: usize) -> f32 {
    if dst > 1 && src > 1 {
        (dst - 1) as f32 / (src - 1) as f32
    } else {
        dst as f32 / src as f32
    }
}

/// One axis of the bilinear resize: the two source rows (`floor(u)` and the next, each clamped
/// to the table) and the weight of the second.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PosAxis {
    pub lo: usize,
    pub hi: usize,
    pub weight: f32,
}

/// The source rows and weight of output index `i` on an axis the resize takes from `src` table
/// rows to `dst` grid rows, ggml's loop body.
#[must_use]
pub fn pos_axis(i: usize, dst: usize, src: usize) -> PosAxis {
    let u = i as f32 / pos_scale(dst, src);
    let last = src as i64 - 1;
    let f = u.floor() as i64;
    let (lo, hi) = (f.clamp(0, last), (f + 1).clamp(0, last));
    let weight = (u - lo as f32).clamp(0.0, 1.0);
    PosAxis {
        lo: lo as usize,
        hi: hi as usize,
        weight,
    }
}

/// One position row: the value of column `c` of the patch `(y, x)` of an `n_y × n_x` grid, from
/// the `side²` rows of `dim` values of `table`, by the module's rule.
#[must_use]
pub fn pos_value(
    table: &[f32],
    side: usize,
    dim: usize,
    (n_y, n_x): (usize, usize),
    (y, x): (usize, usize),
    c: usize,
) -> f32 {
    let ay = pos_axis(y, n_y, side);
    let ax = pos_axis(x, n_x, side);
    let at = |yy: usize, xx: usize| table[(yy * side + xx) * dim + c];
    let (a, b) = (at(ay.lo, ax.lo), at(ay.lo, ax.hi));
    let (cc, d) = (at(ay.hi, ax.lo), at(ay.hi, ax.hi));
    let (wx, wy) = (ax.weight, ay.weight);
    a * (1.0 - wx) * (1.0 - wy) + b * wx * (1.0 - wy) + cc * (1.0 - wx) * wy + d * wx * wy
}

/// The position rows of an `n_y × n_x` patch grid from the `side²` rows of `dim` f32 of
/// `table`: `n_y · n_x` rows of `dim` f32, the rows in merge order (groups of [`MERGE`] ×
/// [`MERGE`] patches in raster order, the patches of a group in raster order), each value the f32
/// the module's rule computes (a tower that rounds its rows to bf16 rounds them itself).
///
/// # Panics
/// On a grid a side of which is not a multiple of [`MERGE`], or on a table shorter than
/// `side² · dim`.
#[must_use]
pub fn pos_rows(table: &[f32], side: usize, dim: usize, (n_y, n_x): (usize, usize)) -> Vec<f32> {
    assert!(
        n_y.is_multiple_of(MERGE) && n_x.is_multiple_of(MERGE),
        "a {n_y}x{n_x} grid is not whole {MERGE}x{MERGE} merge groups"
    );
    assert!(
        table.len() >= side * side * dim,
        "the table holds {} values; {side}² rows of {dim} need {}",
        table.len(),
        side * side * dim
    );
    let mut out = Vec::with_capacity(n_y * n_x * dim);
    for (y, x) in merge_order(n_y, n_x, MERGE) {
        for c in 0..dim {
            out.push(pos_value(table, side, dim, (n_y, n_x), (y, x), c));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{
        HEAD_DIM, MERGE, PAIRS, PER_AXIS, POS_SIDE, RopeAxis, RopeTable72, merge_order, pos_axis,
        pos_rows, pos_scale, pos_value, raster,
    };

    /// ggml's cache loop of one patch, transcribed a second time (`theta_h` its own running
    /// angle through the second half, started again at the column).
    fn ggml_cache(y: usize, x: usize) -> Vec<f32> {
        let theta_scale = f64::from(10_000.0f32).powf(f64::from(-2.0f32 / PAIRS as f32)) as f32;
        let (mut theta_t, mut theta_h) = (y as f32, x as f32);
        let mut cache = Vec::with_capacity(2 * PAIRS);
        for pair in 0..PAIRS {
            if pair == PER_AXIS {
                theta_h = x as f32;
            }
            let theta = if pair < PER_AXIS { theta_t } else { theta_h };
            cache.push(f64::from(theta).cos() as f32);
            cache.push(f64::from(theta).sin() as f32);
            theta_t *= theta_scale;
            theta_h *= theta_scale;
        }
        cache
    }

    /// The merge order of a 6 × 10 grid: thirty groups in raster order, the four patches of a
    /// group in raster order.
    #[test]
    fn merge_order_is_groups_in_raster_order() {
        let order: Vec<_> = merge_order(6, 10, MERGE).collect();
        assert_eq!(order.len(), 60);
        assert_eq!(
            &order[..8],
            &[
                (0, 0),
                (0, 1),
                (1, 0),
                (1, 1),
                (0, 2),
                (0, 3),
                (1, 2),
                (1, 3)
            ]
        );
        assert_eq!(&order[20..24], &[(2, 0), (2, 1), (3, 0), (3, 1)]);
        assert_eq!(order[59], (5, 9));
        // With a merge of one the order is the raster's.
        assert!(merge_order(3, 4, 1).eq(raster(3, 4)));
    }

    /// The table in merge order is, patch for patch, the table over the merge order's
    /// coordinates: the two axis tables give the direct loop's bits.
    #[test]
    fn the_axis_tables_give_the_direct_loops_bits() {
        for (n_h, n_w) in [(2usize, 2usize), (4, 6), (28, 28), (40, 30), (64, 48)] {
            let direct = RopeTable72::in_order(n_h, n_w, merge_order(n_h, n_w, MERGE), 10_000.0);
            let axes = RopeTable72::in_merge_order(n_h, n_w, MERGE, 10_000.0);
            assert_eq!(axes.patches(), n_h * n_w);
            assert_eq!(
                direct.cs.len(),
                axes.cs.len(),
                "{n_h}x{n_w}: the tables cover different patches"
            );
            assert!(
                direct
                    .cs
                    .iter()
                    .zip(&axes.cs)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{n_h}x{n_w}: an angle differs"
            );
        }
    }

    /// Every row is ggml's cache of its patch, bit for bit.
    #[test]
    fn every_row_is_ggmls_cache() {
        let (n_h, n_w) = (28usize, 40usize);
        let t = RopeTable72::in_merge_order(n_h, n_w, MERGE, 10_000.0);
        for (p, (y, x)) in merge_order(n_h, n_w, MERGE).enumerate() {
            let want = ggml_cache(y, x);
            let got = &t.cs[p * 2 * PAIRS..][..2 * PAIRS];
            assert!(
                got.iter()
                    .zip(&want)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "patch {p} ({y}, {x})"
            );
        }
    }

    /// Against the angles in f64 — `p · theta^(−j/18)` for pair `j` of the half the position
    /// turns (the running angle starts again at the column half), the closed form — the table's
    /// cosines are within the f32 error of seventeen roundings of a running product: the angle
    /// of a half's first pair is exact and each of the next seventeen is off by at most
    /// `j · 2^-24` of itself, so the angle of pair `j` is off by at most `j · 2^-24 · |angle|`,
    /// and the cosine of it by as much. At the widest grid the tower's token limit runs (128
    /// rows) the bound is `17 · 2^-24 · 128 ≈ 1.3e-4` [derived].
    #[test]
    fn the_table_is_the_closed_form_within_the_running_product_error() {
        // A column of 128 patches turns by the row half of the pairs and a row of 128 by the
        // column half, each half's running angle starting again at its first pair: the other
        // half's angle is zero.
        for (n_h, n_w) in [(128, 1), (1, 128)] {
            let t = RopeTable72::new(n_h, n_w, 10_000.0);
            for (p, row) in t.cs.as_chunks::<{ 2 * PAIRS }>().0.iter().enumerate() {
                for k in 0..PAIRS {
                    let (j, pos) = (
                        k % PER_AXIS,
                        if (k < PER_AXIS) == (n_w == 1) { p } else { 0 },
                    );
                    let angle = pos as f64 * 10_000.0f64.powf(-(j as f64) / 18.0);
                    // The error of the angle moves the cosine by at most the error itself, and
                    // the two roundings of the table (the f32 angle, its cosine) by an ulp each.
                    let bound = j as f64 * 2f64.powi(-24) * angle.abs()
                        + 2.0 * 2f64.powi(-24) * (1.0 + angle);
                    let (c, s) = (row[2 * k] as f64, row[2 * k + 1] as f64);
                    assert!(
                        (c - angle.cos()).abs() <= bound,
                        "{n_h}x{n_w} patch {p} pair {k}: cos {c}, angle {angle}"
                    );
                    assert!(
                        (s - angle.sin()).abs() <= bound,
                        "{n_h}x{n_w} patch {p} pair {k}: sin {s}, angle {angle}"
                    );
                }
            }
        }
    }

    /// A grid a side of which is not whole merge groups is refused by name, as `pos_rows` refuses
    /// it, by every builder of the merge order: dropping the partial groups would leave a table
    /// shorter than the grid it claims to cover.
    #[test]
    #[should_panic(expected = "a 3x4 grid is not whole 2x2 merge groups")]
    fn merge_order_refuses_a_partial_group() {
        let _ = merge_order(3, 4, MERGE);
    }

    #[test]
    #[should_panic(expected = "a 4x5 grid is not whole 2x2 merge groups")]
    fn the_merge_ordered_rope_table_refuses_a_partial_group() {
        let _ = RopeTable72::in_merge_order(4, 5, MERGE, 10_000.0);
    }

    /// Patch (0, 0) turns by angle zero, and the table has a row of seventy-two values a patch.
    #[test]
    fn the_table_starts_at_the_identity() {
        let t = RopeTable72::new(2, 3, 10_000.0);
        assert_eq!(t.cs.len(), 6 * 2 * PAIRS);
        // Two rows of positions a side of thirty-six values make a patch's seventy-two.
        assert_eq!(t.cs.len(), RopeAxis::new(2, 10_000.0).cs.len() * 3 * 2);
        assert!(
            t.cs[..2 * PAIRS]
                .as_chunks::<2>()
                .0
                .iter()
                .all(|p| *p == [1.0, 0.0])
        );
        assert_eq!(HEAD_DIM, 2 * PAIRS);
    }

    /// A grid the size of the table takes the table's own rows, reordered into merge order.
    #[test]
    fn positions_of_a_matching_grid_are_the_table_rows_in_merge_order() {
        let side = POS_SIDE;
        let table: Vec<f32> = (0..side * side * 4).map(|i| i as f32).collect();
        let rows = pos_rows(&table, side, 4, (side, side));
        assert_eq!(rows.len(), side * side * 4);
        // Merge row 1 is patch (0, 1); row 2 is patch (1, 0); row 4 is patch (0, 2).
        assert_eq!(&rows[4..8], &table[4..8]);
        assert_eq!(&rows[8..12], &table[side * 4..side * 4 + 4]);
        assert_eq!(&rows[16..20], &table[8..12]);
        for (m, (y, x)) in merge_order(side, side, MERGE).enumerate() {
            let src = (y * side + x) * 4;
            assert_eq!(&rows[m * 4..m * 4 + 4], &table[src..src + 4], "row {m}");
        }
    }

    /// The scale is ggml's, and every axis lands its first output on the table's first row and
    /// its last on its last, the weights in `[0, 1]`.
    #[test]
    fn the_resize_axes_span_the_table() {
        assert_eq!(pos_scale(28, 48), 27.0f32 / 47.0f32);
        assert_eq!(pos_scale(1, 48), 1.0f32 / 48.0f32);
        assert_eq!(pos_scale(28, 1), 28.0f32);
        assert_eq!(
            pos_axis(0, 28, 48),
            super::PosAxis {
                lo: 0,
                hi: 1,
                weight: 0.0
            }
        );
        let last = pos_axis(27, 28, 48);
        assert!(
            (last.lo == 46 || last.lo == 47) && last.hi == 47,
            "{last:?}"
        );
        assert!(last.weight >= 0.0 && last.weight <= 1.0, "{last:?}");
        for i in 0..28 {
            let a = pos_axis(i, 28, 48);
            assert!(
                a.weight >= 0.0 && a.weight <= 1.0 && a.hi == (a.lo + 1).min(47),
                "{a:?}"
            );
        }
        // A grid one wide takes the table's first row whole.
        assert_eq!(
            pos_axis(0, 1, 48),
            super::PosAxis {
                lo: 0,
                hi: 1,
                weight: 0.0
            }
        );
    }

    /// A row the resize interpolates is the four table values in the rule's own operation
    /// order: one value, and the same value inside the grid's rows.
    #[test]
    fn an_interpolated_row_follows_the_rule() {
        // A table of two rows a side, two values a row; a grid of four rows a side.
        let table = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let (side, dim) = (2, 2);
        let (n_y, n_x) = (4, 4);
        // Patch (1, 1) is a third of the way between the table's rows on both axes.
        let axis = pos_axis(1, n_y, side);
        let w = axis.weight;
        assert_eq!((axis.lo, axis.hi), (0, 1));
        let corners = [table[0], table[2], table[4], table[6]];
        let want = corners[0] * (1.0 - w) * (1.0 - w)
            + corners[1] * w * (1.0 - w)
            + corners[2] * (1.0 - w) * w
            + corners[3] * w * w;
        let v = pos_value(&table, side, dim, (n_y, n_x), (1, 1), 0);
        assert_eq!(v, want);
        assert!((v - 3.0).abs() < 1e-6, "{v}");
        let rows = pos_rows(&table, side, dim, (n_y, n_x));
        assert_eq!(rows.len(), n_y * n_x * dim);
        assert_eq!(rows[5 * dim], v);
        assert_eq!(
            rows[5 * dim + 1],
            pos_value(&table, side, dim, (n_y, n_x), (1, 1), 1)
        );
    }

    #[test]
    #[should_panic(expected = "is not whole")]
    fn a_grid_of_half_merge_groups_is_refused() {
        let _ = pos_rows(&vec![0.0; POS_SIDE * POS_SIDE], POS_SIDE, 1, (3, 4));
    }

    #[test]
    #[should_panic(expected = "the table holds")]
    fn a_short_table_is_refused() {
        let _ = pos_rows(&vec![0.0; POS_SIDE * POS_SIDE], POS_SIDE, 2, (4, 4));
    }
}
