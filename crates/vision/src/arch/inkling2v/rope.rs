//! The 2-D rotary embedding of the Inkling 2 ViT as a device that turns the pairs `(j, j + 32)` of
//! a head of 64 runs it: the permutation of a head's values that puts the file's adjacent pairs
//! there ([`adjacent_source`]) and the `(cos, sin)` table of an image's rows ([`table`]).
//!
//! The reference turns adjacent pairs `(2i, 2i + 1)` of the whole head (HF's `rotate_half` over a
//! `repeat_interleave(2)`d angle row, llama.cpp's NORM-mode rope); pair `i` of the first sixteen
//! by the patch's column and of the last sixteen by its row (`[w | h]`), positions counted from 1,
//! the class row at `(0, 0)`. A device kernel that turns `(j, j + 32)` gets the same products
//! once the query's and key's rows (and biases) are permuted at load by [`adjacent_source`]: the
//! same permutation of both leaves `q · k` unchanged, and the values are not touched. The CUDA
//! tower (`gpu_vision::rope2d`) states the same two rules for its own kernel.

use crate::arch::qwen3vl::tables::merge_order;

/// The values of a head.
pub const HEAD_DIM: usize = 64;

/// The pairs a head turns: half its values.
pub const PAIRS: usize = HEAD_DIM / 2;

/// The angles per axis: the columns take the first [`PER_AXIS`] pairs, the rows the rest.
pub const PER_AXIS: usize = PAIRS / 2;

/// The RoPE base of the vision tower (`rope_theta`, HF `Inkling2VisionConfig`).
pub const THETA: f32 = 10_000.0;

/// The value of the file's head that value `r` of the device's head holds: the device's value
/// `j` holds the first of file pair `j` and `j + 32` its second.
#[must_use]
pub const fn adjacent_source(r: usize) -> usize {
    if r < PAIRS {
        2 * r
    } else {
        2 * (r - PAIRS) + 1
    }
}

/// The rows of a `[heads · 64, cols]` row-major matrix (or a `heads · 64` bias, `cols` 1) with
/// every head's values in the device's order ([`adjacent_source`]).
#[must_use]
pub fn permute_heads<T: Copy>(values: &[T], heads: usize, cols: usize) -> Vec<T> {
    assert_eq!(
        values.len(),
        heads * HEAD_DIM * cols,
        "{heads} heads of {HEAD_DIM} rows of {cols}"
    );
    let mut out = Vec::with_capacity(values.len());
    for h in 0..heads {
        for r in 0..HEAD_DIM {
            let src = (h * HEAD_DIM + adjacent_source(r)) * cols;
            out.extend_from_slice(&values[src..src + cols]);
        }
    }
    out
}

/// The `(cos, sin)` table of the `1 + n_h · n_w` rows of an image of an `n_h × n_w` patch grid:
/// the class row first (position `(0, 0)`, every pair the identity), then the patches in merge
/// order, patch `(y, x)` at `(x + 1, y + 1)` — pair `j < 16` turned by `(x + 1) · f_j`, pair `j ≥
/// 16` by `(y + 1) · f_{j − 16}`, `f_i = 1 / theta^(2i / 32)` — pair `j` of row `r` at `2 (r · 32 +
/// j)`. Each angle is `pos as f32 · f_i` in f32 and its cosine and sine are the f64 functions'
/// rounded to f32, the CUDA tower's `RopeTable::axial_adjacent` value for value.
///
/// # Panics
/// On a grid a side of which is not a multiple of `merge` ([`merge_order`]).
#[must_use]
pub fn table(n_h: usize, n_w: usize, merge: usize, theta: f32) -> Vec<f32> {
    let freq: Vec<f32> = (0..PER_AXIS)
        .map(|i| {
            let e = (2 * i) as f32 / PAIRS as f32;
            1.0 / (f64::from(theta).powf(f64::from(e)) as f32)
        })
        .collect();
    // The (cos, sin) of every angle of one axis position: 2·PER_AXIS values, pair-major.
    let axis_row = |pos: usize| -> Vec<f32> {
        freq.iter()
            .flat_map(|f| {
                let a = pos as f32 * f;
                [f64::from(a).cos() as f32, f64::from(a).sin() as f32]
            })
            .collect()
    };
    let axis: Vec<Vec<f32>> = (0..=n_h.max(n_w)).map(axis_row).collect();
    let mut cs = Vec::with_capacity((1 + n_h * n_w) * 2 * PAIRS);
    let mut push = |a: usize, b: usize| {
        cs.extend_from_slice(&axis[a]);
        cs.extend_from_slice(&axis[b]);
    };
    push(0, 0);
    for (y, x) in merge_order(n_h, n_w, merge) {
        push(x + 1, y + 1);
    }
    cs
}

/// The values of [`table`] for an image of `patches` patches: a row of `2 · 32` for the class row
/// and each patch.
#[must_use]
pub const fn table_len(patches: usize) -> usize {
    (1 + patches) * 2 * PAIRS
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The permutation is a bijection of a head's 64 values that sends each adjacent pair `(2i,
    /// 2i + 1)` to one device pair `(j, j + 32)`.
    #[test]
    fn inkling2v_rope_the_permutation_maps_adjacent_pairs_onto_the_devices() {
        let mut seen = [false; HEAD_DIM];
        for r in 0..HEAD_DIM {
            let src = adjacent_source(r);
            assert!(!seen[src], "value {src} twice");
            seen[src] = true;
        }
        for j in 0..PAIRS {
            let (a, b) = (adjacent_source(j), adjacent_source(j + PAIRS));
            assert_eq!((a, b), (2 * j, 2 * j + 1), "pair {j}");
        }
        let rows: Vec<u32> = (0..2 * HEAD_DIM as u32).collect();
        let p = permute_heads(&rows, 2, 1);
        assert_eq!(&p[..4], &[0, 2, 4, 6]);
        assert_eq!(p[PAIRS], 1);
        assert_eq!(p[HEAD_DIM], 64);
        assert_eq!(p[HEAD_DIM + PAIRS], 65);
    }

    /// Turning the permuted head by the table is the reference's adjacent-pair turn of the file's
    /// head at the patch's `(x + 1, y + 1)`, the class row untouched.
    #[test]
    fn inkling2v_rope_the_table_turns_the_references_pairs() {
        let (n_h, n_w) = (2, 4);
        let cs = table(n_h, n_w, 2, THETA);
        assert_eq!(cs.len(), table_len(n_h * n_w));
        // The class row: every pair the identity.
        for j in 0..PAIRS {
            assert_eq!((cs[2 * j], cs[2 * j + 1]), (1.0, 0.0), "class pair {j}");
        }
        let head: Vec<f32> = (0..HEAD_DIM)
            .map(|i| (i as f32 * 0.37).sin() + 0.1)
            .collect();
        let freq = |i: usize| 1.0 / (f64::from(THETA).powf((2 * i) as f64 / PAIRS as f64) as f32);
        for (row, (y, x)) in std::iter::once((usize::MAX, usize::MAX))
            .chain(merge_order(n_h, n_w, 2))
            .enumerate()
            .skip(1)
        {
            let dev = permute_heads(&head, 1, 1);
            let mut turned = dev.clone();
            for j in 0..PAIRS {
                let (c, s) = (cs[2 * (row * PAIRS + j)], cs[2 * (row * PAIRS + j) + 1]);
                let (a, b) = (dev[j], dev[j + PAIRS]);
                turned[j] = a * c - b * s;
                turned[j + PAIRS] = b * c + a * s;
            }
            // The reference on the file's head: pair i at (2i, 2i + 1), angle by [w | h].
            for i in 0..PAIRS {
                let pos = if i < PER_AXIS { x + 1 } else { y + 1 };
                let a = pos as f32 * freq(i % PER_AXIS);
                let (c, s) = (f64::from(a).cos() as f32, f64::from(a).sin() as f32);
                let (u, v) = (head[2 * i], head[2 * i + 1]);
                assert_eq!(turned[i], u * c - v * s, "row {row} pair {i} first");
                assert_eq!(
                    turned[i + PAIRS],
                    v * c + u * s,
                    "row {row} pair {i} second"
                );
            }
        }
    }
}
