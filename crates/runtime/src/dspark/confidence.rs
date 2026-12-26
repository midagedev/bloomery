//! A Markov draft's confidence head, read on the host: the probability that the target takes each
//! drafted id, from the row the head projects and the id before it.
//!
//! `p = sigmoid(w · [row | markov_w1[prev]] + b)`: `row` the block's row past the draft's final norm,
//! `prev` the row's previous id (row 0's the token the block follows). The rule is SGLang's and vLLM's
//! (`confidence_head_with_markov`). A proposal of three ids is 13 thousand products over rows that come
//! back behind the ids' own wait, so no launch is made for it. The table is the caller's: it reads the few
//! rows a block asks for from the file.

use std::fmt;

/// Why a confidence cannot be read.
#[derive(Clone, Debug, PartialEq)]
pub enum ConfidenceError {
    /// `w` weights over table rows of `rank` values: no hidden row beside them, or no table row.
    Shape { w: usize, rank: usize },
    /// Row values and previous ids' values that are not one row each, for a head over rows of `hidden`
    /// and `rank`.
    Rows {
        rows: usize,
        prev: usize,
        hidden: usize,
        rank: usize,
    },
    /// A product that is not finite.
    Value { row: usize, value: f32 },
}

impl fmt::Display for ConfidenceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape { w, rank } => write!(
                f,
                "a confidence head of {w} weights over table rows of {rank} values: the weights are a \
                 hidden row's and a table row's"
            ),
            Self::Rows {
                rows,
                prev,
                hidden,
                rank,
            } => write!(
                f,
                "{rows} row values and {prev} of the previous ids': a row of {hidden} beside each of {rank}"
            ),
            Self::Value { row, value } => {
                write!(f, "row {row}'s confidence is not finite ({value})")
            }
        }
    }
}

impl std::error::Error for ConfidenceError {}

/// The head: its weights over a hidden row and a row of the Markov input table.
#[derive(Clone, Debug, PartialEq)]
pub struct ConfidenceHead {
    w: Vec<f32>,
    b: f32,
    rank: usize,
}

/// The lanes of a product.
const LANES: usize = 16;

/// `a · b`, in [`LANES`] sums.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sums = [0.0f32; LANES];
    for (a, b) in a.chunks(LANES).zip(b.chunks(LANES)) {
        for ((x, y), sum) in a.iter().zip(b).zip(&mut sums) {
            *sum += x * y;
        }
    }
    sums.iter().sum()
}

impl ConfidenceHead {
    /// The head of weights `w` and bias `b`, the last `rank` weights over the previous id's row.
    ///
    /// # Errors
    /// Weights that are not one head's ([`ConfidenceError::Shape`]).
    pub fn new(w: Vec<f32>, b: f32, rank: usize) -> Result<ConfidenceHead, ConfidenceError> {
        if rank == 0 || w.len() <= rank {
            return Err(ConfidenceError::Shape { w: w.len(), rank });
        }
        Ok(ConfidenceHead { w, b, rank })
    }

    /// The width of the rows it reads.
    #[must_use]
    pub fn hidden(&self) -> usize {
        self.w.len() - self.rank
    }

    /// The previous-token embedding's width.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Each of a block's rows' confidence: `rows` the hidden rows in order, `prev` the table's row of the
    /// id before each.
    ///
    /// # Errors
    /// Rows that are not one of each kind, and a product that is not finite, by name.
    pub fn of(&self, rows: &[f32], prev: &[f32]) -> Result<Vec<f32>, ConfidenceError> {
        let (hidden, rank) = (self.hidden(), self.rank);
        let blocks = rows.len() / hidden;
        if (rows.len(), prev.len()) != (blocks * hidden, blocks * rank) {
            return Err(ConfidenceError::Rows {
                rows: rows.len(),
                prev: prev.len(),
                hidden,
                rank,
            });
        }
        let (on_row, on_prev) = self.w.split_at(hidden);
        rows.chunks_exact(hidden)
            .zip(prev.chunks_exact(rank))
            .enumerate()
            .map(|(row, (x, e))| {
                let value = dot(on_row, x) + dot(on_prev, e) + self.b;
                if value.is_finite() {
                    Ok(1.0 / (1.0 + (-value).exp()))
                } else {
                    Err(ConfidenceError::Value { row, value })
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::{ConfidenceError, ConfidenceHead};

    /// A head over rows of 20 values and table rows of 4: weights and rows whose products are exact.
    fn head() -> ConfidenceHead {
        let w = (0..24).map(|i| (i as f32 - 11.0) / 8.0).collect();
        ConfidenceHead::new(w, -0.5, 4).unwrap()
    }

    /// The rows of `ids` in a table of 4 values an id.
    fn before(ids: &[usize]) -> Vec<f32> {
        let of = |id: usize| (0..4).map(move |i| ((id * 4 + i) as f32 - 5.0) / 4.0);
        ids.iter().flat_map(|&id| of(id)).collect()
    }

    /// The rule written out for one row.
    fn by_hand(row: &[f32], prev: usize) -> f32 {
        let mut z = -0.5f64;
        for (i, &x) in row.iter().enumerate() {
            z += (i as f64 - 11.0) / 8.0 * f64::from(x);
        }
        for i in 0..4 {
            z += (20.0 + i as f64 - 11.0) / 8.0 * ((prev * 4 + i) as f64 - 5.0) / 4.0;
        }
        (1.0 / (1.0 + (-z).exp())) as f32
    }

    /// Each row is the sigmoid of its own product, its own previous id's row beside it: another id, and
    /// the next row's, give another value.
    #[test]
    fn a_row_reads_its_own_previous_id() {
        let h = head();
        assert_eq!((h.hidden(), h.rank()), (20, 4));
        let rows: Vec<f32> = (0..40).map(|i| ((i * 7) % 9) as f32 / 8.0 - 0.5).collect();
        let p = h.of(&rows, &before(&[2, 0])).unwrap();
        for (got, want) in p
            .iter()
            .zip([by_hand(&rows[..20], 2), by_hand(&rows[20..], 0)])
        {
            assert!((got - want).abs() < 1e-6, "{got} {want}");
        }
        let turned = h.of(&rows, &before(&[0, 2])).unwrap();
        assert!(p.iter().zip(&turned).all(|(a, b)| (a - b).abs() > 1e-3));
    }

    #[test]
    fn what_it_cannot_read_is_named() {
        let h = head();
        let row = [0.25f32; 20];
        for (row, prev) in [
            (&row[..], before(&[0, 1])),
            (&row, vec![]),
            (&row[..19], before(&[0])),
            (&row, vec![0.0; 3]),
        ] {
            assert!(matches!(
                h.of(row, &prev),
                Err(ConfidenceError::Rows { .. })
            ));
        }
        let mut bad = row;
        bad[5] = f32::NAN;
        assert!(matches!(
            h.of(&bad, &before(&[0])),
            Err(ConfidenceError::Value { row: 0, .. })
        ));
        for (w, rank) in [(4, 4), (3, 4), (24, 0)] {
            assert_eq!(
                ConfidenceHead::new(vec![0.0; w], 0.0, rank),
                Err(ConfidenceError::Shape { w, rank })
            );
        }
    }
}
