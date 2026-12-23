//! How a prompt call splits into bulk passes: chunks of thousands of rows that walk the layers
//! together, so a layer's off-card experts cross the link once a pass
//! (`bloomery_gpu::host::bulk`).
//!
//! A pass costs the link the same copies whatever its rows, and the card a time that grows with
//! them. Up to the rows where the two meet a longer pass is almost free; past them the prompt is
//! the card's. A pass's rows take card memory (their carry between layers) and a chunk's rows more
//! of it (the scratch of one layer), so both have a limit.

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

#[cfg(test)]
mod tests {
    use super::*;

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
}
