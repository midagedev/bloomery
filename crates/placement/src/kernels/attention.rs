//! The buffers of the common head128 projection/attention scratch.

use super::{SiteAct, try_q8_act_bytes};

/// Quantized wide forms beside the caller-owned f32 input rows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Forms {
    pub q128: bool,
    pub q32: bool,
    /// The native FP4 columns beside the q8 blocks of 32, which an NVFP4 projection's product reads
    /// on the tensor cores: held by a scratch that asks for them on a build that has the product.
    pub fp4: bool,
}

impl Forms {
    /// Include the activation form a selected projection reads.
    #[must_use]
    pub const fn with(self, form: SiteAct) -> Self {
        Self {
            q128: self.q128 || matches!(form, SiteAct::Q8x128),
            q32: self.q32 || matches!(form, SiteAct::Q8x32 | SiteAct::Q8Blocks32),
            fp4: self.fp4,
        }
    }

    /// Bytes of these forms over `rows` columns of `width` values.
    #[must_use]
    pub fn bytes(self, rows: u64, width: u64) -> Option<u64> {
        let q128 = if self.q128 {
            try_q8_act_bytes(rows, width)?
        } else {
            0
        };
        let q32 = if self.q32 {
            wide32_bytes(rows, width)?
        } else {
            0
        };
        let fp4 = if self.fp4 {
            rows.checked_mul(super::native_fp4_col_bytes(width))?
        } else {
            0
        };
        q128.checked_add(q32)?.checked_add(fp4)
    }
}

/// Bytes of wide q8 blocks of 32: twenty words per padded 64-value step.
#[must_use]
pub const fn wide32_bytes(rows: u64, width: u64) -> Option<u64> {
    match rows.checked_mul(width.div_ceil(64)) {
        Some(steps) => steps.checked_mul(80),
        None => None,
    }
}

/// The loaded projection widths, partial segments and actual selected forms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Head128Scratch {
    pub hidden: u64,
    pub query: u64,
    pub key_value: u64,
    pub heads: u64,
    pub segments: u64,
    pub input: Forms,
    pub output: Forms,
    /// A layer's output gate is a projection of its own: its rows and the attended rows gated by
    /// them are two more buffers of the width of the query.
    pub gate: bool,
}

impl Head128Scratch {
    /// The gemv arm of `cols` columns (0 for a scratch that holds none): for each walk width `m` in `1..=cols` the q8_1
    /// columns of the normed rows (`hidden` values) every q, k, v and gate gemv reads and of the output projection's input
    /// (`query` values), [`try_q8_act_bytes`] of `m` columns each; and the f32 staging a row-major gemv writes before its
    /// token-major copy, the widest projection's rows (`hidden`, `query` or `key_value`) at `cols` columns, one value where
    /// `cols` is 1 (no copy runs). [`Head128Scratch::bytes`] counts none of it: only a scratch whose layers have a
    /// projection with a gemv, at widths of whole 256-value super-blocks, holds it, and the card kernel crate
    /// adds it where it does (`attention_h128::Scratch::planned_bytes`: one column of a one-row scratch;
    /// `planned_bytes_columns`: the scratch's rows or the gemv's eight columns, whichever is fewer). A family whose plan
    /// does not add it builds its scratches with `Scratch::new`, which holds no arm past one row.
    #[must_use]
    pub fn narrow_bytes(self, cols: u64) -> Option<u64> {
        if cols == 0 {
            return Some(0);
        }
        let mut bytes = 0u64;
        for m in 1..=cols {
            bytes = bytes
                .checked_add(try_q8_act_bytes(m, self.hidden)?)?
                .checked_add(try_q8_act_bytes(m, self.query)?)?;
        }
        let widest = self.hidden.max(self.query).max(self.key_value);
        let stage = if cols > 1 {
            widest.checked_mul(cols)?
        } else {
            1
        };
        bytes.checked_add(stage.checked_mul(4)?)
    }

    /// Checked bytes for Q/K/V, normalized/residual rows, attention/partials, the output gate's
    /// two rows when the layers have one, selected wide forms and the one-matrix route table; not the gemv arm
    /// ([`Head128Scratch::narrow_bytes`]).
    #[must_use]
    pub fn bytes(self, rows: u64) -> Option<u64> {
        self.bytes_parts(rows, rows)
    }

    /// [`Head128Scratch::bytes`] of a scratch whose partial segments hold `parts` rows, the rest `rows`: the row-at-a-time
    /// attention of a longer walk runs `parts` rows a launch, and the tensor-core walk writes no partial.
    #[must_use]
    pub fn bytes_parts(self, rows: u64, parts: u64) -> Option<u64> {
        let partial = self
            .heads
            .checked_mul(self.segments)?
            .checked_mul(130)?
            .checked_mul(parts)?
            .checked_mul(4)?;
        let gate = if self.gate { 2 } else { 0 };
        let values = self
            .hidden
            .checked_mul(2)?
            .checked_add(self.query.checked_mul(2 + gate)?)?
            .checked_add(self.key_value.checked_mul(2)?)?;
        let floats = values.checked_mul(rows)?.checked_mul(4)?;
        let route = super::ffn::dense_route_bytes(rows)?;
        floats
            .checked_add(partial)?
            .checked_add(self.input.bytes(rows, self.hidden)?)?
            .checked_add(self.output.bytes(rows, self.query)?)?
            .checked_add(route)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Glimmer's widths (hidden 6,656; 32 query heads of 128 values): a one-column arm is the q8_1 planes of 6,656 and of
    /// 4,096 values, 21,520 and 12,928 bytes [derived: n_sb = 26 and 16 super-blocks; the q3 and q6 planes
    /// 512 * ceil(n_sb / 2) each, the q4 plane 1,024 * ceil(n_sb / 4), the sums 32 * n_sb and the scales 8 * n_sb], and the
    /// one staging value; an arm of eight columns holds the forms of 1 to 8 columns (36 columns of each width) and the
    /// staging of the widest projection (6,656 values) at eight columns. Mutants: `narrow_bytes` over the normed rows'
    /// column alone (21,520 + 4), over the eight-column form alone (8 * 34,448 + 212,992), without the staging.
    #[test]
    fn the_gemv_arm_counts_each_walk_widths_columns_and_the_staging() {
        let glimmer = Head128Scratch {
            hidden: 6656,
            query: 32 * 128,
            key_value: 2 * 128,
            heads: 32,
            segments: 32,
            input: Forms {
                q128: false,
                q32: true,
                fp4: false,
            },
            output: Forms {
                q128: false,
                q32: true,
                fp4: false,
            },
            gate: true,
        };
        assert_eq!(try_q8_act_bytes(1, 6656), Some(21_520));
        assert_eq!(try_q8_act_bytes(1, 4096), Some(12_928));
        assert_eq!(glimmer.narrow_bytes(0), Some(0));
        assert_eq!(glimmer.narrow_bytes(1), Some(34_448 + 4));
        assert_eq!(glimmer.narrow_bytes(3), Some(6 * 34_448 + 6656 * 3 * 4));
        assert_eq!(glimmer.narrow_bytes(8), Some(36 * 34_448 + 6656 * 8 * 4));
        // The q4 plane pads to a multiple of four super-blocks (26 -> 28 above), so the count is not linear in the width: at
        // 13,312 values (52 super-blocks) the three code planes are 13,312 bytes each, the sums 1,664 and the scales 416.
        let wider = Head128Scratch {
            hidden: 13_312,
            ..glimmer
        };
        assert_eq!(
            wider.narrow_bytes(1),
            Some(3 * 13_312 + 1_664 + 416 + 12_928 + 4)
        );
    }
}
