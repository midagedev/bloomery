//! A file tensor's rows requantized to Q8_0: a load's choice for a tensor whose kernel reads Q8_0
//! planes and whose file stores another block type (a Q6_K hyper-connection up in Unsloth's
//! `UD-IQ4_XS` Qwen4 file).
//!
//! The values are the file type's own dequantization ([`dequant_row`]), each 32-value block then
//! quantized by ggml's reference weight rule ([`Q8Block::quantize_ref`]: `d = f16(amax / 127)`,
//! each code `roundf(x / d)`), the rule `llama-quantize` writes Q8_0 weights with. The result is
//! the bytes a Q8_0 file tensor of the same rows holds, so the loader's Q8_0 upload takes them as
//! they are. Q8_0 spends 8.5 bits a value against Q6_K's 6.5625: the 255 levels of a 32-value
//! block are finer than Q6_K's 64 levels of a 16-value group, so the error of a value is at most
//! half a Q8_0 step plus the f16 rounding of the scale over at most 127 steps: `0.5625 * amax /
//! 127` of its block. [`Q8_0Rows`] reports the largest error as measured against the f32
//! dequantization.

use crate::quant::{GgmlType, Q8Block, QuantError, dequant_row};
use std::time::Duration;

/// The values of one Q8_0 block.
const BLOCK: usize = 32;

/// Whether [`q8_0_of_rows`] can requantize rows of `k` values stored as `ty`
/// without needing companion scale tensors.
#[must_use]
pub fn q8_0_admits(ty: GgmlType, k: usize) -> bool {
    k > 0 && k.is_multiple_of(BLOCK) && ty.has_dequant() && !ty.reads_scale()
}

/// A requantization's refusals, each named by the tensor's type and shape.
#[derive(Debug, thiserror::Error, PartialEq)]
pub enum RequantError {
    /// The type has no f32 dequantization here, or `src` is not the rows' bytes.
    #[error("requant {ty} to q8_0: {source}")]
    Dequant {
        ty: GgmlType,
        #[source]
        source: QuantError,
    },
    /// A row that is not whole Q8_0 blocks, or a shape past `usize`.
    #[error("requant {ty} to q8_0: {rows} rows of {k} values are not whole 32-value blocks")]
    Shape { ty: GgmlType, rows: usize, k: usize },
    /// A block with a value that is not finite, or whose scale `amax / 127` is past f16's range:
    /// no code or scale is written for it.
    #[error(
        "requant {ty} to q8_0: block {block} holds a value that is not finite or a scale past f16's range"
    )]
    Block { ty: GgmlType, block: usize },
}

/// Rows requantized to Q8_0.
#[derive(Debug, Clone, PartialEq)]
pub struct Q8_0Rows {
    /// The rows as a Q8_0 file tensor stores them: 34 bytes a 32-value block, a row's blocks
    /// one after another.
    pub bytes: Vec<u8>,
    /// The largest |value| of the f32 dequantization of the source.
    pub max_abs: f32,
    /// The largest |difference| between a source value's f32 dequantization and the Q8_0
    /// block's dequantization of it ([`dequant_row`] of the new bytes).
    pub max_abs_err: f32,
}

/// `rows` rows of `k` values of file type `ty` in `src`, as Q8_0 ([`Q8_0Rows`]). Refused by name,
/// before any byte is returned: a type without an f32 dequantization, a `src` shorter than the
/// rows' bytes, a `k` or a row count that does not give whole 32-value blocks, and a block that
/// cannot be quantized ([`RequantError::Block`]).
///
/// # Errors
///
/// As above.
pub fn q8_0_of_rows(
    ty: GgmlType,
    src: &[u8],
    rows: usize,
    k: usize,
) -> Result<Q8_0Rows, RequantError> {
    let shape = || RequantError::Shape { ty, rows, k };
    let values = rows.checked_mul(k).ok_or_else(shape)?;
    if values == 0 || !values.is_multiple_of(BLOCK) || !k.is_multiple_of(BLOCK) {
        return Err(shape());
    }
    let mut vals = vec![0.0f32; values];
    dequant_row(ty, src, &mut vals).map_err(|source| RequantError::Dequant { ty, source })?;
    let blocks = values / BLOCK;
    let mut bytes = Vec::with_capacity(blocks * 34);
    let mut max_abs = 0.0f32;
    let mut max_abs_err = 0.0f32;
    // `values` is whole blocks (checked above), so the chunks leave no remainder.
    for (block, v) in vals.as_chunks::<BLOCK>().0.iter().enumerate() {
        let q = Q8Block::quantize_ref(v).ok_or(RequantError::Block { ty, block })?;
        let d = crate::quant::half_to_f32(q.d);
        for (&x, &c) in v.iter().zip(&q.q) {
            max_abs = max_abs.max(x.abs());
            max_abs_err = max_abs_err.max((x - d * f32::from(c)).abs());
        }
        bytes.extend_from_slice(&q.to_bytes());
    }
    Ok(Q8_0Rows {
        bytes,
        max_abs,
        max_abs_err,
    })
}

/// One source type's requantizations in a [`Tally`].
#[derive(Debug, Clone, PartialEq)]
struct Entry {
    ty: GgmlType,
    tensors: usize,
    from_bytes: usize,
    to_bytes: usize,
    max_abs: f32,
    max_abs_err: f32,
    took: Duration,
}

/// The requantizations of one upload ring, summed by source type: the line the ring prints when
/// it finishes ([`Tally::note`]) so a change of values is never silent. One line a ring that
/// requantized something, over that ring's tensors alone: a ring serves one `Weights` load call,
/// so a plan whose cards load through a call each prints a line per card.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct Tally {
    entries: Vec<Entry>,
}

impl Tally {
    /// One tensor of file type `ty` and `from_bytes` file bytes requantized into `rows`, in
    /// `took` of host time.
    pub fn add(&mut self, ty: GgmlType, from_bytes: usize, rows: &Q8_0Rows, took: Duration) {
        let at = match self.entries.iter().position(|e| e.ty == ty) {
            Some(at) => at,
            None => {
                self.entries.push(Entry {
                    ty,
                    tensors: 0,
                    from_bytes: 0,
                    to_bytes: 0,
                    max_abs: 0.0,
                    max_abs_err: 0.0,
                    took: Duration::ZERO,
                });
                self.entries.len() - 1
            }
        };
        let e = &mut self.entries[at];
        e.tensors += 1;
        e.from_bytes += from_bytes;
        e.to_bytes += rows.bytes.len();
        e.max_abs = e.max_abs.max(rows.max_abs);
        e.max_abs_err = e.max_abs_err.max(rows.max_abs_err);
        e.took += took;
    }

    /// The ring's line: per source type, the tensors, the bytes before and after, the largest
    /// |error| against the f32 dequantization over all those tensors' values, the largest
    /// |value| over the same tensors, and the host seconds; `None` when nothing was requantized.
    /// The two maxima are independent: the largest error is not the error at the largest value,
    /// and neither is a relative error (the bound of [`Q8_0Rows`] is `0.5625 * amax / 127` of
    /// each block's own `amax`, not of the tensor's largest value).
    #[must_use]
    pub fn note(&self) -> Option<String> {
        if self.entries.is_empty() {
            return None;
        }
        let parts: Vec<String> = self
            .entries
            .iter()
            .map(|e| {
                format!(
                    "{} {} tensors to q8_0 ({} B to {} B), max |err| {:.3e} against the f32 \
                     dequant (largest |value| {:.3e}), {:.2} s on the host",
                    e.tensors,
                    e.ty,
                    e.from_bytes,
                    e.to_bytes,
                    e.max_abs_err,
                    e.max_abs,
                    e.took.as_secs_f64()
                )
            })
            .collect();
        Some(format!("requantized at load: {}", parts.join("; ")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `rows` Q6_K rows of one 256-value block each: 208 bytes of codes and group scales from a
    /// fixed generator (every bit pattern of them is a valid block), then the f16 scale `d` of
    /// the row. The layout is `block_q6_K`'s (210 bytes), which [`dequant_row`] reads.
    fn q6_k_rows(rows: usize) -> Vec<u8> {
        let mut state = 0x9e37_79b9_u32;
        let mut out = Vec::with_capacity(rows * 210);
        for r in 0..rows {
            for _ in 0..208 {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                out.push((state >> 24) as u8);
            }
            let d = 0.002 * (r + 1) as f32;
            out.extend_from_slice(&crate::quant::f32_to_f16_bits(d).to_le_bytes());
        }
        out
    }

    /// The Q8_0 bytes are the bytes of quantizing the Q6_K blocks' f32 dequantization block by
    /// block with the reference weight rule, and the reported error is the largest difference
    /// between that dequantization and the new bytes'. Mutant: quantize with the activation rule
    /// (`quantize_q8_0`), whose half-to-even codes and `127 / amax` multiplier differ from the
    /// reference rule on about one code in a thousand, or quantize the raw block bytes: the bytes
    /// differ.
    #[test]
    fn q6_k_rows_become_the_bytes_of_quantizing_their_dequantization() {
        let (rows, k) = (4, 256);
        let src = q6_k_rows(rows);
        let got = q8_0_of_rows(GgmlType::Q6_K, &src, rows, k).expect("four Q6_K rows convert");
        let mut vals = vec![0.0f32; rows * k];
        dequant_row(GgmlType::Q6_K, &src, &mut vals).expect("Q6_K dequantizes");
        let want: Vec<u8> = vals
            .as_chunks::<32>()
            .0
            .iter()
            .flat_map(|v| {
                Q8Block::quantize_ref(v)
                    .expect("finite values in range quantize")
                    .to_bytes()
            })
            .collect();
        assert_eq!(got.bytes, want, "the Q8_0 bytes of the Q6_K dequantization");
        assert_eq!(
            got.bytes.len(),
            rows * (k / 32) * 34,
            "34 bytes a 32-value block, 8 blocks a 256-value row"
        );
        let mut back = vec![0.0f32; rows * k];
        dequant_row(GgmlType::Q8_0, &got.bytes, &mut back).expect("Q8_0 dequantizes");
        let err = vals
            .iter()
            .zip(&back)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(
            got.max_abs_err, err,
            "the error is measured against the f32 dequantization"
        );
        let amax = vals.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert_eq!(
            got.max_abs, amax,
            "max_abs is the largest dequantized magnitude"
        );
        assert!(err > 0.0, "a Q6_K block is not exactly a Q8_0 block");
        assert!(
            err <= 0.5625 * amax / 127.0,
            "error {err} within half a q8_0 step and the scale's f16 rounding of amax {amax}"
        );
    }

    /// A Q8_0 block whose largest code is 127 is the rule's fixed point: its dequantization
    /// quantizes back to the same codes and scale, so a Q8_0 source reports no error.
    #[test]
    fn a_q8_0_block_that_reaches_127_requantizes_to_itself() {
        let mut q = [0i8; 32];
        for (i, c) in q.iter_mut().enumerate() {
            *c = (i as i32 * 8 - 124).clamp(-127, 127) as i8;
        }
        q[5] = 127;
        let d = crate::quant::f32_to_f16_bits(0.03125);
        let src = Q8Block { d, q }.to_bytes();
        let got = q8_0_of_rows(GgmlType::Q8_0, &src, 1, 32).expect("a Q8_0 row converts");
        assert_eq!(got.bytes, src.to_vec(), "the fixed point of the rule");
        assert_eq!(got.max_abs_err, 0.0, "no error against its own values");
    }

    /// Every refusal is named: no dequantization, a short source, a row off the block, an empty
    /// shape, and a block whose values are not finite.
    #[test]
    fn refusals_are_named() {
        let src = q6_k_rows(2);
        assert!(matches!(
            q8_0_of_rows(GgmlType::Q4_0, &src, 2, 256),
            Err(RequantError::Dequant {
                ty: GgmlType::Q4_0,
                ..
            })
        ));
        assert!(matches!(
            q8_0_of_rows(GgmlType::Q6_K, &src[..src.len() - 1], 2, 256),
            Err(RequantError::Dequant {
                ty: GgmlType::Q6_K,
                source: QuantError::ShortSrc { .. }
            })
        ));
        for (rows, k) in [(0, 256), (2, 0), (1, 48), (usize::MAX, 256)] {
            assert_eq!(
                q8_0_of_rows(GgmlType::Q6_K, &src, rows, k),
                Err(RequantError::Shape {
                    ty: GgmlType::Q6_K,
                    rows,
                    k
                }),
                "{rows} rows of {k}"
            );
        }
        // An f32 source with an infinity in its second block.
        let mut f: Vec<u8> = (0..64).flat_map(|i| (i as f32).to_le_bytes()).collect();
        let at = (32 + 3) * 4;
        f[at..at + 4].copy_from_slice(&f32::INFINITY.to_le_bytes());
        assert_eq!(
            q8_0_of_rows(GgmlType::F32, &f, 1, 64),
            Err(RequantError::Block {
                ty: GgmlType::F32,
                block: 1
            })
        );
    }

    /// The ring's line sums the tensors of a type, keeps the largest error and the largest value
    /// as two separate maxima, and says nothing when nothing was requantized.
    #[test]
    fn the_tally_is_one_line_per_source_type() {
        let mut tally = Tally::default();
        assert_eq!(tally.note(), None, "no requantization, no line");
        let src = q6_k_rows(2);
        let a = q8_0_of_rows(GgmlType::Q6_K, &src[..210], 1, 256).expect("one row converts");
        let b = q8_0_of_rows(GgmlType::Q6_K, &src[210..], 1, 256).expect("one row converts");
        tally.add(GgmlType::Q6_K, 210, &a, Duration::from_millis(250));
        tally.add(GgmlType::Q6_K, 210, &b, Duration::from_millis(500));
        let want = format!(
            "requantized at load: 2 q6_K tensors to q8_0 (420 B to 544 B), max |err| {:.3e} \
             against the f32 dequant (largest |value| {:.3e}), 0.75 s on the host",
            a.max_abs_err.max(b.max_abs_err),
            a.max_abs.max(b.max_abs)
        );
        assert_eq!(
            tally.note(),
            Some(want),
            "two tensors of one type are one entry"
        );
    }

    #[test]
    fn q8_0_admits_requires_dequant_no_scale_and_positive_block_width() {
        assert!(q8_0_admits(GgmlType::BF16, 32));
        assert!(q8_0_admits(GgmlType::Q3_K, 256));
        assert!(!q8_0_admits(GgmlType::BF16, 0));
        assert!(!q8_0_admits(GgmlType::BF16, 48));
        assert!(!q8_0_admits(GgmlType::NVFP4, 64));
        assert!(!q8_0_admits(GgmlType::TQ1_0, 256));
    }
}
