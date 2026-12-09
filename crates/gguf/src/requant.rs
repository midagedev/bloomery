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
//!
//! The rows are dequantized a tile at a time ([`TILE`] values, whole source blocks and whole
//! Q8_0 blocks) into one 16 KiB scratch, not into an f32 copy of the whole tensor. A block's
//! dequantization reads its own bytes alone, so each block's values and codes are those of the
//! whole span's dequantization: the bytes, the maxima and every refusal (its block or value
//! counted from the tensor's start) are that span's.

use crate::quant::{GgmlType, Q8Block, QuantError, dequant_row};
use std::time::Duration;

/// The values of one Q8_0 block.
const BLOCK: usize = 32;

/// The bytes of one Q8_0 block: the f16 scale and 32 codes.
const Q8_BYTES: usize = 34;

/// The values [`q8_0_of_rows`] dequantizes at a time: 16 KiB of f32. A tile is cut down to a
/// multiple of the least common multiple of the source type's block and [`BLOCK`], or is that
/// multiple when it passes [`TILE`].
const TILE: usize = 4096;

/// The greatest common divisor of `a` and `b`.
const fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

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
    let dequant = |source: QuantError| RequantError::Dequant { ty, source };
    let (blck, tsz) = source_blocks(ty, src, values).map_err(dequant)?;
    // `values` is whole source blocks and whole Q8_0 blocks, so a multiple of their least common
    // multiple `step`, and so is every tile: no tile cuts a block of either.
    let step = blck / gcd(blck, BLOCK) * BLOCK;
    let tile = (TILE / step).max(1) * step;
    let mut scratch = vec![0.0f32; tile.min(values)];
    let mut bytes = Vec::with_capacity(values / BLOCK * Q8_BYTES);
    let mut max_abs = 0.0f32;
    let mut max_abs_err = 0.0f32;
    // The first block that does not quantize. The tiles after it are still dequantized, so a
    // dequantization refusal anywhere wins over it, as the whole span's dequantization ran first.
    let mut bad = None;
    for at in (0..values).step_by(tile) {
        let vals = &mut scratch[..tile.min(values - at)];
        let from = at / blck * tsz;
        let span = &src[from..from + vals.len() / blck * tsz];
        dequant_row(ty, span, vals).map_err(|e| dequant(from_start(e, at / blck, at)))?;
        if bad.is_some() {
            continue;
        }
        // A tile is whole blocks (`step` divides it), so the chunks leave no remainder.
        for (b, v) in vals.as_chunks::<BLOCK>().0.iter().enumerate() {
            let Some(q) = Q8Block::quantize_ref(v) else {
                bad = Some(at / BLOCK + b);
                break;
            };
            let d = crate::quant::half_to_f32(q.d);
            for (&x, &c) in v.iter().zip(&q.q) {
                max_abs = max_abs.max(x.abs());
                max_abs_err = max_abs_err.max((x - d * f32::from(c)).abs());
            }
            bytes.extend_from_slice(&q.to_bytes());
        }
    }
    if let Some(block) = bad {
        return Err(RequantError::Block { ty, block });
    }
    Ok(Q8_0Rows {
        bytes,
        max_abs,
        max_abs_err,
    })
}

/// `ty`'s values a block and bytes a block, after [`dequant_row`]'s own refusals of `values`
/// values from `src` made over the whole span (no dequantization, values that are not whole
/// blocks, a `src` short of them), so a tile's dequantization of a slice of it meets none of them
/// and they name the whole span's lengths.
fn source_blocks(ty: GgmlType, src: &[u8], values: usize) -> Result<(usize, usize), QuantError> {
    if !ty.has_dequant() {
        return Err(QuantError::Unsupported(ty));
    }
    let blck = ty.blck_size().ok_or(QuantError::Unsupported(ty))?.max(1) as usize;
    let tsz = ty.type_size().ok_or(QuantError::Unsupported(ty))? as usize;
    if !values.is_multiple_of(blck) {
        return Err(QuantError::UnalignedDst {
            ty,
            dst: values,
            blck,
        });
    }
    let need = values / blck * tsz;
    if src.len() < need {
        return Err(QuantError::ShortSrc {
            ty,
            src: src.len(),
            need,
            n: values,
        });
    }
    Ok((blck, tsz))
}

/// `e`, a refusal of a tile's dequantization, with its place counted from the tensor's start: the
/// tile starts at source block `block0` and value `value0`. A refusal that names no place is
/// itself.
fn from_start(e: QuantError, block0: usize, value0: usize) -> QuantError {
    match e {
        QuantError::UndefinedScale {
            ty,
            block,
            sub,
            byte,
            why,
        } => QuantError::UndefinedScale {
            ty,
            block: block0 + block,
            sub,
            byte,
            why,
        },
        QuantError::UndefinedF32Scale {
            ty,
            block,
            bits,
            why,
        } => QuantError::UndefinedF32Scale {
            ty,
            block: block0 + block,
            bits,
            why,
        },
        QuantError::UndefinedAffinePair {
            ty,
            block,
            field,
            bits,
            why,
        } => QuantError::UndefinedAffinePair {
            ty,
            block: block0 + block,
            field,
            bits,
            why,
        },
        QuantError::E4m3Nan { at, byte } => QuantError::E4m3Nan {
            at: value0 + at,
            byte,
        },
        QuantError::E4m3NonFinite { at, byte } => QuantError::E4m3NonFinite {
            at: value0 + at,
            byte,
        },
        QuantError::Unsupported(_)
        | QuantError::NoActivationFormat(_)
        | QuantError::UnalignedDst { .. }
        | QuantError::ShortSrc { .. }
        | QuantError::NotUe4m3 { .. } => e,
    }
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

    /// The whole span at once: one f32 copy of every value, then block by block, the first
    /// refusal returned. The rule [`q8_0_of_rows`]' tiles must give bit for bit.
    fn whole_span(
        ty: GgmlType,
        src: &[u8],
        rows: usize,
        k: usize,
    ) -> Result<Q8_0Rows, RequantError> {
        let mut vals = vec![0.0f32; rows * k];
        dequant_row(ty, src, &mut vals).map_err(|source| RequantError::Dequant { ty, source })?;
        let mut bytes = Vec::new();
        let (mut max_abs, mut max_abs_err) = (0.0f32, 0.0f32);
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

    /// The tiles' result is the whole span's, bit for bit: the bytes, and the two maxima.
    fn assert_whole_span(ty: GgmlType, src: &[u8], rows: usize, k: usize) {
        let got = q8_0_of_rows(ty, src, rows, k);
        let want = whole_span(ty, src, rows, k);
        let bits = |r: &Result<Q8_0Rows, RequantError>| {
            r.as_ref()
                .map(|r| (r.max_abs.to_bits(), r.max_abs_err.to_bits()))
                .ok()
        };
        assert_eq!(
            bits(&got),
            bits(&want),
            "{ty} {rows}x{k}: the maxima's bits"
        );
        assert_eq!(got, want, "{ty} {rows}x{k}: the bytes or the refusal");
    }

    /// `n` bytes from a fixed generator.
    fn noise(n: usize, seed: u32) -> Vec<u8> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 24) as u8
            })
            .collect()
    }

    /// Rows of every width a tile cuts differently — rows shorter than a tile, rows that do not
    /// divide it, odd row counts, a span that is no whole number of tiles — of the float types
    /// (block 1), Q8_0 (block 32) and two K-quants (block 256) quantize to the whole span's
    /// bytes and maxima. Mutant: a tile's values quantized from the wrong offset of the source,
    /// or a tile's maxima dropped: the bytes or the maxima differ.
    #[test]
    fn tiles_give_the_whole_spans_bytes_and_maxima() {
        for (ty, rows, k) in [
            (GgmlType::F32, 3, 64),
            (GgmlType::F32, 129, 1024),
            (GgmlType::BF16, 5, 96),
            (GgmlType::BF16, 193, 1536),
            (GgmlType::F16, 7, 128),
            (GgmlType::F16, 161, 1056),
            (GgmlType::Q8_0, 145, 768),
            (GgmlType::Q6_K, 131, 768),
            (GgmlType::Q3_K, 129, 512),
        ] {
            let values = rows * k;
            let src: Vec<u8> = match ty {
                GgmlType::F32 => (0..values)
                    .flat_map(|i| (((i % 503) as f32 - 251.0) * 0.01375).to_le_bytes())
                    .collect(),
                GgmlType::BF16 => (0..values)
                    .flat_map(|i| {
                        crate::quant::fp32_to_bf16_bits(((i % 401) as f32 - 200.0) * 0.025)
                            .to_le_bytes()
                    })
                    .collect(),
                GgmlType::F16 => (0..values)
                    .flat_map(|i| {
                        crate::quant::f32_to_f16_bits(((i % 311) as f32 - 155.0) * 0.03125)
                            .to_le_bytes()
                    })
                    .collect(),
                // Each block its f16 scale first (Q8_0) or last (the K-quants), the rest codes:
                // every code byte of these types is a value.
                GgmlType::Q8_0 => (0..values / 32)
                    .flat_map(|b| {
                        let d = crate::quant::f32_to_f16_bits(0.01 + (b % 29) as f32 * 0.002);
                        [d.to_le_bytes().to_vec(), noise(32, b as u32)].concat()
                    })
                    .collect(),
                GgmlType::Q6_K | GgmlType::Q3_K => {
                    let codes = if ty == GgmlType::Q6_K { 208 } else { 108 };
                    (0..values / 256)
                        .flat_map(|b| {
                            let d = crate::quant::f32_to_f16_bits(0.002 * ((b % 37) + 1) as f32);
                            [noise(codes, b as u32), d.to_le_bytes().to_vec()].concat()
                        })
                        .collect()
                }
                _ => unreachable!("the cases above name these types alone"),
            };
            assert!(
                (values > TILE && !values.is_multiple_of(TILE)) || values < TILE,
                "{ty} {rows}x{k}: a span of tiles with a partial last one, or less than one tile"
            );
            assert_whole_span(ty, &src, rows, k);
        }
    }

    /// Every refusal is the whole span's, its place counted from the tensor's start: the first
    /// block that does not quantize when two tiles hold one; a block scale that is not finite,
    /// and an f8 byte that is no value, in a tile past the first; and a dequantization refusal in
    /// a later tile over a block that does not quantize in an earlier one, as the whole span's
    /// dequantization ran before any block was quantized. Mutant: a refusal's block or value
    /// counted from its tile's start, or the walk returning at the first block that does not
    /// quantize: the refusal differs.
    #[test]
    fn a_refusal_names_its_place_in_the_whole_span() {
        // F32: infinities in blocks 715 and 3500, which lie in tiles 5 and 27.
        let (rows, k) = (128, 1024);
        let mut f: Vec<u8> = (0..rows * k)
            .flat_map(|i| ((i % 97) as f32 * 0.1).to_le_bytes())
            .collect();
        for block in [715usize, 3500] {
            let at = (block * BLOCK + 7) * 4;
            f[at..at + 4].copy_from_slice(&f32::INFINITY.to_le_bytes());
        }
        assert_eq!(
            q8_0_of_rows(GgmlType::F32, &f, rows, k),
            Err(RequantError::Block {
                ty: GgmlType::F32,
                block: 715
            }),
            "the first block that does not quantize"
        );
        assert_whole_span(GgmlType::F32, &f, rows, k);

        // FP8_B128: 132 bytes a block (an f32 scale, then 128 e4m3 bytes); block 100 lies in
        // tile 3 (32 blocks a tile).
        let fp8 = |bad_scale: Option<usize>, bad_byte: Option<usize>| -> Vec<u8> {
            (0..160usize)
                .flat_map(|b| {
                    let d: f32 = if Some(b) == bad_scale { f32::NAN } else { 0.5 };
                    let mut blk = d.to_le_bytes().to_vec();
                    blk.extend((0..128).map(|j| ((b + j) % 0x70) as u8));
                    if let Some(at) = bad_byte.filter(|&at| at / 128 == b) {
                        blk[4 + at % 128] = 0x7f;
                    }
                    blk
                })
                .collect()
        };
        let (rows, k) = (40, 512);
        let src = fp8(Some(100), None);
        assert!(
            matches!(
                q8_0_of_rows(GgmlType::FP8_B128, &src, rows, k),
                Err(RequantError::Dequant {
                    source: QuantError::UndefinedF32Scale { block: 100, .. },
                    ..
                })
            ),
            "the scale of block 100 named as block 100"
        );
        assert_whole_span(GgmlType::FP8_B128, &src, rows, k);
        let src = fp8(None, Some(100 * 128 + 9));
        assert!(
            matches!(
                q8_0_of_rows(GgmlType::FP8_B128, &src, rows, k),
                Err(RequantError::Dequant {
                    source: QuantError::E4m3Nan { at: 12809, .. },
                    ..
                })
            ),
            "the byte of value 12809 named as value 12809"
        );
        assert_whole_span(GgmlType::FP8_B128, &src, rows, k);

        // F8E4M3: one byte a value; value 9001 lies in tile 2.
        let mut e4m3: Vec<u8> = (0..64 * 256).map(|i| (i % 0x70) as u8).collect();
        e4m3[9001] = 0xff;
        assert!(
            matches!(
                q8_0_of_rows(GgmlType::F8E4M3, &e4m3, 64, 256),
                Err(RequantError::Dequant {
                    source: QuantError::E4m3Nan { at: 9001, .. },
                    ..
                })
            ),
            "the byte of value 9001 named as value 9001"
        );
        assert_whole_span(GgmlType::F8E4M3, &e4m3, 64, 256);

        // FP8_B128 with blocks that do not quantize in tile 0 (its first block's values, up to
        // 120, by a scale of 1e6: finite, but amax / 127 past f16's largest) and, in the second
        // case, a scale that is not finite in tile 3.
        let mut src = fp8(None, None);
        src[..4].copy_from_slice(&1.0e6f32.to_le_bytes());
        assert!(
            matches!(
                q8_0_of_rows(GgmlType::FP8_B128, &src, rows, k),
                Err(RequantError::Block { .. })
            ),
            "a block of tile 0 does not quantize"
        );
        assert_whole_span(GgmlType::FP8_B128, &src, rows, k);
        let mut src = fp8(Some(100), None);
        src[..4].copy_from_slice(&1.0e6f32.to_le_bytes());
        assert!(
            matches!(
                q8_0_of_rows(GgmlType::FP8_B128, &src, rows, k),
                Err(RequantError::Dequant {
                    source: QuantError::UndefinedF32Scale { block: 100, .. },
                    ..
                })
            ),
            "the later tile's dequantization refusal wins over the earlier block"
        );
        assert_whole_span(GgmlType::FP8_B128, &src, rows, k);
    }
}
