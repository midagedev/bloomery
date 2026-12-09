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
use std::mem::MaybeUninit;
use std::time::Duration;

/// The values of one Q8_0 block.
const BLOCK: usize = 32;
/// The bytes of one Q8_0 block: an f16 scale and 32 i8 codes.
const Q8_BYTES: usize = 34;
/// L1-resident f32 scratch capacity per worker (4096 values = 16 KiB), a multiple of every ggml
/// block size up to 256 and of [`BLOCK`].
const TILE_VALS: usize = 4096;
/// Minimum rows and minimum values per worker before splitting across threads.
const MIN_PARALLEL_ROWS: usize = 32;
const MIN_WORKER_VALS: usize = 4096;
const MAX_WORKERS: usize = 32;

const fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

enum SpanError {
    Dequant(QuantError),
    Block(usize),
}

fn offset_quant_error(err: QuantError, src_block0: usize) -> QuantError {
    match err {
        QuantError::UndefinedScale {
            ty,
            block,
            sub,
            byte,
            why,
        } => QuantError::UndefinedScale {
            ty,
            block: src_block0 + block,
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
            block: src_block0 + block,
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
            block: src_block0 + block,
            field,
            bits,
            why,
        },
        other => other,
    }
}

#[derive(Clone, Copy)]
struct SpanGeom {
    ty: GgmlType,
    blck: usize,
    tsz: usize,
    tile_vals: usize,
}

impl SpanGeom {
    fn requant_span(
        self,
        val0: usize,
        span_vals: usize,
        span_src: &[u8],
        span_dst: &mut [MaybeUninit<u8>],
    ) -> Result<(f32, f32), SpanError> {
        let mut stack_buf = [0.0f32; TILE_VALS];
        let mut heap_buf = Vec::new();
        let scratch: &mut [f32] = if self.tile_vals <= TILE_VALS {
            &mut stack_buf[..self.tile_vals]
        } else {
            heap_buf.resize(self.tile_vals, 0.0);
            &mut heap_buf
        };
        let src_block0 = val0 / self.blck;
        let q8_block0 = val0 / BLOCK;
        let (mut max_abs, mut max_abs_err) = (0.0f32, 0.0f32);
        let mut first_bad_block: Option<usize> = None;
        let mut at_vals = 0usize;
        while at_vals < span_vals {
            let n = (span_vals - at_vals).min(self.tile_vals);
            let cur_src_block = src_block0 + at_vals / self.blck;
            let src_off = (at_vals / self.blck) * self.tsz;
            let src_end = src_off + (n / self.blck) * self.tsz;
            let vals = &mut scratch[..n];
            dequant_row(self.ty, &span_src[src_off..src_end], vals)
                .map_err(|e| SpanError::Dequant(offset_quant_error(e, cur_src_block)))?;
            if first_bad_block.is_none() {
                let cur_q8_block = q8_block0 + at_vals / BLOCK;
                for (b, v) in vals.as_chunks::<BLOCK>().0.iter().enumerate() {
                    let Some(q) = Q8Block::quantize_ref(v) else {
                        first_bad_block = Some(cur_q8_block + b);
                        break;
                    };
                    let d = crate::quant::half_to_f32(q.d);
                    for (&x, &c) in v.iter().zip(&q.q) {
                        max_abs = max_abs.max(x.abs());
                        max_abs_err = max_abs_err.max((x - d * f32::from(c)).abs());
                    }
                    let raw = q.to_bytes();
                    let out_off = (at_vals / BLOCK + b) * Q8_BYTES;
                    for (slot, &byte) in span_dst[out_off..out_off + Q8_BYTES].iter_mut().zip(&raw)
                    {
                        slot.write(byte);
                    }
                }
            }
            at_vals += n;
        }
        match first_bad_block {
            Some(block) => Err(SpanError::Block(block)),
            None => Ok((max_abs, max_abs_err)),
        }
    }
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
    let dequant_err = |source| RequantError::Dequant { ty, source };
    if !ty.has_dequant() {
        return Err(dequant_err(QuantError::Unsupported(ty)));
    }
    let blck = usize::try_from(
        ty.blck_size()
            .ok_or_else(|| dequant_err(QuantError::Unsupported(ty)))?
            .max(1),
    )
    .map_err(|_| shape())?;
    let tsz = usize::try_from(
        ty.type_size()
            .ok_or_else(|| dequant_err(QuantError::Unsupported(ty)))?,
    )
    .map_err(|_| shape())?;
    if !values.is_multiple_of(blck) {
        return Err(dequant_err(QuantError::UnalignedDst {
            ty,
            dst: values,
            blck,
        }));
    }
    let need = (values / blck).checked_mul(tsz).ok_or_else(shape)?;
    if src.len() < need {
        return Err(dequant_err(QuantError::ShortSrc {
            ty,
            src: src.len(),
            need,
            n: values,
        }));
    }
    let step_vals = (blck / gcd(blck, BLOCK))
        .checked_mul(BLOCK)
        .ok_or_else(shape)?;
    let total_steps = values / step_vals;
    let geom = SpanGeom {
        ty,
        blck,
        tsz,
        tile_vals: (TILE_VALS / step_vals).max(1) * step_vals,
    };
    let out_len = (values / BLOCK).checked_mul(Q8_BYTES).ok_or_else(shape)?;
    let mut bytes: Vec<u8> = Vec::with_capacity(out_len);
    let max_by_work = total_steps / MIN_WORKER_VALS.div_ceil(step_vals).max(1);
    let workers = if rows < MIN_PARALLEL_ROWS || max_by_work <= 1 {
        1
    } else {
        std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(MAX_WORKERS)
            .min(max_by_work)
    };
    let results: Vec<Result<(f32, f32), SpanError>> = if workers <= 1 {
        let spare = &mut bytes.spare_capacity_mut()[..out_len];
        vec![geom.requant_span(0, values, &src[..need], spare)]
    } else {
        let mut rest_src = &src[..need];
        let mut rest_dst = &mut bytes.spare_capacity_mut()[..out_len];
        let mut jobs = Vec::with_capacity(workers);
        let mut step_cursor = 0usize;
        for idx in 0..workers {
            let span_steps = (total_steps - step_cursor).div_ceil(workers - idx);
            let span_vals = span_steps * step_vals;
            let (s_chunk, s_after) = rest_src.split_at((span_vals / blck) * tsz);
            let (d_chunk, d_after) =
                std::mem::take(&mut rest_dst).split_at_mut((span_vals / BLOCK) * Q8_BYTES);
            rest_src = s_after;
            rest_dst = d_after;
            jobs.push((step_cursor * step_vals, span_vals, s_chunk, d_chunk));
            step_cursor += span_steps;
        }
        let mut iter = jobs.into_iter();
        let own = iter.next().expect("workers >= 2");
        let others: Vec<_> = iter
            .map(|(v, n, s, d)| (v, n, s, std::sync::Mutex::new(Some(d))))
            .collect();
        std::thread::scope(|scope| {
            let mut spawned = Vec::with_capacity(others.len());
            for (val0, span_vals, s_chunk, d_slot) in &others {
                let (val0, span_vals, s_chunk) = (*val0, *span_vals, *s_chunk);
                match std::thread::Builder::new()
                    .name("q8-requant".to_owned())
                    .spawn_scoped(scope, move || {
                        if os::THREAD_INHERITS_AFFINITY
                            && os::mask_cpus().is_ok_and(|m| m.len() == 1)
                        {
                            let _ = os::float_everywhere();
                        }
                        let d_chunk = d_slot
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .take()
                            .expect("spawned worker claims its destination slice once");
                        geom.requant_span(val0, span_vals, s_chunk, d_chunk)
                    }) {
                    Ok(h) => spawned.push(Ok(h)),
                    Err(_) => {
                        let d_chunk = d_slot
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .take()
                            .expect("unspawned slot still holds its destination slice");
                        spawned.push(Err(geom.requant_span(val0, span_vals, s_chunk, d_chunk)));
                    }
                }
            }
            let mut out = Vec::with_capacity(workers);
            out.push(geom.requant_span(own.0, own.1, own.2, own.3));
            for slot in spawned {
                match slot {
                    Ok(h) => match h.join() {
                        Ok(res) => out.push(res),
                        Err(payload) => std::panic::resume_unwind(payload),
                    },
                    Err(res) => out.push(res),
                }
            }
            out
        })
    };
    let (mut max_abs, mut max_abs_err, mut first_block_err) = (0.0f32, 0.0f32, None);
    for res in results {
        match res {
            Ok((a, e)) => {
                max_abs = max_abs.max(a);
                max_abs_err = max_abs_err.max(e);
            }
            Err(SpanError::Dequant(source)) => return Err(RequantError::Dequant { ty, source }),
            Err(SpanError::Block(block)) => {
                if first_block_err.is_none() {
                    first_block_err = Some(block);
                }
            }
        }
    }
    if let Some(block) = first_block_err {
        return Err(RequantError::Block { ty, block });
    }
    // SAFETY: `out_len <= bytes.capacity()`, and every slice partitioning `0..out_len` returned
    // `Ok`, having written all 34 bytes of each Q8_0 block into `bytes`'s spare capacity.
    unsafe { bytes.set_len(out_len) };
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

    fn sequential_reference(ty: GgmlType, src: &[u8], rows: usize, k: usize) -> Q8_0Rows {
        let blck = ty.blck_size().unwrap().max(1) as usize;
        let tsz = ty.type_size().unwrap() as usize;
        let row_src_bytes = (k / blck) * tsz;
        let mut row_vals = vec![0.0f32; k];
        let mut bytes = Vec::with_capacity(rows * (k / BLOCK) * Q8_BYTES);
        let mut max_abs = 0.0f32;
        let mut max_abs_err = 0.0f32;
        for r in 0..rows {
            let s = &src[r * row_src_bytes..(r + 1) * row_src_bytes];
            dequant_row(ty, s, &mut row_vals).expect("reference row dequantizes");
            for v in row_vals.as_chunks::<BLOCK>().0 {
                let q = Q8Block::quantize_ref(v).expect("reference block quantizes");
                let d = crate::quant::half_to_f32(q.d);
                for (&x, &c) in v.iter().zip(&q.q) {
                    max_abs = max_abs.max(x.abs());
                    max_abs_err = max_abs_err.max((x - d * f32::from(c)).abs());
                }
                bytes.extend_from_slice(&q.to_bytes());
            }
        }
        Q8_0Rows {
            bytes,
            max_abs,
            max_abs_err,
        }
    }

    /// Parallel L1-tiled `q8_0_of_rows` produces bit-for-bit identical Q8_0 bytes, `max_abs`,
    /// `max_abs_err`, and global failing block indices as sequential single-row dequant + quant.
    #[test]
    fn parallel_tiled_requant_matches_sequential_reference_across_types_and_shapes() {
        let mut rng = 0x1234_5678_u32;
        let mut next_u8 = || {
            rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (rng >> 24) as u8
        };
        for (ty, rows, k) in [
            (GgmlType::F32, 3, 64),
            (GgmlType::F32, 129, 1024),
            (GgmlType::BF16, 5, 96),
            (GgmlType::BF16, 193, 1536),
            (GgmlType::F16, 7, 128),
            (GgmlType::F16, 160, 1024),
            (GgmlType::Q8_0, 145, 768),
            (GgmlType::Q6_K, 131, 768),
            (GgmlType::Q3_K, 129, 512),
        ] {
            let values = rows * k;
            let blck = ty.blck_size().unwrap().max(1) as usize;
            let tsz = ty.type_size().unwrap() as usize;
            let nblocks = values / blck;
            let mut src = Vec::with_capacity(nblocks * tsz);
            match ty {
                GgmlType::F32 => {
                    for i in 0..values {
                        let v = ((i as i32 % 503) - 251) as f32 * 0.01375;
                        src.extend_from_slice(&v.to_le_bytes());
                    }
                }
                GgmlType::BF16 => {
                    for i in 0..values {
                        let v = ((i as i32 % 401) - 200) as f32 * 0.025;
                        src.extend_from_slice(&crate::quant::fp32_to_bf16_bits(v).to_le_bytes());
                    }
                }
                GgmlType::F16 => {
                    for i in 0..values {
                        let v = ((i as i32 % 311) - 155) as f32 * 0.03125;
                        src.extend_from_slice(&crate::quant::f32_to_f16_bits(v).to_le_bytes());
                    }
                }
                GgmlType::Q8_0 => {
                    for b in 0..nblocks {
                        let d = crate::quant::f32_to_f16_bits(0.01 + (b % 29) as f32 * 0.002);
                        src.extend_from_slice(&d.to_le_bytes());
                        for _ in 0..32 {
                            src.push(next_u8());
                        }
                    }
                }
                GgmlType::Q6_K => {
                    for b in 0..nblocks {
                        for _ in 0..208 {
                            src.push(next_u8());
                        }
                        let d = crate::quant::f32_to_f16_bits(0.002 * ((b % 37) + 1) as f32);
                        src.extend_from_slice(&d.to_le_bytes());
                    }
                }
                GgmlType::Q3_K => {
                    for b in 0..nblocks {
                        for _ in 0..108 {
                            src.push(next_u8());
                        }
                        let d = crate::quant::f32_to_f16_bits(0.003 * ((b % 31) + 1) as f32);
                        src.extend_from_slice(&d.to_le_bytes());
                    }
                }
                _ => unreachable!("only the six listed types are tested here"),
            }
            let got = q8_0_of_rows(ty, &src, rows, k).expect("parallel tiled requant succeeds");
            let want = sequential_reference(ty, &src, rows, k);
            assert_eq!(got.bytes, want.bytes, "{ty} {rows}x{k} Q8_0 bytes");
            assert_eq!(
                got.max_abs.to_bits(),
                want.max_abs.to_bits(),
                "{ty} {rows}x{k} max_abs bits"
            );
            assert_eq!(
                got.max_abs_err.to_bits(),
                want.max_abs_err.to_bits(),
                "{ty} {rows}x{k} max_abs_err bits"
            );
        }

        let (rows, k) = (128, 1024);
        let mut f: Vec<u8> = (0..rows * k)
            .flat_map(|i| ((i % 97) as f32 * 0.1).to_le_bytes())
            .collect();
        let early_block = 715usize;
        let late_block = 3500usize;
        for blk in [early_block, late_block] {
            let at = (blk * BLOCK + 7) * 4;
            f[at..at + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        }
        assert_eq!(
            q8_0_of_rows(GgmlType::F32, &f, rows, k),
            Err(RequantError::Block {
                ty: GgmlType::F32,
                block: early_block,
            }),
            "parallel requant reports the earliest failing block index deterministically"
        );
    }
}
