//! A ModelOpt checkpoint's tensors in GGUF's types: one table ([`normalize`]) from the format a
//! tensor is placed in ([`quant_config::Format`]) to the GGUF type it is written as and the
//! repack that takes it there. A model's map supplies only names, roles and shapes; the type
//! follows from the format and from how the role reads the tensor ([`Use`]).
//!
//! ModelOpt stores an NVFP4 linear `<stem>` as a triple: `<stem>.weight`, U8 `[rows, k/2]`, two
//! E2M1 codes a byte (value `2i` in the low nibble, `2i + 1` in the high); `<stem>.weight_scale`,
//! F8_E4M3 `[rows, k/16]`, one scale a 16-value group; and `<stem>.weight_scale_2`, one F32, the
//! tensor's scale. A value is `e2m1 · weight_scale · weight_scale_2`. The plan names the two
//! scales a weight reads ([`Placed::companions`]); a module that stores no tensor scale reads the
//! one its parent module shares.
//!
//! GGUF's NVFP4 block (type 40, [`gguf::quant::dequant_row`]) holds 64 values in 36 bytes: the four
//! groups' scale bytes, then 32 code bytes, group `s`'s value `j` in the low nibble of byte `8s + j`
//! and value `j + 8` in its high nibble. The reader moves the nibbles into that order and copies
//! the scale bytes as they are; the tensor scale becomes the f32 the GGUF file keeps beside the
//! weight as `<stem>.scale`. A routed stack ([`Stack`]) has one tensor scale per expert, so its
//! `.scale` holds one value per expert, in expert order.
//!
//! A scale byte UE4M3 does not define as a scale (bit 7 set, or `0x7F`) is refused by name, as the
//! block's decode refuses it, rather than stripped of bit 7. `<stem>.input_scale`, the activation
//! scale ModelOpt calibrates for 4-bit activations, has no place in the block; the reader leaves it.
//!
//! compressed-tensors' `nvfp4-pack-quantized` ([`Format::Nvfp4Ct`]) stores the same codes and block
//! scales as `<stem>.weight_packed` and `<stem>.weight_scale` and a `<stem>.weight_global_scale` `g`
//! that is a divisor: the tensor scale is `1 / g` in f32, where ModelOpt's `weight_scale_2` is the
//! multiplier itself. Past that one value it is read as ModelOpt's NVFP4 is, so every reader of the
//! normalized tensor is the same. Its `<stem>.input_global_scale`, the scale of a 4-bit activation,
//! is read and refused unless one finite positive F32, and then unused: activations are quantized
//! to 8 bits here.
//!
//! MLX's affine quantization stores a weight `<stem>.weight` as U32 words holding `bits`-bit codes
//! along the last dim, with `<stem>.scales` and `<stem>.biases`, BF16 or F16 `[.., k/64]` (one
//! dtype for both of a weight), one pair a group of 64 values; a value is `scale · code + bias`. A
//! routed stack is one tensor whose first dim is the experts. GGUF's MLX_A4 and MLX_A8 blocks (BF16
//! pairs) and MLX_A4H and MLX_A8H blocks (F16 pairs) ([`gguf::quant::dequant_row`]) hold one
//! group: its code words, then its scale, then its bias. The reader (`mlx_affine`) moves those
//! bytes group by group and computes none of them.

use std::collections::HashMap;
use std::ops::Range;

use gguf::quant::{
    E4m3Rows, GgmlType, MXFP6_BYTES, Nvfp4Rows, Q8Block, QuantError, check_fp8_b128,
    check_mlx_affine, check_mxfp8, dequant_row, e8m0_to_f32_half, fp4_pair, mxfp6_pack,
    nvfp4_group_to_block, ue4m3_to_f32_half,
};

use crate::csf;
use crate::quant_config::{Format, Placed};
use safetensors::{Dtype, Raw};

/// Why a ModelOpt tensor was refused.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Safetensors(#[from] safetensors::Error),
    #[error("modelopt nvfp4: {name}: {what}")]
    Shape { name: String, what: String },
    #[error(transparent)]
    Csf(#[from] csf::Error),
    #[error("{name}: {format} {what}")]
    Format {
        name: String,
        format: Format,
        what: String,
    },
    #[error("modelopt nvfp4: {name}: row {row} group {group}: {source}")]
    Scale {
        name: String,
        row: usize,
        group: usize,
        source: QuantError,
    },
}

/// What a role makes of a weight its checkpoint stores unquantized (BF16 or F32).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plain {
    /// ggml's reference Q8_0 ([`Q8Block::quantize_ref`]), as llama.cpp's converters write it.
    Q8_0,
    F32,
    /// BF16 as stored; an F32 tensor is refused.
    Bf16,
    /// [`GgmlType::MXFP8`] under the smallest power-of-two scale a block of 32 values fits E4M3
    /// at ([`mxfp8_fit`]).
    Mxfp8,
    /// [`GgmlType::MXFP6`]: the E2M3 value nearest each stored one under the power-of-two scale a
    /// block of 32 values loses least at ([`mxfp6_fit`]). A `qscale_weight` beside the matrix is
    /// another grid's and is not read.
    Mxfp6,
}

/// How a role reads its tensor, which with the tensor's format picks its GGUF type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Use {
    /// A matrix or vector a kernel reads: a quantized format keeps its blocks; an unquantized
    /// one is written as the role asks.
    Matrix(Plain),
    /// A matrix the card reads as Q8_0 whatever its checkpoint stores. BF16 and F32 are written
    /// as [`Plain::Q8_0`] writes them; an FP8 weight of one scale a block, a row or the tensor
    /// is a quantized source quantized again: each value is exact (its E4M3 byte times its
    /// block's f32 scale, one rounding), and ggml's reference Q8_0 rounds it once more
    /// ([`Q8Block::quantize_ref`]). No lever keeps the stored format, and a format with no such
    /// source (NVFP4, MXFP8, MLX) has no type here.
    Q8_0,
    /// A matrix a card with FP8 products reads: an FP8 weight of one scale a row or the tensor
    /// keeps its values ([`GgmlType::FP8_B128`], as [`Use::Matrix`] holds it); any other is
    /// [`Use::Q8_0`]'s.
    Fp8Rows,
    /// A table the host reads a row at a time ([`GgmlType::F8E4M3_ROWS`]).
    Rows,
    /// A BF16 matrix that holds an F32 `qscale_weight` beside it (a Mistral consolidated
    /// checkpoint's FP8-trained weights: its place names the scale), read as
    /// [`GgmlType::MXFP8`] the way the checkpoint's own loader quantizes it: each 32 values of a
    /// row divided by the block's power-of-two scale and rounded to E4M3 (ties to even), the
    /// scale's exponent the block's E8M0 byte ([`mxfp8_scaled`]). The values are the master
    /// weights, not FP8 ones: the rounding is the conversion, and most values move by it.
    Mxfp8Scaled,
    /// The weight's own values as [`GgmlType::BF16`], for a map that moves single values or a
    /// quantizer that searches them: BF16 as stored, an MXFP8 weight each value its E4M3 byte
    /// times its block's power of two, which BF16 holds exactly (four significant bits) down to
    /// its own smallest step; a value under that step is refused, never rounded. A stack of
    /// experts is one matrix an expert.
    Exact,
}

impl Use {
    /// The role a weight stored in `format` is read in: [`Use::Fp8Rows`] settled, every other
    /// role itself.
    #[must_use]
    pub fn of(self, format: Format) -> Use {
        match (self, format) {
            (Use::Fp8Rows, Format::Fp8Channel | Format::Fp8Tensor) => Use::Matrix(Plain::Q8_0),
            (Use::Fp8Rows, _) => Use::Q8_0,
            (role, _) => role,
        }
    }
}

/// One tensor in its GGUF type.
#[derive(Debug, Default, PartialEq)]
pub struct Normal {
    pub type_id: u32,
    /// ggml's dims, the fastest axis first.
    pub dims: Vec<u64>,
    /// Row-major in the type's blocks.
    pub bytes: Vec<u8>,
    /// The values of the `<stem>.scale` the type reads beside it; empty for a type that reads
    /// none.
    pub scale: Vec<f32>,
}

/// The GGUF type id `format` is written as when `role` reads it: the table [`normalize`] runs.
///
/// | format | [`Use::Matrix`] | [`Use::Rows`] |
/// |---|---|---|
/// | NVFP4 (ModelOpt) | NVFP4 (40), `.scale` a tensor or an expert ([`Stack`]) | [`GgmlType::NVFP4_ROWS`], `.scale` the table's |
/// | NVFP4 with `csf` or `csf_32x2_v1` scales | as NVFP4, the scales decoded first ([`csf`]) | none |
/// | NVFP4 compressed-tensors | as NVFP4, `.scale` the reciprocal of `weight_global_scale` | as NVFP4 |
/// | F8_E4M3 with one scale a block (MXFP8's E8M0 a 32 values, an FP8 block format's), a row or the tensor | the card type the format is held in ([`Format::card_type`]): [`GgmlType::FP8_B128`] or [`GgmlType::MXFP8`], values as stored, each row block the scale of the checkpoint's block it lies in (`fp8_append`) | MXFP8 alone: [`GgmlType::MXFP8`], each row's blocks as the matrix's |
/// | NVFP4 or MXFP8 experts of an `inkling2` checkpoint, one 3-D tensor a matrix ([`Format::Nvfp4Amax`], [`Format::Mxfp8Stacked`]) | NVFP4 (40), `.scale` an expert (its `amax` over the outer denominator), or [`GgmlType::MXFP8`], the stack's experts written one after another (`stacked_experts`) | none |
/// | MXFP4 (OCP): E2M1 pairs, one E8M0 a 32 values; as a stack of experts one bare 3-D tensor beside its scale plane ([`Format::Mxfp4Stacked`]) | [`GgmlType::MXFP4`], each block's scale byte as stored and its codes moved to ggml's order (`mxfp4_append`), a stack one matrix an expert | [`GgmlType::MXFP4_ROWS`] for a per-expert stack kept in place ([`Format::Mxfp4`] alone), its code and scale planes as stored ([`mxfp4_rows_scale`]); no made form, so a plan that would make them is refused (`folder::planned_tensors`) |
/// | MLX affine, 4 or 8 bits, groups of 64 | the card type the format is held in: [`GgmlType::MLX_A4`] or [`GgmlType::MLX_A8`] for BF16 scales and biases, [`GgmlType::MLX_A4H`] or [`GgmlType::MLX_A8H`] for F16 ones, each group's words, scale and bias as stored, a stack one tensor `[k, rows, n_expert]` (`mlx_affine`) | none |
/// | BF16, F32 | Q8_0, F32, BF16, MXFP8 or MXFP6 as [`Plain`] says | none |
/// | BF16 with a `qscale_weight` companion | [`Use::Mxfp8Scaled`]: [`GgmlType::MXFP8`], the values rounded to E4M3 under the block's power-of-two scale ([`mxfp8_scaled`]) | none |
/// | F16 | F32 only, each value widened exactly; Q8_0 and BF16 have no type for it | none |
/// | BF16, F32, or F8_E4M3 held as FP8_B128 | [`Use::Q8_0`]: Q8_0, an FP8 weight decoded exactly and quantized again | none |
/// | as the row above | [`Use::Fp8Rows`]: as [`Use::of`] settles it | none |
/// | BF16, or F8_E4M3 with one E8M0 a 32 values, a weight or a stack | [`Use::Exact`]: BF16, every value the stored one | none |
/// | FP8 with one tensor scale (its companion) | as above | [`GgmlType::F8E4M3_ROWS`], bytes as stored |
///
/// Every other pair has no GGUF type here yet.
#[must_use]
pub fn type_of(format: Format, role: Use) -> Option<u32> {
    match (format, role.of(format)) {
        (
            Format::Nvfp4 | Format::Nvfp4Csf | Format::Nvfp4Csf32 | Format::Nvfp4Ct,
            Use::Matrix(_),
        ) => Some(GgmlType::NVFP4.as_u32()),
        (Format::Nvfp4 | Format::Nvfp4Ct, Use::Rows) => Some(GgmlType::NVFP4_ROWS.as_u32()),
        (Format::Mxfp4, Use::Rows) => Some(GgmlType::MXFP4_ROWS.as_u32()),
        (
            Format::Mxfp8
            | Format::Fp8Block { .. }
            | Format::Fp8Channel
            | Format::Fp8Tensor
            | Format::MlxAffine { .. }
            | Format::MlxAffineF16 { .. },
            Use::Matrix(_),
        ) => format.card_type().map(GgmlType::as_u32),
        (Format::Nvfp4Amax | Format::Mxfp8Stacked, Use::Matrix(_)) => {
            format.card_type().map(GgmlType::as_u32)
        }
        // The MLX expert modes hold the plane pairs ModelOpt's NVFP4 and OCP's MXFP8 do, at
        // MLX's own group shapes, and a stack of them is one tensor whose experts are its stored
        // leading axis: the rows type names its bytes whatever role reads it, at MLX's own group
        // (16 values, not GGUF's 64).
        (Format::MlxNvfp4, Use::Matrix(_) | Use::Rows) => Some(GgmlType::NVFP4_ROWS.as_u32()),
        (Format::MlxMxfp8, Use::Matrix(_) | Use::Rows) => Some(GgmlType::MXFP8.as_u32()),
        (Format::Bf16 | Format::F32, Use::Matrix(Plain::Q8_0) | Use::Q8_0) => {
            Some(GgmlType::Q8_0.as_u32())
        }
        (Format::Fp8Block { .. } | Format::Fp8Channel | Format::Fp8Tensor, Use::Q8_0)
            if format.card_type() == Some(GgmlType::FP8_B128) =>
        {
            Some(GgmlType::Q8_0.as_u32())
        }
        (Format::Bf16 | Format::F32, Use::Matrix(Plain::Mxfp8)) => Some(GgmlType::MXFP8.as_u32()),
        (Format::Bf16 | Format::F32, Use::Matrix(Plain::Mxfp6)) => Some(GgmlType::MXFP6.as_u32()),
        (Format::Bf16 | Format::F32 | Format::F16, Use::Matrix(Plain::F32)) => {
            Some(GgmlType::F32.as_u32())
        }
        (Format::Bf16, Use::Matrix(Plain::Bf16)) | (Format::Bf16 | Format::Mxfp8, Use::Exact) => {
            Some(GgmlType::BF16.as_u32())
        }
        (Format::Mxfp4 | Format::Mxfp4Stacked, Use::Matrix(_)) => Some(GgmlType::MXFP4.as_u32()),
        (Format::Bf16, Use::Mxfp8Scaled) => Some(GgmlType::MXFP8.as_u32()),
        (Format::Fp8Tensor, Use::Rows) => Some(GgmlType::F8E4M3_ROWS.as_u32()),
        (Format::Mxfp8, Use::Rows) => Some(GgmlType::MXFP8.as_u32()),
        _ => None,
    }
}

fn finite(name: &str, raw: &Raw<'_>) -> Result<(), Error> {
    let at = match raw.dtype {
        Dtype::F32 => raw
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .position(|b| !f32::from_le_bytes(*b).is_finite()),
        Dtype::Bf16 => raw
            .bytes
            .as_chunks::<2>()
            .0
            .iter()
            .position(|b| u16::from_le_bytes(*b) & 0x7f80 == 0x7f80),
        Dtype::F16 => raw
            .bytes
            .as_chunks::<2>()
            .0
            .iter()
            .position(|b| u16::from_le_bytes(*b) & 0x7c00 == 0x7c00),
        _ => {
            return Err(safetensors::Error::Dtype {
                name: name.into(),
                dtype: raw.dtype.name().into(),
            }
            .into());
        }
    };
    if let Some(at) = at {
        return Err(Error::Shape {
            name: name.into(),
            what: format!("non-finite value at {at}"),
        });
    }
    Ok(())
}

/// The one format of `sources` (one weight, or a routed stack's experts in expert order), each
/// with its place in the plan.
///
/// # Errors
///
/// No source, and a source placed in another format than the first, by name.
pub fn format_of(sources: &[(&str, &Placed)]) -> Result<Format, Error> {
    let &[(first, placed), ..] = sources else {
        return Err(Error::Shape {
            name: "a tensor".into(),
            what: "has no source".into(),
        });
    };
    if let Some((name, p)) = sources.iter().find(|(_, p)| p.format != placed.format) {
        return Err(Error::Format {
            name: name.to_string(),
            format: p.format,
            what: format!("in a stack whose first source {first} is {}", placed.format),
        });
    }
    Ok(placed.format)
}

/// The checkpoint tensors `sources` (one weight, or a routed stack's experts in expert order),
/// each read through the companions its place in the plan names, in the GGUF type [`type_of`]
/// gives for `role`.
///
/// # Errors
///
/// A refusal of [`format_of`]; a pair [`type_of`] has no type for; a tensor `get` refuses or
/// lacks; a refusal of a [`Stack`]'s push, `fp8_q8_0`, `mlx_affine` or [`expert_planes`]; a stack of a type other than
/// NVFP4 and FP8_B128 or of unquantized experts read other than as F32 or BF16, a stack of MLX
/// tensors (its experts are one tensor), and one of experts of differing shapes; a shape or
/// dtype the format does not hold; a non-finite value or scaled value; and a row a
/// [`Plain::Q8_0`] block does not divide, each by name.
pub fn normalize<'a>(
    get: impl Fn(&str) -> Result<Raw<'a>, safetensors::Error>,
    sources: &[(&str, &Placed)],
    role: Use,
) -> Result<Normal, Error> {
    if role == Use::Mxfp8Scaled {
        let [source] = sources else {
            return Err(Error::Format {
                name: sources.first().map_or("a tensor", |s| s.0).to_string(),
                format: Format::Bf16,
                what: format!(
                    "in a stack of {}: a pow2-scaled matrix is one source",
                    sources.len()
                ),
            });
        };
        return mxfp8_scaled(&get, *source, None);
    }
    let format = format_of(sources)?;
    let role = role.of(format);
    let (name, placed) = sources[0];
    let refuse = |what: String| Error::Format {
        name: name.to_string(),
        format,
        what,
    };
    let type_id = type_of(format, role)
        .ok_or_else(|| refuse(format!("read as {role:?} has no GGUF type here")))?;
    if matches!(format, Format::Nvfp4Amax | Format::Mxfp8Stacked) {
        let [source] = sources else {
            return Err(refuse(format!(
                "in a stack of {}: an `inkling2` expert stack is one tensor",
                sources.len()
            )));
        };
        return stacked_experts(&get, *source, type_id);
    }
    if format == Format::Mxfp4Stacked {
        let [source] = sources else {
            return Err(refuse(format!(
                "in a stack of {}: a stack of expert planes is one tensor",
                sources.len()
            )));
        };
        let experts = stacked_planes(&get, *source)?.2.experts;
        return stacked_mxfp4(&get, *source, role, 0..experts);
    }
    if let Some(mut stack) = Stack::of(format, role, sources.len()) {
        for &source in sources {
            stack.push(&get, source)?;
        }
        return stack.finish();
    }
    match format {
        Format::MlxAffine { .. } | Format::MlxAffineF16 { .. } => {
            let [source] = sources else {
                return Err(refuse(format!(
                    "in a stack of {}: an MLX stack is one tensor",
                    sources.len()
                )));
            };
            mlx_affine(get, *source, type_id)
        }
        // A row table: [`Stack`] writes every NVFP4 matrix.
        Format::Nvfp4 | Format::Nvfp4Ct => {
            let [source] = sources else {
                return Err(refuse("row tables need exactly one source".into()));
            };
            nvfp4_rows(get, *source, type_id)
        }
        _ if sources.len() != 1 => Err(refuse(format!(
            "in a stack of {}: only NVFP4 and FP8_B128 experts stack here",
            sources.len()
        ))),
        Format::Fp8Block { .. } | Format::Fp8Channel | Format::Fp8Tensor if role == Use::Q8_0 => {
            fp8_q8_0(get, sources, type_id)
        }
        _ => plain(get, name, placed, role, type_id),
    }
}

/// [`normalize`] of the part of `sources` that holds the values `at` along dim `dim` of `dims`, the
/// tensor's ggml dims as its map gives them (a weight's `[k, rows]`, a routed stack's
/// `[k, rows, n_expert]`, a plain tensor's own): along a stack's experts the experts `at`; along
/// a matrix dim each weight and the block scale its place names cut to `at` first
/// ([`check_part`]), a compressed scale decoded before it is cut, and the tensor scale kept whole.
///
/// # Errors
///
/// [`check_part`]'s, and every refusal of [`normalize`], each by name.
pub fn normalize_part<'a>(
    get: impl Fn(&str) -> Result<Raw<'a>, safetensors::Error>,
    sources: &[(&str, &Placed)],
    role: Use,
    dims: &[u64],
    at: (usize, Range<u64>),
) -> Result<Normal, Error> {
    if role == Use::Mxfp8Scaled {
        let [source] = sources else {
            return Err(Error::Format {
                name: sources.first().map_or("a tensor", |s| s.0).to_string(),
                format: Format::Bf16,
                what: format!(
                    "in a stack of {}: a pow2-scaled matrix is one source",
                    sources.len()
                ),
            });
        };
        let cut = scaled_cut(&get, *source, dims, at)?;
        return mxfp8_scaled(&get, *source, Some(cut));
    }
    let cuts = match plan_part(&get, sources, role, dims, at)? {
        PartPlan::Sources(r) => return normalize(get, &sources[r], role),
        PartPlan::Stacked(r) => {
            let [source] = sources else {
                unreachable!("plan_part names a stack of one source")
            };
            return stacked_mxfp4(&get, *source, role, r);
        }
        PartPlan::Cuts(cuts) => cuts,
    };
    let encoding = csf::Encoding::of(sources[0].1.format);
    let (decoded, places) = match encoding {
        Some(encoding) => decode_scales(&get, sources, encoding)?,
        None => (HashMap::new(), vec![]),
    };
    let read = |n: &str| match decoded.get(n) {
        Some(t) => Ok(t.raw()),
        None => get(n),
    };
    let mut cut = HashMap::new();
    for c in cuts {
        let raw = read(&c.name)?;
        let mut bytes = Vec::new();
        for r in &c.runs {
            let run = usize::try_from(r.start)
                .ok()
                .zip(usize::try_from(r.end).ok())
                .and_then(|(a, b)| raw.bytes.get(a..b))
                .ok_or_else(|| Error::Format {
                    name: c.name.clone(),
                    format: sources[0].1.format,
                    what: format!("{} bytes do not hold the part's run {r:?}", raw.bytes.len()),
                })?;
            bytes.extend_from_slice(run);
        }
        let shape = c.dims.iter().rev().map(|&d| d as usize).collect();
        cut.insert(
            c.name,
            Stored {
                dtype: raw.dtype,
                shape,
                bytes,
            },
        );
    }
    let read = |n: &str| match cut.get(n) {
        Some(t) => Ok(t.raw()),
        None => read(n),
    };
    if encoding.is_some() {
        let sources: Vec<_> = places.iter().map(|(w, p)| (*w, p)).collect();
        return normalize(read, &sources, role);
    }
    normalize(read, sources, role)
}

/// Check the part of `sources` [`normalize_part`] makes at `at` against what they store, reading
/// headers alone: the cut keeps whole stored values of each weight and whole blocks of its scale
/// grid (a compressed scale's decoded one), except a grid of one block along the dim, which every
/// part reads whole. An MLX affine weight is read whole: its part is the whole of a dim. A vector
/// of one stored value a source (`[n]` over `n` sources) holds its values in its sources: a part
/// reads the sources it holds whole.
///
/// # Errors
///
/// A format with no type for `role`, a row table's part; a dim `dims` lacks, values `dims` does
/// not hold or a stack of another count; a weight whose bytes are not `dims`; values off its
/// stored values or across a scale block, a scale grid of another shape than its format's, and a
/// cut of an MLX affine weight, each by name.
pub fn check_part<'a>(
    get: impl Fn(&str) -> Result<Raw<'a>, safetensors::Error>,
    sources: &[(&str, &Placed)],
    role: Use,
    dims: &[u64],
    at: (usize, Range<u64>),
) -> Result<(), Error> {
    plan_part(&get, sources, role, dims, at).map(|_| ())
}

/// Each stored tensor a part reads, by name, with the byte runs of its data it reads.
pub type StoredRuns = Vec<(String, Vec<Range<u64>>)>;

/// The stored bytes [`normalize_part`] reads for the part of `sources` at `at`, from headers
/// alone: each stored tensor (a weight or a companion its place names) with the byte runs of it
/// the part reads, in source order. A cut weight and its block scale read their part's runs; a
/// stack's experts, a tensor scale and a compressed block scale (decoded whole before its cut)
/// read whole.
///
/// # Errors
///
/// [`check_part`]'s, and a tensor `get` lacks, each by name.
pub fn part_runs<'a>(
    get: impl Fn(&str) -> Result<Raw<'a>, safetensors::Error>,
    sources: &[(&str, &Placed)],
    role: Use,
    dims: &[u64],
    at: (usize, Range<u64>),
) -> Result<StoredRuns, Error> {
    let (read, cuts) = match plan_part(&get, sources, role, dims, at)? {
        PartPlan::Sources(r) => (&sources[r], vec![]),
        // The experts' own planes and scale planes, whole.
        PartPlan::Stacked(r) => {
            let [source] = sources else {
                unreachable!("plan_part names a stack of one source")
            };
            let (_, _, p) = stacked_planes(&get, *source)?;
            let [scale] = source.1.companions.as_slice() else {
                unreachable!("stacked_planes names one scale plane")
            };
            let run = |per: usize| {
                std::iter::once((r.start * per) as u64..(r.end * per) as u64).collect::<Vec<_>>()
            };
            return Ok(vec![
                (source.0.to_string(), run(p.rows * p.k / 2)),
                (scale.clone(), run(p.rows * p.k / 32)),
            ]);
        }
        PartPlan::Cuts(cuts) => (sources, cuts),
    };
    let mut out = Vec::new();
    for &(weight, placed) in read {
        for name in std::iter::once(weight).chain(placed.companions.iter().map(String::as_str)) {
            let runs = match cuts.iter().find(|c| c.name == name) {
                Some(c) => c.runs.clone(),
                None => {
                    let whole = 0..get(name)?.bytes.len() as u64;
                    vec![whole]
                }
            };
            out.push((name.to_string(), runs));
        }
    }
    Ok(out)
}

/// What a part of a tensor reads ([`check_part`]): the sources it holds whole (a stack's experts,
/// a vector's values), or each weight and block scale cut.
enum PartPlan {
    Sources(Range<usize>),
    /// The experts of one stack of expert planes, read as [`stacked_mxfp4`] reads them.
    Stacked(Range<usize>),
    Cuts(Vec<Cut>),
}

/// One stored tensor a part reads cut: its name, the part's ggml dims, and the byte runs of the
/// stored bytes that hold it.
struct Cut {
    name: String,
    dims: Vec<u64>,
    runs: Vec<Range<u64>>,
}

/// The plan of the part of `sources` at `at` ([`check_part`]), from headers alone.
fn plan_part<'a>(
    get: &impl Fn(&str) -> Result<Raw<'a>, safetensors::Error>,
    sources: &[(&str, &Placed)],
    role: Use,
    dims: &[u64],
    (dim, at): (usize, Range<u64>),
) -> Result<PartPlan, Error> {
    let format = format_of(sources)?;
    let refuse = |name: &str, what: String| Error::Format {
        name: name.to_string(),
        format,
        what,
    };
    let first = sources[0].0;
    if role == Use::Mxfp8Scaled {
        let [source] = sources else {
            return Err(refuse(
                first,
                format!(
                    "in a stack of {}: a pow2-scaled matrix is one source",
                    sources.len()
                ),
            ));
        };
        scaled_cut(get, *source, dims, (dim, at))?;
        return Ok(PartPlan::Sources(0..1));
    }
    if role == Use::Rows {
        return Err(refuse(first, "is a row table, which is read whole".into()));
    }
    type_of(format, role)
        .ok_or_else(|| refuse(first, format!("read as {role:?} has no GGUF type here")))?;
    let n = sources.len();
    if format == Format::Mxfp4Stacked {
        let [(weight, placed)] = sources else {
            return Err(refuse(
                first,
                format!("in a stack of {n}: a stack of expert planes is one tensor"),
            ));
        };
        let (w, _, p) = stacked_planes(get, (weight, placed))?;
        if dims != [p.k as u64, p.rows as u64, p.experts as u64] {
            return Err(refuse(
                weight,
                format!(
                    "{dims:?} are not [k, rows, experts] of the stored {:?}",
                    w.shape
                ),
            ));
        }
        if dim != 2 {
            return Err(refuse(
                weight,
                format!(
                    "values {at:?} along dim {dim} of {dims:?}: an expert stack's planes are read \
                     whole, its experts alone in part"
                ),
            ));
        }
        let picked = usize::try_from(at.start)
            .ok()
            .zip(usize::try_from(at.end).ok())
            .filter(|&(a, b)| a < b && b <= p.experts)
            .ok_or_else(|| {
                refuse(
                    weight,
                    format!("experts {at:?} of a stack of {}", p.experts),
                )
            })?;
        return Ok(PartPlan::Stacked(picked.0..picked.1));
    }
    let matrix = match dims {
        [k, rows, experts] if *experts == n as u64 && get(first)?.shape.len() == 2 => {
            vec![*k, *rows]
        }
        // A vector of one stored value a source: the part's values are its sources.
        [values]
            if n > 1 && *values == n as u64 && get(first)?.shape.iter().product::<usize>() == 1 =>
        {
            vec![]
        }
        _ if n == 1 => dims.to_vec(),
        _ => {
            return Err(refuse(
                first,
                format!("{dims:?} are not the dims of a stack of {n}"),
            ));
        }
    };
    if matrix.is_empty() && dim != 0 {
        return Err(refuse(
            first,
            format!("dim {dim} of a vector of {n} sources, which has dim 0 alone"),
        ));
    }
    if (dims.len() == 3 && matrix.len() == 2 && dim == 2) || matrix.is_empty() {
        let picked = usize::try_from(at.start)
            .ok()
            .zip(usize::try_from(at.end).ok())
            .filter(|&(a, b)| a < b && b <= n)
            .ok_or_else(|| refuse(first, format!("experts {at:?} of a stack of {n}")))?;
        return Ok(PartPlan::Sources(picked.0..picked.1));
    }
    let values_per_element = format.logical(&[1])[0] as u64;
    let mut cuts = Vec::new();
    for &(weight, placed) in sources {
        let w = get(weight)?;
        let size = w.dtype.size() as u64;
        if gguf::tensor_bytes(values_per_element, size, &matrix) != Some(w.bytes.len() as u64) {
            return Err(refuse(
                weight,
                format!(
                    "{} {:?} ({} bytes) does not hold {matrix:?}",
                    w.dtype.name(),
                    w.shape,
                    w.bytes.len()
                ),
            ));
        }
        if format.mlx_affine().is_some() {
            mlx_planes(get, weight, placed)?;
            if at.start != 0 || matrix.get(dim) != Some(&at.end) {
                return Err(refuse(
                    weight,
                    format!(
                        "values {at:?} along dim {dim} of {matrix:?}: an MLX affine weight is read whole, its scales and biases are not cut"
                    ),
                ));
            }
            continue;
        }
        if matches!(format, Format::Nvfp4Amax | Format::Mxfp8Stacked) {
            expert_planes(get, weight, placed)?;
            if at.start != 0 || matrix.get(dim) != Some(&at.end) {
                return Err(refuse(
                    weight,
                    format!(
                        "values {at:?} along dim {dim} of {matrix:?}: an expert stack of the parameter groups is read whole, its scale planes are not cut"
                    ),
                ));
            }
            continue;
        }
        if matches!(format, Format::MlxNvfp4 | Format::MlxMxfp8) {
            mlx_expert_planes(get, weight, placed)?;
            if at.start != 0 || matrix.get(dim) != Some(&at.end) {
                return Err(refuse(
                    weight,
                    format!(
                        "values {at:?} along dim {dim} of {matrix:?}: an MLX expert stack is read whole, its scale planes are not cut"
                    ),
                ));
            }
            continue;
        }
        let runs = gguf::tensor_runs(values_per_element, size, &matrix, dim, at.clone())
            .ok_or_else(|| {
                refuse(
                    weight,
                    format!(
                        "values {at:?} along dim {dim} of {matrix:?} are not whole stored values"
                    ),
                )
            })?;
        let mut part = matrix.clone();
        part[dim] = at.end - at.start;
        part[0] /= values_per_element;
        cuts.push(Cut {
            name: weight.to_string(),
            dims: part,
            runs,
        });
        if let Some(scale) = scale_grid(get, weight, format, placed, &matrix)? {
            let cut = scale.cut(dim, &at, matrix[dim]);
            cuts.push(cut.map_err(|what| refuse(&scale.name, what))?);
        }
    }
    Ok(PartPlan::Cuts(cuts))
}

/// A weight's block scales as a grid: its name, ggml dims `[columns, rows]` of scales, bytes a
/// scale, and the values and rows one covers.
struct Grid {
    name: String,
    dims: [u64; 2],
    size: u64,
    block: [u64; 2],
}

impl Grid {
    /// The grid's part for values `at` along dim `dim` of its weight of `extent` values there.
    fn cut(&self, dim: usize, at: &Range<u64>, extent: u64) -> Result<Cut, String> {
        let unit = self.block[dim];
        let span = if self.dims[dim] == 1 {
            0..1
        } else if at.start.is_multiple_of(unit) && (at.end.is_multiple_of(unit) || at.end == extent)
        {
            at.start / unit..at.end.div_ceil(unit)
        } else {
            return Err(format!(
                "values {at:?} along dim {dim} split its {unit}-value scale blocks"
            ));
        };
        let runs = gguf::tensor_runs(1, self.size, &self.dims, dim, span.clone())
            .ok_or_else(|| format!("scales {span:?} along dim {dim} pass its grid"))?;
        let mut dims = self.dims.to_vec();
        dims[dim] = span.end - span.start;
        Ok(Cut {
            name: self.name.clone(),
            dims,
            runs,
        })
    }
}

/// The block scale grid of the weight placed as `placed` of ggml dims `matrix` (`[k, rows]`):
/// NVFP4's one F8_E4M3 a 16 values (a compressed scale's decoded grid), an F8_E4M3 format's by
/// [`Format::fp8_scale_block`]; `None` for an unquantized format.
fn scale_grid<'a>(
    get: &impl Fn(&str) -> Result<Raw<'a>, safetensors::Error>,
    weight: &str,
    format: Format,
    placed: &Placed,
    matrix: &[u64],
) -> Result<Option<Grid>, Error> {
    let two_d = || {
        let &[k, rows] = matrix else {
            return Err(Error::Format {
                name: weight.to_string(),
                format,
                what: format!("{matrix:?} is not a 2-D quantized weight"),
            });
        };
        Ok(placed.companions.first().map(|first| (first, [k, rows])))
    };
    let refuse = |name: &str, what: String| Error::Format {
        name: name.to_string(),
        format,
        what,
    };
    let grid = |name: String, [k, rows]: [u64; 2], size: usize, [a, b]: [usize; 2]| Grid {
        name,
        dims: [k.div_ceil(b as u64), rows.div_ceil(a as u64)],
        size: size as u64,
        block: [b as u64, a as u64],
    };
    let g = match format {
        Format::Nvfp4Csf | Format::Nvfp4Csf32 => {
            let Some((first, dims)) = two_d()? else {
                return Ok(None);
            };
            let (stem, _) = first
                .rsplit_once('.')
                .ok_or_else(|| refuse(first, "is not a part of a compressed block scale".into()))?;
            return Ok(Some(grid(stem.to_string(), dims, 1, [1, 16])));
        }
        Format::Nvfp4 | Format::Nvfp4Ct => {
            let Some((first, dims)) = two_d()? else {
                return Ok(None);
            };
            grid(first.clone(), dims, 1, [1, 16])
        }
        Format::Mxfp4 => {
            let Some((first, dims)) = two_d()? else {
                return Ok(None);
            };
            grid(first.clone(), dims, 1, [1, 32])
        }
        Format::Mxfp8 | Format::Fp8Block { .. } | Format::Fp8Channel | Format::Fp8Tensor => {
            let Some((first, [k, rows])) = two_d()? else {
                return Ok(None);
            };
            let s = get(first)?;
            let block = format
                .fp8_scale_block(rows as usize, k as usize, s.shape)
                .ok_or_else(|| {
                    refuse(
                        first,
                        format!("{:?} is not its weight's scale grid", s.shape),
                    )
                })?;
            grid(first.clone(), [k, rows], s.dtype.size(), block)
        }
        _ => return Ok(None),
    };
    let s = get(&g.name)?;
    if gguf::tensor_bytes(1, g.size, &g.dims) != Some(s.bytes.len() as u64) {
        return Err(refuse(
            &g.name,
            format!("{} bytes do not hold the grid {:?}", s.bytes.len(), g.dims),
        ));
    }
    Ok(Some(g))
}

/// A tensor this reader made: decoded from a compressed form or cut from a stored one.
struct Stored {
    dtype: Dtype,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

impl Stored {
    fn raw(&self) -> Raw<'_> {
        Raw {
            dtype: self.dtype,
            shape: &self.shape,
            bytes: &self.bytes,
        }
    }
}

/// Decoded block scales by name, and each weight placed as plain NVFP4 reading them.
type Decoded<'s> = (HashMap<String, Stored>, Vec<(&'s str, Placed)>);

/// Each compressed block scale of the NVFP4 `sources` decoded by `encoding` to the bytes a plain
/// checkpoint stores, by the scale's name, and each weight placed as plain NVFP4 reading those
/// bytes and the tensor scale its own place names.
fn decode_scales<'s, 'a>(
    get: &impl Fn(&str) -> Result<Raw<'a>, safetensors::Error>,
    sources: &[(&'s str, &Placed)],
    encoding: csf::Encoding,
) -> Result<Decoded<'s>, Error> {
    let mut decoded = HashMap::new();
    let mut places = Vec::with_capacity(sources.len());
    for &(weight, placed) in sources {
        let refuse = |what: String| Error::Format {
            name: weight.to_string(),
            format: placed.format,
            what,
        };
        let (scale, tensor_scale) = compressed_scales_of(weight, placed)?;
        let w = get(weight)?;
        let &[rows, half] = w.shape else {
            return Err(refuse(format!("{:?} is not [rows, k/2]", w.shape)));
        };
        if !half.is_multiple_of(8) {
            return Err(refuse(format!("k/2 = {half} is not whole 16-value groups")));
        }
        let bytes = csf::weight_scale(get, scale, encoding, rows, half / 8)?;
        decoded.insert(
            scale.to_string(),
            Stored {
                dtype: Dtype::F8E4M3,
                shape: vec![rows, half / 8],
                bytes,
            },
        );
        places.push((
            weight,
            Placed {
                format: placed.format.decoded(),
                companions: vec![scale.to_string(), tensor_scale.to_string()],
            },
        ));
    }
    Ok((decoded, places))
}

/// The stem a compressed block scale's parts are named under and the tensor scale `placed` lists
/// for `weight`: its first companion's name less the part, and its last companion.
fn compressed_scales_of<'p>(weight: &str, placed: &'p Placed) -> Result<(&'p str, &'p str), Error> {
    match (
        placed.companions.first().and_then(|c| c.rsplit_once('.')),
        placed.companions.as_slice(),
    ) {
        (Some((stem, _)), [_, .., tensor]) => Ok((stem, tensor.as_str())),
        _ => Err(Error::Format {
            name: weight.to_string(),
            format: placed.format,
            what: format!(
                "its place names {:?}, not a compressed block scale and a tensor scale",
                placed.companions
            ),
        }),
    }
}

/// A tensor its type writes one source at a time, into one allocation reserved at its length on
/// the first push: an NVFP4 or MXFP4 linear or stack, an F8_E4M3 weight or stack in the block
/// type its format is held in (an MXFP8 row table one weight) or as its exact values, and a stack
/// of unquantized experts read as F32 or BF16. Each source is read
/// only for its own push, an expert's decoded scales with it, so a reader may hold the sources of
/// the next pushes alone ([`Stack::scratch`]); a stack of several sources is `[k, rows, n_expert]`.
pub struct Stack {
    writer: Writer,
    out: Normal,
    experts: usize,
    /// The first source pushed, which every later one matches in shape.
    first: Option<String>,
    pushed: usize,
}

/// The format's append of one source to a [`Stack`].
#[derive(Clone, Copy)]
enum Writer {
    Nvfp4,
    /// MXFP4's blocks ([`mxfp4_append`]).
    Mxfp4,
    /// The FP8 block type ([`fp8_append`]).
    Fp8(GgmlType),
    /// The values as [`Plain`] writes them ([`plain_values`]).
    Plain(Plain),
    /// An MXFP8 weight's values as BF16 ([`exact_append`]).
    Exact,
}

impl Stack {
    /// The stack of `experts` sources of `format` that `role` reads, when its type writes them
    /// one at a time; `None` for a tensor [`normalize`] makes otherwise or refuses.
    #[must_use]
    pub fn of(format: Format, role: Use, experts: usize) -> Option<Stack> {
        let type_id = type_of(format, role)?;
        let writer = match (format, role) {
            (
                Format::Nvfp4 | Format::Nvfp4Ct | Format::Nvfp4Csf | Format::Nvfp4Csf32,
                Use::Matrix(_),
            ) => Writer::Nvfp4,
            (Format::Mxfp4, Use::Matrix(_)) => Writer::Mxfp4,
            (
                Format::Mxfp8 | Format::Fp8Block { .. } | Format::Fp8Channel | Format::Fp8Tensor,
                Use::Matrix(_),
            ) if experts == 1 || type_id == GgmlType::FP8_B128.as_u32() => {
                Writer::Fp8(GgmlType::from_u32(type_id))
            }
            (Format::Mxfp8, Use::Rows) if experts == 1 => Writer::Fp8(GgmlType::MXFP8),
            (Format::Bf16 | Format::F32, Use::Matrix(plain @ (Plain::Bf16 | Plain::F32)))
                if experts > 1 =>
            {
                Writer::Plain(plain)
            }
            (Format::Bf16, Use::Exact) if experts > 1 => Writer::Plain(Plain::Bf16),
            (Format::Mxfp8, Use::Exact) => Writer::Exact,
            _ => return None,
        };
        Some(Stack::new(writer, type_id, experts))
    }

    fn new(writer: Writer, type_id: u32, experts: usize) -> Stack {
        Stack {
            writer,
            out: Normal {
                type_id,
                ..Normal::default()
            },
            experts,
            first: None,
            pushed: 0,
        }
    }

    /// Append one source, of the first's shape.
    ///
    /// # Errors
    ///
    /// A source past the stack's count, one of another shape than the first, and every refusal
    /// of its format's append, by name.
    pub fn push<'a>(
        &mut self,
        get: impl Fn(&str) -> Result<Raw<'a>, safetensors::Error>,
        source: (&str, &Placed),
    ) -> Result<(), Error> {
        let left = self
            .experts
            .checked_sub(self.pushed)
            .filter(|&n| n > 0)
            .ok_or_else(|| Error::Shape {
                name: source.0.into(),
                what: "more experts than the stack holds".into(),
            })?;
        let [rows, k] = match self.writer {
            Writer::Nvfp4 => append(&get, source, &mut self.out, left)?,
            Writer::Mxfp4 => mxfp4_append(&get, source, &mut self.out.bytes, left)?,
            Writer::Fp8(ty) => fp8_append(&get, source, ty, &mut self.out.bytes, left)?,
            Writer::Plain(plain) => plain_append(&get, source, plain, &mut self.out.bytes, left)?,
            Writer::Exact => exact_append(&get, source, &mut self.out.bytes, left)?,
        };
        let dims = vec![k as u64, rows as u64];
        match &self.first {
            None => {
                self.first = Some(source.0.to_string());
                self.out.dims = dims;
            }
            Some(first) if self.out.dims != dims => {
                return Err(Error::Format {
                    name: source.0.to_string(),
                    format: source.1.format,
                    what: format!(
                        "dims {dims:?}; the stack's first expert {first} has {:?}",
                        self.out.dims
                    ),
                });
            }
            Some(_) => {}
        }
        self.pushed += 1;
        Ok(())
    }

    /// The most bytes one push of `source` holds beside its stored inputs and the stack's
    /// output, from the headers `get` gives: a compressed NVFP4 scale decoded and its companion
    /// words widened, an FP8 weight's block scales widened to the type's, and the blocks an exact
    /// decode reads its values from.
    ///
    /// # Errors
    ///
    /// A tensor `get` lacks, and bytes past u64, by name.
    pub fn scratch<'a>(
        &self,
        get: impl Fn(&str) -> Result<Raw<'a>, safetensors::Error>,
        (weight, placed): (&str, &Placed),
    ) -> Result<u64, Error> {
        let over = || Error::Shape {
            name: weight.into(),
            what: "scratch bytes pass u64".into(),
        };
        let mut words = 0u64;
        for n in &placed.companions {
            let raw = get(n)?;
            let (len, size) = (raw.bytes.len() as u64, raw.dtype.size() as u64);
            let widened = match self.writer {
                Writer::Nvfp4 if size > 1 => (len / size).checked_mul(4).ok_or_else(over)?,
                // The scales as f32 values and as their bytes, both held while the second is made.
                Writer::Fp8(_) | Writer::Exact => {
                    (len / size.max(1)).checked_mul(8).ok_or_else(over)?
                }
                _ => 0,
            };
            words = words.checked_add(widened).ok_or_else(over)?;
        }
        match (self.writer, placed.format) {
            (Writer::Nvfp4, Format::Nvfp4Csf | Format::Nvfp4Csf32) => {
                let decoded = get(weight)?.bytes.len().div_ceil(8) as u64;
                words.checked_add(decoded).ok_or_else(over)
            }
            (Writer::Nvfp4 | Writer::Mxfp4, _) => Ok(0),
            // The weight's MXFP8 blocks, 33 bytes for 32 values.
            (Writer::Exact, _) => (get(weight)?.bytes.len() as u64 / 32)
                .checked_mul(33)
                .and_then(|n| n.checked_add(words))
                .ok_or_else(over),
            _ => Ok(words),
        }
    }

    /// The stack, refusing a missing expert; a single source remains a matrix.
    ///
    /// # Errors
    ///
    /// A stack of no source, and one short of its count.
    pub fn finish(mut self) -> Result<Normal, Error> {
        if self.experts == 0 {
            return Err(Error::Shape {
                name: "routed stack".into(),
                what: "no expert".into(),
            });
        }
        if self.pushed != self.experts {
            return Err(Error::Shape {
                name: "routed stack".into(),
                what: format!("{} experts, expected {}", self.pushed, self.experts),
            });
        }
        if self.experts > 1 {
            self.out.dims.push(self.experts as u64);
        }
        Ok(self.out)
    }
}

/// The names of the scales a plain NVFP4 weight's place lists, in the order its format reads them.
struct Scales<'p> {
    block: &'p str,
    tensor: &'p str,
    /// compressed-tensors' `input_global_scale`, when the place lists one.
    input: Option<&'p str>,
}

/// The scales `placed` lists for `weight`: a block scale and a tensor scale, and for
/// [`Format::Nvfp4Ct`] an input scale after them.
fn scales_of<'p>(weight: &str, placed: &'p Placed) -> Result<Scales<'p>, Error> {
    match placed.companions.as_slice() {
        [block, tensor] => Ok(Scales {
            block,
            tensor,
            input: None,
        }),
        [block, tensor, input] if placed.format == Format::Nvfp4Ct => Ok(Scales {
            block,
            tensor,
            input: Some(input),
        }),
        names => Err(Error::Shape {
            name: weight.to_string(),
            what: format!("its place names {names:?}, not a block scale and a tensor scale"),
        }),
    }
}

/// The multiplier GGUF keeps beside an NVFP4 weight, from the tensor scale `stored` under `name`:
/// ModelOpt's `weight_scale_2` as it is, compressed-tensors' `weight_global_scale`, a divisor, as
/// its reciprocal, refused unless positive with a finite reciprocal.
fn multiplier(format: Format, weight: &str, name: &str, stored: f32) -> Result<f32, Error> {
    if format != Format::Nvfp4Ct {
        return Ok(stored);
    }
    let scale = 1.0 / stored;
    if stored > 0.0 && scale.is_finite() {
        return Ok(scale);
    }
    Err(Error::Format {
        name: weight.to_string(),
        format,
        what: format!(
            "weight_global_scale {name} is {stored}, not a positive divisor with a finite reciprocal"
        ),
    })
}

/// The `input_global_scale` `name` of the compressed-tensors NVFP4 `weight`: one F32, finite and
/// positive, or refused by name. The value is not used.
fn input_scale<'a>(
    get: &impl Fn(&str) -> Result<Raw<'a>, safetensors::Error>,
    weight: &str,
    format: Format,
    name: &str,
) -> Result<f32, Error> {
    let t = get(name)?;
    let refuse = |what: String| Error::Format {
        name: weight.to_string(),
        format,
        what,
    };
    let (Dtype::F32, &[a, b, c, d]) = (t.dtype, t.bytes) else {
        return Err(refuse(format!(
            "input scale {name} is {} {:?}, not one F32",
            t.dtype.name(),
            t.shape
        )));
    };
    let scale = f32::from_le_bytes([a, b, c, d]);
    if !(scale.is_finite() && scale > 0.0) {
        return Err(refuse(format!(
            "input scale {name} is {scale}, not a finite positive F32"
        )));
    }
    Ok(scale)
}

/// The checked input scale of the compressed-tensors NVFP4 `weight` placed as `placed`, or `None`
/// when its place lists none (ModelOpt's NVFP4 keeps its `input_scale` out of the place).
///
/// # Errors
///
/// A place that does not list the weight's scales, a tensor `get` refuses or lacks, and an input
/// scale that is not one finite positive F32, each by name.
pub fn input_global_scale<'a>(
    get: &impl Fn(&str) -> Result<Raw<'a>, safetensors::Error>,
    weight: &str,
    placed: &Placed,
) -> Result<Option<f32>, Error> {
    scales_of(weight, placed)?
        .input
        .map(|name| input_scale(get, weight, placed.format, name))
        .transpose()
}

/// The tensor scale (the multiplier of [`multiplier`]) and block-scale name of plain NVFP4 rows.
/// Checks the code and scale planes' shapes and byte counts without copying either, and a
/// compressed-tensors weight's input scale.
pub fn nvfp4_rows_scale<'a, 'p>(
    get: &impl Fn(&str) -> Result<Raw<'a>, safetensors::Error>,
    weight: &str,
    placed: &'p Placed,
) -> Result<(f32, &'p str), Error> {
    if !matches!(placed.format, Format::Nvfp4 | Format::Nvfp4Ct) {
        return Err(Error::Format {
            name: weight.to_string(),
            format: placed.format,
            what: "not plain NVFP4 code and scale rows".into(),
        });
    }
    let Scales {
        block: sname,
        tensor: tname,
        input,
    } = scales_of(weight, placed)?;
    let (rows, half) = rows_codes(get, weight)?;
    let s = get(sname)?;
    if s.dtype != Dtype::F8E4M3 || s.shape != [rows, half / 8] || s.bytes.len() != rows * half / 8 {
        return Err(Error::Shape {
            name: sname.to_string(),
            what: format!(
                "{} {:?}; the groups are F8_E4M3 [{rows}, {}]",
                s.dtype.name(),
                s.shape,
                half / 8
            ),
        });
    }
    let scale = rows_tensor_scale(get, placed.format, weight, tname)?;
    if let Some(input) = input {
        input_scale(get, weight, placed.format, input)?;
    }
    Ok((scale, sname))
}

/// The block-scale name of MXFP8 rows ([`GgmlType::MXFP8`] read as a row table): checks that
/// `weight` is F8_E4M3 `[rows, k]` of whole 32-value blocks and its scale E8M0 `[rows, k/32]`,
/// shapes and byte counts only, copying neither.
pub fn mxfp8_rows_scale<'a, 'p>(
    get: &impl Fn(&str) -> Result<Raw<'a>, safetensors::Error>,
    weight: &str,
    placed: &'p Placed,
) -> Result<&'p str, Error> {
    let refuse = |what: String| Error::Format {
        name: weight.to_string(),
        format: placed.format,
        what,
    };
    if placed.format != Format::Mxfp8 {
        return Err(refuse("not MXFP8 value and scale rows".into()));
    }
    let Some(sname) = placed.companions.first() else {
        return Err(refuse("its place names no scale".into()));
    };
    let (w, s) = (get(weight)?, get(sname)?);
    let (rows, k) = match *w.shape {
        [rows, k]
            if w.dtype == Dtype::F8E4M3
                && k > 0
                && k.is_multiple_of(32)
                && Some(w.bytes.len()) == rows.checked_mul(k) =>
        {
            (rows, k)
        }
        _ => {
            return Err(refuse(format!(
                "{} {:?}, not F8_E4M3 rows of whole 32-value blocks",
                w.dtype.name(),
                w.shape
            )));
        }
    };
    if !matches!(s.dtype, Dtype::U8 | Dtype::F8E8M0)
        || s.shape != [rows, k / 32]
        || s.bytes.len() != rows * k / 32
    {
        return Err(Error::Shape {
            name: sname.clone(),
            what: format!(
                "{} {:?}; the blocks are E8M0 [{rows}, {}]",
                s.dtype.name(),
                s.shape,
                k / 32
            ),
        });
    }
    Ok(sname)
}

/// The block-scale name of MXFP4 rows ([`GgmlType::MXFP4_ROWS`], OCP's planes as the folder stores
/// them): checks that `weight` is U8 or I8 E2M1 pairs `[rows, k/2]` of whole 32-value blocks and
/// its scale, the one its place names, U8 or F8_E8M0 `[rows, k/32]`, shapes and byte counts only,
/// copying neither. The format has no tensor scale. A scale byte 0xFF (E8M0's NaN, which
/// `mxfp4_append` refuses in the made form) is not looked for here: that reads every scale byte
/// of the folder at load. The card's staging refuses it by name where the bytes are in hand
/// (`bloomery_gpu::host::swap::Transform::apply_with`); the host's planes dot reads it as 2^127
/// (`qdot::dot_mxfp4_planes_row`).
pub fn mxfp4_rows_scale<'a, 'p>(
    get: &impl Fn(&str) -> Result<Raw<'a>, safetensors::Error>,
    weight: &str,
    placed: &'p Placed,
) -> Result<&'p str, Error> {
    let refuse = |what: String| Error::Format {
        name: weight.to_string(),
        format: placed.format,
        what,
    };
    if placed.format != Format::Mxfp4 {
        return Err(refuse("not MXFP4 code and scale rows".into()));
    }
    let Some(sname) = placed.companions.first() else {
        return Err(refuse("its place names no scale".into()));
    };
    let (w, s) = (get(weight)?, get(sname)?);
    let (rows, half) = match *w.shape {
        [rows, half]
            if matches!(w.dtype, Dtype::U8 | Dtype::I8)
                && rows > 0
                && half > 0
                && half.is_multiple_of(16)
                && Some(w.bytes.len()) == rows.checked_mul(half) =>
        {
            (rows, half)
        }
        _ => {
            return Err(refuse(format!(
                "{} {:?} ({} bytes), not E2M1 pairs of whole 32-value blocks",
                w.dtype.name(),
                w.shape,
                w.bytes.len()
            )));
        }
    };
    let blocks = half / 16;
    if !matches!(s.dtype, Dtype::U8 | Dtype::F8E8M0)
        || s.shape != [rows, blocks]
        || Some(s.bytes.len()) != rows.checked_mul(blocks)
    {
        return Err(Error::Shape {
            name: sname.clone(),
            what: format!(
                "{} {:?}; the blocks are E8M0 [{rows}, {blocks}]",
                s.dtype.name(),
                s.shape
            ),
        });
    }
    Ok(sname)
}

/// An MLX expert stack's stored geometry and per-expert multipliers ([`mlx_expert_planes`]).
pub struct MlxExperts<'p> {
    /// The name of the `.scales` plane, U8 `[experts, rows, groups]` beside the weight.
    pub block: &'p str,
    /// One multiplier an expert: what the header's `.scale` holds for it. NVFP4's is its
    /// `global_scale[e]` over the two formats' maxima (mlx quantizes each expert against its own
    /// global scale, and dequantizes by it over the same product); MXFP8's type reads no tensor
    /// scale, so its stack holds none (empty: a header refuses a scale given to a type that reads
    /// none, `gguf::Place::check`).
    pub scales: Vec<f32>,
    /// The stack's experts, rows and values a row (`words × 8` for nvfp4, `× 4` for mxfp8).
    pub experts: usize,
    pub rows: usize,
    pub k: usize,
}

/// The block-scale plane and per-expert multipliers of an MLX expert stack (`nvfp4` or `mxfp8`,
/// [`Format::MlxNvfp4`] and [`Format::MlxMxfp8`]) whose weight `weight` is placed as `placed`:
/// the weight U32 `[experts, rows, words]` — a word 8 E2M1 values for nvfp4, 4 F8_E4M3 bytes for
/// mxfp8 — its `.scales` U8 `[experts, rows, groups]` (a UE4M3 byte a 16 values for nvfp4, an
/// E8M0 a 32 for mxfp8) and nvfp4's `.global_scale` F32 `[experts]`. Shapes and byte counts
/// alone, copying no plane and decoding no value.
///
/// # Errors
///
/// Another format, a place that names no scale plane (and no global scale for nvfp4), a weight
/// of another dtype or rank, planes of other shapes or byte counts, and a global scale that is
/// not `experts` finite positive F32 values, each by name.
pub fn mlx_expert_planes<'a, 'p>(
    get: &impl Fn(&str) -> Result<Raw<'a>, safetensors::Error>,
    weight: &str,
    placed: &'p Placed,
) -> Result<MlxExperts<'p>, Error> {
    let refuse = |what: String| Error::Format {
        name: weight.to_string(),
        format: placed.format,
        what,
    };
    // E2M1's and E4M3's largest finite values, the product mlx's `nvfp4` global scale divides by.
    const FORMATS_MAX: f32 = 6.0 * 448.0;
    let (group, words_values) = match placed.format {
        Format::MlxNvfp4 => (16usize, 8usize),
        Format::MlxMxfp8 => (32, 4),
        _ => return Err(refuse("not an MLX nvfp4 or mxfp8 expert stack".into())),
    };
    let w = get(weight)?;
    let &[experts, rows, words] = w.shape else {
        return Err(refuse(format!(
            "{} {:?}, not the [experts, rows, words] of an expert stack",
            w.dtype.name(),
            w.shape
        )));
    };
    if w.dtype != Dtype::U32
        || words == 0
        || words % (group / words_values) != 0
        || w.bytes.len() != experts * rows * words * 4
    {
        return Err(refuse(format!(
            "{} {:?}, not U32 [experts, rows, words] of words whole {group}-value groups",
            w.dtype.name(),
            w.shape
        )));
    }
    let k = words * words_values;
    let groups = k / group;
    let scales = get(placed
        .companions
        .first()
        .ok_or_else(|| refuse("its place names no scales plane".into()))?)?;
    if scales.dtype != Dtype::U8
        || scales.shape != [experts, rows, groups]
        || scales.bytes.len() != experts * rows * groups
    {
        return Err(Error::Shape {
            name: placed.companions[0].clone(),
            what: format!(
                "{} {:?}; the groups are U8 [{experts}, {rows}, {groups}]",
                scales.dtype.name(),
                scales.shape
            ),
        });
    }
    let out = match placed.format {
        Format::MlxNvfp4 => {
            let global = get(placed.companions.get(1).ok_or_else(|| {
                refuse("its place names no global scale, and nvfp4 keeps one an expert".into())
            })?)?;
            if global.dtype != Dtype::F32 || global.shape != [experts] {
                return Err(Error::Shape {
                    name: placed.companions[1].clone(),
                    what: format!(
                        "{} {:?}; the global scale is F32 [{experts}]",
                        global.dtype.name(),
                        global.shape
                    ),
                });
            }
            global
                .bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| {
                    let g = f32::from_le_bytes(*b);
                    if !g.is_finite() || g <= 0.0 {
                        return Err(Error::Shape {
                            name: placed.companions[1].clone(),
                            what: format!("holds {g}, not a finite positive global scale"),
                        });
                    }
                    Ok(g / FORMATS_MAX)
                })
                .collect::<Result<Vec<_>, _>>()?
        }
        Format::MlxMxfp8 => Vec::new(),
        _ => unreachable!("the match above refused every other format"),
    };
    Ok(MlxExperts {
        block: placed.companions[0].as_str(),
        scales: out,
        experts,
        rows,
        k,
    })
}

/// The stored geometry and per-expert multipliers of an `inkling2` expert stack
/// ([`expert_planes`]).
pub struct StackPlanes<'p> {
    /// The name of the block-scale plane beside the weight.
    pub block: &'p str,
    /// One multiplier an expert: what the header's `.scale` holds for it. NVFP4's is the expert's
    /// `amax` over the tensor's outer denominator, MXFP8's is 1, its type reading no scale.
    pub scales: Vec<f32>,
    /// The stack's experts, rows and values a row.
    pub experts: usize,
    pub rows: usize,
    pub k: usize,
}

/// The block-scale plane and per-expert multipliers of the expert stack `weight`, placed as
/// `placed` ([`Format::Nvfp4Amax`] or [`Format::Mxfp8Stacked`]): NVFP4's weight is U8
/// `[experts, rows, k/2]` (two E2M1 values a byte, whole 64-value blocks a row), its plane a UE4M3
/// byte a 16 values (F8_E4M3 `[experts, rows, k/16]`), then `amax` (F32 `[experts]`) and the outer
/// denominator (one F32); MXFP8's is F8_E4M3 `[experts, rows, k]` (whole 32-value blocks) with an
/// E8M0 byte a row's 32 values (`[experts, rows, k/32]`: the stored grid is one row by 32 values
/// whatever the config's `weight_block_shape` spells). Shapes and byte counts alone, decoding no
/// value but the multipliers.
///
/// # Errors
///
/// Another format, a place that names too few or too many planes, a weight or plane of another
/// dtype, rank, shape or byte count, and an `amax` or denominator that is not finite and
/// positive, each by name.
pub fn expert_planes<'a, 'p>(
    get: &impl Fn(&str) -> Result<Raw<'a>, safetensors::Error>,
    weight: &str,
    placed: &'p Placed,
) -> Result<StackPlanes<'p>, Error> {
    let refuse = |what: String| Error::Format {
        name: weight.to_string(),
        format: placed.format,
        what,
    };
    let (dtype, group, per, want) = match placed.format {
        Format::Nvfp4Amax => (Dtype::U8, 16usize, 2usize, 3usize),
        Format::Mxfp8Stacked => (Dtype::F8E4M3, 32, 1, 1),
        _ => return Err(refuse("not an NVFP4 or MXFP8 expert stack".into())),
    };
    if placed.companions.len() != want {
        return Err(refuse(format!(
            "its place names {:?}, not the {want} planes of its format",
            placed.companions
        )));
    }
    let unfilled = |name: &str, what| Error::Shape {
        name: name.to_string(),
        what,
    };
    let w = stored(get, weight, dtype, unfilled)?;
    let &[experts, rows, width] = w.shape else {
        return Err(refuse(format!(
            "{} {:?}, not the [experts, rows, values] of an expert stack",
            w.dtype.name(),
            w.shape
        )));
    };
    let k = width * per;
    let block = if placed.format == Format::Nvfp4Amax {
        64
    } else {
        group
    };
    if experts == 0 || rows == 0 || width == 0 || !k.is_multiple_of(block) {
        return Err(refuse(format!(
            "{} {:?}, not experts of rows of whole {block}-value blocks",
            w.dtype.name(),
            w.shape
        )));
    }
    let block_plane = placed.companions[0].as_str();
    let s = get(block_plane)?;
    let want_dtypes: &[Dtype] = if placed.format == Format::Nvfp4Amax {
        &[Dtype::F8E4M3]
    } else {
        &[Dtype::U8, Dtype::F8E8M0]
    };
    if !want_dtypes.contains(&s.dtype)
        || s.shape != [experts, rows, k / group]
        || Some(s.bytes.len()) != (experts * rows * (k / group)).checked_mul(s.dtype.size())
    {
        return Err(Error::Shape {
            name: block_plane.to_string(),
            what: format!(
                "{} {:?} ({} bytes); the block scales are [{experts}, {rows}, {}] of one byte a {group} values",
                s.dtype.name(),
                s.shape,
                s.bytes.len(),
                k / group
            ),
        });
    }
    let scales = if placed.format == Format::Nvfp4Amax {
        let (amax_name, den_name) = (&placed.companions[1], &placed.companions[2]);
        let one = |name: &str, shape: &[usize]| -> Result<Vec<f32>, Error> {
            let t = stored(get, name, Dtype::F32, unfilled)?;
            if t.shape != shape {
                return Err(Error::Shape {
                    name: name.to_string(),
                    what: format!("shape {:?}, not {shape:?}", t.shape),
                });
            }
            let values: Vec<f32> = t
                .bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            match values.iter().find(|v| !(v.is_finite() && **v > 0.0)) {
                Some(v) => Err(Error::Shape {
                    name: name.to_string(),
                    what: format!("holds {v}, not a finite positive value"),
                }),
                None => Ok(values),
            }
        };
        let amax = one(amax_name, &[experts])?;
        let den = one(den_name, &[1])?[0];
        amax.iter().map(|a| a / den).collect()
    } else {
        vec![1.0; experts]
    };
    Ok(StackPlanes {
        block: block_plane,
        scales,
        experts,
        rows,
        k,
    })
}

/// The expert stack `weight` ([`expert_planes`]) in the GGUF type `type_id`, each expert read as
/// the matrix of its own a split-per-expert checkpoint stores: NVFP4's codes and block scales with
/// the tensor scale `amax / denominator` ([`append_plain`]), MXFP8's values and scales as the
/// type holds them (`fp8_append`), the experts one after another, `[k, rows, experts]`.
fn stacked_experts<'a>(
    get: &impl Fn(&str) -> Result<Raw<'a>, safetensors::Error>,
    (weight, placed): (&str, &Placed),
    type_id: u32,
) -> Result<Normal, Error> {
    let planes = expert_planes(get, weight, placed)?;
    let nvfp4 = placed.format == Format::Nvfp4Amax;
    let writer = if nvfp4 {
        Writer::Nvfp4
    } else {
        Writer::Fp8(GgmlType::MXFP8)
    };
    let (w, s) = (get(weight)?, get(planes.block)?);
    let (rows, k) = (planes.rows, planes.k);
    let (w_per, s_per) = if nvfp4 {
        (rows * k / 2, rows * k / 16)
    } else {
        (rows * k, rows * k / 32)
    };
    let (w_shape, s_shape) = if nvfp4 {
        ([rows, k / 2], [rows, k / 16])
    } else {
        ([rows, k], [rows, k / 32])
    };
    let expert_format = if nvfp4 { Format::Nvfp4 } else { Format::Mxfp8 };
    let mut stack = Stack::new(writer, type_id, planes.experts);
    for (e, multiplier) in planes.scales.iter().enumerate() {
        let (wn, sn, tn) = (
            format!("{weight}[{e}]"),
            format!("{}[{e}]", planes.block),
            format!("{weight}[{e}].scale"),
        );
        let tensor = multiplier.to_le_bytes();
        let view = |name: &str| -> Result<Raw<'_>, safetensors::Error> {
            if name == wn {
                Ok(Raw {
                    dtype: w.dtype,
                    shape: &w_shape,
                    bytes: &w.bytes[e * w_per..][..w_per],
                })
            } else if name == sn {
                Ok(Raw {
                    dtype: s.dtype,
                    shape: &s_shape,
                    bytes: &s.bytes[e * s_per..][..s_per],
                })
            } else if name == tn {
                Ok(Raw {
                    dtype: Dtype::F32,
                    shape: &[1],
                    bytes: &tensor,
                })
            } else {
                get(name)
            }
        };
        let companions = if nvfp4 {
            vec![sn.clone(), tn.clone()]
        } else {
            vec![sn.clone()]
        };
        let expert = Placed {
            format: expert_format,
            companions,
        };
        stack.push(view, (&wn, &expert))?;
    }
    stack.finish()
}

/// A block scale a checkpoint stores compressed ([`csf`]), as [`nvfp4_compressed_rows_scale`]
/// found it: [`CompressedScale::decode`] reads back the plain bytes.
#[derive(Debug)]
pub struct CompressedScale {
    stem: String,
    encoding: csf::Encoding,
    rows: usize,
    groups: usize,
}

impl CompressedScale {
    /// The plain block scale's bytes: one F8_E4M3 a 16-value group.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.rows as u64 * self.groups as u64
    }

    /// The plain block scale, `rows · k/16` bytes row-major, as a plain checkpoint stores it.
    ///
    /// # Errors
    ///
    /// A part `get` refuses or lacks, and every rule of the decoder ([`csf`]), by name.
    pub fn decode<'a>(
        &self,
        get: impl Fn(&str) -> Result<Raw<'a>, safetensors::Error>,
    ) -> Result<Vec<u8>, Error> {
        Ok(csf::weight_scale(
            get,
            &self.stem,
            self.encoding,
            self.rows,
            self.groups,
        )?)
    }
}

/// The tensor scale of NVFP4 rows whose place stores the block scale compressed (`csf` or
/// `csf_32x2_v1`), and that block scale: [`nvfp4_rows_scale`] of the plain rows its decoded scale
/// makes. Checks the code plane alike and reads no compressed part.
///
/// # Errors
///
/// Another format, a place that does not list a compressed block scale and a tensor scale, and
/// [`nvfp4_rows_scale`]'s refusals of the code plane and the tensor scale, each by name.
pub fn nvfp4_compressed_rows_scale<'a>(
    get: &impl Fn(&str) -> Result<Raw<'a>, safetensors::Error>,
    weight: &str,
    placed: &Placed,
) -> Result<(f32, CompressedScale), Error> {
    let encoding = csf::Encoding::of(placed.format).ok_or_else(|| Error::Format {
        name: weight.to_string(),
        format: placed.format,
        what: "not NVFP4 rows with a compressed block scale".into(),
    })?;
    let (stem, tensor) = compressed_scales_of(weight, placed)?;
    let (rows, half) = rows_codes(get, weight)?;
    let scale = rows_tensor_scale(get, placed.format, weight, tensor)?;
    Ok((
        scale,
        CompressedScale {
            stem: stem.to_string(),
            encoding,
            rows,
            groups: half / 8,
        },
    ))
}

/// The `[rows, k/2]` of the U8 code plane `weight` of NVFP4 rows, checked as whole 16-value groups
/// whose bytes, codes and scales, stay within `usize`.
fn rows_codes<'a>(
    get: &impl Fn(&str) -> Result<Raw<'a>, safetensors::Error>,
    weight: &str,
) -> Result<(usize, usize), Error> {
    let shape = |name: String, what: String| Error::Shape { name, what };
    let wname = weight.to_string();
    let w = get(&wname)?;
    let &[rows, half] = w.shape else {
        return Err(shape(
            wname,
            format!("shape {:?}, not [rows, k/2]", w.shape),
        ));
    };
    if w.dtype != Dtype::U8 || rows == 0 || half == 0 || !half.is_multiple_of(8) {
        return Err(shape(
            wname,
            format!(
                "{} {:?}, not U8 rows of whole 16-value groups",
                w.dtype.name(),
                w.shape
            ),
        ));
    }
    if (half as u64).checked_mul(2).is_none() {
        return Err(shape(wname.clone(), "row size overflow".into()));
    }
    let size = rows
        .checked_mul(half)
        .ok_or_else(|| shape(wname.clone(), "weight size overflow".into()))?;
    if (size / 8).checked_mul(9).is_none() {
        return Err(shape(wname.clone(), "row bytes size overflow".into()));
    }
    if w.bytes.len() != size {
        return Err(shape(wname, format!("{} bytes, not {size}", w.bytes.len())));
    }
    Ok((rows, half))
}

/// The tensor scale `tname` of the NVFP4 weight `weight` in `format`: one finite F32, as the
/// multiplier GGUF keeps ([`multiplier`]).
fn rows_tensor_scale<'a>(
    get: &impl Fn(&str) -> Result<Raw<'a>, safetensors::Error>,
    format: Format,
    weight: &str,
    tname: &str,
) -> Result<f32, Error> {
    let shape = |name: String, what: String| Error::Shape { name, what };
    let t = get(tname)?;
    let scale = match (t.dtype, t.bytes) {
        (Dtype::F32, &[a, b, c, d]) => f32::from_le_bytes([a, b, c, d]),
        _ => {
            return Err(shape(
                tname.to_string(),
                format!("{} {:?}, not one F32", t.dtype.name(), t.shape),
            ));
        }
    };
    if !scale.is_finite() {
        return Err(shape(
            tname.to_string(),
            format!("tensor scale {scale} is not finite"),
        ));
    }
    multiplier(format, weight, tname, scale)
}

/// The NVFP4 weight `source` as [`GgmlType::NVFP4_ROWS`]: each 16-value group
/// its scale byte then its 8 code bytes, at the tensor's scale.
fn nvfp4_rows<'a>(
    get: impl Fn(&str) -> Result<Raw<'a>, safetensors::Error>,
    (weight, placed): (&str, &Placed),
    type_id: u32,
) -> Result<Normal, Error> {
    let (scale, sname) = nvfp4_rows_scale(&get, weight, placed)?;
    let (w, s) = (get(weight)?, get(sname)?);
    let (rows, half) = (w.shape[0], w.shape[1]);
    let k = half as u64 * 2;
    let capacity = w.bytes.len() / 8 * 9;
    let decoder = Nvfp4Rows::new(scale);
    let mut values = [0.0; 16];
    let mut bytes = Vec::with_capacity(capacity);
    for (row, (codes, scales)) in w
        .bytes
        .chunks_exact(half)
        .zip(s.bytes.chunks_exact(half / 8))
        .enumerate()
    {
        for (group, (codes, &byte)) in codes.as_chunks::<8>().0.iter().zip(scales).enumerate() {
            bytes.push(byte);
            bytes.extend_from_slice(codes);
            decoder
                .decode_planes(codes, &[byte], &mut values)
                .map_err(|source| Error::Scale {
                    name: sname.to_string(),
                    row,
                    group,
                    source,
                })?;
        }
    }
    Ok(Normal {
        type_id,
        dims: vec![k, rows as u64],
        bytes,
        scale: vec![scale],
    })
}

/// Appends the F8_E4M3 weight `source` in `ty`, the card type its format is held in
/// ([`Format::card_type`]: MXFP8, else FP8_B128), to `out`, its values unchanged: each row's
/// blocks of the type in order, each the scale of the checkpoint's block it lies in
/// ([`Format::fp8_scale_block`]: a block, a row or the tensor), then its value bytes as stored.
/// FP8_B128 writes the scale as an f32, widened from F32, BF16 or E8M0 (U8 or F8_E8M0); MXFP8 as
/// its E8M0 byte. `out` holds room for the blocks of `left` weights of its shape (it and the ones
/// after it) once it returns. A block the type's check refuses ([`check_fp8_b128`],
/// [`check_mxfp8`]: a scale that is not finite, an E4M3 NaN, a product past f32) is refused naming
/// its row. Returns `[rows, k]`.
fn fp8_append<'a>(
    get: &impl Fn(&str) -> Result<Raw<'a>, safetensors::Error>,
    (weight, placed): (&str, &Placed),
    ty: GgmlType,
    out: &mut Vec<u8>,
    left: usize,
) -> Result<[usize; 2], Error> {
    let refuse = |what: String| Error::Format {
        name: weight.to_string(),
        format: placed.format,
        what,
    };
    // The type's values a block, its scale's bytes and its check. Its block divides the width
    // of the checkpoint's: `card_type` picks it so, and a row or tensor scale spans `k`.
    type Check = fn(&[u8]) -> Result<(), QuantError>;
    let (blck, unit, check): (usize, usize, Check) = match ty {
        GgmlType::MXFP8 => (32, 1, check_mxfp8),
        _ => (128, 4, check_fp8_b128),
    };
    // A weight-only place names the scale alone; an input scale after it is left, since the
    // activations stay f32.
    let Some(sname) = placed.companions.first() else {
        return Err(refuse("its place names no scale".into()));
    };
    let (w, s) = (get(weight)?, get(sname)?);
    let &[rows, k] = w.shape else {
        return Err(refuse(format!("shape {:?}, not [rows, k]", w.shape)));
    };
    if w.dtype != Dtype::F8E4M3
        || rows == 0
        || k == 0
        || !k.is_multiple_of(blck)
        || Some(w.bytes.len()) != rows.checked_mul(k)
    {
        return Err(refuse(format!(
            "{} {:?} ({} bytes), not F8_E4M3 rows of whole {blck}-value blocks",
            w.dtype.name(),
            w.shape,
            w.bytes.len()
        )));
    }
    let scales: Vec<u8> = match (unit, s.dtype) {
        (4, Dtype::F32 | Dtype::Bf16) => safetensors::f32_values(sname, &s)?
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        (4, Dtype::U8 | Dtype::F8E8M0) => s
            .bytes
            .iter()
            .flat_map(|&e| (2.0 * e8m0_to_f32_half(e)).to_le_bytes())
            .collect(),
        (1, Dtype::U8 | Dtype::F8E8M0) => s.bytes.to_vec(),
        _ => vec![],
    };
    // The block one scale covers, when the grid's shape, dtype and bytes are the format's.
    let block = placed
        .format
        .fp8_scale_block(rows, k, s.shape)
        .filter(|&[a, b]| {
            let n = rows.div_ceil(a) * k.div_ceil(b);
            unit.checked_mul(n) == Some(scales.len())
                && s.dtype.size().checked_mul(n) == Some(s.bytes.len())
        });
    let Some([a, b]) = block else {
        let what = if unit == 4 {
            "F32, BF16 or E8M0"
        } else {
            "E8M0"
        };
        return Err(refuse(format!(
            "{sname} {} {:?} ({} bytes): not the {} grid of one {what} scale a block, as {ty:?} holds it",
            s.dtype.name(),
            s.shape,
            s.bytes.len(),
            placed.format
        )));
    };
    let c = k.div_ceil(b);
    let more = (rows * (k / blck))
        .checked_mul(blck + unit)
        .and_then(|n| n.checked_mul(left))
        .ok_or_else(|| refuse("block bytes size overflow".into()))?;
    out.try_reserve_exact(more)
        .map_err(|e| refuse(format!("{more} block bytes: {e}")))?;
    os::advise_huge_within(out.spare_capacity_mut());
    for (row, values) in w.bytes.chunks_exact(k).enumerate() {
        let at = out.len();
        for (j, block) in values.chunks_exact(blck).enumerate() {
            let i = (row / a * c + j * blck / b) * unit;
            out.extend_from_slice(&scales[i..i + unit]);
            out.extend_from_slice(block);
        }
        check(&out[at..]).map_err(|e| refuse(format!("row {row}: {e}")))?;
    }
    Ok([rows, k])
}

/// Appends the values of the MXFP8 weight `source` as BF16 to `out`, which holds room for `left`
/// weights of its shape once it returns: [`fp8_append`] reads it as MXFP8's blocks, with every
/// refusal it makes, and each block's values are [`exact_block`]'s. A value BF16 does not hold is
/// refused by its row and block. Returns `[rows, k]`.
fn exact_append<'a>(
    get: &impl Fn(&str) -> Result<Raw<'a>, safetensors::Error>,
    (weight, placed): (&str, &Placed),
    out: &mut Vec<u8>,
    left: usize,
) -> Result<[usize; 2], Error> {
    let refuse = |what: String| Error::Format {
        name: weight.to_string(),
        format: placed.format,
        what,
    };
    let mut blocks = Vec::new();
    let [rows, k] = fp8_append(get, (weight, placed), GgmlType::MXFP8, &mut blocks, 1)?;
    let more = rows
        .checked_mul(k)
        .and_then(|n| n.checked_mul(2))
        .and_then(|n| n.checked_mul(left))
        .ok_or_else(|| refuse("BF16 byte count overflows usize".into()))?;
    out.try_reserve_exact(more)
        .map_err(|e| refuse(format!("{more} BF16 bytes: {e}")))?;
    os::advise_huge_within(out.spare_capacity_mut());
    for (i, block) in blocks.as_chunks::<33>().0.iter().enumerate() {
        let values = exact_block(block)
            .map_err(|e| refuse(format!("row {} block {}: {e}", i / (k / 32), i % (k / 32))))?;
        let mut bytes = [[0u8; 2]; 32];
        for (b, v) in bytes.iter_mut().zip(values) {
            *b = v.to_le_bytes();
        }
        out.extend_from_slice(bytes.as_flattened());
    }
    Ok([rows, k])
}

/// The 32 values of the MXFP8 block `block`, its E8M0 scale byte before its E4M3 ones, as the BF16
/// that is each value. E4M3 has four significant bits and BF16 eight, so the product with a power
/// of two is a BF16 value unless it falls under BF16's smallest step, which is refused.
fn exact_block(block: &[u8; 33]) -> Result<[u16; 32], String> {
    let e = u16::from(block[0]);
    let mut out = [0u16; 32];
    // A normal code's product is a normal BF16 number at these scales: its exponent, biased by 7,
    // and the scale's, biased by 127, add to one biased by 127, and its three mantissa bits are
    // BF16's first. A block that holds a zero or a subnormal code is decoded below.
    if (7..=246).contains(&e) {
        let (up, mut small) = ((e - 7) << 7, false);
        for (o, &b) in out.iter_mut().zip(&block[1..]) {
            let b = u16::from(b);
            *o = ((b & 0x80) << 8) | (((b & 0x7f) << 4) + up);
            small |= b & 0x78 == 0;
        }
        if !small {
            return Ok(out);
        }
    }
    let mut values = [0.0f32; 32];
    dequant_row(GgmlType::MXFP8, block, &mut values).map_err(|e| e.to_string())?;
    for (at, (o, v)) in out.iter_mut().zip(values).enumerate() {
        let bits = v.to_bits();
        if bits & 0xffff != 0 {
            return Err(format!("value {at}, {v:e}, is under BF16's smallest step"));
        }
        *o = (bits >> 16) as u16;
    }
    Ok(out)
}

/// The byte of `x` in E4M3 (`float8_e4m3fn`: no infinity, S.1111.111 is NaN, the largest value
/// 448), rounded to the nearest value with ties to even, as PyTorch's cast rounds. `x` is finite
/// and `|x| <= 448`.
fn e4m3_rne(x: f32) -> u8 {
    let bits = x.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let a = bits & 0x7fff_ffff;
    // Below the smallest normal (2^-6) the values are multiples of 2^-9: the byte is the
    // multiple, and the rounding to 8 of them is the smallest normal's own byte (0x08).
    if a < 0x3c80_0000 {
        return sign | (f32::from_bits(a) * 512.0).round_ties_even() as u8;
    }
    // The 3 mantissa bits kept, the 20 dropped ones rounded to even in the integer; E4M3's
    // exponent bias 7 is f32's 127 less 120, so the byte is the rounded field less 120 << 3.
    let rounded = (a + 0x7_ffff + ((a >> 20) & 1)) >> 20;
    sign | (rounded - (120 << 3)) as u8
}

/// The MXFP8 block of 32 finite values: the E8M0 byte of the smallest power of two that keeps
/// every quotient at or below 448, E4M3's largest value, then the quotients rounded to E4M3,
/// ties to even. A block of zeros, or one whose scale would pass below f32's normals, takes the
/// smallest normal scale.
fn mxfp8_fit(values: &[f32; 32]) -> [u8; 33] {
    let max = values.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    // 448 = 1.75 * 2^8: the quotient by 2^(e - 8) is the value's mantissa times 2^8, so a
    // mantissa above 1.75 takes the next power.
    let bits = max.to_bits();
    let above = u32::from(bits & 0x7f_ffff > 0x60_0000);
    let exp = ((bits >> 23) + above).saturating_sub(8).max(1);
    // Exact: the quotient by a power of two, held by f64 whatever the scale.
    let scale = f64::from(f32::from_bits(exp << 23));
    let mut out = [0u8; 33];
    out[0] = exp as u8;
    for (o, v) in out[1..].iter_mut().zip(values) {
        *o = e4m3_rne((f64::from(*v) / scale) as f32);
    }
    out
}

/// The E2M3 magnitude code, `ee mmm`, nearest `q >= 0`: ties to the even code, past 7.5 its code.
#[inline(always)]
fn e2m3_rne(q: f32) -> u32 {
    let bits = q.to_bits();
    // Below 1 the values are the eighths: adding 1.5 * 2^23 rounds to a whole number, ties to
    // even, and leaves it in the low bits.
    let eighths = (q * 8.0 + 12_582_912.0).to_bits() & 0xff;
    // From 1 the 3 mantissa bits kept, the 20 dropped ones rounded to even in the integer; E2M3's
    // exponent bias 1 is f32's 127 less 126.
    let normal = ((bits + 0x7_ffff + ((bits >> 20) & 1)) >> 20).wrapping_sub(126 << 3);
    if q < 1.0 { eighths } else { normal.min(31) }
}

/// The value of the magnitude code `c`.
#[inline(always)]
fn e2m3_value(c: u32) -> f32 {
    if c < 8 {
        c as f32 * 0.125
    } else {
        f32::from_bits((c + (126 << 3)) << 20)
    }
}

/// The scales a fit tries: the smallest that keeps every value on E2M3's range, then each half
/// the one before, where the largest values saturate and the rest are finer.
const E2M3_SCALES: usize = 3;

/// The 32 finite values of a block as E2M3 codes and the E8M0 byte they are read under as F8_E4M3
/// ([`GgmlType::MXFP6`]): of [`E2M3_SCALES`] powers of two, the one of least squared error, the
/// largest where two lose the same. `None` for a block whose scale passes E8M0's largest.
#[inline(always)]
fn e2m3_block(values: &[f32; 32], codes: &mut [u8; 32]) -> Option<u8> {
    let max = values.iter().fold(0.0f32, |m, v| m.max(v.abs())).to_bits();
    // 7.5 = 1.875 * 2^2: a mantissa above 1.875 takes the next power. The scale is a normal f32,
    // and so is its reciprocal.
    let above = i32::from(max & 0x7f_ffff > 0x70_0000);
    let first = (max >> 23) as i32 - 127 + above - 2;
    let mut best = (f64::INFINITY, 0);
    for i in 0..E2M3_SCALES as i32 {
        let exp = (first - i).max(-126);
        let up = f32::from_bits(((127 - exp) as u32) << 23);
        let mut picked = [0u8; 32];
        let mut err = [0.0f64; 4];
        for (v, p) in values
            .as_chunks::<4>()
            .0
            .iter()
            .zip(picked.as_chunks_mut::<4>().0)
        {
            for j in 0..4 {
                let q = v[j].abs() * up;
                let c = e2m3_rne(q);
                let off = q - e2m3_value(c);
                p[j] = ((v[j].to_bits() >> 24) & 0x80 | c) as u8;
                err[j] += f64::from(off * off);
            }
        }
        // In the first scale's units.
        let err = (err[0] + err[1] + err[2] + err[3])
            * f64::from_bits(((1023 - 2 * (first - exp)) as u64) << 52);
        if err < best.0 {
            best = (err, exp);
            *codes = picked;
        }
    }
    // A code is the F8_E4M3 byte of its value times 2^-6.
    u8::try_from(best.1 + 127 + 6).ok().filter(|b| *b < 255)
}

/// The 512 values of `group` as the [`GgmlType::MXFP6`] record `out`; the block no scale holds is the
/// error.
fn mxfp6_fit(group: &[f32; 512], out: &mut [u8]) -> Result<(), usize> {
    let (heads, planes) = out.split_at_mut(16);
    let mut codes = [0u8; 512];
    let blocks = group.as_chunks::<32>().0.iter();
    for (b, (v, c)) in blocks.zip(codes.as_chunks_mut::<32>().0).enumerate() {
        heads[b] = e2m3_block(v, c).ok_or(b)?;
    }
    let words = codes.as_chunks::<4>().0;
    let words = mxfp6_pack(&std::array::from_fn(|i| u32::from_le_bytes(words[i])))
        .expect("an E2M3 code leaves the two bits under its sign clear");
    for (o, w) in planes.as_chunks_mut::<4>().0.iter_mut().zip(words) {
        *o = w.to_le_bytes();
    }
    Ok(())
}

/// Values a thread of [`fit_groups`] is worth starting for, and the most threads of one tensor.
const FIT_PART: usize = 4 << 20;
const FIT_THREADS: usize = 16;
/// Values [`fit_groups`] widens at a time: whole groups of either format, inside a core's cache.
const FIT_STEP: usize = 1 << 15;
/// The most host bytes a fit of a plain matrix widens at once: a step a thread, never the matrix.
pub const FIT_SCRATCH: usize = FIT_THREADS * FIT_STEP * 4;

/// The threads a fit of `raw` runs over: one [`FIT_PART`] values, within [`FIT_THREADS`] and the cpus
/// the caller may run on, which its threads inherit.
fn fit_parts(raw: &Raw<'_>) -> usize {
    let cpus = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    (raw.bytes.len() / raw.dtype.size() / FIT_PART).clamp(1, cpus.min(FIT_THREADS))
}

/// The stored values of `raw`, `N` at a time, each group fitted by `fit` into its record of `unit`
/// bytes: the records in order, over `parts` threads that each take a run of whole groups. The inner
/// error is the first group `fit` refuses, whatever the threads. A last group `raw` does not fill is not
/// written: the caller refuses such a shape.
fn fit_groups<const N: usize>(
    name: &str,
    raw: &Raw<'_>,
    (unit, parts): (usize, usize),
    fit: impl Fn(&[f32; N], &mut [u8]) -> Result<(), usize> + Sync,
) -> Result<Result<Vec<u8>, usize>, Error> {
    const { assert!(FIT_STEP.is_multiple_of(N)) };
    let size = raw.dtype.size();
    let groups = raw.bytes.len() / size / N;
    let mut out = vec![0u8; groups * unit];
    let run = |at: usize, out: &mut [u8]| -> Result<Result<(), usize>, Error> {
        for (s, out) in out.chunks_mut(FIT_STEP / N * unit).enumerate() {
            let first = at + s * (FIT_STEP / N);
            let shape = [out.len() / unit * N];
            let values = safetensors::f32_values(
                name,
                &Raw {
                    shape: &shape,
                    bytes: &raw.bytes[first * N * size..][..shape[0] * size],
                    ..*raw
                },
            )?;
            let records = out.chunks_exact_mut(unit);
            for (i, (v, o)) in values.as_chunks::<N>().0.iter().zip(records).enumerate() {
                if fit(v, o).is_err() {
                    return Ok(Err(first + i));
                }
            }
        }
        Ok(Ok(()))
    };
    let each = groups.div_ceil(parts.max(1)).max(1);
    let ran: Vec<_> = std::thread::scope(|scope| {
        let mut runs = out.chunks_mut(each * unit).enumerate();
        // The first run is the caller's own.
        let own = runs.next();
        let rest: Vec<_> = runs
            .map(|(i, out)| scope.spawn(move || run(i * each, out)))
            .collect();
        let own = own.map(|(_, out)| run(0, out));
        let rest = rest.into_iter().map(|t| {
            t.join()
                .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
        });
        own.into_iter().chain(rest).collect()
    });
    for ran in ran {
        if let Err(at) = ran? {
            return Ok(Err(at));
        }
    }
    Ok(Ok(out))
}

/// A pow2-scaled matrix as its place reads it: the BF16 weight `[rows, k]` and its F32
/// `qscale_weight` `[rows, k/32]`.
struct Scaled<'a> {
    weight: Raw<'a>,
    scale: Raw<'a>,
    rows: usize,
    k: usize,
}

/// The part of a [`Scaled`] a read makes: rows, and 32-value blocks of each row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ScaledCut {
    rows: Range<usize>,
    blocks: Range<usize>,
}

fn scaled_read<'a>(
    get: &impl Fn(&str) -> Result<Raw<'a>, safetensors::Error>,
    (weight, placed): (&str, &Placed),
) -> Result<Scaled<'a>, Error> {
    let refuse = |what: String| Error::Format {
        name: weight.to_string(),
        format: placed.format,
        what,
    };
    if placed.format != Format::Bf16 {
        return Err(refuse("is not BF16, which a pow2-scaled matrix is".into()));
    }
    let Some(sname) = placed.companions.first() else {
        return Err(refuse("its place names no qscale_weight".into()));
    };
    let (w, s) = (get(weight)?, get(sname)?);
    let &[rows, k] = w.shape else {
        return Err(refuse(format!("shape {:?}, not [rows, k]", w.shape)));
    };
    if w.dtype != Dtype::Bf16
        || rows == 0
        || k == 0
        || !k.is_multiple_of(32)
        || Some(w.bytes.len()) != rows.checked_mul(k).and_then(|n| n.checked_mul(2))
    {
        return Err(refuse(format!(
            "{} {:?} ({} bytes), not BF16 rows of whole 32-value blocks",
            w.dtype.name(),
            w.shape,
            w.bytes.len()
        )));
    }
    let blocks = k / 32;
    if s.dtype != Dtype::F32
        || s.shape != [rows, blocks]
        || Some(s.bytes.len()) != rows.checked_mul(blocks).and_then(|n| n.checked_mul(4))
    {
        return Err(refuse(format!(
            "{sname} {} {:?} ({} bytes): not one F32 scale a 32 values of [{rows}, {k}]",
            s.dtype.name(),
            s.shape,
            s.bytes.len()
        )));
    }
    Ok(Scaled {
        weight: w,
        scale: s,
        rows,
        k,
    })
}

/// The cut `at` (values along dim `dim` of `dims`, the matrix's ggml `[k, rows]`) of a pow2-scaled
/// matrix: whole rows, or whole 32-value blocks of every row. Checked against the stored shapes
/// alone.
///
/// # Errors
///
/// A weight or scale of another shape, dtype or size than [`mxfp8_scaled`] reads, dims other than
/// `[k, rows]`, a dim other than the two, a range off the matrix, and values that cut a block,
/// each by name.
pub(crate) fn scaled_cut<'a>(
    get: &impl Fn(&str) -> Result<Raw<'a>, safetensors::Error>,
    source: (&str, &Placed),
    dims: &[u64],
    (dim, at): (usize, Range<u64>),
) -> Result<ScaledCut, Error> {
    let m = scaled_read(get, source)?;
    let refuse = |what: String| Error::Format {
        name: source.0.to_string(),
        format: source.1.format,
        what,
    };
    if dims != [m.k as u64, m.rows as u64] {
        return Err(refuse(format!(
            "{dims:?} are not [k, rows] of the stored [{}, {}]",
            m.rows, m.k
        )));
    }
    let blocks = m.k / 32;
    let (start, end) = (at.start as usize, at.end as usize);
    let held = if dim == 0 { m.k } else { m.rows };
    if dim > 1 || at.start >= at.end || end > held {
        return Err(refuse(format!(
            "values {at:?} along dim {dim} of {dims:?}: not a range inside the matrix"
        )));
    }
    if dim == 0 {
        if !start.is_multiple_of(32) || !end.is_multiple_of(32) {
            return Err(refuse(format!(
                "values {at:?} along dim 0 cut a 32-value scale block"
            )));
        }
        return Ok(ScaledCut {
            rows: 0..m.rows,
            blocks: start / 32..end / 32,
        });
    }
    Ok(ScaledCut {
        rows: start..end,
        blocks: 0..blocks,
    })
}

/// The BF16 weight of `source` (the place's one companion its F32 `qscale_weight`) as
/// [`GgmlType::MXFP8`] blocks, whole or the `cut` of it: for each 32 values of a row, the
/// block's scale byte (E8M0, the exponent of its power-of-two scale) then the 32 values divided
/// by the scale and rounded to E4M3, ties to even — the conversion the checkpoint's own loader
/// makes (`quantize_weight_to_mxfp8` and `mxfp8_scale_exponents` of Mistral's vLLM fork). The
/// division by a power of two is exact, so the rounding is the only step that moves a value, and
/// it moves most of them: a BF16 master value lies on the E4M3 grid about once in sixteen.
///
/// # Errors
///
/// Shapes and dtypes [`scaled_read`] refuses; a scale that is not a positive normal power of two
/// (its E8M0 byte would be wrong), a non-finite weight, and a quotient above 448 (which the
/// loader would saturate: the scales are chosen so that none is), each naming the row and block.
pub(crate) fn mxfp8_scaled<'a>(
    get: &impl Fn(&str) -> Result<Raw<'a>, safetensors::Error>,
    source: (&str, &Placed),
    cut: Option<ScaledCut>,
) -> Result<Normal, Error> {
    let m = scaled_read(get, source)?;
    let blocks = m.k / 32;
    let cut = cut.unwrap_or(ScaledCut {
        rows: 0..m.rows,
        blocks: 0..blocks,
    });
    let refuse = |row: usize, block: usize, what: String| Error::Format {
        name: source.0.to_string(),
        format: source.1.format,
        what: format!("row {row} block {block}: {what}"),
    };
    let n_blocks = cut.rows.len() * cut.blocks.len();
    let mut out = Vec::new();
    out.try_reserve_exact(n_blocks * 33)
        .map_err(|e| Error::Format {
            name: source.0.to_string(),
            format: source.1.format,
            what: format!("{} block bytes: {e}", n_blocks * 33),
        })?;
    let scales = m.scale.bytes.as_chunks::<4>().0;
    let values = m.weight.bytes.as_chunks::<2>().0;
    for row in cut.rows.clone() {
        for block in cut.blocks.clone() {
            let scale = f32::from_le_bytes(scales[row * blocks + block]);
            let sbits = scale.to_bits();
            let exp = (sbits >> 23) & 0xff;
            if sbits & 0x807f_ffff != 0 || !(1..=254).contains(&exp) {
                return Err(refuse(
                    row,
                    block,
                    format!("scale {scale} is not a positive normal power of two"),
                ));
            }
            out.push(exp as u8);
            // Exact: 1 over a power of two in E8M0's range is a power of two f32 holds.
            let inverse = 1.0 / scale;
            let at = row * m.k + block * 32;
            for (i, v) in values[at..at + 32].iter().enumerate() {
                let w = f32::from_bits(u32::from(u16::from_le_bytes(*v)) << 16);
                let q = w * inverse;
                if !q.is_finite() || q.abs() > 448.0 {
                    return Err(refuse(
                        row,
                        block,
                        format!(
                            "value {i} is {w}, {q} under its scale {scale}: E4M3 holds up to 448"
                        ),
                    ));
                }
                out.push(e4m3_rne(q));
            }
        }
    }
    Ok(Normal {
        type_id: GgmlType::MXFP8.as_u32(),
        dims: vec![(cut.blocks.len() * 32) as u64, cut.rows.len() as u64],
        bytes: out,
        scale: vec![],
    })
}

/// Appends the MXFP4 (OCP) weight `weight`, U8 or I8 `[rows, k/2]` (value `2i` the low nibble of
/// byte `i`, value `2i + 1` its high nibble) beside the E8M0 scale its place names, U8 or F8_E8M0
/// `[rows, k/32]`, to `out` as GGUF's MXFP4 blocks ([`dequant_row`]: the scale byte as stored,
/// then 16 code bytes, value `j` the low nibble of byte `j` and value `j + 16` its high nibble):
/// every code and scale kept, only the nibbles moved. `out` holds room for the blocks of `left`
/// weights of its shape once it returns. A scale byte that is E8M0's NaN (0xFF), and a block
/// whose values pass f32 at its scale, are refused naming the row and block. Returns `[rows, k]`.
fn mxfp4_append<'a>(
    get: &impl Fn(&str) -> Result<Raw<'a>, safetensors::Error>,
    (weight, placed): (&str, &Placed),
    out: &mut Vec<u8>,
    left: usize,
) -> Result<[usize; 2], Error> {
    let refuse = |what: String| Error::Format {
        name: weight.to_string(),
        format: placed.format,
        what,
    };
    let Some(sname) = placed.companions.first() else {
        return Err(refuse("its place names no scale".into()));
    };
    let (w, s) = (get(weight)?, get(sname)?);
    let &[rows, half] = w.shape else {
        return Err(refuse(format!("shape {:?}, not [rows, k/2]", w.shape)));
    };
    let k = half * 2;
    if !matches!(w.dtype, Dtype::U8 | Dtype::I8)
        || rows == 0
        || k == 0
        || !k.is_multiple_of(32)
        || Some(w.bytes.len()) != rows.checked_mul(half)
    {
        return Err(refuse(format!(
            "{} {:?} ({} bytes), not E2M1 pairs of whole 32-value blocks",
            w.dtype.name(),
            w.shape,
            w.bytes.len()
        )));
    }
    let blocks = k / 32;
    if !matches!(s.dtype, Dtype::U8 | Dtype::F8E8M0)
        || s.shape != [rows, blocks]
        || s.bytes.len() != rows * blocks
    {
        return Err(refuse(format!(
            "{sname} {} {:?} ({} bytes): not one E8M0 scale a 32 values of [{rows}, {k}]",
            s.dtype.name(),
            s.shape,
            s.bytes.len()
        )));
    }
    let more = (rows * blocks)
        .checked_mul(17)
        .and_then(|n| n.checked_mul(left))
        .ok_or_else(|| refuse("block bytes size overflow".into()))?;
    out.try_reserve_exact(more)
        .map_err(|e| refuse(format!("{more} block bytes: {e}")))?;
    os::advise_huge_within(out.spare_capacity_mut());
    let nibble = |codes: &[u8], n: usize| (codes[n / 2] >> (4 * (n % 2))) & 0x0f;
    for (row, (codes, scales)) in w
        .bytes
        .chunks_exact(half)
        .zip(s.bytes.chunks_exact(blocks))
        .enumerate()
    {
        for (block, (codes, &e)) in codes.as_chunks::<16>().0.iter().zip(scales).enumerate() {
            let d = e8m0_to_f32_half(e);
            if e == 0xFF
                || (!(d * 12.0).is_finite()
                    && codes
                        .iter()
                        .flat_map(|&b| fp4_pair(b))
                        .any(|v| !(d * f32::from(v)).is_finite()))
            {
                return Err(refuse(format!(
                    "row {row} block {block}: scale byte {e:#04x} is no finite scale of its values"
                )));
            }
            out.push(e);
            out.extend((0..16).map(|j| nibble(codes, j) | nibble(codes, j + 16) << 4));
        }
    }
    Ok([rows, k])
}

/// The geometry of a stack of expert planes ([`Format::Mxfp4Stacked`]): its experts, the rows an
/// expert's matrix holds and its `k` values.
struct Planes {
    experts: usize,
    rows: usize,
    k: usize,
}

/// The bare 3-D weight `source` places and the scale plane its place names, held to the form: U8
/// or I8 E2M1 pairs `[experts, rows, k/2]` of whole 32-value blocks, and a U8 or F8_E8M0 scale
/// plane `[experts, rows, k/32]` whose bytes fill it. Each refusal names the tensor it is about.
fn stacked_planes<'a>(
    get: &impl Fn(&str) -> Result<Raw<'a>, safetensors::Error>,
    (weight, placed): (&str, &Placed),
) -> Result<(Raw<'a>, Raw<'a>, Planes), Error> {
    let refuse = |name: &str, what: String| Error::Format {
        name: name.to_string(),
        format: placed.format,
        what,
    };
    let [scale] = placed.companions.as_slice() else {
        return Err(refuse(weight, "its place names no scale plane".into()));
    };
    let (w, s) = (get(weight)?, get(scale)?);
    let &[experts, rows, half] = w.shape else {
        return Err(refuse(
            weight,
            format!("shape {:?}, not [experts, rows, k/2]", w.shape),
        ));
    };
    let k = half * 2;
    if !matches!(w.dtype, Dtype::U8 | Dtype::I8)
        || experts == 0
        || rows == 0
        || !k.is_multiple_of(32)
        || Some(w.bytes.len()) != experts.checked_mul(rows).and_then(|n| n.checked_mul(half))
    {
        return Err(refuse(
            weight,
            format!(
                "{} {:?} ({} bytes), not E2M1 pairs of experts, each [rows, k/2] of whole 32-value blocks",
                w.dtype.name(),
                w.shape,
                w.bytes.len()
            ),
        ));
    }
    let blocks = k / 32;
    if !matches!(s.dtype, Dtype::U8 | Dtype::F8E8M0)
        || s.shape != [experts, rows, blocks]
        || Some(s.bytes.len())
            != experts
                .checked_mul(rows)
                .and_then(|n| n.checked_mul(blocks))
    {
        return Err(refuse(
            scale,
            format!(
                "{} {:?} ({} bytes): not one E8M0 scale a 32 values of each of {experts} experts' [{rows}, {k}]",
                s.dtype.name(),
                s.shape,
                s.bytes.len()
            ),
        ));
    }
    Ok((w, s, Planes { experts, rows, k }))
}

/// The experts `experts` of a stack of expert planes, as [`Stack`] writes them: each one's
/// `[rows, k/2]` codes and `[rows, k/32]` scales read as a 2-D MXFP4 weight
/// ([`mxfp4_append`] moves its codes and scale bytes, refusing a scale that is no scale), expert
/// after expert into GGUF's MXFP4 blocks, `[k, rows, experts]` with no tensor scale.
///
/// # Errors
///
/// [`stacked_planes`]' refusals, an expert range outside the stack, and every refusal of
/// [`Stack::push`], each by name; a refusal of one expert's plane (a scale byte that is no scale)
/// names the expert beside its row and block.
fn stacked_mxfp4<'a>(
    get: &impl Fn(&str) -> Result<Raw<'a>, safetensors::Error>,
    source: (&str, &Placed),
    role: Use,
    experts: Range<usize>,
) -> Result<Normal, Error> {
    let (weight, placed) = source;
    let (w, s, planes) = stacked_planes(get, source)?;
    if experts.start > experts.end || experts.end > planes.experts {
        return Err(Error::Format {
            name: weight.to_string(),
            format: placed.format,
            what: format!("experts {experts:?} of a stack of {}", planes.experts),
        });
    }
    let (rows, k) = (planes.rows, planes.k);
    let [scale] = placed.companions.as_slice() else {
        return Err(Error::Format {
            name: weight.to_string(),
            format: placed.format,
            what: "its place names no scale plane".into(),
        });
    };
    let (w_shape, s_shape) = ([rows, k / 2], [rows, k / 32]);
    let (codes, scales) = (rows * (k / 2), rows * (k / 32));
    let per_expert = Placed {
        format: Format::Mxfp4,
        companions: vec![scale.clone()],
    };
    let mut stack = Stack::of(Format::Mxfp4, role, experts.len()).ok_or_else(|| Error::Format {
        name: weight.to_string(),
        format: placed.format,
        what: format!("read as {role:?} has no GGUF type here"),
    })?;
    for e in experts {
        let view = |name: &str| {
            Ok::<_, safetensors::Error>(if name == weight {
                Raw {
                    dtype: w.dtype,
                    shape: &w_shape,
                    bytes: &w.bytes[e * codes..][..codes],
                }
            } else {
                Raw {
                    dtype: s.dtype,
                    shape: &s_shape,
                    bytes: &s.bytes[e * scales..][..scales],
                }
            })
        };
        // A refusal of the expert's own plane counts its rows and blocks from the expert's first:
        // name the expert, or expert 200's scale reads as expert 0's.
        stack
            .push(view, (weight, &per_expert))
            .map_err(|err| match err {
                Error::Format { name, format, what } => Error::Format {
                    name,
                    format,
                    what: format!("expert {e}: {what}"),
                },
                other => other,
            })?;
    }
    stack.finish()
}

/// The F8_E4M3 weight `sources` (exactly one: a stack of Q8_0 has no type here) in Q8_0, which
/// [`Use::Q8_0`] asks of an FP8 weight of one scale a block, a row or the tensor. [`fp8_append`]
/// reads it as FP8_B128's blocks, with every refusal it makes, so each value is its E4M3 byte
/// times the f32 scale of the checkpoint's block it lies in ([`dequant_row`]'s one rounding); a
/// row's values then go through ggml's reference Q8_0 rule ([`Q8Block::quantize_ref`]), 32 values
/// a block, one rounding more. A block that rule refuses (a scale past f16's range) is refused
/// naming its row and block.
fn fp8_q8_0<'a>(
    get: impl Fn(&str) -> Result<Raw<'a>, safetensors::Error>,
    sources: &[(&str, &Placed)],
    type_id: u32,
) -> Result<Normal, Error> {
    let &[(weight, placed)] = sources else {
        return Err(Error::Shape {
            name: "an FP8 tensor".into(),
            what: format!("read as Q8_0 takes one source, got {}", sources.len()),
        });
    };
    let refuse = |what: String| Error::Format {
        name: weight.to_string(),
        format: placed.format,
        what,
    };
    let mut blocks = Vec::new();
    let [rows, k] = fp8_append(&get, (weight, placed), GgmlType::FP8_B128, &mut blocks, 1)?;
    // `fp8_append` holds whole 128-value blocks of 132 bytes, so a row is `k / 128` of them and
    // `k` a multiple of 32.
    let row_bytes = k / 128 * 132;
    let capacity = (rows * k / 32)
        .checked_mul(34)
        .ok_or_else(|| refuse("Q8_0 byte count overflows usize".into()))?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve(capacity)
        .map_err(|e| refuse(format!("{capacity} Q8_0 bytes: {e}")))?;
    let mut values = vec![0.0f32; k];
    for (row, src) in blocks.chunks_exact(row_bytes).enumerate() {
        dequant_row(GgmlType::FP8_B128, src, &mut values)
            .map_err(|e| refuse(format!("row {row}: {e}")))?;
        for (i, b) in values.as_chunks::<32>().0.iter().enumerate() {
            let q = Q8Block::quantize_ref(b).ok_or_else(|| {
                refuse(format!(
                    "row {row} Q8_0 block {i} has non-finite values or an unrepresentable scale"
                ))
            })?;
            bytes.extend(q.to_bytes());
        }
    }
    Ok(Normal {
        type_id,
        dims: vec![k as u64, rows as u64],
        bytes,
        scale: vec![],
    })
}

/// The tensor scale of the FP8 row table `name` placed as `placed` ([`Format::Fp8Tensor`] read as
/// [`Use::Rows`], whose bytes [`normalize`] keeps as stored), and its companion's name, from the
/// headers and that one value: a table that is not 2-D F8_E4M3, or a companion that is not one
/// finite F32 or BF16, is refused by name. A reader that maps the table's rows where they are
/// stored checks its parts here without copying them.
pub fn fp8_rows_scale<'a, 'p>(
    get: &impl Fn(&str) -> Result<Raw<'a>, safetensors::Error>,
    name: &str,
    placed: &'p Placed,
) -> Result<(f32, &'p str), Error> {
    let refuse = |what: String| Error::Format {
        name: name.to_string(),
        format: placed.format,
        what,
    };
    let raw = get(name)?;
    if placed.format != Format::Fp8Tensor || raw.dtype != Dtype::F8E4M3 || raw.shape.len() != 2 {
        return Err(refuse(format!(
            "is {} {:?}, not F8_E4M3 rows",
            raw.dtype.name(),
            raw.shape
        )));
    }
    let [scale_name] = placed.companions.as_slice() else {
        return Err(refuse(format!(
            "reads {:?}, not one tensor scale",
            placed.companions
        )));
    };
    let s = get(scale_name)?;
    finite(scale_name, &s)?;
    let scale = match (s.dtype, s.bytes) {
        (Dtype::F32, &[a, b, c, d]) => f32::from_le_bytes([a, b, c, d]),
        (Dtype::Bf16, &[a, b]) => f32::from_bits(u32::from(u16::from_le_bytes([a, b])) << 16),
        _ => {
            return Err(refuse(format!(
                "scale {scale_name} is {} {:?}, not one F32 or BF16",
                s.dtype.name(),
                s.shape
            )));
        }
    };
    Ok((scale, scale_name))
}

/// A tensor of a format that is neither NVFP4 nor stacked: FP8 rows, or BF16 and F32.
fn plain<'a>(
    get: impl Fn(&str) -> Result<Raw<'a>, safetensors::Error>,
    name: &str,
    placed: &Placed,
    role: Use,
    type_id: u32,
) -> Result<Normal, Error> {
    let refuse = |what: String| Error::Format {
        name: name.to_string(),
        format: placed.format,
        what,
    };
    let raw = get(name)?;
    let dims: Vec<u64> = raw.shape.iter().rev().map(|&d| d as u64).collect();
    if placed.format == Format::Fp8Tensor {
        let (scale, _) = fp8_rows_scale(&get, name, placed)?;
        let decoder = E4m3Rows::new(scale);
        decoder
            .check(raw.bytes)
            .map_err(|e| refuse(e.to_string()))?;
        return Ok(Normal {
            type_id,
            dims,
            bytes: raw.bytes.to_vec(),
            scale: vec![scale],
        });
    }
    finite(name, &raw)?;
    let bytes = match role {
        Use::Matrix(plain @ (Plain::Bf16 | Plain::F32)) => {
            let mut bytes = Vec::new();
            plain_values(name, &raw, plain, &mut bytes, 1)?;
            bytes
        }
        Use::Exact => {
            let mut bytes = Vec::new();
            plain_values(name, &raw, Plain::Bf16, &mut bytes, 1)?;
            bytes
        }
        Use::Matrix(Plain::Mxfp8) => {
            if !raw.shape.last().is_some_and(|k| k.is_multiple_of(32)) {
                return Err(refuse(format!(
                    "shape {:?}: a row is not whole 32-value MXFP8 blocks",
                    raw.shape
                )));
            }
            let fit = |b: &[f32; 32], out: &mut [u8]| {
                out.copy_from_slice(&mxfp8_fit(b));
                Ok(())
            };
            fit_groups(name, &raw, (33, fit_parts(&raw)), fit)?
                .map_err(|at| refuse(format!("group {at} of 32 values does not fit")))?
        }
        Use::Matrix(Plain::Mxfp6) => {
            if !raw.shape.last().is_some_and(|k| k.is_multiple_of(512)) {
                return Err(refuse(format!(
                    "shape {:?}: a row is not whole 512-value MXFP6 groups",
                    raw.shape
                )));
            }
            fit_groups(name, &raw, (MXFP6_BYTES, fit_parts(&raw)), mxfp6_fit)?.map_err(|at| {
                refuse(format!(
                    "group {at} of 512 values has a block past the largest MXFP6 scale"
                ))
            })?
        }
        _ => {
            if !raw.shape.last().is_some_and(|k| k.is_multiple_of(32)) {
                return Err(refuse(format!(
                    "shape {:?}: a row is not whole 32-value Q8_0 blocks",
                    raw.shape
                )));
            }
            let values = safetensors::f32_values(name, &raw)?;
            let capacity = (values.len() / 32)
                .checked_mul(34)
                .ok_or_else(|| refuse("Q8_0 byte count overflows usize".into()))?;
            let mut bytes = Vec::with_capacity(capacity);
            for (i, b) in values.as_chunks::<32>().0.iter().enumerate() {
                let q = Q8Block::quantize_ref(b).ok_or_else(|| {
                    refuse(format!(
                        "Q8_0 block {i} has non-finite values or an unrepresentable scale"
                    ))
                })?;
                bytes.extend(q.to_bytes());
            }
            bytes
        }
    };
    Ok(Normal {
        type_id,
        dims,
        bytes,
        scale: vec![],
    })
}

/// Appends the values of the stored tensor `raw` named `name` as `plain` writes them to `out`:
/// BF16 as stored, F32 as stored or widened exactly from BF16 or F16. `out` holds room for `left`
/// tensors of their length (it and the ones after it) once it returns. Bytes that do not fill the
/// shape, and a dtype `plain` is not written from, are refused by name; finiteness is the
/// caller's to check.
fn plain_values(
    name: &str,
    raw: &Raw<'_>,
    plain: Plain,
    out: &mut Vec<u8>,
    left: usize,
) -> Result<(), Error> {
    let refuse = |what: String| Error::Shape {
        name: name.to_string(),
        what,
    };
    let size = raw.dtype.size();
    let filled = raw.shape.iter().try_fold(size, |n, &d| n.checked_mul(d));
    if filled != Some(raw.bytes.len()) {
        return Err(refuse(format!(
            "shape {:?} does not match {} {} bytes",
            raw.shape,
            raw.bytes.len(),
            raw.dtype.name()
        )));
    }
    let widen = match (plain, raw.dtype) {
        (Plain::Bf16, Dtype::Bf16) | (Plain::F32, Dtype::F32) => 1,
        (Plain::F32, Dtype::Bf16 | Dtype::F16) => 2,
        _ => {
            return Err(safetensors::Error::Dtype {
                name: name.into(),
                dtype: raw.dtype.name().into(),
            }
            .into());
        }
    };
    let more = raw
        .bytes
        .len()
        .checked_mul(widen)
        .and_then(|n| n.checked_mul(left))
        .ok_or_else(|| refuse("plain byte count overflows usize".into()))?;
    out.try_reserve_exact(more)
        .map_err(|e| refuse(format!("cannot reserve {more} bytes: {e}")))?;
    let halves = raw.bytes.as_chunks::<2>().0;
    match raw.dtype {
        Dtype::Bf16 if widen == 2 => {
            for b in halves {
                out.extend_from_slice(&[0, 0, b[0], b[1]]);
            }
        }
        Dtype::F16 => {
            for b in halves {
                out.extend(gguf::quant::half_to_f32(u16::from_le_bytes(*b)).to_le_bytes());
            }
        }
        _ => out.extend_from_slice(raw.bytes),
    }
    Ok(())
}

/// Appends the unquantized expert `source`, a matrix, as [`plain_values`] writes it to `out`,
/// which holds room for `left` experts of its shape once it returns; returns its `[rows, k]`.
fn plain_append<'a>(
    get: &impl Fn(&str) -> Result<Raw<'a>, safetensors::Error>,
    (name, placed): (&str, &Placed),
    plain: Plain,
    out: &mut Vec<u8>,
    left: usize,
) -> Result<[usize; 2], Error> {
    let raw = get(name)?;
    // A vector is a matrix of one row, so a norm `[k]` stacks with a projection `[1, k]`.
    let (rows, k) = match *raw.shape {
        [rows, k] => (rows, k),
        [k] => (1, k),
        _ => {
            return Err(Error::Format {
                name: name.to_string(),
                format: placed.format,
                what: format!("shape {:?}, not [rows, k] or [k]", raw.shape),
            });
        }
    };
    finite(name, &raw)?;
    plain_values(name, &raw, plain, out, left)?;
    Ok([rows, k])
}

/// Reads the weight of `source` and the two scales its place names, and appends its blocks and
/// tensor scale to `out`, which holds room for the blocks of `left` experts of its shape (it and
/// the ones after it) once it returns: a stack's blocks are allocated once, at their length.
/// Returns `[rows, k]`.
fn append<'a>(
    get: &impl Fn(&str) -> Result<Raw<'a>, safetensors::Error>,
    (weight, placed): (&str, &Placed),
    out: &mut Normal,
    left: usize,
) -> Result<[usize; 2], Error> {
    if let Some(encoding) = csf::Encoding::of(placed.format) {
        let (decoded, places) = decode_scales(get, &[(weight, placed)], encoding)?;
        let read = |n: &str| match decoded.get(n) {
            Some(t) => Ok(t.raw()),
            None => get(n),
        };
        return append_plain(&read, (places[0].0, &places[0].1), out, left);
    }
    append_plain(get, (weight, placed), out, left)
}

/// Append one expert whose block scales are already decoded.
fn append_plain<'a>(
    get: &impl Fn(&str) -> Result<Raw<'a>, safetensors::Error>,
    (weight, placed): (&str, &Placed),
    out: &mut Normal,
    left: usize,
) -> Result<[usize; 2], Error> {
    let scales = scales_of(weight, placed)?;
    let typed = |name: &str, want: Dtype| -> Result<(String, Raw<'a>), Error> {
        let unfilled = |name: &str, what| Error::Shape {
            name: name.to_string(),
            what,
        };
        Ok((name.to_string(), stored(get, name, want, unfilled)?))
    };
    let shape = |name: &str, what: String| Error::Shape {
        name: name.to_string(),
        what,
    };
    let (wname, w) = typed(weight, Dtype::U8)?;
    let &[rows, half] = w.shape else {
        return Err(shape(
            &wname,
            format!("shape {:?}, not [rows, k/2]", w.shape),
        ));
    };
    let k = half
        .checked_mul(2)
        .ok_or_else(|| shape(&wname, format!("k/2 = {half} overflows k")))?;
    if k == 0 || !k.is_multiple_of(64) {
        return Err(shape(
            &wname,
            format!("k = {k}, not a positive multiple of the 64 values of a block"),
        ));
    }
    let (sname, s) = typed(scales.block, Dtype::F8E4M3)?;
    if s.shape != [rows, k / 16] {
        return Err(shape(
            &sname,
            format!(
                "shape {:?}; its weight's 16-value groups are [{rows}, {}]",
                s.shape,
                k / 16
            ),
        ));
    }
    let (tname, t) = typed(scales.tensor, Dtype::F32)?;
    let scale = <[u8; 4]>::try_from(t.bytes)
        .map(f32::from_le_bytes)
        .map_err(|_| shape(&tname, format!("shape {:?}, not one value", t.shape)))?;
    finite(&tname, &t)?;
    let scale = multiplier(placed.format, weight, &tname, scale)?;
    if let Some(input) = scales.input {
        input_scale(get, weight, placed.format, input)?;
    }

    let bytes = rows
        .checked_mul(k / 64)
        .and_then(|n| n.checked_mul(36))
        .and_then(|n| n.checked_mul(left))
        .ok_or_else(|| shape(&wname, "NVFP4 byte count overflows usize".into()))?;
    out.bytes
        .try_reserve_exact(bytes)
        .map_err(|e| shape(&wname, format!("cannot reserve {bytes} NVFP4 bytes: {e}")))?;
    os::advise_huge_within(out.bytes.spare_capacity_mut());
    // Each scale byte's half value, worked out once; a byte that is no scale is refused below.
    let halves: [Option<f32>; 256] = std::array::from_fn(|b| ue4m3_to_f32_half(b as u8).ok());
    for (row, (w, s)) in w
        .bytes
        .chunks_exact(half)
        .zip(s.bytes.chunks_exact(k / 16))
        .enumerate()
    {
        for (block, (w, d)) in w
            .as_chunks::<32>()
            .0
            .iter()
            .zip(s.as_chunks::<4>().0)
            .enumerate()
        {
            for (sub, &byte) in d.iter().enumerate() {
                let half_scale = halves[usize::from(byte)]
                    .map_or_else(|| ue4m3_to_f32_half(byte), Ok)
                    .map_err(|source| Error::Scale {
                        name: sname.clone(),
                        row,
                        group: 4 * block + sub,
                        source,
                    })?;
                if !(half_scale * 12.0 * scale).is_finite()
                    && w[sub * 8..][..8]
                        .iter()
                        .flat_map(|&b| fp4_pair(b))
                        .any(|v| !(half_scale * f32::from(v) * scale).is_finite())
                {
                    return Err(shape(
                        &wname,
                        format!(
                            "row {row} group {} times scale {tname} is not finite",
                            4 * block + sub
                        ),
                    ));
                }
            }
            let mut blocks = [0u8; 36];
            blocks[..4].copy_from_slice(d);
            for (g, o) in w
                .as_chunks::<8>()
                .0
                .iter()
                .zip(blocks[4..].as_chunks_mut::<8>().0)
            {
                *o = nvfp4_group_to_block(g);
            }
            out.bytes.extend_from_slice(&blocks);
        }
    }
    out.scale.push(scale);
    Ok([rows, k])
}

/// The stored tensor `name` of dtype `want` whose bytes fill its shape; bytes that do not are
/// `unfilled`'s refusal of the tensor, with what is wrong.
fn stored<'a>(
    get: &impl Fn(&str) -> Result<Raw<'a>, safetensors::Error>,
    name: &str,
    want: Dtype,
    unfilled: impl FnOnce(&str, String) -> Error,
) -> Result<Raw<'a>, Error> {
    let raw = get(name)?;
    if raw.dtype != want {
        return Err(safetensors::Error::Kind {
            name: name.to_string(),
            have: raw.dtype.name(),
            want: want.name(),
        }
        .into());
    }
    let bytes = raw
        .shape
        .iter()
        .try_fold(want.size(), |n, &d| n.checked_mul(d));
    if bytes != Some(raw.bytes.len()) {
        return Err(unfilled(
            name,
            format!(
                "shape {:?} does not match {} stored bytes",
                raw.shape,
                raw.bytes.len()
            ),
        ));
    }
    Ok(raw)
}

/// An MLX affine weight's stored planes, checked against one another.
struct MlxPlanes<'a> {
    ty: GgmlType,
    /// The U32 words of codes, `[.., k * bits / 32]`.
    codes: Raw<'a>,
    /// The scale of each group (BF16, or F16 as the format says), `[.., k / group]`.
    scales: Raw<'a>,
    /// The bias of each group, of the scale's dtype, `[.., k / group]`.
    biases: Raw<'a>,
    /// The values a row holds.
    k: usize,
    /// The rows of the tensor, its leading dims folded.
    rows: usize,
    groups: usize,
    /// The bytes of code words a group holds.
    group_bytes: usize,
}

/// The planes of the MLX affine weight `weight` and the scales and biases its place names, from
/// their headers alone.
///
/// # Errors
///
/// A format with no block type, a place that does not name a scales and a biases tensor, a
/// weight that is not U32 with a leading dim and a packed row, a row that is not whole groups, and
/// a scales or biases tensor that is not of the format's dtype (BF16, or F16 for
/// [`Format::MlxAffineF16`]) `[.., groups]` over the weight's leading dims, each by name.
fn mlx_planes<'a>(
    get: &impl Fn(&str) -> Result<Raw<'a>, safetensors::Error>,
    weight: &str,
    placed: &Placed,
) -> Result<MlxPlanes<'a>, Error> {
    let format = placed.format;
    let refuse = |name: &str, what: String| Error::Format {
        name: name.to_string(),
        format,
        what,
    };
    let (Some((bits, group, scale_dtype)), Some(ty)) = (format.mlx_affine(), format.card_type())
    else {
        return Err(refuse(
            weight,
            "is not an MLX affine tensor with a block type here".into(),
        ));
    };
    let [scales, biases] = placed.companions.as_slice() else {
        return Err(refuse(
            weight,
            format!(
                "its place names {:?}, not a scales and a biases tensor",
                placed.companions
            ),
        ));
    };
    let codes = stored(get, weight, Dtype::U32, refuse)?;
    let Some((&packed, leading)) = codes.shape.split_last().filter(|(_, l)| !l.is_empty()) else {
        return Err(refuse(
            weight,
            format!("shape {:?} is not rows of packed words", codes.shape),
        ));
    };
    if codes.shape.contains(&0) {
        return Err(refuse(
            weight,
            format!("shape {:?} has a zero dimension", codes.shape),
        ));
    }
    let k = packed
        .checked_mul(32 / bits)
        .filter(|k| k.is_multiple_of(group))
        .ok_or_else(|| {
            refuse(
                weight,
                format!("{packed} words a row are not whole groups of {group} values"),
            )
        })?;
    let rows = leading
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .ok_or_else(|| refuse(weight, "row count overflows usize".into()))?;
    let mut grid = leading.to_vec();
    grid.push(k / group);
    let plane = |name: &String| {
        let raw = stored(get, name, scale_dtype, refuse)?;
        if raw.shape != grid {
            return Err(refuse(
                name,
                format!("shape {:?}; its weight's groups are {grid:?}", raw.shape),
            ));
        }
        Ok(raw)
    };
    Ok(MlxPlanes {
        ty,
        scales: plane(scales)?,
        biases: plane(biases)?,
        k,
        rows,
        groups: k / group,
        group_bytes: group * bits / 8,
        codes,
    })
}

/// The MLX affine weight `source` in GGUF's MLX_A4, MLX_A8, MLX_A4H or MLX_A8H block (the one its
/// format's card type names): each group's code words, then its scale, then its bias, as stored. A weight of more than two dims (a routed stack) keeps its
/// leading dims as ggml's trailing ones, `[k, rows, n_expert]`. Every block written passes
/// [`check_mlx_affine`], and a row whose block does not is refused by name.
///
/// # Errors
///
/// A refusal of `mlx_planes`, a byte count `usize` or the allocator cannot hold, and a group
/// whose scale or bias is no finite BF16 or F16 (as its type stores them) or whose top code leaves
/// f32's range, each by name.
fn mlx_affine<'a>(
    get: impl Fn(&str) -> Result<Raw<'a>, safetensors::Error>,
    (weight, placed): (&str, &Placed),
    type_id: u32,
) -> Result<Normal, Error> {
    let p = mlx_planes(&get, weight, placed)?;
    let refuse = |what: String| Error::Format {
        name: weight.to_string(),
        format: placed.format,
        what,
    };
    let block = p.group_bytes + 4;
    let total = p
        .rows
        .checked_mul(p.groups)
        .and_then(|n| n.checked_mul(block))
        .ok_or_else(|| refuse("block byte count overflows usize".into()))?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve(total)
        .map_err(|e| refuse(format!("cannot reserve {total} block bytes: {e}")))?;
    let rows = p
        .codes
        .bytes
        .chunks_exact(p.groups * p.group_bytes)
        .zip(p.scales.bytes.chunks_exact(2 * p.groups))
        .zip(p.biases.bytes.chunks_exact(2 * p.groups));
    for (row, ((codes, scales), biases)) in rows.enumerate() {
        let at = bytes.len();
        for (codes, (scale, bias)) in codes.chunks_exact(p.group_bytes).zip(
            scales
                .as_chunks::<2>()
                .0
                .iter()
                .zip(biases.as_chunks::<2>().0),
        ) {
            bytes.extend_from_slice(codes);
            bytes.extend_from_slice(scale);
            bytes.extend_from_slice(bias);
        }
        check_mlx_affine(p.ty, &bytes[at..])
            .map_err(|source| refuse(format!("row {row}: {source}")))?;
    }
    let mut dims = vec![p.k as u64];
    dims.extend(p.codes.shape.iter().rev().skip(1).map(|&d| d as u64));
    Ok(Normal {
        type_id,
        dims,
        bytes,
        scale: vec![],
    })
}

#[cfg(test)]
mod tests {
    use gguf::quant::{GgmlType, bf16_bits_to_f32, dequant_row, fp32_to_bf16_bits, half_to_f32};
    use serde_json::Value;
    use sha2::{Digest, Sha256};

    use super::*;
    use safetensors::{Safetensors, write};

    const STEMS: [&str; 2] = [
        "model.language_model.layers.0.mlp.experts.0.gate_proj",
        "model.language_model.layers.0.mlp.experts.1.gate_proj",
    ];

    fn fixture() -> Safetensors {
        Safetensors::parse(include_bytes!("../tests/fixtures/modelopt-nvfp4.safetensors").to_vec())
            .unwrap()
    }

    /// The place the plan gives the triple `stem`: its weight with its own block and tensor
    /// scales.
    fn own(stem: &str) -> (String, Placed) {
        let companions = ["weight_scale", "weight_scale_2"].map(|s| format!("{stem}.{s}"));
        (
            format!("{stem}.weight"),
            Placed {
                format: Format::Nvfp4,
                companions: companions.to_vec(),
            },
        )
    }

    /// The pairs [`normalize`] reads from owned places.
    fn sources(owned: &[(String, Placed)]) -> Vec<(&str, &Placed)> {
        owned.iter().map(|(w, p)| (w.as_str(), p)).collect()
    }

    fn lin<'a>(
        get: impl Fn(&str) -> Result<Raw<'a>, safetensors::Error>,
        stem: &str,
    ) -> Result<Normal, Error> {
        let (w, p) = own(stem);
        nvfp4(get, &[(&w, &p)])
    }

    fn stack<'a>(
        get: impl Fn(&str) -> Result<Raw<'a>, safetensors::Error>,
        stems: &[&str],
    ) -> Result<Normal, Error> {
        let owned: Vec<_> = stems.iter().map(|s| own(s)).collect();
        nvfp4(get, &sources(&owned))
    }

    /// The NVFP4 `sources` through their [`Stack`] alone.
    fn nvfp4<'a>(
        get: impl Fn(&str) -> Result<Raw<'a>, safetensors::Error>,
        sources: &[(&str, &Placed)],
    ) -> Result<Normal, Error> {
        let format = sources.first().map_or(Format::Nvfp4, |s| s.1.format);
        let mut stack = Stack::of(format, Use::Matrix(Plain::F32), sources.len()).unwrap();
        for &source in sources {
            stack.push(&get, source)?;
        }
        stack.finish()
    }

    /// The reference's row digests and tensor scale of `stem`.
    fn reference(stem: &str) -> (Vec<String>, f64) {
        let v: Value =
            serde_json::from_str(include_str!("../tests/fixtures/modelopt-nvfp4-ref.json"))
                .unwrap();
        let t = &v["tensors"][stem];
        let rows = t["rows"].as_array().unwrap();
        (
            rows.iter()
                .map(|r| r.as_str().unwrap().to_string())
                .collect(),
            t["scale"].as_f64().unwrap(),
        )
    }

    /// The sha256 of each row of `blocks` decoded by GGUF's NVFP4 decode and multiplied by
    /// `scale`, its f32 bits little-endian.
    fn decoded(blocks: &[u8], k: usize, scale: f32) -> Vec<String> {
        blocks
            .chunks_exact(k / 64 * 36)
            .map(|row| {
                let mut v = vec![0.0f32; k];
                dequant_row(GgmlType::NVFP4, row, &mut v).unwrap();
                let bits: Vec<u8> = v.iter().flat_map(|x| (x * scale).to_le_bytes()).collect();
                format!("{:x}", Sha256::digest(&bits))
            })
            .collect()
    }

    /// The oracle: every row of the synthetic tensor (every defined scale byte, every code at
    /// every position of a group) and of the real `gate_proj` rows, read here and decoded by
    /// GGUF's NVFP4 decode times the tensor scale, has the f32 bits the ModelOpt rule gives in
    /// `modelopt_nvfp4.py ref`. A nibble order other than the block's, a scale byte at another
    /// group, or a tensor scale from another expert changes a row's digest.
    #[test]
    fn linears_decode_to_the_modelopt_rule() {
        let st = fixture();
        for stem in ["synthetic", STEMS[0], STEMS[1]] {
            let t = lin(|n| st.raw(n), stem).unwrap();
            let (rows, scale) = reference(stem);
            let k = t.dims[0] as usize;
            assert_eq!(t.dims, [k as u64, rows.len() as u64], "{stem}");
            assert_eq!(t.scale, [scale as f32], "{stem}");
            assert_eq!(t.bytes.len(), rows.len() * k / 64 * 36, "{stem}");
            assert_eq!(decoded(&t.bytes, k, t.scale[0]), rows, "{stem}");
        }
    }

    /// A routed stack of two real experts with different tensor scales: the blocks are each
    /// expert's in expert order, `.scale` holds each expert's own scale, and every row decodes
    /// to the reference under its expert's scale. A stack's blocks are allocated at their length.
    ///
    /// FAIL-first: reserving each expert's blocks as it is appended grows three experts' to four.
    #[test]
    fn a_routed_stack_keeps_one_scale_an_expert() {
        let st = fixture();
        let three = stack(|n| st.raw(n), &[STEMS[0], STEMS[1], STEMS[0]]).unwrap();
        assert_eq!(three.bytes.capacity(), three.bytes.len());
        let t = stack(|n| st.raw(n), &STEMS).unwrap();
        assert_eq!(t.dims, [2560, 4, 2]);
        let per = t.bytes.len() / 2;
        for (e, stem) in STEMS.iter().enumerate() {
            let (rows, scale) = reference(stem);
            assert_eq!(t.scale[e], scale as f32, "{stem}");
            assert_eq!(
                decoded(&t.bytes[e * per..(e + 1) * per], 2560, t.scale[e]),
                rows,
                "{stem}"
            );
        }
        assert_ne!(t.scale[0], t.scale[1]);
    }

    /// Each expert reads the tensor scale its place names: one whose module stores none reads
    /// the one its parent module shares, beside one with its own, each in its own slot of the
    /// stack's `.scale`.
    ///
    /// FAIL-first: reading `<stem>.weight_scale_2` by name refuses expert 0 as missing.
    #[test]
    fn a_stack_reads_each_expert_s_planned_tensor_scale() {
        let codes = [0x11u8; 32];
        let scales = [0x38u8; 4];
        let (shared, local) = (2.0f32.to_le_bytes(), 3.0f32.to_le_bytes());
        let st = Safetensors::parse(write(&[
            ("e.0.weight", "U8", &[1, 32][..], &codes[..]),
            ("e.0.weight_scale", "F8_E4M3", &[1, 4], &scales),
            ("e.weight_scale_2", "F32", &[], &shared),
            ("e.1.weight", "U8", &[1, 32], &codes),
            ("e.1.weight_scale", "F8_E4M3", &[1, 4], &scales),
            ("e.1.weight_scale_2", "F32", &[], &local),
        ]))
        .unwrap();
        let config = crate::quant_config::Config::parse(
            &serde_json::json!({}),
            Some(&serde_json::json!({ "quantization": {
                "quant_algo": "MIXED_PRECISION",
                "kv_cache_quant_algo": null,
                "quantized_layers": { "e": { "quant_algo": "NVFP4", "group_size": 16 } },
            }})),
        )
        .unwrap();
        let raws: Vec<_> = st.names().map(|n| (n, st.raw(n).unwrap())).collect();
        let plan = crate::quant_config::plan(
            &config,
            raws.iter().map(|(n, r)| (*n, r.dtype, r.shape)),
            |_| None,
        );
        let experts = ["e.0.weight", "e.1.weight"].map(|n| (n, &plan.placed[n]));
        let got = normalize(|n| st.raw(n), &experts, Use::Matrix(Plain::Q8_0)).unwrap();
        assert_eq!(got.scale, [2.0, 3.0]);
        assert_eq!(got.dims, [64, 1, 2]);
        let alone = normalize(|n| st.raw(n), &experts[..1], Use::Matrix(Plain::Q8_0)).unwrap();
        assert_eq!((alone.dims, alone.scale), (vec![64, 1], vec![2.0]));
    }

    /// The table: NVFP4 matrices and stacks keep their blocks and tensor scales;
    /// BF16 becomes ggml's reference Q8_0 of its values, their f32 widening, or itself; an F8
    /// row table keeps its bytes and reads its one BF16 scale; every pair without a line, a
    /// stack of anything but NVFP4 or FP8 block, an F32 asked for BF16 and a row Q8_0 does not
    /// divide are refused by name.
    #[test]
    fn the_table_writes_each_format_as_its_type() {
        let st = fixture();
        let get = |n: &str| st.raw(n);
        let placed = |format, companions: &[&str]| Placed {
            format,
            companions: companions.iter().map(|c| c.to_string()).collect(),
        };
        let owned = STEMS.map(own);
        let both = sources(&owned);
        let m = Use::Matrix(Plain::Q8_0);
        let one = normalize(get, &both[..1], m).unwrap();
        let first = lin(get, STEMS[0]).unwrap();
        assert_eq!(
            (one.type_id, &one.dims, &one.bytes, &one.scale),
            (40, &first.dims, &first.bytes, &first.scale)
        );
        let two = normalize(get, &both, m).unwrap();
        let exp = stack(get, &STEMS).unwrap();
        assert_eq!(
            (&two.dims, &two.bytes, &two.scale),
            (&exp.dims, &exp.bytes, &exp.scale)
        );
        let bf16_first = placed(Format::Bf16, &[]);
        let e = normalize(get, &[("b.weight", &bf16_first), both[0]], m).unwrap_err();
        assert!(
            e.to_string()
                .contains("NVFP4-ModelOpt in a stack whose first source b.weight is BF16"),
            "{e}"
        );
        let e = normalize(get, &[], m).unwrap_err();
        assert!(e.to_string().contains("has no source"), "{e}");
        let bare = placed(Format::Nvfp4, &[]);
        let e = normalize(get, &[(both[0].0, &bare)], m).unwrap_err();
        assert!(
            e.to_string()
                .contains("its place names [], not a block scale and a tensor scale"),
            "{e}"
        );

        let values: Vec<f32> = (0..64).map(|i| (i as f32 - 20.5) / 7.0).collect();
        let bf16: Vec<u8> = values
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        let wide: Vec<f32> = bf16
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16))
            .collect();
        let f8 = [0x38u8, 0x40, 0x30, 0x00, 0xB8, 0x7E];
        let f32s: Vec<u8> = wide.iter().flat_map(|v| v.to_le_bytes()).collect();
        let scale = 0x3a00u16.to_le_bytes();
        let mut nan = bf16[..128].to_vec();
        nan[2 * 37..][..2].copy_from_slice(&0x7fc0u16.to_le_bytes());
        let file = write(&[
            ("b.weight", "BF16", &[2, 32][..], &bf16[..]),
            ("f.weight", "F32", &[2, 32], &f32s),
            ("odd.weight", "BF16", &[4, 16], &bf16),
            ("t.weight", "F8_E4M3", &[3, 2], &f8),
            ("t.scale", "BF16", &[1], &scale),
            ("nan.weight", "BF16", &[1, 64], &nan),
        ]);
        let st = Safetensors::parse(file).unwrap();
        let get = |n: &str| st.raw(n);
        let b = placed(Format::Bf16, &[]);
        let q = normalize(get, &[("b.weight", &b)], m).unwrap();
        let want: Vec<u8> = wide
            .as_chunks::<32>()
            .0
            .iter()
            .flat_map(|blk| Q8Block::quantize_ref(blk).unwrap().to_bytes())
            .collect();
        assert_eq!((q.type_id, &q.dims, &q.bytes), (8, &vec![32, 2], &want));
        let f = normalize(get, &[("b.weight", &b)], Use::Matrix(Plain::F32)).unwrap();
        assert_eq!((f.type_id, f.bytes.len()), (0, 256));
        assert!(
            f.bytes
                .as_chunks::<4>()
                .0
                .iter()
                .zip(&wide)
                .all(|(x, w)| f32::from_le_bytes(*x) == *w)
        );
        let kept = normalize(get, &[("b.weight", &b)], Use::Matrix(Plain::Bf16)).unwrap();
        assert_eq!((kept.type_id, &kept.bytes), (30, &bf16));
        let f32 = placed(Format::F32, &[]);
        let kept = normalize(get, &[("f.weight", &f32)], Use::Matrix(Plain::F32)).unwrap();
        assert_eq!((kept.type_id, &kept.bytes), (0, &f32s));
        let q = normalize(get, &[("f.weight", &f32)], m).unwrap();
        assert_eq!((q.type_id, &q.bytes), (8, &want));
        let zero = vec![0u8; bf16.len()];
        let get_pair = |name: &str| {
            if name == "zero.weight" {
                Ok(Raw {
                    dtype: Dtype::Bf16,
                    shape: &[2, 32],
                    bytes: &zero,
                })
            } else {
                get(name)
            }
        };
        let pair = [("b.weight", &b), ("zero.weight", &b)];
        let stack = normalize(get_pair, &pair, Use::Matrix(Plain::Bf16)).unwrap();
        assert_eq!(
            (&stack.dims, &stack.bytes),
            (&vec![32, 2, 2], &[&bf16[..], &zero].concat())
        );
        let ragged = [("b.weight", &b), ("odd.weight", &b)];
        let e = normalize(get, &ragged, Use::Matrix(Plain::F32)).unwrap_err();
        assert!(e.to_string().contains("odd.weight"), "{e}");
        let rows = normalize(
            get,
            &[("t.weight", &placed(Format::Fp8Tensor, &["t.scale"]))],
            Use::Rows,
        )
        .unwrap();
        assert_eq!(
            (rows.type_id, &rows.dims, &rows.bytes[..], &rows.scale[..]),
            (
                2000,
                &vec![2, 3],
                &f8[..],
                &[f32::from_bits(0x3a00u32 << 16)][..]
            )
        );

        // PIN(2026-10-20): positive MXFP8 matrix and NVFP4 row tests replace their unsupported-pair cases.
        let refused = |names: &[&str], p: Placed, role: Use, want: &str| {
            let names: Vec<_> = names.iter().map(|n| (*n, &p)).collect();
            let e = normalize(get, &names, role).unwrap_err().to_string();
            assert!(e.contains(want), "{e}");
        };
        // PIN(2026-11-03): MXFP8 read as rows is an MXFP8 table now
        // (mxfp8_weights_move_into_the_mxfp8_block_unchanged); one with no scale is refused.
        refused(
            &["b.weight"],
            placed(Format::Mxfp8, &[]),
            Use::Rows,
            "b.weight: MXFP8 its place names no scale",
        );
        // PIN(2026-10-20): FP8 block 128x128 read as a matrix is FP8_B128 now
        // (fp8_block_weights_take_their_square_s_scale_a_row_block); read as rows it has no type.
        refused(
            &["b.weight"],
            placed(
                Format::Fp8Block {
                    rows: 128,
                    cols: 128,
                },
                &[],
            ),
            Use::Rows,
            "FP8-block 128x128 read as Rows",
        );
        refused(
            &["t.weight"],
            placed(Format::Nvfp4Csf, &[]),
            Use::Rows,
            "NVFP4-csf read as Rows",
        );
        refused(
            &["b.weight", "b.weight"],
            b,
            m,
            "in a stack of 2: only NVFP4 and FP8_B128 experts stack here",
        );
        refused(
            &["f.weight"],
            placed(Format::F32, &[]),
            Use::Matrix(Plain::Bf16),
            "has no GGUF type here",
        );
        refused(
            &["odd.weight"],
            placed(Format::Bf16, &[]),
            m,
            "a row is not whole 32-value Q8_0 blocks",
        );
        refused(
            &["odd.weight"],
            placed(Format::Bf16, &[]),
            Use::Matrix(Plain::Mxfp8),
            "a row is not whole 32-value MXFP8 blocks",
        );
        refused(
            &["odd.weight"],
            placed(Format::Bf16, &[]),
            Use::Matrix(Plain::Mxfp6),
            "a row is not whole 512-value MXFP6 groups",
        );
        refused(&["nan.weight"], placed(Format::Bf16, &[]), m, "nan.weight");
        let mut missed = vec![];
        for (dtype, format) in [(Dtype::F32, Format::F32), (Dtype::Bf16, Format::Bf16)] {
            for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let bits = x.to_bits();
                let bytes = if dtype == Dtype::F32 {
                    bits.to_le_bytes().to_vec()
                } else {
                    ((bits >> 16) as u16).to_le_bytes().to_vec()
                }
                .repeat(32);
                let st =
                    Safetensors::parse(write(&[("bad.weight", dtype.name(), &[1, 32], &bytes)]))
                        .unwrap();
                for plain in [Plain::F32, Plain::Bf16, Plain::Q8_0, Plain::Mxfp8] {
                    if type_of(format, Use::Matrix(plain)).is_none() {
                        continue;
                    }
                    let got = normalize(
                        |n| st.raw(n),
                        &[("bad.weight", &placed(format, &[]))],
                        Use::Matrix(plain),
                    );
                    if !got
                        .as_ref()
                        .is_err_and(|e| e.to_string().contains("bad.weight"))
                    {
                        missed.push(format!("{dtype:?} {plain:?} {x}: {got:?}"));
                    }
                }
            }
        }
        for (byte, scale, dtype, want) in [
            (0x38, f32::INFINITY, Dtype::F32, "t.scale"),
            (0x38, f32::NEG_INFINITY, Dtype::F32, "t.scale"),
            (0x38, f32::NAN, Dtype::F32, "t.scale"),
            (0x38, f32::INFINITY, Dtype::Bf16, "t.scale"),
            (0x38, f32::NEG_INFINITY, Dtype::Bf16, "t.scale"),
            (0x38, f32::NAN, Dtype::Bf16, "t.scale"),
            (0x7f, 1.0, Dtype::F32, "t.weight"),
            (0xff, 1.0, Dtype::F32, "t.weight"),
            (0x7e, f32::MAX, Dtype::F32, "t.weight"),
        ] {
            let bytes = if dtype == Dtype::F32 {
                scale.to_le_bytes().to_vec()
            } else {
                ((scale.to_bits() >> 16) as u16).to_le_bytes().to_vec()
            };
            let st = Safetensors::parse(write(&[
                ("t.weight", "F8_E4M3", &[1, 1], &[byte]),
                ("t.scale", dtype.name(), &[1], &bytes),
            ]))
            .unwrap();
            let got = normalize(
                |n| st.raw(n),
                &[("t.weight", &placed(Format::Fp8Tensor, &["t.scale"]))],
                Use::Rows,
            );
            if !got.as_ref().is_err_and(|e| e.to_string().contains(want)) {
                missed.push(format!("FP8 {byte:#x} scale {scale}: {got:?}"));
            }
        }
        for (code, scale, ok) in [
            (0x77, f32::MAX, false),
            (0x00, f32::MAX, true),
            (0x77, 0.0, true),
        ] {
            let st = Safetensors::parse(write(&[
                ("t.weight", "U8", &[1, 32], &[code; 32]),
                ("t.weight_scale", "F8_E4M3", &[1, 4], &[0x7e; 4]),
                ("t.weight_scale_2", "F32", &[], &scale.to_le_bytes()),
            ]))
            .unwrap();
            let t = own("t");
            let got = normalize(|n| st.raw(n), &sources(std::slice::from_ref(&t)), m);
            if got.is_ok() != ok
                || (!ok
                    && !got
                        .as_ref()
                        .is_err_and(|e| e.to_string().contains("t.weight_scale_2")))
            {
                missed.push(format!("NVFP4 {code:#x} scale {scale}: {got:?}"));
            }
        }
        assert!(missed.is_empty(), "accepted: {missed:?}");
    }

    /// An MXFP8 weight moves into [`GgmlType::MXFP8`] bit for bit, whatever its role's plain
    /// type and read as a row table alike: block `(r, b)` is scale byte `[r, b]` then value bytes `[r, 32 b ..][..32]`, so
    /// splitting the blocks gives back the checkpoint's bytes, and `dequant_row` gives each
    /// value as its E4M3 byte times `2^(e - 127)` (decoded here from the bits). A stack, a block
    /// `check_mxfp8` refuses, and a weight or scale of the wrong shape are refused by name.
    #[test]
    fn mxfp8_weights_move_into_the_mxfp8_block_unchanged() {
        let (rows, k) = (3, 64);
        let values: Vec<u8> = (0..rows * k)
            .map(|i| (i * 37 % 256) as u8)
            .map(|b| if b & 0x7F == 0x7F { b ^ 1 } else { b })
            .collect();
        let scales = [127u8, 120, 134, 1, 140, 0];
        let file = |values: &[u8], scales: &[u8], scale_shape: &[usize]| {
            Safetensors::parse(write(&[
                ("m.weight", "F8_E4M3", &[rows, k][..], values),
                ("m.weight_scale", "U8", scale_shape, scales),
            ]))
            .unwrap()
        };
        let p = Placed {
            format: Format::Mxfp8,
            companions: vec!["m.weight_scale".into()],
        };
        let st = file(&values, &scales, &[rows, 2]);
        let get = |n: &str| st.raw(n);
        for role in [
            Use::Matrix(Plain::Q8_0),
            Use::Matrix(Plain::F32),
            Use::Matrix(Plain::Bf16),
            Use::Rows,
        ] {
            let n = normalize(get, &[("m.weight", &p)], role).unwrap();
            assert_eq!(
                (n.type_id, &n.dims, n.bytes.len(), n.scale.len()),
                (GgmlType::MXFP8.as_u32(), &vec![64, 3], 6 * 33, 0)
            );
            let (mut back_scales, mut back_values) = (vec![], vec![]);
            for block in n.bytes.as_chunks::<33>().0 {
                back_scales.push(block[0]);
                back_values.extend_from_slice(&block[1..]);
            }
            assert_eq!((&back_scales[..], &back_values), (&scales[..], &values));
            let mut got = vec![0f32; rows * k];
            dequant_row(GgmlType::MXFP8, &n.bytes, &mut got).unwrap();
            for (i, (&g, &v)) in got.iter().zip(&values).enumerate() {
                let (exp, man) = (i32::from((v >> 3) & 0xF), f64::from(v & 7));
                let mag = if exp == 0 {
                    man / 8.0 * 2f64.powi(-6)
                } else {
                    (1.0 + man / 8.0) * 2f64.powi(exp - 7)
                };
                let sign = if v & 0x80 == 0 { 1.0 } else { -1.0 };
                let want = sign * mag * 2f64.powi(i32::from(scales[i / 32]) - 127);
                assert_eq!(
                    g.to_bits(),
                    (want as f32).to_bits(),
                    "value {i} byte {v:#04x}"
                );
            }
        }

        let refused = |st: &Safetensors, sources: &[(&str, &Placed)], want: &str| {
            let e = normalize(|n| st.raw(n), sources, Use::Matrix(Plain::Q8_0))
                .unwrap_err()
                .to_string();
            assert!(e.contains(want), "{e}");
        };
        let two = [("m.weight", &p), ("m.weight", &p)];
        refused(
            &st,
            &two,
            "in a stack of 2: only NVFP4 and FP8_B128 experts stack here",
        );
        let mut nan = scales;
        nan[3] = 0xFF;
        refused(
            &file(&values, &nan, &[rows, 2]),
            &two[..1],
            "m.weight: MXFP8 row 1:",
        );
        let mut bad = values.clone();
        bad[2 * k + 5] = 0x7F;
        refused(&file(&bad, &scales, &[rows, 2]), &two[..1], "MXFP8 row 2:");
        refused(
            &file(&values, &scales, &[rows * 2]),
            &two[..1],
            "m.weight_scale U8 [6] (6 bytes): not the MXFP8 grid of one E8M0 scale a block, as MXFP8 holds it",
        );
        let bare = Placed {
            format: Format::Mxfp8,
            companions: vec![],
        };
        refused(&st, &[("m.weight", &bare)], "its place names no scale");
        let odd = Safetensors::parse(write(&[
            ("m.weight", "F8_E4M3", &[4, 48][..], &values),
            ("m.weight_scale", "U8", &[4, 1], &scales[..4]),
        ]))
        .unwrap();
        refused(
            &odd,
            &two[..1],
            "F8_E4M3 [4, 48] (192 bytes), not F8_E4M3 rows of whole 32-value blocks",
        );
    }

    /// [`Use::Exact`] of an MXFP8 weight is BF16 holding each value the MXFP8 blocks decode to,
    /// bit for bit; a stack is its experts one after another; a run of rows is that run of the
    /// whole; a BF16 weight and a BF16 stack are their stored bytes. A value under BF16's smallest
    /// step, one of its bits lost, is refused by its row and column.
    #[test]
    fn exact_values_are_the_stored_ones_in_bf16() {
        let (rows, k) = (3usize, 64usize);
        let byte = |i: usize| {
            let b = (i * 37 % 256) as u8;
            if b & 0x7F == 0x7F { b ^ 1 } else { b }
        };
        let a: Vec<u8> = (0..rows * k).map(byte).collect();
        let b: Vec<u8> = (0..rows * k).map(|i| byte(i + 91)).collect();
        let (sa, sb) = (
            [127u8, 114, 134, 119, 140, 20],
            [120u8, 10, 127, 200, 90, 33],
        );
        let plain: Vec<u8> = (0..rows * k)
            .flat_map(|i| ((i * 131) as u16 & 0x7f7f).to_le_bytes())
            .collect();
        let shape = [rows, k];
        let st = Safetensors::parse(write(&[
            ("a.weight", "F8_E4M3", &shape[..], &a),
            ("a.weight_scale_inv", "U8", &[rows, 2], &sa),
            ("b.weight", "F8_E4M3", &shape, &b),
            ("b.weight_scale_inv", "U8", &[rows, 2], &sb),
            ("p.weight", "BF16", &shape, &plain),
        ]))
        .unwrap();
        let get = |n: &str| st.raw(n);
        let fp8 = |stem: &str| Placed {
            format: Format::Mxfp8,
            companions: vec![format!("{stem}.weight_scale_inv")],
        };
        let (pa, pb) = (fp8("a"), fp8("b"));
        // The oracle: the MXFP8 blocks' own decode.
        let decoded = |name: &str, p: &Placed| -> Vec<u8> {
            let n = normalize(get, &[(name, p)], Use::Matrix(Plain::Q8_0)).unwrap();
            let mut v = vec![0f32; rows * k];
            dequant_row(GgmlType::MXFP8, &n.bytes, &mut v).unwrap();
            v.iter()
                .flat_map(|v| {
                    assert_eq!(v.to_bits() & 0xffff, 0, "{v:e}");
                    ((v.to_bits() >> 16) as u16).to_le_bytes()
                })
                .collect()
        };
        let (da, db) = (decoded("a.weight", &pa), decoded("b.weight", &pb));
        let bf16 = GgmlType::BF16.as_u32();
        let one = normalize(get, &[("a.weight", &pa)], Use::Exact).unwrap();
        assert_eq!((one.type_id, &one.dims), (bf16, &vec![64, 3]));
        assert_eq!(one.bytes, da);
        let two = [("a.weight", &pa), ("b.weight", &pb)];
        let stack = normalize(get, &two, Use::Exact).unwrap();
        assert_eq!((stack.type_id, &stack.dims), (bf16, &vec![64, 3, 2]));
        assert_eq!(stack.bytes, [&da[..], &db[..]].concat());
        // Parts: a run of rows of each expert, whole blocks of each row, and one expert.
        let part = |dim, at| normalize_part(get, &two, Use::Exact, &[64, 3, 2], (dim, at)).unwrap();
        let row = 2 * k;
        assert_eq!(part(1, 1..3).bytes, [&da[row..], &db[row..]].concat());
        assert_eq!(part(2, 1..2).bytes, db);
        let halves =
            |d: &[u8]| -> Vec<u8> { d.chunks(row).flat_map(|r| r[row / 2..].to_vec()).collect() };
        assert_eq!(part(0, 32..64).bytes, [halves(&da), halves(&db)].concat());
        // BF16 is as stored, alone and stacked.
        let p = Placed {
            format: Format::Bf16,
            companions: vec![],
        };
        let n = normalize(get, &[("p.weight", &p)], Use::Exact).unwrap();
        assert_eq!((n.type_id, &n.bytes), (bf16, &plain));
        let n = normalize(get, &[("p.weight", &p), ("p.weight", &p)], Use::Exact).unwrap();
        assert_eq!(n.bytes, [&plain[..], &plain[..]].concat());

        // 2^-9 (E4M3's byte 1) times 2^(0 - 127) is 2^-136, under BF16's 2^-133.
        let mut low = a;
        low[k + 3] = 1;
        let mut scale = sa;
        scale[2] = 0;
        let st = Safetensors::parse(write(&[
            ("a.weight", "F8_E4M3", &shape[..], &low),
            ("a.weight_scale_inv", "U8", &[rows, 2], &scale),
        ]))
        .unwrap();
        let e = normalize(|n| st.raw(n), &[("a.weight", &pa)], Use::Exact)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("a.weight: MXFP8 row 1 block 0") && e.contains("smallest step"),
            "{e}"
        );
    }

    /// [`exact_block`] of every code under every scale is the product computed in f64, or a refusal
    /// where that product is no BF16 value: the bit move of a block of normal codes and the decode of
    /// one that holds a small code are held to one answer.
    #[test]
    fn an_exact_block_is_the_f64_product_of_every_code_and_scale() {
        let mut refused = 0;
        for scale in 0..=254u8 {
            for codes in (0..=255u8).collect::<Vec<_>>().as_chunks::<8>().0 {
                // Thirty-two codes of one exponent and sign, so a block is all normal or all small.
                let mut block = [0u8; 33];
                block[0] = scale;
                for (b, &c) in block[1..].iter_mut().zip(codes.iter().cycle()) {
                    *b = if c & 0x7f == 0x7f { c ^ 1 } else { c };
                }
                let want: Vec<f64> = block[1..]
                    .iter()
                    .map(|&b| {
                        let (exp, man) = (i32::from(b >> 3 & 15), f64::from(b & 7) / 8.0);
                        let mag = match exp {
                            0 => man * 2f64.powi(-6),
                            _ => (1.0 + man) * 2f64.powi(exp - 7),
                        };
                        let sign = if b & 0x80 == 0 { 1.0 } else { -1.0 };
                        sign * mag * 2f64.powi(i32::from(scale) - 127)
                    })
                    .collect();
                let holds =
                    |v: &f64| v.abs() <= f64::from(f32::MAX) && v * 2f64.powi(133) % 1.0 == 0.0;
                match exact_block(&block) {
                    Ok(got) => {
                        for (g, w) in got.iter().zip(&want) {
                            let g = f64::from(f32::from_bits(u32::from(*g) << 16));
                            assert_eq!(g.to_bits(), w.to_bits(), "scale {scale} block {block:?}");
                        }
                    }
                    Err(_) => {
                        assert!(!want.iter().all(holds), "scale {scale} block {block:?}");
                        refused += 1;
                    }
                }
            }
        }
        assert!(refused > 0);
    }

    /// The rows of an MXFP8 row table are cut as a matrix's are: each run of rows, made as an MXFP8 matrix's part, is
    /// that run of the table's whole bytes (a row is its blocks, scale beside values, whatever the rows around it), so a
    /// table too large to hold is read a run of rows at a time. A part of a row table read as one stays refused.
    #[test]
    fn an_mxfp8_row_table_is_cut_in_rows_as_a_matrix_is() {
        let (rows, k) = (5, 64);
        let values: Vec<u8> = (0..rows * k)
            .map(|i| (i * 37 % 256) as u8)
            .map(|b| if b & 0x7F == 0x7F { b ^ 1 } else { b })
            .collect();
        let scales: Vec<u8> = (0..rows * 2).map(|i| (100 + i * 7) as u8).collect();
        let st = Safetensors::parse(write(&[
            ("m.weight", "F8_E4M3", &[rows, k][..], &values),
            ("m.weight_scale", "U8", &[rows, 2][..], &scales),
        ]))
        .unwrap();
        let p = Placed {
            format: Format::Mxfp8,
            companions: vec!["m.weight_scale".into()],
        };
        let get = |n: &str| st.raw(n);
        let sources = [("m.weight", &p)];
        let whole = normalize(get, &sources, Use::Rows).unwrap();
        let row = 2 * 33;
        assert_eq!(whole.bytes.len(), rows * row);
        for at in [0..1, 1..4, 4..5, 0..5, 2..3] {
            let part = normalize_part(
                get,
                &sources,
                Use::Matrix(Plain::Bf16),
                &[k as u64, rows as u64],
                (1, at.start..at.end),
            )
            .unwrap();
            assert_eq!(part.type_id, whole.type_id);
            assert_eq!(part.dims, vec![k as u64, at.end - at.start]);
            assert!(
                part.bytes == whole.bytes[at.start as usize * row..at.end as usize * row],
                "rows {at:?}"
            );
        }
        let e = normalize_part(
            get,
            &sources,
            Use::Rows,
            &[k as u64, rows as u64],
            (1, 0..1),
        )
        .unwrap_err()
        .to_string();
        assert!(e.contains("is a row table, which is read whole"), "{e}");
    }

    /// An MXFP4 weight moves into GGUF's MXFP4 blocks with every code and scale byte kept: block
    /// `(r, b)` is scale byte `[r, b]` then the 32 values of `[r, 32 b ..]`, values `j` and
    /// `j + 16` sharing a byte, so `dequant_row` gives each value as its E2M1 code times
    /// `2^(e - 127)`. A stack is its experts' blocks one after another, and a part along K cuts
    /// the codes and the scale grid at the same blocks. A NaN scale and a scale grid of another
    /// shape are refused by name.
    #[test]
    fn mxfp4_weights_keep_their_codes_and_scales_in_ggml_order() {
        let (rows, k) = (3, 64);
        let codes: Vec<u8> = (0..rows * k / 2).map(|i| (i * 53 % 256) as u8).collect();
        let scales = [127u8, 120, 134, 1, 140, 0];
        let file = |scales: &[u8], scale_shape: &[usize]| {
            Safetensors::parse(write(&[
                ("m.weight", "I8", &[rows, k / 2][..], &codes),
                ("m.scale", "F8_E8M0", scale_shape, scales),
            ]))
            .unwrap()
        };
        let p = Placed {
            format: Format::Mxfp4,
            companions: vec!["m.scale".into()],
        };
        let st = file(&scales, &[rows, 2]);
        let get = |n: &str| st.raw(n);
        let role = Use::Matrix(Plain::Q8_0);
        let n = normalize(get, &[("m.weight", &p)], role).unwrap();
        assert_eq!(
            (n.type_id, &n.dims, n.bytes.len(), n.scale.len()),
            (GgmlType::MXFP4.as_u32(), &vec![64, 3], 6 * 17, 0)
        );
        let mut got = vec![0f32; rows * k];
        dequant_row(GgmlType::MXFP4, &n.bytes, &mut got).unwrap();
        for (i, &g) in got.iter().enumerate() {
            let code = (codes[i / 2] >> (4 * (i % 2))) & 0x0f;
            let e2m1 = f64::from(gguf::quant::KVALUES_MXFP4[usize::from(code)]) / 2.0;
            let want = e2m1 * 2f64.powi(i32::from(scales[i / 32]) - 127);
            assert_eq!(g.to_bits(), (want as f32).to_bits(), "value {i}");
        }
        let two = normalize(get, &[("m.weight", &p), ("m.weight", &p)], role).unwrap();
        assert_eq!(
            (two.dims, two.bytes),
            (vec![64, 3, 2], [&n.bytes[..], &n.bytes].concat())
        );
        let part = normalize_part(get, &[("m.weight", &p)], role, &[64, 3], (0, 32..64)).unwrap();
        let second: Vec<u8> = n
            .bytes
            .as_chunks::<17>()
            .0
            .iter()
            .skip(1)
            .step_by(2)
            .flatten()
            .copied()
            .collect();
        assert_eq!((part.dims, part.bytes), (vec![32, 3], second));
        assert_eq!(
            part_runs(get, &[("m.weight", &p)], role, &[64, 3], (0, 32..64)).unwrap(),
            [
                ("m.weight".to_string(), vec![16..32, 48..64, 80..96]),
                ("m.scale".to_string(), vec![1..2, 3..4, 5..6]),
            ]
        );

        let refused = |st: &Safetensors, want: &str| {
            let e = normalize(|n| st.raw(n), &[("m.weight", &p)], role)
                .unwrap_err()
                .to_string();
            assert!(e.contains(want), "{e}");
        };
        let mut nan = scales;
        nan[3] = 0xFF;
        refused(
            &file(&nan, &[rows, 2]),
            "m.weight: MXFP4-OCP row 1 block 1: scale byte 0xff is no finite scale",
        );
        refused(
            &file(&scales, &[rows * 2]),
            "m.scale F8_E8M0 [6] (6 bytes): not one E8M0 scale a 32 values of [3, 64]",
        );
    }

    /// An F8_E4M3 weight moves into its format's card type with its values unchanged, whatever
    /// its role's plain type, each row block the scale of the checkpoint's block it lies in, over
    /// 130 rows of 256 values: one scale a 128 by 128 block (an F32 `[r, c]`, BF16 ModelOpt
    /// `[r, 1, c, 1]` or E8M0 grid, so the last two rows read the second row of squares), a row
    /// (F32 `[rows]`, BF16 `[rows, 1]`) or the tensor (F32 `[]`, BF16 `[1]`) in FP8_B128, and one
    /// E8M0 a 32 by 32 block in MXFP8 (five rows of squares). Block `(row, b)` is that scale (an
    /// f32, or the E8M0 byte) then the row's value bytes `[w b ..][..w]`, and `dequant_row` gives
    /// each value as its E4M3 byte times that scale, both decoded here from the bits. A stack of
    /// two is the two experts' blocks one after another, `[k, rows, 2]`. An expert of another
    /// shape than the first's, a block the type's check refuses, a row that is not whole blocks
    /// of the type, a grid of another shape or dtype, an MXFP8 stack, a place with no scale and
    /// a block no card type holds are refused by name.
    #[test]
    fn fp8_weights_take_their_block_s_scale_a_row_block() {
        let (rows, k) = (130, 256);
        let values: Vec<u8> = (0..rows * k)
            .map(|i| (i * 37 % 256) as u8)
            .map(|b| if b & 0x7F == 0x7F { b ^ 1 } else { b })
            .collect();
        // Bytes of `v` as F32 or BF16 (whose values here are BF16's).
        let enc = |dtype: &str, v: &[f32]| -> Vec<u8> {
            v.iter()
                .flat_map(|x| match dtype {
                    "F32" => x.to_le_bytes().to_vec(),
                    _ => ((x.to_bits() >> 16) as u16).to_le_bytes().to_vec(),
                })
                .collect()
        };
        let e8m0 =
            |e: &[u8]| -> Vec<f32> { e.iter().map(|&e| 2f32.powi(i32::from(e) - 127)).collect() };
        let grid = [0.5f32, f32::from_bits(0x3951 << 16), -3.0, 2f32.powi(-20)];
        let (f32s, bf16s) = (enc("F32", &grid), enc("BF16", &grid));
        let e8m0s = [126u8, 127, 128, 107];
        let row_scales: Vec<f32> = (0..rows as u32)
            .map(|r| f32::from_bits((0x3800 + 0x93 * r % 0x1000) << 16))
            .collect();
        let tensor_scale = [f32::from_bits(0x3e45 << 16)];
        let e32: Vec<u8> = (0..40).map(|i| 112 + (i * 7 % 29) as u8).collect();
        let file = |values: &[u8], dtype: &str, scales: &[u8], scale_shape: &[usize]| {
            Safetensors::parse(write(&[
                ("f.weight", "F8_E4M3", &[rows, k][..], values),
                ("f.weight_scale_inv", dtype, scale_shape, scales),
            ]))
            .unwrap()
        };
        let placed = |format| Placed {
            format,
            companions: vec!["f.weight_scale_inv".into()],
        };
        let b128 = Format::Fp8Block {
            rows: 128,
            cols: 128,
        };
        let b32 = Format::Fp8Block { rows: 32, cols: 32 };
        let p = placed(b128);
        let (channel, tensor) = (Format::Fp8Channel, Format::Fp8Tensor);
        type Case<'a> = (Format, &'a str, Vec<u8>, &'a [usize], Vec<f32>, [usize; 2]);
        let cases: [Case; 8] = [
            (
                b128,
                "F32",
                f32s.clone(),
                &[2, 2],
                grid.to_vec(),
                [128, 128],
            ),
            (
                b128,
                "BF16",
                bf16s.clone(),
                &[2, 1, 2, 1],
                grid.to_vec(),
                [128, 128],
            ),
            (
                b128,
                "F8_E8M0",
                e8m0s.to_vec(),
                &[2, 2],
                e8m0(&e8m0s),
                [128, 128],
            ),
            (
                channel,
                "F32",
                enc("F32", &row_scales),
                &[rows],
                row_scales.clone(),
                [1, k],
            ),
            (
                channel,
                "BF16",
                enc("BF16", &row_scales),
                &[rows, 1],
                row_scales.clone(),
                [1, k],
            ),
            (
                tensor,
                "F32",
                enc("F32", &tensor_scale),
                &[],
                tensor_scale.to_vec(),
                [rows, k],
            ),
            (
                tensor,
                "BF16",
                enc("BF16", &tensor_scale),
                &[1],
                tensor_scale.to_vec(),
                [rows, k],
            ),
            (b32, "F8_E8M0", e32.clone(), &[5, 8], e8m0(&e32), [32, 32]),
        ];
        for (format, dtype, scales, shape, want_grid, [a, b]) in &cases {
            let st = file(&values, dtype, scales, shape);
            let (ty, w, unit) = match format {
                Format::Fp8Block { cols: 32, .. } => (GgmlType::MXFP8, 32, 1),
                _ => (GgmlType::FP8_B128, 128, 4),
            };
            // The scale of value `i`: its block's in the grid, `k / b` (rounded up) a grid row.
            let scale_of = |i: usize| want_grid[i / k / a * k.div_ceil(*b) + i % k / b];
            for plain in [Plain::Q8_0, Plain::F32, Plain::Bf16] {
                let p = placed(*format);
                let n = normalize(|n| st.raw(n), &[("f.weight", &p)], Use::Matrix(plain)).unwrap();
                assert_eq!(
                    (n.type_id, &n.dims, n.bytes.len(), n.scale.len()),
                    (ty.as_u32(), &vec![256, 130], rows * k / w * (w + unit), 0),
                    "{format} {dtype}"
                );
                let mut back_values = vec![];
                for (blk, block) in n.bytes.chunks_exact(w + unit).enumerate() {
                    let d = match unit {
                        4 => f32::from_le_bytes([block[0], block[1], block[2], block[3]]),
                        _ => 2f32.powi(i32::from(block[0]) - 127),
                    };
                    assert_eq!(
                        d.to_bits(),
                        scale_of(blk * w).to_bits(),
                        "{format} {dtype} block {blk}"
                    );
                    back_values.extend_from_slice(&block[unit..]);
                }
                assert_eq!(back_values, values, "{format} {dtype}");
                let mut got = vec![0f32; rows * k];
                dequant_row(ty, &n.bytes, &mut got).unwrap();
                for (i, (&g, &v)) in got.iter().zip(&values).enumerate() {
                    let (exp, man) = (i32::from((v >> 3) & 0xF), f64::from(v & 7));
                    let mag = if exp == 0 {
                        man / 8.0 * 2f64.powi(-6)
                    } else {
                        (1.0 + man / 8.0) * 2f64.powi(exp - 7)
                    };
                    let sign = if v & 0x80 == 0 { 1.0 } else { -1.0 };
                    let want = (sign * mag * f64::from(scale_of(i))) as f32;
                    assert_eq!(
                        g.to_bits(),
                        want.to_bits(),
                        "{format} {dtype} value {i} byte {v:#04x}"
                    );
                }
            }
        }

        let st = file(&values, "F32", &f32s, &[2, 2]);
        let refused = |st: &Safetensors, sources: &[(&str, &Placed)], want: &str| {
            let e = normalize(|n| st.raw(n), sources, Use::Matrix(Plain::Q8_0))
                .unwrap_err()
                .to_string();
            assert!(e.contains(want), "{e}");
        };
        for shape in [[0, 128], [1, 0], [1, 96], [usize::MAX, 128]] {
            let e = normalize(
                |name| {
                    if name == "f.weight" {
                        Ok(Raw {
                            dtype: Dtype::F8E4M3,
                            shape: &shape,
                            bytes: &[],
                        })
                    } else {
                        st.raw(name)
                    }
                },
                &[("f.weight", &p)],
                Use::Matrix(Plain::Q8_0),
            )
            .unwrap_err()
            .to_string();
            assert!(
                e.contains("f.weight: FP8-block 128x128") && e.contains("whole 128-value blocks"),
                "{e}"
            );
        }
        for (dtype, bytes) in [
            ("F32", &f32s[..]),
            ("BF16", &bf16s[..]),
            ("F8_E8M0", &e8m0s[..]),
        ] {
            for shape in [&[0, 2][..], &[1, 2], &[2, 0], &[2, 1]] {
                let len = shape.iter().product::<usize>() * (bytes.len() / 4);
                refused(
                    &file(&values, dtype, &bytes[..len], shape),
                    &[("f.weight", &p)],
                    "f.weight_scale_inv",
                );
            }
            let mut nan = bytes.to_vec();
            match dtype {
                "F32" => nan[..4].copy_from_slice(&f32::NAN.to_le_bytes()),
                "BF16" => nan[..2].copy_from_slice(&0x7fc0u16.to_le_bytes()),
                _ => nan[0] = 255,
            }
            refused(
                &file(&values, dtype, &nan, &[2, 2]),
                &[("f.weight", &p)],
                "not finite",
            );
        }
        let two = [("f.weight", &p), ("f.weight", &p)];
        let stack = normalize(|n| st.raw(n), &two, Use::Matrix(Plain::Q8_0)).unwrap();
        let one = normalize(|n| st.raw(n), &two[..1], Use::Matrix(Plain::Q8_0)).unwrap();
        assert_eq!(
            (
                &stack.dims,
                &stack.bytes[..one.bytes.len()],
                &stack.bytes[one.bytes.len()..]
            ),
            (&vec![256, 130, 2], &one.bytes[..], &one.bytes[..])
        );
        let short = Safetensors::parse(write(&[
            ("f.weight", "F8_E4M3", &[rows, k][..], &values),
            ("f.weight_scale_inv", "F32", &[2, 2], &f32s),
            ("g.weight", "F8_E4M3", &[2, 256][..], &values[..512]),
            ("g.weight_scale_inv", "F32", &[1, 2], &f32s[..8]),
        ]))
        .unwrap();
        let g = Placed {
            format: p.format,
            companions: vec!["g.weight_scale_inv".into()],
        };
        refused(
            &short,
            &[("f.weight", &p), ("g.weight", &g)],
            "g.weight: FP8-block 128x128 dims [256, 2]; the stack's first expert f.weight has [256, 130]",
        );
        let mut nan = grid;
        nan[3] = f32::NAN;
        let nan: Vec<u8> = nan.iter().flat_map(|v| v.to_le_bytes()).collect();
        refused(
            &file(&values, "F32", &nan, &[2, 2]),
            &two[..1],
            "f.weight: FP8-block 128x128 row 128:",
        );
        let mut bad = values.clone();
        bad[2 * k + 5] = 0x7F;
        refused(
            &file(&bad, "F32", &f32s, &[2, 2]),
            &two[..1],
            "FP8-block 128x128 row 2:",
        );
        refused(
            &file(&values, "F32", &f32s, &[4]),
            &two[..1],
            "f.weight_scale_inv F32 [4] (16 bytes): not the FP8-block 128x128 grid of one F32, BF16 or E8M0 scale a block, as FP8_B128 holds it",
        );
        refused(
            &file(&values, "F16", &bf16s, &[2, 2]),
            &two[..1],
            "f.weight_scale_inv F16 [2, 2]",
        );
        let bare = Placed {
            format: p.format,
            companions: vec![],
        };
        refused(&st, &[("f.weight", &bare)], "its place names no scale");
        let odd = Safetensors::parse(write(&[
            ("f.weight", "F8_E4M3", &[2, 192][..], &values[..384]),
            ("f.weight_scale_inv", "F32", &[1, 2], &f32s[..8]),
        ]))
        .unwrap();
        refused(
            &odd,
            &two[..1],
            "F8_E4M3 [2, 192] (384 bytes), not F8_E4M3 rows of whole 128-value blocks",
        );
        for format in [channel, tensor] {
            refused(
                &odd,
                &[("f.weight", &placed(format))],
                &format!(
                    "f.weight: {format} F8_E4M3 [2, 192] (384 bytes), not F8_E4M3 rows of whole 128-value blocks"
                ),
            );
        }
        refused(
            &file(&values, "F32", &enc("F32", &[1.0; 131]), &[131]),
            &[("f.weight", &placed(channel))],
            "f.weight_scale_inv F32 [131] (524 bytes): not the FP8-channel grid",
        );
        refused(
            &file(&values, "F32", &enc("F32", &row_scales), &[1, rows]),
            &[("f.weight", &placed(channel))],
            "f.weight_scale_inv F32 [1, 130] (520 bytes): not the FP8-channel grid",
        );
        refused(
            &file(&values, "F32", &f32s[..8], &[2]),
            &[("f.weight", &placed(tensor))],
            "f.weight_scale_inv F32 [2] (8 bytes): not the FP8-tensor grid",
        );
        let st32 = file(&values, "F8_E8M0", &e32, &[5, 8]);
        let p32 = placed(b32);
        refused(
            &file(&values, "F32", &enc("F32", &e8m0(&e32)), &[5, 8]),
            &[("f.weight", &p32)],
            "not the FP8-block 32x32 grid of one E8M0 scale a block, as MXFP8 holds it",
        );
        refused(
            &st32,
            &[("f.weight", &p32), ("f.weight", &p32)],
            "in a stack of 2: only NVFP4 and FP8_B128 experts stack here",
        );
        let pc = placed(channel);
        let stc = file(&values, "F32", &enc("F32", &row_scales), &[rows]);
        let stack = normalize(
            |n| stc.raw(n),
            &[("f.weight", &pc); 2],
            Use::Matrix(Plain::Q8_0),
        )
        .unwrap();
        let one = normalize(
            |n| stc.raw(n),
            &[("f.weight", &pc)],
            Use::Matrix(Plain::Q8_0),
        )
        .unwrap();
        assert_eq!(
            (&stack.dims, stack.bytes.len()),
            (&vec![256, 130, 2], 2 * one.bytes.len())
        );
        assert!(
            stack
                .bytes
                .chunks_exact(one.bytes.len())
                .all(|e| e == one.bytes)
        );
        // PIN(2026-10-21): FP8 block 32x32 read as a matrix is MXFP8 now (the case above); a
        // block of 48 values a row lies in no card type's blocks.
        refused(
            &st,
            &[("f.weight", &placed(Format::Fp8Block { rows: 32, cols: 48 }))],
            "FP8-block 32x48 read as Matrix(Q8_0) has no GGUF type here",
        );
    }

    /// [`Use::Fp8Rows`] keeps an FP8 weight of one scale a row or the tensor as FP8_B128, the type
    /// [`Use::Matrix`] gives it, and reads every other format as [`Use::Q8_0`] does: one with a scale
    /// a block and an unquantized one as Q8_0, and a format with no such source not at all.
    #[test]
    fn fp8_rows_keeps_one_scale_a_row_and_reads_the_rest_as_q8_0() {
        let block = Format::Fp8Block {
            rows: 128,
            cols: 128,
        };
        let id = |ty: GgmlType| Some(ty.as_u32());
        for (format, want) in [
            (Format::Fp8Tensor, id(GgmlType::FP8_B128)),
            (Format::Fp8Channel, id(GgmlType::FP8_B128)),
            (block, id(GgmlType::Q8_0)),
            (Format::Bf16, id(GgmlType::Q8_0)),
            (Format::F32, id(GgmlType::Q8_0)),
            (Format::Nvfp4, None),
            (Format::Mxfp8, None),
        ] {
            assert_eq!(type_of(format, Use::Fp8Rows), want, "{format}");
        }
        for format in [block, Format::Bf16, Format::F32, Format::Nvfp4] {
            assert_eq!(
                type_of(format, Use::Fp8Rows),
                type_of(format, Use::Q8_0),
                "{format}"
            );
        }
    }

    /// An F8_E4M3 weight read as [`Use::Q8_0`] is its exact values rounded once more: each value
    /// its E4M3 byte (decoded here from its bits) times the f32 scale of the checkpoint's block it
    /// lies in, each 32 of a row a Q8_0 block by ggml's reference rule ([`Q8Block::quantize_ref`]),
    /// over 130 rows of 256 values with one scale a 128 by 128 block (the second row of squares
    /// starts at row 128), a row and the tensor. BF16 is written as `Plain::Q8_0` writes it. An
    /// MXFP8 weight, a block no FP8_B128 holds, a stack, a width of 96 and a byte E4M3 has no
    /// value for are refused by name.
    ///
    /// FAIL-first: in `fp8_q8_0`, setting each block's four scale bytes to `1.0f32` after
    /// `fp8_append` (`for blk in blocks.chunks_exact_mut(132) { blk[..4].copy_from_slice(&1.0f32.to_le_bytes()); }`)
    /// writes another `d` in every block, and block 0 (scale 0.5) differs.
    #[test]
    fn an_fp8_weight_read_as_q8_0_is_its_exact_values_quantized_once() {
        let (rows, k) = (130, 256);
        let values: Vec<u8> = (0..rows * k)
            .map(|i| (i * 37 % 256) as u8)
            .map(|b| if b & 0x7F == 0x7F { b ^ 1 } else { b })
            .collect();
        let e4m3 = |b: u8| -> f32 {
            let (exp, man) = (i32::from((b >> 3) & 0xF), f64::from(b & 7));
            let mag = if exp == 0 {
                man / 8.0 * 2f64.powi(-6)
            } else {
                (1.0 + man / 8.0) * 2f64.powi(exp - 7)
            };
            (if b & 0x80 == 0 { mag } else { -mag }) as f32
        };
        let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let grid = [0.5f32, f32::from_bits(0x3951 << 16), -3.0, 2f32.powi(-20)];
        // Row scales from 2^-15 to just under 1: with E4M3's largest value 448 every Q8_0 block's
        // scale stays inside F16, which a larger checkpoint scale would leave (refused below).
        let row_scales: Vec<f32> = (0..rows as u32)
            .map(|r| f32::from_bits((0x3800 + 0x93 * r % 0x400) << 16))
            .collect();
        let tensor_scale = [f32::from_bits(0x3e45 << 16)];
        let file = |scales: &[u8], shape: &[usize]| {
            Safetensors::parse(write(&[
                ("f.weight", "F8_E4M3", &[rows, k][..], &values[..]),
                ("f.weight_scale_inv", "F32", shape, scales),
            ]))
            .unwrap()
        };
        let placed = |format| Placed {
            format,
            companions: vec!["f.weight_scale_inv".into()],
        };
        let b128 = Format::Fp8Block {
            rows: 128,
            cols: 128,
        };
        type Scale<'a> = &'a dyn Fn(usize) -> f32;
        let by_square: Scale = &|i| grid[i / k / 128 * 2 + i % k / 128];
        let by_row: Scale = &|i| row_scales[i / k];
        let by_tensor: Scale = &|_| tensor_scale[0];
        let cases = [
            (b128, f32_bytes(&grid), vec![2, 2], by_square),
            (
                Format::Fp8Channel,
                f32_bytes(&row_scales),
                vec![rows],
                by_row,
            ),
            (
                Format::Fp8Tensor,
                f32_bytes(&tensor_scale),
                vec![],
                by_tensor,
            ),
        ];
        for (format, scales, shape, scale_of) in &cases {
            let st = file(scales, shape);
            let n = normalize(|n| st.raw(n), &[("f.weight", &placed(*format))], Use::Q8_0).unwrap();
            assert_eq!(
                (n.type_id, &n.dims, n.scale.len(), n.bytes.len()),
                (
                    GgmlType::Q8_0.as_u32(),
                    &vec![256, 130],
                    0,
                    rows * k / 32 * 34
                ),
                "{format}"
            );
            for (blk, (got, chunk)) in n
                .bytes
                .as_chunks::<34>()
                .0
                .iter()
                .zip(values.as_chunks::<32>().0)
                .enumerate()
            {
                let x: [f32; 32] = std::array::from_fn(|j| e4m3(chunk[j]) * scale_of(blk * 32));
                let want = Q8Block::quantize_ref(&x).unwrap().to_bytes();
                assert_eq!(got.as_slice(), &want[..], "{format} Q8_0 block {blk}");
            }
        }

        // A scale whose Q8_0 block scale F16 cannot hold is refused by name, never written as inf.
        let huge = f32_bytes(&vec![30464.0f32; rows]);
        let st = file(&huge, &[rows]);
        let err = normalize(
            |n| st.raw(n),
            &[("f.weight", &placed(Format::Fp8Channel))],
            Use::Q8_0,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("unrepresentable scale"), "{err}");

        let bf16: Vec<u8> = (0..128)
            .map(|i| (((i as f32 - 60.0) / 7.0).to_bits() >> 16) as u16)
            .flat_map(u16::to_le_bytes)
            .collect();
        let bf =
            Safetensors::parse(write(&[("b.weight", "BF16", &[2, 64][..], &bf16[..])])).unwrap();
        let pb = Placed {
            format: Format::Bf16,
            companions: vec![],
        };
        let source = [("b.weight", &pb)];
        assert_eq!(
            normalize(|n| bf.raw(n), &source, Use::Q8_0).unwrap(),
            normalize(|n| bf.raw(n), &source, Use::Matrix(Plain::Q8_0)).unwrap()
        );

        let st = file(&f32_bytes(&grid), &[2, 2]);
        let refused = |st: &Safetensors, sources: &[(&str, &Placed)], want: &str| {
            let e = normalize(|n| st.raw(n), sources, Use::Q8_0)
                .unwrap_err()
                .to_string();
            assert!(e.contains(want), "{e}");
        };
        for format in [
            Format::Mxfp8,
            Format::Fp8Block { rows: 32, cols: 32 },
            Format::Fp8Block { rows: 32, cols: 48 },
        ] {
            refused(
                &st,
                &[("f.weight", &placed(format))],
                "read as Q8_0 has no GGUF type here",
            );
        }
        let p = placed(b128);
        refused(
            &st,
            &[("f.weight", &p), ("f.weight", &p)],
            "in a stack of 2: only NVFP4 and FP8_B128 experts stack here",
        );
        let mut bad = values.clone();
        bad[2 * k + 5] = 0x7F;
        refused(
            &Safetensors::parse(write(&[
                ("f.weight", "F8_E4M3", &[rows, k][..], &bad[..]),
                (
                    "f.weight_scale_inv",
                    "F32",
                    &[2, 2][..],
                    &f32_bytes(&grid)[..],
                ),
            ]))
            .unwrap(),
            &[("f.weight", &p)],
            "FP8-block 128x128 row 2:",
        );
        let odd = Safetensors::parse(write(&[
            ("f.weight", "F8_E4M3", &[2, 96][..], &values[..192]),
            (
                "f.weight_scale_inv",
                "F32",
                &[1, 1][..],
                &f32_bytes(&grid)[..4],
            ),
        ]))
        .unwrap();
        refused(&odd, &[("f.weight", &p)], "whole 128-value blocks");
    }

    /// The compressed-scale lines and the row line. A `csf` and a `csf_32x2_v1` weight, a
    /// linear and a two-expert stack, normalize to the bytes and scales of the same weight
    /// with its plain `weight_scale` (the fixture's encoded scales beside the bytes they encode),
    /// and its block scale read back for rows ([`nvfp4_compressed_rows_scale`]) is that plain one.
    /// An NVFP4 row table keeps each group's scale byte then its 8 code bytes, its tensor scale
    /// the companion's; a scale byte that is no UE4M3 scale is refused naming its row and group.
    #[test]
    fn compressed_scales_and_row_tables_take_their_lines() {
        let csf =
            Safetensors::parse(include_bytes!("../tests/fixtures/csf-scales.safetensors").to_vec())
                .unwrap();
        let m = Use::Matrix(Plain::Q8_0);
        for (stem, format, rows, groups) in [
            ("syn_csf", Format::Nvfp4Csf, 48, 20),
            ("syn_csf32k", Format::Nvfp4Csf32, 64, 8),
        ] {
            let half = groups * 8;
            let codes: Vec<u8> = (0..rows * half).map(|i| (i * 37 % 251) as u8).collect();
            let two = 2.0f32.to_le_bytes();
            let plain_scale = csf
                .raw(&format!("{stem}.weight_scale"))
                .unwrap()
                .bytes
                .to_vec();
            let mut list: Vec<(String, &str, Vec<usize>, Vec<u8>)> = vec![
                ("c.weight".into(), "U8", vec![rows, half], codes.clone()),
                ("c.weight_scale_2".into(), "F32", vec![], two.to_vec()),
                ("p.weight".into(), "U8", vec![rows, half], codes),
                (
                    "p.weight_scale".into(),
                    "F8_E4M3",
                    vec![rows, groups],
                    plain_scale.clone(),
                ),
                ("p.weight_scale_2".into(), "F32", vec![], two.to_vec()),
            ];
            for n in csf
                .names()
                .filter(|n| n.starts_with(&format!("{stem}.weight_scale.")))
            {
                let raw = csf.raw(n).unwrap();
                let part = n.strip_prefix(stem).unwrap();
                list.push((
                    format!("c{part}"),
                    raw.dtype.name(),
                    raw.shape.to_vec(),
                    raw.bytes.to_vec(),
                ));
            }
            let refs: Vec<(&str, &str, &[usize], &[u8])> = list
                .iter()
                .map(|(n, d, s, b)| (n.as_str(), *d, s.as_slice(), b.as_slice()))
                .collect();
            let st = Safetensors::parse(write(&refs)).unwrap();
            let get = |n: &str| st.raw(n);
            let c = Placed {
                format,
                companions: list
                    .iter()
                    .map(|(n, ..)| n)
                    .filter(|n| n.starts_with("c.weight_scale."))
                    .chain(["c.weight_scale_2".to_string()].iter())
                    .cloned()
                    .collect(),
            };
            let (pw, p) = own("p");
            let packed = |sources: &[(&str, &Placed)]| normalize(get, sources, m).unwrap();
            let ours = packed(&[("c.weight", &c)]);
            assert_eq!(ours, packed(&[(&pw, &p)]), "{stem}");
            assert_eq!(ours.dims, [2 * half as u64, rows as u64]);
            let stack = packed(&[("c.weight", &c), ("c.weight", &c)]);
            assert_eq!(stack, packed(&[(&pw, &p), (&pw, &p)]), "{stem}");
            let (scale, compressed) = nvfp4_compressed_rows_scale(&get, "c.weight", &c).unwrap();
            assert_eq!((scale, compressed.bytes()), (2.0, (rows * groups) as u64));
            assert_eq!(compressed.decode(get).unwrap(), plain_scale, "{stem}");
            assert_eq!(nvfp4_rows_scale(&get, &pw, &p).unwrap().0, 2.0);
            let e = nvfp4_compressed_rows_scale(&get, &pw, &p).unwrap_err();
            assert!(e.to_string().contains("compressed block scale"), "{e}");
            let alone = Placed {
                format,
                companions: vec!["c.weight_scale_2".into()],
            };
            let e = normalize(get, &[("c.weight", &alone)], m).unwrap_err();
            assert!(
                e.to_string()
                    .contains("not a compressed block scale and a tensor scale"),
                "{e}"
            );
            let e = nvfp4_compressed_rows_scale(&get, "c.weight", &alone).unwrap_err();
            assert!(
                e.to_string()
                    .contains("not a compressed block scale and a tensor scale"),
                "{e}"
            );
        }

        let codes: Vec<u8> = (0..2 * 16).map(|i| i as u8).collect();
        let mut scales = vec![0x38u8, 0x30, 0x40, 0x31];
        let file = |scales: &[u8]| {
            write(&[
                ("t.weight", "U8", &[2, 16][..], &codes[..]),
                ("t.weight_scale", "F8_E4M3", &[2, 2], scales),
                ("s.weight_scale_2", "F32", &[1], &0.5f32.to_le_bytes()),
            ])
        };
        let st = Safetensors::parse(file(&scales)).unwrap();
        let rows_of = |st: &Safetensors| {
            let p = Placed {
                format: Format::Nvfp4,
                companions: vec!["t.weight_scale".into(), "s.weight_scale_2".into()],
            };
            normalize(|n| st.raw(n), &[("t.weight", &p)], Use::Rows)
        };
        let n = rows_of(&st).unwrap();
        let mut want = Vec::new();
        for (row, group) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            want.push(scales[2 * row + group]);
            want.extend_from_slice(&codes[16 * row + 8 * group..][..8]);
        }
        assert_eq!(
            (n.type_id, &n.dims, &n.bytes, &n.scale),
            (
                GgmlType::NVFP4_ROWS.as_u32(),
                &vec![32, 2],
                &want,
                &vec![0.5]
            )
        );
        scales[3] = 0x80;
        let st = Safetensors::parse(file(&scales)).unwrap();
        let e = rows_of(&st).unwrap_err();
        assert!(
            matches!(&e, Error::Scale { name, row: 1, group: 1, .. } if name == "t.weight_scale"),
            "{e:?}"
        );
        let inf = Safetensors::parse(write(&[
            ("t.weight", "U8", &[2, 16][..], &codes[..]),
            ("t.weight_scale", "F8_E4M3", &[2, 2], &scales),
            (
                "s.weight_scale_2",
                "F32",
                &[1],
                &f32::INFINITY.to_le_bytes(),
            ),
        ]))
        .unwrap();
        let e = rows_of(&inf).unwrap_err().to_string();
        assert!(e.contains("tensor scale inf is not finite"), "{e}");
        for (code, group_scale, divisor) in [(0x77, 0x38, 8.0), (0x22, 0x40, 2.0)] {
            for tensor_scale in [f32::MAX, -f32::MAX] {
                let mut codes = [0x11; 160];
                let mut scales = [0x38; 20];
                codes[152..].fill(code);
                scales[19] = group_scale;
                let file = |scale: f32| {
                    Safetensors::parse(write(&[
                        ("t.weight", "U8", &[2, 80][..], &codes[..]),
                        ("t.weight_scale", "F8_E4M3", &[2, 10], &scales),
                        ("s.weight_scale_2", "F32", &[1], &scale.to_le_bytes()),
                    ]))
                    .unwrap()
                };
                rows_of(&file(tensor_scale / divisor)).unwrap();
                let e = rows_of(&file(tensor_scale)).unwrap_err().to_string();
                assert!(
                    e.contains("t.weight_scale: row 1 group 9") && e.contains("leaves f32's range"),
                    "{e}"
                );
            }
        }
        let empty = Safetensors::parse(write(&[
            ("t.weight", "U8", &[2, 0][..], &[][..]),
            ("t.weight_scale", "F8_E4M3", &[2, 0], &[]),
            ("s.weight_scale_2", "F32", &[1], &0.5f32.to_le_bytes()),
        ]))
        .unwrap();
        let e = rows_of(&empty).unwrap_err().to_string();
        assert!(
            e.contains("U8 [2, 0], not U8 rows of whole 16-value groups"),
            "{e}"
        );
        for (dims, weight_bytes, scale_bytes, want) in [
            ([1, usize::MAX - 7], &[][..], &[][..], "row size overflow"),
            (
                [4, usize::MAX / 2 / 8 * 8],
                &[],
                &[],
                "weight size overflow",
            ),
            (
                [16, usize::MAX / 16 / 8 * 8],
                &[],
                &[],
                "row bytes size overflow",
            ),
            ([0, 16], &[], &[], "not U8 rows"),
            ([2, 16], &codes[..31], &scales[..], "31 bytes, not 32"),
            ([2, 16], &codes[..], &scales[..3], "the groups are F8_E4M3"),
        ] {
            let p = Placed {
                format: Format::Nvfp4,
                companions: vec!["t.weight_scale".into(), "s.weight_scale_2".into()],
            };
            let get = |n: &str| {
                let mut raw = st.raw(n)?;
                if n == "t.weight" {
                    raw.shape = &dims;
                    raw.bytes = weight_bytes;
                } else if n == "t.weight_scale" {
                    raw.bytes = scale_bytes;
                }
                Ok(raw)
            };
            let e = normalize(get, &[("t.weight", &p)], Use::Rows)
                .unwrap_err()
                .to_string();
            assert!(e.contains(want), "{dims:?}: {e}");
        }
        let one = Placed {
            format: Format::Nvfp4,
            companions: vec!["t.weight_scale".into()],
        };
        let e = normalize(|n| st.raw(n), &[("t.weight", &one)], Use::Rows).unwrap_err();
        assert!(
            e.to_string().contains(
                r#"its place names ["t.weight_scale"], not a block scale and a tensor scale"#
            ),
            "{e}"
        );
    }

    #[test]
    fn a_quantized_single_tensor_requires_a_matrix_before_reading() {
        for format in [
            Format::Nvfp4,
            Format::Nvfp4Csf,
            Format::Nvfp4Csf32,
            Format::Nvfp4Ct,
            Format::Mxfp8,
            Format::Fp8Block {
                rows: 128,
                cols: 128,
            },
            Format::Fp8Channel,
            Format::Fp8Tensor,
        ] {
            let p = Placed {
                format,
                companions: vec!["w.scale".into()],
            };
            let values_per_element = format.logical(&[1])[0];
            let bytes = vec![0; 64 * 2 * 2 / values_per_element];
            let shape = [2, 2, 64 / values_per_element];
            let e = check_part(
                |_| {
                    Ok(Raw {
                        dtype: Dtype::U8,
                        shape: &shape,
                        bytes: &bytes,
                    })
                },
                &[("w.weight", &p)],
                Use::Matrix(Plain::F32),
                &[64, 2, 2],
                (1, 0..1),
            )
            .unwrap_err()
            .to_string();
            assert!(
                e.contains("w.weight") && e.contains("not a 2-D quantized weight"),
                "{format}: {e}"
            );
        }
    }

    /// A row table is one source; a second source, found or missing, is refused, not dropped.
    #[test]
    fn a_row_table_of_two_sources_is_refused() {
        let st = fixture();
        let owned = STEMS.map(own);
        let (first, second) = (own(STEMS[0]), own("missing.stem"));
        for both in [
            sources(&owned),
            vec![(first.0.as_str(), &first.1), (second.0.as_str(), &second.1)],
        ] {
            let e = normalize(|n| st.raw(n), &both, Use::Rows).unwrap_err();
            assert!(e.to_string().contains("exactly one source"), "{e}");
        }
    }

    /// The existing GGUF path: a routed stack of the fixture's two real experts, normalized by the
    /// table and written as a one-shard split with its `.scale`, opens through `Split::open` and
    /// decodes by `dequant_row` times each expert's scale to the reference rows of
    /// `modelopt_nvfp4.py ref`, the ModelOpt rule.
    #[test]
    fn a_normalized_stack_reads_back_through_a_split_as_the_modelopt_rule() {
        use gguf::write::{Layout, TensorDecl, Writer};
        let st = fixture();
        let owned = STEMS.map(own);
        let n = normalize(|x| st.raw(x), &sources(&owned), Use::Matrix(Plain::Q8_0)).unwrap();
        let scale: Vec<u8> = n.scale.iter().flat_map(|v| v.to_le_bytes()).collect();
        let decls = vec![
            TensorDecl {
                name: "stack.weight".into(),
                dims: n.dims.clone(),
                type_id: n.type_id,
                nbytes: n.bytes.len() as u64,
            },
            TensorDecl {
                name: "stack.scale".into(),
                dims: vec![2],
                type_id: 0,
                nbytes: 8,
            },
        ];
        let kvs = vec![
            (
                gguf::GENERAL_ARCHITECTURE.to_string(),
                gguf::Value::String("qwen4exp".into()),
            ),
            ("split.no".to_string(), gguf::Value::U16(0)),
            ("split.count".to_string(), gguf::Value::U16(1)),
            ("split.tensors.count".to_string(), gguf::Value::I32(2)),
        ];
        let dir = std::env::temp_dir().join(format!("hf-modelopt-split-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("stack-00001-of-00001.gguf");
        let mut w = Writer::new(
            std::fs::File::create(&path).unwrap(),
            Layout::new(&kvs, decls).unwrap(),
        )
        .unwrap();
        w.tensor("stack.weight", &n.bytes).unwrap();
        w.tensor("stack.scale", &scale).unwrap();
        w.finish().unwrap();
        let split = gguf::Split::open(&path).unwrap();
        let read = |name: &str| {
            let (i, t) = split.find(name).unwrap();
            split.shard(i).unwrap().data(t).unwrap().to_vec()
        };
        let blocks = read("stack.weight");
        let scales: Vec<f32> = read("stack.scale")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        let per = blocks.len() / 2;
        for (e, stem) in STEMS.iter().enumerate() {
            let (rows, scale) = reference(stem);
            assert_eq!(scales[e], scale as f32, "{stem}");
            assert_eq!(
                decoded(&blocks[e * per..][..per], 2560, scales[e]),
                rows,
                "{stem}"
            );
        }
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }

    /// A one-row triple of `k` values: the scale bytes, codes 1 (0.5) throughout, a tensor scale
    /// of 2 and, when `input` is given, an `input_scale` of that value.
    fn triple(k: usize, scales: &[u8], input: Option<f32>) -> Vec<u8> {
        let codes = vec![0x11u8; k / 2];
        let two = 2.0f32.to_le_bytes();
        let input = input.map(f32::to_le_bytes);
        let (wshape, sshape) = ([1, k / 2], [1, k / 16]);
        let mut list: Vec<(&str, &str, &[usize], &[u8])> = vec![
            ("t.weight", "U8", &wshape, &codes),
            ("t.weight_scale", "F8_E4M3", &sshape, scales),
            ("t.weight_scale_2", "F32", &[][..], &two),
        ];
        if let Some(b) = &input {
            list.push(("t.input_scale", "F32", &[][..], b));
        }
        write(&list)
    }

    /// `input_scale` is never read: two values, or none, give the same blocks and scale.
    #[test]
    fn input_scale_is_not_read() {
        let get = |file: Vec<u8>| {
            let st = Safetensors::parse(file).unwrap();
            lin(|n| st.raw(n), "t").unwrap()
        };
        let a = get(triple(64, &[0x38; 4], Some(0.25)));
        let b = get(triple(64, &[0x38; 4], Some(1e30)));
        let c = get(triple(64, &[0x38; 4], None));
        assert_eq!((&a.bytes, &a.scale), (&b.bytes, &b.scale));
        assert_eq!((&a.bytes, &a.scale), (&c.bytes, &c.scale));
    }

    /// A scale byte with bit 7 set, or `0x7F`, is refused naming the tensor, the row and the
    /// group, with the reason the block's decode gives; mainline's conversion strips bit 7.
    #[test]
    fn a_scale_byte_that_is_no_ue4m3_scale_is_refused_by_name() {
        for byte in [0x7Fu8, 0x80, 0xB8, 0xFF] {
            let mut scales = [0x38u8; 8];
            scales[6] = byte;
            let st = Safetensors::parse(triple(128, &scales, None)).unwrap();
            let e = lin(|n| st.raw(n), "t").unwrap_err();
            let why = ue4m3_to_f32_half(byte).unwrap_err();
            assert!(
                matches!(&e, Error::Scale { name, row: 0, group: 6, source }
                    if name == "t.weight_scale" && *source == why),
                "{e:?}"
            );
            assert!(e.to_string().contains("row 0 group 6"), "{e}");
        }
    }

    /// Each malformed triple and stack is refused by name.
    #[test]
    fn malformed_triples_and_stacks_are_refused_by_name() {
        let one = 1.0f32.to_le_bytes();
        let nan = f32::NAN.to_le_bytes();
        let inf = f32::INFINITY.to_le_bytes();
        let neg_inf = f32::NEG_INFINITY.to_le_bytes();
        let two = [0u8; 8];
        let codes = [0u8; 48];
        let s3 = [0x38u8; 6];
        let s4 = [0x38u8; 4];
        let shape = |list: &[(&str, &str, &[usize], &[u8])], name: &str| {
            let st = Safetensors::parse(write(list)).unwrap();
            let e = lin(|n| st.raw(n), "t").unwrap_err();
            assert!(
                matches!(&e, Error::Shape { name: n, .. } if n == name),
                "{e:?}"
            );
        };
        // k = 96 is not a multiple of 64.
        shape(
            &[
                ("t.weight", "U8", &[1, 48], &codes),
                ("t.weight_scale", "F8_E4M3", &[1, 6], &s3),
                ("t.weight_scale_2", "F32", &[], &one),
            ],
            "t.weight",
        );
        // The scale's groups do not match the weight's.
        shape(
            &[
                ("t.weight", "U8", &[1, 32], &codes[..32]),
                ("t.weight_scale", "F8_E4M3", &[2, 2], &s4),
                ("t.weight_scale_2", "F32", &[], &one),
            ],
            "t.weight_scale",
        );
        // Two tensor scales, and one that is NaN.
        for (shape2, bytes) in [
            (&[2][..], &two[..]),
            (&[][..], &nan[..]),
            (&[], &inf),
            (&[], &neg_inf),
        ] {
            shape(
                &[
                    ("t.weight", "U8", &[1, 32], &codes[..32]),
                    ("t.weight_scale", "F8_E4M3", &[1, 4], &s4),
                    ("t.weight_scale_2", "F32", shape2, bytes),
                ],
                "t.weight_scale_2",
            );
        }
        // A width whose k = 2 · (k/2) overflows, zero rows so the file holds no bytes.
        shape(
            &[
                ("t.weight", "U8", &[0, usize::MAX / 2 + 33], &[]),
                ("t.weight_scale", "F8_E4M3", &[0, 4], &[]),
                ("t.weight_scale_2", "F32", &[], &one),
            ],
            "t.weight",
        );
        // A lookup's tensors are checked as the file's are: bytes short of or beyond the
        // shape, and the overflowing width.
        let lookup = |list: &[(&str, Dtype, &[usize], &[u8])], name: &str| {
            let e = lin(
                |n| {
                    list.iter()
                        .find(|t| t.0 == n)
                        .map(|&(_, dtype, shape, bytes)| Raw {
                            dtype,
                            shape,
                            bytes,
                        })
                        .ok_or_else(|| safetensors::Error::Missing(n.into()))
                },
                "t",
            )
            .unwrap_err();
            assert!(
                matches!(&e, Error::Shape { name: n, .. } if n == name),
                "{e:?}"
            );
        };
        let s8 = [0x38u8; 8];
        for (wshape, w, sshape, s, name) in [
            (&[2, 32][..], &codes[..32], &[2, 4][..], &s8[..], "t.weight"),
            (&[1, 32], &codes[..], &[1, 4], &s4, "t.weight"),
            (&[1, 32], &codes[..32], &[1, 4], &s4[..3], "t.weight_scale"),
            (&[1, 32], &codes[..32], &[1, 4], &s8, "t.weight_scale"),
            (&[0, usize::MAX / 2 + 33], &[], &[0, 4], &[], "t.weight"),
        ] {
            lookup(
                &[
                    ("t.weight", Dtype::U8, wshape, w),
                    ("t.weight_scale", Dtype::F8E4M3, sshape, s),
                    ("t.weight_scale_2", Dtype::F32, &[], &one),
                ],
                name,
            );
        }
        // A weight of another dtype, and a missing scale.
        let st =
            Safetensors::parse(write(&[("t.weight", "BF16", &[1, 16], &codes[..32])])).unwrap();
        let e = lin(|n| st.raw(n), "t").unwrap_err();
        assert!(
            matches!(
                &e,
                Error::Safetensors(safetensors::Error::Kind {
                    have: "BF16",
                    want: "U8",
                    ..
                })
            ),
            "{e:?}"
        );
        let st = Safetensors::parse(write(&[("t.weight", "U8", &[1, 32], &codes[..32])])).unwrap();
        let e = lin(|n| st.raw(n), "t").unwrap_err();
        assert!(
            matches!(&e, Error::Safetensors(safetensors::Error::Missing(n)) if n == "t.weight_scale"),
            "{e:?}"
        );
        // A stack of no expert, one given more experts than it holds, and one whose second
        // expert has other rows.
        let st = fixture();
        let none: [&str; 0] = [];
        assert!(matches!(
            stack(|n| st.raw(n), &none),
            Err(Error::Shape { what, .. }) if what == "no expert"
        ));
        let owned: Vec<_> = STEMS.iter().map(|s| own(s)).collect();
        let two = sources(&owned);
        let mut full = Stack::of(Format::Nvfp4, Use::Matrix(Plain::F32), 1).unwrap();
        full.push(|n| st.raw(n), two[0]).unwrap();
        let e = full.push(|n| st.raw(n), two[1]).unwrap_err();
        assert!(
            matches!(&e, Error::Shape { name, what }
                if name == two[1].0 && what == "more experts than the stack holds"),
            "{e:?}"
        );
        let e = stack(|n| st.raw(n), &[STEMS[0], "synthetic"]).unwrap_err();
        assert!(
            matches!(&e, Error::Format { name, .. } if name == "synthetic.weight"),
            "{e:?}"
        );
    }

    // MLX's affine tensors pinned from real mx.quantize output: pip mlx 0.32.1,
    // mx.quantize(mx.array(w).astype(mx.bfloat16), group_size=64, bits=4|8, mode="affine") over
    // an LCG weight (x = (1103515245·x + 12345) mod 2^31, value ((x >> 7) mod 2000 − 1000) / 347)
    // of shape [2, 2, 128] at 4 bits (seed 1, the group [1, 1, 64..128] set to 0.5) and of shape
    // [2, 128] at 8 bits (seed 7). The words are the returned `.weight` (LE U32), the scales and
    // biases its `.scales` and `.biases` BF16 bits; each digest is the sha256 of one row of
    // mx.dequantize's BF16 bits, little-endian.
    const A4_WORDS: [u32; 64] = [
        0x946c0ec6, 0xc56763c9, 0x4289ecff, 0x9d92efff, 0x45ccc1b1, 0x9bf463b2, 0x9a65574f,
        0x2a441f4c, 0xa491e959, 0x996d236f, 0xa7bc5dc0, 0x9bed53c4, 0x53fd6ddb, 0xf89732d0,
        0xdf0b3742, 0xc67148af, 0x38073bc4, 0x0adb4b8c, 0x6844a6af, 0x40e5dbc8, 0xfd3e3e64,
        0x8f218d16, 0xf595c059, 0x804744e1, 0x0a8df6cf, 0x19f362c0, 0xa11e74e2, 0xf07a38f2,
        0xb73b34f3, 0xd1ffd209, 0x32e8accd, 0xefb0fdf3, 0xcb0e57d5, 0x6f88f6e5, 0x774e686d,
        0xa6f89634, 0x79277ba2, 0x54034690, 0x2625154a, 0x219bc354, 0x5b8afd59, 0xd065e714,
        0x3d6a6410, 0x8f97f31a, 0x8afc2c87, 0x6b70099f, 0xa7db1037, 0x7b74ba92, 0xfe9bb188,
        0x58f205ec, 0x832685f6, 0x11027aef, 0xfdf92c66, 0x798e387c, 0xf5d69283, 0xee82339c,
        0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
        0x00000000,
    ];
    const A4_SCALES: [u16; 8] = [
        0xbeb7, 0x3eb8, 0x3eb7, 0xbeb8, 0x3eb7, 0xbeb7, 0x3eb7, 0xb3d7,
    ];
    const A4_BIASES: [u16; 8] = [
        0x4037, 0xc038, 0xc037, 0x4038, 0xc037, 0x4037, 0xc037, 0x3f00,
    ];
    const A4_MX_DIGEST: [&str; 4] = [
        "0417c7b34c970c2ba060f7011aa1a7e250bd0ede7f2f5960beabd00f8302b414",
        "6249d447b1f4296685ff5575ac796a2a9f840bb117b6f3d339df8baacf260840",
        "d5e06430d99f199d7d20f8bf1096d64b6f50c40686c80b8b963f1dbec393d717",
        "2b09087daaac4e01a3391020f72abc73b9b2af3eb4c88b61f97e797590d2739e",
    ];
    const A8_WORDS: [u32; 64] = [
        0x4cb99788, 0x871c6df1, 0x076e3fd5, 0x50142382, 0x2e745e87, 0x8ab36463, 0xf129232b,
        0x01e1a280, 0xb2c45d77, 0x55ba5e7f, 0xff01bdb1, 0x4ee02145, 0xb4c8e1b1, 0x07eea016,
        0xfc603841, 0x0400214f, 0x9dbd8db9, 0x114ef704, 0x5f4766ce, 0x468f81a8, 0x316bffb2,
        0x00c5041a, 0x5f4f2dfc, 0xaf23be1d, 0xd7d88d44, 0x0599ece2, 0x42417f72, 0x9acc1e63,
        0x3dd3f16e, 0x8406f518, 0x2afdba6f, 0x84e6b9dd, 0x05e2cd3f, 0x2352be55, 0x60b9a94c,
        0xeed9618a, 0xff8eb398, 0x98c73036, 0xb78ac6a8, 0x3258f0d2, 0x40d80114, 0xb800ed2f,
        0x6682fd22, 0xd0dcb7c2, 0x9d01ff2f, 0x25c41676, 0x7b27e9e7, 0x8d699a39, 0x361b9008,
        0xd218ffb3, 0x94b5b8db, 0x74ef2331, 0x559a2532, 0x7480000a, 0xa1976227, 0x18b03a6c,
        0xe6577cb2, 0xbdd034fd, 0x3e6d0852, 0xe583c776, 0xa6a98392, 0xbb57d6ed, 0xb375cf10,
        0x1dcdd559,
    ];
    const A8_SCALES: [u16; 4] = [0xbcb0, 0x3cb3, 0x3cb7, 0xbcb8];
    const A8_BIASES: [u16; 4] = [0x4030, 0xc034, 0xc038, 0x4038];
    const A8_MX_DIGEST: [&str; 2] = [
        "7258079ebf93ca8ca99fb88b030d5036502e6f69d0bf04fecbb0413b6124b4c4",
        "dc7d770fbd8223c174e07e764ae391204e6faa7901980d3efa7ff2459c0f8461",
    ];

    /// The tensor `m` of an MLX checkpoint: its weight of `shape` (U32 words), its scales and its
    /// biases over the weight's rows and groups, and its place in the plan.
    fn mlx(
        bits: usize,
        shape: &[usize],
        planes: (&[u32], &[u16], &[u16]),
    ) -> (Safetensors, Placed) {
        mlx_stored("BF16", bits, shape, planes)
    }

    /// [`mlx`] with the scales and biases stored as `dtype` ("BF16" or "F16") and placed in the
    /// format the plan gives that dtype.
    fn mlx_stored(
        dtype: &str,
        bits: usize,
        shape: &[usize],
        (words, scales, biases): (&[u32], &[u16], &[u16]),
    ) -> (Safetensors, Placed) {
        let (&packed, rows) = shape.split_last().unwrap();
        let mut grid = rows.to_vec();
        grid.push(packed * 32 / bits / 64);
        let le = |v: &[u16]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let words: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let st = Safetensors::parse(write(&[
            ("m.weight", "U32", shape, &words),
            ("m.scales", dtype, &grid, &le(scales)),
            ("m.biases", dtype, &grid, &le(biases)),
        ]))
        .unwrap();
        let place = Placed {
            format: match dtype {
                "F16" => Format::MlxAffineF16 { bits, group: 64 },
                _ => Format::MlxAffine { bits, group: 64 },
            },
            companions: vec!["m.scales".into(), "m.biases".into()],
        };
        (st, place)
    }

    /// The values of the pinned groups by MLX's rule, read from the pinned words and pair and not
    /// from any block: code `i` of a group is the `bits` bits at `bits · (i mod per)` of word
    /// `i / per`, `per` codes a word, and the value is `s · code + b` in f32.
    fn mlx_rule(bits: usize, words: &[u32], scales: &[u16], biases: &[u16]) -> Vec<f32> {
        mlx_rule_with(bf16_bits_to_f32, bits, words, scales, biases)
    }

    /// [`mlx_rule`] with the scale and bias widened by `widen`.
    fn mlx_rule_with(
        widen: fn(u16) -> f32,
        bits: usize,
        words: &[u32],
        scales: &[u16],
        biases: &[u16],
    ) -> Vec<f32> {
        let per = 32 / bits;
        words
            .chunks(64 / per)
            .zip(scales.iter().zip(biases))
            .flat_map(|(group, (&s, &b))| {
                let (s, b) = (widen(s), widen(b));
                (0..64).map(move |i| {
                    let code = (group[i / per] >> (bits * (i % per))) & ((1 << bits) - 1);
                    s * code as f32 + b
                })
            })
            .collect()
    }

    /// An MLX tensor repacked into GGUF's block decodes, row by row, to the values of MLX's own
    /// rule bit for bit and, rounded once to BF16, to what `mx.dequantize` returned; a stack is
    /// one tensor `[k, rows, n_expert]` whose first expert is the matrix of that expert alone.
    /// A group's scale and bias swapped, or a word moved, changes a value.
    ///
    /// FAIL-first: writing each group's bias before its scale in `mlx_affine` is red here.
    #[test]
    fn mlx_tensors_repack_to_the_mx_quantize_rule() {
        let role = Use::Matrix(Plain::Q8_0);
        let a4 = (&A4_WORDS[..], &A4_SCALES[..], &A4_BIASES[..]);
        let a8 = (&A8_WORDS[..], &A8_SCALES[..], &A8_BIASES[..]);
        let cases: [(usize, &[usize], GgmlType, _, &[&str]); 2] = [
            (4, &[2, 2, 16], GgmlType::MLX_A4, a4, &A4_MX_DIGEST),
            (8, &[2, 32], GgmlType::MLX_A8, a8, &A8_MX_DIGEST),
        ];
        for (bits, shape, ty, planes, digests) in cases {
            let (st, place) = mlx(bits, shape, planes);
            let n = normalize(|n| st.raw(n), &[("m.weight", &place)], role).unwrap();
            let block = ty.type_size().unwrap() as usize;
            let mut dims = vec![128u64];
            dims.extend(shape[..shape.len() - 1].iter().rev().map(|&d| d as u64));
            assert_eq!(n.type_id, ty.as_u32(), "{ty}");
            assert_eq!(n.dims, dims, "{ty}");
            assert!(n.scale.is_empty(), "{ty}");
            assert_eq!(n.bytes.len(), digests.len() * 2 * block, "{ty}");
            let want = mlx_rule(bits, planes.0, planes.1, planes.2);
            for (row, digest) in digests.iter().enumerate() {
                let mut v = vec![0.0f32; 128];
                dequant_row(ty, &n.bytes[row * 2 * block..][..2 * block], &mut v).unwrap();
                for (i, (got, want)) in v.iter().zip(&want[row * 128..]).enumerate() {
                    assert_eq!(got.to_bits(), want.to_bits(), "{ty} row {row} value {i}");
                }
                let bf16: Vec<u8> = v
                    .iter()
                    .flat_map(|&x| fp32_to_bf16_bits(x).to_le_bytes())
                    .collect();
                assert_eq!(
                    format!("{:x}", Sha256::digest(&bf16)),
                    *digest,
                    "{ty} row {row}: mx.dequantize's BF16"
                );
            }
        }
        let (st, place) = mlx(4, &[2, 2, 16], a4);
        let stack = normalize(|n| st.raw(n), &[("m.weight", &place)], role).unwrap();
        let first = (&A4_WORDS[..32], &A4_SCALES[..4], &A4_BIASES[..4]);
        let (st, place) = mlx(4, &[2, 16], first);
        let alone = normalize(|n| st.raw(n), &[("m.weight", &place)], role).unwrap();
        assert_eq!(alone.dims, [128, 2]);
        assert_eq!(alone.bytes, stack.bytes[..alone.bytes.len()]);
    }

    /// An MLX tensor whose scales and biases are F16 repacks into the F16-pair block types
    /// (MLX_A4H, MLX_A8H): each group's words as stored, then its F16 scale bits and its F16 bias
    /// bits as stored, none rounded; the blocks decode to `s·q + b` with `s` and `b` widened from
    /// F16 bits (the pinned words under hand-picked pairs: 0.25, 1, 2, 0.5 over -0.5, 0, -1, 0.25).
    /// F16 companions of a weight placed as BF16 ones, and the other way round, are refused by
    /// name, as is a group whose F16 scale is NaN.
    ///
    /// FAIL-first: placing an F16 weight as MLX_A4 and MLX_A8 (`Format::card_type`), or reading
    /// the pair as BF16 bits in this rule, is red here.
    #[test]
    fn mlx_f16_tensors_repack_to_the_f16_block_types() {
        let role = Use::Matrix(Plain::Q8_0);
        let scales = [
            0x3400u16, 0x3c00, 0x4000, 0x3800, 0x3400, 0x3c00, 0x4000, 0x3800,
        ];
        let biases = [
            0xb800u16, 0x0000, 0xbc00, 0x3400, 0xb800, 0x0000, 0xbc00, 0x3400,
        ];
        let a4 = (&A4_WORDS[..], &scales[..], &biases[..]);
        let a8 = (&A8_WORDS[..], &scales[..4], &biases[..4]);
        let cases: [(usize, &[usize], GgmlType, _); 2] = [
            (4, &[2, 2, 16], GgmlType::MLX_A4H, a4),
            (8, &[2, 32], GgmlType::MLX_A8H, a8),
        ];
        for (bits, shape, ty, planes) in cases {
            let (st, place) = mlx_stored("F16", bits, shape, planes);
            let n = normalize(|n| st.raw(n), &[("m.weight", &place)], role).unwrap();
            let block = ty.type_size().unwrap() as usize;
            assert_eq!(n.type_id, ty.as_u32(), "{ty}");
            assert_eq!(n.bytes.len(), planes.1.len() * block, "{ty}");
            for (g, blk) in n.bytes.chunks_exact(block).enumerate() {
                assert_eq!(
                    blk[block - 4..block - 2],
                    planes.1[g].to_le_bytes(),
                    "{ty} {g}"
                );
                assert_eq!(blk[block - 2..], planes.2[g].to_le_bytes(), "{ty} {g}");
            }
            let want = mlx_rule_with(half_to_f32, bits, planes.0, planes.1, planes.2);
            let mut got = vec![0.0f32; want.len()];
            dequant_row(ty, &n.bytes, &mut got).unwrap();
            for (i, (got, want)) in got.iter().zip(&want).enumerate() {
                assert_eq!(got.to_bits(), want.to_bits(), "{ty} value {i}");
            }
            // Stored as BF16 under an F16 place, and the other way round.
            let (st, _) = mlx_stored("BF16", bits, shape, planes);
            let e = normalize(|n| st.raw(n), &[("m.weight", &place)], role)
                .unwrap_err()
                .to_string();
            assert!(e.contains("m.scales") && e.contains("BF16"), "{e}");
            let (st, place) = mlx_stored("F16", bits, shape, planes);
            let bf16_place = Placed {
                format: Format::MlxAffine { bits, group: 64 },
                ..place
            };
            let e = normalize(|n| st.raw(n), &[("m.weight", &bf16_place)], role)
                .unwrap_err()
                .to_string();
            assert!(e.contains("m.scales") && e.contains("F16"), "{e}");
        }
        // A NaN F16 scale in row 0's first group, refused naming the row and the block.
        let mut nan = scales;
        nan[0] = 0x7e00;
        let (st, place) = mlx_stored("F16", 4, &[2, 2, 16], (&A4_WORDS, &nan, &biases));
        let e = normalize(|n| st.raw(n), &[("m.weight", &place)], role)
            .unwrap_err()
            .to_string();
        for want in [
            "m.weight: MLX-affine F16 4-bit group 64",
            "row 0",
            "mlx_a4h: block 0 holds scale bits 0x7e00, not finite",
        ] {
            assert!(e.contains(want), "{e}: missing {want}");
        }
    }

    /// An F16 tensor (a norm gain) is read widened to f32, every value exact (1, -2, the smallest
    /// subnormal 2^-24, F16's largest 65504, zeros of both signs), and no other read has a type
    /// for it: Q8_0, BF16 and a row table are refused by name. A non-finite value is refused by
    /// name too.
    #[test]
    fn f16_tensors_are_read_widened_to_f32_or_refused() {
        let le = |v: &[u16]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let bits = [0x3c00u16, 0xc000, 0x0001, 0x7bff, 0x0000, 0x8000];
        let st = Safetensors::parse(write(&[("g.weight", "F16", &[2, 3], &le(&bits))])).unwrap();
        let place = Placed {
            format: Format::F16,
            companions: vec![],
        };
        let n = normalize(
            |n| st.raw(n),
            &[("g.weight", &place)],
            Use::Matrix(Plain::F32),
        )
        .unwrap();
        assert_eq!(n.type_id, GgmlType::F32.as_u32());
        assert_eq!(n.dims, [3, 2]);
        let got: Vec<f32> = n
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        let want = [1.0f32, -2.0, 2.0f32.powi(-24), 65504.0, 0.0, -0.0];
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "value {i}");
        }
        for role in [
            Use::Matrix(Plain::Q8_0),
            Use::Matrix(Plain::Bf16),
            Use::Q8_0,
            Use::Rows,
        ] {
            assert_eq!(type_of(Format::F16, role), None, "{role:?}");
            let e = normalize(|n| st.raw(n), &[("g.weight", &place)], role)
                .unwrap_err()
                .to_string();
            assert!(
                e.contains("g.weight: F16") && e.contains("has no GGUF type here"),
                "{e}"
            );
        }
        let st = Safetensors::parse(write(&[("g.weight", "F16", &[2], &le(&[0x3c00, 0x7c00]))]))
            .unwrap();
        let e = normalize(
            |n| st.raw(n),
            &[("g.weight", &place)],
            Use::Matrix(Plain::F32),
        )
        .unwrap_err();
        assert!(
            matches!(&e, Error::Shape { name, what }
                if name == "g.weight" && what.contains("non-finite value at 1")),
            "{e:?}"
        );
    }

    /// The table writes an MLX affine tensor as its block type for a matrix role and gives a row
    /// table, a width and a group the blocks do not have no type; the F16-pair format has its own
    /// block types.
    #[test]
    fn mlx_affine_is_written_as_its_block_type() {
        let mlx = |bits, group| Format::MlxAffine { bits, group };
        let half = |bits, group| Format::MlxAffineF16 { bits, group };
        for role in [Plain::Q8_0, Plain::F32, Plain::Bf16] {
            let role = Use::Matrix(role);
            assert_eq!(type_of(mlx(4, 64), role), Some(GgmlType::MLX_A4.as_u32()));
            assert_eq!(type_of(mlx(8, 64), role), Some(GgmlType::MLX_A8.as_u32()));
            assert_eq!(type_of(mlx(3, 64), role), None);
            assert_eq!(type_of(mlx(4, 32), role), None);
            assert_eq!(type_of(half(4, 64), role), Some(GgmlType::MLX_A4H.as_u32()));
            assert_eq!(type_of(half(8, 64), role), Some(GgmlType::MLX_A8H.as_u32()));
            assert_eq!(type_of(half(3, 64), role), None);
            assert_eq!(type_of(half(4, 32), role), None);
        }
        assert_eq!(type_of(mlx(4, 64), Use::Rows), None);
        assert_eq!(type_of(half(4, 64), Use::Rows), None);
    }

    /// An MLX tensor the format does not hold is refused by name: a row that is not whole groups, a
    /// scales or biases tensor of another group count, row count or dtype, a weight of another
    /// dtype or of no row, a missing companion, a group whose scale or bias is not finite or
    /// whose top code leaves f32's range (naming its row and block), a place without its two
    /// companions, a stack of two sources, and a role or a width that has no type.
    #[test]
    fn mlx_tensors_the_format_does_not_hold_are_refused_by_name() {
        let role = Use::Matrix(Plain::Q8_0);
        let place = |bits, companions: &[&str]| Placed {
            format: Format::MlxAffine { bits, group: 64 },
            companions: companions.iter().map(|c| c.to_string()).collect(),
        };
        let both = ["m.scales", "m.biases"];
        let le = |v: &[u16]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        // Two rows of two 4-bit groups: 16 words a row, a pair a group.
        let words = [0x1234_5678u32; 32].map(u32::to_le_bytes).concat();
        let one = le(&[0x3f80; 4]);
        let zero = le(&[0; 4]);
        let run = |tensors: &[(&str, &str, &[usize], &[u8])], place: &Placed, role| {
            let st = Safetensors::parse(write(tensors)).unwrap();
            normalize(|n| st.raw(n), &[("m.weight", place)], role)
                .unwrap_err()
                .to_string()
        };
        let good = place(4, &both);
        let refuse = |tensors: &[(&str, &str, &[usize], &[u8])], want: &[&str]| {
            let e = run(tensors, &good, role);
            for w in want {
                assert!(e.contains(w), "{e}: missing {w}");
            }
        };
        let w = ("m.weight", "U32", &[2, 16][..], &words[..]);
        // 12 words a row are 96 values.
        refuse(
            &[
                ("m.weight", "U32", &[2, 12], &words[..96]),
                ("m.scales", "BF16", &[2, 1], &one[..4]),
                ("m.biases", "BF16", &[2, 1], &zero[..4]),
            ],
            &[
                "m.weight: MLX-affine 4-bit group 64",
                "12 words a row are not whole groups of 64 values",
            ],
        );
        refuse(
            &[
                w,
                ("m.scales", "BF16", &[2, 3], &[0; 12]),
                ("m.biases", "BF16", &[2, 2], &zero),
            ],
            &["m.scales: MLX-affine", "shape [2, 3]", "groups are [2, 2]"],
        );
        refuse(
            &[
                w,
                ("m.scales", "BF16", &[2, 2], &one),
                ("m.biases", "BF16", &[3, 2], &[0; 12]),
            ],
            &["m.biases: MLX-affine", "shape [3, 2]", "groups are [2, 2]"],
        );
        refuse(
            &[
                w,
                ("m.scales", "F32", &[2, 2], &[0; 16]),
                ("m.biases", "BF16", &[2, 2], &zero),
            ],
            &["m.scales", "F32"],
        );
        refuse(
            &[
                ("m.weight", "U8", &[2, 64], &words[..128]),
                ("m.scales", "BF16", &[2, 2], &one),
                ("m.biases", "BF16", &[2, 2], &zero),
            ],
            &["m.weight", "U8"],
        );
        refuse(
            &[
                ("m.weight", "U32", &[16], &words[..64]),
                ("m.scales", "BF16", &[2], &one[..4]),
                ("m.biases", "BF16", &[2], &zero[..4]),
            ],
            &["m.weight", "is not rows of packed words"],
        );
        refuse(
            &[
                ("m.weight", "U32", &[0, 16], &[]),
                ("m.scales", "BF16", &[0, 2], &[]),
                ("m.biases", "BF16", &[0, 2], &[]),
            ],
            &["m.weight", "has a zero dimension"],
        );
        refuse(&[w, ("m.scales", "BF16", &[2, 2], &one)], &["m.biases"]);
        // Row 1's first group has a NaN scale; row 0's second an infinite bias; row 0's first a
        // scale whose top code's product overflows.
        let nan_scale = le(&[0x3f80, 0x3f80, 0x7fc0, 0x3f80]);
        refuse(
            &[
                w,
                ("m.scales", "BF16", &[2, 2], &nan_scale),
                ("m.biases", "BF16", &[2, 2], &zero),
            ],
            &[
                "m.weight: MLX-affine",
                "row 1",
                "block 0 holds scale bits 0x7fc0, not finite",
            ],
        );
        refuse(
            &[
                w,
                ("m.scales", "BF16", &[2, 2], &one),
                ("m.biases", "BF16", &[2, 2], &le(&[0, 0x7f80, 0, 0])),
            ],
            &["row 0", "block 1 holds bias bits 0x7f80, not finite"],
        );
        refuse(
            &[
                w,
                (
                    "m.scales",
                    "BF16",
                    &[2, 2],
                    &le(&[0x7f7f, 0x3f80, 0x3f80, 0x3f80]),
                ),
                ("m.biases", "BF16", &[2, 2], &zero),
            ],
            &["row 0", "a value times it leaves f32's range"],
        );
        let ok = [
            w,
            ("m.scales", "BF16", &[2, 2], &one[..]),
            ("m.biases", "BF16", &[2, 2], &zero[..]),
        ];
        let e = run(&ok, &place(4, &["m.scales"]), role);
        assert!(e.contains("not a scales and a biases tensor"), "{e}");
        let e = run(&ok, &good, Use::Rows);
        assert!(
            e.contains("m.weight") && e.contains("has no GGUF type here"),
            "{e}"
        );
        let e = run(&ok, &place(3, &both), role);
        assert!(
            e.contains("MLX-affine 3-bit group 64") && e.contains("has no GGUF type here"),
            "{e}"
        );
        let st = Safetensors::parse(write(&ok)).unwrap();
        let (p0, p1) = (good, place(4, &both));
        let e = normalize(|n| st.raw(n), &[("m.weight", &p0), ("m.weight", &p1)], role)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("in a stack of 2: an MLX stack is one tensor"),
            "{e}"
        );
    }

    /// An MLX weight is read whole through a part: the whole of any dim is the tensor, and a cut
    /// of a dim, which would leave its scales and biases uncut, and a scales tensor that does
    /// not fit the weight are refused by name from the headers.
    #[test]
    fn an_mlx_weight_is_read_whole_through_a_part() {
        let role = Use::Matrix(Plain::Q8_0);
        let (st, place) = mlx(4, &[2, 2, 16], (&A4_WORDS, &A4_SCALES, &A4_BIASES));
        let sources = [("m.weight", &place)];
        let dims = [128u64, 2, 2];
        let whole = normalize(|n| st.raw(n), &sources, role).unwrap();
        for (dim, &extent) in dims.iter().enumerate() {
            let at = (dim, 0..extent);
            check_part(|n| st.raw(n), &sources, role, &dims, at.clone()).unwrap();
            let part = normalize_part(|n| st.raw(n), &sources, role, &dims, at).unwrap();
            assert_eq!(part, whole, "dim {dim}");
        }
        for at in [(0, 0..64), (1, 1..2), (2, 0..1)] {
            let e = check_part(|n| st.raw(n), &sources, role, &dims, at.clone())
                .unwrap_err()
                .to_string();
            assert!(
                e.contains("m.weight: MLX-affine 4-bit group 64")
                    && e.contains("an MLX affine weight is read whole"),
                "{at:?}: {e}"
            );
            assert!(normalize_part(|n| st.raw(n), &sources, role, &dims, at).is_err());
        }
        // A one-row gate the map reads as a vector: dims `[k]` over the stored `[1, words]`.
        let (gate, gate_place) = mlx(
            8,
            &[1, 32],
            (&A8_WORDS[..32], &A8_SCALES[..2], &A8_BIASES[..2]),
        );
        let alone = [("m.weight", &gate_place)];
        let at = (0, 0..128);
        check_part(|n| gate.raw(n), &alone, role, &[128], at.clone()).unwrap();
        assert_eq!(
            normalize_part(|n| gate.raw(n), &alone, role, &[128], at).unwrap(),
            normalize(|n| gate.raw(n), &alone, role).unwrap()
        );
        let st = Safetensors::parse(write(&[
            ("m.weight", "U32", &[2, 2, 16], &[0u8; 256]),
            ("m.scales", "BF16", &[2, 2, 3], &[0u8; 24]),
            ("m.biases", "BF16", &[2, 2, 2], &[0u8; 16]),
        ]))
        .unwrap();
        let e = check_part(|n| st.raw(n), &sources, role, &dims, (0, 0..128))
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("m.scales") && e.contains("groups are [2, 2, 2]"),
            "{e}"
        );
    }

    /// A vector of one stored value a source (a block's mix scalars, `[3]` over three `[1]`
    /// tensors) is planned whole and in parts along its one dim: a part reads the sources it holds,
    /// in source order. Another dim, a source of more than one value and a count other than the
    /// sources' are refused by name. Mutant: the vector arm left out of the plan, so the whole
    /// tensor is refused as a stack.
    #[test]
    fn a_vector_of_scalar_sources_is_planned_by_its_sources() {
        let role = Use::Matrix(Plain::F32);
        let values = [0.5f32, 1.5, -2.0];
        let names = ["b.alpha_pre", "b.alpha_post", "b.alpha_res"];
        let bytes: Vec<[u8; 4]> = values.iter().map(|v| v.to_le_bytes()).collect();
        let st = Safetensors::parse(write(&[
            (names[0], "F32", &[1][..], &bytes[0][..]),
            (names[1], "F32", &[1][..], &bytes[1][..]),
            (names[2], "F32", &[1][..], &bytes[2][..]),
            ("b.pair", "F32", &[2][..], &[0u8; 8][..]),
        ]))
        .unwrap();
        let placed = Placed {
            format: Format::F32,
            companions: vec![],
        };
        let sources: Vec<(&str, &Placed)> = names.iter().map(|n| (*n, &placed)).collect();
        let floats = |n: &Normal| -> Vec<f32> {
            n.bytes
                .chunks(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect()
        };
        let whole = normalize(|n| st.raw(n), &sources, role).unwrap();
        assert_eq!(floats(&whole), values);
        check_part(|n| st.raw(n), &sources, role, &[3], (0, 0..3)).unwrap();
        let all = normalize_part(|n| st.raw(n), &sources, role, &[3], (0, 0..3)).unwrap();
        assert_eq!(all, whole);
        let tail = normalize_part(|n| st.raw(n), &sources, role, &[3], (0, 1..3)).unwrap();
        assert_eq!(floats(&tail), values[1..]);
        let runs = part_runs(|n| st.raw(n), &sources, role, &[3], (0, 1..3)).unwrap();
        let read: Vec<&str> = runs.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(read, names[1..]);
        let refused = |sources: &[(&str, &Placed)], dims: &[u64], at| {
            check_part(|n| st.raw(n), sources, role, dims, at)
                .unwrap_err()
                .to_string()
        };
        let e = refused(&sources, &[3], (1, 0..1));
        assert!(e.contains("dim 1 of a vector of 3 sources"), "{e}");
        let e = refused(&sources, &[4], (0, 0..4));
        assert!(e.contains("[4] are not the dims of a stack of 3"), "{e}");
        let pairs = [
            ("b.pair", &placed),
            ("b.pair", &placed),
            ("b.pair", &placed),
        ];
        let e = refused(&pairs, &[3], (0, 0..3));
        assert!(e.contains("[3] are not the dims of a stack of 3"), "{e}");
    }

    /// One `weight_global_scale` an expert, in the range the real file holds.
    const GLOBALS: [f32; 4] = [8548.7, 16887.3, 4248.1, 18229.9];

    /// The codes and valid UE4M3 scale bytes of expert `e`, `rows` by `k` values.
    fn expert_bytes(e: usize, rows: usize, k: usize) -> (Vec<u8>, Vec<u8>) {
        let codes = (0..rows * k / 2)
            .map(|i| (i * 131 % 251 + e * 71) as u8)
            .collect();
        let scales = (0..rows * k / 16)
            .map(|i| ((i * 29 + e * 13) % 126) as u8)
            .collect();
        (codes, scales)
    }

    /// A safetensors file of the tensors `list`.
    fn file(list: Vec<(String, &str, Vec<usize>, Vec<u8>)>) -> Safetensors {
        let refs: Vec<(&str, &str, &[usize], &[u8])> = list
            .iter()
            .map(|(n, d, s, b)| (n.as_str(), *d, s.as_slice(), b.as_slice()))
            .collect();
        Safetensors::parse(write(&refs)).unwrap()
    }

    /// The compressed-tensors tensors of the experts `c.<e>` of [`GLOBALS`] and the ModelOpt
    /// tensors `m.<e>` that store the same codes and block scales with `weight_scale_2` the f32
    /// reciprocal of the expert's global scale.
    fn twins(rows: usize, k: usize) -> (Safetensors, Safetensors) {
        let (mut ct, mut mo) = (vec![], vec![]);
        for (e, g) in GLOBALS.iter().enumerate() {
            let (codes, scales) = expert_bytes(e, rows, k);
            let (w, s) = (vec![rows, k / 2], vec![rows, k / 16]);
            ct.extend([
                (
                    format!("c.{e}.weight_packed"),
                    "U8",
                    w.clone(),
                    codes.clone(),
                ),
                (
                    format!("c.{e}.weight_scale"),
                    "F8_E4M3",
                    s.clone(),
                    scales.clone(),
                ),
                (
                    format!("c.{e}.weight_global_scale"),
                    "F32",
                    vec![],
                    g.to_le_bytes().to_vec(),
                ),
                (
                    format!("c.{e}.input_global_scale"),
                    "F32",
                    vec![],
                    1.0f32.to_le_bytes().to_vec(),
                ),
            ]);
            mo.extend([
                (format!("m.{e}.weight"), "U8", w, codes),
                (format!("m.{e}.weight_scale"), "F8_E4M3", s, scales),
                (
                    format!("m.{e}.weight_scale_2"),
                    "F32",
                    vec![],
                    (1.0f32 / g).to_le_bytes().to_vec(),
                ),
            ]);
        }
        (file(ct), file(mo))
    }

    /// The place of the compressed-tensors weight `stem`: its block scale, global scale and
    /// input scale.
    fn ct_own(stem: &str) -> (String, Placed) {
        let companions = ["weight_scale", "weight_global_scale", "input_global_scale"]
            .map(|s| format!("{stem}.{s}"));
        (
            format!("{stem}.weight_packed"),
            Placed {
                format: Format::Nvfp4Ct,
                companions: companions.to_vec(),
            },
        )
    }

    /// Compressed-tensors NVFP4 experts normalize to what ModelOpt's NVFP4 of the same codes and
    /// block scales gives with `weight_scale_2 = 1 / g`, bit for bit: a linear and a stack as
    /// matrices, a linear as a row table, and a cut of each by rows and by experts; each
    /// expert's `.scale` is the f32 reciprocal of its own global scale, and every decoded value
    /// is the stored code and block scale divided by the global scale.
    ///
    /// FAIL-first: a `.scale` of `g` instead of `1 / g`, or of the first expert's `1 / g` for
    /// every expert, differs in the `.scale` and the decoded values.
    #[test]
    fn compressed_tensors_nvfp4_normalizes_to_the_modelopt_form_with_the_reciprocal_scale() {
        let (rows, k) = (3, 128);
        let (ct, mo) = twins(rows, k);
        let n = GLOBALS.len();
        let ct_owned: Vec<_> = (0..n).map(|e| ct_own(&format!("c.{e}"))).collect();
        let mo_owned: Vec<_> = (0..n).map(|e| own(&format!("m.{e}"))).collect();
        let (cs, ms) = (sources(&ct_owned), sources(&mo_owned));
        let m = Use::Matrix(Plain::Q8_0);
        let same = |role, c: &[(&str, &Placed)], m: &[(&str, &Placed)]| {
            let a = normalize(|x| ct.raw(x), c, role).unwrap();
            let b = normalize(|x| mo.raw(x), m, role).unwrap();
            assert_eq!(a, b, "{role:?} {:?}", c[0].0);
            a
        };
        let stack = same(m, &cs, &ms);
        assert_eq!(stack.type_id, GgmlType::NVFP4.as_u32());
        assert_eq!(stack.dims, [k as u64, rows as u64, n as u64]);
        for e in 0..n {
            let one = same(m, &cs[e..=e], &ms[e..=e]);
            assert_eq!(one.dims, [k as u64, rows as u64]);
            let rows_of = same(Use::Rows, &cs[e..=e], &ms[e..=e]);
            assert_eq!(rows_of.type_id, GgmlType::NVFP4_ROWS.as_u32());
            assert_eq!(rows_of.scale, one.scale);
            let (scale, name) = nvfp4_rows_scale(&|x| ct.raw(x), cs[e].0, cs[e].1).unwrap();
            assert_eq!(
                (scale, name),
                (one.scale[0], ct_owned[e].1.companions[0].as_str())
            );
        }
        let per = stack.bytes.len() / n;
        for (e, g) in GLOBALS.iter().enumerate() {
            assert_eq!(
                stack.scale[e].to_bits(),
                (1.0f32 / g).to_bits(),
                "expert {e}"
            );
            let (codes, scales) = expert_bytes(e, rows, k);
            let blocks = &stack.bytes[e * per..][..per];
            for (r, row) in blocks.chunks_exact(k / 64 * 36).enumerate() {
                let mut v = vec![0.0f32; k];
                dequant_row(GgmlType::NVFP4, row, &mut v).unwrap();
                for (i, got) in v.iter().enumerate() {
                    // Value `i` is the low nibble of its pair's byte when `i` is even.
                    let byte = codes[r * k / 2 + i / 2];
                    let code = if i % 2 == 0 { byte & 0x0f } else { byte >> 4 };
                    let doubled = fp4_pair(code)[0];
                    let half = ue4m3_to_f32_half(scales[r * k / 16 + i / 16]).unwrap();
                    let want = f64::from(doubled) * f64::from(half) / f64::from(*g);
                    let got = f64::from(*got * stack.scale[e]);
                    assert!(
                        (got - want).abs() <= want.abs() * 3e-7,
                        "expert {e} row {r} value {i}: {got} against {want}"
                    );
                }
            }
        }
        let dims = [k as u64, rows as u64];
        for (role, part) in [(m, (1, 1..3)), (m, (0, 0..64))] {
            let c = normalize_part(|x| ct.raw(x), &cs[..1], role, &dims, part.clone()).unwrap();
            let o = normalize_part(|x| mo.raw(x), &ms[..1], role, &dims, part.clone()).unwrap();
            assert_eq!(c, o, "{part:?}");
        }
        let dims = [k as u64, rows as u64, n as u64];
        let c = normalize_part(|x| ct.raw(x), &cs, m, &dims, (2, 1..3)).unwrap();
        let o = normalize_part(|x| mo.raw(x), &ms, m, &dims, (2, 1..3)).unwrap();
        assert_eq!(c, o);
        assert_eq!(c.scale.len(), 2);
    }

    /// A one-row compressed-tensors weight of `k` values beside the given global and input scales,
    /// each as `(dtype, shape, bytes)`, its place naming both.
    fn ct_triple(
        k: usize,
        global: (&str, &[usize], &[u8]),
        input: (&str, &[usize], &[u8]),
    ) -> (Safetensors, (String, Placed)) {
        let (codes, scales) = expert_bytes(0, 1, k);
        let st = file(vec![
            ("t.weight_packed".into(), "U8", vec![1, k / 2], codes),
            ("t.weight_scale".into(), "F8_E4M3", vec![1, k / 16], scales),
            (
                "t.weight_global_scale".into(),
                global.0,
                global.1.to_vec(),
                global.2.to_vec(),
            ),
            (
                "t.input_global_scale".into(),
                input.0,
                input.1.to_vec(),
                input.2.to_vec(),
            ),
        ]);
        (st, ct_own("t"))
    }

    /// A global scale that is no positive divisor, and an input scale that is no finite positive
    /// F32, are refused by name by every reader of the weight: the normalize of a matrix, a stack
    /// and a row table, the rows' scale and [`input_global_scale`]; any other positive value of
    /// the input scale is accepted and changes nothing.
    ///
    /// FAIL-first: reading the global scale as a multiplier accepts 0 and negative ones;
    /// dropping the input scale's check accepts NaN, 0 and negative ones.
    #[test]
    fn compressed_tensors_scalars_that_are_no_scale_are_refused_by_name() {
        let one = 1.0f32.to_le_bytes();
        let f32_scalar = |v: f32| ("F32", &[][..], v.to_le_bytes().to_vec());
        let build = |global: f32, input: f32| {
            let (g, i) = (f32_scalar(global), f32_scalar(input));
            ct_triple(64, (g.0, g.1, &g.2), (i.0, i.1, &i.2))
        };
        let readers = |st: &Safetensors, w: &(String, Placed)| {
            let get = |n: &str| st.raw(n);
            let src = [(w.0.as_str(), &w.1)];
            let m = Use::Matrix(Plain::Q8_0);
            vec![
                normalize(get, &src, m).map(|_| ()),
                normalize(get, &[src[0], src[0]], m).map(|_| ()),
                normalize(get, &src, Use::Rows).map(|_| ()),
                nvfp4_rows_scale(&get, src[0].0, src[0].1).map(|_| ()),
                input_global_scale(&get, src[0].0, src[0].1).map(|_| ()),
            ]
        };
        let (st, w) = build(2.0, 1.0);
        for r in readers(&st, &w) {
            r.unwrap();
        }
        let get = |n: &str| st.raw(n);
        assert_eq!(input_global_scale(&get, &w.0, &w.1).unwrap(), Some(1.0));
        let (mo, mown) = (fixture(), own(STEMS[0]));
        assert_eq!(
            input_global_scale(&|n| mo.raw(n), &mown.0, &mown.1).unwrap(),
            None
        );

        let base = normalize(get, &[(&w.0, &w.1)], Use::Matrix(Plain::Q8_0)).unwrap();
        for input in [0.25f32, 1e-30, 1e30] {
            let (st, w) = build(2.0, input);
            let n = normalize(|n| st.raw(n), &[(&w.0, &w.1)], Use::Matrix(Plain::Q8_0)).unwrap();
            assert_eq!(n, base, "input scale {input}");
        }
        for (input, shown) in [
            (f32::NAN, "NaN"),
            (f32::INFINITY, "inf"),
            (f32::NEG_INFINITY, "-inf"),
            (0.0, "0"),
            (-0.0, "-0"),
            (-1.0, "-1"),
        ] {
            let (st, w) = build(2.0, input);
            let want =
                format!("input scale t.input_global_scale is {shown}, not a finite positive F32");
            for e in readers(&st, &w) {
                let e = e.unwrap_err().to_string();
                assert!(
                    e.starts_with("t.weight_packed: NVFP4-compressed-tensors input scale"),
                    "{e}"
                );
                assert!(e.contains(&want), "{e}");
            }
        }
        let bf16 = [0x80u8, 0x3f];
        let two_values = [one, one].concat();
        for (dtype, shape, bytes, want) in [
            ("BF16", &[][..], &bf16[..], "is BF16 [], not one F32"),
            ("F32", &[2][..], &two_values[..], "is F32 [2], not one F32"),
        ] {
            let (g, i) = (f32_scalar(2.0), (dtype, shape, bytes));
            let (st, w) = ct_triple(64, (g.0, g.1, &g.2), i);
            for e in readers(&st, &w) {
                let e = e.unwrap_err().to_string();
                assert!(
                    e.contains("t.input_global_scale") && e.contains(want),
                    "{e}"
                );
            }
        }
        for (global, shown, shape_error) in [
            (f32::NAN, "NaN", true),
            (f32::INFINITY, "inf", true),
            (0.0, "0", false),
            (-0.0, "-0", false),
            (-2.0, "-2", false),
            (
                1e-45,
                "0.000000000000000000000000000000000000000000001",
                false,
            ),
        ] {
            let (st, w) = build(global, 1.0);
            for e in readers(&st, &w).into_iter().take(4) {
                let e = e.unwrap_err().to_string();
                assert!(e.contains("t.weight_global_scale"), "{e}");
                if !shape_error {
                    assert!(
                        e.contains(&format!("weight_global_scale t.weight_global_scale is {shown}, not a positive divisor with a finite reciprocal")),
                        "{e}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_vector_stacks_as_a_matrix_of_one_row() {
        let norm: Vec<f32> = (0..32).map(|i| i as f32 * 0.25 - 3.0).collect();
        let proj: Vec<f32> = (0..32).map(|i| 1.0 - i as f32 * 0.125).collect();
        let bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let (n, p) = (bytes(&norm), bytes(&proj));
        let file = write(&[
            ("n.weight", "F32", &[32][..], &n[..]),
            ("p.weight", "F32", &[1, 32], &p),
            ("m.weight", "F32", &[2, 2, 8], &n),
        ]);
        let st = Safetensors::parse(file).unwrap();
        let get = |name: &str| st.raw(name);
        let plain = Placed {
            format: Format::F32,
            companions: vec![],
        };
        let pair = [("n.weight", &plain), ("p.weight", &plain)];
        let stack = normalize(get, &pair, Use::Matrix(Plain::F32)).unwrap();
        assert_eq!(
            (stack.type_id, &stack.dims, &stack.bytes),
            (0, &vec![32, 1, 2], &[&n[..], &p].concat())
        );
        let alone = normalize(get, &pair[..1], Use::Matrix(Plain::F32)).unwrap();
        assert_eq!((&alone.dims, &alone.bytes), (&vec![32], &n));
        let e = normalize(
            get,
            &[("m.weight", &plain), pair[1]],
            Use::Matrix(Plain::F32),
        )
        .unwrap_err();
        assert!(
            e.to_string().contains("m.weight") && e.to_string().contains("not [rows, k] or [k]"),
            "{e}"
        );
    }

    /// The tensors of one official expert stack `s.<stem>` (`weight`, `weight_scale`,
    /// `weight_amax`, `weight_outer_scale_denominator`) over `experts` matrices of `rows` by `k`
    /// NVFP4 values, and the place that lists them.
    fn amax_stack(
        amax: &[f32],
        den: f32,
        rows: usize,
        k: usize,
    ) -> (Safetensors, Placed, Vec<(String, Placed)>) {
        let experts = amax.len();
        let (mut codes, mut scales, mut split) = (vec![], vec![], vec![]);
        for (e, a) in amax.iter().enumerate() {
            let (c, s) = expert_bytes(e, rows, k);
            split.extend([
                (format!("m.{e}.weight"), "U8", vec![rows, k / 2], c.clone()),
                (
                    format!("m.{e}.weight_scale"),
                    "F8_E4M3",
                    vec![rows, k / 16],
                    s.clone(),
                ),
                (
                    format!("m.{e}.weight_scale_2"),
                    "F32",
                    vec![],
                    (a / den).to_le_bytes().to_vec(),
                ),
            ]);
            codes.extend(c);
            scales.extend(s);
        }
        let twins = (0..experts).map(|e| own(&format!("m.{e}"))).collect();
        let mut tensors = split;
        tensors.extend([
            (
                "s.w13_weight".to_string(),
                "U8",
                vec![experts, rows, k / 2],
                codes,
            ),
            (
                "s.w13_weight_scale".to_string(),
                "F8_E4M3",
                vec![experts, rows, k / 16],
                scales,
            ),
            (
                "s.w13_weight_amax".to_string(),
                "F32",
                vec![experts],
                amax.iter().flat_map(|a| a.to_le_bytes()).collect(),
            ),
            (
                "s.w13_weight_outer_scale_denominator".to_string(),
                "F32",
                vec![1],
                den.to_le_bytes().to_vec(),
            ),
        ]);
        let placed = Placed {
            format: Format::Nvfp4Amax,
            companions: ["_scale", "_amax", "_outer_scale_denominator"]
                .map(|s| format!("s.w13_weight{s}"))
                .to_vec(),
        };
        (file(tensors), placed, twins)
    }

    /// The official checkpoint's NVFP4 expert stack (one U8 weight `[experts, rows, k/2]`, one
    /// UE4M3 plane, `amax` an expert and one outer denominator) normalizes to what ModelOpt's
    /// split experts of the same codes and block scales give with `weight_scale_2 = amax / den`:
    /// the same type, dims, blocks and `.scale` bit for bit, `[k, rows, experts]`.
    ///
    /// FAIL-first: a `.scale` of `amax` (the denominator left out) differs in the `.scale`.
    #[test]
    fn stacked_nvfp4_experts_normalize_as_the_split_experts_of_the_same_bytes() {
        let amax = [123.5f32, 4000.25, 17.75];
        let den = 2688.0f32;
        let (rows, k) = (4, 128);
        let (st, placed, twins) = amax_stack(&amax, den, rows, k);
        let role = Use::Matrix(Plain::Q8_0);
        let split = normalize(
            |n| st.raw(n),
            &twins
                .iter()
                .map(|(n, p)| (n.as_str(), p))
                .collect::<Vec<_>>(),
            role,
        )
        .unwrap();
        let stacked = normalize(|n| st.raw(n), &[("s.w13_weight", &placed)], role).unwrap();
        assert_eq!(stacked, split);
        assert_eq!(stacked.type_id, GgmlType::NVFP4.as_u32());
        assert_eq!(stacked.dims, [k as u64, rows as u64, 3]);
        assert_eq!(
            stacked.scale,
            amax.map(|a| a / den),
            "an expert's scale is its amax over the denominator"
        );
        // The stack is read whole: a cut of its rows is refused by name.
        let e = normalize_part(
            |n| st.raw(n),
            &[("s.w13_weight", &placed)],
            role,
            &[k as u64, rows as u64, 3],
            (1, 0..2),
        )
        .unwrap_err()
        .to_string();
        assert!(
            e.contains("s.w13_weight") && e.contains("is read whole"),
            "{e}"
        );
    }

    /// The official checkpoint's MXFP8 expert stack (F8_E4M3 `[experts, rows, k]` and one E8M0
    /// byte a row's 32 values) is the experts written one after another in MXFP8's blocks: its
    /// bytes are each expert's own normalized bytes in order, `[k, rows, experts]`, with no scale
    /// beside it; a plane of 32-row blocks (`[experts, rows/2, k/32]` here) is refused by name.
    ///
    /// FAIL-first: a stack that reads its scales as a 32 by 32 grid refuses the stored plane.
    #[test]
    fn stacked_mxfp8_experts_are_their_experts_one_after_another() {
        let (experts, rows, k) = (3usize, 4usize, 64usize);
        let weights: Vec<u8> = (0..experts * rows * k)
            .map(|i| (i * 37 % 120) as u8)
            .collect();
        let scales: Vec<u8> = (0..experts * rows * k / 32)
            .map(|i| 118 + (i % 7) as u8)
            .collect();
        let mut tensors = vec![
            (
                "s.w2_weight".to_string(),
                "F8_E4M3",
                vec![experts, rows, k],
                weights.clone(),
            ),
            (
                "s.w2_weight_scale".to_string(),
                "U8",
                vec![experts, rows, k / 32],
                scales.clone(),
            ),
        ];
        for e in 0..experts {
            tensors.extend([
                (
                    format!("m.{e}.weight"),
                    "F8_E4M3",
                    vec![rows, k],
                    weights[e * rows * k..][..rows * k].to_vec(),
                ),
                (
                    format!("m.{e}.weight_scale"),
                    "U8",
                    vec![rows, k / 32],
                    scales[e * rows * k / 32..][..rows * k / 32].to_vec(),
                ),
            ]);
        }
        let st = file(tensors);
        let role = Use::Matrix(Plain::Q8_0);
        let placed = Placed {
            format: Format::Mxfp8Stacked,
            companions: vec!["s.w2_weight_scale".into()],
        };
        let stacked = normalize(|n| st.raw(n), &[("s.w2_weight", &placed)], role).unwrap();
        assert_eq!(stacked.type_id, GgmlType::MXFP8.as_u32());
        assert_eq!(stacked.dims, [k as u64, rows as u64, experts as u64]);
        assert!(stacked.scale.is_empty());
        let mut want = vec![];
        for e in 0..experts {
            let p = Placed {
                format: Format::Mxfp8,
                companions: vec![format!("m.{e}.weight_scale")],
            };
            let n = normalize(|n| st.raw(n), &[(&format!("m.{e}.weight"), &p)], role).unwrap();
            assert_eq!(n.dims, [k as u64, rows as u64]);
            want.extend(n.bytes);
        }
        assert_eq!(stacked.bytes, want);
        assert_eq!(want.len(), experts * rows * (k / 32) * 33);
        // The same stack with its plane cut to 32-row blocks.
        let grid = file(vec![
            (
                "s.w2_weight".to_string(),
                "F8_E4M3",
                vec![experts, rows, k],
                weights,
            ),
            (
                "s.w2_weight_scale".to_string(),
                "U8",
                vec![experts, rows / 2, k / 32],
                scales[..experts * rows / 2 * k / 32].to_vec(),
            ),
        ]);
        let e = normalize(|n| grid.raw(n), &[("s.w2_weight", &placed)], role)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("s.w2_weight_scale") && e.contains("[3, 4, 2]"),
            "{e}"
        );
    }

    /// A stack of expert planes ([`Format::Mxfp4Stacked`]: Ergo's `up_proj` `[experts, rows, k/2]`
    /// beside `up_proj_scale` `[experts, rows, k/32]`) is each expert's own 2-D MXFP4 bytes in
    /// order, `[k, rows, experts]`, with no scale beside it; a part along the experts is those
    /// experts' bytes, with the stored runs of both planes. Refused by name: a part under another
    /// dim, two sources, a scale plane of another grid and a scale byte of 255 in expert 2's plane.
    ///
    /// FAIL-first: the expert offset of the codes (`e * codes`) moved to another expert's plane, and
    /// that of the scales (`e * scales`), each reddens the bytes' order. (A stack read as one 2-D
    /// weight of `experts * rows` rows is the same bytes, and never red.)
    #[test]
    fn stacked_mxfp4_experts_are_each_a_2d_mxfp4_weight_in_order() {
        let (experts, rows, k) = (3usize, 4usize, 64usize);
        let codes: Vec<u8> = (0..experts * rows * k / 2)
            .map(|i| (i * 37 % 251) as u8)
            .collect();
        let scales: Vec<u8> = (0..experts * rows * k / 32)
            .map(|i| 118 + (i % 7) as u8)
            .collect();
        let mut tensors = vec![
            (
                "l.up_proj".to_string(),
                "U8",
                vec![experts, rows, k / 2],
                codes.clone(),
            ),
            (
                "l.up_proj_scale".to_string(),
                "U8",
                vec![experts, rows, k / 32],
                scales.clone(),
            ),
        ];
        for e in 0..experts {
            tensors.extend([
                (
                    format!("m.{e}.weight_packed"),
                    "U8",
                    vec![rows, k / 2],
                    codes[e * rows * k / 2..][..rows * k / 2].to_vec(),
                ),
                (
                    format!("m.{e}.weight_scale"),
                    "U8",
                    vec![rows, k / 32],
                    scales[e * rows * k / 32..][..rows * k / 32].to_vec(),
                ),
            ]);
        }
        let st = file(tensors);
        let role = Use::Matrix(Plain::Q8_0);
        let placed = Placed {
            format: Format::Mxfp4Stacked,
            companions: vec!["l.up_proj_scale".into()],
        };
        let stacked = normalize(|n| st.raw(n), &[("l.up_proj", &placed)], role).unwrap();
        assert_eq!(stacked.type_id, GgmlType::MXFP4.as_u32());
        let dims = [k as u64, rows as u64, experts as u64];
        assert_eq!(stacked.dims, dims);
        assert!(stacked.scale.is_empty());
        let mut want = vec![];
        for e in 0..experts {
            let p = Placed {
                format: Format::Mxfp4,
                companions: vec![format!("m.{e}.weight_scale")],
            };
            let n = normalize(
                |n| st.raw(n),
                &[(&format!("m.{e}.weight_packed"), &p)],
                role,
            )
            .unwrap();
            assert_eq!(n.dims, [k as u64, rows as u64]);
            want.extend(n.bytes);
        }
        assert_eq!(stacked.bytes, want);
        assert_eq!(want.len(), experts * rows * (k / 32) * 17);
        // A part along the experts is those experts' bytes, of both planes' stored runs.
        let per = rows * (k / 32) * 17;
        let part = normalize_part(
            |n| st.raw(n),
            &[("l.up_proj", &placed)],
            role,
            &dims,
            (2, 1..3),
        )
        .unwrap();
        assert_eq!(part.bytes, want[per..]);
        assert_eq!(part.dims, [k as u64, rows as u64, 2]);
        let runs = part_runs(
            |n| st.raw(n),
            &[("l.up_proj", &placed)],
            role,
            &dims,
            (2, 1..3),
        )
        .unwrap();
        assert_eq!(
            runs,
            [
                (
                    "l.up_proj".to_string(),
                    std::iter::once((rows * (k / 2)) as u64..(3 * rows * (k / 2)) as u64)
                        .collect::<Vec<_>>()
                ),
                (
                    "l.up_proj_scale".to_string(),
                    std::iter::once((rows * (k / 32)) as u64..(3 * rows * (k / 32)) as u64)
                        .collect::<Vec<_>>()
                ),
            ]
        );
        for at in [(0, 0..32), (1, 0..2), (2, 1..4)] {
            let e = normalize_part(
                |n| st.raw(n),
                &[("l.up_proj", &placed)],
                role,
                &dims,
                at.clone(),
            )
            .unwrap_err()
            .to_string();
            assert!(e.contains("l.up_proj"), "{at:?}: {e}");
            if at.0 != 2 {
                assert!(e.contains("its experts alone in part"), "{at:?}: {e}");
            } else {
                assert!(e.contains("of a stack of 3"), "{at:?}: {e}");
            }
        }
        let two = [("l.up_proj", &placed), ("l.up_proj", &placed)];
        let e = normalize(|n| st.raw(n), &two, role)
            .unwrap_err()
            .to_string();
        assert!(e.contains("one tensor"), "{e}");
        // A scale plane of another grid.
        let grid = file(vec![
            (
                "l.up_proj".to_string(),
                "U8",
                vec![experts, rows, k / 2],
                codes.clone(),
            ),
            (
                "l.up_proj_scale".to_string(),
                "U8",
                vec![experts, rows / 2, k / 32],
                scales[..experts * rows / 2 * k / 32].to_vec(),
            ),
        ]);
        let e = normalize(|n| grid.raw(n), &[("l.up_proj", &placed)], role)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("l.up_proj_scale") && e.contains("not one E8M0 scale"),
            "{e}"
        );
        // A scale byte of 255 in expert 2's plane.
        let bad_codes = codes;
        let mut bad_scales = scales;
        bad_scales[2 * rows * k / 32] = 255;
        let bad = file(vec![
            (
                "l.up_proj".to_string(),
                "U8",
                vec![experts, rows, k / 2],
                bad_codes,
            ),
            (
                "l.up_proj_scale".to_string(),
                "U8",
                vec![experts, rows, k / 32],
                bad_scales,
            ),
        ]);
        let e = normalize(|n| bad.raw(n), &[("l.up_proj", &placed)], role)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("l.up_proj") && e.contains("expert 2: row 0 block 0: scale byte 0xff"),
            "{e}"
        );
    }

    /// An expert stack with an `amax` that is not one finite positive value an expert, a
    /// denominator that is not one, a place that lists too few planes, and a source that is not
    /// one tensor, is refused by name.
    #[test]
    fn malformed_expert_stacks_are_refused_by_name() {
        let role = Use::Matrix(Plain::Q8_0);
        let (st, placed, _) = amax_stack(&[1.0, 0.0, 2.0], 2688.0, 2, 64);
        let e = normalize(|n| st.raw(n), &[("s.w13_weight", &placed)], role)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("s.w13_weight_amax") && e.contains("not a finite positive value"),
            "{e}"
        );
        let (st, placed, _) = amax_stack(&[1.0, 2.0], f32::NAN, 2, 64);
        let e = normalize(|n| st.raw(n), &[("s.w13_weight", &placed)], role)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("s.w13_weight_outer_scale_denominator") && e.contains("holds NaN"),
            "{e}"
        );
        let (st, mut placed, _) = amax_stack(&[1.0, 2.0], 2688.0, 2, 64);
        placed.companions.pop();
        let e = normalize(|n| st.raw(n), &[("s.w13_weight", &placed)], role)
            .unwrap_err()
            .to_string();
        assert!(e.contains("not the 3 planes of its format"), "{e}");
        placed.companions = vec![];
        let two = [("s.w13_weight", &placed), ("s.w13_weight", &placed)];
        let e = normalize(|n| st.raw(n), &two, role)
            .unwrap_err()
            .to_string();
        assert!(e.contains("one tensor"), "{e}");
    }
}

/// [`Use::Mxfp8Scaled`]: a BF16 master weight under an F32 power-of-two `qscale_weight`, written
/// as MXFP8 blocks the way the checkpoint's own loader rounds it.
#[cfg(test)]
mod mxfp8_scaled_tests {
    use gguf::quant::fp32_to_bf16_bits;
    use safetensors::{Safetensors, write};

    use super::*;

    /// The value of the E4M3 byte `b` (`float8_e4m3fn`: S.EEEE.MMM, bias 7, no infinity; the byte
    /// S.1111.111 is NaN and not asked for).
    fn e4m3_value(b: u8) -> f64 {
        let (exp, man) = (i32::from(b >> 3 & 0xf), f64::from(b & 7));
        if exp == 0 {
            man / 8.0 * 2f64.powi(-6)
        } else {
            (1.0 + man / 8.0) * 2f64.powi(exp - 7)
        }
    }

    /// The byte of `x` found by brute force: the nearest of the 127 finite magnitudes, a tie to
    /// the even one, the sign by its bit.
    fn nearest(x: f64) -> u8 {
        let a = x.abs();
        let (mut best, mut gap) = (0u8, f64::MAX);
        for b in 0..=0x7eu8 {
            let d = (e4m3_value(b) - a).abs();
            if d < gap || (d == gap && b % 2 == 0) {
                (best, gap) = (b, d);
            }
        }
        best | if x.is_sign_negative() { 0x80 } else { 0 }
    }

    /// `e4m3_rne` is the nearest E4M3 value with ties to even: on every BF16 value up to 448 (the
    /// values a master weight is made of), on both sides of every midpoint between two
    /// neighbours, and on the midpoints themselves, which are the ties. Mutant: the
    /// `(a >> 20) & 1` of the rounding dropped (ties go up, not to even).
    #[test]
    fn e4m3_rne_is_the_nearest_value_with_ties_to_even() {
        let mut checked = 0u32;
        let mut check = |x: f32| {
            assert_eq!(
                e4m3_rne(x),
                nearest(f64::from(x)),
                "{x:e} ({:#010x})",
                x.to_bits()
            );
            checked += 1;
        };
        for bits in 0..=u16::MAX {
            let x = f32::from_bits(u32::from(bits) << 16);
            if x.is_finite() && x.abs() <= 448.0 {
                check(x);
            }
        }
        for b in 0..0x7eu8 {
            let mid = ((e4m3_value(b) + e4m3_value(b + 1)) / 2.0) as f32;
            for x in [
                mid,
                f32::from_bits(mid.to_bits() - 1),
                f32::from_bits(mid.to_bits() + 1),
            ] {
                check(x);
                check(-x);
            }
        }
        check(448.0);
        check(-448.0);
        check(f32::from_bits(448.0f32.to_bits() - 1));
        // 65,536 patterns less the infinities, NaNs and the values past 448, and 6 values at each
        // of the 126 midpoints, and four more.
        assert!(checked > 30_000, "{checked}");
        // The smallest subnormal, its half (a tie to the even zero) and just past it.
        assert_eq!(e4m3_rne(2f32.powi(-9)), 0x01);
        assert_eq!(e4m3_rne(2f32.powi(-10)), 0x00);
        assert_eq!(e4m3_rne(f32::from_bits(2f32.powi(-10).to_bits() + 1)), 0x01);
        assert_eq!(e4m3_rne(-0.0), 0x80);
    }

    /// The BF16 bytes of `values`.
    fn bf16(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|&v| fp32_to_bf16_bits(v).to_le_bytes())
            .collect()
    }

    fn f32s(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// 2 rows of 64 values: the blocks' scales 2^-8, 2^3, 2^-10 and 2^-7, the values a pseudo-random
    /// spread over `[-448, 448]` times its block's scale, BF16-rounded.
    fn matrix() -> (Vec<f32>, Vec<f32>) {
        let scales = vec![2f32.powi(-8), 2f32.powi(3), 2f32.powi(-10), 2f32.powi(-7)];
        let mut state = 0x9e37_79b9u32;
        let mut weights = Vec::new();
        for scale in &scales {
            for _ in 0..32 {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let unit = (state >> 8) as f32 / (1 << 24) as f32 * 2.0 - 1.0;
                weights.push(unit * 448.0 * scale);
            }
        }
        // One block holds the extreme values themselves.
        weights[0] = 448.0 * scales[0];
        weights[1] = -448.0 * scales[0];
        (weights, scales)
    }

    fn store(weight: &[u8], w_shape: &[usize], scale: &[u8], s_shape: &[usize]) -> Safetensors {
        Safetensors::parse(write(&[
            ("m.weight", "BF16", w_shape, weight),
            ("m.qscale_weight", "F32", s_shape, scale),
        ]))
        .unwrap()
    }

    fn placed() -> Placed {
        Placed {
            format: Format::Bf16,
            companions: vec!["m.qscale_weight".to_string()],
        }
    }

    /// The expected blocks of `matrix()`: per block the scale's exponent byte, then the brute-force
    /// nearest byte of each BF16 value over its scale.
    fn expected(
        weights: &[f32],
        scales: &[f32],
        blocks: std::ops::Range<usize>,
        rows: usize,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        for row in 0..rows {
            for block in blocks.clone() {
                let scale = scales[row * 2 + block];
                out.push((scale.to_bits() >> 23) as u8);
                for v in &weights[row * 64 + block * 32..][..32] {
                    let master = f32::from_bits(u32::from(fp32_to_bf16_bits(*v)) << 16);
                    out.push(nearest(f64::from(master) / f64::from(scale)));
                }
            }
        }
        out
    }

    /// `mxfp6_fit` by the definition, a block at a time: each of three powers of two from the
    /// smallest that keeps the block's largest value at or below 7.5, every value at the nearest of
    /// E2M3's 32 magnitudes under it (ties to the even one), and of the three the scale of least
    /// squared error, the largest on a tie. The bytes decode to those values.
    ///
    /// FAIL-first: with [`E2M3_SCALES`] 1 the blocks of one large value and 31 small ones differ,
    /// and with the tie rule dropped from `e2m3_rne` the half-way values do.
    #[test]
    fn mxfp6_fit_is_the_least_error_e2m3_block() {
        let grid: Vec<f64> = (0..32u32)
            .map(|c| match c >> 3 {
                0 => f64::from(c) / 8.0,
                e => (1.0 + f64::from(c & 7) / 8.0) * 2f64.powi(e as i32 - 1),
            })
            .collect();
        let want = |b: &[f32]| -> Vec<f32> {
            let max = b.iter().fold(0.0f64, |m, v| m.max(f64::from(v.abs())));
            let mut first = -126;
            while max > 7.5 * 2f64.powi(first) {
                first += 1;
            }
            let mut best = (f64::INFINITY, vec![]);
            for exp in [first, first - 1, first - 2] {
                let scale = 2f64.powi(exp.max(-126));
                let mut err = 0.0;
                let held: Vec<f32> = b
                    .iter()
                    .map(|&v| {
                        let q = f64::from(v.abs()) / scale;
                        let at = (0..32)
                            .min_by(|&i, &j| {
                                let off = |c: usize| (grid[c] - q).abs();
                                off(i).total_cmp(&off(j)).then((i & 1).cmp(&(j & 1)))
                            })
                            .unwrap();
                        err += (grid[at] * scale - f64::from(v.abs())).powi(2);
                        ((grid[at] * scale) as f32).copysign(v)
                    })
                    .collect();
                if err < best.0 {
                    best = (err, held);
                }
            }
            best.1
        };
        let mut z = 7u32;
        let mut next = move || {
            z = z.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            z ^ (z >> 13)
        };
        // Stored weights are BF16: values of 8 significant bits, here over a span of exponents a
        // block, with a large one among small ones, halves of the grid's steps and a zero block.
        let mut values = Vec::new();
        for block in 0..512u32 {
            let span = 1 + block % 9;
            for i in 0..32 {
                let r = next();
                let exp = 100 + block % 40 - (r >> 8) % span;
                let v = f32::from_bits((r & 1) << 31 | exp << 23 | (r >> 16 & 0x7f) << 16);
                values.push(match block % 16 {
                    3 if i == 5 => v * 64.0,
                    7 => (i as f32 - 16.0) / 16.0,
                    11 => 0.0,
                    _ => v,
                });
            }
        }
        let mut bytes = vec![0u8; values.len() / 512 * MXFP6_BYTES];
        let groups = values.as_chunks::<512>().0;
        for (g, o) in groups.iter().zip(bytes.as_chunks_mut::<MXFP6_BYTES>().0) {
            mxfp6_fit(g, o).unwrap();
        }
        let mut got = vec![0f32; values.len()];
        dequant_row(GgmlType::MXFP6, &bytes, &mut got).unwrap();
        for (b, (v, g)) in values.chunks(32).zip(got.chunks(32)).enumerate() {
            let want = want(v);
            assert!(
                g.iter().zip(&want).all(|(g, w)| g.to_bits() == w.to_bits()),
                "block {b} {v:?}:\n{g:?}\n{want:?}"
            );
        }
        let mut huge = [0f32; 512];
        huge[40] = 3.0e38;
        assert_eq!(mxfp6_fit(&huge, &mut [0; MXFP6_BYTES]), Err(1));
    }

    /// A tensor's records are the ones its groups fit to alone, however many threads fit it and in whichever
    /// stored type, and the group named is the first refused, counted over the tensor.
    ///
    /// FAIL-first: with a run's groups counted from the run's own first, the values of the later runs are the
    /// first run's and the named group is off by the run.
    #[test]
    fn a_fit_over_threads_is_the_fit_of_each_group() {
        // Three widening steps and a part of one, no two groups alike.
        let groups = 3 * FIT_STEP / 512 + 5;
        let half = |i: usize| 0x3c00 + (i.wrapping_mul(0x9e37_79b1) >> 13 & 0x3ff) as u16;
        let mut stored: Vec<u8> = (0..groups * 512)
            .flat_map(|i| (half(i) ^ (i as u16 & 1) << 15).to_le_bytes())
            .collect();
        let shape = [groups, 512];
        fn bf16<'a>(shape: &'a [usize], bytes: &'a [u8]) -> Raw<'a> {
            let dtype = Dtype::Bf16;
            Raw {
                dtype,
                shape,
                bytes,
            }
        }
        let values = safetensors::f32_values("t", &bf16(&shape, &stored)).unwrap();
        let mut six = vec![0u8; groups * MXFP6_BYTES];
        for (g, o) in (values.as_chunks::<512>().0.iter()).zip(six.as_chunks_mut::<MXFP6_BYTES>().0)
        {
            mxfp6_fit(g, o).unwrap();
        }
        let eight: Vec<u8> = (values.as_chunks::<32>().0.iter())
            .flat_map(mxfp8_fit)
            .collect();
        for parts in [1, 2, 3, 7, groups + 1] {
            let got =
                fit_groups("t", &bf16(&shape, &stored), (MXFP6_BYTES, parts), mxfp6_fit).unwrap();
            assert!(got.as_ref() == Ok(&six), "mxfp6 over {parts}");
            let got = fit_groups(
                "t",
                &bf16(&shape, &stored),
                (33, parts),
                |b: &[f32; 32], o| {
                    o.copy_from_slice(&mxfp8_fit(b));
                    Ok(())
                },
            );
            assert!(got.unwrap().as_ref() == Ok(&eight), "mxfp8 over {parts}");
        }
        for bad in [groups - 2, groups / 2] {
            stored[(bad * 512 + 40) * 2..][..2].copy_from_slice(&0x7f61u16.to_le_bytes());
            for parts in [1, 2, 7] {
                let got = fit_groups("t", &bf16(&shape, &stored), (MXFP6_BYTES, parts), mxfp6_fit)
                    .unwrap();
                assert_eq!(got.err(), Some(bad), "over {parts}");
            }
        }
    }

    /// A fit's rate on one core, printed: `cargo test --release -p bloomery-hf --lib
    /// mxfp6_fit_cost -- --ignored --nocapture`.
    #[test]
    #[ignore = "a timing, read by eye"]
    fn mxfp6_fit_cost() {
        let values: Vec<f32> = (0..1 << 24)
            .map(|i: u32| (i.wrapping_mul(2_654_435_761) >> 16) as f32 / 65536.0 - 0.5)
            .collect();
        let mut out = vec![0u8; values.len() / 512 * MXFP6_BYTES];
        let t = std::time::Instant::now();
        for (g, o) in (values.as_chunks::<512>().0.iter()).zip(out.as_chunks_mut::<MXFP6_BYTES>().0)
        {
            mxfp6_fit(g, o).unwrap();
        }
        let six = t.elapsed();
        let t = std::time::Instant::now();
        let eight: usize = values
            .as_chunks::<32>()
            .0
            .iter()
            .map(|b| usize::from(mxfp8_fit(b)[1]))
            .sum();
        println!(
            "{} values: mxfp6_fit {six:?}, mxfp8_fit {:?} ({eight})",
            values.len(),
            t.elapsed()
        );
    }

    /// `mxfp8_fit` is OCP MXFP8 by the definition: the scale is the smallest power of two under
    /// which the block's largest magnitude stays within E4M3's 448, found here by trying every E8M0
    /// exponent from the least, and each value the nearest E4M3 value of its quotient. The blocks:
    /// pseudo-random ones over twenty binades, a largest value at 448 of a scale exactly (the scale
    /// stays) and one ulp of BF16 above it (the next power), zeros, and values so small that the
    /// smallest normal scale is the floor. Mutant: `above` read as 0 (a largest value above 1.75 of
    /// its binade then passes 448).
    #[test]
    fn a_fitted_block_takes_the_least_scale_that_holds_it() {
        let want = |v: &[f32; 32]| {
            let max = v.iter().fold(0f64, |m, x| m.max(f64::from(x.abs())));
            let exp = (1..=254u8)
                .find(|&e| max / 2f64.powi(i32::from(e) - 127) <= 448.0)
                .unwrap();
            let scale = 2f64.powi(i32::from(exp) - 127);
            let mut out = vec![exp];
            out.extend(v.iter().map(|&x| nearest(f64::from(x) / scale)));
            out
        };
        let mut blocks: Vec<[f32; 32]> = vec![[0.0; 32]];
        let mut seed = 0x9e37_79b9_u32;
        for i in 0..400 {
            let binade = 2f32.powi(i % 20 - 14);
            blocks.push(std::array::from_fn(|_| {
                seed = seed.wrapping_mul(0x0019_660d).wrapping_add(0x3c6e_f35f);
                let x = (seed >> 8) as f32 / 8_388_608.0 - 1.0;
                f32::from_bits((x * binade).to_bits() & 0xffff_0000)
            }));
        }
        for (max, exp) in [
            (1.75f32, 127 - 8),
            (f32::from_bits(1.75f32.to_bits() + 0x1_0000), 128 - 8),
            (1.0, 127 - 8),
            (2f32.powi(-126), 1),
            (f32::from_bits(0x7f7f_0000), 254 - 7),
        ] {
            let mut b = [max / 3.0; 32];
            b[17] = -max;
            assert_eq!(mxfp8_fit(&b)[0], exp, "{max:e}");
            blocks.push(b);
        }
        for b in &blocks {
            assert_eq!(mxfp8_fit(b).to_vec(), want(b), "{b:?}");
        }
    }

    #[test]
    fn a_scaled_weight_is_mxfp8_blocks_rounded_to_the_nearest_e4m3() {
        let (weights, scales) = matrix();
        let st = store(&bf16(&weights), &[2, 64], &f32s(&scales), &[2, 2]);
        let get = |n: &str| st.raw(n);
        assert_eq!(
            type_of(Format::Bf16, Use::Mxfp8Scaled),
            Some(GgmlType::MXFP8.as_u32())
        );
        let whole = normalize(get, &[("m.weight", &placed())], Use::Mxfp8Scaled).unwrap();
        assert_eq!(
            (whole.type_id, whole.dims.clone()),
            (GgmlType::MXFP8.as_u32(), vec![64, 2])
        );
        assert_eq!(whole.bytes, expected(&weights, &scales, 0..2, 2));
        assert!(whole.scale.is_empty());
        // The values are rounded, not kept: the block of 2^-8 holds values off the grid.
        let kept = whole.bytes[1..33]
            .iter()
            .zip(&weights[..32])
            .filter(|&(&b, &w)| {
                let master = f32::from_bits(u32::from(fp32_to_bf16_bits(w)) << 16);
                e4m3_value(b & 0x7f) * f64::from(scales[0]) == f64::from(master.abs())
            })
            .count();
        assert!(
            kept < 32,
            "{kept} of 32 on the grid: not a pseudo-random spread"
        );
        // The two cuts a part reads: a row, and 32-value blocks of every row; each is the
        // whole's own bytes.
        let part = |dim: usize, at: std::ops::Range<u64>| {
            let cut = scaled_cut(&get, ("m.weight", &placed()), &[64, 2], (dim, at)).unwrap();
            mxfp8_scaled(&get, ("m.weight", &placed()), Some(cut)).unwrap()
        };
        let row1 = part(1, 1..2);
        assert_eq!(
            (row1.dims, row1.bytes),
            (vec![64, 1], whole.bytes[66..].to_vec())
        );
        let block1 = part(0, 32..64);
        assert_eq!(block1.dims, vec![32, 2]);
        assert_eq!(
            block1.bytes,
            [&whole.bytes[33..66], &whole.bytes[99..]].concat()
        );
    }

    #[test]
    fn a_cut_that_is_not_whole_blocks_or_rows_is_refused_by_name() {
        let (weights, scales) = matrix();
        let st = store(&bf16(&weights), &[2, 64], &f32s(&scales), &[2, 2]);
        let get = |n: &str| st.raw(n);
        let cut = |dims: &[u64], dim: usize, at: std::ops::Range<u64>| {
            scaled_cut(&get, ("m.weight", &placed()), dims, (dim, at))
                .unwrap_err()
                .to_string()
        };
        assert!(cut(&[64, 2], 0, 16..64).contains("cut a 32-value scale block"));
        assert!(cut(&[64, 2], 0, 32..96).contains("not a range inside"));
        assert!(cut(&[64, 2], 1, 2..3).contains("not a range inside"));
        assert!(cut(&[64, 2], 2, 0..1).contains("not a range inside"));
        assert!(cut(&[2, 64], 0, 0..2).contains("not [k, rows]"));
        for e in [cut(&[64, 2], 1, 1..1), cut(&[64, 2], 1, 1..3)] {
            assert!(e.contains("m.weight"), "{e}");
        }
    }

    /// A scale that is no positive normal power of two, a weight that is not finite, and a value
    /// that the scale puts past 448 are refused naming the tensor, the row and the block.
    #[test]
    fn a_scale_or_a_weight_the_conversion_cannot_hold_is_refused_by_name() {
        let (weights, scales) = matrix();
        let run = |w: &[f32], s: &[f32]| {
            let st = store(&bf16(w), &[2, 64], &f32s(s), &[2, 2]);
            normalize(|n| st.raw(n), &[("m.weight", &placed())], Use::Mxfp8Scaled)
        };
        for (bad, why) in [
            (3.0f32, "not a positive normal power of two"),
            (-1.0, "not a positive normal power of two"),
            (0.0, "not a positive normal power of two"),
            (2f32.powi(-127), "not a positive normal power of two"),
            (f32::INFINITY, "not a positive normal power of two"),
            (f32::NAN, "not a positive normal power of two"),
            (1.5 * 2f32.powi(-8), "not a positive normal power of two"),
        ] {
            let mut s = scales.clone();
            s[3] = bad;
            let e = run(&weights, &s).unwrap_err().to_string();
            assert!(
                e.contains("m.weight") && e.contains("row 1 block 1") && e.contains(why),
                "{bad}: {e}"
            );
        }
        // The extremes E8M0 holds: 2^-126 and 2^127.
        for ok in [2f32.powi(-126), 2f32.powi(127)] {
            let mut s = scales.clone();
            s[3] = ok;
            let w: Vec<f32> = weights.iter().map(|_| 0.0).collect();
            assert!(run(&w, &s).is_ok(), "{ok:e}");
        }
        let mut w = weights.clone();
        w[40] = f32::NAN;
        let e = run(&w, &scales).unwrap_err().to_string();
        assert!(e.contains("row 0 block 1") && e.contains("value 8"), "{e}");
        let mut w = weights.clone();
        // 456 is a BF16 value; 449 would round to 448 in the BF16 the weights are stored in.
        w[96] = 456.0 * scales[3];
        let e = run(&w, &scales).unwrap_err().to_string();
        assert!(e.contains("row 1 block 1") && e.contains("448"), "{e}");
        // 448 is the largest value that stays.
        let mut w = weights;
        w[96] = 448.0 * scales[3];
        assert!(run(&w, &scales).is_ok());
    }

    /// The place's shape, dtype and companion are checked: refusals name the tensor.
    #[test]
    fn a_scaled_weight_with_no_scale_or_another_shape_is_refused_by_name() {
        let (weights, scales) = matrix();
        let ok = store(&bf16(&weights), &[2, 64], &f32s(&scales), &[2, 2]);
        let go = |st: &Safetensors, placed: &Placed| {
            normalize(|n| st.raw(n), &[("m.weight", placed)], Use::Mxfp8Scaled)
                .unwrap_err()
                .to_string()
        };
        let none = Placed {
            format: Format::Bf16,
            companions: vec![],
        };
        assert!(go(&ok, &none).contains("names no qscale_weight"));
        let wrong = Placed {
            format: Format::F32,
            companions: placed().companions,
        };
        assert!(go(&ok, &wrong).contains("is not BF16"));
        let short = store(&bf16(&weights), &[2, 64], &f32s(&scales[..3]), &[1, 3]);
        assert!(go(&short, &placed()).contains("m.qscale_weight"));
        let odd = store(&bf16(&weights[..100]), &[2, 50], &f32s(&scales), &[2, 2]);
        assert!(go(&odd, &placed()).contains("whole 32-value blocks"));
        let two = normalize(
            |n| ok.raw(n),
            &[("m.weight", &placed()), ("m.weight", &placed())],
            Use::Mxfp8Scaled,
        )
        .unwrap_err()
        .to_string();
        assert!(two.contains("one"), "{two}");
    }
    /// The conversion's host cost per value, the one term the paper decomposition leaves to a
    /// run: `cargo test -p bloomery-hf --release --lib mxfp8_scaled_cost -- --ignored --nocapture`.
    /// Predicted before the first run: 1.0 to 3.0 ns a value on one aarch64 core (a shift, a
    /// multiply and about a dozen integer operations, 3 to 9 cycles at 3 GHz), so the released
    /// folder's 1,305,477,120 scaled values cost 1.3 to 3.9 s of one core. Development-loop
    /// evidence on whatever machine runs it, not a published number.
    #[test]
    #[ignore = "a timing probe: run it in release with --nocapture"]
    fn mxfp8_scaled_cost() {
        let (rows, k) = (4096usize, 3072usize);
        let mut state = 0x1234_5678u32;
        let weights: Vec<f32> = (0..rows * k)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((state >> 8) as f32 / (1 << 24) as f32 * 2.0 - 1.0) * 448.0 * 2f32.powi(-8)
            })
            .collect();
        let scales = vec![2f32.powi(-8); rows * k / 32];
        let st = store(&bf16(&weights), &[rows, k], &f32s(&scales), &[rows, k / 32]);
        let get = |n: &str| st.raw(n);
        let best = (0..5)
            .map(|_| {
                let t = std::time::Instant::now();
                let out = mxfp8_scaled(&get, ("m.weight", &placed()), None).unwrap();
                assert_eq!(out.bytes.len(), rows * k / 32 * 33);
                t.elapsed().as_secs_f64()
            })
            .fold(f64::MAX, f64::min);
        let ns = best * 1e9 / (rows * k) as f64;
        println!(
            "mxfp8_scaled: {rows}x{k}, best of 5 {:.1} ms, {ns:.2} ns a value, {:.2} s for \
             1,305,477,120 values on one core",
            best * 1e3,
            ns * 1_305_477_120.0 / 1e9
        );
    }
}
