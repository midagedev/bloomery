//! The tensors a `deepseek41v` file must hold: every name of [`super::names`] once, at the shape
//! the hyperparameters give it and the type this crate reads, and nothing else.
//!
//! Matrices are bf16 (the checkpoint's own type — the file is a relabelling of it); gains, biases
//! and delimiter rows are f32. The one exception is the patch embedding, a convolution weight:
//! llama.cpp mainline's converter writes it f32 (from the bf16 checkpoint, so its values are exact
//! in bf16), smalinin's bf16. The table holds the row at the type the card holds it, bf16 — the
//! card figure and the upload read it — and [`check`] accepts the file's f32 for that row alone;
//! [`patch_weight_bf16`] narrows it on upload, refusing by name a value bf16 does not hold.
//!
//! A tensor under a name the table does not know is refused by that
//! name before anything else is looked at, so a file of another layout fails on its first
//! unfamiliar tensor, not on a shape. Each row also says where the tensor lives once loaded
//! ([`Home`]): the encoder's card, or the host's span assembly.

use gguf::GgmlType;

use super::{Hparams, names};
use crate::VisionError;
use crate::arch::{narrow, table};

/// Where a tensor of the file lives once it is loaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Home {
    /// Uploaded with the encoder's weights (`gpu_vision::Encoder::load`).
    Card,
    /// A span delimiter row: the text model's input, read on the host by the span assembly and
    /// never uploaded with the encoder.
    Span,
}

/// One tensor the file must hold, dims in ggml `ne[]` order (the contiguous axis first).
pub type Expected = table::Expected<Home>;

/// Every tensor of a file with these hyperparameters, in the table's order.
#[must_use]
pub fn expected(hp: &Hparams) -> Vec<Expected> {
    let d = |n: usize| n as u64;
    let (dim, ff, p, out) = (d(hp.dim), d(hp.ff), d(hp.patch), d(hp.out_dim));
    let unfold = dim * d(hp.downsample * hp.downsample);
    let mat = |name: String, dims: &[u64]| Expected::row(name, dims, GgmlType::BF16, Home::Card);
    let vec = |name: String, n: u64| Expected::row(name, &[n], GgmlType::F32, Home::Card);
    let span = |name: String| Expected::row(name, &[out], GgmlType::F32, Home::Span);
    let mut all = vec![
        mat(names::patch_embd_weight(), &[p, p, 3, dim]),
        vec(names::patch_embd_bias(), dim),
    ];
    for b in 0..hp.n_layer {
        all.extend([
            vec(names::ln1(b), dim),
            mat(names::attn_qkv_weight(b), &[dim, 3 * dim]),
            vec(names::attn_qkv_bias(b), 3 * dim),
            mat(names::attn_out_weight(b), &[dim, dim]),
            vec(names::attn_out_bias(b), dim),
            vec(names::ln2(b), dim),
            mat(names::ffn_gate(b), &[dim, ff]),
            mat(names::ffn_up(b), &[dim, ff]),
            mat(names::ffn_down(b), &[ff, dim]),
        ]);
    }
    all.extend([
        vec(names::post_ln(), dim),
        mat(names::mm1_weight(), &[unfold, out]),
        vec(names::mm1_bias(), out),
        mat(names::mm2_weight(), &[out, out]),
        vec(names::mm2_bias(), out),
        span(names::img_start()),
        span(names::img_end()),
        span(names::image_newline()),
    ]);
    all
}

/// Check a file's tensors (name, ggml dims, type) against [`expected`]: every one known, none
/// twice, each at its shape and type (the patch embedding's f32 counts as the bf16 the table
/// holds, module doc), and none of the table missing. Returns how many were named.
pub fn check<'a>(
    hp: &Hparams,
    tensors: impl IntoIterator<Item = (&'a str, &'a [u64], GgmlType)>,
) -> Result<usize, VisionError> {
    let patch = names::patch_embd_weight();
    let as_the_card_holds_it = tensors.into_iter().map(|(name, dims, ty)| {
        let ty = if name == patch && ty == GgmlType::F32 {
            GgmlType::BF16
        } else {
            ty
        };
        (name, dims, ty)
    });
    table::check(super::PROJECTOR_TYPE, &expected(hp), as_the_card_holds_it)
}

/// The patch embedding's values as the card reads them, bf16 bits, from the file's bytes of type
/// `ty` ([`check`] passed bf16 and f32): bf16 as it is, f32 only when every value is exact in
/// bf16 (`arch::narrow`), else refused by the tensor's name and the first value that is not. Bytes
/// that are not a whole number of values are refused too.
pub fn patch_weight_bf16(ty: GgmlType, bytes: &[u8]) -> Result<Vec<u16>, VisionError> {
    let name = names::patch_embd_weight();
    let whole = |width: usize| {
        if bytes.len().is_multiple_of(width) {
            Ok(())
        } else {
            Err(VisionError::Tensor {
                name: name.clone(),
                detail: format!(
                    "holds {} bytes, not a whole number of {ty} values",
                    bytes.len()
                ),
            })
        }
    };
    match ty {
        GgmlType::BF16 => {
            whole(2)?;
            Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect())
        }
        GgmlType::F32 => {
            whole(4)?;
            let values: Vec<f32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            narrow::f32_to_bf16(&name, &values)
        }
        other => Err(VisionError::Tensor {
            name,
            detail: format!("is {other}; the upload reads it as bf16 or f32"),
        }),
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::{check, expected, patch_weight_bf16};
    use crate::arch::deepseek41v::{Hparams, names};
    use crate::arch::table::testing::{changes_are_refused_by_name, list, row_of, text, triples};
    use gguf::GgmlType;

    /// The V4.1 file's hyperparameters.
    pub(in crate::arch::deepseek41v) fn hp() -> Hparams {
        Hparams {
            n_layer: 32,
            dim: 1024,
            n_head: 16,
            ff: 2816,
            patch: 14,
            downsample: 3,
            max_tokens: 1024,
            min_pixels: 295_936,
            out_dim: 5120,
            eps: 1e-6,
            rope_theta: 10_000.0,
        }
    }

    /// 9 tensors per block and 10 others: the 298 of the V4.1 file.
    #[test]
    fn table_is_298() {
        assert_eq!(expected(&hp()).len(), 32 * 9 + 10);
    }

    /// The table itself passes; one renamed tensor is refused by its new name, a dropped one is
    /// named as missing, a doubled one as twice, a reshaped one by its dims.
    #[test]
    fn a_changed_tensor_list_is_refused_by_name() {
        let hp = hp();
        changes_are_refused_by_name(
            super::super::PROJECTOR_TYPE,
            &expected(&hp),
            298,
            "v.image_newline",
            |l| text(check(&hp, triples(l))),
        );
    }

    /// llama.cpp mainline's file holds the patch embedding f32 and is the same table: the 298
    /// tensors pass, the table's own row stays bf16 (the card figure's), and no other row takes
    /// an f32 (a matrix) or the patch embedding any other type.
    #[test]
    fn the_patch_embedding_may_be_f32_and_nothing_else_may() {
        let hp = hp();
        let table = expected(&hp);
        let patch = names::patch_embd_weight();
        assert_eq!(
            table.iter().find(|e| e.name == patch).map(|e| e.ty),
            Some(GgmlType::BF16),
            "the row is the card's type"
        );
        let mut l = list(&table);
        let i = row_of(&l, &patch);
        l[i].2 = GgmlType::F32;
        assert_eq!(text(check(&hp, triples(&l))), Ok(298));

        l[i].2 = GgmlType::F16;
        assert_eq!(
            text(check(&hp, triples(&l))).unwrap_err(),
            format!("tensor {patch}: is f16; this crate reads it as bf16")
        );

        let mut l = list(&table);
        let probe = names::attn_out_weight(0);
        let i = row_of(&l, &probe);
        l[i].2 = GgmlType::F32;
        assert_eq!(
            text(check(&hp, triples(&l))).unwrap_err(),
            format!("tensor {probe}: is f32; this crate reads it as bf16")
        );

        // A gain the table holds f32 is not helped by the exception.
        let mut l = list(&table);
        let gain = names::ln1(0);
        let i = row_of(&l, &gain);
        l[i].2 = GgmlType::BF16;
        assert_eq!(
            text(check(&hp, triples(&l))).unwrap_err(),
            format!("tensor {gain}: is bf16; this crate reads it as f32")
        );
    }

    /// bf16 values, as the bf16 file holds them and as the f32 file holds them (each widened), give
    /// the card the same bits: the encoder's input does not depend on the file's type. The values
    /// cover both signs, a zero of each sign, a subnormal and the largest finite bf16.
    #[test]
    fn an_f32_patch_embedding_gives_the_card_the_bf16_one() {
        let bits: Vec<u16> = vec![
            0x0000, 0x8000, 0x3F80, 0xBF80, 0xBCA3, 0x3D2F, 0x0001, 0x7F7F, 0xFF7F, 0x2345,
        ];
        let as_bf16: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        let as_f32: Vec<u8> = bits
            .iter()
            .flat_map(|&b| (f32::from_bits(u32::from(b) << 16)).to_le_bytes())
            .collect();
        assert_eq!(
            patch_weight_bf16(GgmlType::BF16, &as_bf16).expect("bf16 bytes"),
            bits
        );
        assert_eq!(
            patch_weight_bf16(GgmlType::F32, &as_f32).expect("f32 bytes, every value exact"),
            bits
        );
    }

    /// A value bf16 does not hold, or that is not finite, refuses the tensor by its name and the
    /// value's index; so do bytes that are not whole values and a type the upload does not read.
    #[test]
    fn an_f32_patch_embedding_bf16_cannot_hold_is_refused_by_name() {
        let f32s = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let inexact = f32::from_bits(0x3F80_0001);
        let got = patch_weight_bf16(GgmlType::F32, &f32s(&[1.0, 0.5, inexact]))
            .unwrap_err()
            .to_string();
        assert!(
            got.starts_with("tensor v.patch_embd.weight: value 2 is 1.0000001e0 (f32)"),
            "{got}"
        );
        let got = patch_weight_bf16(GgmlType::F32, &f32s(&[f32::NAN]))
            .unwrap_err()
            .to_string();
        assert!(
            got.starts_with("tensor v.patch_embd.weight: value 0 is NaN"),
            "{got}"
        );

        assert_eq!(
            patch_weight_bf16(GgmlType::F32, &[0; 6])
                .unwrap_err()
                .to_string(),
            "tensor v.patch_embd.weight: holds 6 bytes, not a whole number of f32 values"
        );
        assert_eq!(
            patch_weight_bf16(GgmlType::BF16, &[0; 3])
                .unwrap_err()
                .to_string(),
            "tensor v.patch_embd.weight: holds 3 bytes, not a whole number of bf16 values"
        );
        assert_eq!(
            patch_weight_bf16(GgmlType::F16, &[0; 4])
                .unwrap_err()
                .to_string(),
            "tensor v.patch_embd.weight: is f16; the upload reads it as bf16 or f32"
        );
    }
}
