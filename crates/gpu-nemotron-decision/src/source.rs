//! The parts of a GGUF as the card holds them. ggml's F8_E4M3 has no scale of its own, so a
//! converter writes the release's one scale a tensor beside it as `<stem>.scale`; the card's FP8
//! kernels read a scale every 128 values ([`GgmlType::FP8_B128`]). Each such tensor is read here
//! as that type, its one scale repeated, and every other tensor as the file holds it.

use gguf::{GgmlType, Split, TensorInfo};
use model::part::{self, Error, Part, Planned, Source, Take, refuse};

/// Values that share a scale in [`GgmlType::FP8_B128`], and a block's bytes: the scale, then them.
const BLOCK: usize = 128;
const BLOCK_BYTES: u64 = 132;

/// `split`'s parts, its F8_E4M3 tensors as [`GgmlType::FP8_B128`].
pub(crate) struct CardParts<'s>(pub &'s Split);

/// The type the card holds a file tensor of type `ty` in.
pub(crate) fn card_type(ty: GgmlType) -> GgmlType {
    if ty == GgmlType::F8E4M3 {
        GgmlType::FP8_B128
    } else {
        ty
    }
}

/// `t`, a whole F8_E4M3 tensor's entry, as its blocks' entry.
fn blocks_of(t: &TensorInfo) -> Result<TensorInfo, Error> {
    let k = t.dims.first().copied().unwrap_or(0);
    if k == 0 || !k.is_multiple_of(BLOCK as u64) {
        let what = format!("rows of {k} values; its scales are laid a block of {BLOCK}");
        return Err(refuse(&t.name, what));
    }
    Ok(TensorInfo {
        ty: GgmlType::FP8_B128,
        nbytes: t.nbytes / BLOCK as u64 * BLOCK_BYTES,
        ..t.clone()
    })
}

/// `codes` in blocks of [`BLOCK`], each behind `scale`.
fn pack(codes: &[u8], scale: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(codes.len() / BLOCK * BLOCK_BYTES as usize);
    for block in codes.as_chunks::<BLOCK>().0 {
        out.extend_from_slice(&scale.to_le_bytes());
        out.extend_from_slice(block);
    }
    out
}

impl CardParts<'_> {
    fn bytes(&self, name: &str) -> Result<(&TensorInfo, &[u8]), Error> {
        let (shard, t) = self
            .0
            .find(name)
            .ok_or_else(|| refuse(name, "is not in the file"))?;
        let shard = self
            .0
            .shard(shard)
            .ok_or_else(|| refuse(name, format!("names shard {shard}")))?;
        Ok((t, shard.data(t)?))
    }

    /// The one f32 scale beside the F8_E4M3 tensor `weight`, finite and above zero.
    fn scale(&self, weight: &str) -> Result<f32, Error> {
        let stem = weight.strip_suffix(".weight").unwrap_or(weight);
        let name = format!("{stem}.scale");
        let (t, bytes) = self.bytes(&name)?;
        let scale = match (t.ty, <[u8; 4]>::try_from(bytes)) {
            (GgmlType::F32, Ok(one)) => f32::from_le_bytes(one),
            (ty, _) => {
                let what = format!("is {ty} of {} bytes; it holds one F32", bytes.len());
                return Err(refuse(&name, what));
            }
        };
        if !(scale.is_finite() && scale > 0.0) {
            return Err(refuse(&name, format!("is {scale}")));
        }
        Ok(scale)
    }
}

impl Source for CardParts<'_> {
    type Error = Error;

    fn plan<E: std::fmt::Display>(
        &self,
        rule: impl Fn(&str, GgmlType, &[u64]) -> Result<Take, E>,
    ) -> Result<Vec<Planned>, Error> {
        let mut planned = part::Source::plan(self.0, |name, ty, dims| {
            rule(name, card_type(ty), dims).map_err(|e| e.to_string())
        })?;
        for p in &mut planned {
            if p.info.ty == GgmlType::F8E4M3 {
                if p.at.is_some() {
                    return Err(refuse(&p.info.name, "an F8_E4M3 tensor is read whole"));
                }
                p.info = blocks_of(&p.info)?;
            }
        }
        Ok(planned)
    }

    fn read_bytes(&self, p: &Planned) -> Result<u64, Error> {
        part::Source::read_bytes(self.0, p)
    }

    fn read(&self, p: &Planned) -> Result<Part<'_>, Error> {
        let (t, codes) = self.bytes(&p.info.name)?;
        if t.ty != GgmlType::F8E4M3 {
            return part::Source::read(self.0, p);
        }
        let bytes = pack(codes, self.scale(&p.info.name)?);
        Ok(Part::made(p.info.clone(), bytes, None))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A packed row decodes to each code's value times the tensor's scale, and its entry's bytes
    /// are the packed length.
    #[test]
    fn a_packed_row_is_the_codes_times_the_scale() {
        let codes: Vec<u8> = (0..256u32).map(|i| (i % 0x7F) as u8).collect();
        let info = TensorInfo {
            name: "t".into(),
            dims: vec![256, 1],
            ty: GgmlType::F8E4M3,
            offset: 0,
            nbytes: 256,
        };
        let packed = pack(&codes, 0.5);
        assert_eq!(blocks_of(&info).unwrap().nbytes, packed.len() as u64);
        let (mut got, mut unit) = ([0f32; 256], [0f32; 256]);
        gguf::quant::dequant_row(GgmlType::FP8_B128, &packed, &mut got).unwrap();
        gguf::quant::dequant_row(GgmlType::FP8_B128, &pack(&codes, 1.0), &mut unit).unwrap();
        assert!(unit.iter().any(|&v| v != 0.0));
        assert!(got.iter().zip(&unit).all(|(g, u)| *g == u * 0.5));
    }

    /// Rows that are not whole blocks are refused by the tensor's name.
    #[test]
    fn a_row_off_the_blocks_is_refused() {
        let info = TensorInfo {
            name: "blk.0.attn_q.weight".into(),
            dims: vec![100, 2],
            ty: GgmlType::F8E4M3,
            offset: 0,
            nbytes: 200,
        };
        let why = blocks_of(&info).unwrap_err().to_string();
        assert!(why.contains("blk.0.attn_q.weight"), "{why}");
    }
}
