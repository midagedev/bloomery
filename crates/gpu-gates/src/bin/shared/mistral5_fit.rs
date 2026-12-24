//! The values a Mistral 5 load holds of the matrices its map fits to MXFP8 or MXFP6, against the digests of the reference's own
//! rounding (`tools/ref/mistral5/dump_taps.py --weights mxfp8|e2m3`, which rounds by the format's rule in code of its own).

use bloomery_gpu_gates::GateError;
use gguf::GgmlType;
use gguf::digest::Sha256;
use model::part::{Source as _, Take};
use model_hf::part::Checkpoint;
use refset::arch::mistral5::{FIT_SHA256, Prompt};

/// The matrices the reference rounded (`tap`'s digests, [`FIT_SHA256`], by the checkpoint's names) whose values the load of
/// `source` does not hold bit for bit, of how many. An error: a tap with no digest, a digest no one tensor of the load is made
/// of, a tensor of another type than MXFP8 or MXFP6, and a fitted matrix with no digest: every MXFP6 one, and every MXFP8 one
/// but those the checkpoint holds a scale of its own for (`qscale_weight`), which the load writes under it and no side rounds.
pub fn unlike_fits(source: &Checkpoint, tap: &Prompt) -> Result<(Vec<String>, usize), GateError> {
    let digests: Vec<String> = tap
        .names()
        .filter_map(|n| n.strip_prefix(FIT_SHA256))
        .map(str::to_owned)
        .collect();
    if digests.is_empty() {
        return Err("the tap holds no fitted matrix's digest".into());
    }
    let scaled: std::collections::BTreeSet<&str> = source
        .folder()
        .names()
        .filter_map(|n| source.made_of(&format!("{}weight", n.strip_suffix("qscale_weight")?)))
        .collect();
    let fitted = std::cell::RefCell::new(std::collections::BTreeSet::new());
    source.plan(|n, ty, _| {
        if ty == GgmlType::MXFP6 || (ty == GgmlType::MXFP8 && !scaled.contains(n)) {
            fitted.borrow_mut().insert(n.to_owned());
        }
        Ok::<_, std::convert::Infallible>(Take::Skip)
    })?;
    let mut fitted = fitted.into_inner();
    let mut unlike = Vec::new();
    for stored in &digests {
        let name = source
            .made_of(stored)
            .ok_or_else(|| format!("{stored}: no one tensor of the load is made of it"))?;
        fitted.remove(name);
        let planned = source.plan(|n, _, _| {
            Ok::<_, std::convert::Infallible>(if n == name { Take::Whole } else { Take::Skip })
        })?;
        let [one] = planned.as_slice() else {
            return Err(format!("{name}: {} parts of the folder", planned.len()).into());
        };
        let ty = one.info.ty;
        // A whole record's values and bytes.
        let (values, bytes) = match ty {
            GgmlType::MXFP8 => (32, 33),
            GgmlType::MXFP6 => (512, 400),
            _ => return Err(format!("{name}: {ty:?}, a fitted matrix is MXFP8 or MXFP6").into()),
        };
        let part = source.read(one)?;
        let mut digest = Sha256::new();
        let mut row = vec![0f32; values << 11];
        for run in part.spans().into_iter().flat_map(|s| s.chunks(bytes << 11)) {
            let row = &mut row[..run.len() / bytes * values];
            gguf::quant::dequant_row(ty, run, row)?;
            let words: Vec<u8> = row
                .iter()
                .flat_map(|&v| gguf::quant::fp32_to_bf16_bits(v).to_le_bytes())
                .collect();
            digest.update(&words);
        }
        let want: Vec<u8> = tap
            .i32s(&format!("{FIT_SHA256}{stored}"))?
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        if digest.finish()[..] != want[..] {
            unlike.push(stored.clone());
        }
    }
    if !fitted.is_empty() {
        return Err(format!("no digest of the reference's for {fitted:?}").into());
    }
    Ok((unlike, digests.len()))
}
