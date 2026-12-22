//! The MXFP8 values a Mistral 5 load holds of the matrices its map fits, against the digests of the reference's own rounding
//! (`tools/ref/mistral5/dump_taps.py --weights mxfp8`, which rounds by the format's rule in code of its own).

use bloomery_gpu_gates::GateError;
use gguf::GgmlType;
use gguf::digest::Sha256;
use model::arch::mistral5::hparams::Hparams;
use model::arch::mistral5::names;
use model::arch::mistral5::spec::Mixer;
use model::part::{Source as _, Take};
use refset::arch::mistral5::{FIT_SHA256, Prompt};

/// The header's fitted matrices ([`model_hf::arch::mistral5`]: seven of every delta-product mixer) whose values are
/// not the ones the reference rounded to (`tap`'s digests, [`FIT_SHA256`]), of how many; a digest the taps do not hold and
/// a fitted matrix of another type than MXFP8 are errors.
pub fn unlike_fits(
    header: &gguf::Split,
    source: &model_hf::part::Checkpoint,
    tap: &Prompt,
) -> Result<(Vec<String>, usize), GateError> {
    const STEMS: [(&str, &str); 7] = [
        (names::GDP_Q, "wq"),
        (names::GDP_K, "wk"),
        (names::GDP_V, "wv"),
        (names::GDP_Z, "wo_gate"),
        (names::GDP_OUT, "wo"),
        (names::GDP_DECAY, "w_decay"),
        (names::GDP_BETA, "w_beta"),
    ];
    let hp = Hparams::read(header).map_err(|e| format!("the fitted header: {e}"))?;
    let mut fitted = Vec::new();
    for (b, block) in hp.layout.blocks().iter().enumerate() {
        if block.mixer == Mixer::Gdp {
            fitted.extend(STEMS.iter().map(|(stem, w)| {
                (
                    names::block_tensor(b, stem),
                    format!("layers.{}.attention.{w}.weight", block.mixer_at),
                )
            }));
        }
    }
    let mut unlike = Vec::new();
    for (name, stored) in &fitted {
        let planned = source.plan(|n, _, _| {
            Ok::<_, std::convert::Infallible>(if n == name { Take::Whole } else { Take::Skip })
        })?;
        let [one] = planned.as_slice() else {
            return Err(format!("{name}: {} parts of the folder", planned.len()).into());
        };
        if one.info.ty != GgmlType::MXFP8 {
            return Err(format!("{name}: {:?}, a fitted matrix is MXFP8", one.info.ty).into());
        }
        let part = source.read(one)?;
        let mut digest = Sha256::new();
        // Whole blocks at a time: 32 values in 33 bytes.
        let mut values = vec![0f32; 32 << 15];
        for bytes in part.spans().into_iter().flat_map(|s| s.chunks(33 << 15)) {
            let row = &mut values[..bytes.len() / 33 * 32];
            gguf::quant::dequant_row(GgmlType::MXFP8, bytes, row)?;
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
    Ok((unlike, fitted.len()))
}
