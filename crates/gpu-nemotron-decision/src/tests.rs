//! The encoder against the release: transformers' rows over NVIDIA's NVFP4 file cut to four layers
//! (`tools/ref/nemotron_decision_layers.py`), one of every mix of formats the file holds.

use model_hf::folder;
use safetensors::Safetensors;

use super::*;

/// The relative error of each of `got`'s rows of `k` values against `want`'s, the largest.
fn worst(got: &[f32], want: &[f32], k: usize) -> f32 {
    assert_eq!(got.len(), want.len());
    let norm = |v: &mut dyn Iterator<Item = f32>| v.map(|x| x * x).sum::<f32>().sqrt();
    got.chunks_exact(k)
        .zip(want.chunks_exact(k))
        .map(|(g, w)| norm(&mut g.iter().zip(w).map(|(a, b)| a - b)) / norm(&mut w.iter().copied()))
        .fold(0.0, f32::max)
}

/// Every layer's rows and the readout's row of each read are the release's within the band, and a
/// shorter read after the longest is the same bits as before it: no pass reads another's rows.
#[test]
#[ignore = "hw: needs a CUDA card and $BLOOMERY_DATA/nemotron-decision/layers on the box"]
fn hw_every_layer_is_the_releases() {
    let dir = refset::data_dir().join("nemotron-decision/layers");
    let want = Safetensors::open(&dir.join("layers.safetensors")).expect("the release's rows");
    let folder::Opened { header, source, .. } = folder::open(&dir.join("cut")).expect("the cut");
    let f32s = |name: String| want.tensor(&name).expect("a reference tensor");
    let reads: Vec<Vec<u32>> = (0..)
        .map_while(|i| want.i64s(&format!("{i}.ids")).ok())
        .map(|ids| ids.iter().map(|&id| id as u32).collect())
        .collect();
    let longest = reads.iter().map(Vec::len).max().expect("a read");
    let gpu = Gpu::new().expect("a card");
    let mut encoder =
        Encoder::open_folder(header, &source, longest, gpu).expect("the encoder of the cut");
    let k = encoder.dims.hidden;
    let mut first = None;
    for (i, ids) in reads.iter().enumerate() {
        let last = ids.len() - 1;
        let pass = encoder.pass(ids, &[last], true).expect("a pass");
        let layers = f32s(format!("{i}.layers"));
        let errors: Vec<f32> = pass
            .layers
            .iter()
            .zip(layers.data.chunks_exact(k * ids.len()))
            .map(|(got, want)| worst(got, want, k))
            .collect();
        let readout = worst(&pass.rows[0], &f32s(format!("{i}.last")).data, k);
        println!(
            "read {i}: {} ids, layers {errors:.4?}, readout {readout:.4}",
            ids.len()
        );
        assert_eq!(errors.len(), layers.shape[0]);
        assert!(
            errors.iter().all(|&e| e < BAND) && readout < BAND,
            "read {i}: past the band of {BAND}"
        );
        first.get_or_insert(pass.rows);
    }
    let again = encoder
        .pass(&reads[0], &[reads[0].len() - 1], false)
        .expect("the first read again");
    assert_eq!(Some(again.rows), first, "a read after a longer one moved");
}

/// The largest relative error of a row. A causal mask's is at least 0.36 on these reads
/// (`layers/check.txt`).
const BAND: f32 = 0.1;
