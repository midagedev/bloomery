//! The encoder against the release: transformers' rows over NVIDIA's NVFP4 file cut to four layers
//! (`tools/ref/nemotron_decision_layers.py`), one of every mix of formats the file holds.

use model_hf::folder;
use safetensors::Safetensors;

use super::*;

/// The relative error of each of `got`'s rows of `k` values against `want`'s.
fn errors(got: &[f32], want: &[f32], k: usize) -> Vec<f32> {
    assert_eq!(got.len(), want.len());
    let norm = |v: &mut dyn Iterator<Item = f32>| v.map(|x| x * x).sum::<f32>().sqrt();
    got.chunks_exact(k)
        .zip(want.chunks_exact(k))
        .map(|(g, w)| norm(&mut g.iter().zip(w).map(|(a, b)| a - b)) / norm(&mut w.iter().copied()))
        .collect()
}

/// The largest of [`errors`].
fn worst(got: &[f32], want: &[f32], k: usize) -> f32 {
    errors(got, want, k).into_iter().fold(0.0, f32::max)
}

/// The mean of [`errors`].
fn mean(got: &[f32], want: &[f32], k: usize) -> f32 {
    let e = errors(got, want, k);
    e.iter().sum::<f32>() / e.len() as f32
}

/// How far the rows are from the wanted ones of so many values each.
type Error = fn(&[f32], &[f32], usize) -> f32;

/// The products a pass is held with.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Products {
    /// The pass's own: FP4 and FP8 activations, the widths the release's calibration names.
    Native,
    /// FP8 weights over f32 rows and NVFP4 ones over Q8 rows: near enough to the release's f32 run
    /// to tell a pass that is wrong from one that rounds.
    Wide,
}

impl Products {
    fn of(self, encoder: &mut Encoder) {
        if self == Products::Native {
            return;
        }
        let Encoder {
            gpu,
            dims,
            layers,
            w,
            s,
            ..
        } = encoder;
        let chunk = s.chunk;
        let held = [&mut s.hidden, &mut s.heads, &mut s.ff];
        for (acts, (sites, width)) in held.into_iter().zip(inputs(dims, layers)) {
            let names: Vec<&str> = sites.iter().map(|p| &*p.name).collect();
            let wants = site::resident_wants(&*w, &names);
            *acts = DenseActs::new(gpu.stream(), wants, (chunk, width), &[]).expect("the rows");
        }
    }

    /// What a layer's rows are held by: the largest error, or under 4-bit activations, whose
    /// largest over a read is one unlucky row's, the mean.
    fn held(self) -> (Error, f32) {
        match self {
            Products::Native => (mean, NATIVE_BAND),
            Products::Wide => (worst, BAND),
        }
    }
}

/// Every layer's rows and the readout's row of each read are the release's within the band, and a
/// shorter read after the longest is the same bits as before it: no pass reads another's rows.
#[test]
#[ignore = "hw: needs a CUDA card and $BLOOMERY_DATA/nemotron-decision/layers on the box"]
fn hw_every_layer_is_the_releases() {
    let dir = refset::data_dir().join("nemotron-decision/layers");
    let want = Safetensors::open(&dir.join("layers.safetensors")).expect("the release's rows");
    let f32s = |name: String| want.tensor(&name).expect("a reference tensor");
    let reads: Vec<Vec<u32>> = (0..)
        .map(|i| format!("{i}.ids"))
        .take_while(|name| want.names().any(|n| n == name))
        .map(|name| want.i64s(&name).expect("a read's ids"))
        .map(|ids| ids.iter().map(|&id| id as u32).collect())
        .collect();
    let longest = reads.iter().map(Vec::len).max().expect("a read");
    for products in [Products::Wide, Products::Native] {
        let folder::Opened { header, source, .. } =
            folder::open(&dir.join("cut")).expect("the cut");
        let gpu = Gpu::new().expect("a card");
        let mut encoder =
            Encoder::open_folder(header, &source, longest, gpu).expect("the encoder of the cut");
        for ((sites, width), acts) in inputs(&encoder.dims, &encoder.layers).into_iter().zip([
            &encoder.s.hidden,
            &encoder.s.heads,
            &encoder.s.ff,
        ]) {
            let tys: Vec<SiteTy> = sites.iter().map(|p| p.ty).collect();
            let planned = DenseActs::bytes_of(&tys, (encoder.s.chunk, width));
            assert_eq!(acts.bytes(), planned, "{width} wide: the plan's bytes");
        }
        products.of(&mut encoder);
        let (error, band) = products.held();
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
                .map(|(got, want)| error(got, want, k))
                .collect();
            let readout = worst(&pass.rows[0], &f32s(format!("{i}.last")).data, k);
            println!(
                "{products:?} read {i}: {} ids, layers {errors:.4?}, readout {readout:.4}",
                ids.len()
            );
            assert_eq!(errors.len(), layers.shape[0]);
            let row = readout
                < match products {
                    Products::Native => NATIVE_ROW_BAND,
                    Products::Wide => BAND,
                };
            assert!(
                errors.iter().all(|&e| e < band) && row,
                "read {i}: past the band of {band}"
            );
            first.get_or_insert(pass.rows);
        }
        let again = encoder
            .pass(&reads[0], &[reads[0].len() - 1], false)
            .expect("the first read again");
        assert_eq!(Some(again.rows), first, "a read after a longer one moved");
    }
}

/// A read past the positions where the release starts to scale its queries: the rows on both sides
/// of the chunks' and the scale's edges are the release's, at the launch's chunk and at a small one,
/// and where the queries are scaled, nearer to it than to the same read with no scale, which moves a
/// row less than [`BAND`] and so less than the native products' rounding.
#[test]
#[ignore = "hw: needs a CUDA card and $BLOOMERY_DATA/nemotron-decision/layers on the box"]
fn hw_a_long_read_is_the_releases() {
    let dir = refset::data_dir().join("nemotron-decision/layers");
    let want = Safetensors::open(&dir.join("long.safetensors")).expect("the release's long read");
    let whole = |name: &str| want.i64s(name).expect("a reference tensor");
    let ids: Vec<u32> = whole("ids").iter().map(|&id| id as u32).collect();
    let at: Vec<usize> = whole("at").iter().map(|&p| p as usize).collect();
    let rows = want.tensor("rows").expect("the rows");
    let unscaled = want.tensor("unscaled").expect("the rows without the scale");
    for (products, chunk) in [
        (Products::Wide, CHUNK),
        (Products::Wide, 1000),
        (Products::Native, CHUNK),
    ] {
        let folder::Opened { header, source, .. } =
            folder::open(&dir.join("cut")).expect("the cut");
        let gpu = Gpu::new().expect("a card");
        let mut encoder = Encoder::build(header, (ids.len(), chunk), gpu, |_, gpu| {
            on_card(&source, gpu)
        })
        .expect("the encoder of the cut");
        products.of(&mut encoder);
        let k = encoder.dims.hidden;
        let got = encoder.pass(&ids, &at, false).expect("a pass").rows;
        let errors = |rows: &[f32]| -> Vec<f32> {
            let pairs = got.iter().zip(rows.chunks_exact(k));
            pairs.map(|(got, want)| worst(got, want, k)).collect()
        };
        let (to, off) = (errors(&rows.data), errors(&unscaled.data));
        println!(
            "{products:?} {} ids, {chunk} a launch: rows {at:?} {to:.4?}, to no scale {off:.4?}",
            ids.len()
        );
        assert_eq!(to.len(), at.len());
        let (_, band) = products.held();
        if products == Products::Native {
            let mean = to.iter().sum::<f32>() / to.len() as f32;
            assert!(mean < band, "past the band of {band}");
            continue;
        }
        assert!(to.iter().all(|&e| e < band), "past the band of {band}");
        let every = encoder.dims.scale.every as usize;
        let scaled: Vec<usize> = (0..at.len()).filter(|&i| at[i] >= every).collect();
        assert!(
            !scaled.is_empty() && scaled.iter().all(|&i| to[i] < off[i]),
            "the queries' scale is not the release's"
        );
    }
}

/// The chunks of a read cover it in order, none past the launch's positions or across a step of the
/// queries' factor, and each carries the release's factor of its positions.
#[test]
fn a_chunk_holds_one_query_factor() {
    let dims = Dims {
        layers: 1,
        hidden: 4096,
        heads: 32,
        kv: 8,
        ff: 14_336,
        vocab: 131_072,
        eps: 1e-5,
        scale: QueryScale {
            beta: 0.1,
            every: 16_384,
        },
        most: 131_072,
    };
    for (n, most) in [(1, 4096), (4096, 4096), (16_385, 4096), (131_072, 5000)] {
        let chunks = dims.chunks(n, most);
        let mut at = 0;
        for c in &chunks {
            assert_eq!(c.at, at);
            assert!(c.n >= 1 && c.n <= most);
            for p in [c.at, c.at + c.n - 1] {
                let want = 1.0 + 0.1 * (1.0 + (p / 16_384) as f64).ln();
                assert!((f64::from(c.scale) - want).abs() < 1e-6, "position {p}");
            }
            at += c.n;
        }
        assert_eq!(at, n);
    }
}

/// The largest relative error of a row under [`Products::Wide`]: twice and a bit the largest measured
/// (0.0212, a layer of the cut; the long read's rows 0.0123, RTX 5090). A causal mask's is at least 0.36 on these reads (`layers/check.txt`).
const BAND: f32 = 0.05;

/// The mean relative error of a layer's rows under [`Products::Native`], whose activations hold 4 and
/// 8 bits: 1.3 times the largest measured (0.1557, RTX 5090). transformers' rows with the release's own
/// activation quantization are at most 0.1537 (`tools/ref/nemotron_decision_layers.py --activations`).
const NATIVE_BAND: f32 = 0.2;

/// The relative error of the readout's row under [`Products::Native`]: 1.5 times the largest measured
/// (0.2353), under a causal mask's 0.362.
const NATIVE_ROW_BAND: f32 = 0.35;

/// A token table whose rows read a tensor scale is refused by name, not decoded without it; a BF16
/// table, which the release holds, is decoded. Mutant: `host_rows` admits every type.
#[test]
fn a_token_table_that_reads_a_tensor_scale_is_refused_by_name() {
    let err = host_rows(GgmlType::NVFP4, "token_embd.weight")
        .expect_err("an NVFP4 table is refused")
        .to_string();
    assert!(
        err.contains(PASS)
            && err.contains("token_embd.weight")
            && err.contains(&GgmlType::NVFP4.to_string()),
        "{err}"
    );
    assert!(host_rows(GgmlType::BF16, "token_embd.weight").is_ok());
}
