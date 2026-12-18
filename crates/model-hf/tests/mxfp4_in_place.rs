//! The MXFP4 expert stacks of a Mistral 5 checkpoint folder, held where the folder stores them (`gguf::GgmlType::MXFP4_ROWS`: OCP's
//! code and scale planes, no copy), dotted by the host's planes kernel on the folder's own rows.
//!
//! The folder opens through the front door (`folder::open_untokenized`). Every routed stack of its header is `MXFP4_ROWS` in a located
//! `Place::Stack`. For a spread of stacks and experts, each row of the folder's planes dots against quantized columns to (1) the value
//! of qdot's blocks kernel on the same row in ggml's blocks, bit for bit, (2) the dequantized row against the unquantized column within
//! the activation's half step a value, and (3) the production batch call's value for every cell; and the card's bytes — the part
//! source's MXFP4 blocks of the same experts, the bytes a load uploads — are the blocks the planes convert to, byte for byte.
//!
//! `#[ignore]`d: it needs a folder by path, which the tree never carries.
//!
//! ```text
//! BLOOMERY_M5_FOLDER=/models/NemoChonk-Nano-95B-A7B-Preview \
//!   cargo test -p bloomery-model-hf --release --test mxfp4_in_place -- --ignored --nocapture
//! ```

use std::path::PathBuf;

use gguf::{GgmlType, Place};
use model::part::{Source, Take};
use model::placement::ExpertList;
use model_hf::arch::mistral5::Checkpoint;
use model_hf::folder::{self, Ask};

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

/// One planes row as ggml's MXFP4 blocks: per 32 values the scale byte, then 16 bytes with value `j` the low nibble of byte `j` and
/// value `j + 16` the high, where the planes hold value `2i` and `2i + 1` of code byte `i`.
fn blocks_of(codes: &[u8], scales: &[u8], out: &mut Vec<u8>) {
    for (b, &scale) in scales.iter().enumerate() {
        let code = |j: usize| {
            let byte = codes[16 * b + j / 2];
            if j.is_multiple_of(2) {
                byte & 0xF
            } else {
                byte >> 4
            }
        };
        out.push(scale);
        out.extend((0..16).map(|j| code(j) | (code(j + 16) << 4)));
    }
}

fn column(rng: &mut Lcg, k: usize, spread: i32) -> Vec<f32> {
    (0..k)
        .map(|_| {
            let v = (rng.next() % 2001) as f32 / 2000.0 - 0.5;
            v * 2f32.powi(spread * (rng.next() % 3) as i32 - spread)
        })
        .collect()
}

#[test]
#[ignore = "needs BLOOMERY_M5_FOLDER"]
fn the_folders_planes_dot_as_the_blocks_do_and_are_the_cards_blocks() {
    let dir = PathBuf::from(
        std::env::var("BLOOMERY_M5_FOLDER")
            .expect("BLOOMERY_M5_FOLDER names the checkpoint folder"),
    );
    let opened = folder::open_untokenized::<Checkpoint>(&dir, Ask::default())
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    let header = &opened.header;
    let mut stacks: Vec<gguf::TensorInfo> = header
        .iter_tensors()
        .filter(|(_, t)| t.name.ends_with("_exps.weight"))
        .map(|(_, t)| t.clone())
        .collect();
    stacks.sort_by(|a, b| a.name.cmp(&b.name));
    assert!(!stacks.is_empty(), "the header holds no routed stack");
    for t in &stacks {
        assert_eq!(t.ty, GgmlType::MXFP4_ROWS, "{} is held as {}", t.name, t.ty);
        assert!(
            matches!(header.place(&t.name), Some(Place::Stack { .. })),
            "{} is not a located stack",
            t.name
        );
        let [k, rows, n_expert] = t.dims[..] else {
            panic!("{}: dims {:?} are not a stack's", t.name, t.dims)
        };
        assert_eq!(
            t.nbytes,
            n_expert * (rows * k / 2 + rows * k / 32),
            "{}: the planes' bytes",
            t.name
        );
    }
    println!(
        "{} routed stacks, every one MXFP4_ROWS in place",
        stacks.len()
    );

    let mut rng = Lcg(0x4d58_4650_3449);
    let picks = [0, stacks.len() / 3, stacks.len() / 2, stacks.len() - 1];
    let (mut cells, mut worst_rel) = (0usize, 0.0f64);
    let mut no_scale_ff = 0usize;
    for &i in &picks {
        let t = &stacks[i];
        let [k, rows, n_expert] = t.dims[..] else {
            unreachable!()
        };
        let (k, rows, n_expert) = (k as usize, rows as usize, n_expert as usize);
        let mut experts = vec![0usize, 1.min(n_expert - 1), n_expert / 2, n_expert - 1];
        experts.sort_unstable();
        experts.dedup();
        let list = ExpertList::new(experts.iter().map(|&e| e as u32).collect(), n_expert as u64)
            .expect("an expert list");
        // The card's bytes: the part source's blocks of the same experts, in ascending order.
        let planned = opened
            .source
            .plan(|name, _, _| {
                Ok::<_, String>(if name == t.name {
                    Take::Experts(list.clone())
                } else {
                    Take::Skip
                })
            })
            .unwrap_or_else(|e| panic!("{}: the part source's plan: {e}", t.name));
        assert_eq!(planned.len(), 1, "{}: one part planned", t.name);
        let part = opened
            .source
            .read(&planned[0])
            .unwrap_or_else(|e| panic!("{}: the part source's read: {e}", t.name));
        assert_eq!(part.info.ty, GgmlType::MXFP4, "{}: the card's type", t.name);
        let card: Vec<u8> = part.spans().concat();
        let mut want_card = Vec::with_capacity(card.len());

        let cols: Vec<Vec<f32>> = (0..11).map(|c| column(&mut rng, k, 1 + c % 3)).collect();
        let packed: Vec<Vec<u8>> = cols
            .iter()
            .map(|c| {
                let mut a = vec![0u8; qdot::col_bytes(GgmlType::MXFP4_ROWS, k)];
                qdot::quantize_col(GgmlType::MXFP4_ROWS, c, &mut a);
                a
            })
            .collect();
        for &e in &experts {
            let m = header
                .matrix(&t.name, e)
                .unwrap_or_else(|er| panic!("{} expert {e}: {er}", t.name));
            assert_eq!(
                m.codes.len(),
                rows * k / 2,
                "{} expert {e}: code plane",
                t.name
            );
            assert_eq!(
                m.block_scales.len(),
                rows * k / 32,
                "{} expert {e}: scale plane",
                t.name
            );
            no_scale_ff += m.block_scales.iter().filter(|&&s| s == 0xFF).count();
            let mut batch = vec![f32::NAN; rows * packed.len()];
            qdot::dot_mxfp4_planes_rows_cols(
                (m.codes, m.block_scales),
                0..rows,
                k,
                (packed.len(), |j| packed[j].as_slice()),
                |r, j, v| batch[r * packed.len() + j] = v,
            );
            let mut blocks = Vec::with_capacity(k / 32 * 17);
            for r in 0..rows {
                let (cr, sr) = (
                    &m.codes[r * k / 2..][..k / 2],
                    &m.block_scales[r * k / 32..][..k / 32],
                );
                blocks.clear();
                blocks_of(cr, sr, &mut blocks);
                want_card.extend_from_slice(&blocks);
                let mut w = vec![0.0f32; k];
                gguf::quant::dequant_row(GgmlType::MXFP4, &blocks, &mut w).unwrap();
                for (j, (acol, xc)) in packed.iter().zip(&cols).enumerate() {
                    let at = format!("{} expert {e} row {r} column {j}", t.name);
                    let planes = qdot::dot_mxfp4_planes_row(cr, sr, acol, k);
                    let via = qdot::dot_row(GgmlType::MXFP4, &blocks, acol, k).unwrap();
                    assert_eq!(
                        planes.to_bits(),
                        via.to_bits(),
                        "{at}: planes {planes} against the blocks' {via}"
                    );
                    assert_eq!(
                        batch[r * packed.len() + j].to_bits(),
                        planes.to_bits(),
                        "{at}: the batch call"
                    );
                    let exact: f64 = w
                        .iter()
                        .zip(xc)
                        .map(|(a, b)| f64::from(*a) * f64::from(*b))
                        .sum();
                    let half_step: f64 = (0..k / 32)
                        .map(|b| {
                            let xb = &xc[32 * b..32 * b + 32];
                            let amax = xb.iter().fold(0.0f32, |a, v| a.max(v.abs()));
                            let wsum: f32 = w[32 * b..32 * b + 32].iter().map(|v| v.abs()).sum();
                            f64::from(wsum) * f64::from(amax) / 127.0 / 2.0
                        })
                        .sum();
                    let band = half_step * 1.05 + 1e-5 * exact.abs() + 1e-4;
                    let err = (f64::from(planes) - exact).abs();
                    assert!(
                        err <= band,
                        "{at}: {planes} against the dequantized {exact} (band {band})"
                    );
                    worst_rel = worst_rel.max(err / band);
                    cells += 1;
                }
            }
        }
        assert_eq!(card.len(), want_card.len(), "{}: the card's bytes", t.name);
        assert!(
            card == want_card,
            "{}: the part source's blocks are not the blocks the planes convert to",
            t.name
        );
        println!(
            "{}: {}x{} x {} experts, planes == blocks bit for bit, the card's {} bytes == the planes' blocks",
            t.name,
            rows,
            k,
            n_expert,
            card.len()
        );
    }
    println!(
        "{cells} cells; worst error / band {worst_rel:.3}; scale bytes 0xFF in the sampled experts: {no_scale_ff}"
    );
}
