use super::{BIAS, Int8Host, RUN, col_scale_at, round, row_scale_at, scales};

/// A scale has 22 significant bits and is a 127th of the magnitude or the next such value over it, so no code
/// passes 127 and a value is off by at most half a scale; a block of zeros has a finite scale; a magnitude that is not
/// finite has a NaN one. Mutants: the two low bits kept, 128 for 127, the bias left out of the code.
#[test]
fn a_scale_covers_its_values() {
    for amax in [
        0.0f32,
        1e-38,
        3.1e-5,
        0.999_999_9,
        1.0,
        127.0,
        4.5e7,
        3.4e38,
    ] {
        let (s, inv) = round::scale(amax);
        assert!(s.is_normal() && inv.is_normal(), "{amax:e}: {s:e} {inv:e}");
        assert_eq!(s.to_bits() & 3, 0, "{amax:e}");
        let exact = f64::from(BIAS) * f64::from(s);
        assert!(exact > f64::from(f32::MAX) || f64::from(exact as f32) == exact);
        assert!(f64::from(amax) <= 127.000_1 * f64::from(s), "{amax:e}");
        if amax > 1e-30 {
            assert!(f64::from(amax) >= 126.999 * f64::from(s), "{amax:e}");
        }
        for i in 0..=1000 {
            let v = amax * (i as f32 / 500.0 - 1.0);
            let code = round::word([v, -v, 0.0, amax], inv)
                .to_le_bytes()
                .map(|b| b as i8);
            assert_eq!((code[0], code[2]), (-code[1], 0), "{v:e}");
            let off = (f64::from(code[0]) * f64::from(s) - f64::from(v)).abs();
            assert!(off <= 0.500_1 * f64::from(s), "{v:e} under {s:e}");
        }
    }
    assert_eq!(
        round::word([1.0, -1.0, 0.0, 0.5], round::scale(1.0).1),
        0x4000_817f
    );
    for amax in [f32::INFINITY, f32::NAN] {
        // The writers hand a magnitude that is not finite on as an infinity; a NaN is none either.
        assert!(round::scale(amax).0.is_nan());
    }
}

/// The scale planes' indices are one to one over whole tiles, and the eight a lane reads are its own rows' and
/// columns'. Mutants: `row / 8 % 8` by `row / 16`, the pair's bit dropped.
#[test]
fn the_scale_planes_have_a_place_a_scale() {
    const BLOCKS: usize = 3;
    for (n, at) in [
        (256, row_scale_at as fn(usize, usize, usize) -> usize),
        (256, col_scale_at),
    ] {
        let mut seen = vec![false; n * BLOCKS];
        for line in 0..n {
            for b in 0..BLOCKS {
                assert!(!std::mem::replace(&mut seen[at(line, b, BLOCKS)], true));
            }
        }
    }
    for b in 0..BLOCKS {
        for i in 0..8 {
            assert_eq!(
                row_scale_at(64 + 5 + 8 * i, b, BLOCKS),
                row_scale_at(64 + 5, b, BLOCKS) + i
            );
            assert_eq!(
                col_scale_at(96 + 6 + 8 * (i / 2) + i % 2, b, BLOCKS),
                col_scale_at(96 + 6, b, BLOCKS) + i
            );
        }
        assert!(row_scale_at(69, b, BLOCKS).is_multiple_of(8));
        assert!(col_scale_at(102, b, BLOCKS).is_multiple_of(8));
    }
}
/// A block counts as an outlier's from a largest value eleven times its root mean square: where its codes are off by more
/// than MXFP8's 0.024. Mutants: the 256 left out, `>` by `<`, `PEAK` at 4 or 16.
#[test]
fn an_outliers_block_is_one_int8_rounds_worse_than_mxfp8() {
    for (peak, over) in [
        (1.5f32, false),
        (5.0, false),
        (13.0, false),
        (25.0, true),
        (50.0, true),
    ] {
        let mut v: [f32; RUN] = std::array::from_fn(|i| 1.0 + i as f32 / 512.0);
        v[77] = -peak;
        let squares = (v.as_chunks::<4>().0.iter())
            .map(|v| round::squares(*v))
            .sum::<f32>();
        assert_eq!(round::over(peak, squares), over, "{peak}");
        let (s, inv) = round::scale(peak);
        let off = v.iter().map(|&v| {
            let code = round::word([v; 4], inv) as u8 as i8;
            (f64::from(code) * f64::from(s) - f64::from(v)).powi(2)
        });
        let off = (off.sum::<f64>() / f64::from(squares)).sqrt();
        assert!(off < 0.036 && (off > 0.024) == over, "{peak}: off by {off}");
    }
    assert!(!round::over(0.0, 0.0), "a block of zeros");
}

/// The card's planes of every type hold the file's values to half a scale, the scale the least of its run; a product is
/// [`super::Int8Host::cell`] bit for bit, and its BF16 store that cell's rounding, over one column and over widths at each
/// side of a tile's; in parts of one, two, three and six runs, cell for cell, it is [`super::Int8Host::part`]; neither
/// writes a cell past its last. A matrix written in another's place takes nothing of it. The outliers' blocks are counted, a
/// matrix's and the columns'. A column with a value that is not finite raises `QuantColumn`, its outputs are NaN and the
/// others keep their bits.
///
/// Mutants of the tile (`tile.rs`): `col < o.n` dropped from the store; the products held over the last barrier left out
/// behind the last stage; a stage's held rows read behind the barrier, out of the next stage's buffer; a run's scales
/// read before the last run's two late closes; the last of those closes skipped behind the last stage; a part's first run
/// left at 0; a part's cells written at the first part's. Of the columns: counted into word 0.
#[cfg(bloomery_nvfp4_mma)]
#[test]
#[ignore = "needs a card with the native tensor-core products"]
fn hw_an_int8_product_is_its_rule_at_every_width() -> Result<(), crate::GpuError> {
    use super::{Int8Host, Int8Twin, scales};
    use crate::FaultSite;
    use crate::gemm::twin::tests::{TYPES8, stack};
    use crate::gemm::{GemmAct32, MmaForm};
    use cuda_core::DeviceBuffer;
    use gguf::GgmlType;
    const ROWS: usize = 200;
    // A run is four stages and the tile's shared memory holds three: every stage of a run stands in each of its buffers
    // once the lines are three runs, and six also cut into equal parts of one, two and three.
    const RUNS: usize = 6;
    const K: usize = RUNS * RUN;
    const COLS: usize = 300;
    const SPARE: f32 = 7.5;
    let gpu = crate::Gpu::new()?;
    let (stream, sink) = (gpu.stream(), gpu.unlabelled_sink());
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut x: Vec<f32> = (0..COLS * K)
        .map(|i| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let v = (state >> 40) as f32 / 8_388_608.0 - 1.0;
            if i % 769 == 5 { 50.0 } else { v }
        })
        .collect();
    let column_outliers = (0..COLS * K / RUN)
        .filter(|b| (b * RUN..(b + 1) * RUN).any(|i| i % 769 == 5))
        .count() as u64;
    let good = DeviceBuffer::from_host(stream, &x)?;
    x[3 * K + 300] = f32::INFINITY;
    x[130 * K] = f32::NAN;
    let bad = DeviceBuffer::from_host(stream, &x)?;
    let dims = (ROWS, K);
    let mut twin = Int8Twin::new(&gpu, &[(ROWS * K, scales(ROWS, K)); 2])?;
    // The two u32 counters beside the slots.
    assert_eq!(twin.bytes(), 2 * (ROWS * K + 4 * 256 * K / RUN) + 8);
    let act = || GemmAct32::with_planes(stream, COLS, K, false)?.with_form(stream, MmaForm::Int8);
    let mut a = act()?;
    twin.columns(stream, &good, COLS, &mut a, sink)?;
    let counts = twin.take_outliers(stream)?.expect("blocks made");
    assert_eq!(counts.rows, [column_outliers, (COLS * K / RUN) as u64]);
    assert_eq!(counts.weights, [0, 0]);
    for (ty, bb, d_at) in TYPES8 {
        let (words, want) = stack(ty, bb, ROWS * K / RUN, d_at);
        let w = crate::DeviceTensor::upload(stream, &words, 1, words.len())?;
        twin.write(&gpu, 0, (ty, &w), dims)?;
        let p = Int8Host::of(stream, twin.planes(0, dims)?, (&good, COLS, &a))?;
        for (r, want) in want.as_chunks::<K>().0.iter().enumerate() {
            let (got, scales) = (p.row_values(r), p.row(r));
            for (b, want) in want.as_chunks::<RUN>().0.iter().enumerate() {
                let s = f64::from(scales[b * RUN].1);
                let amax = want.iter().fold(0.0f64, |m, v| m.max(f64::from(v.abs())));
                assert!(
                    amax <= 127.001 * s && amax >= 126.999 * s,
                    "{ty} row {r}: {s:e} for {amax:e}"
                );
                for (got, want) in got[b * RUN..].iter().zip(want) {
                    let off = (got - f64::from(*want)).abs();
                    assert!(off <= 0.501 * s, "{ty} row {r}: {got:e} for {want:e}");
                }
            }
        }
    }
    let made = (TYPES8.len() * ROWS * K / RUN) as u64;
    let counts = twin.take_outliers(stream)?.expect("blocks made");
    assert_eq!((counts.weights[1], counts.rows), (made, [0, 0]));
    assert_eq!(twin.take_outliers(stream)?, None);
    let p = Int8Host::of(stream, twin.planes(0, dims)?, (&good, COLS, &a))?;
    // The cells of `n` columns in `parts` parts, as a product leaves them; the same bits for a column at every width.
    let rule = |n: usize, parts: usize| -> Vec<f32> {
        let of = |i: usize| (i / (n * ROWS), parts);
        (0..parts * n * ROWS)
            .map(|i| p.part(i % ROWS, i / ROWS % n, of(i)))
            .collect()
    };
    let whole = rule(COLS, 1);
    // To nearest even, of a finite value.
    let bf16 = |v: f32| {
        let bits = v.to_bits();
        ((bits + 0x7fff + (bits >> 16 & 1)) >> 16) as u16
    };
    for n in [1usize, 127, 129, 256, COLS] {
        let mut y = DeviceBuffer::from_host(stream, &vec![SPARE; COLS * ROWS + 64])?;
        let mut h = DeviceBuffer::from_host(stream, &vec![0x1234u16; COLS * ROWS + 64])?;
        twin.columns(stream, &good, n, &mut a, sink)?;
        let w = twin.planes(0, dims)?;
        assert!(twin.gemm(stream, w, (&good, n, &a), (&mut y).into())?);
        assert!(twin.gemm(
            stream,
            w,
            (&good, n, &a),
            crate::gemm::ProductOut::Bf16(&mut h)
        )?);
        assert!(
            !twin.gemm(stream, w, (&bad, n, &a), (&mut y).into())?,
            "other rows"
        );
        let (got, got16) = (y.to_host_vec(stream)?, h.to_host_vec(stream)?);
        for (i, want) in whole.iter().take(n * ROWS).enumerate() {
            let at = (i % ROWS, i / ROWS);
            assert_eq!(got[i].to_bits(), want.to_bits(), "{n} columns: cell {at:?}");
            assert_eq!(got16[i], bf16(*want), "{n} columns as BF16: cell {at:?}");
        }
        let past = (&got[n * ROWS..], &got16[n * ROWS..]);
        assert!(
            past.0.iter().all(|v| *v == SPARE) && past.1.iter().all(|v| *v == 0x1234),
            "{n} columns: a cell past the last"
        );
    }
    for (parts, n) in [1, 2, 3, RUNS]
        .into_iter()
        .flat_map(|parts| [1, 129].map(|n| (parts, n)))
    {
        let want = rule(n, parts);
        let mut y = DeviceBuffer::from_host(stream, &vec![SPARE; want.len() + 64])?;
        twin.columns(stream, &good, n, &mut a, sink)?;
        let form = a.form_of(MmaForm::Int8, &good, n).expect("just written");
        let (w, x) = (twin.planes(0, dims)?, (&form.words, &form.scales, n));
        assert!(
            twin.gemm_parts(stream, w, x, 4, &mut y).is_err(),
            "four parts of {RUNS} runs"
        );
        twin.gemm_parts(stream, w, x, parts, &mut y)?;
        let got = y.to_host_vec(stream)?;
        for (i, (got, want)) in got.iter().zip(&want).enumerate() {
            let at = (i / (n * ROWS), i % ROWS, i / ROWS % n);
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "{parts} parts of {n} columns: part, row and column {at:?}"
            );
        }
        assert!(
            got[want.len()..].iter().all(|v| *v == SPARE),
            "{parts} parts of {n} columns: a cell past the last"
        );
    }
    assert_eq!(gpu.take_fault()?, None);
    let mut y = DeviceBuffer::from_host(stream, &vec![SPARE; COLS * ROWS])?;
    twin.columns(stream, &bad, COLS, &mut a, sink)?;
    assert!(twin.gemm(
        stream,
        twin.planes(0, dims)?,
        (&bad, COLS, &a),
        (&mut y).into()
    )?);
    let fault = gpu.take_fault()?.expect("a refused column");
    assert_eq!(fault.code, FaultSite::QuantColumn as u32);
    for (i, (got, want)) in y.to_host_vec(stream)?.iter().zip(&whole).enumerate() {
        let (r, c) = (i % ROWS, i / ROWS);
        if c == 3 || c == 130 {
            assert!(got.is_nan(), "row {r} of the refused column {c}");
        } else {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "row {r} column {c} beside them"
            );
        }
    }
    let w = crate::DeviceTensor::upload(stream, &[0u32; 36], 1, 36)?;
    assert!(
        twin.write(&gpu, 0, (GgmlType::Q8_0, &w), dims).is_err(),
        "a type with no twin"
    );
    assert!(
        twin.write(&gpu, 0, (GgmlType::Q4_K, &w), (ROWS + 1, K))
            .is_err(),
        "past the slot"
    );
    assert!(
        Int8Twin::new(&gpu, &[(200, 1)]).is_err(),
        "no whole super-block"
    );
    Ok(())
}

/// On a card whose every core holds a block, a column's cells keep the bits they have in a product of its tile alone: the
/// walk holds products over a barrier, so its blocks must not lean on a quiet card. Every cell, of 4,096 columns. A defect
/// that both products share is the rule's to find ([`hw_an_int8_product_is_its_rule_at_every_width`]).
/// Mutant: the columns a tile reads wrapped at 2,048, which no narrower product shows.
#[cfg(bloomery_nvfp4_mma)]
#[test]
#[ignore = "needs a card with the native tensor-core products"]
fn hw_an_int8_cell_keeps_its_bits_on_a_full_card() -> Result<(), crate::GpuError> {
    use super::{Int8Twin, scales};
    use crate::gemm::twin::tests::{TYPES8, stack};
    use crate::gemm::{GemmAct32, MmaForm};
    use cuda_core::DeviceBuffer;
    const ROWS: usize = 1536;
    const K: usize = 6 * RUN;
    const COLS: usize = 4096;
    const TILE: usize = 128;
    let gpu = crate::Gpu::new()?;
    let (stream, sink) = (gpu.stream(), gpu.unlabelled_sink());
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let x: Vec<f32> = (0..COLS * K)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / 8_388_608.0 - 1.0
        })
        .collect();
    let mut twin = Int8Twin::new(&gpu, &[(ROWS * K, scales(ROWS, K))])?;
    let (ty, bb, d_at) = TYPES8[0];
    let (words, _) = stack(ty, bb, ROWS * K / RUN, d_at);
    let w = crate::DeviceTensor::upload(stream, &words, 1, words.len())?;
    twin.write(&gpu, 0, (ty, &w), (ROWS, K))?;
    let cells = |x: &[f32]| -> Result<Vec<f32>, crate::GpuError> {
        let n = x.len() / K;
        let x = DeviceBuffer::from_host(stream, x)?;
        let mut a =
            GemmAct32::with_planes(stream, n, K, false)?.with_form(stream, MmaForm::Int8)?;
        twin.columns(stream, &x, n, &mut a, sink)?;
        let mut y = DeviceBuffer::from_host(stream, &vec![f32::NAN; n * ROWS])?;
        let w = twin.planes(0, (ROWS, K))?;
        assert!(twin.gemm(stream, w, (&x, n, &a), (&mut y).into())?);
        Ok(y.to_host_vec(stream)?)
    };
    let full = cells(&x)?;
    for (t, (x, got)) in (x.chunks(TILE * K).zip(full.chunks(TILE * ROWS))).enumerate() {
        for (i, (got, want)) in got.iter().zip(cells(x)?).enumerate() {
            let at = (i % ROWS, t * TILE + i / ROWS);
            assert_eq!(got.to_bits(), want.to_bits(), "row and column {at:?}");
        }
    }
    assert_eq!(gpu.take_fault()?, None);
    Ok(())
}

/// A cell's part is the cell of the lines cut to that part's runs, and one part is the whole cell. Mutants: the part's
/// first run left at 0; a part's runs counted from the lines' whole.
#[test]
fn a_part_of_a_cell_is_the_cell_of_its_runs() {
    const RUNS: usize = 8;
    // One row and one column of `runs`, each code and scale its run's and its place's own.
    let host = |runs: std::ops::Range<usize>| {
        let (k, n) = (runs.len() * RUN, scales(1, runs.len() * RUN));
        let (mut q, mut xq) = (Vec::new(), Vec::new());
        let (mut s, mut d) = (vec![f32::NAN; n], vec![f32::NAN; n]);
        for (b, run) in runs.enumerate() {
            let code = |i: usize| ((i * 31 + run * 17) % 255) as u8;
            for i in (0..RUN).step_by(4) {
                q.push(u32::from_le_bytes([0, 1, 2, 3].map(|j| code(i + j))));
                xq.push(u32::from_le_bytes(
                    [0, 1, 2, 3].map(|j| code(3 * (i + j) + 7)),
                ));
            }
            s[row_scale_at(0, b, k / RUN)] = round::scale(1.0 + run as f32).0;
            d[col_scale_at(0, b, k / RUN)] = round::scale(0.3 + 0.1 * run as f32).0;
        }
        Int8Host { q, s, xq, d, k }
    };
    let whole = host(0..RUNS);
    assert_eq!(
        whole.part(0, 0, (0, 1)).to_bits(),
        whole.cell(0, 0).to_bits()
    );
    for parts in [2, 4, 8] {
        let n = RUNS / parts;
        for p in 0..parts {
            let want = host(p * n..(p + 1) * n).cell(0, 0);
            let got = whole.part(0, 0, (p, parts));
            assert_eq!(got.to_bits(), want.to_bits(), "part {p} of {parts}");
        }
    }
}
