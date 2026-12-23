//! GPU gate for the bulk prompt's products (`bloomery_gpu::gemm::bulk`): the
//! MXFP8 form of a chunk's rows (`enqueue_form`), the dense W8A8 product over
//! it (`enqueue_mxfp8_w8a8_bulk`) and the grouped expert products. Synthetic
//! planes, no model file. On a build without the block-scaled tensor cores the
//! kernels must say they are not there, and nothing else runs.
//!
//! - `form`: identity weights pick one quantized value a cell, so every output
//!   is a value of the form, bit for bit the host quantizer's
//!   ([`quantized`]): blocks of every magnitude, ties, E4M3 subnormals, zero
//!   blocks and an `amax` on a power of two times 448.
//! - `exact`: weights and rows of few binary digits, so every product and
//!   partial sum is exact in f32 and an output has one value whatever the order;
//!   every cell equals the host's sum. The shapes leave the last tile of either
//!   side partly empty and reach thousands of rows.
//! - `band`: random codes and scales against the f64 sum over the quantized
//!   rows, within `γ(K) · Σ|w x|`; the same launch's bits twice, the bits of a
//!   launch over the first rows alone (a cell never reads its neighbours), the
//!   BF16 cells equal to the F32 ones rounded, and every cell the bits of
//!   `enqueue_mxfp8_w8a8` over that launch's own form of the same rows.
//! - `nonfinite`: a NaN and an infinity make their rows' outputs NaN, raise
//!   `F32Product`, and leave every other row its bits.
//! - `refused`: a K the form does not hold, more rows than it was filled with, a
//!   short output, no rows and a weight of other scales, each by name.
//! - `expert_down`: an MXFP4 stack over a route with host slots, a refused slot
//!   and tiles of every length: exact products against the host's sums, host
//!   slots left as they were, the refused one NaN; and random codes at the
//!   model's down shape within the band.
//! - `expert_up`: the up product's activation rows, read back through an identity
//!   down: the host's clamped square of the exact sum, quantized. `tanh` is not
//!   correctly rounded on either side, so a value may land one E4M3 step off; no
//!   more than one cell in a thousand does, and none by more. A dense product
//!   over those rows is refused by name: no quantizer launch wrote them.
//!
//! `--bench-kernels` runs no case: it prices the launches at Mistral 5 Nano's
//! dense shapes (`bench op=w8a8_<rows>x<k>_n<n>`, beside `bulkform_<k>_n<n>`),
//! through `shared/bench.rs`.
//! `--bench-arm <op>` keeps the arms whose name starts with `<op>`. Nothing
//! there asserts on a result.

#[path = "shared/bench.rs"]
#[allow(dead_code, reason = "this gate times launches, not graph replays")]
mod bench_arm;

fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_bulk", gate::run())
}

mod gate {
    use bloomery_gpu::gemm::{
        BULK_LINE, BulkForm, BulkKernels, BulkStack, Gemm32Kernels, GemmAct32, GemmRoute, MmaForm,
        place_map,
    };
    use bloomery_gpu::hybrid::HOST;
    use bloomery_gpu::q8f32::{E4m3Scales, E4m3Weight};
    use bloomery_gpu::{DeviceTensor, Fault, FaultSite, Gpu, GpuError, LAYER_NONE};
    use bloomery_gpu_gates::rounding::gamma;
    use bloomery_gpu_gates::{GateError, GateRng, checks_failed, verdict};
    use cuda_core::{CudaStream, DeviceBuffer};
    use gguf::quant::fp32_to_bf16_bits;

    /// A cell no launch wrote.
    const SENT: f32 = -7.25e33;

    /// An MXFP8 weight's planes on the card.
    struct Planes {
        qs: DeviceTensor<u32>,
        e: DeviceTensor<u32>,
    }

    impl Planes {
        fn upload(
            stream: &CudaStream,
            (codes, scales): (&[u8], &[u8]),
            rows: usize,
            k: usize,
        ) -> Result<Planes, GateError> {
            Ok(Planes {
                qs: DeviceTensor::upload(stream, &words(codes), rows, k / 4)?,
                e: DeviceTensor::upload(stream, &words(scales), rows, k / BULK_LINE)?,
            })
        }

        fn weight(&self) -> E4m3Weight<'_> {
            E4m3Weight {
                qs: &self.qs,
                e: &self.e,
                scales: E4m3Scales::Mxfp8,
            }
        }
    }

    fn words(bytes: &[u8]) -> Vec<u32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .collect()
    }

    /// The value of a finite E4M3 code.
    fn e4m3(code: u8) -> f64 {
        let (e, m) = (i32::from(code >> 3 & 15), f64::from(code & 7));
        let v = if e == 0 {
            m * 2f64.powi(-9)
        } else {
            (1.0 + m / 8.0) * 2f64.powi(e - 7)
        };
        if code & 0x80 != 0 { -v } else { v }
    }

    /// The quantizer's values of one row, on the host: each 32-value block's
    /// scale `2^(exp - 127)`, `exp` the biased exponent of `amax · (1 / 448)`
    /// rounded up and held to 1..=254, and each value over that scale as E4M3
    /// (nearest, ties to even, saturated at 448) times the scale.
    fn quantized(row: &[f32]) -> Vec<f64> {
        let round = |v: f64| {
            let a = v.abs().min(448.0);
            let exp = ((a.to_bits() >> 52) as i32 - 1023).max(-6);
            let step = 2.0f64.powi(exp - 3);
            ((a / step).round_ties_even() * step).min(448.0).copysign(v)
        };
        row.as_chunks::<32>()
            .0
            .iter()
            .flat_map(|block| {
                let amax = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let bits = (amax * (1.0 / 448.0)).to_bits();
                let exp = ((bits >> 23) + u32::from(bits & 0x7f_ffff != 0)).clamp(1, 254);
                let scale = 2.0f64.powi(exp as i32 - 127);
                block
                    .iter()
                    .map(move |&v| round(f64::from(v) / scale) * scale)
            })
            .collect()
    }

    /// `rows` rows of `k` weights over random finite codes and block scales
    /// `2^-7 .. 2^0`: the planes' bytes and the values.
    fn random_weight(rows: usize, k: usize, seed: u64) -> (Vec<u8>, Vec<u8>, Vec<f64>) {
        let mut rng = GateRng(seed);
        let codes: Vec<u8> = (0..rows * k)
            .map(|_| rng.below(0x7f) as u8 | (rng.below(2) as u8) << 7)
            .collect();
        let scales: Vec<u8> = (0..rows * k / 32)
            .map(|_| 120 + rng.below(8) as u8)
            .collect();
        let values = codes
            .iter()
            .enumerate()
            .map(|(i, &c)| e4m3(c) * 2f64.powi(i32::from(scales[i / 32]) - 127))
            .collect();
        (codes, scales, values)
    }

    fn random_rows(n: usize, k: usize, seed: u64) -> Vec<f32> {
        let mut rng = GateRng(seed);
        (0..n * k)
            .map(|i| rng.uni(-1.0, 1.0) * 2f32.powi((i / 32 % 11) as i32 - 5))
            .collect()
    }

    pub fn run() -> Result<(), GateError> {
        let gpu = Gpu::new()?;
        let Some(bulk) = BulkKernels::load(gpu.context())? else {
            println!(
                "bulk case=native found=false: this build has no block-scaled tensor cores PASS"
            );
            return Ok(());
        };
        if std::env::args().any(|a| a == "--bench-kernels") {
            return bench(&gpu, &bulk);
        }
        let g32 = Gemm32Kernels::load(gpu.context())?;
        let dense = (&gpu, &bulk, &g32);
        let mut ok = form_case(dense)?;
        ok &= exact_case(dense)?;
        ok &= band_case(dense)?;
        ok &= nonfinite_case(dense)?;
        ok &= refused_case(dense)?;
        ok &= expert_down_case(&gpu, &bulk)?;
        ok &= expert_up_case(dense)?;
        if ok { Ok(()) } else { Err(checks_failed()) }
    }

    /// The card, the form's kernels and the dense tile's.
    type Kernels<'a> = (&'a Gpu, &'a BulkKernels, &'a Gemm32Kernels);

    /// `x`'s form and the product of `w` over it, F32 cells over a sentinel.
    fn product(
        (gpu, bulk, g32): Kernels<'_>,
        w: &Planes,
        x: &[f32],
        (rows, k, n): (usize, usize, usize),
    ) -> Result<Vec<f32>, GateError> {
        let stream = gpu.stream();
        let x = DeviceBuffer::from_host(stream, x)?;
        let mut form = BulkForm::new(stream, n, k)?;
        bulk.enqueue_form(stream, &x, n, &mut form, gpu.unlabelled_sink())?;
        let mut y = DeviceBuffer::from_host(stream, &vec![SENT; rows * n + 8])?;
        g32.enqueue_mxfp8_w8a8_bulk(stream, w.weight(), (&x, &form), n, &mut y)?;
        let mut got = y.to_host_vec(stream)?;
        if got[rows * n..].iter().any(|&v| v != SENT) {
            return Err("the product wrote past its last cell".into());
        }
        got.truncate(rows * n);
        Ok(got)
    }

    fn form_case((gpu, bulk, g32): Kernels<'_>) -> Result<bool, GateError> {
        let (k, n) = (256usize, 197usize);
        let mut rng = GateRng(0x6275_6c6b);
        let mut x = vec![0.0f32; n * k];
        for (b, block) in x.as_chunks_mut::<32>().0.iter_mut().enumerate() {
            let mag = 2.0f32.powi(rng.below(41) as i32 - 20);
            match b % 9 {
                0 => {}
                1 => {
                    let ties = [1.0625f32, 1.1875, 17.0, -17.0, 0.75 / 512.0, 0.25 / 512.0];
                    for (z, v) in block.iter_mut().enumerate() {
                        *v = mag * ties[z % ties.len()];
                    }
                    block[31] = mag * 448.0;
                }
                _ => {
                    for v in block.iter_mut() {
                        *v = mag * rng.uni(-1.0, 1.0) * 2.0f32.powi(-(rng.below(13) as i32));
                    }
                }
            }
        }
        let mut codes = vec![0u8; k * k];
        for r in 0..k {
            codes[r * k + r] = 0x38;
        }
        let w = Planes::upload(gpu.stream(), (&codes, &vec![0x7f; k * k / 32]), k, k)?;
        let got = product((gpu, bulk, g32), &w, &x, (k, k, n))?;
        let want: Vec<f64> = x.chunks_exact(k).flat_map(quantized).collect();
        let off = (0..k * n).filter(|&i| f64::from(got[i]) != want[i]).count();
        println!(
            "bulk case=form K={k} n={n} cells_off_reference={off} {}",
            verdict(off == 0)
        );
        Ok(off == 0)
    }

    fn exact_case((gpu, bulk, g32): Kernels<'_>) -> Result<bool, GateError> {
        let mut ok = true;
        for (rows, k, n) in [
            (128, 128, 192),
            (129, 128, 191),
            (128, 256, 193),
            (17, 640, 3),
            (257, 384, 385),
            (200, 128, 1793),
            (3072, 128, 4033),
        ] {
            let (mut codes, mut scales) = (vec![0u8; rows * k], vec![0u8; rows * k / 32]);
            for r in 0..rows {
                for b in 0..k / 32 {
                    scales[r * k / 32 + b] = 124 + ((r + b) % 7) as u8;
                    for z in 0..32 {
                        codes[r * k + 32 * b + z] =
                            [0x38, 0xb8, 0x30, 0x40, 0x40, 0x30, 0xb8, 0x38]
                                [(z + r + z / 8 + r / 128) % 8];
                    }
                }
            }
            let mut x = vec![0.0f32; n * k];
            for c in 0..n {
                for b in 0..k / 32 {
                    let scale = 2.0f32.powi(((c + b) % 5) as i32 - 2);
                    for z in 0..32 {
                        let j = (z + c + b + c / 192) % 8;
                        x[c * k + b * 32 + z] =
                            [0.0, 1.0625, 1.1875, 1.5, 1.75, -1.0625, -1.1875, -1.5][j]
                                * scale
                                * [1.0, 0.5, 0.25, 0.125][z / 8];
                    }
                }
            }
            let w = Planes::upload(gpu.stream(), (&codes, &scales), rows, k)?;
            let got = product((gpu, bulk, g32), &w, &x, (rows, k, n))?;
            let wh: Vec<f64> = codes
                .iter()
                .enumerate()
                .map(|(i, &c)| e4m3(c) * 2f64.powi(i32::from(scales[i / 32]) - 127))
                .collect();
            let xh: Vec<f64> = x.chunks_exact(k).flat_map(quantized).collect();
            let mut off = 0;
            let mut nonzero = 0;
            for c in 0..n {
                for r in 0..rows {
                    let sum: f64 = (0..k).map(|j| wh[r * k + j] * xh[c * k + j]).sum();
                    off += usize::from(f64::from(got[c * rows + r]) != sum);
                    nonzero += usize::from(sum != 0.0);
                }
            }
            let pass = off == 0 && 2 * nonzero > rows * n;
            println!(
                "bulk case=exact rows={rows} K={k} n={n} cells_off={off} nonzero={nonzero} {}",
                verdict(pass)
            );
            ok &= pass;
        }
        Ok(ok)
    }

    fn band_case((gpu, bulk, g32): Kernels<'_>) -> Result<bool, GateError> {
        let stream = gpu.stream();
        let mut ok = true;
        for (rows, k, n) in [
            (768usize, 768usize, 400usize),
            (384, 3072, 210),
            (130, 4096, 97),
        ] {
            let (codes, scales, wh) = random_weight(rows, k, 0x6261_6e64 + rows as u64);
            let x = random_rows(n, k, 0x726f_7773 + k as u64);
            let w = Planes::upload(stream, (&codes, &scales), rows, k)?;
            let got = product((gpu, bulk, g32), &w, &x, (rows, k, n))?;
            let again = product((gpu, bulk, g32), &w, &x, (rows, k, n))?;
            let part = product((gpu, bulk, g32), &w, &x, (rows, k, 7))?;
            let same = bits(&got) == bits(&again) && bits(&got[..7 * rows]) == bits(&part);
            let (mut worst, mut inside) = (0.0f64, true);
            for (c, col) in x.chunks_exact(k).enumerate() {
                let xq = quantized(col);
                for r in 0..rows {
                    let (mut sum, mut mag) = (0.0f64, 0.0f64);
                    for (a, b) in wh[r * k..][..k].iter().zip(&xq) {
                        sum += a * b;
                        mag += (a * b).abs();
                    }
                    let err = (f64::from(got[c * rows + r]) - sum).abs();
                    inside &= err <= gamma(k) * mag;
                    worst = worst.max(err / (gamma(k) * mag));
                }
            }
            // The BF16 cells of the same product.
            let xb = DeviceBuffer::from_host(stream, &x)?;
            let mut form = BulkForm::new(stream, n, k)?;
            bulk.enqueue_form(stream, &xb, n, &mut form, gpu.unlabelled_sink())?;
            let mut half = DeviceBuffer::from_host(stream, &vec![0x7fc1u16; rows * n])?;
            g32.enqueue_mxfp8_w8a8_bulk(stream, w.weight(), (&xb, &form), n, &mut half)?;
            let half = half.to_host_vec(stream)?;
            let rounded = got
                .iter()
                .zip(&half)
                .all(|(&f, &h)| fp32_to_bf16_bits(f) == h);
            // The same tile over the form its own quantizer makes.
            let mut act = GemmAct32::new(stream, n, k)?.with_form(stream, MmaForm::Mxfp8)?;
            g32.enqueue_mxfp8_cols(stream, &xb, n, &mut act)?;
            let mut y = DeviceBuffer::from_host(stream, &vec![SENT; rows * n])?;
            g32.enqueue_mxfp8_w8a8(stream, w.weight(), &xb, &act, n, &mut y)?;
            let own = bits(&y.to_host_vec(stream)?) == bits(&got);
            let pass = inside && same && rounded && own;
            println!(
                "bulk case=band rows={rows} K={k} n={n} worst={worst:.4} repeat_and_part_bits={same} \
                 bf16_rounds={rounded} own_form_bits={own} {}",
                verdict(pass)
            );
            ok &= pass;
        }
        Ok(ok)
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    fn nonfinite_case((gpu, bulk, g32): Kernels<'_>) -> Result<bool, GateError> {
        let (rows, k, n) = (128usize, 256usize, 200usize);
        let (codes, scales, _) = random_weight(rows, k, 0x6e61_6e00);
        let w = Planes::upload(gpu.stream(), (&codes, &scales), rows, k)?;
        let clean = random_rows(n, k, 0x6e61_6e01);
        let want = product((gpu, bulk, g32), &w, &clean, (rows, k, n))?;
        let quiet = gpu.fault()?.is_none();
        let mut bad = clean;
        bad[5 * k + 130] = f32::NAN;
        bad[195 * k + 3] = f32::INFINITY;
        let got = product((gpu, bulk, g32), &w, &bad, (rows, k, n))?;
        let raised = gpu.fault()? == Some(Fault::at(LAYER_NONE, FaultSite::F32Product));
        gpu.clear_fault()?;
        let mut held = true;
        for c in 0..n {
            let (g, w) = (&got[c * rows..][..rows], &want[c * rows..][..rows]);
            held &= if c == 5 || c == 195 {
                g.iter().all(|v| v.is_nan())
            } else {
                bits(g) == bits(w)
            };
        }
        let pass = quiet && raised && held;
        println!(
            "bulk case=nonfinite quiet_before={quiet} raised={raised} nan_rows_alone={held} {}",
            verdict(pass)
        );
        Ok(pass)
    }

    fn refused_case((gpu, bulk, g32): Kernels<'_>) -> Result<bool, GateError> {
        let stream = gpu.stream();
        let (codes, scales, _) = random_weight(128, 256, 3);
        let w = Planes::upload(stream, (&codes, &scales), 128, 256)?;
        let x = DeviceBuffer::from_host(stream, &vec![1.0f32; 8 * 256])?;
        let mut form = BulkForm::new(stream, 8, 256)?;
        let mut y = DeviceBuffer::from_host(stream, &vec![SENT; 128 * 8])?;
        let names = |r: Result<(), GpuError>, part: &str| matches!(&r, Err(e) if e.to_string().contains(part));
        let empty = names(
            g32.enqueue_mxfp8_w8a8_bulk(stream, w.weight(), (&x, &form), 1, &mut y),
            "the form holds 0",
        );
        let none = names(
            g32.enqueue_mxfp8_w8a8_bulk(stream, w.weight(), (&x, &form), 0, &mut y),
            "rows and n must be positive",
        );
        let sink = gpu.unlabelled_sink();
        let long = names(
            bulk.enqueue_form(stream, &x, 9, &mut form, sink),
            "a form of 8",
        );
        bulk.enqueue_form(stream, &x, 4, &mut form, sink)?;
        let past = names(
            g32.enqueue_mxfp8_w8a8_bulk(stream, w.weight(), (&x, &form), 5, &mut y),
            "the form holds 4",
        );
        let mut short = DeviceBuffer::from_host(stream, &vec![SENT; 128 * 4 - 1])?;
        let cells = names(
            g32.enqueue_mxfp8_w8a8_bulk(stream, w.weight(), (&x, &form), 4, &mut short),
            "y.len() 511 >= rows*n",
        );
        let other = Planes::upload(stream, (&codes, &scales), 256, 128)?;
        let odd_k = names(
            g32.enqueue_mxfp8_w8a8_bulk(stream, other.weight(), (&x, &form), 4, &mut y),
            "a weight of K 128 over a form of 256",
        );
        let fp8 = E4m3Weight {
            scales: E4m3Scales::Fp8B128,
            ..w.weight()
        };
        let kind = names(
            g32.enqueue_mxfp8_w8a8_bulk(stream, fp8, (&x, &form), 4, &mut y),
            "read against MXFP8's",
        );
        let half_line = names(
            BulkForm::new(stream, 8, 96).map(|_| ()),
            "a positive multiple of 128",
        );
        stream.synchronize()?;
        let kept = y.to_host_vec(stream)?.iter().all(|&v| v == SENT);
        let pass = empty && none && long && past && cells && odd_k && kind && half_line && kept;
        println!(
            "bulk case=refused empty={empty} none={none} long={long} past={past} cells={cells} k={odd_k} \
             scales={kind} half_line={half_line} output_kept={kept} {}",
            verdict(pass)
        );
        Ok(pass)
    }

    /// The value of an E2M1 code.
    fn e2m1(code: u8) -> f64 {
        let v = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][usize::from(code & 7)];
        if code & 8 != 0 { -v } else { v }
    }

    /// `experts` experts of `rows` rows of `k` values as the file's 17-byte
    /// blocks: `code(row, value)` and `scale(row, block)` over the stack's rows.
    /// The stack on the card and its values.
    fn mxfp4_stack(
        stream: &CudaStream,
        (experts, rows, k): (usize, usize, usize),
        code: &mut dyn FnMut(usize, usize) -> u8,
        scale: &mut dyn FnMut(usize, usize) -> u8,
    ) -> Result<(DeviceTensor<u32>, Vec<f64>), GateError> {
        let all = experts * rows;
        let mut bytes = Vec::with_capacity(all * k / 32 * 17);
        let mut values = Vec::with_capacity(all * k);
        for r in 0..all {
            for b in 0..k / 32 {
                let e = scale(r, b);
                let codes: Vec<u8> = (0..32).map(|z| code(r, 32 * b + z) & 15).collect();
                bytes.push(e);
                bytes.extend((0..16).map(|z| codes[z] | codes[z + 16] << 4));
                values.extend(
                    codes
                        .iter()
                        .map(|&c| e2m1(c) * 2f64.powi(i32::from(e) - 127)),
                );
            }
        }
        let w = DeviceTensor::upload(stream, &words(&bytes), all, k / 128 * 17)?;
        Ok((w, values))
    }

    /// The route table of `places` over `experts` experts, [`HOST`] slots in no
    /// tile, as the relu² leg makes it.
    fn route_of(gpu: &Gpu, places: &[u32], experts: usize) -> Result<GemmRoute, GateError> {
        let stream = gpu.stream();
        let g32 = Gemm32Kernels::load(gpu.context())?;
        let sel = DeviceBuffer::from_host(stream, places)?;
        let mut ids = DeviceBuffer::<u32>::zeroed(stream, places.len())?;
        let map = DeviceBuffer::from_host(stream, &place_map(experts)?)?;
        let mut route = GemmRoute::new(stream, places.len(), experts)?;
        g32.enqueue_place_ids(stream, &sel, (places.len(), experts), &mut ids)?;
        g32.enqueue_route_remap(
            stream,
            &ids,
            &map,
            places.len(),
            &mut route,
            gpu.unlabelled_sink(),
        )?;
        Ok(route)
    }

    /// `slots` places over `experts` experts: expert 0 takes a third of them, the
    /// rest fall off, and every eleventh slot is the host's.
    fn places(slots: usize, experts: usize, seed: u64) -> Vec<u32> {
        let mut rng = GateRng(seed);
        (0..slots)
            .map(|s| match s % 11 {
                3 => HOST,
                0 | 5 | 8 => 0,
                _ => {
                    let top = 1 + rng.below(experts);
                    rng.below(top) as u32
                }
            })
            .collect()
    }

    fn expert_down_case(gpu: &Gpu, bulk: &BulkKernels) -> Result<bool, GateError> {
        let stream = gpu.stream();
        let mut ok = true;
        for (experts, rows, k, slots, exact) in [
            (1usize, 128usize, 128usize, 1usize, true),
            (5, 128, 256, 63, true),
            (7, 256, 640, 700, true),
            (40, 128, 384, 2500, true),
            (3, 768, 4096, 150, false),
        ] {
            let mut rng = GateRng(0x646f_776e + slots as u64);
            let (w, wh) = mxfp4_stack(
                stream,
                (experts, rows, k),
                &mut |r, z| {
                    if exact {
                        [2u8, 10, 1, 4, 3, 9, 0, 12][(z + r + z / 8 + r / 128) % 8]
                    } else {
                        rng.below(16) as u8
                    }
                },
                &mut |r, b| 124 + ((3 * r + b + r / 128) % 7) as u8,
            )?;
            let x: Vec<f32> = if exact {
                (0..slots * k)
                    .map(|i| {
                        let (s, z) = (i / k, i % k);
                        [0.0f32, 1.0625, 1.1875, 1.5, 1.75, -1.0625, -1.1875, -1.5][(z + s) % 8]
                            * 2f32.powi((s % 5) as i32 - 2 - (z % 32 / 8) as i32)
                    })
                    .collect()
            } else {
                random_rows(slots, k, 0x646f)
            };
            let xb = DeviceBuffer::from_host(stream, &x)?;
            let mut form = BulkForm::new(stream, slots, k)?;
            bulk.enqueue_form(stream, &xb, slots, &mut form, gpu.unlabelled_sink())?;
            let at = places(slots, experts, 0x706c);
            let route = route_of(gpu, &at, experts)?;
            let mut y = DeviceBuffer::from_host(stream, &vec![SENT; slots * rows + 8])?;
            let stack = BulkStack {
                w: w.buf(),
                rows,
                k,
            };
            bulk.enqueue_expert_down(stream, (stack, &route), &form, &mut y)?;
            let got = y.to_host_vec(stream)?;
            let (mut off, mut hosts, mut kept) = (0usize, 0usize, true);
            let mut worst = 0.0f64;
            for (s, &e) in at.iter().enumerate() {
                let out = &got[s * rows..][..rows];
                if e == HOST {
                    hosts += 1;
                    kept &= out.iter().all(|&v| v == SENT);
                    continue;
                }
                let xq = quantized(&x[s * k..][..k]);
                for (r, &g) in out.iter().enumerate() {
                    let row = &wh[(e as usize * rows + r) * k..][..k];
                    let (mut sum, mut mag) = (0.0f64, 0.0f64);
                    for (a, b) in row.iter().zip(&xq) {
                        sum += a * b;
                        mag += (a * b).abs();
                    }
                    let err = (f64::from(g) - sum).abs();
                    let bound = if exact { 0.0 } else { gamma(k) * mag };
                    off += usize::from(err.is_nan() || err > bound);
                    worst = worst.max(err / (gamma(k) * mag).max(f64::MIN_POSITIVE));
                }
            }
            kept &= got[slots * rows..].iter().all(|&v| v == SENT);
            let clean = gpu.fault()?.is_none();
            let pass = off == 0 && kept && clean && (slots < 4 || hosts > 0);
            println!(
                "bulk case=expert_down experts={experts} rows={rows} K={k} slots={slots} exact={exact} \
                 cells_off={off} worst={worst:.4} host_slots={hosts} kept={kept} clean={clean} {}",
                verdict(pass)
            );
            ok &= pass;
        }
        Ok(ok)
    }

    fn expert_up_case((gpu, bulk, g32): Kernels<'_>) -> Result<bool, GateError> {
        let stream = gpu.stream();
        let mut ok = true;
        for (experts, rows, k, n, top_k) in [
            (3usize, 128usize, 128usize, 2usize, 3usize),
            (9, 256, 768, 90, 10),
            (300, 128, 384, 300, 10),
        ] {
            let slots = n * top_k;
            // Sums of a few binary digits across the clamp's knee and below it.
            let (w, wh) = mxfp4_stack(
                stream,
                (experts, rows, k),
                &mut |r, z| [2u8, 10, 1, 4, 3, 2, 0, 9][(z * 5 + r + z / 8 + r / 128) % 8],
                &mut |r, b| 118 + ((r / 32 + b + r / 128) % 5) as u8,
            )?;
            let x: Vec<f32> = (0..n * k)
                .map(|i| {
                    let (c, z) = (i / k, i % k);
                    [0.5f32, 1.0625, 1.1875, 1.5, 1.75, -1.0625, 0.25, -1.5][(z + c + z / 32) % 8]
                        * 2f32.powi((c % 7) as i32 - 2)
                })
                .collect();
            let xb = DeviceBuffer::from_host(stream, &x)?;
            let mut form = BulkForm::new(stream, n, k)?;
            bulk.enqueue_form(stream, &xb, n, &mut form, gpu.unlabelled_sink())?;
            let at = places(slots, experts, 0x7570);
            let route = route_of(gpu, &at, experts)?;
            let mut h = BulkForm::new(stream, slots, rows)?;
            let up = BulkStack {
                w: w.buf(),
                rows,
                k,
            };
            bulk.enqueue_expert_up(
                stream,
                (up, &route),
                (&form, top_k),
                &mut h,
                gpu.unlabelled_sink(),
            )?;
            // An identity expert for every card slot reads the rows back.
            let (id, _) = mxfp4_stack(
                stream,
                (1, rows, rows),
                &mut |r, z| if r == z { 2 } else { 0 },
                &mut |_, _| 127,
            )?;
            let one: Vec<u32> = at
                .iter()
                .map(|&e| if e == HOST { HOST } else { 0 })
                .collect();
            let back = route_of(gpu, &one, 1)?;
            let mut y = DeviceBuffer::from_host(stream, &vec![SENT; slots * rows])?;
            let down = BulkStack {
                w: id.buf(),
                rows,
                k: rows,
            };
            bulk.enqueue_expert_down(stream, (down, &back), &h, &mut y)?;
            let wide = Planes::upload(
                stream,
                (&vec![0; rows * rows], &vec![127; rows * rows / 32]),
                rows,
                rows,
            )?;
            let zeros = DeviceBuffer::<f32>::zeroed(stream, slots * rows)?;
            let dense = g32.enqueue_mxfp8_w8a8_bulk(stream, wide.weight(), (&zeros, &h), 1, &mut y);
            let unread = matches!(&dense, Err(e) if e.to_string().contains("rows the form's quantizer wrote"));
            let got = y.to_host_vec(stream)?;
            let (mut stepped, mut off, mut live, mut cells) = (0usize, 0usize, 0usize, 0usize);
            for (s, &e) in at.iter().enumerate().filter(|(_, e)| **e != HOST) {
                let xq = quantized(&x[s / top_k * k..][..k]);
                let h: Vec<f32> = (0..rows)
                    .map(|r| {
                        let row = &wh[(e as usize * rows + r) * k..][..k];
                        let sum: f64 = row.iter().zip(&xq).map(|(a, b)| a * b).sum();
                        bloomery_gpu::relu2_clamp::clamped_relu2(sum as f32, 16.0)
                    })
                    .collect();
                let want = quantized(&h);
                for (b, block) in h.as_chunks::<32>().0.iter().enumerate() {
                    let amax = block.iter().fold(0.0f32, |m, v| m.max(*v));
                    for z in 0..32 {
                        let (g, w) = (f64::from(got[s * rows + 32 * b + z]), want[32 * b + z]);
                        cells += 1;
                        live += usize::from(w != 0.0);
                        if g != w {
                            stepped += 1;
                            // A step of E4M3 at the value, 1/8 of its binade, or
                            // the subnormal step of the block's scale.
                            let step = (w.abs().max(g.abs()) / 8.0)
                                .max(f64::from(amax) / 448.0 * 2f64.powi(-8));
                            off += usize::from((g - w).abs().is_nan() || (g - w).abs() > step);
                        }
                    }
                }
            }
            let clean = gpu.fault()?.is_none();
            let pass = off == 0 && 1000 * stepped <= cells && 4 * live > cells && clean && unread;
            println!(
                "bulk case=expert_up experts={experts} rows={rows} K={k} slots={slots} cells={cells} \
                 live={live} one_step_off={stepped} more={off} dense_refused={unread} clean={clean} {}",
                verdict(pass)
            );
            ok &= pass;
        }
        // The refused slot: an id past the stack raises and its row is NaN.
        {
            let (rows, k) = (128usize, 128usize);
            let (w, _) = mxfp4_stack(stream, (2, rows, k), &mut |_, _| 2, &mut |_, _| 127)?;
            let x = DeviceBuffer::from_host(stream, &vec![1.0f32; 4 * k])?;
            let mut form = BulkForm::new(stream, 4, k)?;
            bulk.enqueue_form(stream, &x, 4, &mut form, gpu.unlabelled_sink())?;
            let route = route_of(gpu, &[0, 1, 5, 1], 2)?;
            let mut y = DeviceBuffer::from_host(stream, &vec![SENT; 4 * rows])?;
            let stack = BulkStack {
                w: w.buf(),
                rows,
                k,
            };
            bulk.enqueue_expert_down(stream, (stack, &route), &form, &mut y)?;
            let got = y.to_host_vec(stream)?;
            let raised = gpu.fault()? == Some(Fault::at(LAYER_NONE, FaultSite::ExpertId));
            gpu.clear_fault()?;
            let nan = got[2 * rows..3 * rows].iter().all(|v| v.is_nan());
            let rest = [0, 1, 3]
                .iter()
                .all(|&s| got[s * rows..][..rows].iter().all(|&v| v == 128.0));
            let pass = raised && nan && rest;
            println!(
                "bulk case=expert_refused raised={raised} nan={nan} others_exact={rest} {}",
                verdict(pass)
            );
            ok &= pass;
        }
        Ok(ok)
    }

    /// `--bench-kernels` (module doc).
    fn bench(gpu: &Gpu, bulk: &BulkKernels) -> Result<(), GateError> {
        use crate::bench_arm::{burst, fill_pattern_f32, print_arm};
        let stream = gpu.stream();
        let g32 = Gemm32Kernels::load(gpu.context())?;
        let mut args = std::env::args().skip_while(|a| a != "--bench-arm");
        let only = args.next().and_then(|_| args.next()).unwrap_or_default();
        let sink = gpu.unlabelled_sink();
        let quiet = (0.0, 0.0, 0.0);
        // The shared expert's two sides, the GDP's joined input and its output,
        // the router and the latent down: the launches of a routed block.
        for (rows, k) in [
            (4096usize, 3072usize),
            (3072, 4096),
            (9216, 3072),
            (768, 3072),
        ] {
            for n in [4032usize, 4096, 2048, 384] {
                let (codes, scales, _) = random_weight(rows, k, 11);
                let w = Planes::upload(stream, (&codes, &scales), rows, k)?;
                let x = DeviceBuffer::from_host(stream, &fill_pattern_f32(n * k))?;
                let mut form = BulkForm::new(stream, n, k)?;
                bulk.enqueue_form(stream, &x, n, &mut form, sink)?;
                let mut y = DeviceBuffer::<f32>::zeroed(stream, rows * n)?;
                let bytes = (rows * k + n * k) as u64;
                let row = |name: &str, us: (f64, f64, f64)| {
                    print_arm(name, rows, bytes, 1, us, quiet);
                    println!(
                        "bench op={name} tflops={:.1}",
                        2.0 * (rows * k * n) as f64 / us.1 / 1e6
                    );
                };
                let name = format!("bulkform_{k}_n{n}");
                if rows == 4096 && name.starts_with(&only) {
                    let us = burst(stream, &mut |s| {
                        bulk.enqueue_form(s, &x, n, &mut form, sink)
                    })?;
                    print_arm(&name, n, (4 * n * k) as u64, 1, us, quiet);
                }
                let name = format!("w8a8_{rows}x{k}_n{n}");
                if name.starts_with(&only) {
                    let us = burst(stream, &mut |s| {
                        g32.enqueue_mxfp8_w8a8_bulk(s, w.weight(), (&x, &form), n, &mut y)
                    })?;
                    row(&name, us);
                }
            }
        }
        Ok(())
    }
}
