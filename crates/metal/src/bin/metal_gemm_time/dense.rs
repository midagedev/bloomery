//! The dense-f16 GEMM probe (`--dense`): the vision tower's GEMM
//! (`gemm.metal`'s `gemm_dense_*`, launched through `DenseGemm`) at the
//! tower's shapes, read as milliseconds a launch and TFLOPS (`2 N K R` flops)
//! with the minimum and maximum over the timed command buffers. A shape is
//! `N:K:R`, N weight rows over K columns against R activation rows, as
//! `--shape` takes it everywhere in this probe; with none given, the five
//! shapes of a 3520-patch block (qkv 3456:1152, out 1152:1152, up 4352:1152,
//! down 1152:4352, patch 1152:1536, all at R = 3520) and the merger's two
//! (4608:4608 and 2048:4608 at R = 880) run.
//!
//! The method is the dense probe's: a working set of at least 1 GiB of weight
//! copies, so a timed dispatch never reads weights another left in the
//! cache's reach (the tower's 27 blocks read 27 different tensors); a command
//! buffer of launches covering about 40 ms, its time its own `GPUEndTime` minus
//! `GPUStartTime` (`shared/gpu_time.rs`), the buffers one at a time; the
//! figure is the median, the maximum the slowest buffer (the nearest-rank 90th
//! percentile, the maximum at nine buffers or fewer). Before a shape's row
//! prints, its output is checked: no element unwritten (the output starts as
//! NaN), and 128 sampled elements within the f32 accumulation bound of the
//! exact f64 sum, `K 2^-24 sum |w x|`. The probe starts and ends with the busy
//! line: another round's model process spoils a timing.
//!
//! Flags: `--dense`, `--shape N:K:R` (repeatable), `--trials N` (1..=9,
//! default 5), `--no-check`. A development-loop instrument: a figure it prints
//! is this machine's, taken with no timing lease, and is not a published
//! number.

use bloomery_device::conformance::why;
use bloomery_device::{Buffer, Device, Elems, FaultWord, LAYER_NONE};
use bloomery_metal::buffer::MetalBuffer;
use bloomery_metal::device::MetalDevice;
use bloomery_metal::instance::HOST;
use bloomery_metal::kernels::{DenseGemm, DenseGemmParams, GemmMode, GemmX};

use super::busy::busy;
use super::gpu_time::time_arm;

/// The weight copies' working set, at least.
const WORKING_SET_BYTES: usize = 1 << 30;

/// A buffer of timed launches runs about this long.
const BUFFER_MS: f64 = 40.0;

/// The rate the launch count is sized by: a guess, only the count depends on it.
const SIZING_TFLOPS: f64 = 6.0;

/// The elements of the output the check compares with the exact sum.
const SAMPLES: usize = 128;

/// The shapes the probe runs when none is named: the tower's.
const TOWER_SHAPES: [(usize, usize, usize); 7] = [
    (3456, 1152, 3520),
    (1152, 1152, 3520),
    (4352, 1152, 3520),
    (1152, 4352, 3520),
    (1152, 1536, 3520),
    (4608, 4608, 880),
    (2048, 4608, 880),
];

struct Run {
    shapes: Vec<(usize, usize, usize)>,
    trials: usize,
    check: bool,
}

fn parse(args: &[String]) -> Result<Run, String> {
    let mut run = Run {
        shapes: Vec::new(),
        trials: 5,
        check: true,
    };
    let mut i = 0;
    while i < args.len() {
        let value = |name: &str| {
            args.get(i + 1)
                .ok_or_else(|| format!("{name} takes a value"))
        };
        match args[i].as_str() {
            "--dense" => {}
            "--no-check" => run.check = false,
            "--trials" => {
                let v = value("--trials")?;
                run.trials = v
                    .parse::<usize>()
                    .ok()
                    .filter(|n| (1..=9).contains(n))
                    .ok_or(format!("--trials takes 1 to 9, not {v}"))?;
                i += 1;
            }
            "--shape" => {
                let v = value("--shape")?;
                let parts: Vec<usize> = v.split(':').filter_map(|p| p.parse().ok()).collect();
                match parts[..] {
                    [n, k, r] if n > 0 && k > 0 && r > 0 && k % 32 == 0 => {
                        run.shapes.push((n, k, r));
                    }
                    _ => {
                        return Err(format!(
                            "--shape takes N:K:R with K a multiple of 32, not {v}"
                        ));
                    }
                }
                i += 1;
            }
            // The flags the other arms of this probe take are not this arm's.
            other => return Err(format!("{other} is not a flag of --dense")),
        }
        i += 1;
    }
    if run.shapes.is_empty() {
        run.shapes = TOWER_SHAPES.to_vec();
    }
    Ok(run)
}

/// A deterministic stream of values in [-1, 1).
struct Draw(u64);

impl Draw {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    }

    fn halves(&mut self, len: usize, scale: f32) -> Vec<u16> {
        (0..len)
            .map(|_| gguf::quant::f32_to_f16_bits(self.next() * scale))
            .collect()
    }
}

fn dispatches_for(flops: f64, copies: usize) -> usize {
    let ms = flops / (SIZING_TFLOPS * 1e12) * 1e3;
    ((BUFFER_MS / ms).ceil() as usize).clamp(1, copies)
}

/// One shape: its row, after the check.
fn shape_row(
    device: &MetalDevice,
    gemm: &DenseGemm,
    (n, k, r): (usize, usize, usize),
    run: &Run,
) -> Result<(), String> {
    let stream = device.stream();
    let mut draw = Draw(0x2545_f491_4f6c_dd1d ^ (n * 31 + k * 7 + r) as u64);
    let weights = draw.halves(n * k, 1.0 / (k as f32).sqrt());
    let x = draw.halves(r * k, 1.0);
    let copy_bytes = n * k * 2;
    let copies = WORKING_SET_BYTES.div_ceil(copy_bytes);
    let mut bytes = Vec::with_capacity(copies * copy_bytes);
    for _ in 0..copies {
        bytes.extend(weights.iter().flat_map(|w| w.to_le_bytes()));
    }
    let w_buf: MetalBuffer<u8> = device.upload(stream, &bytes).map_err(why)?;
    drop(bytes);
    let x_buf: MetalBuffer<u16> = device.upload(stream, &x).map_err(why)?;
    let mut y_buf: MetalBuffer<f32> = device.upload(stream, &vec![f32::NAN; r * n]).map_err(why)?;

    let flops = DenseGemm::flops(n, k, r);
    let dispatches = dispatches_for(flops, copies);
    let fault = device.fault_word();
    let mut launch = |encoder: &mut bloomery_metal::encode::ComputeEncoder<'_>, at: usize| {
        gemm.launch(
            encoder,
            DenseGemmParams {
                rows: n,
                cols: k,
                acts: r,
                weights: w_buf.window(Elems(at * copy_bytes), Elems(copy_bytes))?,
                x: GemmX::F16 {
                    x: x_buf.window(Elems(0), Elems(r * k))?,
                    stride: k,
                },
                y: y_buf.window_mut(Elems(0), Elems(r * n))?,
                y_stride: n,
                mode: GemmMode::Store,
                fault,
                layer: LAYER_NONE,
            },
        )
    };
    let timed = time_arm(device, stream, dispatches, run.trials, |encoder, at| {
        launch(encoder, at % copies)
    })?;
    if let Some(site) = fault.read(stream).map_err(why)? {
        return Err(format!("the launches raised {site}"));
    }

    let worst = if run.check {
        let mut y = vec![0f32; r * n];
        device
            .read(stream, y_buf.whole().map_err(why)?, &mut y)
            .map_err(why)?;
        if let Some(at) = y.iter().position(|v| !v.is_finite()) {
            return Err(format!(
                "shape {n}:{k}:{r}: element {at} of the output is {} (unwritten, or not finite)",
                y[at]
            ));
        }
        let mut sample = Draw(0x9e37_79b9 ^ (n + k + r) as u64);
        let mut worst = 0.0f64;
        for _ in 0..SAMPLES {
            let row = ((sample.next() + 1.0) * 0.5 * r as f32) as usize % r;
            let col = ((sample.next() + 1.0) * 0.5 * n as f32) as usize % n;
            let (mut sum, mut abs) = (0.0f64, 0.0f64);
            for kk in 0..k {
                let w = f64::from(gguf::quant::half_to_f32(weights[col * k + kk]));
                let a = f64::from(gguf::quant::half_to_f32(x[row * k + kk]));
                sum += w * a;
                abs += (w * a).abs();
            }
            let bound = k as f64 * 2f64.powi(-24) * abs;
            let err = (f64::from(y[row * n + col]) - sum).abs();
            worst = worst.max(err / bound.max(f64::MIN_POSITIVE));
        }
        if worst > 1.0 {
            return Err(format!(
                "shape {n}:{k}:{r}: a sampled element is {worst:.2} times the f32 accumulation bound off"
            ));
        }
        worst
    } else {
        f64::NAN
    };
    let rate = |us: f64| flops / (us * 1e-6) / 1e12;
    println!(
        "dense\tn={n}\tk={k}\tr={r}\tcopies={copies}\ttrials={}\tper_buffer={dispatches}\tms_median={:.3}\tms_min={:.3}\tms_max={:.3}\ttflops_median={:.2}\ttflops_min={:.2}\ttflops_max={:.2}\tcheck_worst_vs_bound={worst:.3}",
        run.trials,
        timed.us_median / 1e3,
        timed.us_min / 1e3,
        timed.us_p90 / 1e3,
        rate(timed.us_median),
        rate(timed.us_p90),
        rate(timed.us_min),
    );
    Ok(())
}

pub fn main(args: &[String]) -> Result<(), String> {
    let run = parse(args)?;
    println!("busy=[{}] start", busy());
    let result = (|| {
        let device = MetalDevice::open(&HOST).map_err(why)?;
        let info = device.info().map_err(why)?;
        println!("device: {}", info.name);
        let gemm = DenseGemm::new(device.library()).map_err(why)?;
        for &shape in &run.shapes {
            shape_row(&device, &gemm, shape, &run)?;
        }
        Ok(())
    })();
    println!("busy=[{}] end", busy());
    result
}
