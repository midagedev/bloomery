//! The vision tower's attention probe (`--vit72`): the non-causal flash of
//! `kernels/vit_attn.metal` at the tower's shape (16 heads of 72 values, a
//! fused q/k/v projection's rows at stride `3 * heads * head`), n patches in
//! {960, 1040, 3520} by default, read as milliseconds a launch and TFLOPS
//! (`4 n^2 head heads` flops, the score and value products) with the minimum
//! and maximum over the timed command buffers.
//!
//! The method is the other arms': a timed command buffer holds several launches
//! with a memory barrier between each, its time is its own `GPUEndTime` minus
//! `GPUStartTime` (`shared/gpu_time.rs`), and the buffers go one at a time. The
//! maximum is the slowest buffer: `time_arm` reports the nearest-rank 90th
//! percentile, which is the maximum at nine buffers or fewer, so more are
//! refused.
//!
//! `--sweep` times the source's variants beside the shipped kernel: the same
//! file compiled with another key tile, row fragments a SIMD group or tile
//! padding in front of it (`VARIANTS`). Every variant's output is checked
//! against the shipped kernel's before its row prints: the output starts as
//! NaN, so a row the launch does not write is found, and the largest
//! difference to the shipped output is printed. The probe starts and ends with
//! the busy line: the model processes another round may have open on this Mac,
//! whose presence spoils a timing.
//!
//! Flags: `--heads H` (default 16), `--head D` (72 or 64, default 72), `--n
//! a,b,c` (default 960,1040,3520), `--trials N` (1..=9, default 5), `--sweep`,
//! `--no-check`. A development-loop instrument: a figure it prints is this
//! machine's, taken with no timing lease, and is not a published number.

use std::process::ExitCode;

use bloomery_device::conformance::why;
use bloomery_device::{Buffer, Device, DeviceError, Elems, FaultWord, Stream};
use bloomery_metal::buffer::MetalBuffer;
use bloomery_metal::device::MetalDevice;
use bloomery_metal::instance::HOST;
use bloomery_metal::kernels::vit_attn::{VitAttn, VitAttnParams};
use bloomery_metal::library::Library;

use super::busy::busy;
use super::gpu_time::time_arm;

/// The kernel file, the text the variants are compiled from.
const KERNEL: &str = include_str!("../../../kernels/vit_attn.metal");

/// A buffer of timed launches runs about this long, so the figure is not a
/// launch's own overhead.
const BUFFER_MS: f64 = 40.0;

/// The rate the launch count is sized by: a guess, only the count depends on it.
const SIZING_TFLOPS: f64 = 6.0;

/// A source variant: the defines put in front of the kernel file.
struct Variant {
    name: &'static str,
    key_tile: u32,
    row_fragments: u32,
    pad: u32,
}

/// The variants the sweep times. The first is the shipped geometry.
const VARIANTS: &[Variant] = &[
    Variant {
        name: "kt32_rf2_pad0",
        key_tile: 32,
        row_fragments: 2,
        pad: 0,
    },
    Variant {
        name: "kt32_rf1_pad0",
        key_tile: 32,
        row_fragments: 1,
        pad: 0,
    },
    Variant {
        name: "kt16_rf1_pad0",
        key_tile: 16,
        row_fragments: 1,
        pad: 0,
    },
    Variant {
        name: "kt32_rf1_pad8",
        key_tile: 32,
        row_fragments: 1,
        pad: 8,
    },
    Variant {
        name: "kt16_rf2_pad0",
        key_tile: 16,
        row_fragments: 2,
        pad: 0,
    },
    Variant {
        name: "kt64_rf1_pad0",
        key_tile: 64,
        row_fragments: 1,
        pad: 0,
    },
];

struct Run {
    heads: usize,
    head: usize,
    ns: Vec<usize>,
    trials: usize,
    sweep: bool,
    check: bool,
}

fn parse(args: &[String]) -> Result<Run, String> {
    let mut run = Run {
        heads: 16,
        head: 72,
        ns: vec![960, 1040, 3520],
        trials: 5,
        sweep: false,
        check: true,
    };
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        let value = |name: &str| {
            args.get(i + 1)
                .ok_or_else(|| format!("{name} takes a value"))
        };
        match arg {
            "--vit72" => {}
            "--sweep" => run.sweep = true,
            "--no-check" => run.check = false,
            "--heads" => {
                let v = value(arg)?;
                run.heads = v
                    .parse()
                    .map_err(|_| format!("--heads takes a whole number, not {v:?}"))?;
                if run.heads == 0 {
                    return Err("--heads takes at least one head".to_string());
                }
                i += 1;
            }
            "--head" => {
                let v = value(arg)?;
                run.head = v
                    .parse()
                    .map_err(|_| format!("--head takes 72 or 64, not {v:?}"))?;
                i += 1;
            }
            "--n" => {
                let v = value(arg)?;
                run.ns = v
                    .split(',')
                    .map(|tok| {
                        tok.trim()
                            .parse::<usize>()
                            .ok()
                            .filter(|n| *n > 0)
                            .ok_or_else(|| format!("--n takes patch counts, not {tok:?}"))
                    })
                    .collect::<Result<_, _>>()?;
                i += 1;
            }
            "--trials" => {
                let v = value(arg)?;
                run.trials = v
                    .parse()
                    .map_err(|_| format!("--trials takes a whole number, not {v:?}"))?;
                if !(1..=9).contains(&run.trials) {
                    return Err(
                        "--trials takes 1..=9: the maximum is the 90th percentile only up to nine"
                            .to_string(),
                    );
                }
                i += 1;
            }
            other => {
                return Err(format!(
                    "unknown argument {other} after --vit72; the flags are --heads --head --n --trials --sweep --no-check"
                ));
            }
        }
        i += 1;
    }
    Ok(run)
}

/// The model processes alive on this Mac: the ones a timing must not share the
/// GPU with.
/// A deterministic stream of values in [-1, 1).
struct Draw(u64);

impl Draw {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    }
}

/// The fused projection's output: `n` rows of `q | k | v`, each `heads * head`
/// halves. Queries and keys are scaled so the scores spread over a few units
/// (a softmax with a few keys dominant), the values are in [-1, 1).
fn fused_rows(n: usize, heads: usize, head: usize) -> Vec<u16> {
    let width = heads * head;
    let mut draw = Draw(0x9e37_79b9_7f4a_7c15 ^ n as u64);
    let qk_scale = 3.0 / (head as f32).sqrt().sqrt();
    let mut rows = Vec::with_capacity(n * 3 * width);
    for _ in 0..n {
        for part in 0..3 {
            for _ in 0..width {
                let x = draw.next();
                let x = if part < 2 { x * qk_scale } else { x };
                rows.push(gguf::quant::f32_to_f16_bits(x));
            }
        }
    }
    rows
}

/// What one launch needs: the fused rows, and the output the launch writes.
struct Scene {
    n: usize,
    heads: usize,
    head: usize,
    qkv: MetalBuffer<u16>,
    out: MetalBuffer<u16>,
}

impl Scene {
    fn new(device: &MetalDevice, n: usize, heads: usize, head: usize) -> Result<Self, String> {
        let stream = device.stream();
        let qkv = device
            .upload(stream, &fused_rows(n, heads, head))
            .map_err(why)?;
        let out = Self::unwritten(device, n, heads, head)?;
        Ok(Self {
            n,
            heads,
            head,
            qkv,
            out,
        })
    }

    /// An output buffer of NaN halves: a value the launch leaves is NaN.
    fn unwritten(
        device: &MetalDevice,
        n: usize,
        heads: usize,
        head: usize,
    ) -> Result<MetalBuffer<u16>, String> {
        device
            .upload(device.stream(), &vec![0x7e00u16; n * heads * head])
            .map_err(why)
    }

    /// One launch of `kernel` on this scene.
    fn launch(
        &mut self,
        kernel: &VitAttn,
        encoder: &mut bloomery_metal::encode::ComputeEncoder<'_>,
    ) -> Result<(), DeviceError> {
        let width = self.heads * self.head;
        let stride = 3 * width;
        let extent = (self.n - 1) * stride + width;
        let window = |at: usize| self.qkv.window(Elems(at), Elems(extent));
        kernel.launch(
            encoder,
            VitAttnParams {
                heads: self.heads,
                n: self.n,
                q: window(0)?,
                k: window(width)?,
                v: window(2 * width)?,
                stride,
                out: self.out.window_mut(Elems(0), Elems(self.n * width))?,
                out_stride: width,
                scale: 1.0 / (self.head as f32).sqrt(),
            },
        )
    }

    /// The output after one launch, from a buffer of NaNs.
    fn output(&mut self, device: &MetalDevice, kernel: &VitAttn) -> Result<Vec<f32>, String> {
        self.out = Self::unwritten(device, self.n, self.heads, self.head)?;
        let stream = device.stream();
        let mut recording = stream.begin().map_err(why)?;
        {
            let mut encoder = recording.compute_encoder().map_err(why)?;
            self.launch(kernel, &mut encoder).map_err(why)?;
            encoder.end();
        }
        stream.submit(recording).map_err(why)?;
        stream.sync().map_err(why)?;
        if let Some(fault) = device.fault_word().read(stream).map_err(why)? {
            return Err(format!("the launch raised {fault}"));
        }
        let mut bits = vec![0u16; self.n * self.heads * self.head];
        device
            .read(stream, self.out.whole().map_err(why)?, &mut bits)
            .map_err(why)?;
        Ok(bits.into_iter().map(gguf::quant::half_to_f32).collect())
    }
}

/// The launches a timed buffer holds, so it runs about [`BUFFER_MS`].
fn dispatches_for(flops: f64) -> usize {
    let ms = flops / (SIZING_TFLOPS * 1e12) * 1e3;
    ((BUFFER_MS / ms).ceil() as usize).clamp(1, 64)
}

/// One row: the kernel's time and rate at one patch count.
#[allow(clippy::too_many_arguments)]
fn timed_row(
    device: &MetalDevice,
    name: &str,
    kernel: &VitAttn,
    scene: &mut Scene,
    trials: usize,
    reference: Option<&[f32]>,
    check: bool,
) -> Result<(), String> {
    let output = if check {
        let out = scene.output(device, kernel)?;
        if let Some(at) = out.iter().position(|v| !v.is_finite()) {
            return Err(format!(
                "{name}: n={} element {at} of the output is {} (a row the launch did not write, or a non-finite value)",
                scene.n, out[at]
            ));
        }
        Some(out)
    } else {
        None
    };
    let diff = match (&output, reference) {
        (Some(out), Some(shipped)) => out
            .iter()
            .zip(shipped)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max),
        _ => f32::NAN,
    };
    let flops = kernel.flops(scene.heads, scene.n);
    let dispatches = dispatches_for(flops);
    let timed = {
        let scene = &mut *scene;
        time_arm(device, device.stream(), dispatches, trials, |encoder, _| {
            scene.launch(kernel, encoder)
        })?
    };
    let rate = |us: f64| flops / (us * 1e-6) / 1e12;
    println!(
        "vit72\tkernel={name}\thead={}\theads={}\tn={}\ttrials={trials}\tper_buffer={dispatches}\tms_median={:.3}\tms_min={:.3}\tms_max={:.3}\ttflops_median={:.2}\ttflops_min={:.2}\ttflops_max={:.2}\tmax_diff_vs_shipped={diff:.2e}",
        scene.head,
        scene.heads,
        scene.n,
        timed.us_median / 1e3,
        timed.us_min / 1e3,
        timed.us_p90 / 1e3,
        rate(timed.us_median),
        rate(timed.us_p90),
        rate(timed.us_min),
    );
    Ok(())
}

/// The source of a variant: its defines, then the kernel file.
fn variant_source(v: &Variant) -> String {
    format!(
        "#define VIT_ATTN_KT {}u\n#define VIT_ATTN_RF {}u\n#define VIT_ATTN_PAD {}u\n{KERNEL}",
        v.key_tile, v.row_fragments, v.pad
    )
}

fn resource_row(name: &str, kernel: &VitAttn) {
    let p = kernel.pipeline();
    println!(
        "pipe\tname={name}\tmax_threads={}\texec_width={}\tstatic_tg_bytes={}",
        p.max_threads_per_group(),
        p.execution_width(),
        p.static_group_bytes()
    );
}

fn probe(run: &Run) -> Result<(), String> {
    let device = MetalDevice::open(&HOST).map_err(why)?;
    let info = device.info().map_err(why)?;
    println!("device: {}", info.name);
    let shipped = VitAttn::new(device.library(), run.head).map_err(why)?;
    resource_row("shipped", &shipped);
    let mut variants = Vec::new();
    if run.sweep {
        for v in VARIANTS {
            let library = Library::from_source_text(&device, &variant_source(v)).map_err(why)?;
            let rows = 4 * 8 * v.row_fragments as usize;
            let kernel = VitAttn::variant(&library, run.head, rows).map_err(why)?;
            resource_row(v.name, &kernel);
            variants.push((v.name, kernel, library));
        }
    }
    for &n in &run.ns {
        let mut scene = Scene::new(&device, n, run.heads, run.head)?;
        let reference = if run.check {
            Some(scene.output(&device, &shipped)?)
        } else {
            None
        };
        timed_row(
            &device,
            "shipped",
            &shipped,
            &mut scene,
            run.trials,
            reference.as_deref(),
            run.check,
        )?;
        for (name, kernel, _) in &variants {
            timed_row(
                &device,
                name,
                kernel,
                &mut scene,
                run.trials,
                reference.as_deref(),
                run.check,
            )?;
        }
    }
    Ok(())
}

pub fn main(args: &[String]) -> ExitCode {
    let run = match parse(args) {
        Ok(run) => run,
        Err(e) => {
            println!("metal_attention_time --vit72: {e}");
            return ExitCode::from(64);
        }
    };
    println!("busy=[{}] start", busy());
    let result = probe(&run);
    println!("busy=[{}] end", busy());
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            println!("metal_attention_time --vit72: FAIL ({e})");
            ExitCode::FAILURE
        }
    }
}
