//! The encoder time of the vision tower (macOS only): a mmproj file loaded through
//! `bloomery_metal::vision::Encoder`, one image preprocessed as the seat does it, and the chain
//! encoded run after run. A run's time is its command buffer's own `GPUEndTime − GPUStartTime`
//! (the chain runs in one buffer when no tap is taken), beside the host's wall time around the
//! call; the figure is the median over the runs past two warm-ups, with the minimum, the maximum
//! and the spread `(max − min) / median`. Every run's rows are checked finite and summed, so a
//! figure belongs to an encode that produced its rows.
//!
//! Flags: `--mmproj PATH` (the encoder file), `--image PNG` (default
//! `tools/ref/clefvis/images/free-1280x720.png`), `--runs N` (3 ..= 99, default 7). The probe
//! starts and ends with the busy line: another round's model process spoils a timing. A
//! development-loop instrument: a figure it prints is this machine's, taken with no timing lease,
//! and is not a published number.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use bloomery_device::Device;
use bloomery_metal::device::MetalDevice;
use bloomery_metal::instance::HOST;
use bloomery_metal::vision::Encoder;
use gguf::Gguf;
use vision::Rgb8;
use vision::arch::qwen3vl::{TokenLimits, preprocess};

#[path = "../shared/busy.rs"]
mod busy;

use busy::busy;

/// The warm-up runs ahead of the timed ones.
const WARMUPS: usize = 2;

/// The default image: 1280x720, the 880-token plan the plan's prediction is for.
const DEFAULT_IMAGE: &str = "../../tools/ref/clefvis/images/free-1280x720.png";

#[derive(Debug)]
struct Run {
    mmproj: PathBuf,
    image: PathBuf,
    runs: usize,
}

fn parse(args: &[String]) -> Result<Run, String> {
    let mut run = Run {
        mmproj: PathBuf::new(),
        image: Path::new(env!("CARGO_MANIFEST_DIR")).join(DEFAULT_IMAGE),
        runs: 7,
    };
    let mut i = 0;
    while i < args.len() {
        let value = |name: &str| {
            args.get(i + 1)
                .ok_or_else(|| format!("{name} takes a value"))
        };
        match args[i].as_str() {
            "--mmproj" => {
                run.mmproj = PathBuf::from(value("--mmproj")?);
                i += 1;
            }
            "--image" => {
                run.image = PathBuf::from(value("--image")?);
                i += 1;
            }
            "--runs" => {
                let v = value("--runs")?;
                run.runs = v
                    .parse::<usize>()
                    .ok()
                    .filter(|n| (3..=99).contains(n))
                    .ok_or_else(|| format!("--runs takes 3 to 99, not {v}"))?;
                i += 1;
            }
            other => return Err(format!("{other} is not a flag of this probe")),
        }
        i += 1;
    }
    if run.mmproj.as_os_str().is_empty() {
        return Err("--mmproj PATH names the encoder file".to_string());
    }
    Ok(run)
}

pub fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let code = match parse(&args).and_then(run) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("metal_vision_time: {e}");
            ExitCode::FAILURE
        }
    };
    let _ = busy();
    code
}

fn run(run: Run) -> Result<(), String> {
    println!("busy=[{}] start", busy());
    let result = encode_runs(&run);
    println!("busy=[{}] end", busy());
    result
}

fn encode_runs(run: &Run) -> Result<(), String> {
    let device = MetalDevice::open(&HOST).map_err(|e| e.to_string())?;
    let info = device.info().map_err(|e| e.to_string())?;
    println!("device: {}", info.name);
    let t0 = Instant::now();
    let file = Gguf::open(&run.mmproj).map_err(|e| e.to_string())?;
    let limits = TokenLimits::DEFAULT;
    let mut tower = Encoder::open(&device, &file, limits).map_err(|e| e.to_string())?;
    let hp = tower.hparams().clone();
    let loss = tower.loss();
    println!(
        "load: {} blocks, dim {}, heads {}, ff {}, out {}; weights {} B, activations {} B at {} tokens; narrowed {} values, {} not exact ({} flushed, {} subnormal); {} launches an image; load_secs={:.3}",
        hp.n_layer,
        hp.dim,
        hp.n_head,
        hp.ff,
        hp.out_dim,
        tower.weight_bytes(),
        tower.scratch_bytes(),
        limits.max(),
        loss.values,
        loss.inexact,
        loss.flushed,
        loss.subnormal,
        Encoder::launches(hp.n_layer),
        t0.elapsed().as_secs_f64()
    );
    let bytes = std::fs::read(&run.image).map_err(|e| format!("{}: {e}", run.image.display()))?;
    let image = Rgb8::from_png(&bytes).map_err(|e| e.to_string())?;
    let (w, h) = (image.width, image.height);
    let rule = hp.size_rule(limits).map_err(|e| e.to_string())?;
    let t1 = Instant::now();
    let patches = preprocess(&image, &rule).map_err(|e| e.to_string())?;
    let pre_ms = t1.elapsed().as_secs_f64() * 1e3;
    let (n_h, n_w) = (patches.n_vit_h, patches.n_vit_w);
    println!(
        "image {}x{}: {}x{} patches, {} tokens; preprocess_ms={pre_ms:.2}",
        w,
        h,
        n_h,
        n_w,
        n_h * n_w / 4
    );

    let mut gpu_ms = Vec::with_capacity(run.runs);
    let mut host_ms = Vec::with_capacity(run.runs);
    for i in 0..WARMUPS + run.runs {
        let warm = i < WARMUPS;
        let t = Instant::now();
        let encoded = tower.encode(&device, &patches).map_err(|e| e.to_string())?;
        let host = t.elapsed().as_secs_f64() * 1e3;
        let gpu = encoded.gpu_seconds().map_err(|e| e.to_string())?;
        let Some(gpu) = gpu else {
            return Err("the chain did not run in one command buffer".to_string());
        };
        let rows = encoded.rows();
        let tokens = encoded.tokens();
        let (finite, sum) = rows.iter().fold((true, 0f64), |(ok, s), &v| {
            (ok && v.is_finite(), s + f64::from(v.abs()))
        });
        if !finite || rows.len() != tokens * hp.out_dim || tokens != n_h * n_w / 4 {
            return Err(format!(
                "run {}: the rows are {} values, {} of them finite; {} tokens of {} expected",
                i + 1,
                rows.len(),
                finite,
                n_h * n_w / 4,
                hp.out_dim
            ));
        }
        println!(
            "run {}\t{:7}\tgpu_ms={:.3}\thost_ms={:.3}\tdispatches={}\tbuffers={}\tsum_abs_rows={sum:.6}",
            i + 1,
            if warm { "warm-up" } else { "timed" },
            gpu * 1e3,
            host,
            encoded.dispatches(),
            encoded.buffers(),
        );
        if !warm {
            gpu_ms.push(gpu * 1e3);
            host_ms.push(host);
        }
    }
    let median = |v: &[f64]| {
        let mut s = v.to_vec();
        s.sort_by(f64::total_cmp);
        s[s.len() / 2]
    };
    let (gpu_median, host_median) = (median(&gpu_ms), median(&host_ms));
    let (min, max) = (
        gpu_ms.iter().copied().fold(f64::INFINITY, f64::min),
        gpu_ms.iter().copied().fold(f64::NEG_INFINITY, f64::max),
    );
    println!(
        "encoder {w}x{h} ({} patches, {} tokens): gpu_ms median={gpu_median:.3} min={min:.3} max={max:.3} spread=(max-min)/median=({max:.3}-{min:.3})/{gpu_median:.3}={:.4} host_ms median={host_median:.3} runs={}",
        n_h * n_w,
        n_h * n_w / 4,
        (max - min) / gpu_median,
        gpu_ms.len()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{DEFAULT_IMAGE, parse};

    /// The flags take their values; a missing projector, an unknown flag and a run count out of
    /// range are refused by name.
    #[test]
    fn the_flags() {
        let run = parse(&[
            "--mmproj".to_string(),
            "m.gguf".into(),
            "--runs".into(),
            "3".into(),
        ])
        .unwrap();
        assert_eq!(run.runs, 3);
        assert!(
            run.image.ends_with(DEFAULT_IMAGE),
            "{}",
            run.image.display()
        );
        assert!(parse(&[]).unwrap_err().contains("--mmproj"));
        assert!(
            parse(&["--mmproj".into(), "m".into(), "--runs".into(), "2".into()])
                .unwrap_err()
                .contains("3 to 99")
        );
        assert!(
            parse(&["--mmproj".into(), "m".into(), "--taps".into()])
                .unwrap_err()
                .contains("--taps")
        );
    }
}
