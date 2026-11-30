//! `generate_inkling2` — the decode CLI of an Inkling 2 file, whole on one card: the prompt in one
//! call, then greedy steps of one token each, and the text they decode to.
//!
//!     generate_inkling2 (--prompt <text> | --tokens a,b,c) [-n N] [--ctx C]
//!
//! Defaults: N 32, C 4096. The model is `$BLOOMERY_REF_MODEL` ([`ref_model_path`]), opened by
//! `GpuModel::<Body>::open`. `--prompt` tokenizes the text with the file's own vocabulary (a BOS
//! where the file asks for one; no chat template). The run stops after N tokens or at an
//! end-of-generation id. The footer's rate is the generated steps' host wall time: a look, not a
//! measurement (the timing runners own those).

#[cfg(feature = "gpu")]
use bloomery_gpu::arch::inkling2::Body;
#[cfg(feature = "gpu")]
use bloomery_gpu::{Gpu, GpuModel};
#[cfg(feature = "gpu")]
use bloomery_gpu_gates::{GateError, ref_model_path};
#[cfg(feature = "gpu")]
use gguf::Split;
#[cfg(feature = "gpu")]
use tokenizer::Tokenizer;

#[cfg(feature = "gpu")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("generate_inkling2", run())
}

/// The argument after flag `name`: `None` when the flag is absent, an error when it is the last
/// argument.
#[cfg(feature = "gpu")]
fn flag_value(args: &[String], name: &str) -> Result<Option<String>, GateError> {
    args.iter()
        .position(|a| a == name)
        .map(|i| {
            args.get(i + 1)
                .cloned()
                .ok_or_else(|| GateError::from(format!("{name} needs a value")))
        })
        .transpose()
}

#[cfg(feature = "gpu")]
fn run() -> Result<(), GateError> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let known = ["--prompt", "--tokens", "-n", "--ctx"];
    let mut words = args.iter();
    while let Some(w) = words.next() {
        if !known.contains(&w.as_str()) {
            return Err(format!("{w}: the flags are {}", known.join(", ")).into());
        }
        words.next();
    }
    let n: usize = flag_value(&args, "-n")?.map_or(Ok(32), |s| s.parse())?;
    let ctx: usize = flag_value(&args, "--ctx")?.map_or(Ok(4096), |s| s.parse())?;
    let path = ref_model_path()?;
    let tok = Tokenizer::from_gguf(&path)?;
    let prompt: Vec<u32> = match (
        flag_value(&args, "--prompt")?,
        flag_value(&args, "--tokens")?,
    ) {
        (Some(text), None) => tok.encode(&text, true, true),
        (None, Some(ids)) => ids.split(',').map(str::parse).collect::<Result<_, _>>()?,
        _ => return Err("one of --prompt and --tokens".into()),
    };
    if prompt.is_empty() {
        return Err("the prompt is empty".into());
    }
    if prompt.len() + n > ctx {
        return Err(format!(
            "{} prompt ids and {n} more exceed --ctx {ctx}",
            prompt.len()
        )
        .into());
    }
    println!("prompt_ids {prompt:?}");
    let t = std::time::Instant::now();
    let split = Split::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut m = GpuModel::<Body>::open(Gpu::new()?, split, ctx)?;
    println!(
        "opened {} on {} in {:.1} s, resident_bytes={}",
        path.display(),
        m.body_parts("generate_inkling2")?.0.device_name()?,
        t.elapsed().as_secs_f64(),
        m.resident_bytes()
    );
    let t = std::time::Instant::now();
    let mut ids = vec![m.step(&prompt)?];
    let first = t.elapsed();
    let t = std::time::Instant::now();
    while ids.len() < n && !tok.eog().contains(ids.last().expect("one id")) {
        let next = m.step(&ids[ids.len() - 1..])?;
        ids.push(next);
    }
    let steps = t.elapsed();
    println!("tokens {ids:?}");
    println!("text {:?}", tok.decode(&ids));
    println!(
        "look: prompt of {} ids in {:.1} ms, {} steps in {:.1} ms ({:.1} tok/s, host wall, not a \
         measurement)",
        prompt.len(),
        first.as_secs_f64() * 1e3,
        ids.len() - 1,
        steps.as_secs_f64() * 1e3,
        (ids.len() - 1) as f64 / steps.as_secs_f64()
    );
    Ok(())
}
