//! `generate_mistral5` — the decode CLI of a Mistral 5 checkpoint folder, whole on one card
//! (`bloomery_gpu_mistral5::body::Body`): the prompt as the body's passes, then greedy steps of one
//! token each by the captured graph.
//!
//!     generate_mistral5 -m <folder> (--tokens a,b,c | --synthetic P) [-n N] [--ctx C] [--rows R]
//!
//! Defaults: N 32, C the prompt and N rounded up to 256, R 256 (the pass's rows). The folder opens
//! through the front door (`model_hf::folder::open_untokenized`): a folder carries its tokenizer
//! apart (`tekken.json`), and the cut fixture none, so the prompt is ids. `--synthetic P` is P ids
//! of the file's vocabulary in a fixed order (`(7·i + 3) mod vocab`), the shape a timing run
//! needs. Every step prints one `step <i> <id>` line, so a runner that stamps lines
//! (`tools/ref/decode-measure.sh` under `BLOOMERY_DECODE_BIN`) reads the rate off them; the footer's
//! rates are the host wall: a look, not a measurement.

#[cfg(all(feature = "mistral5", feature = "hf"))]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("generate_mistral5", run())
}

#[cfg(not(all(feature = "mistral5", feature = "hf")))]
fn main() {
    eprintln!("generate_mistral5 needs the mistral5 and hf features");
    std::process::exit(2);
}

/// The argument after flag `name`: `None` when the flag is absent, an error when it is the last
/// argument.
#[cfg(all(feature = "mistral5", feature = "hf"))]
fn flag_value(
    args: &[String],
    name: &str,
) -> Result<Option<String>, bloomery_gpu_gates::GateError> {
    args.iter()
        .position(|a| a == name)
        .map(|i| {
            args.get(i + 1)
                .cloned()
                .ok_or_else(|| format!("{name} needs a value").into())
        })
        .transpose()
}

#[cfg(all(feature = "mistral5", feature = "hf"))]
fn run() -> Result<(), bloomery_gpu_gates::GateError> {
    use bloomery_gpu::Gpu;
    use bloomery_gpu::folder::Folder;
    use bloomery_gpu_mistral5::body::{Body, PASS_ROWS};
    use model_hf::arch::mistral5::Checkpoint;
    use model_hf::folder::{self, Ask};
    use std::path::Path;
    use std::time::Instant;

    const WHAT: &str = "generate_mistral5";
    let args: Vec<String> = std::env::args().skip(1).collect();
    let known = ["-m", "--tokens", "--synthetic", "-n", "--ctx", "--rows"];
    let mut words = args.iter();
    while let Some(w) = words.next() {
        if !known.contains(&w.as_str()) {
            return Err(format!("{w}: the flags are {}", known.join(", ")).into());
        }
        words.next();
    }
    let path = flag_value(&args, "-m")?.ok_or("-m <folder> names the checkpoint")?;
    let n: usize = flag_value(&args, "-n")?.map_or(Ok(32), |s| s.parse())?;
    let rows: usize = flag_value(&args, "--rows")?.map_or(Ok(PASS_ROWS), |s| s.parse())?;
    let t = Instant::now();
    let opened = folder::open_untokenized::<Checkpoint>(Path::new(&path), Ask::default())?;
    let hp = model::arch::mistral5::hparams::Hparams::read(&opened.header)
        .map_err(|e| format!("{path}: header: {e}"))?;
    let vocab = hp.n_vocab as u64;
    let prompt: Vec<u32> = match (
        flag_value(&args, "--tokens")?,
        flag_value(&args, "--synthetic")?,
    ) {
        (Some(ids), None) => ids.split(',').map(str::parse).collect::<Result<_, _>>()?,
        (None, Some(p)) => {
            let p: u64 = p.parse()?;
            (0..p).map(|i| ((7 * i + 3) % vocab) as u32).collect()
        }
        _ => return Err("one of --tokens and --synthetic".into()),
    };
    if prompt.is_empty() {
        return Err("the prompt is empty".into());
    }
    if let Some(bad) = prompt.iter().find(|&&id| u64::from(id) >= vocab) {
        return Err(format!("id {bad} is past the vocabulary of {vocab}").into());
    }
    let ctx: usize = flag_value(&args, "--ctx")?
        .map_or(Ok((prompt.len() + n).next_multiple_of(256)), |s| s.parse())?;
    if prompt.len() + n > ctx {
        return Err(format!(
            "{} prompt ids and {n} more exceed --ctx {ctx}",
            prompt.len()
        )
        .into());
    }
    let mut m = Body::open(
        Gpu::new()?,
        Folder::new(opened.header, opened.source),
        ctx,
        rows,
    )?;
    println!(
        "opened {path} on {} in {:.1} s, resident_bytes={}, ctx {ctx}, passes of {rows} rows",
        m.body_parts(WHAT)?.0.device_name()?,
        t.elapsed().as_secs_f64(),
        m.resident_bytes()
    );
    let nodes = m.capture_step()?;
    println!("step graph: {nodes} nodes (every launch and copy of one decode token)");
    println!("prompt {} ids", prompt.len());
    let t = Instant::now();
    let mut ids = vec![Body::prompt(&mut m, &prompt)?];
    let first = t.elapsed();
    println!("step 0 {}", ids[0]);
    let t = Instant::now();
    while ids.len() < n {
        let next = m.step(&ids[ids.len() - 1..])?;
        println!("step {} {next}", ids.len());
        ids.push(next);
    }
    let steps = t.elapsed();
    println!(
        "look: prompt of {} ids in {:.1} ms ({:.0} tok/s), {} steps in {:.1} ms ({:.1} tok/s, host \
         wall, not a measurement)",
        prompt.len(),
        first.as_secs_f64() * 1e3,
        prompt.len() as f64 / first.as_secs_f64(),
        ids.len() - 1,
        steps.as_secs_f64() * 1e3,
        (ids.len() - 1) as f64 / steps.as_secs_f64()
    );
    Ok(())
}
