//! `generate_mistral5_image`: one image and a question through Mistral 5 Nano, greedy, the answer printed. The prompt is the
//! file's own chat template over the file's own tekken vocabulary (`models::mistral5::CHAT_TEMPLATE`, `tokenizer::Tekken`),
//! each `[IMG]` expanded into the image's grid as mistral-common writes it (`vision::arch::pixtral::mistral_common::expand`);
//! the image is stretched, normalized and cut in patches on the host (`mistral_common::preprocess`), and the Pixtral tower
//! runs on the card from the consolidated folder (`Encoder::load_from` over `consolidated::Consolidated`).
//!
//! The tower (3.34 GB) and the placed model (31.7 GB of the 5090's 32 GB) do not share the card, so the tower loads, encodes
//! and is dropped before the model loads; the rows ride on the host between the two. A serve seat that keeps the tower beside
//! the model pays its bytes out of the experts' share (about 14.5 % of the card's experts); streaming its layers is the way
//! to keep it, and is not built here.
//!
//! The model is loaded from the folder written as one GGUF file (`generate_mistral5 -m <folder> --write-split <file>`: a
//! placed load cannot split a made stack), the tower and the tokenizer from the folder itself:
//!
//!     generate_mistral5_image -m <folder> --split <file.gguf> --image <png|jpeg> [--question TEXT] [-n 160] [--ids-out FILE]
//!
//! This is a bin of its own beside `generate_mistral5` (whose flags another round is changing); the two fold into one when
//! the prompt round has landed.

#[cfg(feature = "mistral5-chat")]
#[path = "shared/mistral5_image_prompt.rs"]
mod image_prompt;

#[cfg(feature = "mistral5-chat")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("generate_mistral5_image", run())
}

#[cfg(not(feature = "mistral5-chat"))]
fn main() {
    eprintln!("generate_mistral5_image needs the mistral5-chat feature");
    std::process::exit(2);
}

#[cfg(feature = "mistral5-chat")]
fn flag(args: &[String], name: &str) -> Result<Option<String>, bloomery_gpu_gates::GateError> {
    match args.iter().position(|a| a == name) {
        None => Ok(None),
        Some(i) => args
            .get(i + 1)
            .cloned()
            .map(Some)
            .ok_or_else(|| format!("{name} needs a value").into()),
    }
}

#[cfg(feature = "mistral5-chat")]
fn run() -> Result<(), bloomery_gpu_gates::GateError> {
    use std::path::Path;
    use std::time::Instant;

    use bloomery_gpu::media::{MediaBody, MediaSpan};
    use bloomery_gpu_mistral5::body::Body;
    use bloomery_gpu_vision::pixtral::Encoder;
    use model::placement::{PlanLevers, workstation};
    use vision::Rgb8;
    use vision::arch::pixtral::consolidated::{self, Consolidated};
    use vision::arch::pixtral::mistral_common as mc;

    const WHAT: &str = "generate_mistral5_image";
    let args: Vec<String> = std::env::args().skip(1).collect();
    for w in args.iter().step_by(2) {
        if !["-m", "--split", "--image", "--question", "-n", "--ids-out"].contains(&w.as_str()) {
            return Err(format!(
                "{w}: the flags are -m, --split, --image, --question, -n and --ids-out (each with a value)"
            )
            .into());
        }
    }
    let folder = flag(&args, "-m")?.ok_or("-m <folder> names the checkpoint folder")?;
    let split = flag(&args, "--split")?
        .ok_or("--split <file.gguf>: the folder written by `generate_mistral5 --write-split`")?;
    let image = flag(&args, "--image")?.ok_or("--image <png|jpeg> names the picture")?;
    let question = flag(&args, "--question")?.unwrap_or_else(|| "Describe this image.".to_string());
    let n: usize = flag(&args, "-n")?.map_or(Ok(160), |s| s.parse())?;
    let folder = Path::new(&folder);

    // The prompt: the template's text, tokenized with the special tokens parsed, each [IMG] the image's grid.
    let tekken = image_prompt::tekken_of(folder)?;
    let tok = tekken.tokenizer()?;
    let rgb = Rgb8::from_bytes(&std::fs::read(&image).map_err(|e| format!("{image}: {e}"))?)?;
    let (cols, rows) = mc::grid(rgb.width, rgb.height);
    let ids = image_prompt::image_prompt(&tok, &question, (cols, rows))?;
    let span = mc::spans(&ids)?
        .into_iter()
        .next()
        .ok_or("the prompt holds no image run")?;
    println!(
        "{WHAT}: {image} {}x{} -> grid {cols}x{rows}, {} tokens of tower rows, prompt {} ids; question {question:?}",
        rgb.width,
        rgb.height,
        span.at.len(),
        ids.len()
    );
    if let Some(out) = flag(&args, "--ids-out")? {
        std::fs::write(
            &out,
            serde_json::to_string(&ids).map_err(|e| format!("{out}: {e}"))?,
        )
        .map_err(|e| format!("{out}: {e}"))?;
    }

    // Phase 1: the tower on the card, then off it.
    let t = Instant::now();
    let rows_bf16 = {
        let params: serde_json::Value = serde_json::from_slice(
            &std::fs::read(folder.join("params.json")).map_err(|e| format!("params.json: {e}"))?,
        )
        .map_err(|e| format!("params.json: {e}"))?;
        let hp = consolidated::hparams(&params)?;
        let src = Consolidated::open(folder, &hp)?;
        let (ctx, stream) = bloomery_gpu::capsync::fresh_stream(0)?;
        // The tower sizes its activations for the image's own tokens (mistral-common caps the side at 1540 px, 3,025 tokens).
        let limits = vision::arch::pixtral::TokenLimits::new(1, cols * rows)?;
        let mut enc = Encoder::load_from(&ctx, &stream, hp.clone(), &src, limits)?;
        let loaded = t.elapsed().as_secs_f64();
        let patches = mc::preprocess(&rgb)?;
        let rows = {
            let r = enc.encode(&patches)?;
            stream.synchronize()?;
            r.rows.buf().to_host_vec(&stream)?
        };
        println!(
            "tower: {} blocks, {} bytes on the card, loaded in {loaded:.1} s, {} rows encoded in {:.2} s",
            hp.n_layer,
            enc.weight_bytes(),
            rows.len() / hp.out_dim,
            t.elapsed().as_secs_f64() - loaded
        );
        rows
    };

    // Phase 2: the placed model, the prompt with the rows in place, greedy steps.
    let ctx = (ids.len() + n + 8).next_multiple_of(64).max(512);
    let t = Instant::now();
    let header = gguf::Split::open(&split).map_err(|e| format!("open {split}: {e}"))?;
    let mut inputs =
        model::arch::mistral5::place::plan_inputs(&header, bloomery_gpu_mistral5::body::PASS_ROWS)?;
    inputs.room = workstation::host_available_read()?;
    let machine = workstation::plan_on(gate_card::room()?, inputs.model.layers);
    let plan = inputs.plan(&machine, ctx as u64, &PlanLevers::default())?;
    let host = bloomery_levers::at_main(&[])?.host();
    let mut model = Body::open_placed(
        header,
        (&plan, &inputs),
        0,
        host,
        (ctx, bloomery_gpu_mistral5::body::PASS_ROWS),
    )?;
    println!(
        "model: placed in {:.1} s, card experts a block {:?}, resident {} bytes, ctx {ctx}",
        t.elapsed().as_secs_f64(),
        plan.n_l,
        model.resident_bytes()
    );
    let t = Instant::now();
    let mut next = Body::prefill_media(
        &mut model,
        &ids,
        &[MediaSpan {
            at: span.at.clone(),
            rows: &rows_bf16,
        }],
    )?;
    println!(
        "prompt: {} ids in {:.2} s",
        ids.len(),
        t.elapsed().as_secs_f64()
    );
    let (eos, t) = (tekken.eos(), Instant::now());
    let mut out = Vec::new();
    while out.len() < n {
        if next == eos {
            break;
        }
        out.push(next);
        next = model.step(&[next])?;
    }
    println!(
        "generated {} ids in {:.2} s{}: {out:?}",
        out.len(),
        t.elapsed().as_secs_f64(),
        if next == eos { " (ended at </s>)" } else { "" }
    );
    println!("---\n{}\n---", tok.decode(&out));
    Ok(())
}

#[cfg(feature = "mistral5-chat")]
#[path = "shared/gate_card.rs"]
mod gate_card;
