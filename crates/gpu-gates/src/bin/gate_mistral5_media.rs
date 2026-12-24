//! GPU gate for image rows in the prompt pass of the whole-card Mistral 5 body (`crates/gpu-mistral5/src/media.rs`, the overlay
//! `Body::enqueue_pass` runs after the embedding lookup). The cut fixture (`/models/fixtures/mistral5-cut`, no vision tensors) loads
//! whole on the card, as `gate_mistral5_body` loads it; the tower and the oracle are not needed, because the test is an identity.
//!
//! The identity: the p300 prompt of the fixture's frozen set as plain text ids, and the same prompt with two spans of it (positions
//! 100..160 and 250..290, each across a pass boundary of the [`CAP`]-row passes, 128 and 256) written as `[IMG]` ids whose rows are
//! the text embedding rows of the ids they replace (`MediaBody::prefill_media`). The embedding table is bf16 and the lookup widens it
//! to f32 exactly as the stage does, so the two runs make the same embeddings: the logits of the prompt and of one decode step after
//! it must be bit for bit equal. Which row lands on which position, across the passes, and that every other position keeps its own
//! lookup, are all in that one equality.
//!
//! Two loads run every clause: the folder's matrices in eight-bit words, then, their clauses named `six_…`, in the six-bit ones a
//! user's load holds where its card reads them (`model_file::ask`).
//!
//! FAIL-first: the same rows one position late, and the `[IMG]` ids with no rows, must each give logits that are not the text
//! prompt's.
//!
//! The placed path (`Body::refresh`, the real model) is the real gate's: `gate_mistral5_vision` runs the same two defects there.

#[cfg(all(feature = "mistral5", feature = "hf"))]
#[path = "shared/mistral5_taps.rs"]
#[allow(
    dead_code,
    reason = "shared by the Mistral 5 gates; this one runs a part of it"
)]
mod mistral5_taps;

#[cfg(all(feature = "mistral5", feature = "hf"))]
#[path = "shared/mistral5_drafts.rs"]
#[allow(
    dead_code,
    reason = "shared by the Mistral 5 gates; the taps module names it"
)]
mod mistral5_drafts;

#[cfg(all(feature = "mistral5", feature = "hf"))]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with(gate::NAME, gate::run())
}

#[cfg(not(all(feature = "mistral5", feature = "hf")))]
fn main() {
    eprintln!("gate_mistral5_media needs the mistral5 and hf features");
    std::process::exit(2);
}

#[cfg(all(feature = "mistral5", feature = "hf"))]
mod gate {
    use std::ops::Range;
    use std::path::Path;
    use std::time::Instant;

    use bloomery_gpu::folder::Folder;
    use bloomery_gpu::media::{MediaBody, MediaSpan};
    use bloomery_gpu::{Gpu, GpuModel};
    use bloomery_gpu_gates::{GateError, checks_failed, model_file};
    use bloomery_gpu_mistral5::body::Body;
    use model::arch::mistral5::hparams::Hparams;
    use model_hf::arch::mistral5::Checkpoint;
    use model_hf::folder::{self, Ask};
    use refset::arch::mistral5::{self as taps, TapSet};
    use safetensors::{Dtype, Folder as Safetensors};

    use super::mistral5_taps::{Checks, bits};

    pub const NAME: &str = "gate_mistral5_media";

    /// Positions the state holds: p300 and a decode step.
    const CTX: usize = 320;
    /// Rows a pass takes: p300 runs as 128 + 128 + 44.
    const CAP: usize = 128;
    /// `[IMG]`, the id of a position whose embedding the rows replace.
    const IMG: u32 = 10;
    const EMBEDDING: &str = "tok_embeddings.weight";
    /// The two spans, each across a pass boundary.
    const SPANS: [Range<usize>; 2] = [100..160, 250..290];

    /// The text embedding rows of `ids`, bf16, back to back.
    fn rows_of(table: &[u8], dim: usize, ids: &[u32]) -> Result<Vec<u16>, GateError> {
        let mut out = Vec::with_capacity(ids.len() * dim);
        for &id in ids {
            let at = id as usize * dim * 2;
            let row = table
                .get(at..at + dim * 2)
                .ok_or_else(|| format!("{NAME}: id {id} is past the embedding table"))?;
            out.extend(
                row.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u16::from_le_bytes(*c)),
            );
        }
        Ok(out)
    }

    /// The prompt's logits and greedy id, and those of the decode step that feeds the greedy id.
    type Run = ((u32, Vec<f32>), (u32, Vec<f32>));

    fn after(model: &mut GpuModel<Body>, first: u32) -> Result<Run, GateError> {
        let p = (first, model.logits()?);
        let next = model.step(&[first])?;
        Ok((p, (next, model.logits()?)))
    }

    pub fn run() -> Result<(), GateError> {
        let failed = run_words(false)? + run_words(true)?;
        if failed > 0 {
            return Err(checks_failed());
        }
        println!("{NAME}: PASS");
        Ok(())
    }

    /// Every clause over a load whose matrices are in six-bit words, or (`six` false) in eight-bit ones; how many failed.
    fn run_words(six: bool) -> Result<usize, GateError> {
        let t0 = Instant::now();
        let (arm, ask) = if six {
            ("six_", model_file::ask(Some(true)))
        } else {
            ("", Ask::default())
        };
        let set = TapSet::named(&taps::TAPS, taps::CUT)?;
        let ids = set.prompt("p300")?.ids("prompt_ids")?;
        let opened = folder::open_untokenized::<Checkpoint>(Path::new(taps::MODEL), ask)?;
        let mut ck = Checks {
            arm,
            ..Checks::default()
        };
        let held = model_file::six_held(opened.header.iter_tensors().map(|(_, t)| t.ty));
        ck.line(
            "words",
            held == six,
            &format!("six-bit words held {held}, the arm's {six}"),
        );
        let dim = Hparams::read(&opened.header)
            .map_err(|e| format!("{NAME}: header: {e}"))?
            .n_embd;
        let table = Safetensors::open_part(Path::new(taps::MODEL), &[EMBEDDING])
            .map_err(|e| format!("{NAME}: {EMBEDDING}: {e}"))?;
        let emb = table
            .raw(EMBEDDING)
            .map_err(|e| format!("{NAME}: {EMBEDDING}: {e}"))?;
        if emb.dtype != Dtype::Bf16 {
            return Err(format!(
                "{NAME}: {EMBEDDING} is {}; the gate reads bf16",
                emb.dtype.name()
            )
            .into());
        }
        if emb.shape.len() != 2 || emb.shape[1] != dim {
            return Err(format!(
                "{NAME}: {EMBEDDING} has shape {:?}; the model's width is {dim}",
                emb.shape
            )
            .into());
        }
        let mut model = Body::open(
            Gpu::new()?,
            Folder::new(opened.header, opened.source),
            CTX,
            CAP,
        )?;
        println!(
            "{NAME}: {arm}{} loaded in {:.1} s, {} ids of p300, spans {:?} of passes of {CAP} rows",
            taps::MODEL,
            t0.elapsed().as_secs_f64(),
            ids.len(),
            SPANS
        );

        // The text prompt as it is.
        model.reset()?;
        let first = Body::prompt(&mut model, &ids)?;
        let (text_p, text_s) = after(&mut model, first)?;

        // The same prompt with the spans as [IMG] ids and the replaced ids' rows.
        let mut img = ids.clone();
        let rows: Vec<Vec<u16>> = SPANS
            .iter()
            .map(|r| {
                img[r.clone()].fill(IMG);
                rows_of(emb.bytes, dim, &ids[r.clone()])
            })
            .collect::<Result<_, _>>()?;
        let spans = |shift: usize| -> Vec<MediaSpan<'_>> {
            SPANS
                .iter()
                .zip(&rows)
                .map(|(r, rows)| MediaSpan {
                    at: r.start + shift..r.end + shift,
                    rows,
                })
                .collect()
        };
        model.reset()?;
        let first = Body::prefill_media(&mut model, &img, &spans(0))?;
        let (got_p, got_s) = after(&mut model, first)?;
        for (label, (t, g)) in [("prompt", (&text_p, &got_p)), ("step", (&text_s, &got_s))] {
            let (same, d) = bits(&t.1, &g.1);
            ck.line(
                &format!("rows_are_the_lookup_{label}"),
                same && t.0 == g.0,
                &format!(
                    "greedy {} against {}, logits bit for bit the text prompt's (max |delta| {d:.2e})",
                    g.0, t.0
                ),
            );
        }

        // FAIL-first: the rows one position late (the spans' last positions keep their own ids there).
        let mut late_ids = ids.clone();
        for r in &SPANS {
            late_ids[r.start + 1..r.end + 1].fill(IMG);
        }
        model.reset()?;
        let first = Body::prefill_media(&mut model, &late_ids, &spans(1))?;
        let (late, _) = after(&mut model, first)?;
        let (same, d) = bits(&text_p.1, &late.1);
        ck.line(
            "failfirst_rows_one_late",
            !same,
            &format!("logits differ from the text prompt's (max |delta| {d:.2e}; a defect must not be the identity)"),
        );
        // FAIL-first: no rows, the [IMG] ids' own embeddings.
        model.reset()?;
        let first = Body::prompt(&mut model, &img)?;
        let (none, _) = after(&mut model, first)?;
        let (same, d) = bits(&text_p.1, &none.1);
        ck.line(
            "failfirst_no_rows",
            !same,
            &format!("logits differ from the text prompt's (max |delta| {d:.2e}; a defect must not be the identity)"),
        );

        ck.summary(t0.elapsed().as_secs_f64());
        Ok(ck.failed)
    }
}
