//! Nemotron 3.5 Decision's part of the decide seat (`serve_seats::decide`, its rows in `ROWS` and
//! `BODIES`): a SystemOne request read and checked by the release's rules, one read a question, each
//! one pass of the encoder (`gpu-nemotron-decision`, every position attending every other) whose
//! last row is scored by the file's own head at the label tokens. The model is a GGUF file or the
//! release's checkpoint folder. A request the decision crate refuses is a 400 with its message, an
//! image or a video a 501, a read past the seat's context a 400 by name (before any read runs), an
//! encoder or label failure a 500. Each request's stages go to stderr on one line.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use bloomery_gpu::media::ImageSpan;
use bloomery_gpu::{Gpu, GpuError};
use bloomery_gpu_gates::generate::choose_ctx;
use bloomery_gpu_gates::{GateError, model_file};
use bloomery_gpu_nemotron_decision::{Encoder, card_bytes, max_ctx};
use cuda_core::CudaContext;
use decision::nemotron::Model;
use decision::release::nemotron as release;
use decision::render::dumps;
use gguf::Split;
use model::placement::ctx_ask::{Probe, Short, Side};
use model::placement::workstation::{self, CardSpec};
use serve::decide::{DecideError, Decided, HeadSource};

use crate::lev_seat::classify;
use crate::serve_seats::decide::{Backbone, CtxAsk, Decision, Hidden};
use crate::serve_seats::folder;

/// The architecture word of the model's files and folders.
const ARCH: &str = release::BACKBONES[0];

/// The model `from` names: its template, labels, label rows and limits, with the tokenizer its
/// reads are written by. No head file is read beside it; the seat never passes one.
pub fn open(from: HeadSource<'_>) -> Result<Box<dyn Decision>, GateError> {
    let HeadSource::InFile(path) = from else {
        return Err("the decision's head is its model file's own: no head file is read".into());
    };
    let model = model_file::with_tokenizer(path, Model::open)??;
    Ok(Box::new(Nemotron { model }))
}

/// Whether the encoder opens a file of architecture `arch`.
pub fn opens(arch: &str) -> bool {
    arch == ARCH
}

/// The context of a load of `file` on `card`: the one asked, or the largest whose load the card
/// holds, at most what one pass takes. The encoder reads a question in one pass, so it has no
/// prompt ubatch to size.
pub fn settle(file: &Split, asked: &CtxAsk, card: CardSpec) -> Result<(usize, usize), GateError> {
    if let Some(n) = asked.ubatch {
        return Err(format!(
            "--ubatch-size {n}: this model reads a question in one pass, whose every position \
             attends every other; it takes no ubatch (leave the flag out)"
        )
        .into());
    }
    let most = u64::try_from(max_ctx(file)?)?;
    let machine = workstation::placed_with_arena(card, 0, 0);
    let view = machine
        .whole_card()
        .ok_or_else(|| format!("the whole load on {}: a machine with no card", card.name))?;
    let chosen = choose_ctx(
        file,
        (asked.ctx, 1),
        (Some((most, "the encoder's unscaled queries")), None),
        |ctx| -> Result<_, GateError> {
            let need = view
                .floor_bytes(card_bytes(file, usize::try_from(ctx)?)?, 0, 0)
                .ok_or("the load's bytes pass u64")?;
            let room = view.read_capped_bytes(None);
            Ok(if need <= room {
                Probe::Holds(())
            } else {
                Probe::Short(Short {
                    on: Side::Card,
                    need,
                    room,
                })
            })
        },
    )?;
    eprintln!("{}", chosen.line());
    let ctx = usize::try_from(chosen.slot_ctx)?;
    Ok((ctx, ctx))
}

/// The encoder of the file or folder at `path` on `card`, for reads of up to `ctx` positions.
pub fn open_encoder(
    path: &Path,
    ctx: usize,
    card: CardSpec,
) -> Result<(Box<dyn Hidden>, Arc<Split>), GateError> {
    let gpu = Gpu::open_card(card.name, card.device)?;
    let encoder = if path.is_dir() {
        let f = folder::open(path, ARCH)?;
        from_folder(f, ctx, gpu)?
    } else {
        Encoder::open(model_file::header(path)?, ctx, gpu)?
    };
    let file = encoder.header();
    Ok((Box::new(encoder), file))
}

#[cfg(feature = "checkpoint")]
fn from_folder(f: folder::Opened, ctx: usize, gpu: Gpu) -> Result<Encoder, GateError> {
    Ok(Encoder::open_folder(f.header, &f.source, ctx, gpu)?)
}

/// A build without the `checkpoint` feature opens no folder: [`folder::open`] refused it.
#[cfg(not(feature = "checkpoint"))]
fn from_folder(_: folder::Opened, _: usize, _: Gpu) -> Result<Encoder, GateError> {
    Err("a checkpoint folder is opened by a build with the checkpoint feature".into())
}

impl Hidden for Encoder {
    /// A pass starts from its own ids: there is no position to go back from.
    fn reset(&mut self) -> Result<(), GpuError> {
        Ok(())
    }

    fn prefill_hidden(&mut self, ids: &[u32]) -> Result<Vec<f32>, GpuError> {
        let all: Vec<usize> = (0..ids.len()).collect();
        Ok(self.pass(ids, &all, false)?.rows.concat())
    }

    fn last_hidden(&mut self, ids: &[u32]) -> Result<Vec<f32>, GpuError> {
        let last = ids.len().saturating_sub(1);
        Ok(self.pass(ids, &[last], false)?.rows.concat())
    }

    fn prefill_hidden_media(
        &mut self,
        _: &[u32],
        _: &[ImageSpan<'_>],
    ) -> Result<Vec<f32>, GpuError> {
        Err(GpuError::Shape {
            what: "the decision encoder",
            detail: "reads text alone; the seat opens no image encoder beside it".into(),
        })
    }

    fn context(&self) -> &Arc<CudaContext> {
        self.runtime().context()
    }
}

struct Nemotron {
    model: Model,
}

impl Decision for Nemotron {
    fn hidden_size(&self) -> usize {
        self.model.label().width()
    }

    fn decide(&mut self, body: &str, on: &mut Backbone) -> Result<Decided, DecideError> {
        let t0 = Instant::now();
        let json = decision::json::parse(body).map_err(classify)?;
        let req = self.model.request(&json).map_err(classify)?;
        let asked = self.model.plan(&req).map_err(classify)?;
        // Every read is written and sized before the first one runs.
        let reads = self
            .model
            .reads(&req, &asked, &on.tokenizer)
            .map_err(classify)?;
        for (a, ids) in asked.iter().zip(&reads) {
            if ids.len() > on.ctx {
                return Err(DecideError::Refused(format!(
                    "{}: the read is {} tokens, past this server's context of {}; the input is \
                     not truncated",
                    req.questions[a.question].id,
                    ids.len(),
                    on.ctx
                )));
            }
        }
        let label = self.model.label();
        let (mut read_ms, mut scores) = (0.0, Vec::with_capacity(reads.len()));
        for (a, ids) in asked.iter().zip(&reads) {
            let (last, ms) = on
                .last_hidden(ids)
                .map_err(|e| DecideError::Engine(format!("the encoder: {e}")))?;
            read_ms += ms;
            scores.push(label.logits(&last, a.outputs).map_err(classify)?);
        }
        let n_tokens: usize = reads.iter().map(Vec::len).sum();
        let answers = label.answers(&req, &asked, &scores).map_err(classify)?;
        let body = dumps(&label.body(&on.name, answers, n_tokens), false);
        let total_ms = t0.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "bloomery-serve: {} n={n_tokens} reads={} read={read_ms:.1} answer+={:.1}",
            release::NAME,
            reads.len(),
            total_ms - read_ms
        );
        Ok(Decided {
            body,
            prompt_n: n_tokens,
            prompt_ms: read_ms,
            head_ms: total_ms - read_ms,
        })
    }
}
