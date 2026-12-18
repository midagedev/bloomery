//! Image rows in a Mistral 5 prompt call: [`MediaBody`] for [`Body`].
//!
//! Mistral 5's attention is NoPE and its other mixer is the GDP recurrence, so an image changes
//! nothing about positions: every id of the call takes its place on the sequence as a text id
//! does, and a media span only replaces the embedding of the positions it covers
//! (the reference's `embed_input_ids` gives the `[IMG]` positions the adapter's rows and every
//! other id, the breaks between grid rows and the `[IMG_END]` after the last, the text model's own
//! embedding; a caller's span runs from the first `[IMG]` to the last one of the last grid row,
//! with the break rows the tower hands it between the grid rows, which are the embedding of
//! `[IMG_BREAK]` itself).
//!
//! A call stages its spans once ([`MediaStage`]: every row widened to f32 and uploaded back to back,
//! `rows · n_embd · 4` bytes) and each embedding the pass writes is overlaid with the rows of its
//! positions: a whole-card load's pass after the lookup of its rows ([`Body::enqueue_pass`]), a
//! placed load's pass or step after the upload of its host embedding rows ([`Body::stage_pass`]).
//! The stage lives for the call: [`Body::prompt`] runs as it does on text (a placed load's one id
//! is its step), so a call leaves the state a text prompt of the same length leaves.

use std::ops::Range;

use bloomery_gpu::media::{MediaBody, MediaSpan, check_spans, widen_bf16};
use bloomery_gpu::{GpuError, GpuModel, Pitched, dtod_2d};
use cuda_core::{CudaStream, DeviceBuffer};

use crate::body::Body;

const WHAT: &str = "mistral5::Body::prefill_media";

/// A call's spans on the card: their absolute positions and their rows as f32.
pub(crate) struct MediaStage {
    n_embd: usize,
    /// Ascending, disjoint absolute positions, each with the index of its first row in `rows`.
    spans: Vec<(Range<u32>, usize)>,
    rows: DeviceBuffer<f32>,
}

impl MediaStage {
    /// The spans of a call whose first position is `first`, uploaded on `stream`; the spans are
    /// already checked ([`check_spans`]).
    fn new(
        stream: &CudaStream,
        first: u32,
        n_embd: usize,
        spans: &[MediaSpan<'_>],
    ) -> Result<MediaStage, GpuError> {
        let total: usize = spans.iter().map(|s| s.at.len()).sum();
        let mut host = vec![0f32; total * n_embd];
        let mut at = Vec::with_capacity(spans.len());
        let mut row = 0;
        for s in spans {
            let (lo, hi) = (
                u32::try_from(s.at.start)
                    .ok()
                    .and_then(|p| first.checked_add(p)),
                u32::try_from(s.at.end)
                    .ok()
                    .and_then(|p| first.checked_add(p)),
            );
            let (Some(lo), Some(hi)) = (lo, hi) else {
                return Err(GpuError::shape(
                    WHAT,
                    format!(
                        "a media span at {:?} of a call from position {first}: its positions pass u32",
                        s.at
                    ),
                ));
            };
            widen_bf16(s.rows, &mut host[row * n_embd..(row + s.at.len()) * n_embd]);
            at.push((lo..hi, row));
            row += s.at.len();
        }
        Ok(MediaStage {
            n_embd,
            spans: at,
            rows: DeviceBuffer::from_host(stream, &host)?,
        })
    }

    /// Overwrite, in `emb` (`m` rows of `n_embd` f32, row `i` the position `first + i`), the rows
    /// of the positions of `first..first + m` that a span holds. Asynchronous on `stream`.
    pub(crate) fn overlay(
        &self,
        stream: &CudaStream,
        emb: &mut DeviceBuffer<f32>,
        first: u32,
        m: usize,
    ) -> Result<(), GpuError> {
        let end = first.saturating_add(m as u32);
        for (at, row0) in &self.spans {
            let (a, b) = (at.start.max(first), at.end.min(end));
            if a >= b {
                continue;
            }
            let bytes = (b - a) as usize * self.n_embd * 4;
            dtod_2d(
                stream,
                (
                    &self.rows,
                    (row0 + (a - at.start) as usize) * self.n_embd * 4,
                ),
                (emb, (a - first) as usize * self.n_embd * 4),
                Pitched {
                    width: bytes,
                    rows: 1,
                    dev_pitch: bytes,
                    host_pitch: bytes,
                },
            )?;
        }
        Ok(())
    }
}

impl MediaBody for Body {
    type Span<'a> = MediaSpan<'a>;

    fn media_span<'s>(s: &'s MediaSpan<'_>) -> &'s MediaSpan<'s> {
        s
    }

    /// The prompt call of `ids` from the model's position with the spans' rows in place of their
    /// positions' embeddings, and the greedy token after the last id. Refused by name before
    /// anything runs: a span the call does not hold whole, spans out of order, a call of no id.
    fn prefill_media(
        m: &mut GpuModel<Body>,
        ids: &[u32],
        spans: &[MediaSpan<'_>],
    ) -> Result<u32, GpuError> {
        if ids.is_empty() {
            return Err(GpuError::shape(WHAT, "a media prompt of no ids"));
        }
        let first = m.pos();
        let n_embd = {
            let (_, _, body) = m.body_parts(WHAT)?;
            // A card embedding is looked up inside a pass (`Body::enqueue_pass`), which a load of
            // one-row steps never runs: its steps would walk the prompt without the image rows.
            if body.cap() == 1 && !body.host_embed() {
                return Err(GpuError::State {
                    what: WHAT,
                    missing: "a load with prompt passes (more than one row) or a host embedding, for image rows",
                });
            }
            body.n_embd()
        };
        check_spans(WHAT, spans, ids.len(), n_embd)?;
        {
            let (gpu, _, body) = m.body_parts(WHAT)?;
            let stage = MediaStage::new(gpu.stream(), first, n_embd, spans)?;
            body.set_media(Some(stage));
        }
        let ran = Body::prompt(m, ids);
        // The passes took the rows they were given; a stage left is a refused call's.
        m.body_parts(WHAT)?.2.set_media(None);
        ran
    }
}
