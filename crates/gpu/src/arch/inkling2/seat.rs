//! Inkling 2's body behind the traits the common seats drive a draft through: [`Rollback`], which
//! takes back the positions its conv ring and window rings still hold or a checkpoint stands at, and
//! [`Marked`], which takes the checkpoints a prompt call's marks name, and [`Slots`], which the
//! serve seats' draft owners ask of every body they serve — this one holds a single sequence, so
//! a second is refused by name — and the trait of a body that takes media ([`MediaBody`]).
//!
//! A media load ([`GpuModel::enable_media`], once after the open) takes image rows in a prompt
//! call: the rows of a span replace the embeddings of its positions after the embedding norm (the
//! reference's `get_input_embeddings` norms the token ids and scatters the tower's rows over them,
//! so an image row is never normed), and every position of the sequence takes the next one — no
//! M-RoPE, no table of its own. Each pass of the call copies the rows of the spans inside it over
//! the stream the norm just wrote ([`MediaStage::write`], called from `RowWalk::embed_norm`, which
//! the whole-card and the placed pass both run), from pinned host rows widened once before the
//! call. A call with no span stages nothing and launches nothing more than a text call does.
//!
//! The sequence's record of its images ([`Images`]) is the one thing the positions hold that the
//! ids do not: a cut strictly inside an image is refused by name ([`Body::cut_to`]) and a grant
//! of the keep rule that lands inside one falls back to the image's first row ([`Body::kept`]),
//! as the Qwen3 body does on its rotation table's record. An image with a draft is refused by
//! name: a draft's taps are refused on a media load and the seat refuses the draft words beside
//! an encoder.

use super::body::{Body, CHECKPOINT_EVERY, rooms};
use super::state::{self, VisitStore};
use crate::checkpoint::{Checkpoints, Marked, prompt_marked};
use crate::media::{MediaBody, MediaSpan, check_spans};
use crate::model::{Rollback, Slots};
use crate::room::Roomed;
use crate::tensor::{Window, WindowMut};
use crate::{Gpu, GpuError, GpuModel, capturing};
use cuda_core::{CudaEvent, CudaStream, DeviceBuffer, PinnedHostBuffer};
use runtime::seqstate::Take;
use std::ops::Range;

const SLOTS: &str = "inkling2::Body::slots";

impl Rollback for Body {
    /// Back to `pos`, no device work down to [`Body::rollback_floor`]: every store is positional
    /// (a visit's K and V by position, its conv ring by `position mod rows`, the rest per token),
    /// and the next step or pass writes a position's rows before any launch reads them. The depth
    /// is measured from the written end: the conv ring holds [`Body::rollback_reach`] positions
    /// below it ([`runtime::stores::PASS_ROWS`], or the verify window a wider load's ring was
    /// built for), and the written end stays, so a second rollback is as deep as the first and
    /// the span between. Below it a checkpoint at `pos` puts the conv rings and the windowed
    /// visits' K/V rows the point reads back at the next device call ([`Body::cut_to`]); any
    /// other position is refused by name.
    fn rollback(&mut self, pos: u32) -> Result<(), GpuError> {
        self.cut_to(pos)
    }
}

impl Marked for Body {
    fn marks(&self, from: u32, to: u32) -> Vec<u32> {
        self.ckpt.marks(from, to)
    }

    fn call(&mut self, from: u32) {
        self.ckpt.call(from);
    }

    fn checkpoint(&mut self, gpu: &Gpu, pos: u32) -> Result<Take, GpuError> {
        Body::checkpoint(self, gpu, pos)
    }
}

/// One resident Inkling 2 sequence's per-visit K/V planes and conv rings, any K/V floor rooms
/// backing its windowless planes, position counters, host checkpoints and media image spans.
pub struct Seq {
    /// Declared before `rooms` so view handles drop before the backing rooms unmap.
    stores: Vec<VisitStore>,
    rooms: Vec<Roomed<()>>,
    held: u32,
    end: u32,
    conv_end: u32,
    ckpt: Checkpoints,
    images: Images,
}

/// Resident sequences of Inkling 2: each sequence holds its own per-visit K/V planes (or demand-
/// paged rooms under a K/V floor), conv rings, position counters, checkpoints and image record.
impl Slots for Body {
    type Seq = Seq;

    fn new_seq(&mut self, gpu: &Gpu) -> Result<Seq, GpuError> {
        let floor = self.kv_rooms.as_ref().map(|r| r.floor);
        let need: usize = if floor.is_some() {
            self.stores
                .iter()
                .zip(self.visits.iter())
                .map(|(s, v)| {
                    if self.hp.windowed[v.layer as usize] {
                        s.bytes()
                    } else {
                        s.conv.num_bytes()
                    }
                })
                .sum()
        } else {
            self.store_bytes()
        };
        let free = gpu.alloc_room()?;
        if need > free {
            return Err(GpuError::shape(
                SLOTS,
                format!("sequence needs {need} store bytes, card has {free}"),
            ));
        }
        let (stores, kv_rooms) = rooms::KvRooms::stores(
            &gpu.stream_handle(),
            &self.shapes,
            self.visits
                .iter()
                .map(|v| self.hp.windowed[v.layer as usize]),
            floor,
        )?;
        let lens = self.shapes.iter().map(|s| s.conv).collect();
        let ckpt = match state::ring_window(&self.shapes, self.hp.swa) {
            Some(win) => Checkpoints::sequence_windowed(
                gpu.context(),
                lens,
                win,
                self.ctx,
                CHECKPOINT_EVERY,
            )?,
            None => Checkpoints::sequence(gpu.context(), lens, self.ctx, CHECKPOINT_EVERY)?,
        };
        Ok(Seq {
            stores,
            rooms: kv_rooms.map_or_else(Vec::new, |r| r.rooms),
            held: 0,
            end: 0,
            conv_end: 0,
            ckpt,
            images: Images::default(),
        })
    }

    fn swap_seq(&mut self, _gpu: &Gpu, seq: &mut Seq) -> Result<(), GpuError> {
        if self.stores.len() != seq.stores.len() {
            return Err(GpuError::shape(
                SLOTS,
                "parked inkling2 sequence has another visit count",
            ));
        }
        if let Some(kr) = self.kv_rooms.as_mut() {
            if kr.rooms.len() != seq.rooms.len() {
                return Err(GpuError::shape(
                    SLOTS,
                    "parked inkling2 sequence has another room count",
                ));
            }
            std::mem::swap(&mut kr.rooms, &mut seq.rooms);
        }
        std::mem::swap(&mut self.stores, &mut seq.stores);
        std::mem::swap(&mut self.held, &mut seq.held);
        std::mem::swap(&mut self.end, &mut seq.end);
        std::mem::swap(&mut self.conv_end, &mut seq.conv_end);
        std::mem::swap(&mut self.ckpt, &mut seq.ckpt);
        if let Some(media) = self.media.as_mut() {
            std::mem::swap(&mut media.images, &mut seq.images);
        }
        Ok(())
    }

    /// One sequence's stores.
    fn seq_bytes(&self) -> usize {
        self.store_bytes()
    }

    fn parked_unbacked_floor(&self, seq: &Seq) -> u64 {
        let Some(r) = self.kv_rooms.as_ref() else {
            return 0;
        };
        seq.rooms
            .iter()
            .map(|room| room.unbacked_within(r.floor))
            .sum()
    }
}

/// The media call's name in its refusals.
const MEDIA: &str = "inkling2 prefill_media";

/// What a media load holds beside a text load: the staging of a call's rows and the record of the
/// images the sequence holds ([`GpuModel::enable_media`]).
pub(super) struct Media {
    pub(super) stage: MediaStage,
    pub(super) images: Images,
}

/// The images a sequence holds, as the absolute positions of their rows, ascending and disjoint.
/// A position is the sequence's own (an image shifts none), so the record is a list of ranges. It
/// holds the images of calls that finished: a call that fails part-way leaves the stores standing
/// nowhere ([`Body::kept`]) until a reset, which clears it.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Images {
    spans: Vec<Range<u32>>,
}

impl Images {
    /// The rows of the image that position `pos` lies strictly inside: one that starts at `pos`
    /// or ends at it holds no position inside.
    pub(super) fn around(&self, pos: u32) -> Option<Range<u32>> {
        self.spans
            .iter()
            .find(|r| r.start < pos && pos < r.end)
            .cloned()
    }

    /// Add the image of a call that finished.
    fn push(&mut self, rows: Range<u32>) {
        self.spans.push(rows);
    }

    /// Keep the images that start before `pos`; the caller has refused a `pos` inside one.
    pub(super) fn cut(&mut self, pos: u32) {
        self.spans.retain(|r| r.start < pos);
    }

    pub(super) fn clear(&mut self) {
        self.spans.clear();
    }
}

/// A span of the call as staged: its rows' absolute positions and the offset of its first row in
/// the staging buffer.
struct Staged {
    at: Range<usize>,
    from: usize,
}

/// The positions of one pass whose rows are media: `rows` rows from pass row `row`, read from the
/// staging buffer at `from`.
#[derive(Debug, PartialEq, Eq)]
struct Run {
    row: usize,
    rows: usize,
    from: usize,
}

/// The runs of a pass of the positions `unit` over the staged `spans` (`width` values a row): each
/// span's rows inside the pass, at their rows of it. A span the pass's boundary cuts gives each of
/// its passes its own rows only.
fn runs_of<'a>(
    spans: &'a [Staged],
    unit: &'a Range<usize>,
    width: usize,
) -> impl Iterator<Item = Run> + 'a {
    spans.iter().filter_map(move |st| {
        let (lo, hi) = (st.at.start.max(unit.start), st.at.end.min(unit.end));
        (lo < hi).then(|| Run {
            row: lo - unit.start,
            rows: hi - lo,
            from: st.from + (lo - st.at.start) * width,
        })
    })
}

/// A media call's rows on their way into the pass's stream. The staging buffer is pinned host
/// memory, written once per call by [`MediaStage::begin`] (each span's bf16 rows widened to f32,
/// exactly, span after span); each pass's runs ([`MediaStage::plan`]) are copied over the rows of
/// the stream the embedding norm wrote by [`MediaStage::write`], one asynchronous copy a run. A
/// call is eager: no copy is ever recorded into a graph, which would bake the staging address.
pub(super) struct MediaStage {
    host: PinnedHostBuffer<f32>,
    /// Recorded behind each pass's copies: the staging buffer is not written or freed while a
    /// copy still reads it.
    copied: CudaEvent,
    /// Values of a row.
    width: usize,
    spans: Vec<Staged>,
    /// The positions of the pass planned last and the runs of media rows inside it.
    unit: Range<usize>,
    runs: Vec<Run>,
    /// An armed instrument: each pass's stream rows as the first visit reads them, `(first
    /// position, rows)`, read back eagerly after the media rows are in.
    tap: Option<Vec<(usize, Vec<f32>)>>,
}

impl MediaStage {
    /// No rows staged, for rows of `width` values; the buffer grows with the first call that
    /// needs it.
    fn new(stream: &CudaStream, width: usize) -> Result<MediaStage, GpuError> {
        let ctx = stream.context();
        Ok(MediaStage {
            host: crate::tensor::pinned_zeroed(ctx, 0, "cuMemAllocHost (the image rows)")?,
            copied: ctx.new_event_with_flags(None)?,
            width,
            spans: Vec::new(),
            unit: 0..0,
            runs: Vec::new(),
            tap: None,
        })
    }

    /// Stage `spans`' rows of a call whose first position is `first`. Waits for the copies of the
    /// call before, and holds no span of it.
    fn begin(
        &mut self,
        stream: &CudaStream,
        first: usize,
        spans: &[MediaSpan<'_>],
    ) -> Result<(), GpuError> {
        self.copied.synchronize()?;
        self.end();
        let total: usize = spans.iter().map(|s| s.rows.len()).sum();
        if total > self.host.len() {
            self.host = crate::tensor::pinned_zeroed(
                stream.context(),
                total,
                "cuMemAllocHost (the image rows)",
            )?;
        }
        let mut from = 0;
        for s in spans {
            let dst = &mut self.host.as_mut_slice()[from..from + s.rows.len()];
            crate::media::widen_bf16(s.rows, dst);
            self.spans.push(Staged {
                at: first + s.at.start..first + s.at.end,
                from,
            });
            from += s.rows.len();
        }
        Ok(())
    }

    /// The call is over: no span, no run.
    pub(super) fn end(&mut self) {
        self.spans.clear();
        self.runs.clear();
    }

    /// The runs of a pass of the positions `unit`: each staged span's rows inside it, at their
    /// rows of the pass. A pass of a call with no span has none.
    pub(super) fn plan(&mut self, unit: Range<usize>) {
        self.runs.clear();
        self.runs.extend(runs_of(&self.spans, &unit, self.width));
        self.unit = unit;
    }

    /// Copy the planned runs over the rows of `x` (the pass's stream, `width` values a row), each
    /// in one asynchronous copy on `stream`. Refused by name on a capturing stream.
    pub(super) fn write(
        &mut self,
        stream: &CudaStream,
        x: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        const WHAT_W: &str = "inkling2::MediaStage::write";
        if self.runs.is_empty() {
            return Ok(());
        }
        if capturing(stream)? {
            return Err(GpuError::state(
                WHAT_W,
                "an eager pass: a captured graph would bake the staged rows' address",
            ));
        }
        for r in &self.runs {
            let src = self
                .host
                .as_slice()
                .get(r.from..r.from + r.rows * self.width)
                .ok_or_else(|| {
                    GpuError::shape(
                        WHAT_W,
                        format!(
                            "{} rows of {} from value {} of {} staged",
                            r.rows,
                            self.width,
                            r.from,
                            self.host.len()
                        ),
                    )
                })?;
            let mut dst = WindowMut::<f32>::of_mut(
                x,
                r.row * self.width * size_of::<f32>(),
                r.rows * self.width,
            )?;
            // SAFETY: `src` is pinned memory this staging buffer owns; it is neither written
            // ([`MediaStage::begin`] waits on `copied`, recorded behind this copy) nor freed (the
            // drop waits on it) while the copy reads it, so the copy reads it whole.
            unsafe { dst.copy_from_host_async_unchecked(stream, src)? };
            self.copied.record(stream)?;
        }
        Ok(())
    }

    /// With the tap armed, the pass's stream rows read back on `stream`, as the first visit reads
    /// them: after the embedding norm and the media rows over it. Read apart from the copies, so
    /// a copy placed anywhere but behind the norm is seen in what it reads.
    pub(super) fn tap(
        &mut self,
        stream: &CudaStream,
        x: &DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        if let Some(tap) = self.tap.as_mut() {
            let rows = Window::<f32>::of(x, 0, self.unit.len() * self.width)?;
            tap.push((self.unit.start, rows.to_host_vec(stream)?));
        }
        Ok(())
    }
}

impl Drop for MediaStage {
    fn drop(&mut self) {
        // The pinned rows outlive any copy still reading them. A failure on the drop path is
        // unreportable and ignored.
        let _ = self.copied.synchronize();
    }
}

impl Body {
    /// Whether the load takes media ([`GpuModel::enable_media`]).
    #[must_use]
    pub fn takes_media(&self) -> bool {
        self.media.is_some()
    }

    /// The images the sequence holds, as the absolute positions of their rows, ascending.
    #[must_use]
    pub fn image_rows(&self) -> Vec<Range<u32>> {
        self.media
            .as_ref()
            .map_or_else(Vec::new, |m| m.images.spans.clone())
    }

    /// The image the position `pos` lies strictly inside, on a media load.
    pub(super) fn image_around(&self, pos: u32) -> Option<Range<u32>> {
        self.media.as_ref().and_then(|m| m.images.around(pos))
    }

    /// Why a call with `spans` spans cannot run on this load, `None` when it can: a text load has
    /// no staging for a span's rows, a load with no prompt pass steps its prompt one id at a time
    /// and has no place for them, and a draft's taps would read the image rows as features.
    fn media_unfit(&self, spans: usize) -> Option<String> {
        if spans == 0 {
            return None;
        }
        if self.media.is_none() {
            return Some(format!(
                "a prompt with {spans} media spans on a text load (GpuModel::enable_media makes \
                 a media load)"
            ));
        }
        if self.pass_rows() == 0 {
            return Some(
                "a load with no prompt pass steps its prompt one id at a time and has no place \
                 for a span's rows"
                    .to_owned(),
            );
        }
        self.draft_set().then(|| {
            "a draft's taps are set: an image with a draft is refused (the taps would read the \
             image rows as the target's features)"
                .to_owned()
        })
    }
}

impl GpuModel<Body> {
    /// Make the load a media load, once, after the open: the staging of a call's rows and the
    /// record of the sequence's images ([`MediaBody::prefill_media`]). No table is made (an
    /// image's rows take the sequence's next positions), so, unlike a rotation table's, the call
    /// may come after any other. Refused by name: a second call, a draft's taps set
    /// ([`GpuModel::set_draft_taps`]) and a load with no prompt pass (a placed load with no room
    /// for its buffers steps its prompt).
    pub fn enable_media(&mut self) -> Result<(), GpuError> {
        const WHAT_E: &str = "inkling2 enable_media";
        let (gpu, _, body) = self.body_parts(WHAT_E)?;
        if body.media.is_some() {
            return Err(GpuError::state(WHAT_E, "a load that takes no media yet"));
        }
        if body.draft_set() {
            return Err(GpuError::state(
                WHAT_E,
                "a load with no draft's taps set: an image with a draft is refused",
            ));
        }
        if body.pass_rows() == 0 {
            return Err(GpuError::shape(
                WHAT_E,
                "a load with the prompt pass's buffers (a placed load with no room for them \
                 steps its prompt one id at a time, which has no place for a span's rows)",
            ));
        }
        body.media = Some(Media {
            stage: MediaStage::new(gpu.stream(), body.width())?,
            images: Images::default(),
        });
        Ok(())
    }

    /// Keep (`on`) or stop keeping and drop what was kept of every pass's stream rows as the
    /// first visit reads them: the rows of the pass's positions after a media call's rows
    /// replaced theirs, `(first position, rows)` read back eagerly after each pass's copies. An
    /// instrument for gates; refused by name on a text load.
    pub fn set_media_tap(&mut self, on: bool) -> Result<(), GpuError> {
        let (_, _, body) = self.body_parts("set_media_tap")?;
        let media = body.media.as_mut().ok_or_else(|| {
            GpuError::shape("set_media_tap", "a load opened with media (enable_media)")
        })?;
        media.stage.tap = on.then(Vec::new);
        Ok(())
    }

    /// The rows the tap kept since the last call ([`GpuModel::set_media_tap`]), in pass order, and
    /// the tap emptied.
    pub fn take_media_tap(&mut self) -> Result<Vec<(usize, Vec<f32>)>, GpuError> {
        let (_, _, body) = self.body_parts("take_media_tap")?;
        body.media
            .as_mut()
            .and_then(|m| m.stage.tap.as_mut())
            .map(std::mem::take)
            .ok_or(GpuError::state(
                "take_media_tap",
                "the tap armed on a media load",
            ))
    }

    /// The images the live sequence holds, as the absolute positions of their rows.
    pub fn image_rows(&self) -> Result<Vec<Range<u32>>, GpuError> {
        Ok(self.body("image_rows")?.image_rows())
    }
}

impl MediaBody for Body {
    type Span<'a> = MediaSpan<'a>;

    fn media_span<'s>(s: &'s MediaSpan<'_>) -> &'s MediaSpan<'s> {
        s
    }

    /// Spans on a text load, on a load with no prompt pass and under a draft's taps.
    fn media_refusal(m: &GpuModel<Body>, spans: usize) -> Option<String> {
        m.body(MEDIA).ok()?.media_unfit(spans)
    }

    /// The prompt call of `ids` ([`GpuModel::prompt_pass`]: passes of up to
    /// [`crate::arch::inkling2::Body::pass_rows`] rows, with the call's checkpoints of the text
    /// call, [`prompt_marked`]: the stores a request that shares the call's prompt restarts from)
    /// with each span's rows copied over the stream of its positions after the embedding norm,
    /// the argmax after the last id. A call with no span is the plain call. The spans are checked
    /// before anything runs: each non-empty and whole inside the call, ascending and disjoint
    /// ([`check_spans`]), and then [`Body::media_unfit`]; a call that fails part-way leaves the
    /// stores to a reset, as the plain call does, and the images of the call are recorded only
    /// when it finished.
    fn prefill_media(
        m: &mut GpuModel<Body>,
        ids: &[u32],
        spans: &[MediaSpan<'_>],
    ) -> Result<u32, GpuError> {
        if ids.is_empty() {
            return Err(GpuError::shape(MEDIA, "a media prompt of no ids"));
        }
        check_spans(MEDIA, spans, ids.len(), m.body(MEDIA)?.width())?;
        if spans.is_empty() {
            return prompt_marked(m, ids, |m, seg| m.prompt_pass(seg));
        }
        if let Some(why) = m.body(MEDIA)?.media_unfit(spans.len()) {
            return Err(GpuError::shape(MEDIA, why));
        }
        let pos = m.pos();
        {
            let (gpu, _, body) = m.body_parts(MEDIA)?;
            if capturing(gpu.stream())? {
                return Err(GpuError::state(
                    MEDIA,
                    "an eager call: a captured pass would bake the staged rows' address",
                ));
            }
            let Some(media) = body.media.as_mut() else {
                return Err(GpuError::state(MEDIA, "the media load's staging"));
            };
            media.stage.begin(gpu.stream(), pos as usize, spans)?;
        }
        let ran = prompt_marked(m, ids, |m, seg| m.prompt_pass(seg));
        let (_, _, body) = m.body_parts(MEDIA)?;
        let Some(media) = body.media.as_mut() else {
            return ran;
        };
        media.stage.end();
        if ran.is_ok() {
            for s in spans {
                // `check_spans` held every span inside the call, whose ids fit `u32`.
                media
                    .images
                    .push(pos + s.at.start as u32..pos + s.at.end as u32);
            }
        }
        ran
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A span a pass boundary cuts gives each pass its own rows: the rows of the span's positions
    /// inside the pass, at the pass's row of that position, read from the staging buffer where
    /// that position's row was staged. Spans of rows of 4 values: one at positions 10..30 staged
    /// from value 0, one at 34..36 staged from value 80 (20 rows of 4 before it).
    #[test]
    fn a_span_cut_by_passes_gives_each_pass_its_own_rows() {
        let spans = [
            Staged {
                at: 10..30,
                from: 0,
            },
            Staged {
                at: 34..36,
                from: 80,
            },
        ];
        let runs = |unit: Range<usize>| -> Vec<(usize, usize, usize)> {
            runs_of(&spans, &unit, 4)
                .map(|r| (r.row, r.rows, r.from))
                .collect()
        };
        assert_eq!(
            runs(0..16),
            [(10, 6, 0)],
            "the pass that ends inside the first span"
        );
        assert_eq!(
            runs(16..32),
            [(0, 14, 24)],
            "the pass that starts inside it"
        );
        assert_eq!(runs(12..14), [(0, 2, 8)], "a pass wholly inside it");
        assert_eq!(runs(32..40), [(2, 2, 80)], "the second span alone");
        assert!(runs(30..34).is_empty(), "between the spans");
        assert!(runs(36..44).is_empty(), "after both");
        assert_eq!(runs(0..40), [(10, 20, 0), (34, 2, 80)], "both, in order");
    }

    /// A position is inside an image only strictly: at its first row and at its end the sequence
    /// stands where a call may start; a cut keeps the images that start before it.
    #[test]
    fn a_position_strictly_inside_an_image_is_named() {
        let mut images = Images::default();
        assert_eq!(images.around(5), None, "no image");
        images.push(3..199);
        images.push(210..218);
        assert_eq!(images.around(3), None, "at the first row");
        assert_eq!(images.around(4), Some(3..199), "the row after it");
        assert_eq!(images.around(198), Some(3..199), "the last row inside");
        assert_eq!(images.around(199), None, "at its end");
        assert_eq!(images.around(205), None, "between the images");
        assert_eq!(images.around(217), Some(210..218), "inside the second");
        images.cut(210);
        assert_eq!(
            (images.spans.len(), images.spans.first().cloned()),
            (1, Some(3..199)),
            "a cut at the second's first row drops it"
        );
        images.cut(3);
        assert_eq!(
            images,
            Images::default(),
            "a cut at the first's first row drops it"
        );
    }
}
