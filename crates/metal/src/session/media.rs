//! Images in a Metal session's prompt: the one owner a family's media hook calls (qwen4exp's
//! today).
//!
//! An image reaches a prompt call as rows: the tower's output for its patches (`crate::vision`),
//! `nx · ny` f32 rows of the text model's width in reading order, which stand in the prompt for
//! the `nx · ny` placeholder ids of the image's span. What this module owns:
//!
//! * [`RowKey`] — an image's identity: the sha256 of its token plan and its patch values (the
//!   decoded pixels after the plan's stretch). Two images with one key encode to the same rows.
//! * [`Tower`] — the encoder of one projector file on its device, with the rows of the images it
//!   encoded last kept by key ([`Tower::rows`]): an image already encoded runs no encoder again.
//! * [`SeqMedia`] — what one sequence holds of its images, beside the family's own state:
//!   - the rotation table's host side ([`SeqRows`]), on a family whose images rotate by M-RoPE
//!     ([`SeqMedia::new`]): an image's positions rewrite the rows from its first on, which the
//!     family copies to its device table; a cut that drops an image and a reset write the rows
//!     back ([`SeqMedia::cut`], [`SeqMedia::reset`]). A family whose image rows take the
//!     sequence's next positions has no table ([`SeqMedia::plain`]): every rewrite is none;
//!   - the spans the sequence holds, and the rows of the call in flight: a pass or a step asks
//!     for the copies of its window ([`SeqMedia::splices`], one per image the window meets,
//!     wherever the window's 64-row edges fall), or their values on the host for a family that
//!     embeds its ids there ([`SeqMedia::host_rows`]), and the image rows of its PLE hash
//!     ([`SeqMedia::ple_spans`]);
//!   - the call's checks and marks ([`SeqMedia::begin`]): every span whole inside the call,
//!     ascending, apart, of the image token alone and as long as its rows; every image token
//!     inside a span; and a keepable point at each image's first position and at the end of its
//!     block, so a later request that shares the image resumes past it and one with another
//!     image there resumes at its start;
//!   - the cut rule ([`SeqMedia::kept`], [`SeqMedia::around`]): a keep never ends strictly
//!     inside an image, and a call never starts inside one.
//!
//! No branch per model: the family gives its image token, the id that closes an image's block,
//! its rotation table and sections (or none), and calls these from its prompt call, its passes,
//! its cut and its reset.

use std::ops::Range;
use std::sync::Arc;

use bloomery_device::{Buffer, Device, DeviceError, Elems, Window};
use runtime::seqstate::{Kept, Why};
use sha2::{Digest, Sha256};
use vision::Patches;
use vision::mrope::{RowRewrite, SectionOrder, SeqRows};

use crate::buffer::MetalBuffer;
use crate::device::MetalDevice;
use crate::vision::{ImageEncoder, TowerError};

/// An image's identity: the sha256 of its token plan (the merged grid, the pixel size it was
/// stretched to, the patch grid and the values a patch) and of its patch values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RowKey(pub [u8; 32]);

impl RowKey {
    /// The key of `patches`.
    #[must_use]
    pub fn of(patches: &Patches) -> RowKey {
        let mut h = Sha256::new();
        let p = &patches.plan;
        for v in [
            p.n_llm_h,
            p.n_llm_w,
            p.best_h,
            p.best_w,
            patches.n_vit_h,
            patches.n_vit_w,
            patches.patch_len,
        ] {
            h.update((v as u64).to_le_bytes());
        }
        let mut bytes = [0u8; 8192];
        for chunk in patches.bf16.chunks(bytes.len() / 2) {
            for (dst, v) in bytes.as_chunks_mut::<2>().0.iter_mut().zip(chunk) {
                *dst = v.to_le_bytes();
            }
            h.update(&bytes[..chunk.len() * 2]);
        }
        RowKey(h.finalize().into())
    }

    /// The key's first eight hex digits, for a line.
    #[must_use]
    pub fn short(&self) -> String {
        self.0[..4].iter().map(|b| format!("{b:02x}")).collect()
    }
}

/// One image's rows on the device: `nx · ny` rows of `width` f32 values, `nx` to a line.
pub struct ImageRows {
    key: RowKey,
    nx: usize,
    ny: usize,
    width: usize,
    rows: MetalBuffer<f32>,
}

impl ImageRows {
    /// The rows of an image of `nx · ny` tokens from the host values `values`, uploaded on
    /// `device`. A count that is not `nx · ny · width` is refused by name.
    pub fn upload(
        device: &MetalDevice,
        key: RowKey,
        (nx, ny): (usize, usize),
        width: usize,
        values: &[f32],
    ) -> Result<ImageRows, String> {
        if nx == 0 || ny == 0 || width == 0 || values.len() != nx * ny * width {
            return Err(format!(
                "image rows: {} values for a {nx}x{ny} grid of rows of {width}",
                values.len()
            ));
        }
        let rows = device
            .upload(device.stream(), values)
            .map_err(|e| format!("image rows: {e}"))?;
        Ok(ImageRows {
            key,
            nx,
            ny,
            width,
            rows,
        })
    }

    #[must_use]
    pub fn key(&self) -> RowKey {
        self.key
    }

    /// The merged-token grid: tokens to a line, lines.
    #[must_use]
    pub fn grid(&self) -> (usize, usize) {
        (self.nx, self.ny)
    }

    /// The rows: the positions the image's span takes.
    #[must_use]
    pub fn tokens(&self) -> usize {
        self.nx * self.ny
    }

    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    /// The host's view of the rows, for a gate.
    pub fn read(&self) -> Result<Vec<f32>, DeviceError> {
        let mut out = vec![0f32; self.rows.len().get()];
        self.rows.pages().read_at(Elems(0), &mut out)?;
        Ok(out)
    }

    /// Rows `from..from + n` as a device window.
    fn window(&self, from: usize, n: usize) -> Result<Window<'_, f32, MetalDevice>, DeviceError> {
        self.rows
            .window(Elems(from * self.width), Elems(n * self.width))
    }
}

/// The images a [`Tower`] keeps encoded.
pub const KEPT_IMAGES: usize = 8;

/// What a [`Tower`] did since it opened: encodes, and images served from the kept rows.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TowerCounts {
    pub encodes: u64,
    pub kept_hits: u64,
    /// Wall milliseconds of every encode, summed.
    pub encode_ms: f64,
}

/// The encoder of one projector file on its device (either tower, [`ImageEncoder`]), and the
/// rows of the last [`KEPT_IMAGES`] images it encoded, by key.
pub struct Tower {
    device: MetalDevice,
    encoder: ImageEncoder,
    kept: Vec<Arc<ImageRows>>,
    counts: TowerCounts,
}

impl Tower {
    /// The tower of `encoder` (a Qwen3-VL or an Inkling 2 encoder), loaded on `device`.
    #[must_use]
    pub fn new(device: MetalDevice, encoder: impl Into<ImageEncoder>) -> Tower {
        Tower {
            device,
            encoder: encoder.into(),
            kept: Vec::new(),
            counts: TowerCounts::default(),
        }
    }

    #[must_use]
    pub fn encoder(&self) -> &ImageEncoder {
        &self.encoder
    }

    #[must_use]
    pub fn device(&self) -> &MetalDevice {
        &self.device
    }

    #[must_use]
    pub fn counts(&self) -> TowerCounts {
        self.counts
    }

    /// The rows of `patches`: the kept rows of its key, else an encode, kept. The rows that
    /// went last are the ones used longest ago.
    pub fn rows(&mut self, patches: &Patches) -> Result<Arc<ImageRows>, TowerError> {
        let key = RowKey::of(patches);
        if let Some(i) = self.kept.iter().position(|r| r.key == key) {
            let rows = self.kept.remove(i);
            self.kept.push(Arc::clone(&rows));
            self.counts.kept_hits += 1;
            return Ok(rows);
        }
        let t0 = std::time::Instant::now();
        let encoded = self.encoder.encode(&self.device, patches)?;
        let grid = (patches.plan.n_llm_w, patches.plan.n_llm_h);
        let rows = ImageRows::upload(&self.device, key, grid, encoded.out_dim(), encoded.rows())
            .map_err(|e| TowerError::shape("image rows", e))?;
        self.counts.encodes += 1;
        self.counts.encode_ms += t0.elapsed().as_secs_f64() * 1e3;
        let rows = Arc::new(rows);
        if self.kept.len() == KEPT_IMAGES {
            self.kept.remove(0);
        }
        self.kept.push(Arc::clone(&rows));
        Ok(rows)
    }
}

/// One image a prompt call carries: its span's first index in the call's ids, and its rows.
#[derive(Clone)]
pub struct ImageCall {
    pub at: usize,
    pub rows: Arc<ImageRows>,
}

/// One copy of a pass's window: `count` image rows from `src` over the window's rows from
/// `row` on.
pub struct Splice<'a> {
    pub row: usize,
    pub count: usize,
    pub src: Window<'a, f32, MetalDevice>,
}

/// An image the sequence holds: its first position and its length. Which image sits there is
/// the server's ledger to say (`serve::media::Held`, by the file's bytes); the session keeps
/// the spans its rotation rows and its cut rule need.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeldImage {
    pub at: u32,
    pub len: u32,
}

impl HeldImage {
    /// The position past its last.
    #[must_use]
    pub fn end(&self) -> u32 {
        self.at + self.len
    }
}

/// What [`SeqMedia::begin`] gives the family's prompt call: the points it keeps beside the
/// caller's, and the rotation rows the call's images rewrite.
pub struct Begun {
    pub marks: Vec<u32>,
    pub rewrite: Option<RowRewrite>,
}

/// What one sequence holds of its images: the rotation table's host side (none on a family whose
/// image rows take the next positions), the spans, and the rows of the call in flight.
pub struct SeqMedia {
    rows: Option<SeqRows>,
    image_token: u32,
    close: Option<u32>,
    width: usize,
    held: Vec<HeldImage>,
    feeding: Vec<(u32, Arc<ImageRows>)>,
}

/// One image's rows inside a run's window ([`SeqMedia::splices`], [`SeqMedia::host_rows`]):
/// `count` rows over the window's rows from `row` on, `image`'s rows from `src_row` on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Run {
    image: HeldImage,
    row: usize,
    count: usize,
    src_row: usize,
}

/// The runs of a window of `m` rows from `pos0` over the images `held`: one per image the window
/// meets, its rows inside the window only, wherever the window's edges fall.
fn runs_of(held: &[HeldImage], pos0: u32, m: usize) -> Vec<Run> {
    let end = u64::from(pos0) + m as u64;
    held.iter()
        .filter_map(|s| {
            let (a, e) = (u64::from(s.at), u64::from(s.end()));
            let first = a.max(u64::from(pos0));
            let last = e.min(end);
            (first < last).then(|| Run {
                image: *s,
                row: (first - u64::from(pos0)) as usize,
                count: (last - first) as usize,
                src_row: (first - a) as usize,
            })
        })
        .collect()
}

/// One image's rows of a run as host values ([`SeqMedia::host_rows`]): `values` holds the rows
/// that go over the window's rows `row..row + values.len() / width`.
pub struct HostRows {
    pub row: usize,
    pub values: Vec<f32>,
}

impl SeqMedia {
    /// A sequence of `ctx` rows over the plain rotation table `base` (`ctx` rows), rotated over
    /// `sections` in `order`, whose images' spans carry `image_token` and whose image blocks end
    /// with `close` (the id after a span, kept past when the call holds it); rows `width`
    /// values wide.
    pub fn new(
        base: Arc<[f32]>,
        sections: [u32; 4],
        order: SectionOrder,
        ctx: usize,
        image_token: u32,
        close: Option<u32>,
        width: usize,
    ) -> Result<SeqMedia, String> {
        let rows = SeqRows::with_order(base, sections, order, ctx)
            .map_err(|e| format!("the rotation table: {e}"))?;
        Ok(SeqMedia {
            rows: Some(rows),
            image_token,
            close,
            width,
            held: Vec::new(),
            feeding: Vec::new(),
        })
    }

    /// A sequence whose image rows take its next positions, one a row, as its text does: no
    /// rotation table, so no call, cut or reset rewrites a row ([`Begun::rewrite`] and the cut's
    /// and the reset's answers are none). The spans, their checks and marks, the cut rule and
    /// the rows of the call in flight are [`SeqMedia::new`]'s.
    #[must_use]
    pub fn plain(image_token: u32, close: Option<u32>, width: usize) -> SeqMedia {
        SeqMedia {
            rows: None,
            image_token,
            close,
            width,
            held: Vec::new(),
            feeding: Vec::new(),
        }
    }

    /// The images the sequence holds, ascending.
    #[must_use]
    pub fn held(&self) -> &[HeldImage] {
        &self.held
    }

    /// The image `pos` lies strictly inside: one that starts before it and ends after it.
    #[must_use]
    pub fn around(&self, pos: u32) -> Option<Range<u32>> {
        self.held
            .iter()
            .find(|s| s.at < pos && pos < s.end())
            .map(|s| s.at..s.end())
    }

    /// Refuse a call that starts at `pos` inside an image the sequence holds: the rotation rows
    /// and the PLE hash there are the image's.
    pub fn refuse_inside(&self, what: &str, pos: u32) -> Result<(), String> {
        match self.around(pos) {
            None => Ok(()),
            Some(r) => Err(format!(
                "{what} at position {pos} inside the image at positions {}..{}: cut back to {} \
                 or reset first",
                r.start, r.end, r.start
            )),
        }
    }

    /// What a cut to at most `n` positions keeps when the family's own rule keeps `ask(m)` of
    /// any `m`: a grant strictly inside an image is asked again at the image's first position,
    /// until it stands outside every image. The answer names `n` as asked. A keep the image
    /// rule moved that restores a checkpoint says [`Why::Rule`] (the body's rule keeps it, not
    /// the checkpoint nearest `n`); a miss, an empty model or an overrun keeps its own reason.
    pub fn kept(&self, n: u32, ask: impl Fn(u32) -> Kept) -> Kept {
        let mut k = ask(n);
        let mut moved = false;
        while let Some(r) = self.around(k.at) {
            k = ask(r.start);
            moved = true;
        }
        let why = match k.why {
            Why::Checkpoint { .. } if moved => Why::Rule,
            why => why,
        };
        Kept { asked: n, why, ..k }
    }

    /// Check a prompt call of `ids` from `from` carrying `images`, take its images and give its
    /// points and rotation rows. Refused by name, the sequence unchanged: a call that starts
    /// inside an image, an image out of order, overlapping, past the call, of another width or
    /// length, a span position that is not the image token, an image token outside every span.
    /// The call's own checks (its ids, its room in the cache, its marks) are the family's, run
    /// before this one ([`crate::session::prompt::check_call`]): a refusal there must leave the
    /// spans and the rotation rows as they were.
    pub fn begin(&mut self, from: u32, ids: &[u32], images: &[ImageCall]) -> Result<Begun, String> {
        self.refuse_inside("an image call", from)?;
        if !self.feeding.is_empty() {
            return Err("an image call while another one is in flight".to_owned());
        }
        let mut floor = 0usize;
        let mut spans = Vec::with_capacity(images.len());
        let mut marks = Vec::with_capacity(2 * images.len());
        let to = u64::from(from) + ids.len() as u64;
        for (i, im) in images.iter().enumerate() {
            let len = im.rows.tokens();
            let end = im.at + len;
            if im.rows.width() != self.width {
                return Err(format!(
                    "image {i}: rows of {} values for a model {} wide",
                    im.rows.width(),
                    self.width
                ));
            }
            if im.at < floor || end > ids.len() {
                return Err(format!(
                    "image {i} at {}..{end} of a call of {} ids: images go ascending, apart, \
                     whole inside the call",
                    im.at,
                    ids.len()
                ));
            }
            if let Some(j) = ids[im.at..end].iter().position(|&t| t != self.image_token) {
                return Err(format!(
                    "image {i}: id {} at call index {} inside its span is not the image token {}",
                    ids[im.at + j],
                    im.at + j,
                    self.image_token
                ));
            }
            floor = end;
            let at = from + im.at as u32;
            spans.push((at as usize, im.rows.grid().0, im.rows.grid().1));
            if at > from {
                marks.push(at);
            }
            let close = self.close.is_some_and(|c| ids.get(end) == Some(&c));
            let block_end = at + len as u32 + u32::from(close);
            if u64::from(block_end) <= to {
                marks.push(block_end);
            }
        }
        let mut inside = images.iter().map(|im| im.at..im.at + im.rows.tokens());
        let mut span = inside.next();
        for (i, &t) in ids.iter().enumerate() {
            while span.as_ref().is_some_and(|s| s.end <= i) {
                span = inside.next();
            }
            if t == self.image_token && !span.as_ref().is_some_and(|s| s.contains(&i)) {
                return Err(format!(
                    "the image token {t} at call index {i} lies in no image's span"
                ));
            }
        }
        let rewrite = match self.rows.as_mut() {
            None => None,
            Some(rows) => rows
                .push_spans(&spans)
                .map_err(|e| format!("the images' rotation rows: {e}"))?,
        };
        for im in images {
            let at = from + im.at as u32;
            self.held.push(HeldImage {
                at,
                len: im.rows.tokens() as u32,
            });
            self.feeding.push((at, Arc::clone(&im.rows)));
        }
        marks.dedup();
        Ok(Begun { marks, rewrite })
    }

    /// The call in flight ended (fed or failed): its rows are let go. The spans stay; those of a
    /// call that failed are the family's to cut back ([`SeqMedia::cut`] at the call's start).
    pub fn end(&mut self) {
        self.feeding.clear();
    }

    /// The copies of a pass or step of `m` rows from `pos0`: one per image of the call in
    /// flight that the window meets. A window that meets an image whose rows no call in flight
    /// carries is refused by name.
    pub fn splices(&self, pos0: u32, m: usize) -> Result<Vec<Splice<'_>>, String> {
        let mut out = Vec::new();
        for (r, rows) in self.fed_runs(pos0, m)? {
            let src = rows
                .window(r.src_row, r.count)
                .map_err(|e| format!("image rows {}..{}: {e}", r.src_row, r.src_row + r.count))?;
            out.push(Splice {
                row: r.row,
                count: r.count,
                src,
            });
        }
        Ok(out)
    }

    /// [`SeqMedia::splices`] as host values, for a family that embeds its ids on the host and
    /// puts each image row over its position's embedded row there: one [`HostRows`] per image
    /// the window meets, read from the rows' pages (written by the host when they were made, so
    /// no device work is in flight on them). Refused by name as `splices` is.
    pub fn host_rows(&self, pos0: u32, m: usize) -> Result<Vec<HostRows>, String> {
        let mut out = Vec::new();
        for (r, rows) in self.fed_runs(pos0, m)? {
            let mut values = vec![0f32; r.count * self.width];
            rows.rows
                .pages()
                .read_at(Elems(r.src_row * self.width), &mut values)
                .map_err(|e| format!("image rows {}..{}: {e}", r.src_row, r.src_row + r.count))?;
            out.push(HostRows { row: r.row, values });
        }
        Ok(out)
    }

    /// The runs of a window of `m` rows from `pos0`, each with the rows of the call in flight
    /// that carries its image; a run of an image no call in flight carries is refused by name.
    fn fed_runs(&self, pos0: u32, m: usize) -> Result<Vec<(Run, &ImageRows)>, String> {
        runs_of(&self.held, pos0, m)
            .into_iter()
            .map(|r| match self.feeding.iter().find(|(at, _)| *at == r.image.at) {
                Some((_, rows)) => Ok((r, rows.as_ref())),
                None => Err(format!(
                    "positions {pos0}..{} meet the image at {}..{} whose rows no call in flight \
                     carries",
                    u64::from(pos0) + m as u64,
                    r.image.at,
                    r.image.end()
                )),
            })
            .collect()
    }

    /// The image rows of a pass or step of `m` rows from `pos0`, as row ranges of the window:
    /// where the PLE hash takes the image token.
    #[must_use]
    pub fn ple_spans(&self, pos0: u32, m: usize) -> Vec<Range<usize>> {
        let end = u64::from(pos0) + m as u64;
        self.held
            .iter()
            .filter(|s| u64::from(s.end()) > u64::from(pos0) && u64::from(s.at) < end)
            .map(|s| {
                let a = u64::from(s.at).max(u64::from(pos0)) - u64::from(pos0);
                let e = u64::from(s.end()).min(end) - u64::from(pos0);
                a as usize..e as usize
            })
            .collect()
    }

    /// Keep the first `n` positions: refused by name strictly inside an image; the images from
    /// `n` on go and their rotation rows are written back.
    pub fn cut(&mut self, n: u32) -> Result<Option<RowRewrite>, String> {
        self.refuse_inside("a cut", n)?;
        let rewrite = match self.rows.as_mut() {
            None => None,
            Some(rows) => rows
                .cut(n as usize)
                .map_err(|e| format!("the rotation rows' cut at {n}: {e}"))?,
        };
        self.held.retain(|s| s.at < n);
        self.feeding.clear();
        Ok(rewrite)
    }

    /// No image: every rotation row back to the plain table's. The rows before the first image
    /// are the plain ones already, so the write starts at it ([`SeqRows::cut`]).
    pub fn reset(&mut self) -> Result<Option<RowRewrite>, String> {
        let from = self.held.first().map_or(0, |h| h.at as usize);
        let rewrite = match self.rows.as_mut() {
            None => None,
            Some(rows) => rows
                .cut(from)
                .map_err(|e| format!("the rotation rows' reset: {e}"))?,
        };
        self.held.clear();
        self.feeding.clear();
        Ok(rewrite)
    }
}

/// A target whose first prompt call carries images: the adapter a caller that runs the common
/// generation loop ([`crate::session::generate::greedy`]) puts around a family's session, so the
/// loop's prompt call is the family's image call and every later call is the session's own.
pub struct Staged<'a, S> {
    s: &'a mut S,
    images: Option<Vec<ImageCall>>,
}

/// A family session that takes images in a prompt call.
pub trait PromptMedia: runtime::Target {
    /// [`runtime::Target::prompt_marked`] whose ids carry `images`; the pick after the last.
    fn prompt_media(
        &mut self,
        ids: &[u32],
        marks: &[u32],
        images: &[ImageCall],
    ) -> Result<u32, Self::Error>;

    /// The logits row after the last call, when one is read.
    fn logits(&mut self) -> Result<&[f32], Self::Error>;
}

impl<'a, S: PromptMedia> Staged<'a, S> {
    /// `s` with `images` for its next prompt call.
    pub fn new(s: &'a mut S, images: Vec<ImageCall>) -> Staged<'a, S> {
        Staged {
            s,
            images: Some(images),
        }
    }
}

impl<S: PromptMedia> runtime::Target for Staged<'_, S> {
    type Error = S::Error;

    fn pos(&self) -> u32 {
        self.s.pos()
    }

    fn ctx(&self) -> u32 {
        self.s.ctx()
    }

    fn prompt(&mut self, ids: &[u32], want: runtime::Want) -> Result<runtime::Out<'_>, S::Error> {
        self.prompt_marked(ids, &[], want)
    }

    fn prompt_marked(
        &mut self,
        ids: &[u32],
        marks: &[u32],
        want: runtime::Want,
    ) -> Result<runtime::Out<'_>, S::Error> {
        let Some(images) = self.images.take() else {
            return self.s.prompt_marked(ids, marks, want);
        };
        let pick = self.s.prompt_media(ids, marks, &images)?;
        match want {
            runtime::Want::Argmax => Ok(runtime::Out::Argmax(pick)),
            runtime::Want::Logits => Ok(runtime::Out::Logits {
                argmax: pick,
                row: self.s.logits()?,
            }),
        }
    }

    fn step(&mut self, id: u32, want: runtime::Want) -> Result<runtime::Out<'_>, S::Error> {
        self.s.step(id, want)
    }

    fn keepable(&self, n: u32) -> u32 {
        self.s.keepable(n)
    }

    fn kept(&self, n: u32) -> Kept {
        self.s.kept(n)
    }

    fn cut(&mut self, n: u32) -> Result<(), S::Error> {
        self.s.cut(n)
    }

    fn reset(&mut self) -> Result<(), S::Error> {
        self.s.reset()
    }
}

/// A session's image input as the server holds it ([`serve::MediaTarget`]): the tower, and the
/// model's image input the server renders placeholders by. A call's images are the tower's rows
/// (kept rows where the key was encoded before), handed to the session's image call; one line a
/// call says, per image, its grid, its key and whether it was encoded or kept.
pub struct TowerMedia {
    tower: Tower,
    model: serve::media::SharedMediaModel,
}

impl TowerMedia {
    #[must_use]
    pub fn new(tower: Tower, model: serve::media::SharedMediaModel) -> TowerMedia {
        TowerMedia { tower, model }
    }
}

impl<S> serve::MediaTarget<S> for TowerMedia
where
    S: PromptMedia,
    S::Error: std::fmt::Display,
{
    fn model(&self) -> serve::media::SharedMediaModel {
        Arc::clone(&self.model)
    }

    fn prompt(
        &mut self,
        t: &mut S,
        ids: &[u32],
        marks: &[u32],
        media: &[serve::media::MediaFeed],
    ) -> Result<(), String> {
        let mut calls = Vec::with_capacity(media.len());
        let mut said = Vec::with_capacity(media.len());
        for (i, f) in media.iter().enumerate() {
            let patches = f.prepared.grid().map_err(|e| format!("image {i}: {e}"))?;
            let before = self.tower.counts();
            let rows = self
                .tower
                .rows(patches)
                .map_err(|e| format!("image {i}: the tower: {e}"))?;
            if rows.tokens() != f.prepared.span_len {
                return Err(format!(
                    "image {i}: {} rows for a span of {}",
                    rows.tokens(),
                    f.prepared.span_len
                ));
            }
            let after = self.tower.counts();
            let how = if after.encodes > before.encodes {
                format!("encoded in {:.1} ms", after.encode_ms - before.encode_ms)
            } else {
                "kept".to_owned()
            };
            let (nx, ny) = rows.grid();
            said.push(format!("{nx}x{ny} key {} {how}", rows.key().short()));
            calls.push(ImageCall { at: f.at, rows });
        }
        let c = self.tower.counts();
        eprintln!(
            "metal media: {} (tower: {} encodes, {} kept)",
            said.join("; "),
            c.encodes,
            c.kept_hits
        );
        t.prompt_media(ids, marks, &calls)
            .map(|_| ())
            .map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A plain table whose row `q` value `k` says where it came from.
    fn base(ctx: usize, rot: usize) -> Arc<[f32]> {
        (0..ctx * rot)
            .map(|i| (1000 * (i / rot) + i % rot) as f32)
            .collect::<Vec<_>>()
            .into()
    }

    const SECTIONS: [u32; 4] = [2, 1, 1, 0];
    const ORDER: SectionOrder = SectionOrder::Tyxz;

    /// The rotation table the sequence holds, rebuilt on the host: the unit tests' instrument (a
    /// gate reads the device's table, `Session::rope_rows`).
    fn table(s: &SeqMedia) -> Vec<f32> {
        let rows = s.rows.as_ref().expect("a sequence with a rotation table");
        let rot = rows.rot();
        let mut out = vec![0f32; rows.ctx() * rot];
        rows.seq()
            .rows_into(rows.base(), rot, SECTIONS, ORDER, 0..rows.ctx(), &mut out)
            .expect("rows");
        out
    }

    /// The sequence's own rotation table, for a test that pushes spans by hand.
    fn rot(s: &mut SeqMedia) -> &mut SeqRows {
        s.rows.as_mut().expect("a sequence with a rotation table")
    }

    fn seq(ctx: usize) -> SeqMedia {
        SeqMedia::new(base(ctx, 8), SECTIONS, ORDER, ctx, 9, Some(7), 4).expect("seq")
    }

    fn held(s: &mut SeqMedia, at: u32, len: u32) {
        s.held.push(HeldImage { at, len });
    }

    /// Every row of an image meets exactly one window's ple span, at the row the window gives
    /// it, wherever the window's edges fall.
    #[test]
    fn ple_spans_cover_every_image_row_once_whatever_the_windows() {
        let mut s = seq(512);
        held(&mut s, 37, 150);
        held(&mut s, 200, 9);
        for width in [1usize, 7, 8, 64] {
            for start in 0..width as u32 {
                let mut seen = vec![0u8; 512];
                let mut pos = start;
                while pos < 400 {
                    for r in s.ple_spans(pos, width) {
                        for i in r {
                            seen[pos as usize + i] += 1;
                        }
                    }
                    pos += width as u32;
                }
                for (p, &n) in seen.iter().enumerate().skip(start as usize).take(400) {
                    let inside = (37..187).contains(&p) || (200..209).contains(&p);
                    assert_eq!(n, u8::from(inside), "position {p}, width {width}");
                }
            }
        }
    }

    /// A grant inside an image is asked again at its start; one at an edge stands.
    #[test]
    fn a_keep_never_ends_inside_an_image() {
        let mut s = seq(512);
        held(&mut s, 37, 150);
        let ask = |n: u32| Kept::rule(n, 300, n);
        assert_eq!(s.kept(100, ask).at, 37);
        assert_eq!(s.kept(187, ask).at, 187);
        assert_eq!(s.kept(37, ask).at, 37);
        assert_eq!(s.kept(20, ask).at, 20);
        let every_64 = |n: u32| Kept::rule(n, 300, n / 64 * 64);
        assert_eq!(
            s.kept(150, every_64).at,
            0,
            "128 is inside: asked at 37, kept 0"
        );
        assert!(s.refuse_inside("a cut", 38).is_err());
        assert!(s.refuse_inside("a cut", 37).is_ok());
        assert!(s.refuse_inside("a cut", 187).is_ok());
    }

    /// A cut inside an image is refused and moves nothing; one at its start drops it and writes
    /// the plain rows back; a reset does the same for every image.
    #[test]
    fn cut_and_reset_drop_images_and_write_rows_back() {
        let mut s = seq(64);
        let plain = table(&s);
        rot(&mut s)
            .push_spans(&[(4, 3, 2), (20, 2, 2)])
            .expect("push");
        held(&mut s, 4, 6);
        held(&mut s, 20, 4);
        let shifted = table(&s);
        assert_ne!(shifted, plain);
        assert!(s.cut(5).is_err());
        assert_eq!(s.held().len(), 2, "a refused cut keeps both");
        let w = s.cut(20).expect("cut").expect("a rewrite");
        assert_eq!(w.from, 20);
        assert_eq!(s.held().len(), 1);
        assert!(s.cut(10).expect("cut at the first's end").is_none());
        let w = s.reset().expect("reset").expect("a rewrite");
        assert_eq!(
            w.from, 4,
            "a reset writes the rows back from the first image's start, not from row 0"
        );
        assert_eq!(table(&s), plain);
        assert!(s.held().is_empty());
        assert!(s.reset().expect("reset").is_none(), "no image, no rewrite");
    }

    /// A call that began and was not fed is taken back by a cut to where it began: its images go,
    /// the rows are the table's from before it, and an image held before it stays.
    #[test]
    fn a_cut_to_where_a_call_began_takes_its_images_back() {
        let mut s = seq(64);
        let plain = table(&s);
        rot(&mut s).push_spans(&[(4, 3, 2)]).expect("push");
        held(&mut s, 4, 6);
        let before = table(&s);
        assert_ne!(before, plain);
        rot(&mut s)
            .push_spans(&[(20, 2, 2), (30, 2, 3)])
            .expect("push");
        held(&mut s, 20, 4);
        held(&mut s, 30, 6);
        assert_ne!(table(&s), before);
        let w = s.cut(12).expect("cut").expect("a rewrite");
        assert_eq!(w.from, 12);
        assert_eq!(s.held(), [HeldImage { at: 4, len: 6 }]);
        assert_eq!(
            table(&s),
            before,
            "the rows are what they were before the call"
        );
        assert!(
            s.cut(12).expect("cut again").is_none(),
            "a clean state has nothing to take"
        );
    }

    /// A keep the image rule moved that restores a checkpoint says the body's rule; any other
    /// reason stands.
    #[test]
    fn a_keep_the_image_rule_moved_says_the_rule() {
        let mut s = seq(512);
        held(&mut s, 37, 150);
        let point = |n: u32| Kept {
            asked: n,
            held: 300,
            at: n / 64 * 64,
            why: Why::Checkpoint { lost: None },
        };
        let moved = s.kept(100, point);
        assert_eq!((moved.asked, moved.at, moved.why), (100, 0, Why::Rule));
        let stood = s.kept(200, point);
        assert_eq!(
            (stood.asked, stood.at, stood.why),
            (200, 192, Why::Checkpoint { lost: None }),
            "outside every image: the checkpoint's reason"
        );
        let miss = |n: u32| Kept {
            asked: n,
            held: 300,
            at: 0,
            why: Why::Missed { lost: None },
        };
        assert_eq!(s.kept(100, miss).why, Why::Missed { lost: None });
    }

    /// Every row of an image meets exactly one window's run, at the window's row of its position
    /// and the image's row of it, wherever the windows' edges fall: what a pass or a step copies
    /// or writes over its embedded rows. Mutant: a run whose source row ignores the window's
    /// start inside the image (`src_row` 0).
    #[test]
    fn runs_put_every_image_row_at_its_own_position_once() {
        let held = [
            HeldImage { at: 37, len: 150 },
            HeldImage { at: 200, len: 9 },
        ];
        for width in [1usize, 7, 8, 64, 512] {
            for start in 0..width.min(64) as u32 {
                let mut seen = vec![0u8; 512];
                let mut pos = start;
                while pos < 400 {
                    for r in runs_of(&held, pos, width) {
                        assert!(r.row + r.count <= width, "a run inside its window");
                        for i in 0..r.count {
                            let p = pos as usize + r.row + i;
                            assert_eq!(
                                r.src_row + i,
                                p - r.image.at as usize,
                                "position {p}, width {width}: the image's own row"
                            );
                            seen[p] += 1;
                        }
                    }
                    pos += width as u32;
                }
                for (p, &n) in seen.iter().enumerate().skip(start as usize).take(400) {
                    let inside = (37..187).contains(&p) || (200..209).contains(&p);
                    assert_eq!(n, u8::from(inside), "position {p}, width {width}");
                }
            }
        }
    }

    /// A sequence with no rotation table keeps the spans and the cut rule of one with a table and
    /// rewrites no row: a cut inside an image is refused and moves nothing, a cut at an image's
    /// start drops it with no rewrite, a reset drops every image with none, and a keep inside
    /// an image is asked again at its start. Mutant: `plain` holding the table of `new`'s
    /// arguments would need one, which it is not given.
    #[test]
    fn a_plain_sequence_cuts_and_resets_with_no_rewrite() {
        let mut s = SeqMedia::plain(9, Some(7), 4);
        assert!(s.rows.is_none());
        held(&mut s, 4, 6);
        held(&mut s, 20, 4);
        assert!(s.cut(5).is_err(), "a cut inside the first image");
        assert_eq!(s.held().len(), 2, "a refused cut keeps both");
        assert_eq!(
            s.cut(20),
            Ok(None),
            "the second image goes, no row rewritten"
        );
        assert_eq!(s.held(), [HeldImage { at: 4, len: 6 }]);
        let ask = |n: u32| Kept::rule(n, 300, n);
        assert_eq!(s.kept(7, ask).at, 4, "a keep inside an image: its start");
        assert_eq!(s.kept(10, ask).at, 10, "at its end: as asked");
        assert_eq!(s.reset(), Ok(None));
        assert!(s.held().is_empty());
    }
}
