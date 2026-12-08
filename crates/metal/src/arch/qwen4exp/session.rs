//! Qwen4 (`qwen4exp`) Metal session: owns the device, pipelines, residency set,
//! arena, KV/recurrent checkpoints, and generation state.

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;
use std::sync::Arc;

use bloomery_device::fault::{Fault, FaultWord};
use bloomery_device::{Buffer, DeviceError, Elems, Stream};
use engram::hash::History;
use gguf::Split;
use model_hf::ModelFile;
use objc2_metal::MTLDevice;
use runtime::prompt::PrefillMode;
use runtime::seqstate::Kept;

use super::arena::{Arena, MixerBufs, VerifyBufs};
use super::check::{Checked, PASS_ROWS, Refusal, VERIFY_ROWS, WHAT, check};
use super::mtp::MtpState;
use super::ops::{self, RunKind, RunMedia};
use super::plan::File;
use crate::agent::fit::{Judged, room_at_open};
use crate::checkpoint::{self, Checkpoints, Dst, Src};
use crate::device::MetalDevice;
use crate::handle::Handle;
use crate::instance::{Instance, QWEN4_35B_A3B};
use crate::kernels::Kernels;
use crate::library::Library;
use crate::residency::Alloc;
use crate::session::clock::Stepped;
use crate::session::media::{Begun, ImageCall, SeqMedia};
use crate::session::pass::{PassOut, Passed};
use crate::session::prompt::{check_call, prompt_call};
use crate::session::room::{Bytes, Tally};
use crate::stream::MetalStream;

/// Spacing between inner checkpoints during a long prompt prefill.
pub const CHECKPOINT_EVERY: u32 = 4096;

#[derive(Debug)]
pub enum SessionError {
    Refused(Refusal),
    Device(DeviceError),
    Shape { what: &'static str, detail: String },
    Fault(Fault),
    Poisoned(Fault),
}

impl fmt::Display for SessionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Refused(r) => write!(f, "{r}"),
            Self::Device(e) => write!(f, "{WHAT}: {e}"),
            Self::Shape { what, detail } => write!(f, "{what}: {detail}"),
            Self::Fault(fault) => write!(
                f,
                "{WHAT}: the step raised the fault word: {fault}; the session is poisoned until reset"
            ),
            Self::Poisoned(fault) => write!(
                f,
                "{WHAT}: a step refused: the session is poisoned by {fault}; reset it first"
            ),
        }
    }
}

impl std::error::Error for SessionError {}

impl From<DeviceError> for SessionError {
    fn from(e: DeviceError) -> Self {
        Self::Device(e)
    }
}

impl From<runtime::mtp::Refused> for SessionError {
    fn from(e: runtime::mtp::Refused) -> Self {
        refuse(e.0)
    }
}

impl From<runtime::WidthError> for SessionError {
    fn from(e: runtime::WidthError) -> Self {
        refuse(e.to_string())
    }
}

/// Which target hidden-row buffer an MTP walk reads from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MtpArena {
    /// The one combined 4-stream row left by a settled single-token step (`arena.step_res`).
    Step,
    /// The combined 4-stream rows left by a prompt pass or verify (`arena.rows_res`).
    Rows,
}

/// Which target hidden row a prompt checkpoint captures alongside its recurrent state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HiddenRowRef {
    Step,
    Rows(usize),
}

pub(super) struct PendingVerify {
    from: u32,
    m: usize,
    tokens: [u32; VERIFY_ROWS],
    ple_hist_before: History,
}

pub(super) fn refuse(detail: impl Into<String>) -> SessionError {
    SessionError::Shape {
        what: WHAT,
        detail: detail.into(),
    }
}

fn checkpoint_error(e: checkpoint::Error) -> SessionError {
    match e {
        checkpoint::Error::Device(e) => SessionError::Device(e),
        other => refuse(other.to_string()),
    }
}

pub struct Session {
    // Declared first so `MetalStream::drop` drains the queue before `kernels`, `arena`,
    // `verify` and `mtp` drop (required for unretained command buffer references).
    pub(super) stream: MetalStream,
    pub(super) device: Handle<dyn MTLDevice>,
    pub(super) checked: Checked,
    pub(super) kernels: Kernels,
    pub(super) arena: Arena,
    pub(super) verify: Option<VerifyBufs>,
    pub(super) mtp: Option<MtpState>,
    pub(super) pending: Option<PendingVerify>,
    pipelines: u64,
    pub(super) pos: u32,
    pub(super) poisoned: Option<Fault>,
    pub(super) headless: bool,
    prefill: PrefillMode,
    checkpoints: Checkpoints,
    ple_histories: BTreeMap<u32, History>,
    pub(super) checkpoint_hiddens: BTreeMap<u32, Vec<f32>>,
    /// The images the sequence holds, on a session made to take them
    /// ([`Session::enable_media`]); `None` on a text session, whose every call is the text path.
    pub(super) media: Option<SeqMedia>,
}

impl Session {
    /// Compiled Metal instance matching `file` at `ctx`.
    pub fn instance_of(file: &ModelFile, ctx: usize) -> Result<&'static Instance, SessionError> {
        check(file.header(), ctx)
            .checked_or_first()
            .map_err(SessionError::Refused)?;
        Ok(&QWEN4_35B_A3B)
    }

    /// Open a Qwen4 Metal session on `device` with `library` (`QWEN4_35B_A3B`)
    /// from a GGUF file at `path`.
    pub fn open(
        device: &MetalDevice,
        library: &Library,
        path: &Path,
        ctx: usize,
        judged: Option<&Judged>,
    ) -> Result<Self, SessionError> {
        let split = Arc::new(
            Split::open(path).map_err(|e| refuse(format!("open {}: {e}", path.display())))?,
        );
        let checked = check(&split, ctx)
            .checked_or_first()
            .map_err(SessionError::Refused)?;
        room_at_open(judged, &File(&split), &checked, CHECKPOINT_EVERY, || {
            crate::plan::device_room()
                .map(|d| d.free)
                .map_err(|e| Refusal(format!("the device's free bytes could not be read: {e}")))
        })
        .map_err(SessionError::Refused)?;

        let built_from = device.allocated_bytes()?;
        let kernels = Kernels::from_library(library)?;
        let pipelines = device.allocated_bytes()?.saturating_sub(built_from);

        let mut stream = device.new_stream()?;
        stream.enable_residency(device.metal())?;
        let residency = stream
            .residency()
            .ok_or_else(|| refuse("residency set missing"))?;
        let staged = residency.stage();
        let alloc = Alloc::new(device.handle(), &staged);
        let arena = Arena::load(device, alloc, split, &checked, kernels.geom())?;
        staged.commit();

        let checkpoints = Checkpoints::open_stores(
            device.handle().clone(),
            checked.checkpoint_stores(),
            checked.ctx as u64,
            CHECKPOINT_EVERY,
        )
        .map_err(checkpoint_error)?;

        Ok(Self {
            device: device.handle().clone(),
            checked,
            kernels,
            stream,
            arena,
            verify: None,
            mtp: None,
            pending: None,
            pipelines,
            pos: 0,
            poisoned: None,
            headless: false,
            prefill: PrefillMode::Batch,
            checkpoints,
            ple_histories: BTreeMap::new(),
            checkpoint_hiddens: BTreeMap::new(),
            media: None,
        })
    }

    /// Make the session take images, once, before its first call: `image_token` is the id an
    /// image's span carries (the file's `ple.image_token_id` must be it), `close` the id that
    /// ends an image's block in the chat template, kept past by the call's points. The rotation
    /// table the attention reads becomes the sequence's own ([`SeqMedia`]): an image's M-RoPE
    /// positions rewrite its rows from the image on, and a cut that drops the image or a reset
    /// writes them back. Refused by name: a second call, a session that has run, a file whose
    /// PLE carries another image id or none.
    pub fn enable_media(
        &mut self,
        image_token: u32,
        close: Option<u32>,
    ) -> Result<(), SessionError> {
        if self.media.is_some() {
            return Err(refuse(
                "enable_media on a session that takes images already",
            ));
        }
        if self.pos != 0 {
            return Err(refuse(format!(
                "enable_media at position {}: a session takes images from its first call",
                self.pos
            )));
        }
        if self.checked.ple_image != Some(image_token) {
            return Err(refuse(format!(
                "the image token is {image_token} and the file's ple.image_token_id is {}: the \
                 PLE hash takes the image token inside a span only",
                self.checked
                    .ple_image
                    .map_or_else(|| "absent".to_owned(), |id| id.to_string())
            )));
        }
        let mut base = vec![0f32; self.arena.rope.len().get()];
        self.arena.rope.pages().read_at(Elems(0), &mut base)?;
        let order = match self.checked.rope_order {
            model::arch::qwen35moe::hparams::SectionOrder::Tyxz => {
                vision::mrope::SectionOrder::Tyxz
            }
            model::arch::qwen35moe::hparams::SectionOrder::Zyxt => {
                vision::mrope::SectionOrder::Zyxt
            }
        };
        let media = SeqMedia::new(
            base.into(),
            self.checked.rope_sections,
            order,
            self.checked.ctx,
            image_token,
            close,
            self.checked.hidden,
        )
        .map_err(refuse)?;
        self.media = Some(media);
        Ok(())
    }

    /// The images the sequence holds, on a session that takes them.
    pub fn media(&self) -> Option<&SeqMedia> {
        self.media.as_ref()
    }

    /// The rotation table the attention reads, `ctx` rows of `rot_dims` values read back: an
    /// instrument.
    pub fn rope_rows(&self) -> Result<Vec<f32>, SessionError> {
        let mut out = vec![0f32; self.arena.rope.len().get()];
        self.arena.rope.pages().read_at(Elems(0), &mut out)?;
        Ok(out)
    }

    /// Record the PLE table rows every later pass and step hashes (`on`), or stop: an
    /// instrument ([`Session::take_ple_trace`]).
    pub fn trace_ple(&mut self, on: bool) {
        self.arena.ple_host.trace(on);
    }

    /// The PLE table rows hashed since the trace began or was last taken, in position order.
    pub fn take_ple_trace(&mut self) -> Vec<u32> {
        self.arena.ple_host.take_trace()
    }

    /// The PLE table rows a fresh sequence hashes `ids` to in one call, the image token taken
    /// inside `images` (row ranges of `ids`) only: what a trace of that call must equal.
    pub fn ple_reference(
        &self,
        ids: &[u32],
        images: &[std::ops::Range<usize>],
    ) -> Result<Vec<u32>, SessionError> {
        self.arena.ple_host.reference(ids, images)
    }

    /// Refuse a call that starts at the position inside an image the sequence holds.
    pub(super) fn refuse_inside(&self, what: &str) -> Result<(), SessionError> {
        match &self.media {
            Some(m) => m.refuse_inside(what, self.pos).map_err(refuse),
            None => Ok(()),
        }
    }

    /// The prompt call of `ids` carrying `images`, a point at each of `marks`, at each image's
    /// first position and at the end of each image's block ([`SeqMedia::begin`]); the pick
    /// after the last id. The images' rotation rows are written before the first pass, and each
    /// pass or step copies the rows of the images its window meets over their embedding rows.
    ///
    /// The call's own checks (its ids, its room in the cache, its marks) run before
    /// [`SeqMedia::begin`] takes the images, so a call refused for them changes nothing. A call
    /// that fails after it without a fault is taken back to where it began (the images, the
    /// rotation rows and any pass that ran, [`Session::cut`]); one that faults leaves the session
    /// poisoned, and its reset writes the rows back.
    pub fn prompt_media(
        &mut self,
        ids: &[u32],
        marks: &[u32],
        images: &[ImageCall],
    ) -> Result<u32, SessionError> {
        if let Some(f) = self.poisoned {
            return Err(SessionError::Poisoned(f));
        }
        self.not_pending("prompt_media")?;
        let (from, _) = check_call(self, ids.len(), marks)?;
        let media = self.media.as_mut().ok_or_else(|| {
            refuse("an image call on a session that takes none (Session::enable_media)")
        })?;
        let Begun {
            marks: own,
            rewrite,
        } = media.begin(from, ids, images).map_err(refuse)?;
        let rot = self.checked.rot_dims;
        let mut all: Vec<u32> = marks.iter().chain(&own).copied().collect();
        all.sort_unstable();
        all.dedup();
        let r = write_rows(&mut self.arena, rot, rewrite)
            .and_then(|()| prompt_call(self, ids, &all, None));
        if let Some(m) = self.media.as_mut() {
            m.end();
        }
        match r {
            Err(e) if !matches!(e, SessionError::Fault(_) | SessionError::Poisoned(_)) => {
                Err(self.undo_call(from, e))
            }
            r => r,
        }
    }

    /// A call that began at `from` and failed with `failed`, no fault: the sequence goes back to
    /// `from` through [`Session::cut`] (a position already there only drops the images the call
    /// took), and a cut that cannot be taken is a reset. The failure is the answer, said with
    /// what the way back did when that did not go clean.
    fn undo_call(&mut self, from: u32, failed: SessionError) -> SessionError {
        match self.cut(from) {
            Ok(()) => failed,
            Err(cut) => match self.reset() {
                Ok(()) => refuse(format!(
                    "{failed}; the cut back to {from} failed ({cut}), so the session was reset"
                )),
                Err(reset) => refuse(format!(
                    "{failed}; the cut back to {from} failed ({cut}), and so did the reset \
                     ({reset}): the session's images are not known"
                )),
            },
        }
    }

    /// The images the sequence holds from `n` on go and their rotation rows are written back:
    /// what a cut to the position the session stands at does to a call that began and was not
    /// fed. A session that takes no image has none.
    fn drop_images_from(&mut self, n: u32) -> Result<(), SessionError> {
        if let Some(m) = self.media.as_mut() {
            let rewrite = m.cut(n).map_err(refuse)?;
            write_rows(&mut self.arena, self.checked.rot_dims, rewrite)?;
        }
        Ok(())
    }

    pub fn pos(&self) -> u32 {
        self.pos
    }

    pub fn ctx(&self) -> usize {
        self.checked.ctx
    }

    pub fn checked(&self) -> &Checked {
        &self.checked
    }

    pub fn vocab_cut(&self) -> usize {
        self.checked.vocab
    }

    pub fn checkpoint_every(&self) -> u32 {
        self.checkpoints.every()
    }

    pub fn checkpoint_bytes(&self) -> u64 {
        self.checkpoints.point_bytes()
    }

    pub fn checkpoint_capacity(&self) -> usize {
        self.checkpoints.capacity()
    }

    pub fn prefill(&self) -> PrefillMode {
        self.prefill
    }

    pub fn set_prefill(&mut self, mode: PrefillMode) {
        self.prefill = mode;
    }

    pub fn pass_rows(&self) -> usize {
        PASS_ROWS
    }

    pub fn bytes(&self) -> Result<Bytes, SessionError> {
        let mut b = self
            .checked
            .bytes_at(CHECKPOINT_EVERY)
            .map_err(SessionError::Refused)?;
        b.pipelines = Tally::measured(self.pipelines);
        Ok(b)
    }

    /// Refuse while a speculative verify waits for its commit.
    pub(super) fn not_pending(&self, what: &str) -> Result<(), SessionError> {
        if let Some(p) = &self.pending {
            return Err(refuse(format!(
                "{what} while a verify of {} rows at position {} waits for commit",
                p.m, p.from
            )));
        }
        Ok(())
    }

    /// Lazily allocate verify rollback buffers in the session's residency set.
    pub(super) fn ensure_verify_bufs(&mut self) -> Result<(), SessionError> {
        if self.verify.is_some() {
            return Ok(());
        }
        let residency = self
            .stream
            .residency()
            .ok_or_else(|| refuse("residency set missing"))?;
        let staged = residency.stage();
        let alloc = Alloc::new(&self.device, &staged);
        let bufs = VerifyBufs::alloc(&alloc, &self.checked)?;
        staged.commit();
        self.verify = Some(bufs);
        Ok(())
    }

    /// Run `ids` (`2..=VERIFY_ROWS`) from `self.pos` as one speculative verify
    /// pass, writing each row's argmax pick into `picks`. Leaves the session
    /// pending until [`Session::commit_rows`] (or [`Session::reset`]).
    pub fn verify_rows(&mut self, ids: &[u32], picks: &mut [u32]) -> Result<(), SessionError> {
        if let Some(f) = self.poisoned {
            return Err(SessionError::Poisoned(f));
        }
        self.not_pending("verify")?;
        self.refuse_inside("verify")?;
        let m = ids.len();
        if !(2..=VERIFY_ROWS).contains(&m) || picks.len() != m {
            return Err(refuse(format!(
                "verify of {m} ids into {} picks; expected 2..={VERIFY_ROWS}",
                picks.len()
            )));
        }
        if self.pos as usize + m > self.checked.ctx {
            return Err(refuse(format!(
                "verify of {m} from {} passes ctx {}",
                self.pos, self.checked.ctx
            )));
        }
        self.ensure_verify_bufs()?;
        let from = self.pos;
        let ple_hist_before = self.arena.ple_host.hist.clone();
        let run = run_media(self.media.as_ref(), from, m)?;
        self.headless = true;
        let save_res = self.mtp.is_some();
        let verify = self.verify.as_mut().expect("allocated above");
        let res = ops::run_tokens(
            &self.checked,
            &mut self.arena,
            &self.kernels,
            &self.stream,
            ids,
            from,
            RunKind::Verify(verify),
            save_res,
            &run,
        );
        drop(run);
        match res {
            Ok(_) => {}
            Err(SessionError::Fault(f)) => {
                self.poisoned = Some(f);
                return Err(SessionError::Fault(f));
            }
            Err(e) => {
                self.arena.ple_host.hist = ple_hist_before;
                return Err(e);
            }
        }
        let verify = self.verify.as_ref().expect("allocated above");
        verify.picks.pages().read_at(Elems(0), picks)?;
        let mut tokens = [0u32; VERIFY_ROWS];
        tokens[..m].copy_from_slice(ids);
        self.pos = from + m as u32;
        self.pending = Some(PendingVerify {
            from,
            m,
            tokens,
            ple_hist_before,
        });
        Ok(())
    }

    /// Commit the first `accepted` (`1..=m`) rows of the pending verify, rolling
    /// back GDN recurrent state and PLE host history to `from + accepted`.
    /// (GDN conv ring, PLE conv ring, and QSA indexer/KV rings all preserve the
    /// committed window without rollback for `m <= VERIFY_ROWS`.)
    pub fn commit_rows(&mut self, accepted: usize) -> Result<(), SessionError> {
        if let Some(f) = self.poisoned {
            return Err(SessionError::Poisoned(f));
        }
        let Some(p) = self.pending.as_ref() else {
            return Err(refuse(format!(
                "commit({accepted}) at position {}: no verify waits for commit",
                self.pos
            )));
        };
        if accepted == 0 || accepted > p.m {
            return Err(refuse(format!(
                "commit({accepted}) outside 1..={} for pending verify at {}",
                p.m, p.from
            )));
        }
        let p = self.pending.take().expect("checked above");
        let verify = self
            .verify
            .as_ref()
            .ok_or_else(|| refuse("commit with no verify buffers"))?;
        ops::commit_verify_gdn(
            &self.checked,
            &mut self.arena,
            verify,
            &self.kernels,
            &self.stream,
            accepted,
        )?;
        if accepted < p.m {
            self.arena.ple_host.hist = p.ple_hist_before;
            self.arena
                .ple_host
                .advance_only(p.from, &p.tokens[..accepted])?;
        }
        self.pos = p.from + accepted as u32;
        self.headless = true;
        Ok(())
    }

    pub fn step(&mut self, id: u32) -> Result<u32, SessionError> {
        Ok(self.step_counted(id)?.id)
    }

    pub fn step_counted(&mut self, id: u32) -> Result<Stepped, SessionError> {
        if let Some(f) = self.poisoned {
            return Err(SessionError::Poisoned(f));
        }
        self.not_pending("step")?;
        if self.pos as usize >= self.checked.ctx {
            return Err(refuse(format!(
                "position {} reaches ctx {}",
                self.pos, self.checked.ctx
            )));
        }
        let run = run_media(self.media.as_ref(), self.pos, 1)?;
        self.headless = false;
        let save_res = self.mtp.is_some();
        let res = ops::run_tokens(
            &self.checked,
            &mut self.arena,
            &self.kernels,
            &self.stream,
            &[id],
            self.pos,
            RunKind::Step,
            save_res,
            &run,
        );
        drop(run);
        let (pick, count) = match res {
            Ok(v) => v,
            Err(SessionError::Fault(f)) => {
                self.poisoned = Some(f);
                return Err(SessionError::Fault(f));
            }
            Err(e) => return Err(e),
        };
        self.pos += 1;
        Ok(Stepped {
            id: pick.ok_or_else(|| refuse("step produced no token"))?,
            count,
        })
    }

    pub fn pass(&mut self, ids: &[u32], out: PassOut) -> Result<Passed, SessionError> {
        if let Some(f) = self.poisoned {
            return Err(SessionError::Poisoned(f));
        }
        self.not_pending("pass")?;
        if ids.is_empty() || ids.len() > PASS_ROWS {
            return Err(refuse(format!("pass of {} ids", ids.len())));
        }
        if self.pos as usize + ids.len() > self.checked.ctx {
            return Err(refuse(format!(
                "pass of {} from {} passes ctx {}",
                ids.len(),
                self.pos,
                self.checked.ctx
            )));
        }
        let want_head = out == PassOut::Last;
        let run = run_media(self.media.as_ref(), self.pos, ids.len())?;
        let save_res = self.mtp.is_some();
        let res = ops::run_tokens(
            &self.checked,
            &mut self.arena,
            &self.kernels,
            &self.stream,
            ids,
            self.pos,
            RunKind::Pass { want_head },
            save_res,
            &run,
        );
        drop(run);
        let (pick, count) = match res {
            Ok(v) => v,
            Err(SessionError::Fault(f)) => {
                self.poisoned = Some(f);
                return Err(SessionError::Fault(f));
            }
            Err(e) => return Err(e),
        };
        self.pos += ids.len() as u32;
        self.headless = !want_head;
        let id = pick.unwrap_or(*ids.last().expect("non-empty ids"));
        Ok(Passed { id, count })
    }

    pub fn logits_row(&mut self) -> Result<&[f32], SessionError> {
        self.not_pending("logits_row")?;
        if self.pos == 0 {
            return Err(refuse("the logits of no step"));
        }
        if self.headless {
            return Err(refuse(
                "the logits of a call that ran no head (a pass without one, or a cut)",
            ));
        }
        // SAFETY: `ops::run_tokens` settles its command buffer before returning,
        // so no device work writes `logits`, and the returned slice borrows
        // `self`, preventing any concurrent step or reset.
        Ok(unsafe { self.arena.scratch.logits.pages().as_slice() })
    }

    pub fn checkpoint_marks(&self, from: u32, to: u32) -> Vec<u32> {
        self.checkpoints.marks(from, to)
    }

    pub fn checkpoint_positions(&self) -> Vec<u32> {
        self.checkpoints.positions()
    }

    /// What a cut to at most `n` keeps: the checkpoints' rule, held outside every image
    /// ([`SeqMedia::kept`]).
    pub fn kept(&self, n: u32) -> Kept {
        match &self.media {
            None => self.checkpoints.kept(n, self.pos),
            Some(m) => m.kept(n, |k| self.checkpoints.kept(k, self.pos)),
        }
    }

    pub fn keepable(&self, n: u32) -> u32 {
        self.kept(n).at
    }

    /// Snapshot all recurrent and ring stores (PLE ring, GDN states & conv rings,
    /// QSA indexer raw key rings, and host PLE n-gram history) at `self.pos`.
    /// QSA KV planes (`k_cache`, `v_cache`, `pooled_k`) are append-only and stay
    /// intact across cuts.
    pub fn checkpoint(&mut self) -> Result<(), SessionError> {
        if let Some(f) = self.poisoned {
            return Err(SessionError::Poisoned(f));
        }
        self.not_pending("checkpoint")?;
        self.stream.sync()?;
        let at = self.pos;
        let mut src: Vec<Src<'_>> = Vec::with_capacity(1 + 2 * self.arena.layers.len());
        // SAFETY: the stream is idle (synced above) and `&mut self` prevents
        // concurrent device or host writes while `take_runs` copies these slices.
        unsafe {
            src.push(Src::F32(vec![self.arena.ple_ring.pages().as_slice()]));
            for l in &self.arena.layers {
                match &l.mixer {
                    MixerBufs::Gdn(g) => {
                        src.push(Src::F32(vec![g.state.pages().as_slice()]));
                        src.push(Src::F32(vec![g.ring.pages().as_slice()]));
                    }
                    MixerBufs::Qsa(q) => {
                        src.push(Src::U16(vec![q.idx_ring.pages().as_slice()]));
                    }
                }
            }
        }
        self.checkpoints
            .take_runs(at, &src)
            .map_err(checkpoint_error)?;
        self.ple_histories
            .insert(at, self.arena.ple_host.hist.clone());
        let kept_positions = self.checkpoints.positions();
        self.ple_histories
            .retain(|p, _| kept_positions.binary_search(p).is_ok());
        self.checkpoint_hiddens
            .retain(|p, _| kept_positions.binary_search(p).is_ok());
        Ok(())
    }

    /// Snapshot recurrent stores plus the target's final 4-stream hidden row
    /// (`res_hc`) at `self.pos` so prefix cuts can rejoin MTP drafting.
    pub(super) fn checkpoint_hidden(&mut self, row: HiddenRowRef) -> Result<(), SessionError> {
        self.checkpoint()?;
        if self.mtp.is_none() {
            return Ok(());
        }
        let at = self.pos;
        let wide = self.checked.wide;
        let mut buf = vec![0.0f32; wide];
        match row {
            HiddenRowRef::Step => {
                self.arena.step_res.pages().read_at(Elems(0), &mut buf)?;
            }
            HiddenRowRef::Rows(r) => {
                if r >= PASS_ROWS {
                    return Err(refuse(format!("checkpoint hidden row {r} >= {PASS_ROWS}")));
                }
                self.arena
                    .rows_res
                    .pages()
                    .read_at(Elems(r * wide), &mut buf)?;
            }
        }
        self.checkpoint_hiddens.insert(at, buf);
        Ok(())
    }

    /// Roll back to position `n` (0, current `self.pos`, or a checkpoint position),
    /// restoring all recurrent/ring stores and PLE history while reusing the cached
    /// QSA KV planes for positions `0..n`. A session that takes images drops the ones it holds
    /// from `n` on and writes their rotation rows back, a cut to the position it stands at
    /// included (the way out of a call that began and was not fed).
    pub fn cut(&mut self, n: u32) -> Result<(), SessionError> {
        if let Some(f) = self.poisoned {
            return Err(SessionError::Poisoned(f));
        }
        self.not_pending("cut")?;
        if n == 0 {
            return self.reset();
        }
        if n == self.pos {
            // The state needs nothing back. A call that began and was not fed leaves images
            // held from `n` on (and their rotation rows written): they go.
            return self.drop_images_from(n);
        }
        if let Some(m) = &self.media {
            m.refuse_inside("a cut", n).map_err(refuse)?;
        }
        let hist = self
            .ple_histories
            .get(&n)
            .cloned()
            .ok_or_else(|| refuse(format!("no PLE history checkpoint at position {n}")))?;
        self.stream.sync()?;
        let mut dst: Vec<Dst<'_>> = Vec::with_capacity(1 + 2 * self.arena.layers.len());
        let ple_len = self.arena.ple_ring.pages().len().get();
        dst.push(Dst::F32(
            &mut self.arena.ple_ring,
            std::iter::once(0..ple_len).collect(),
        ));
        for l in &mut self.arena.layers {
            match &mut l.mixer {
                MixerBufs::Gdn(g) => {
                    let s_len = g.state.pages().len().get();
                    let r_len = g.ring.pages().len().get();
                    dst.push(Dst::F32(&mut g.state, std::iter::once(0..s_len).collect()));
                    dst.push(Dst::F32(&mut g.ring, std::iter::once(0..r_len).collect()));
                }
                MixerBufs::Qsa(q) => {
                    let i_len = q.idx_ring.pages().len().get();
                    dst.push(Dst::U16(
                        &mut q.idx_ring,
                        std::iter::once(0..i_len).collect(),
                    ));
                }
            }
        }
        match self.checkpoints.cut_runs(n, self.pos, &mut dst) {
            Ok(()) => {}
            Err(e @ checkpoint::Error::Device(_)) => {
                let e = checkpoint_error(e);
                return Err(match self.reset() {
                    Ok(()) => e,
                    Err(r) => refuse(format!("{e}; and the reset after it failed: {r}")),
                });
            }
            Err(e) => return Err(checkpoint_error(e)),
        }
        self.arena.ple_host.hist = hist;
        let kept_positions = self.checkpoints.positions();
        self.ple_histories
            .retain(|p, _| kept_positions.binary_search(p).is_ok());
        self.checkpoint_hiddens
            .retain(|p, _| kept_positions.binary_search(p).is_ok());
        if let Some(row) = self.checkpoint_hiddens.get(&n) {
            self.arena.step_res.write_at(Elems(0), row)?;
        }
        if let Some(mtp) = self.mtp.as_mut() {
            mtp.held.cut_to(n);
        }
        self.pos = n;
        self.headless = true;
        if let Some(m) = self.media.as_mut() {
            let rewrite = m.cut(n).map_err(refuse)?;
            write_rows(&mut self.arena, self.checked.rot_dims, rewrite)?;
        }
        Ok(())
    }

    pub fn reset(&mut self) -> Result<(), SessionError> {
        self.arena.scratch.fault.clear(&self.stream)?;
        self.arena.reset()?;
        if let Some(m) = self.media.as_mut() {
            let rewrite = m.reset().map_err(refuse)?;
            write_rows(&mut self.arena, self.checked.rot_dims, rewrite)?;
        }
        self.checkpoints.clear();
        self.ple_histories.clear();
        self.checkpoint_hiddens.clear();
        if let Some(mtp) = self.mtp.as_mut() {
            mtp.reset();
        }
        self.pending = None;
        self.poisoned = None;
        self.pos = 0;
        self.headless = false;
        Ok(())
    }
}

/// A change of the images' rotation rows copied into the table the attention reads: rows
/// `from..` of `rot` values. The stream is idle: every call settles before it returns.
fn write_rows(
    arena: &mut Arena,
    rot: usize,
    rewrite: Option<vision::mrope::RowRewrite>,
) -> Result<(), SessionError> {
    if let Some(w) = rewrite {
        arena.rope.write_at(Elems(w.from * rot), &w.values)?;
    }
    Ok(())
}

/// The images a run of `m` rows from `pos` meets: none on a text session.
fn run_media(media: Option<&SeqMedia>, pos: u32, m: usize) -> Result<RunMedia<'_>, SessionError> {
    match media {
        None => Ok(RunMedia::default()),
        Some(media) => Ok(RunMedia {
            splices: media.splices(pos, m).map_err(refuse)?,
            ple: media.ple_spans(pos, m),
        }),
    }
}
