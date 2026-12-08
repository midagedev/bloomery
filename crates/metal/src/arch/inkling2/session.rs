//! An Inkling 2 model on this backend: the open (the check, the arena, the
//! residency set), the token step over the visits, the read-backs and the
//! fault word's poison.
//!
//! A step is host-fed: the host embeds the id, the walk ([`super::ops`]) runs
//! the visits in order, and the head picks over the file's vocabulary cut. The
//! routed experts launch at host-known ids, so each visit's command buffer
//! ends at its router and the host reads the picks before it encodes the
//! experts; a pass the loop runs again also ends its buffer, where the host
//! keeps the pass's blocks for the next pass's messages. A prompt runs
//! through the common prompt call (`target.rs`) as passes of rows
//! ([`Session::pass`], `pass.rs`), a batch of a few ids as steps.
//!
//! Two stores are written in place and hold no earlier position: each visit's
//! conv ring and each windowed visit's K and V ring. A cut back into the
//! sequence restores them from a checkpoint ([`crate::checkpoint`] over the
//! ledger of `runtime::seqstate`), taken at the prompt call's marks: a ring
//! whole, a window's keys below the position ([`Checked::checkpoint_stores`]).
//! The windowless visits' planes hold every position and are kept as they are.
//!
//! A session made to take images ([`Session::enable_media`]) takes image rows in a prompt call
//! ([`Session::prompt_media`]): the rows of an image's span stand in for the embedded and normed
//! rows of its positions (the host builds both, so the rows are put over the host's embedded rows
//! in the pass's prepare and in the step, never normed), and every position takes the next one —
//! no M-RoPE, no table of its own ([`SeqMedia::plain`]). The sequence's record of its images keeps
//! a cut and a keep out of an image's inside ([`SeqMedia::kept`]), and a sequence that holds one
//! has no byte form (`state.rs`).

use std::fmt;
use std::ops::Range;

use bloomery_device::fault::{Fault, FaultWord};
use bloomery_device::{DeviceError, Elems, Stream};
use model_hf::ModelFile;
use objc2_metal::MTLDevice;

use runtime::prompt::PrefillMode;
use runtime::seqstate::Kept;
use runtime::stores::window_keep_runs;
use runtime::width::WidthError;

use super::arena::Arena;
use super::check::{self, CONV_CHANNELS, Checked, Refusal};
use super::clock::{StepClock, Trace};
use super::ops::Walk;
use super::pass::{self as rows, Pass, PassBufs, PassRoutes};
use super::plan::File;
use super::profile::ProfileGroup;
use crate::agent::fit::{Judged, room_at_open};
use crate::buffer::MetalBuffer;
use crate::checkpoint::{self, Checkpoints, Dst, Src};
use crate::device::MetalDevice;
use crate::encode::EncodeCount;
use crate::handle::Handle;
use crate::inkling2_geom::{HEAD, KV_HEADS};
use crate::instance::{INKLING2_MINI, Instance};
use crate::kernels::{Kernels, NvfpLayout};
use crate::library::Library;
use crate::residency::Alloc;
use crate::session::clock::Stepped;
use crate::session::media::{Begun, HostRows, ImageCall, SeqMedia};
use crate::session::pass::{PassOut, Passed};
use crate::session::prompt::{check_call, prompt_call};
use crate::session::room::{Bytes, Tally};
use crate::stream::MetalStream;

#[path = "state.rs"]
mod state;

/// The family's name in an error.
const WHAT: &str = "inkling2 session";

/// The spacing of a prompt call's inner checkpoints. With a spacing the
/// ledger's first point leaves last, so the mark at the end of a job's shared
/// prefix (its first point when the prefix is shorter) outlives the later
/// points of a long conversation; the budget grants the points a whole prompt
/// takes and one more ([`runtime::seqstate::Price::budget`]).
pub const CHECKPOINT_EVERY: u32 = 4096;

/// Maximum verified rows in one speculative verify call (`taps - 1 = 3` so every verified row
/// occupies a distinct conv-ring slot, allowing exact bit-for-bit rollback on partial accept).
pub const VERIFY_ROWS: usize = 3;

/// Why a session refused or failed.
#[derive(Debug)]
pub enum SessionError {
    Device(DeviceError),
    /// The check's refusal of the file, by name.
    Refused(Refusal),
    Shape {
        what: &'static str,
        detail: String,
    },
    /// The step raised the fault word: the session is poisoned until reset.
    Fault(Fault),
    /// A step refused while the session is poisoned.
    Poisoned(Fault),
}

impl fmt::Display for SessionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SessionError::Device(e) => write!(f, "{WHAT}: {e}"),
            SessionError::Refused(r) => write!(f, "{r}"),
            SessionError::Shape { what, detail } => write!(f, "{what}: {detail}"),
            SessionError::Fault(fault) => write!(
                f,
                "{WHAT}: the step raised the fault word: {fault}; the session is poisoned until \
                 reset"
            ),
            SessionError::Poisoned(fault) => write!(
                f,
                "{WHAT}: a step refused: the session is poisoned by {fault}; reset it first"
            ),
        }
    }
}

impl std::error::Error for SessionError {}

impl From<DeviceError> for SessionError {
    fn from(e: DeviceError) -> Self {
        SessionError::Device(e)
    }
}

impl From<WidthError> for SessionError {
    fn from(e: WidthError) -> Self {
        refuse(e.to_string())
    }
}

/// A refusal of the session, by name.
pub(super) fn refuse(detail: impl Into<String>) -> SessionError {
    SessionError::Shape {
        what: WHAT,
        detail: detail.into(),
    }
}

/// A node of the walk, by the reference graph's name ([`Tap::name`]): what
/// the e2e gate reads a visit's values of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tap {
    /// The embedded and normed row the walk starts from (handed with visit 0).
    Embed,
    /// The q, k, v and relative rows after their convs and clips.
    Q,
    K,
    V,
    R,
    /// The attention's output before its gate.
    Kqv,
    /// The attention's output after the gate, `wo` and the post-conv (absent
    /// at a boundary visit, as in the reference).
    AttnOut,
    /// The stream after the attention's residual.
    FfnInp,
    /// The FFN's input norm.
    FfnNorm,
    /// The router's sigmoid scores.
    Probs,
    /// The router's kept ids and their scaled weights.
    TopK,
    Weights,
    /// The experts' sum, before the post-conv.
    MoeOut,
    /// The FFN's output after its post-conv, and the stream after it.
    FfnOut,
    LOut,
    /// The q path's and the FFN's inputs after the loop's controllers.
    LoopQ,
    LoopFfn,
}

impl Tap {
    /// The reference graph's node name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Tap::Embed => "norm",
            Tap::Q => "Qcur",
            Tap::K => "Kcur",
            Tap::V => "Vcur",
            Tap::R => "Rcur",
            Tap::Kqv => "kqv_out",
            Tap::AttnOut => "attn_out",
            Tap::FfnInp => "ffn_inp",
            Tap::FfnNorm => "norm",
            Tap::Probs => "ffn_moe_probs",
            Tap::TopK => "ffn_moe_topk",
            Tap::Weights => "ffn_moe_weights_scaled",
            Tap::MoeOut => "ffn_moe_out",
            Tap::FfnOut => "ffn_out",
            Tap::LOut => "l_out",
            Tap::LoopQ => "loop_q_inp",
            Tap::LoopFfn => "loop_ffn_inp",
        }
    }
}

/// The receiver of a tapped step's nodes: the visit, the node, its values.
/// A visit's router hands on its own kept ids ([`Tap::TopK`]), whatever
/// route a forced step then takes.
pub type TapSink<'a> = &'a mut dyn FnMut(usize, Tap, &[f32]);

/// The route a routed step takes at a visit ([`Session::step_routed`]): the
/// kept ids and their scaled weights, in place of the router's (the e2e
/// gate's walk over a reference's kept ids, whose near-tied scores another
/// engine's roundings may order otherwise), or the reason there is none.
pub type Routes<'a> = &'a mut dyn FnMut(usize) -> Result<([u32; 8], [f32; 8]), String>;

/// The rows a forced walk's visit starts from (`ops::Walk::token`'s hook), given
/// the visit and the blocks the walk has closed: those blocks then the stream,
/// in place of the walk's own; None keeps the walk's own; an error is the
/// reason there are none. The head is the visit after the last. No session
/// step forces one.
pub type Inputs<'a> = &'a mut dyn FnMut(usize, usize) -> Result<Option<Vec<f32>>, String>;

/// Metadata for a pending speculative verify awaiting [`Session::commit_rows`] (`1 <= accepted <= m <= taps - 1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PendingVerify {
    from: u32,
    m: usize,
}

/// An Inkling 2 model, open on one stream.
pub struct Session {
    device: Handle<dyn MTLDevice>,
    stream: MetalStream,
    kernels: Kernels,
    checked: Checked,
    arena: Arena,
    /// The prompt pass's buffers.
    rows: PassBufs,
    /// Lazy device picks buffer for speculative verify (`VERIFY_ROWS` entries).
    verify_ids: Option<MetalBuffer<u32>>,
    /// Reusable host snapshot of each visit's conv ring, lazily sized on first verify so partial
    /// commits restore rejected slots without per-verify heap allocations.
    saved_rings: Vec<Vec<f32>>,
    /// Uncommitted speculative verify waiting for [`Session::commit_rows`].
    pending: Option<PendingVerify>,
    /// The bytes the open's pipeline build took of the device.
    pipelines: u64,
    prefill: PrefillMode,
    pos: u32,
    poisoned: Option<Fault>,
    /// The last call ran no head (a pass without one, or a cut): the logits
    /// row is another position's.
    headless: bool,
    /// The last step's logits after the epilogue, read on request.
    logits: Vec<f32>,
    logits_fresh: bool,
    /// The epilogue's scale before the cap.
    logit_scale: f32,
    /// The step clock, when a run asked for it.
    clock: Option<StepClock>,
    /// The points a cut back into the sequence restores.
    checkpoints: Checkpoints,
    /// The images the sequence holds, on a session made to take them
    /// ([`Session::enable_media`]); `None` on a text session, whose every call is the text path.
    media: Option<SeqMedia>,
}

/// The element ranges of a window ring of `rows` rows over `window` keys that a point at `at`
/// copies and a restore writes back ([`window_keep_runs`]'s rows), every key head's in order: one
/// run a head, or two where the keys wrap the ring. The one owner of the ranges a checkpoint
/// ([`Session::checkpoint`], [`Session::cut`]) and a saved state (`state.rs`) take.
fn window_element_ranges(rows: usize, window: usize, at: u32) -> Vec<Range<usize>> {
    let runs = window_keep_runs(u64::from(at), window as u64, rows as u64);
    let mut ranges = Vec::with_capacity(2 * KV_HEADS);
    for h in 0..KV_HEADS {
        for r in runs.iter().filter(|r| !r.is_empty()) {
            // The ring's rows are below `rows`, a usize: the casts hold.
            let (a, e) = (r.start as usize, r.end as usize);
            ranges.push((h * rows + a) * HEAD..(h * rows + e) * HEAD);
        }
    }
    ranges
}

impl Session {
    /// The instance whose library a session of `file` runs on: the Mini's own
    /// row ([`INKLING2_MINI`]). The family's own kernels (`kernels::inkling2`)
    /// read the family's geometry (`inkling2_geom`), and the shared launches
    /// it takes (the segmented mat-vec, the mat-vec, the row norm, the bias
    /// add, the combine and the head) take their shapes as launch words.
    ///
    /// # Errors
    /// The check's first refusal of the file at `ctx` rows.
    pub fn instance_of(file: &ModelFile, ctx: usize) -> Result<&'static Instance, SessionError> {
        check::check(file.header(), ctx)
            .checked_or_first()
            .map_err(SessionError::Refused)?;
        Ok(&INKLING2_MINI)
    }

    /// A session of `file` at a cache of `ctx` rows on `device`, its kernels
    /// built from `library`, the folder's MXFP8 coda in the quads layout
    /// ([`Session::open_with`]). Every buffer is made and the residency set
    /// committed here.
    ///
    /// # Errors
    /// The check's refusal, the room's, or the device's, by name.
    pub fn open(
        device: &MetalDevice,
        library: &Library,
        file: &ModelFile,
        ctx: usize,
    ) -> Result<Session, SessionError> {
        Self::open_with(device, library, file, ctx, NvfpLayout::Mxfp8Quads)
    }

    /// [`Session::open`] with the folder's MXFP8 coda stacks loaded in the
    /// layout `mx8`, [`NvfpLayout::Mxfp8Quads`] or [`NvfpLayout::Mxfp8Rows`]:
    /// the decode and the prompt pass read the layout the load wrote, and a
    /// file with no MXFP8 stack loads the same bytes under both. The room rule
    /// reads the census at the check, and a census that cannot be read is a
    /// refusal of its own: an open no start judged (a gate's); a start opens
    /// with [`Session::open_judged`].
    ///
    /// # Errors
    /// The check's refusal (a layout the coda does not take, a width it
    /// cannot hold), the room's, or the device's, by name.
    pub fn open_with(
        device: &MetalDevice,
        library: &Library,
        file: &ModelFile,
        ctx: usize,
        mx8: NvfpLayout,
    ) -> Result<Session, SessionError> {
        Self::open_held(device, library, file, ctx, mx8, None)
    }

    /// [`Session::open_with`] for a start that judged the file: the cache holds the rows `judged`
    /// was cut at, and the room rule holds the session to the figure of that one reading
    /// ([`room_at_open`]), so a census that moves after the cut cannot refuse the cut's own
    /// session.
    ///
    /// # Errors
    /// As [`Session::open_with`], the room's refusal at the figure `judged` holds.
    pub fn open_judged(
        device: &MetalDevice,
        library: &Library,
        file: &ModelFile,
        mx8: NvfpLayout,
        judged: &Judged,
    ) -> Result<Session, SessionError> {
        Self::open_held(device, library, file, judged.ctx(), mx8, Some(judged))
    }

    /// The open both entries share; `judged` is the start's figure for the room rule, none for the
    /// census's reading.
    fn open_held(
        device: &MetalDevice,
        library: &Library,
        file: &ModelFile,
        ctx: usize,
        mx8: NvfpLayout,
        judged: Option<&Judged>,
    ) -> Result<Session, SessionError> {
        let split = file.header();
        let checked = check::check_with(split, ctx, mx8)
            .checked_or_first()
            .map_err(SessionError::Refused)?;
        room_at_open(judged, &File(split), &checked, CHECKPOINT_EVERY, || {
            crate::plan::device_room()
                .map(|d| d.free)
                .map_err(|e| Refusal(format!("the device's free bytes could not be read: {e}")))
        })
        .map_err(SessionError::Refused)?;
        let logit_scale = model::arch::inkling2::spec::read(split)
            .ok()
            .and_then(|r| r.spec.logit_epilogue)
            .map_or(1.0, |e| e.scale);
        // The pipelines are the one thing the open takes that is no buffer and
        // no formula of the file prices: the driver's count grows by what
        // building them takes, which is read where they are built (a count that
        // fell meanwhile, a session freed on the device, reads as none).
        let built_from = device.allocated_bytes()?;
        let kernels = Kernels::from_library(library)?;
        let pipelines = device.allocated_bytes()?.saturating_sub(built_from);
        let mut stream = device.new_stream()?;
        stream.enable_residency(device.metal())?;
        let residency = stream
            .residency()
            .ok_or_else(|| refuse("the stream made no residency set"))?;
        let staged = residency.stage();
        let alloc = Alloc::new(device.handle(), &staged);
        let weights = file
            .weights()
            .map_err(|e| refuse(format!("the weights: {e}")))?;
        let arena = Arena::open(alloc, split, &weights, &checked)?;
        let rows = PassBufs::open(alloc, &checked)?;
        staged.commit();
        let checkpoints = Checkpoints::open_stores(
            device.handle().clone(),
            checked.checkpoint_stores(),
            checked.ctx as u64,
            CHECKPOINT_EVERY,
        )
        .map_err(checkpoint_error)?;
        let prefill = if rows::serves(&checked) {
            PrefillMode::Batch
        } else {
            PrefillMode::Steps
        };
        Ok(Session {
            device: device.handle().clone(),
            stream,
            kernels,
            logits: vec![0.0; checked.cut],
            checked,
            arena,
            rows,
            verify_ids: None,
            saved_rings: Vec::new(),
            pending: None,
            pipelines,
            prefill,
            pos: 0,
            poisoned: None,
            headless: false,
            logits_fresh: false,
            logit_scale,
            clock: None,
            checkpoints,
            media: None,
        })
    }

    /// Make the session take images, once: `image_token` is the id an image's span carries (one
    /// copy a row of the image), `close` the id that ends an image's block in the chat template,
    /// kept past by the call's points. No table is made (an image's rows take the sequence's
    /// next positions, [`SeqMedia::plain`]), so the call may come after any other. Refused by
    /// name: a second call, an id past the vocabulary.
    ///
    /// # Errors
    /// The refusals above, by name.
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
        let vocab = self.checked.vocab;
        if let Some(id) = [Some(image_token), close]
            .into_iter()
            .flatten()
            .find(|&id| id as usize >= vocab)
        {
            return Err(refuse(format!(
                "enable_media: id {id} is past the vocabulary of {vocab}"
            )));
        }
        self.media = Some(SeqMedia::plain(image_token, close, self.checked.hidden));
        Ok(())
    }

    /// The images the sequence holds, on a session that takes them.
    #[must_use]
    pub fn media(&self) -> Option<&SeqMedia> {
        self.media.as_ref()
    }

    /// Refuse a call that starts at the position inside an image the sequence holds.
    pub(super) fn refuse_inside(&self, what: &str) -> Result<(), SessionError> {
        match &self.media {
            Some(m) => m.refuse_inside(what, self.pos).map_err(refuse),
            None => Ok(()),
        }
    }

    /// The prompt call of `ids` carrying `images`, a point at each of `marks`, at each image's
    /// first position and at the end of each image's block ([`SeqMedia::begin`]); the pick after
    /// the last id. Each pass or step puts the rows of the images its window meets over its
    /// embedded rows.
    ///
    /// The call's own checks (its ids, its room in the cache, its marks) run before
    /// [`SeqMedia::begin`] takes the images, so a call refused for them changes nothing. A call
    /// that fails after it without a fault is taken back to where it began (the images and any
    /// pass that ran, [`Session::cut`]); one that faults leaves the session poisoned, and its
    /// reset drops the images.
    ///
    /// # Errors
    /// A poisoned session, the call's and the images' refusals by name, a session that takes no
    /// image, and every error of the prompt call.
    pub fn prompt_media(
        &mut self,
        ids: &[u32],
        marks: &[u32],
        images: &[ImageCall],
    ) -> Result<u32, SessionError> {
        if let Some(f) = self.poisoned {
            return Err(SessionError::Poisoned(f));
        }
        self.check_uncommitted()?;
        let (from, _) = check_call(self, ids.len(), marks)?;
        let media = self.media.as_mut().ok_or_else(|| {
            refuse("an image call on a session that takes none (Session::enable_media)")
        })?;
        // A plain sequence rewrites no row: the rewrite is none.
        let Begun { marks: own, .. } = media.begin(from, ids, images).map_err(refuse)?;
        let mut all: Vec<u32> = marks.iter().chain(&own).copied().collect();
        all.sort_unstable();
        all.dedup();
        let r = prompt_call(self, ids, &all, None);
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

    /// The images the sequence holds from `n` on go: what a cut to the position the session
    /// stands at does to a call that began and was not fed. A session that takes no image has
    /// none.
    fn drop_images_from(&mut self, n: u32) -> Result<(), SessionError> {
        if let Some(m) = self.media.as_mut() {
            m.cut(n).map_err(refuse)?;
        }
        Ok(())
    }

    /// The image rows a run of `m` rows from `pos` puts over its embedded rows
    /// ([`SeqMedia::host_rows`]): none on a text session or a window that meets no image.
    fn image_rows(&self, pos: u32, m: usize) -> Result<Vec<HostRows>, SessionError> {
        match &self.media {
            None => Ok(Vec::new()),
            Some(media) => media.host_rows(pos, m).map_err(refuse),
        }
    }

    /// The next position a step runs at.
    #[must_use]
    pub fn pos(&self) -> u32 {
        self.pos
    }

    /// The cache's rows.
    #[must_use]
    pub fn ctx(&self) -> usize {
        self.checked.ctx
    }

    /// The vocabulary rows the head picks over: the file's cut.
    #[must_use]
    pub fn vocab_cut(&self) -> usize {
        self.checked.cut
    }

    /// The checked file the session runs.
    #[must_use]
    pub fn checked(&self) -> &Checked {
        &self.checked
    }

    /// The bytes the open took of the device: its buffers at the byte
    /// formula's figures, and the pipelines at the growth the open measured
    /// building them.
    #[must_use]
    pub fn bytes(&self) -> Bytes {
        Bytes {
            pipelines: Tally::measured(self.pipelines),
            ..self.checked.bytes()
        }
    }

    /// Run `id` at [`Session::pos`] and pick the next id.
    ///
    /// # Errors
    /// A poisoned session, a position past the cache, an id past the
    /// vocabulary, the device's error, or the fault word raised by the step.
    pub fn step(&mut self, id: u32) -> Result<u32, SessionError> {
        self.step_counted(id).map(|s| s.id)
    }

    /// [`Session::step`] with what the token encoded: its groups, dispatches
    /// and barriers over every command buffer it ran in.
    ///
    /// # Errors
    /// As [`Session::step`].
    pub fn step_counted(&mut self, id: u32) -> Result<Stepped, SessionError> {
        self.step_with(id, None, None)
    }

    /// [`Session::step`] that hands every visit's nodes to `taps` as the walk
    /// reads them back (each visit's experts in a command buffer of their own).
    ///
    /// # Errors
    /// As [`Session::step`].
    pub fn step_tapped(&mut self, id: u32, taps: TapSink<'_>) -> Result<u32, SessionError> {
        self.step_with(id, Some(taps), None).map(|s| s.id)
    }

    /// [`Session::step_tapped`] whose experts run the route `routes` gives at
    /// each visit instead of the router's picks; the router hands its own
    /// scores, kept ids and weights to `taps` before the route is asked for.
    ///
    /// # Errors
    /// As [`Session::step`], and a route the hook refuses or one that names
    /// an expert past the file's.
    pub fn step_routed(
        &mut self,
        id: u32,
        taps: TapSink<'_>,
        routes: Routes<'_>,
    ) -> Result<u32, SessionError> {
        self.step_with(id, Some(taps), Some(routes)).map(|s| s.id)
    }

    /// Whether an uncommitted speculative verify is waiting for [`Session::commit_rows`].
    pub(super) fn has_pending_verify(&self) -> bool {
        self.pending.is_some()
    }

    /// Refuse any sequence operation while a speculative verify is waiting for its commit.
    fn check_uncommitted(&self) -> Result<(), SessionError> {
        if let Some(p) = &self.pending {
            return Err(refuse(format!(
                "an uncommitted verify of {} rows at position {} is waiting for commit",
                p.m, p.from
            )));
        }
        Ok(())
    }

    /// The refusals every step shares: a poisoned session, an uncommitted verify, a position past
    /// the cache, an id past the vocabulary.
    fn ready(&self, id: u32) -> Result<(), SessionError> {
        if let Some(f) = self.poisoned {
            return Err(SessionError::Poisoned(f));
        }
        self.check_uncommitted()?;
        if self.pos as usize >= self.checked.ctx {
            return Err(refuse(format!(
                "a step at position {} of a cache of {} rows",
                self.pos, self.checked.ctx
            )));
        }
        if id as usize >= self.checked.vocab {
            return Err(refuse(format!(
                "id {id} is past the vocabulary of {}",
                self.checked.vocab
            )));
        }
        Ok(())
    }

    fn step_with(
        &mut self,
        id: u32,
        taps: Option<TapSink<'_>>,
        routes: Option<Routes<'_>>,
    ) -> Result<Stepped, SessionError> {
        self.ready(id)?;
        let image = self.image_rows(self.pos, 1)?;
        self.logits_fresh = false;
        self.headless = false;
        let mut trace = self.clock.is_some().then(Trace::new);
        let mut walk = Walk {
            c: &self.checked,
            a: &mut self.arena,
            k: &self.kernels,
            stream: &self.stream,
            trace: trace.as_mut(),
            image: image.first().map(|r| r.values.as_slice()),
        };
        let picked = walk.token(id, self.pos, taps, routes, None);
        // A raise outranks the walk's own error: the fault names the visit.
        let fault = match &picked {
            Ok((_, _, settled)) => self.arena.faults.read_settled(settled)?,
            Err(_) => self.arena.faults.read(&self.stream)?,
        };
        if let Some(f) = fault {
            self.poisoned = Some(f);
            return Err(SessionError::Fault(f));
        }
        let (id, count, _settled) = picked?;
        if let (Some(clock), Some(trace)) = (self.clock.as_mut(), &trace) {
            clock.settled(trace)?;
        }
        self.pos += 1;
        Ok(Stepped { id, count })
    }

    /// [`Session::step`] with every group of the token on a command buffer of
    /// its own, waited, its GPU seconds read and one sample a group appended
    /// to `out`, in the token's order ([`super::profile`]). `out` is cleared
    /// and keeps its capacity. The count is what one encoder of the whole
    /// token encodes.
    ///
    /// # Errors
    /// As [`Session::step`], and a walk whose groups are not the paper's.
    pub fn step_profile(
        &mut self,
        id: u32,
        out: &mut Vec<ProfileGroup>,
    ) -> Result<Stepped, SessionError> {
        self.ready(id)?;
        let image = self.image_rows(self.pos, 1)?;
        self.logits_fresh = false;
        self.headless = false;
        if let Some(clock) = self.clock.as_mut() {
            clock.broken();
        }
        let mut walk = Walk {
            c: &self.checked,
            a: &mut self.arena,
            k: &self.kernels,
            stream: &self.stream,
            trace: None,
            image: image.first().map(|r| r.values.as_slice()),
        };
        let picked = walk.token_profile(id, self.pos, out);
        let fault = self.arena.faults.read(&self.stream)?;
        if let Some(f) = fault {
            self.poisoned = Some(f);
            return Err(SessionError::Fault(f));
        }
        let (id, count) = picked?;
        self.pos += 1;
        Ok(Stepped { id, count })
    }

    /// Start the step clock: every plain step from here on is timed, read
    /// back through [`Session::step_clock`]. A clock already running starts
    /// over.
    pub fn start_step_clock(&mut self) {
        self.clock = Some(StepClock::new());
    }

    /// The step clock, when one runs.
    #[must_use]
    pub fn step_clock(&self) -> Option<&StepClock> {
        self.clock.as_ref()
    }

    /// How a prompt call feeds its ids: in passes, or a step each. A file the
    /// pass does not serve (a routed stack in another form than NVFP4 or
    /// MXFP8 rows, the sink or tap rows not widened to f32) opens at steps.
    #[must_use]
    pub fn prefill(&self) -> PrefillMode {
        self.prefill
    }

    /// Feed prompt calls in passes ([`PrefillMode::Batch`], the default of a
    /// file the pass serves) or a step each ([`PrefillMode::Steps`], the
    /// same-binary arm and the oracle's).
    ///
    /// # Errors
    /// Passes on a file the pass does not serve.
    pub fn set_prefill(&mut self, mode: PrefillMode) -> Result<(), SessionError> {
        if mode == PrefillMode::Batch && !rows::serves(&self.checked) {
            return Err(refuse(
                "the file's stacks or sink rows are in a form the pass does not read",
            ));
        }
        self.prefill = mode;
        Ok(())
    }

    /// The most rows a pass holds: a prompt batch, no more than the cache's
    /// rows, and no more than a windowed visit's ring holds beside the window.
    #[must_use]
    pub fn pass_rows(&self) -> usize {
        self.rows.cap()
    }

    /// Run `ids` at [`Session::pos`] as one pass of rows: every visit over
    /// the rows, the caches and the conv rings left where the steps of the
    /// ids would leave them. [`PassOut::Last`] runs the head over the last
    /// row (its logits in [`Session::logits_row`]) and returns its pick;
    /// [`PassOut::None`] returns the last id, and the logits row is refused
    /// until a step or a pass with a head.
    ///
    /// # Errors
    /// As [`Session::step`], a pass of no ids or of more than
    /// [`Session::pass_rows`], and a file the pass does not serve.
    pub fn pass(&mut self, ids: &[u32], out: PassOut) -> Result<Passed, SessionError> {
        self.pass_with(ids, out == PassOut::Last, None)
    }

    /// [`Session::pass`] with the head, whose experts run at the route
    /// `routes` gives at each visit instead of the router's picks: each
    /// visit's buffer ends at its router, and the hook reads the router's
    /// scores, kept ids and weights of every row.
    ///
    /// # Errors
    /// As [`Session::pass`], and a route the hook refuses, of another shape,
    /// or naming an expert past the file's.
    pub fn pass_routed(
        &mut self,
        ids: &[u32],
        routes: PassRoutes<'_>,
    ) -> Result<Passed, SessionError> {
        self.pass_with(ids, true, Some(routes))
    }

    /// [`Session::pass`] with the head, every group of the pass on a command
    /// buffer of its own, waited, its GPU seconds read and one sample a group
    /// appended to `out`, in the pass's order ([`super::profile`]). `out` is
    /// cleared and keeps its capacity. The count is what one encoder of the
    /// whole pass encodes. The session stands where the pass leaves it.
    ///
    /// # Errors
    /// As [`Session::pass`].
    pub fn pass_profile(
        &mut self,
        ids: &[u32],
        out: &mut Vec<ProfileGroup>,
    ) -> Result<Passed, SessionError> {
        let end = self.pass_ready(ids)?;
        let images = self.image_rows(self.pos, ids.len())?;
        self.logits_fresh = false;
        let mut pass = Pass {
            c: &self.checked,
            a: &mut self.arena,
            p: &mut self.rows,
            k: &self.kernels,
            stream: &self.stream,
            images: &images,
        };
        let ran = pass.run_profile(ids, self.pos, out);
        self.pass_done(ran, end, true)
    }

    /// The refusals every pass shares: a poisoned session, a file the pass
    /// does not serve, rows past the cache, an id past the vocabulary. The
    /// position the pass ends at.
    fn pass_ready(&self, ids: &[u32]) -> Result<usize, SessionError> {
        if let Some(f) = self.poisoned {
            return Err(SessionError::Poisoned(f));
        }
        self.check_uncommitted()?;
        if !rows::serves(&self.checked) {
            return Err(refuse(
                "a pass over a file whose routed stacks or dense projections are in a form it does not read",
            ));
        }
        let end = self.pos as usize + ids.len();
        if end > self.checked.ctx {
            return Err(refuse(format!(
                "a pass of {} rows at position {} of a cache of {} rows",
                ids.len(),
                self.pos,
                self.checked.ctx
            )));
        }
        if let Some(id) = ids.iter().find(|&&id| id as usize >= self.checked.vocab) {
            return Err(refuse(format!(
                "id {id} is past the vocabulary of {}",
                self.checked.vocab
            )));
        }
        Ok(end)
    }

    /// What a pass's walk leaves the session: a raise outranks the walk's own
    /// error (the fault names the visit), then the position the pass ended at
    /// and whether its row is a head's.
    fn pass_done(
        &mut self,
        ran: Result<(u32, EncodeCount), SessionError>,
        end: usize,
        head: bool,
    ) -> Result<Passed, SessionError> {
        let fault = self.arena.faults.read(&self.stream)?;
        if let Some(f) = fault {
            self.poisoned = Some(f);
            return Err(SessionError::Fault(f));
        }
        let (id, count) = ran?;
        self.pos = u32::try_from(end).expect("the cache's rows fit a u32 position");
        self.headless = !head;
        Ok(Passed { id, count })
    }

    fn pass_with(
        &mut self,
        ids: &[u32],
        head: bool,
        routes: Option<PassRoutes<'_>>,
    ) -> Result<Passed, SessionError> {
        let end = self.pass_ready(ids)?;
        let images = self.image_rows(self.pos, ids.len())?;
        self.logits_fresh = false;
        let mut pass = Pass {
            c: &self.checked,
            a: &mut self.arena,
            p: &mut self.rows,
            k: &self.kernels,
            stream: &self.stream,
            images: &images,
        };
        let ran = pass.run(ids, self.pos, head, routes);
        self.pass_done(ran, end, head)
    }

    /// Whether this session can run speculative verify passes (`--draft lookup`): requires the
    /// batched pass path, at least 2 conv-ring slots (`taps >= 3`), and enough windowed KV-ring
    /// slack beside the window for `VERIFY_ROWS`.
    pub fn verify_serves(&self) -> Result<(), SessionError> {
        if !rows::serves(&self.checked) {
            return Err(refuse(
                "verify requires the batched pass path, which this file's weights do not serve",
            ));
        }
        let conv_slots = self.checked.taps.saturating_sub(1);
        if conv_slots < 2 {
            return Err(refuse(format!(
                "verify needs at least 2 conv-ring slots, got {conv_slots}"
            )));
        }
        if self.checked.ring_rows < self.checked.ctx
            && self.checked.ring_rows + 1 < self.checked.window + VERIFY_ROWS.min(conv_slots)
        {
            return Err(refuse(format!(
                "verify needs {} KV-ring rows beside window {}, got {}",
                self.checked.window + VERIFY_ROWS.min(conv_slots) - 1,
                self.checked.window,
                self.checked.ring_rows
            )));
        }
        Ok(())
    }

    /// Run `ids` (`2..=VERIFY_ROWS`) in one batched verify pass at [`Session::pos`], writing each
    /// row's argmax pick into `picks`. Call [`Session::commit_rows`] next to commit `1..=m` rows
    /// and restore rejected conv-ring slots.
    pub(super) fn verify_rows(
        &mut self,
        ids: &[u32],
        picks: &mut [u32],
    ) -> Result<(), SessionError> {
        if let Some(f) = self.poisoned {
            return Err(SessionError::Poisoned(f));
        }
        self.check_uncommitted()?;
        self.verify_serves()?;
        let m = ids.len();
        let max_m = VERIFY_ROWS.min(self.checked.taps.saturating_sub(1));
        if !(2..=max_m).contains(&m) || picks.len() != m {
            return Err(refuse(format!(
                "a verify of {m} ids into {} picks; inkling2 verify takes 2 to {max_m}",
                picks.len()
            )));
        }
        let end = self.pass_ready(ids)?;
        let from = self.pos;
        if self.verify_ids.is_none() {
            let residency = self
                .stream
                .residency()
                .ok_or_else(|| refuse("the stream has no residency set"))?;
            let staged = residency.stage();
            let buf = Alloc::new(&self.device, &staged).buffer(Elems(VERIFY_ROWS))?;
            staged.commit();
            self.verify_ids = Some(buf);
        }
        if self.saved_rings.is_empty() {
            self.saved_rings = self
                .arena
                .visits
                .iter()
                .map(|vb| vec![0.0f32; vb.ring.pages().len().get()])
                .collect();
        }
        self.stream.sync()?;
        // Snapshot each visit's conv ring (`taps - 1` rows) into the reusable buffer so partial
        // commit can restore rejected slots `(from + accepted .. from + m) % (taps - 1)`.
        for (vb, saved) in self.arena.visits.iter().zip(&mut self.saved_rings) {
            // SAFETY: stream was synced above and `&mut self` excludes concurrent writes.
            saved.copy_from_slice(unsafe { vb.ring.pages().as_slice() });
        }
        self.logits_fresh = false;
        self.headless = true;
        let verify_ids = self
            .verify_ids
            .as_mut()
            .expect("verify_ids allocated above");
        let mut pass = Pass {
            c: &self.checked,
            a: &mut self.arena,
            p: &mut self.rows,
            k: &self.kernels,
            stream: &self.stream,
            images: &[],
        };
        let ran = pass
            .run_verify(ids, from, verify_ids, picks)
            .map(|count| (0, count));
        self.pass_done(ran, end, false)?;
        self.pending = Some(PendingVerify { from, m });
        Ok(())
    }

    /// Commit the first `accepted` (`1..=m`) rows of the pending speculative verify, restoring
    /// rejected conv-ring slots back to their pre-verify values.
    pub(super) fn commit_rows(&mut self, accepted: usize) -> Result<(), SessionError> {
        let Some(p) = &self.pending else {
            return Err(refuse(format!(
                "a commit of {accepted} rows at position {}: no verify waits for its commit",
                self.pos
            )));
        };
        if accepted == 0 || accepted > p.m {
            return Err(refuse(format!(
                "a commit of {accepted} rows for a verify of {} rows at position {}",
                p.m, p.from
            )));
        }
        let p = self.pending.take().expect("checked above");
        if accepted < p.m {
            let ring_rows = self.checked.taps - 1;
            self.stream.sync()?;
            for (vb, saved) in self.arena.visits.iter_mut().zip(&self.saved_rings) {
                // SAFETY: stream was synced above and `&mut self` holds exclusive access.
                let ring = unsafe { vb.ring.pages_mut().as_mut_slice() };
                restore_rejected_ring_slots(
                    ring,
                    saved,
                    p.from as usize,
                    accepted,
                    p.m,
                    ring_rows,
                    CONV_CHANNELS,
                );
            }
        }
        self.pos = p.from + u32::try_from(accepted).expect("accepted fits u32");
        self.headless = true;
        self.logits_fresh = false;
        Ok(())
    }

    /// The last step's logits over the cut, after the epilogue (the scale and
    /// the soft cap, which leave the pick unmoved).
    ///
    /// # Errors
    /// No step has run since the open, the reset or the cut.
    pub fn logits_row(&mut self) -> Result<&[f32], SessionError> {
        self.check_uncommitted()?;
        if self.pos == 0 {
            return Err(refuse("the logits of no step"));
        }
        if self.headless {
            return Err(refuse(
                "the logits of a call that ran no head (a pass without one, or a cut)",
            ));
        }
        if !self.logits_fresh {
            // SAFETY: the last step or pass settled before returning, and
            // `&mut self` prevents concurrent device writes to `logits`.
            let src = unsafe { self.arena.scratch.logits.pages().as_slice() };
            let cap = self.checked.softcap;
            let scale = self.logit_scale;
            if cap > 0.0 {
                for (dst, &x) in self.logits.iter_mut().zip(src) {
                    *dst = (x * scale / cap).tanh() * cap;
                }
            } else if scale != 1.0 {
                for (dst, &x) in self.logits.iter_mut().zip(src) {
                    *dst = x * scale;
                }
            } else {
                self.logits.copy_from_slice(src);
            }
            self.logits_fresh = true;
        }
        Ok(&self.logits)
    }

    /// Empty caches at position 0, the fault word clean, every checkpoint
    /// and every image dropped.
    ///
    /// # Errors
    /// The device's error.
    pub fn reset(&mut self) -> Result<(), SessionError> {
        self.arena.faults.clear(&self.stream)?;
        if let Some(m) = self.media.as_mut() {
            m.reset().map_err(refuse)?;
        }
        self.checkpoints.clear();
        self.poisoned = None;
        self.pending = None;
        self.pos = 0;
        self.logits_fresh = false;
        self.headless = false;
        Ok(())
    }

    /// The positions a prompt call from `from` to `to` takes a checkpoint at:
    /// its start when the session stands past 0, every [`CHECKPOINT_EVERY`]
    /// inside, and its end.
    #[must_use]
    pub fn checkpoint_marks(&self, from: u32, to: u32) -> Vec<u32> {
        self.checkpoints.marks(from, to)
    }

    /// The checkpoints' positions, ascending.
    #[must_use]
    pub fn checkpoint_positions(&self) -> Vec<u32> {
        self.checkpoints.positions()
    }

    /// The bytes one checkpoint copies.
    #[must_use]
    pub fn checkpoint_bytes(&self) -> u64 {
        self.checkpoints.point_bytes()
    }

    /// The checkpoints the budget holds.
    #[must_use]
    pub fn checkpoint_capacity(&self) -> usize {
        self.checkpoints.capacity()
    }

    /// The spacing of a prompt call's inner checkpoints.
    #[must_use]
    pub fn checkpoint_every(&self) -> u32 {
        self.checkpoints.every()
    }

    /// What a cut to at most `n` keeps of the position the session stands at:
    /// the position itself, 0, or the nearest checkpoint below, held outside
    /// every image ([`SeqMedia::kept`]).
    #[must_use]
    pub fn kept(&self, n: u32) -> Kept {
        match &self.media {
            None => self.checkpoints.kept(n, self.pos),
            Some(m) => m.kept(n, |k| self.checkpoints.kept(k, self.pos)),
        }
    }

    /// The positions a cut to `n` keeps ([`Session::kept`]).
    #[must_use]
    pub fn keepable(&self, n: u32) -> u32 {
        self.kept(n).at
    }

    /// A checkpoint at the position the session stands at: each visit's conv
    /// ring whole and, where [`Checked::checkpoint_stores`] names them, a
    /// windowed visit's K and V rows of the keys the next position reads
    /// below it, a head's rows one run or two of its ring. The stream is
    /// waited out first (a step's and a pass's fault read already did).
    /// Refused while the session is poisoned.
    ///
    /// # Errors
    /// The poison, the device's error, or the checkpoints' refusal by name.
    pub fn checkpoint(&mut self) -> Result<(), SessionError> {
        if let Some(f) = self.poisoned {
            return Err(SessionError::Poisoned(f));
        }
        self.check_uncommitted()?;
        self.stream.sync()?;
        let at = self.pos;
        let window = self.window_ranges(at);
        let stores = self.checked.checkpoint_stores().len();
        let mut src: Vec<Src<'_>> = Vec::with_capacity(stores);
        for (v, bufs) in self.checked.visits.iter().zip(&self.arena.visits) {
            // SAFETY: the stream is idle (synced above), and the arena's
            // device work and host writes all go through `&mut self`, which
            // this borrow holds until the take below has copied the pages:
            // nothing writes them while they are read.
            let (ring, planes) = unsafe {
                (
                    bufs.ring.pages().as_slice(),
                    [
                        bufs.cache_k.pages().as_slice(),
                        bufs.cache_v.pages().as_slice(),
                    ],
                )
            };
            src.push(Src::F32(vec![ring]));
            if let (true, Some(ranges)) = (v.windowed, &window) {
                for pages in planes {
                    let runs = ranges
                        .iter()
                        .map(|r| {
                            pages.get(r.clone()).ok_or_else(|| {
                                refuse(format!("a window copy of rows {r:?} lies past its plane"))
                            })
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    src.push(Src::U16(runs));
                }
            }
        }
        self.checkpoints
            .take_runs(at, &src)
            .map_err(checkpoint_error)
    }

    /// The element ranges of a windowed visit's plane a point at `at` copies
    /// and a restore writes back, every key head's in order: none when the
    /// planes hold a row a position ([`Checked::checkpoint_stores`]).
    fn window_ranges(&self, at: u32) -> Option<Vec<Range<usize>>> {
        let c = &self.checked;
        if c.ring_rows >= c.ctx {
            return None;
        }
        Some(window_element_ranges(c.ring_rows, c.window, at))
    }

    /// Take back the positions from `n` on. A cut to 0 resets; a cut to the
    /// position does nothing; a cut to a checkpoint copies its stores back
    /// over each visit's conv ring and a windowed visit's window rows, and
    /// stands at `n`: the windowless planes hold every position below it, and
    /// the next call writes the rows past it before it reads them. Any other
    /// `n` is the ledger's refusal, by name, the position and every store as
    /// they were. A copy back that fails partway resets the session before
    /// the error returns. Refused while the session is poisoned. A session
    /// that takes images refuses a cut strictly inside one by name and drops
    /// the ones it holds from `n` on, a cut to the position it stands at
    /// included (the way out of a call that began and was not fed).
    ///
    /// # Errors
    /// The poison, the ledger's refusal, or the device's error.
    pub fn cut(&mut self, n: u32) -> Result<(), SessionError> {
        if let Some(f) = self.poisoned {
            return Err(SessionError::Poisoned(f));
        }
        self.check_uncommitted()?;
        if n == 0 {
            return self.reset();
        }
        if n == self.pos {
            return self.drop_images_from(n);
        }
        if let Some(m) = &self.media {
            m.refuse_inside("a cut", n).map_err(refuse)?;
        }
        self.stream.sync()?;
        let window = self.window_ranges(n);
        let mut dst: Vec<Dst<'_>> = Vec::new();
        for (v, bufs) in self.checked.visits.iter().zip(self.arena.visits.iter_mut()) {
            let whole = 0..bufs.ring.pages().len().get();
            dst.push(Dst::F32(&mut bufs.ring, vec![whole]));
            if let (true, Some(ranges)) = (v.windowed, &window) {
                dst.push(Dst::U16(&mut bufs.cache_k, ranges.clone()));
                dst.push(Dst::U16(&mut bufs.cache_v, ranges.clone()));
            }
        }
        match self.checkpoints.cut_runs(n, self.pos, &mut dst) {
            Ok(()) => {}
            // A copy that stopped midway leaves some visits at `n` and the
            // rest where they were: reset, so no step runs on mixed state.
            Err(e @ checkpoint::Error::Device(_)) => {
                let e = checkpoint_error(e);
                return Err(match self.reset() {
                    Ok(()) => e,
                    Err(r) => refuse(format!("{e}; and the reset after it failed: {r}")),
                });
            }
            Err(e) => return Err(checkpoint_error(e)),
        }
        self.pos = n;
        self.logits_fresh = false;
        self.headless = true;
        self.drop_images_from(n)
    }
}

/// Restore only the conv-ring slots overwritten by rejected verify tokens
/// (`t in accepted..m`) from the pre-verify snapshot `saved`. Because `m <= ring_rows`,
/// every slot `(from + t) % ring_rows` for `0..m` is distinct, so accepted slots
/// (`0..accepted`) stay intact while rejected slots revert bit-for-bit to their pre-verify values.
fn restore_rejected_ring_slots(
    ring: &mut [f32],
    saved: &[f32],
    from: usize,
    accepted: usize,
    m: usize,
    ring_rows: usize,
    channels: usize,
) {
    for t in accepted..m {
        let slot = (from + t) % ring_rows;
        let start = slot * channels;
        let end = start + channels;
        ring[start..end].copy_from_slice(&saved[start..end]);
    }
}

/// The checkpoints' error in the session's words: the device's as it is,
/// every other by name.
fn checkpoint_error(e: checkpoint::Error) -> SessionError {
    match e {
        checkpoint::Error::Device(e) => SessionError::Device(e),
        other => refuse(other.to_string()),
    }
}

#[cfg(test)]
mod verify_tests {
    use super::restore_rejected_ring_slots;

    #[test]
    fn restore_rejected_ring_slots_keeps_accepted_and_reverts_rejected_exact() {
        let ring_rows = 3;
        let ch = 4;
        for from in 0..9usize {
            for m in 2..=ring_rows {
                for accepted in 1..=m {
                    // Pre-verify ring holds predecessor positions `from - ring_rows .. from`.
                    let mut saved = vec![0.0f32; ring_rows * ch];
                    for back in 1..=ring_rows {
                        let p = from + ring_rows - back; // unique tag per pre-verify slot
                        let slot = p % ring_rows;
                        saved[slot * ch..(slot + 1) * ch].fill(100.0 + p as f32);
                    }
                    // Simulate `conv_res` writing tokens `from .. from + m`.
                    let mut ring = saved.clone();
                    for t in 0..m {
                        let slot = (from + t) % ring_rows;
                        ring[slot * ch..(slot + 1) * ch].fill(1000.0 + (from + t) as f32);
                    }
                    restore_rejected_ring_slots(
                        &mut ring, &saved, from, accepted, m, ring_rows, ch,
                    );

                    // Accepted slots keep their new verify values; every other slot equals `saved`.
                    let mut expected = saved.clone();
                    for t in 0..accepted {
                        let slot = (from + t) % ring_rows;
                        expected[slot * ch..(slot + 1) * ch].fill(1000.0 + (from + t) as f32);
                    }
                    assert_eq!(ring, expected, "from={from} m={m} accepted={accepted}");
                }
            }
        }
    }
}
