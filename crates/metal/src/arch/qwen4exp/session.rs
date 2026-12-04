//! Qwen4 (`qwen4exp`) Metal session: owns the device, pipelines, residency set,
//! arena, KV/recurrent checkpoints, and generation state.

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;
use std::sync::Arc;

use bloomery_device::fault::{Fault, FaultWord};
use bloomery_device::{DeviceError, Elems, Stream};
use engram::hash::History;
use gguf::Split;
use model_hf::ModelFile;
use runtime::prompt::PrefillMode;
use runtime::seqstate::Kept;

use super::arena::{Arena, MixerBufs};
use super::check::{Checked, PASS_ROWS, Refusal, WHAT, check};
use super::ops;
use super::plan::File;
use crate::agent::fit::{Judged, room_at_open};
use crate::checkpoint::{self, Checkpoints, Dst, Src};
use crate::device::MetalDevice;
use crate::instance::{Instance, QWEN4_35B_A3B};
use crate::kernels::Kernels;
use crate::library::Library;
use crate::residency::Alloc;
use crate::session::clock::Stepped;
use crate::session::pass::{PassOut, Passed};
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
    checked: Checked,
    kernels: Kernels,
    stream: MetalStream,
    arena: Arena,
    pipelines: u64,
    pos: u32,
    poisoned: Option<Fault>,
    headless: bool,
    prefill: PrefillMode,
    logits_host: Vec<f32>,
    logits_fresh: bool,
    checkpoints: Checkpoints,
    ple_histories: BTreeMap<u32, History>,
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

        let vocab = checked.vocab;
        Ok(Self {
            checked,
            kernels,
            stream,
            arena,
            pipelines,
            pos: 0,
            poisoned: None,
            headless: false,
            prefill: PrefillMode::Batch,
            logits_host: vec![0.0f32; vocab],
            logits_fresh: false,
            checkpoints,
            ple_histories: BTreeMap::new(),
        })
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

    pub fn step(&mut self, id: u32) -> Result<u32, SessionError> {
        Ok(self.step_counted(id)?.id)
    }

    pub fn step_counted(&mut self, id: u32) -> Result<Stepped, SessionError> {
        if let Some(f) = self.poisoned {
            return Err(SessionError::Poisoned(f));
        }
        if self.pos as usize >= self.checked.ctx {
            return Err(refuse(format!(
                "position {} reaches ctx {}",
                self.pos, self.checked.ctx
            )));
        }
        self.logits_fresh = false;
        self.headless = false;
        let res = ops::run_tokens(
            &self.checked,
            &mut self.arena,
            &self.kernels,
            &self.stream,
            &[id],
            self.pos,
            true,
        );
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
        self.logits_fresh = false;
        let res = ops::run_tokens(
            &self.checked,
            &mut self.arena,
            &self.kernels,
            &self.stream,
            ids,
            self.pos,
            want_head,
        );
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
        if self.pos == 0 {
            return Err(refuse("the logits of no step"));
        }
        if self.headless {
            return Err(refuse(
                "the logits of a call that ran no head (a pass without one, or a cut)",
            ));
        }
        if !self.logits_fresh {
            self.arena
                .scratch
                .logits
                .pages()
                .read_at(Elems(0), &mut self.logits_host)?;
            self.logits_fresh = true;
        }
        Ok(&self.logits_host)
    }

    pub fn checkpoint_marks(&self, from: u32, to: u32) -> Vec<u32> {
        self.checkpoints.marks(from, to)
    }

    pub fn checkpoint_positions(&self) -> Vec<u32> {
        self.checkpoints.positions()
    }

    pub fn kept(&self, n: u32) -> Kept {
        self.checkpoints.kept(n, self.pos)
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
        Ok(())
    }

    /// Roll back to position `n` (0, current `self.pos`, or a checkpoint position),
    /// restoring all recurrent/ring stores and PLE history while reusing the cached
    /// QSA KV planes for positions `0..n`.
    pub fn cut(&mut self, n: u32) -> Result<(), SessionError> {
        if let Some(f) = self.poisoned {
            return Err(SessionError::Poisoned(f));
        }
        if n == 0 {
            return self.reset();
        }
        if n == self.pos {
            return Ok(());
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
        self.pos = n;
        self.logits_fresh = false;
        self.headless = true;
        Ok(())
    }

    pub fn reset(&mut self) -> Result<(), SessionError> {
        self.arena.scratch.fault.clear(&self.stream)?;
        self.arena.reset()?;
        self.checkpoints.clear();
        self.ple_histories.clear();
        self.poisoned = None;
        self.pos = 0;
        self.logits_fresh = false;
        self.headless = false;
        Ok(())
    }
}
