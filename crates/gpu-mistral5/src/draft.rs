//! The next-token draft of Mistral 5 on the card: the file's one next-token block (`blk.{n_trunk}`,
//! the reference's `mtp.py`) run beside the trunk, its drafts verified by the trunk's pass
//! ([`Body::verify`]).
//!
//! A row of the draft at position `p` reads the token after `p` and the trunk's readout row at `p`
//! (the final-normed row the head reads): `x = eh_proj([enorm(embed(t_{p+1})) | hnorm(h_p)])`
//! (the common input pack, [`MtpKernels::enqueue_mtp_input`], or for a few rows of Nano's width its lane
//! form, [`crate::wide::WideKernels::enqueue_pack`]), then one block of the crate's block
//! program on one plain stream (a reader of factor 1, a writer of factors 1 and 1, so
//! `x <- x + update`): the attention norm and its own DSA mixer and cache, the FFN norm, the shortcut
//! pre-norm of the block's input feeding the routed experts (all 512 on the card; a header whose
//! `mtp.shortcut_moe` is false, the Flash's, has no such norm and feeds them the FFN row), the shared
//! expert on the FFN row, then the readout's norm (`nextn.shared_head_norm`); its output `g_p` is the
//! hidden of the next draft step, and the shared head over it drafts `t_{p+2}`. The reference pairs
//! the target's hidden at `p` with the token at `p + 1` (`target_dependent_ar/speculator.py`:
//! "The output hidden state at position P and the token id at P+1 are used to draft the token at
//! P+2") and feeds the block's own output to the next step (the model returns one tensor).
//!
//! The draft's cache holds a row for every position the trunk ran: a prompt's units run the draft
//! over their rows after the trunk's pass ([`Body::prompt`]; a unit's last row pairs with the next
//! unit's first id, the prompt's last row with the token the prompt's head picks, so it waits for
//! the first draft); a window refreshes the rows its verify kept with the trunk's readout rows,
//! drafts the first token off the last of them, then takes its own steps ([`Body::draft`]). A
//! position's row is written again by the next refresh, so the steps past the kept rows leave
//! nothing behind.
//!
//! The block's tensors come from a [`DraftSource`] ([`draft_source`]): a checkpoint folder's own
//! files, read in place through the folder's part source as the trunk's placed load reads them (the
//! routed stacks' MXFP4 planes made into the card's blocks as they are staged, no copy of the folder
//! written), or a GGUF file that holds the block whole (the model's own split, or the draft file
//! `generate_mistral5 --write-draft` writes, which the lookup of a `.gguf` path finds under
//! `$BLOOMERY_DATA/derived`). Both give the card the same bytes.

use bloomery_gpu::checkpoint::saved::Spans;
use bloomery_gpu::draft::DraftHead;
use bloomery_gpu::head::{Head, HeadNorm};
use bloomery_gpu::host::swap::BoundaryAt;
use bloomery_gpu::joined::Joins;
use bloomery_gpu::model::{HostServed, StepMode};
use bloomery_gpu::mtp::{MtpInputArgs, MtpKernels};
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{
    Branch, Gpu, GpuError, GpuModel, Graph, PinnedStage, Pitched, dtod_2d, to_host,
};
use cuda_core::{CudaStream, DeviceBuffer};
use gguf::{GgmlType, Split};
use model::arch::mistral5::hparams::Hparams;
use model::arch::mistral5::names;
use model::arch::mistral5::place::{DRAFT_POS_BYTES, DRAFT_ROWS, PASS_SCORE_ROW};
use model::part::{Filtered, Source, Take};
use model_hf::arch::mistral5::Checkpoint as Mistral5Folder;
use model_hf::folder::{self, Ask};
use model_hf::part::Checkpoint;
use std::convert::Infallible;
use std::path::{Path, PathBuf};

use super::placed::HostEmbed;
use super::{Body, card_of};
use crate::block::{BlockIn, FfnIn, FfnSites, MoeSites, Program, ReaderIn, WriterIn};
use crate::body::card_space;
use crate::draft_rows::RowHead;
use crate::lin::GEMV_COLS;
use crate::mixer::{Dims, LayerIn, MixerCall, Mixers, WordsAt, attn_qkv, gdp_shape, indexer_kw};
use crate::moe::{MoeSpec, N_EXPERT};
use crate::wide::{Pack, WideSpec, in_lanes};

#[path = "bulk_draft.rs"]
mod bulk;

/// What this file's errors name.
const WHAT: &str = "mistral5::Draft";

/// The factors of a one-stream wide residual that is the draft's plain `x <- x + update`: every
/// read, write and keep factor 1.
const PLAIN: [f32; 1] = [1.0];

/// What one pass of the draft reads and leaves ([`Draft::rows`]).
struct Pass<'a> {
    /// The id after each row's position.
    tokens: &'a [u32],
    /// Whether the head runs over the last row.
    head: bool,
    /// Whether a captured pass may stand for the launches.
    replay: bool,
}

/// A gate's FAIL-first: a defect of the draft's inputs, each of which the draft's clauses must
/// turn red.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mutant {
    /// Each draft row reads the trunk's readout row of the position before its own.
    HiddenRow,
    /// The input pack's two norms with gains of one (`enorm`, `hnorm` dropped).
    NoInputNorms,
    /// A draft step past the first reads the trunk's last kept row again, not the draft's output.
    TrunkDepth,
    /// A pass of several rows launches the captured pass of one row fewer.
    ShortReplay,
}

/// The draft block on the card and its sequence state.
pub struct Draft {
    w: Weights,
    prog: Program,
    mixers: Mixers,
    k: MtpKernels,
    stage: PinnedStage<u32>,
    emb: DeviceBuffer<f32>,
    hid: DeviceBuffer<f32>,
    pack: DeviceBuffer<f32>,
    x: DeviceBuffer<f32>,
    enorm: DeviceBuffer<f32>,
    hnorm: DeviceBuffer<f32>,
    ones: DeviceBuffer<f32>,
    head: Head,
    /// The head over the listed rows of the vocabulary; `None` for a vocabulary shorter than a list.
    row_head: Option<RowHead>,
    /// The head a draft's id comes from.
    head_of: DraftHead,
    /// The stream the block's mixer and shared expert run on beside its experts.
    branch: Branch,
    /// The launches of a pass of `i + 1` rows with the head `replay_head`, captured
    /// ([`Draft::capture`]); a pass past them is enqueued launch by launch.
    replays: Vec<Graph>,
    replay_head: DraftHead,
    /// Every pass launch by launch, a gate's arm ([`Draft::set_eager`]).
    eager: bool,
    eh_proj: String,
    dim: usize,
    eps: f32,
    mutant: Option<Mutant>,
}

/// Where the draft block's tensors are read from ([`draft_source`], [`draft_source_file`]).
pub struct DraftSource {
    read: Read,
    /// The folder or file the block is read from, as a refusal and a log line name it.
    from: String,
}

enum Read {
    /// A GGUF file that holds the block's tensors whole (and, for a model's own split, the
    /// trunk's).
    File(Split),
    /// A checkpoint folder's part source, which makes the block's tensors in the card's types as
    /// they are read; `n_trunk` is the block's index in the folder's header.
    Folder { source: Checkpoint, n_trunk: usize },
}

impl DraftSource {
    /// The source as a log line names it.
    #[must_use]
    pub fn describe(&self) -> String {
        match &self.read {
            Read::File(_) => format!("the file {}", self.from),
            Read::Folder { .. } => format!("the folder {} (read in place)", self.from),
        }
    }

    /// Whether the block is read from a checkpoint folder's own files, with no file written of it.
    #[must_use]
    pub fn in_place(&self) -> bool {
        matches!(self.read, Read::Folder { .. })
    }

    /// Refused by name unless the source holds exactly the block `hp` describes: every tensor
    /// of it, of the header's dims, and none beside.
    fn check(&self, hp: &Hparams) -> Result<(), GpuError> {
        let want = block_tensors(hp);
        match &self.read {
            Read::File(split) => {
                let prefix = format!("blk.{}.", hp.n_trunk);
                let held: Vec<(String, Vec<u64>)> = split
                    .iter_tensors()
                    .filter(|(_, t)| t.name.starts_with(&prefix))
                    .map(|(_, t)| (t.name.clone(), t.dims.clone()))
                    .collect();
                check_block(&self.from, &want, &held)
            }
            Read::Folder { n_trunk, .. } if *n_trunk != hp.n_trunk => Err(GpuError::shape(
                WHAT,
                format!(
                    "{}: its next-token block is blk.{n_trunk}, the trunk's header puts it at \
                     blk.{}",
                    self.from, hp.n_trunk
                ),
            )),
            // A folder's block was checked against its own header when the source was made.
            Read::Folder { .. } => Ok(()),
        }
    }

    /// The block's tensors (the names that start with `prefix`) on the card, each in the card
    /// format [`card_of`] gives it: a file's by [`Weights::load_where_as`], a folder's by the one
    /// load of a part source ([`bloomery_gpu::parts::load`]), whole.
    fn load(&self, stream: &CudaStream, prefix: &str) -> Result<Weights, GpuError> {
        match &self.read {
            Read::File(split) => {
                Weights::load_where_as(stream, split, |n| n.starts_with(prefix), &card_of)
            }
            Read::Folder { source, .. } => {
                let blocks = Filtered {
                    source,
                    keep: |n: &str| n.starts_with(prefix),
                };
                bloomery_gpu::parts::load(
                    stream,
                    &blocks,
                    |_, _, _| Ok::<_, Infallible>(Take::Whole),
                    card_of,
                    false,
                )
            }
        }
    }
}

/// The draft block of the model at `model_path`, `None` when it holds none. A checkpoint folder:
/// its next-token block read in place from the folder's own files (the part source of the trunk's
/// load, asked as `ask`, the trunk's own ask, so the block has the types the plan counted; it is
/// checked against the folder's header here, before any card byte is touched).
/// A `.gguf` file: its own `blk.{n_trunk}` when it holds one, else the derived draft file
/// (`$BLOOMERY_DATA/derived/<file name>.draft.gguf`, `generate_mistral5 --write-draft`) when that
/// is there. Refused by name: a folder or file that cannot be opened as this family's, and a block
/// with a tensor missing, of other dims than the header gives it, or that the part source makes in
/// another type or size than the header states.
pub fn draft_source(model_path: &Path, ask: Ask) -> Result<Option<DraftSource>, GpuError> {
    let from = model_path.display().to_string();
    if model_path.extension().is_some_and(|e| e == "gguf") {
        let split = Split::open(model_path)?;
        let hp = Hparams::read(&split).map_err(|e| GpuError::plan(WHAT, format!("{from}: {e}")))?;
        if hp.n_nextn == 1 {
            let source = DraftSource {
                read: Read::File(split),
                from,
            };
            source.check(&hp)?;
            return Ok(Some(source));
        }
        return match derived_file(model_path).filter(|f| f.is_file()) {
            Some(f) => draft_source_file(&f).map(Some),
            None => Ok(None),
        };
    }
    let opened = folder::open_untokenized::<Mistral5Folder>(model_path, ask)
        .map_err(|e| GpuError::plan(WHAT, format!("{from}: {e}")))?;
    let hp = Hparams::read(&opened.header)
        .map_err(|e| GpuError::plan(WHAT, format!("{from}: header: {e}")))?;
    if hp.n_nextn == 0 {
        return Ok(None);
    }
    let prefix = format!("blk.{}.", hp.n_trunk);
    let held = made_block(&from, &opened.source, &opened.header, &prefix)?;
    check_block(&from, &block_tensors(&hp), &held)?;
    Ok(Some(DraftSource {
        read: Read::Folder {
            source: opened.source,
            n_trunk: hp.n_trunk,
        },
        from,
    }))
}

/// A GGUF file that holds the next-token block whole, with no other tensor needed: the draft file
/// `generate_mistral5 --write-draft` writes, or a model's own split. [`Body::arm_draft`] checks its
/// block against the trunk's header.
pub fn draft_source_file(path: &Path) -> Result<DraftSource, GpuError> {
    Ok(DraftSource {
        read: Read::File(Split::open(path)?),
        from: path.display().to_string(),
    })
}

/// The derived draft file of the model at `path` (`tools/ref/mistral5/draft-file.sh`): under
/// `$BLOOMERY_DATA`, `None` with it unset.
fn derived_file(path: &Path) -> Option<PathBuf> {
    derived_in(std::env::var_os("BLOOMERY_DATA"), path)
}

/// [`derived_file`] for the data directory `data`.
fn derived_in(data: Option<std::ffi::OsString>, path: &Path) -> Option<PathBuf> {
    let name = path.file_name()?.to_string_lossy();
    Some(
        Path::new(&data?)
            .join("derived")
            .join(format!("{name}.draft.gguf")),
    )
}

/// The block's tensors (`prefix`) as `source` makes them for the card, each the header's: its
/// name and ggml dims. Refused by name: a tensor the header does not hold, or that the source
/// makes in another type (the header's `MXFP4_ROWS` planes made as ggml's `MXFP4` blocks are the
/// one change a card load makes) or another size than the header states.
fn made_block(
    from: &str,
    source: &Checkpoint,
    header: &Split,
    prefix: &str,
) -> Result<Vec<(String, Vec<u64>)>, GpuError> {
    let planned = source
        .plan(|name, _, _| {
            Ok::<_, Infallible>(if name.starts_with(prefix) {
                Take::Whole
            } else {
                Take::Skip
            })
        })
        .map_err(|e| GpuError::plan(WHAT, format!("{from}: the part source's plan: {e}")))?;
    let mut out = Vec::with_capacity(planned.len());
    for p in planned {
        let made = &p.info;
        let Some((_, stated)) = header.find(&made.name) else {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{from}: {} is made by the part source and in no header entry",
                    made.name
                ),
            ));
        };
        let same_type = stated.ty == made.ty
            || (stated.ty == GgmlType::MXFP4_ROWS && made.ty == GgmlType::MXFP4);
        if !same_type || stated.dims != made.dims || stated.nbytes != made.nbytes {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{from}: {}: the header states {} {:?} ({} B), the part source makes {} {:?} \
                     ({} B)",
                    made.name,
                    stated.ty,
                    stated.dims,
                    stated.nbytes,
                    made.ty,
                    made.dims,
                    made.nbytes
                ),
            ));
        }
        out.push((made.name.clone(), made.dims.clone()));
    }
    Ok(out)
}

/// Every tensor of the next-token block `hp` describes, with its ggml dims.
fn block_tensors(hp: &Hparams) -> Vec<(String, Vec<u64>)> {
    let prefix = format!("blk.{}.", hp.n_trunk);
    hp.tensors()
        .into_iter()
        .filter(|(name, _)| name.starts_with(&prefix))
        .collect()
}

/// Refused by name unless `held` is `want`: a tensor missing, one of other dims, one beside.
fn check_block(
    from: &str,
    want: &[(String, Vec<u64>)],
    held: &[(String, Vec<u64>)],
) -> Result<(), GpuError> {
    for (name, dims) in want {
        match held.iter().find(|(n, _)| n == name) {
            None => {
                return Err(GpuError::shape(
                    WHAT,
                    format!("{from}: the next-token block's {name} is missing"),
                ));
            }
            Some((_, have)) if have != dims => {
                return Err(GpuError::shape(
                    WHAT,
                    format!("{from}: {name} has dims {have:?}, the header's keys give {dims:?}"),
                ));
            }
            Some(_) => {}
        }
    }
    if let Some((name, _)) = held.iter().find(|(n, _)| !want.iter().any(|(w, _)| w == n)) {
        return Err(GpuError::shape(
            WHAT,
            format!("{from}: {name} is no tensor of the next-token block"),
        ));
    }
    Ok(())
}

/// The name of stem `stem` of the next-token block `b`.
fn nb(b: usize, stem: &str) -> String {
    names::block_tensor(b, stem)
}

impl Draft {
    /// The card bytes the draft holds: its weights, its block program's rows, its cache and the
    /// pass's rows, its input rows and its head.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.w.resident_bytes()
            + self.prog.bytes()
            + self.mixers.bytes()
            + [
                &self.emb,
                &self.hid,
                &self.pack,
                &self.x,
                &self.enorm,
                &self.hnorm,
                &self.ones,
            ]
            .iter()
            .map(|b| b.num_bytes())
            .sum::<usize>()
            + self.head.resident_bytes()
            + self.row_head.as_ref().map_or(0, RowHead::bytes)
    }

    /// The ids a trunk pass reads: those the listed head may propose from the next draft on.
    pub(super) fn note(&mut self, ids: &[u32]) {
        if let Some(h) = self.row_head.as_mut() {
            h.note(ids);
        }
    }

    /// The head the draft scores with ([`Draft::set_head`]).
    #[must_use]
    pub fn head(&self) -> DraftHead {
        self.head_of
    }

    /// The head the next drafts' ids come from: the listed rows (the load's, where it opened a list)
    /// or the whole vocabulary, whose logits [`Draft::read_last`] reads. Refused by name: the listed
    /// rows on a draft that opened none.
    pub fn set_head(&mut self, head: DraftHead) -> Result<(), GpuError> {
        head.check_opened(WHAT, self.row_head.is_some())?;
        self.head_of = head;
        Ok(())
    }

    /// What a sequence state copies of the draft ([`crate::seq`]): its attention block's rows of the
    /// positions below `n` ([`Mixers::lend`]). Refused by name if its block keeps a recurrent state,
    /// which this form would leave out.
    pub(crate) fn lend(&mut self, n: usize) -> Result<Vec<Spans<'_>>, GpuError> {
        let (rows, recurrent) = self.mixers.lend(n)?;
        if !recurrent.is_empty() {
            return Err(GpuError::shape(
                WHAT,
                "a next-token block with a recurrent state: a sequence state carries its rows alone",
            ));
        }
        Ok(rows)
    }

    /// The rows of the last `k` of `n` positions zeroed ([`Mixers::clear_rows`]): the last one waits
    /// for the token after it, so a state put back holds whatever row stood there when it was taken.
    pub(crate) fn clear_last(
        &mut self,
        stream: &CudaStream,
        (n, k): (usize, usize),
    ) -> Result<(), GpuError> {
        self.mixers.clear_rows(stream, n.saturating_sub(k)..n)
    }

    /// The listed head: the ids it may propose, and its last id with that id's probability among
    /// them (a gate's read). `None` on a draft that opened no list.
    pub fn row_head(&self) -> Option<&RowHead> {
        self.row_head.as_ref()
    }

    /// The draft over `tokens.len()` rows from position `pos`: row `i` reads `tokens[i]` and the
    /// hidden row `hidden.1 + i` of `hidden.0` (the hidden row of a step past the first is the
    /// draft's own output, copied to row 0 of its rows first). With `head`, the shared head over
    /// the last row, whose argmax [`Draft::token`] reads. The embedding rows come from the host's
    /// table (`embed`). The launches are a replay where `replay` allows one and a pass of these rows
    /// is captured ([`Draft::capture`]). Nothing here waits for the card.
    fn rows(
        &mut self,
        (gpu, w_head): (&Gpu, &Weights),
        embed: &mut HostEmbed,
        hidden: (Option<&DeviceBuffer<f32>>, usize),
        pos: u32,
        Pass {
            tokens,
            head,
            replay,
        }: Pass<'_>,
    ) -> Result<(), GpuError> {
        let m = tokens.len();
        let d = self.dim;
        let stream = gpu.stream();
        if m == 0 || m > DRAFT_ROWS {
            return Err(GpuError::shape(
                WHAT,
                format!("a draft pass of {m} rows: 1 ..= {DRAFT_ROWS}"),
            ));
        }
        embed.upload(stream, tokens, &mut self.emb)?;
        if let (Some(src), at) = hidden {
            let rows = |n: usize| Pitched {
                width: d * 4,
                rows: n,
                dev_pitch: d * 4,
                host_pitch: d * 4,
            };
            match (self.mutant, at) {
                // The defect's pairing: each row the hidden row of the position before; a row
                // with none before it in the trunk's pass keeps its own.
                (Some(Mutant::HiddenRow), 0) => {
                    dtod_2d(stream, (src, 0), (&mut self.hid, 0), rows(1))?;
                    if m > 1 {
                        dtod_2d(stream, (src, 0), (&mut self.hid, d * 4), rows(m - 1))?;
                    }
                }
                (Some(Mutant::HiddenRow), at) => {
                    dtod_2d(stream, (src, (at - 1) * d * 4), (&mut self.hid, 0), rows(m))?;
                }
                (_, at) => dtod_2d(stream, (src, at * d * 4), (&mut self.hid, 0), rows(m))?,
            }
        }
        let len = WordsAt { cap: DRAFT_ROWS }.total();
        let host = self.stage.host_mut()?;
        self.mixers.fill_words(tokens, pos, &mut host[..len])?;
        self.stage
            .upload_into(stream, self.mixers.words_mut(), len)?;
        if let (true, Some(rows)) = (head, self.row_head.as_mut()) {
            rows.upload_noted(stream)?;
        }
        self.prog.begin(gpu, m)?;
        let same = replay && head && self.head_of == self.replay_head && !self.eager;
        let captured = match self.mutant {
            None => Some(m - 1),
            Some(Mutant::ShortReplay) => Some(m.saturating_sub(2)),
            // The defect is one of the launches or of their input, so they run.
            Some(_) => None,
        };
        match captured.filter(|_| same).and_then(|i| self.replays.get(i)) {
            Some(graph) => graph.launch(stream)?,
            None => self.launches(gpu, w_head, (m, head))?,
        }
        match (self.head_of, self.row_head.as_mut()) {
            (DraftHead::Rows, Some(rows)) if head => rows.send(gpu),
            _ => Ok(()),
        }
    }

    /// Capture the passes of 1 ..= `rows` rows that draft an id, those not captured yet, over the
    /// head the draft scores with; how many it captured. At most [`GEMV_COLS`] rows: a longer pass
    /// fills a route table of its own row count first ([`Program::begin`]). Every buffer the launches
    /// address is the draft's or the trunk's from the load on. Load-time only.
    fn capture(&mut self, gpu: &Gpu, w_head: &Weights, rows: usize) -> Result<usize, GpuError> {
        if rows > GEMV_COLS {
            return Err(GpuError::shape(
                WHAT,
                format!("a captured draft pass of {rows} rows: at most {GEMV_COLS}"),
            ));
        }
        if self.replay_head != self.head_of {
            self.replays.clear();
            self.replay_head = self.head_of;
        }
        let before = self.replays.len();
        for m in before + 1..=rows {
            self.prog.begin(gpu, m)?;
            let graph = gpu.capture(|_| self.launches(gpu, w_head, (m, true)))?;
            self.replays.push(graph);
        }
        Ok(self.replays.len() - before)
    }

    /// The launches of a pass of `m` rows over the input rows and words [`Draft::rows`] wrote, the
    /// program begun: the input pack, its projection, the block, the readout and, with `head`, the
    /// head over the last row. They name no position and no id, so a capture of them is any pass of
    /// `m` rows. Asynchronous, allocation-free.
    fn launches(
        &mut self,
        gpu: &Gpu,
        w_head: &Weights,
        (m, head): (usize, bool),
    ) -> Result<(), GpuError> {
        let (d, stream) = (self.dim, gpu.stream());
        let gains = if self.mutant == Some(Mutant::NoInputNorms) {
            (&self.ones, &self.ones)
        } else {
            (&self.enorm, &self.hnorm)
        };
        if in_lanes(d, m) {
            let pack = Pack {
                e: &self.emb,
                h: &self.hid,
                enorm: gains.0,
                hnorm: gains.1,
                m,
                eps: self.eps,
            };
            let fault = gpu.unlabelled_sink();
            self.prog
                .wide()
                .enqueue_pack(stream, &pack, &mut self.pack, fault)?;
        } else {
            self.k.enqueue_mtp_input(
                stream,
                MtpInputArgs {
                    e: &self.emb,
                    h: &self.hid,
                    enorm: gains.0,
                    hnorm: gains.1,
                    hidden: d,
                    eps: self.eps,
                    m,
                    streams: 1,
                    fault: gpu.unlabelled_sink(),
                    out: &mut self.pack,
                },
            )?;
        }
        let site = (&self.w, self.eh_proj.as_str());
        let fault = gpu.unlabelled_sink();
        self.prog
            .lin()
            .enqueue(gpu, site, fault, &self.pack, m, &mut self.x)?;
        let mut mixer = MixerCall {
            mixers: &mut self.mixers,
            w: &self.w,
        };
        let x = Some(&self.x);
        if m <= GEMV_COLS {
            self.prog
                .enqueue_block_beside(gpu, &self.w, 0, x, &mut mixer, &mut self.branch)?;
        } else {
            self.prog.enqueue_block(gpu, &self.w, 0, x, &mut mixer)?;
        }
        self.prog.enqueue_readout(gpu)?;
        if !head {
            return Ok(());
        }
        let mut listed = match self.head_of {
            DraftHead::Rows => self.row_head.as_mut(),
            DraftHead::Full => None,
        };
        let w_out = (w_head, names::output());
        let readout = self.prog.taps().readout;
        if let (Some(rows), 1) = (&mut listed, m) {
            // The one row is the readout's first, which the listed rows read in place.
            return rows.enqueue(gpu, &self.k, (w_out.0, &w_out.1), readout);
        }
        dtod_2d(
            stream,
            (readout, (m - 1) * d * 4),
            (self.head.input_mut(), 0),
            Pitched {
                width: d * 4,
                rows: 1,
                dev_pitch: d * 4,
                host_pitch: d * 4,
            },
        )?;
        match listed {
            Some(rows) => rows.enqueue(gpu, &self.k, (w_out.0, &w_out.1), self.head.input()),
            None => self.head.enqueue(gpu, w_head),
        }
    }

    /// The argmax of the head the last [`Draft::rows`] enqueued and, off the listed head, its
    /// probability: waits for the card.
    fn token(&mut self, gpu: &Gpu) -> Result<(u32, Option<f32>), GpuError> {
        if let (DraftHead::Rows, Some(rows)) = (self.head_of, self.row_head.as_mut()) {
            let (id, p) = rows.token()?;
            return Ok((id, Some(p)));
        }
        let ids = self.head.tokens(gpu)?;
        ids.first()
            .map(|id| (*id, None))
            .ok_or_else(|| GpuError::shape(WHAT, "the draft head read no id"))
    }

    /// The draft's output row of its last pass (`[dim]`, its last row of the readout) into row 0
    /// of its hidden rows: the next step's hidden.
    fn keep_output(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
        let (d, m) = (self.dim, self.prog.rows());
        dtod_2d(
            gpu.stream(),
            (self.prog.taps().readout, (m - 1) * d * 4),
            (&mut self.hid, 0),
            Pitched {
                width: d * 4,
                rows: 1,
                dev_pitch: d * 4,
                host_pitch: d * 4,
            },
        )
    }

    /// The draft's last output row and its head's logits on the host (a gate's read): the normed
    /// output row of the last pass's last row and the head's vocabulary of logits.
    pub fn read_last(&self, gpu: &Gpu) -> Result<(Vec<f32>, Vec<f32>), GpuError> {
        let all = to_host(gpu.stream(), self.prog.taps().readout)?;
        let (d, m) = (self.dim, self.prog.rows());
        let row = all
            .get((m - 1) * d..m * d)
            .ok_or_else(|| GpuError::shape(WHAT, format!("row {m} of the draft's readout")))?
            .to_vec();
        Ok((row, self.head.logits_to_host(gpu)?))
    }
}

impl Body {
    /// [`bloomery_gpu::model::ChainBody::capture_seq`]: the draft's passes over the rows a verify can
    /// keep. Nothing without a draft, or before the verifies are armed.
    pub(super) fn capture_drafts(&mut self, gpu: &Gpu, w: &Weights) -> Result<usize, GpuError> {
        let rows = self.vheads.len().saturating_sub(1);
        match self.draft.as_mut() {
            Some(draft) => draft.capture(gpu, w, rows),
            None => Ok(0),
        }
    }

    /// Arm the next-token draft of the model of header `hp`: the block `blk.{n_trunk}` read from
    /// `source` ([`draft_source`]: the folder's own files in place, a file that holds the block)
    /// onto the card with its state for `ctx` positions, after the verify heads
    /// ([`Body::arm_verify_heads`]).
    /// The plan's `reserve` (`model::arch::mistral5::place::plan_inputs_drafted`'s
    /// `prompt_reserve`) and position scratch at `ctx` must hold the trunk's buffers beside its
    /// terms, the draft's and the verify heads. Load-time only. Refused by name: a source whose block is
    /// not the one `hp` describes (a tensor missing, of other dims or beside it), a load
    /// whose embedding is on the card (the draft reads its rows from the host's table), a load
    /// whose prompt runs as steps, a block of another shape, buffers past the reserve.
    /// The load line's words where the bulk prompt's room does not hold the draft's rows too and the
    /// load goes on without it ([`Body::refit_bulk`]).
    pub fn arm_draft(
        model: &mut GpuModel<Body>,
        (hp, source): (&Hparams, &DraftSource),
        (ctx, reserve): (usize, u64),
    ) -> Result<Option<String>, GpuError> {
        let (gpu, w_trunk, body) = model.body_parts(WHAT)?;
        if hp.n_nextn != 1 || hp.n_embd != body.dim {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{} next-token blocks of width {}: the draft is one block of the trunk's {}",
                    hp.n_nextn, hp.n_embd, body.dim
                ),
            ));
        }
        if body.embed.is_none() || body.cap() < 2 {
            return Err(GpuError::shape(
                WHAT,
                "a draft on a load whose embedding is on the card or whose prompt runs as steps: \
                 the draft reads its embedding rows from the host's table and fills its cache \
                 from the prompt's pass",
            ));
        }
        let b = hp.n_trunk;
        let stream = gpu.stream();
        let prefix = format!("blk.{b}.");
        source.check(hp)?;
        let mut w = source.load(stream, &prefix)?;
        let qkv = [names::ATTN_Q, names::ATTN_K, names::ATTN_V].map(|s| nb(b, s));
        let refs: Vec<&str> = qkv.iter().map(String::as_str).collect();
        let kw = [names::INDEXER_K, names::INDEXER_W].map(|s| nb(b, s));
        let kw_refs: Vec<&str> = kw.iter().map(String::as_str).collect();
        let joins = w.derived(stream, |stream, w| {
            let mut joins = Joins::default();
            joins.join(stream, w, &refs, attn_qkv(b))?;
            joins.join(stream, w, &kw_refs, indexer_kw(b))?;
            Ok(joins)
        })?;
        let host = |name: &str| -> Result<Vec<f32>, GpuError> {
            to_host(stream, w.f32_buf(WHAT, &nb(b, name))?)
        };
        let attn_norm = host(names::ATTN_NORM)?;
        let ffn_norm = host(names::FFN_NORM)?;
        // Without a shortcut of its own the routed branch reads the FFN-normed row.
        let short_norm = match hp.mtp.is_none_or(|m| m.shortcut) {
            true => Some(host(names::SHORTCUT_NORM)?),
            false => None,
        };
        let bias = host(names::EXP_PROBS_B)?;
        let latent_norm = host(names::FFN_LATENT_NORM)?;
        let out_norm = host(names::NEXTN_SHARED_HEAD_NORM)?;
        let enorm = host(names::NEXTN_ENORM)?;
        let hnorm = host(names::NEXTN_HNORM)?;
        if enorm.len() != hp.n_embd || hnorm.len() != hp.n_embd {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "enorm {} and hnorm {} values; want {}",
                    enorm.len(),
                    hnorm.len(),
                    hp.n_embd
                ),
            ));
        }
        let sites = [
            names::FFN_GATE_INP,
            names::FFN_LATENT_DOWN,
            names::FFN_UP_EXPS,
            names::FFN_DOWN_EXPS,
            names::FFN_LATENT_UP,
            names::FFN_UP_SHEXP,
            names::FFN_DOWN_SHEXP,
        ]
        .map(|s| nb(b, s));
        let block = BlockIn {
            attn_reader: ReaderIn {
                read: &PLAIN,
                norm: &attn_norm,
            },
            attn_writer: WriterIn {
                write: &PLAIN,
                keep: &PLAIN,
            },
            ffn: Some(FfnIn {
                reader: ReaderIn {
                    read: &PLAIN,
                    norm: &ffn_norm,
                },
                writer: WriterIn {
                    write: &PLAIN,
                    keep: &PLAIN,
                },
                sites: FfnSites::Moe(MoeSites {
                    shortcut: short_norm
                        .as_deref()
                        .map(|norm| ReaderIn { read: &PLAIN, norm }),
                    gate: &sites[0],
                    bias: &bias,
                    down_proj: &sites[1],
                    experts: [&sites[2], &sites[3]],
                    n_card: N_EXPERT,
                    norm: &latent_norm,
                    up_proj: &sites[4],
                    shared: [&sites[5], &sites[6]],
                }),
            }),
        };
        let wide = WideSpec {
            dim: hp.n_embd,
            streams: 1,
            eps: hp.rms_eps,
            // The draft's one stream is of the trunk's type.
            bf16: !hp.wide.fp32,
        };
        let moe = MoeSpec {
            latent: hp.moe.latent,
            expert_ff: hp.moe.ff,
            shared_ff: hp.moe.shared_ff,
            routed_scale: hp.moe.routed_scale,
            clamp_scale: hp.clamp_scale,
            eps: hp.rms_eps,
            space: card_space(hp.moe.bias_space),
        };
        let prog = Program::load(
            gpu,
            &w,
            (wide, moe),
            &[block],
            ReaderIn {
                read: &PLAIN,
                norm: &out_norm,
            },
            (DRAFT_ROWS, joins),
        )?;
        let dims = Dims {
            dim: hp.n_embd,
            gdp: gdp_shape(
                hp.gdp.n_v_heads,
                (hp.gdp.qk_dim, hp.gdp.v_dim),
                hp.gdp.steps,
            )?,
            gdp_eps: hp.rms_eps,
            gdp_floor: hp.gdp.decay_floor,
            attn_heads: hp.attn.n_head,
            index_heads: hp.attn.indexer.n_head,
            index_eps: hp.attn.indexer.eps,
            top_k: hp.attn.indexer.top_k,
        };
        let layer = LayerIn::Attn {
            qkv: attn_qkv(b),
            ikw: indexer_kw(b),
            wq_b: nb(b, names::INDEXER_Q_B),
            wo: nb(b, names::ATTN_OUTPUT),
            q_norm: [host(names::INDEXER_Q_NORM)?, host(names::INDEXER_Q_NORM_B)?],
            k_norm: [host(names::INDEXER_K_NORM)?, host(names::INDEXER_K_NORM_B)?],
        };
        let mixers = Mixers::new(gpu, dims, vec![Some(layer)], (DRAFT_ROWS, ctx))?;
        let d = hp.n_embd;
        let rows = |n: usize| DeviceBuffer::<f32>::zeroed(stream, DRAFT_ROWS * n);
        let row_head = RowHead::new(gpu, (w_trunk, &names::output()), hp.n_vocab)?;
        let head_of = match row_head {
            Some(_) => DraftHead::Rows,
            None => DraftHead::Full,
        };
        let draft = Draft {
            prog,
            mixers,
            k: MtpKernels::load(gpu.context())?,
            stage: PinnedStage::new(gpu.context(), WordsAt { cap: DRAFT_ROWS }.total())?,
            emb: rows(d)?,
            hid: rows(d)?,
            pack: rows(2 * d)?,
            x: rows(d)?,
            enorm: DeviceBuffer::from_host(stream, &enorm)?,
            hnorm: DeviceBuffer::from_host(stream, &hnorm)?,
            ones: DeviceBuffer::from_host(stream, &vec![1.0f32; d])?,
            head: Head::with_norm(gpu, w_trunk, hp.rms_eps, 1, HeadNorm::Mixed)?,
            head_of,
            row_head,
            branch: Branch::new(gpu.stream_handle())?,
            replays: Vec::new(),
            replay_head: head_of,
            eager: false,
            eh_proj: nb(b, names::NEXTN_EH_PROJ),
            dim: d,
            eps: hp.rms_eps,
            mutant: None,
            w,
        };
        stream.synchronize()?;
        let made = body.beside_bytes() + draft.bytes() as u64;
        // The plan's terms for what is made here: its reserve and its position scratch at `ctx`
        // (the trunk's score rows at its pass rows and the draft's cache, score and key rows).
        let per_pos = PASS_SCORE_ROW * body.cap() as u64 + DRAFT_POS_BYTES;
        body.draft = Some(draft);
        let bulk = body.refit_bulk(gpu, w_trunk)?;
        // Before the check: a captured verify's heads are the model's, and count against the plan too.
        Body::capture_verifies(model)?;
        model.capture_seq()?;
        let made = made + model.body(WHAT)?.verify_head_bytes() as u64;
        bloomery_gpu::model::refuse_reserve_past(
            WHAT,
            "the draft's buffers",
            reserve + per_pos * ctx as u64,
            made,
            "the trunk's step and pass buffers, the draft's weights, rows, cache and head, and the \
             verify heads, against the plan's reserve and position scratch \
             (model::arch::mistral5::place::plan_inputs_drafted)",
        )?;
        Ok(bulk)
    }

    /// The armed draft (a gate's reads and mutants).
    pub fn draft_mut(&mut self) -> Result<&mut Draft, GpuError> {
        self.draft.as_mut().ok_or(GpuError::State {
            what: WHAT,
            missing: "an armed draft (Body::arm_draft)",
        })
    }

    /// The draft's cache rows of the trunk pass that just ran over `ids` from `pos` (its readout
    /// rows in place): rows `0 .. ids.len() - 1` read the next ids, the last reads `next` where
    /// the caller knows it (the next unit's first id), else it waits for the first draft
    /// ([`Body::draft`]). In chunks of [`DRAFT_ROWS`] rows, no head. Nothing without a draft.
    pub(super) fn draft_prefill(
        &mut self,
        (gpu, w): (&Gpu, &Weights),
        ids: &[u32],
        pos: u32,
        next: Option<u32>,
    ) -> Result<(), GpuError> {
        let Some(draft) = self.draft.as_mut() else {
            return Ok(());
        };
        let embed = self.embed.as_mut().ok_or(GpuError::State {
            what: WHAT,
            missing: "the host's embedding table",
        })?;
        let tokens: Vec<u32> = ids.iter().skip(1).copied().chain(next).collect();
        // The host's embedding rows hold a pass's rows: a chunk is at most those.
        let rows = DRAFT_ROWS.min(self.mixers.cap());
        let readout = self.prog.taps().readout;
        for (c, chunk) in tokens.chunks(rows).enumerate() {
            let at = c * rows;
            let p = pos + at as u32;
            let pass = Pass {
                tokens: chunk,
                head: false,
                replay: false,
            };
            draft.rows((gpu, w), embed, (Some(readout), at), p, pass)?;
        }
        Ok(())
    }

    /// Draft `k` tokens (`1 ..= DRAFT_ROWS`): the draft's rows of positions `pos .. pos +
    /// next.len()` refreshed from the last trunk pass's readout rows of those positions (the rows a
    /// verify kept, or the prompt's last), row `i` reading `next[i]` (the token the trunk put after
    /// its position, the last the one it just picked); the head over the last row drafts the first
    /// token; then `k - 1` steps, each reading the token the step before drafted and that step's
    /// own output. Refused by name: no draft armed, rows outside the last trunk pass, a draft
    /// past the context.
    ///
    /// On a placed load the residency boundary of the pass after the drafts is made here, once the
    /// first draft is on the card's queue: its host time (the rule, the copies' calls) runs under
    /// that draft instead of before the verify's launch, which takes it
    /// (`Body::boundary_due`). The frees hold that launch needs is asked for there too; it lasts to
    /// the verify when the caller holds the window's guard over both (`GpuModel::window_busy`).
    pub fn draft(
        model: &mut GpuModel<Body>,
        pos: u32,
        next: &[u32],
        k: usize,
    ) -> Result<Vec<u32>, GpuError> {
        Ok(Body::draft_while(model, pos, next, k, |_| true)?.0)
    }

    /// [`Body::draft`] that takes the next draft only while `more`, given the probability of each
    /// draft so far (`None` off the whole head, which reads none), says so; the first draft is always
    /// taken. The drafts and their probabilities.
    #[allow(
        clippy::type_complexity,
        reason = "the drafts beside their probabilities, one tuple"
    )]
    pub fn draft_while(
        model: &mut GpuModel<Body>,
        pos: u32,
        next: &[u32],
        k: usize,
        more: impl Fn(&[Option<f32>]) -> bool,
    ) -> Result<(Vec<u32>, Vec<Option<f32>>), GpuError> {
        let _call = model.window_busy();
        let reads = model.reads();
        let replay = model.mode() == StepMode::Graph;
        let (gpu, w, body) = model.body_parts(WHAT)?;
        let (p0, m) = body.last_pass;
        let r = next.len();
        if r == 0 || k == 0 || k > DRAFT_ROWS || pos < p0 || pos as usize + r > p0 as usize + m {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{k} drafts off the rows of positions {pos} ..< {}: the last trunk pass ran \
                     {p0} ..< {} (at least one row, 1 ..= {DRAFT_ROWS} drafts)",
                    pos as usize + r,
                    p0 as usize + m
                ),
            ));
        }
        let readout = body.prog.taps().readout;
        let embed = body.embed.as_mut().ok_or(GpuError::State {
            what: WHAT,
            missing: "the host's embedding table",
        })?;
        let draft = body.draft.as_mut().ok_or(GpuError::State {
            what: WHAT,
            missing: "an armed draft (Body::arm_draft)",
        })?;
        let at = (pos - p0) as usize;
        let mut out = Vec::with_capacity(k);
        let mut sure = Vec::with_capacity(k);
        let rows = DRAFT_ROWS.min(body.mixers.cap());
        for (c, chunk) in next.chunks(rows).enumerate() {
            let head = (c + 1) * rows >= r;
            let p = pos + (c * rows) as u32;
            let pass = Pass {
                tokens: chunk,
                head,
                replay,
            };
            draft.rows((gpu, w), embed, (Some(readout), at + c * rows), p, pass)?;
        }
        // The verify's launch needs cuda-core's frees held; asked here, the thread wakes under this draft.
        if body.placed.is_some() {
            gpu.ask_frees_for_call()?;
        }
        if let Some(p) = body.placed.as_mut().filter(|_| body.boundary_due) {
            body.boundary_due = false;
            p.at_boundary(gpu.stream(), BoundaryAt::Ahead { reads })?;
        }
        let (mut tok, p) = draft.token(gpu)?;
        out.push(tok);
        sure.push(p);
        for j in 1..k {
            if !more(&sure) {
                break;
            }
            let p = pos + (r - 1 + j) as u32;
            let hidden = if draft.mutant == Some(Mutant::TrunkDepth) {
                // The defect: the trunk's last kept row again, not the draft's own output.
                (Some(readout), at + r - 1)
            } else {
                draft.keep_output(gpu)?;
                (None, 0)
            };
            let pass = Pass {
                tokens: &[tok],
                head: true,
                replay,
            };
            draft.rows((gpu, w), embed, hidden, p, pass)?;
            let p;
            (tok, p) = draft.token(gpu)?;
            out.push(tok);
            sure.push(p);
        }
        Ok((out, sure))
    }
}

impl Draft {
    /// The draft cache's value rows of positions `0 .. n` on the host, `[n][256]` (a gate's read): each is a projection of
    /// the trunk's readout row at its position and the id after it, so a row of another pair is another row.
    pub fn value_rows(&self, gpu: &Gpu, n: usize) -> Result<Vec<f32>, GpuError> {
        self.mixers.value_rows(gpu, 0, n)
    }

    /// Whether every pass is enqueued launch by launch, no captured one standing for it: the arm a
    /// gate holds the captured passes to.
    pub fn set_eager(&mut self, eager: bool) {
        self.eager = eager;
    }

    /// The rows of the longest captured pass: a pass of up to so many is a replay.
    #[must_use]
    pub fn captured_rows(&self) -> usize {
        self.replays.len()
    }

    /// Set or clear a gate's FAIL-first defect ([`Mutant`]).
    pub fn set_mutant(&mut self, mutant: Option<Mutant>) {
        self.mutant = mutant;
    }
}

#[cfg(test)]
mod tests {
    use super::{DraftSource, check_block, derived_in};
    use std::path::Path;

    /// A source made on one thread arms a model on the engine's (the serve seat's load).
    #[test]
    fn a_source_moves_to_the_engine_thread() {
        fn thread_safe<T: Send + Sync>() {}
        thread_safe::<DraftSource>();
    }

    fn block() -> Vec<(String, Vec<u64>)> {
        vec![
            ("blk.4.attn_norm.weight".to_string(), vec![8]),
            ("blk.4.nextn.eh_proj.weight".to_string(), vec![16, 8]),
        ]
    }

    /// A block held as the header gives it is accepted; a tensor missing (a renamed one is a
    /// missing one and an extra one), one of other dims and one beside the block are each refused
    /// naming the tensor. Mutant: `check_block` that skips the dims comparison turns the dims
    /// case red.
    #[test]
    fn a_block_unlike_the_headers_is_refused_by_name() {
        let want = block();
        check_block("folder", &want, &want).unwrap();

        let mut renamed = block();
        renamed[1].0 = "blk.4.nextn.eh_proj.renamed".to_string();
        let e = check_block("folder", &want, &renamed)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("blk.4.nextn.eh_proj.weight") && e.contains("missing"),
            "{e}"
        );

        let mut shaped = block();
        shaped[1].1 = vec![16, 9];
        let e = check_block("folder", &want, &shaped)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("blk.4.nextn.eh_proj.weight") && e.contains("[16, 9]"),
            "{e}"
        );

        let mut extra = block();
        extra.push(("blk.4.beside.weight".to_string(), vec![1]));
        let e = check_block("folder", &want, &extra)
            .unwrap_err()
            .to_string();
        assert!(e.contains("blk.4.beside.weight"), "{e}");
    }

    /// The derived draft file is named by the model's file name under `$BLOOMERY_DATA/derived`,
    /// as `tools/ref/mistral5/draft-file.sh` writes it, and there is none with no data directory.
    #[test]
    fn the_derived_file_is_named_as_the_script_writes_it() {
        let model = Path::new("/models/NemoChonk-Nano-95B-A7B-Preview");
        assert_eq!(
            derived_in(Some("/d".into()), model).as_deref(),
            Some(Path::new(
                "/d/derived/NemoChonk-Nano-95B-A7B-Preview.draft.gguf"
            ))
        );
        assert_eq!(derived_in(None, model), None);
    }
}
