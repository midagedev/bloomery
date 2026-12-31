//! The host side of a placed pass's walk, staged so that the card waits for none of it.
//!
//! Every id of a walk is known before its first launch, so nothing the host reads for it has to
//! stand between two launches. A walk's rows go up from page-locked memory in the stream's order
//! ([`RowStage`], [`PinnedStage`]) and no copy waits for the launches before it: while the card runs
//! one walk the host stages the next. The rows go up as the file holds them and are decoded there,
//! the embedding's once and then copied into the four streams.
//!
//! - [`Ahead::stage`], before the walk's first launch: every engram site's row ids hashed and their
//!   reads handed to the table's reader, the first already on its helper ([`RowRead`]); the
//!   embedding rows; the positions, the rope rows and the sites' masks.
//! - [`Ahead::site`], before a site's own launches: that site's rows taken from the reader, which
//!   then reads the next site's while this one is staged and the card is still layers behind.
//!
//! A walk whose host serves experts reads no site's rows early: each site reads its own when the walk
//! comes to it. A large read starts as many threads as the worker pool holds, on the cores where the
//! pool computes those experts while the card runs. On an RTX 5090 with 14,696 of 20,992 experts on
//! the host, a 4,096-id prompt read early was 0.97 % slower (four rounds, 95 % 0.62 to 1.33). A walk of
//! whole layers ([`super::bulk`]) leaves the pool idle and reads early.
//!
//! A walk of more rows than the stages hold goes up in pieces of theirs: the host waits for one piece's
//! copy before it writes the next.
//!
//! What stops a walk leaves its later sites' reads held ahead. They are dropped at the next walk's
//! stage and at the model's reset ([`RowRead::restart`]), and a read is only ever taken by the walk
//! that names its position, its rows and its ids, so no walk sees another's.
//!
//! [`RowRead`]: bloomery_gpu::rows::RowRead
//! [`RowRead::restart`]: bloomery_gpu::rows::RowRead::restart

use std::ops::Range;

use bloomery_gpu::hc_ident::HC;
use bloomery_gpu::media::CallRows;
use bloomery_gpu::rows::{RowFormat, RowKernels, RowStage};
use bloomery_gpu::{Gpu, GpuError, PinnedStage, Pitched, dtod_2d};
use cuda_core::{CudaStream, DeviceBuffer};
use gguf::GgmlType;
use model::arch::hy4::hparams::Engram;
use model::arch::hy4::names;

use super::super::{Cfg, HostRows, Prompt, chunks, shape};
use super::PASS;
use crate::body::{ENGRAM_READ, ENGRAM_W, HostIn, ROPE, Shape};

/// The bytes of a value of the widest row an embedding stage holds: a media span's bf16.
const EMBD_VALUE: usize = size_of::<u16>();

/// The engram sites a pass reads: how many, the columns a token gathers at each, and the bytes of a
/// row of the table in the file ([`Engram::row_bytes`]).
#[derive(Clone, Copy)]
pub(super) struct Sites {
    pub(super) n: usize,
    pub(super) cols: usize,
    row_bytes: usize,
}

impl Sites {
    /// `engram`'s; of a file with none, no site of one column.
    pub(super) fn of(engram: Option<&Engram>) -> Sites {
        engram.map_or(
            Sites {
                n: 0,
                cols: 1,
                row_bytes: 0,
            },
            |e| Sites {
                n: e.layers.len(),
                cols: e.n_cols(),
                row_bytes: e.row_bytes,
            },
        )
    }
}

/// The card bytes of the stages of a pass of `cap` rows of width `n` over `sites`.
pub(super) fn device_bytes(cap: usize, n: usize, sites: Sites) -> usize {
    embd_bytes(cap, n)
        + if sites.n > 0 {
            site_bytes(cap, sites.cols, sites.row_bytes)
        } else {
            0
        }
}

/// The page-locked host bytes of the same stages, with the walk's words and values beside them.
pub(super) fn host_bytes(cfg: &Cfg, n: usize, sites: Sites) -> usize {
    device_bytes(cfg.cap, n, sites) + 4 * (words(cfg) + values(cfg.cap, sites.cols))
}

fn embd_bytes(cap: usize, n: usize) -> usize {
    cap * n * EMBD_VALUE
}

/// The bytes of a stage of one site's rows of `row_bytes` each, at least the byte a value an E4M3 row
/// takes: a narrower row leaves room, and a wider one (bf16) still goes up whole.
fn site_bytes(cap: usize, cols: usize, row_bytes: usize) -> usize {
    cap * cols * row_bytes.max(ENGRAM_W)
}

/// The words of a walk: its positions, its live key counts and its chunks' first positions.
fn words(cfg: &Cfg) -> usize {
    2 * cfg.cap + cfg.cap.div_ceil(cfg.q_rows)
}

/// The values of a walk: the rows of both ropes and the mask of a site's columns.
fn values(cap: usize, cols: usize) -> usize {
    2 * cap * ROPE + cap * cols
}

/// The stages of a placed pass's walks. Made at the load and held for its life.
pub(super) struct Ahead {
    kernels: RowKernels,
    /// The embedding's rows, and how the file encodes them.
    embd: (RowFormat, RowStage),
    /// One site's rows at a time, and how the table encodes them; `None` on a file with no sites.
    table: Option<(RowFormat, RowStage)>,
    words: PinnedStage<u32>,
    values: PinnedStage<f32>,
    /// The rows the stages hold, and the rows of an attention chunk, at most as many.
    cap: usize,
    q_rows: usize,
    /// Whether every walk's sites are read before its first launch: not beside host experts.
    early: bool,
}

/// A run of a walk's rows that are all ids' embeddings or all a media span's.
struct Run {
    media: bool,
    rows: Range<usize>,
    /// The run's bytes in the stage.
    bytes: Range<usize>,
}

impl Ahead {
    /// The stages of walks of `cfg` over `host`'s file, rows of width `n`; `early`, whether a walk's
    /// sites are read before its first launch. Refused by name: an embedding or a table of a type
    /// the card decodes no rows of. Load-time only.
    pub(super) fn new(
        gpu: &Gpu,
        host: &HostIn,
        cfg: &Cfg,
        (n, early): (usize, bool),
    ) -> Result<Ahead, GpuError> {
        let stream = gpu.stream();
        let format = |ty: GgmlType| {
            RowFormat::of(ty, || {
                Err(GpuError::shape(
                    PASS,
                    format!("{ty} rows with a tensor scale"),
                ))
            })?
            .ok_or_else(|| GpuError::shape(PASS, format!("{ty} rows the card decodes none of")))
        };
        let (embd, embd_row) = host.embd;
        if embd_row > n * EMBD_VALUE {
            return Err(GpuError::shape(
                PASS,
                format!("embedding rows of {embd}: {embd_row} B, past a bf16 row's"),
            ));
        }
        let table = match &host.table {
            Some(t) => Some((
                format(t.lay.ty())?,
                RowStage::new(stream, site_bytes(cfg.cap, host.cols, t.lay.row_bytes()))?,
            )),
            None => None,
        };
        Ok(Ahead {
            kernels: RowKernels::load(gpu.context())?,
            embd: (
                format(embd)?,
                RowStage::new(stream, embd_bytes(cfg.cap, n))?,
            ),
            table,
            words: PinnedStage::new(gpu.context(), words(cfg))?,
            values: PinnedStage::new(gpu.context(), values(cfg.cap, host.cols))?,
            cap: cfg.cap,
            q_rows: cfg.q_rows,
            early,
        })
    }

    /// The rows of a walk of `t` as the stages take them: all at once where they hold them, else in
    /// pieces of whole attention chunks.
    fn pieces(&self, t: usize) -> impl Iterator<Item = Range<usize>> + use<> {
        let most = if t <= self.cap {
            self.cap
        } else {
            self.cap - self.cap % self.q_rows
        };
        chunks(t, most)
    }

    /// The most table rows one read of a site takes, `cols` a position: the reader's, and no more than the
    /// stage holds.
    fn read_rows(&self, cols: usize) -> usize {
        ENGRAM_READ.min(self.cap * cols)
    }

    /// The card bytes held ([`device_bytes`]).
    pub(super) fn bytes(&self) -> usize {
        self.embd.1.bytes() + self.table.as_ref().map_or(0, |(_, s)| s.bytes())
    }

    /// The page-locked bytes held, as they were made ([`host_bytes`] counts them).
    pub(super) fn host_bytes(&self) -> usize {
        self.embd.1.host_bytes()
            + self.table.as_ref().map_or(0, |(_, s)| s.host_bytes())
            + size_of::<u32>() * self.words.len()
            + size_of::<f32>() * self.values.len()
    }

    /// The walk of `toks` at `pos0` staged behind what `stream` holds: its engram rows named, the
    /// embedding rows in the first stream buffer, and every row's position, live key count, rope
    /// rows and mask. A position `media` holds a row for takes that row in place of its id's
    /// embedding and enters the engram hash as no token, as the reference's embedding input does.
    /// `alone`: no host expert is served beside the walk, whose sites are then read early.
    pub(super) fn stage(
        &mut self,
        host: &mut HostIn,
        p: &mut Prompt,
        stream: &CudaStream,
        sh: &Shape,
        (toks, pos0): (&[u32], u32),
        (media, alone): (Option<&CallRows<'_>>, bool),
    ) -> Result<(), GpuError> {
        let n = sh.hidden;
        if let Some(m) = media
            && m.n_embd() != n
        {
            return Err(shape(format!(
                "media rows of {} values for a model of width {n}",
                m.n_embd()
            )));
        }
        self.reads(host, p, (toks, pos0), (media, alone))?;
        self.embedding(host, p, stream, (toks, pos0, n), media)?;
        self.words(host, p, stream, (toks.len(), pos0))
    }

    /// Every token's hash over the history ([`HostRows::hash`]), and on a walk that reads early each
    /// site's rows read ahead in site order ([`HostRows::read_ahead`]).
    fn reads(
        &self,
        host: &mut HostIn,
        p: &mut Prompt,
        (toks, pos0): (&[u32], u32),
        (media, alone): (Option<&CallRows<'_>>, bool),
    ) -> Result<(), GpuError> {
        let (Some((hash, hist)), Some(table)) = (host.hash.as_mut(), host.table.as_mut()) else {
            return Ok(());
        };
        let (cols, sites) = (p.cols, p.buf.e_rows.len());
        let h = &mut p.host;
        h.hash((hash, hist), (toks, pos0), media, (sites, cols))?;
        if self.early || alone {
            let most = self.read_rows(cols);
            h.read_ahead(&mut table.read, (toks.len(), pos0), (cols, most))
        } else {
            Ok(())
        }
    }

    /// The embedding rows as the file holds them (or a media span's), decoded on the card into the
    /// second stream buffer, which no launch of the walk reads before it writes it, and from there
    /// into each of the four streams of the first.
    fn embedding(
        &mut self,
        host: &HostIn,
        p: &mut Prompt,
        stream: &CudaStream,
        (toks, pos0, n): (&[u32], u32, usize),
        media: Option<&CallRows<'_>>,
    ) -> Result<(), GpuError> {
        let value = size_of::<f32>();
        for piece in self.pieces(toks.len()) {
            let ids = (&toks[piece.clone()], pos0 + piece.start as u32);
            self.embedding_piece(host, p, stream, (ids, piece.start, n), media)?;
        }
        let [streams, rows] = &mut p.buf.hs;
        for c in 0..HC {
            let rows_of = Pitched {
                width: n * value,
                rows: toks.len(),
                dev_pitch: n * value,
                host_pitch: HC * n * value,
            };
            dtod_2d(stream, (&*rows, 0), (&mut *streams, c * n * value), rows_of)?;
        }
        Ok(())
    }

    /// The rows of `toks`, positions `pos0 ..`, decoded into the second stream buffer from its row `r0`:
    /// at most the stage's rows.
    fn embedding_piece(
        &mut self,
        host: &HostIn,
        p: &mut Prompt,
        stream: &CudaStream,
        ((toks, pos0), r0, n): ((&[u32], u32), usize, usize),
        media: Option<&CallRows<'_>>,
    ) -> Result<(), GpuError> {
        let (_, row_bytes) = host.embd;
        let embd = host.file.data(&names::token_embd())?;
        let (file_rows, stage) = &mut self.embd;
        let out = stage.host_mut()?;
        let mut runs: Vec<Run> = Vec::new();
        let mut at = 0;
        for (i, (pos, &token)) in (pos0..).zip(toks).enumerate() {
            let row = media.and_then(|m| m.row(pos));
            let len = match row {
                Some(row) => EMBD_VALUE * row.len(),
                None => row_bytes,
            };
            let staged = out
                .get_mut(at..at + len)
                .ok_or_else(|| shape(format!("row {i} of a walk past its embedding stage")))?;
            match row {
                Some(row) => {
                    for (to, v) in staged.as_chunks_mut::<EMBD_VALUE>().0.iter_mut().zip(row) {
                        *to = v.to_le_bytes();
                    }
                }
                None => {
                    let from = token as usize * row_bytes;
                    let src = embd
                        .get(from..from + row_bytes)
                        .ok_or_else(|| shape(format!("token {token} past the embedding's rows")))?;
                    staged.copy_from_slice(src);
                }
            }
            match runs.last_mut() {
                Some(run) if run.media == row.is_some() => {
                    run.rows.end = i + 1;
                    run.bytes.end = at + len;
                }
                _ => runs.push(Run {
                    media: row.is_some(),
                    rows: i..i + 1,
                    bytes: at..at + len,
                }),
            }
            at += len;
        }
        let [_, rows] = &mut p.buf.hs;
        for run in runs {
            let format = if run.media {
                &RowFormat::Bf16
            } else {
                &*file_rows
            };
            let to = (r0 + run.rows.start) * n;
            stage.land(stream, &self.kernels, (format, run.bytes), rows, to)?;
        }
        Ok(())
    }

    /// The positions, the live key counts, the chunks' first positions, the cos/sin rows of both
    /// rope bases and each site's mask over the walk's `t` rows from `pos0`.
    fn words(
        &mut self,
        host: &HostIn,
        p: &mut Prompt,
        stream: &CudaStream,
        (t, pos0): (usize, u32),
    ) -> Result<(), GpuError> {
        for piece in self.pieces(t) {
            self.words_piece(host, p, stream, (piece, pos0))?;
        }
        Ok(())
    }

    /// [`Ahead::words`] of the walk's `rows`, which start on an attention chunk and are at most the
    /// stage's.
    fn words_piece(
        &mut self,
        host: &HostIn,
        p: &mut Prompt,
        stream: &CudaStream,
        (rows, walk0): (Range<usize>, u32),
    ) -> Result<(), GpuError> {
        let (cap, q, cols) = (self.cap, self.q_rows, p.cols);
        let (r0, t) = (rows.start, rows.len());
        let pos0 = walk0 + r0 as u32;
        let bases = t.div_ceil(q);
        let out = self.words.host_mut()?;
        for (i, pos) in (0..t).zip(pos0..) {
            out[i] = pos;
            out[cap + i] = pos + 1;
        }
        for (i, pos) in (0..bases).zip((pos0..).step_by(q)) {
            out[2 * cap + i] = pos;
        }
        for (from, dst, to, len) in [
            (0, &mut p.buf.pos, r0, t),
            (cap, &mut p.buf.keys, r0, t),
            (2 * cap, &mut p.buf.bases, r0 / q, bases),
        ] {
            self.words.upload_range(stream, from, dst, to, len)?;
        }

        let out = self.values.host_mut()?;
        p.host.rope(&host.rope, (t, pos0));
        for (k, cs) in p.host.cs.iter().enumerate() {
            out[k * cap * ROPE..][..t * ROPE].copy_from_slice(cs);
        }
        let mask = 2 * cap * ROPE;
        if !p.buf.e_valid.is_empty() {
            HostRows::mask(&p.host.live[rows], cols, &mut out[mask..]);
        }
        for (k, dst) in p.buf.cs.iter_mut().enumerate() {
            self.values
                .upload_range(stream, k * cap * ROPE, dst, r0 * ROPE, t * ROPE)?;
        }
        for dst in &mut p.buf.e_valid {
            self.values
                .upload_range(stream, mask, dst, r0 * cols, t * cols)?;
        }
        Ok(())
    }

    /// Engram site `site`'s rows of the walk of `t` rows at `pos0` ([`Ahead::stage`]), taken from the
    /// table's reader and decoded into the site's buffer behind what `stream` holds, a stage of them
    /// at a time. A read that failed, one that copied another number of bytes and rows the format
    /// refuses end the call by name with nothing launched over them.
    pub(super) fn site(
        &mut self,
        host: &mut HostIn,
        p: &mut Prompt,
        stream: &CudaStream,
        (site, t, pos0): (usize, usize, u32),
    ) -> Result<(), GpuError> {
        let most = self.read_rows(p.cols);
        let (Some((format, stage)), Some(table)) = (self.table.as_mut(), host.table.as_mut())
        else {
            return Err(GpuError::State {
                what: PASS,
                missing: "the engram table of a file with engram sites",
            });
        };
        let per_site = t * p.cols;
        let ids = p
            .host
            .ids
            .get(site * per_site..(site + 1) * per_site)
            .ok_or_else(|| shape(format!("engram site {site} of a walk that hashed fewer")))?;
        let dst: &mut DeviceBuffer<f32> = &mut p.buf.e_rows[site];
        let row_bytes = table.lay.row_bytes();
        // The rows in the stage and the ones before them, already on their way down the stream.
        let (mut held, mut landed) = (0, 0);
        for ids in ids.chunks(most) {
            if held > 0 && (held + ids.len()) * row_bytes > stage.host_bytes() {
                let rows = (&*format, 0..held * row_bytes);
                stage.land(stream, &self.kernels, rows, dst, landed * ENGRAM_W)?;
                (held, landed) = (0, landed + held);
            }
            table.read.read_now(pos0, t, ids)?;
            let raw = table.read.finish()?;
            let to = stage
                .host_mut()?
                .get_mut(held * row_bytes..(held + ids.len()) * row_bytes)
                .filter(|to| to.len() == raw.len())
                .ok_or_else(|| {
                    shape(format!(
                        "engram site {site}: the reader copied {} B for {} rows of {row_bytes} B",
                        raw.len(),
                        ids.len()
                    ))
                })?;
            to.copy_from_slice(raw);
            held += ids.len();
        }
        let rows = (&*format, 0..held * row_bytes);
        stage.land(stream, &self.kernels, rows, dst, landed * ENGRAM_W)
    }
}
