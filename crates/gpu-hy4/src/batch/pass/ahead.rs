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
//! What stops a walk leaves its later sites' reads held ahead. They are dropped at the next walk's
//! stage and at the model's reset ([`RowRead::restart`]), and a read is only ever taken by the walk
//! that names its position, its rows and its ids, so no walk sees another's.
//!
//! [`RowRead`]: bloomery_gpu::rows::RowRead
//! [`RowRead::restart`]: bloomery_gpu::rows::RowRead::restart

use std::ops::Range;

use bloomery_gpu::hc_ident::HC;
use bloomery_gpu::media::CallRows;
use bloomery_gpu::rope_table::Direction;
use bloomery_gpu::rows::{RowFormat, RowKernels, RowStage};
use bloomery_gpu::{Gpu, GpuError, PinnedStage, Pitched, dtod_2d};
use cuda_core::{CudaStream, DeviceBuffer};
use gguf::GgmlType;
use model::arch::hy4::names;

use super::super::{Cfg, Prompt, shape};
use super::PASS;
use crate::body::{ENGRAM_READ, ENGRAM_W, HostIn, ROPE, Shape};

/// The bytes of a value of the widest row an embedding stage holds: a media span's bf16.
const EMBD_VALUE: usize = size_of::<u16>();

/// The bytes a site's stage holds a table value in, at most: an E4M3 byte.
const TABLE_VALUE: usize = 1;

/// The card bytes of the stages of a pass of `cap` rows of width `n` over `sites` engram sites of
/// `cols` columns.
pub(super) fn device_bytes(cap: usize, n: usize, (sites, cols): (usize, usize)) -> usize {
    embd_bytes(cap, n) + if sites > 0 { site_bytes(cap, cols) } else { 0 }
}

/// The page-locked host bytes of the same stages, with the walk's words and values beside them.
pub(super) fn host_bytes(cfg: &Cfg, n: usize, (sites, cols): (usize, usize)) -> usize {
    device_bytes(cfg.cap, n, (sites, cols)) + 4 * (words(cfg) + values(cfg.cap, cols))
}

fn embd_bytes(cap: usize, n: usize) -> usize {
    cap * n * EMBD_VALUE
}

fn site_bytes(cap: usize, cols: usize) -> usize {
    cap * cols * ENGRAM_W * TABLE_VALUE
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
    embd: RowStage,
    /// One site's rows at a time, and how the table encodes them; `None` on a file with no sites.
    table: Option<(RowFormat, RowStage)>,
    words: PinnedStage<u32>,
    values: PinnedStage<f32>,
}

/// A run of a walk's rows that are all ids' embeddings or all a media span's.
struct Run {
    media: bool,
    rows: Range<usize>,
    /// The run's bytes in the stage.
    bytes: Range<usize>,
}

impl Ahead {
    /// The stages of walks of `cfg` over `host`'s file. Refused by name: an embedding or a table of
    /// a type the card decodes no rows of. Load-time only.
    pub(super) fn new(gpu: &Gpu, host: &HostIn, cfg: &Cfg, n: usize) -> Result<Ahead, GpuError> {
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
        if host.embd.0 != GgmlType::Q8_0 {
            return Err(GpuError::shape(
                PASS,
                format!("embedding rows of {}, not Q8_0", host.embd.0),
            ));
        }
        let table = match &host.table {
            Some(t) => Some((
                format(t.lay.ty())?,
                RowStage::new(stream, site_bytes(cfg.cap, host.cols))?,
            )),
            None => None,
        };
        Ok(Ahead {
            kernels: RowKernels::load(gpu.context())?,
            embd: RowStage::new(stream, embd_bytes(cfg.cap, n))?,
            table,
            words: PinnedStage::new(gpu.context(), words(cfg))?,
            values: PinnedStage::new(gpu.context(), values(cfg.cap, host.cols))?,
        })
    }

    /// The card bytes held ([`device_bytes`]).
    pub(super) fn bytes(&self) -> usize {
        self.embd.bytes() + self.table.as_ref().map_or(0, |(_, s)| s.bytes())
    }

    /// The walk of `toks` at `pos0` staged behind what `stream` holds: its engram reads started, the
    /// embedding rows in the first stream buffer, and every row's position, live key count, rope
    /// rows and mask. A position `media` holds a row for takes that row in place of its id's
    /// embedding and enters the engram hash as no token, as the reference's embedding input does.
    pub(super) fn stage(
        &mut self,
        host: &mut HostIn,
        p: &mut Prompt,
        stream: &CudaStream,
        sh: &Shape,
        (toks, pos0): (&[u32], u32),
        media: Option<&CallRows<'_>>,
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
        self.reads(host, p, (toks, pos0), media)?;
        self.embedding(host, p, stream, (toks, pos0, n), media)?;
        self.words(host, p, stream, (toks.len(), pos0))
    }

    /// Every token's hash over the history, and each site's rows read ahead in site order, in reads
    /// of at most [`ENGRAM_READ`]: the first on the reader's helper before this returns.
    fn reads(
        &self,
        host: &mut HostIn,
        p: &mut Prompt,
        (toks, pos0): (&[u32], u32),
        media: Option<&CallRows<'_>>,
    ) -> Result<(), GpuError> {
        let (Some((hash, hist)), Some(table)) = (host.hash.as_mut(), host.table.as_mut()) else {
            return Ok(());
        };
        table.read.restart();
        let (t, cols, sites) = (toks.len(), p.cols, p.buf.e_rows.len());
        let h = &mut p.host;
        h.tokens.clear();
        h.tokens.extend(
            (pos0..)
                .zip(toks)
                .map(|(at, &id)| media.and_then(|m| m.row(at)).is_none().then_some(id)),
        );
        h.ids.resize(sites * t * cols, 0);
        h.live.resize(t, false);
        hash.mapped_rows_into(hist, u64::from(pos0), &h.tokens, &mut h.ids, &mut h.live)
            .map_err(|e| GpuError::plan(PASS, e))?;
        for ids in h.ids.chunks(t * cols).flat_map(|s| s.chunks(ENGRAM_READ)) {
            table.read.read_ahead((pos0, t, ids.len()), |out| {
                out.copy_from_slice(ids);
                true
            });
        }
        table.read.start_front()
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
        let (_, row_bytes) = host.embd;
        let embd = host.file.data(&names::token_embd())?;
        let out = self.embd.host_mut()?;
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
        let [streams, rows] = &mut p.buf.hs;
        for run in runs {
            let format = if run.media {
                RowFormat::Bf16
            } else {
                RowFormat::Q8_0
            };
            let to = run.rows.start * n;
            self.embd
                .land(stream, &self.kernels, (&format, run.bytes), rows, to)?;
        }
        let value = size_of::<f32>();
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

    /// The positions, the live key counts, the chunks' first positions, the cos/sin rows of both
    /// rope bases and each site's mask over the walk's `t` rows from `pos0`.
    fn words(
        &mut self,
        host: &HostIn,
        p: &mut Prompt,
        stream: &CudaStream,
        (t, pos0): (usize, u32),
    ) -> Result<(), GpuError> {
        let (cap, q, cols) = (p.cfg.cap, p.cfg.q_rows, p.cols);
        let bases = t.div_ceil(q);
        let out = self.words.host_mut()?;
        for (i, pos) in (0..t).zip(pos0..) {
            out[i] = pos;
            out[cap + i] = pos + 1;
        }
        for (i, pos) in (0..bases).zip((pos0..).step_by(q)) {
            out[2 * cap + i] = pos;
        }
        for (from, dst, len) in [
            (0, &mut p.buf.pos, t),
            (cap, &mut p.buf.keys, t),
            (2 * cap, &mut p.buf.bases, bases),
        ] {
            self.words.upload_range(stream, from, dst, 0, len)?;
        }

        let out = self.values.host_mut()?;
        for (k, (table, cs)) in host.rope.iter().zip(&mut p.host.cs).enumerate() {
            cs.clear();
            for pos in (pos0..).take(t) {
                table.push(pos, Direction::Forward, cs);
            }
            out[k * cap * ROPE..][..t * ROPE].copy_from_slice(cs);
        }
        let mask = 2 * cap * ROPE;
        if !p.buf.e_valid.is_empty() {
            for (to, &live) in out[mask..].chunks_mut(cols).zip(&p.host.live) {
                to.fill(if live { 1.0 } else { 0.0 });
            }
        }
        for (k, dst) in p.buf.cs.iter_mut().enumerate() {
            self.values
                .upload_range(stream, k * cap * ROPE, dst, 0, t * ROPE)?;
        }
        for dst in &mut p.buf.e_valid {
            self.values.upload_range(stream, mask, dst, 0, t * cols)?;
        }
        Ok(())
    }

    /// Engram site `site`'s rows of the walk of `t` rows at `pos0` ([`Ahead::stage`]), taken from the
    /// table's reader and decoded into the site's buffer behind what `stream` holds. A read that
    /// failed, one that copied another number of bytes and rows the format refuses end the call by
    /// name with nothing launched over them.
    pub(super) fn site(
        &mut self,
        host: &mut HostIn,
        p: &mut Prompt,
        stream: &CudaStream,
        (site, t, pos0): (usize, usize, u32),
    ) -> Result<(), GpuError> {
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
        let out = stage.host_mut()?;
        let mut at = 0;
        for ids in ids.chunks(ENGRAM_READ) {
            table.read.read_now(pos0, t, ids)?;
            let raw = table.read.finish()?;
            let to = out
                .get_mut(at..at + ids.len() * row_bytes)
                .filter(|to| to.len() == raw.len())
                .ok_or_else(|| {
                    shape(format!(
                        "engram site {site}: the reader copied {} B for {} rows of {row_bytes} B",
                        raw.len(),
                        ids.len()
                    ))
                })?;
            to.copy_from_slice(raw);
            at += raw.len();
        }
        stage.land(stream, &self.kernels, (&*format, 0..at), dst, 0)
    }
}
