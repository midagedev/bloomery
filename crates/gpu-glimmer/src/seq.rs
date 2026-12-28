//! A Muse Glimmer sequence on the host ([`GlimmerSeq`]): every layer's K and V rows up to the
//! saved position, and the written end a later cut measures from. A full-attention layer keeps
//! `0..pos` rows in the body's KV format (`f16`, `q8_0`, `hq4_1`, `hq4`, `hq3`); a sliding-window
//! layer keeps its entire FP16 ring (`capacity` rows) because a cut's slack reaches past the
//! attention window.
//!
//! A save copies on the model's stream and synchronizes once at the end. A resume is refused by
//! name before any row is copied: a poisoned model; another file, card, context, or KV format;
//! another store shape; a prefix of 0 positions (reset instead); a prefix past the state; or a
//! prefix whose depth a sliding-window ring no longer holds.

use std::sync::Arc;

use bloomery_gpu::attention_h128::{Cache, CacheStorage};
use bloomery_gpu::checkpoint::saved::{Identity, SeqView};
use bloomery_gpu::{Gpu, GpuError, GpuModel, host_filled_beside};
use cuda_core::memory::{memcpy_dtoh_async, memcpy_htod_async};
use cuda_core::{CudaStream, DeviceBuffer};
use model::arch::glimmer::place::PlanInputs;
use model::arch::kv_quant::KvPair;
use models::Mixer;

use super::body::{GlimmerBody, HEAD};

/// What a sequence's errors name.
const WHAT: &str = "glimmer sequence";

fn shape(detail: impl Into<String>) -> GpuError {
    GpuError::Shape {
        what: WHAT,
        detail: detail.into(),
    }
}

/// Host storage for one layer's saved K and V planes, matching [`CacheStorage`].
enum SavedStorage {
    F16 {
        k: Vec<u16>,
        v: Vec<u16>,
    },
    Quant {
        fmt: KvPair,
        k_codes: Vec<u32>,
        v_codes: Vec<u32>,
        /// K scales (`[kv_heads][take][k_su]`) followed contiguously by V scales
        /// (`[kv_heads][take][v_su]`).
        scales: Vec<u16>,
    },
}

impl SavedStorage {
    fn fmt(&self) -> KvPair {
        match self {
            SavedStorage::F16 { .. } => KvPair::F16,
            SavedStorage::Quant { fmt, .. } => *fmt,
        }
    }

    fn bytes(&self) -> usize {
        match self {
            SavedStorage::F16 { k, v } => {
                (k.len().saturating_add(v.len())).saturating_mul(size_of::<u16>())
            }
            SavedStorage::Quant {
                k_codes,
                v_codes,
                scales,
                ..
            } => k_codes
                .len()
                .saturating_add(v_codes.len())
                .saturating_mul(size_of::<u32>())
                .saturating_add(scales.len().saturating_mul(size_of::<u16>())),
        }
    }
}

/// One layer's K and V on the host, packed head-major at stride [`SavedLayer::take`].
struct SavedLayer {
    kv_heads: usize,
    /// Physical rows the device store holds per head (`ctx` on a full layer, ring height otherwise).
    rows: usize,
    /// Attention window (`0` on a full layer).
    window: usize,
    /// Rows saved per head: `rows` on a window layer, `positions` on a full layer (`0` when empty).
    take: usize,
    storage: SavedStorage,
}

/// Head-major strided copy geometry for one contiguous sub-plane of `row_elems` elements per row.
#[derive(Clone, Copy)]
struct StrideCopy {
    heads: usize,
    store_rows: usize,
    host_rows: usize,
    copy_rows: usize,
    row_elems: usize,
    dev_elem_off: usize,
    host_elem_off: usize,
}

/// A Muse Glimmer sequence state on the host ([`seq_save`]).
pub struct GlimmerSeq {
    who: Identity,
    full_kv: KvPair,
    positions: u32,
    written_end: u32,
    layers: Vec<SavedLayer>,
    /// The body's mark at the save ([`seq_mark`]), which a prefix too deep for the rings goes back to.
    mark: Option<Arc<RingMark>>,
    /// Whether the seat's draft can only go on from the mark: a prefix past it is cut back to it.
    to_mark: bool,
    /// The host bytes the seat holds beside this state ([`GlimmerSeq::beside`]).
    beside: usize,
}

/// The window layers' rings on the host, holding a cut to where a prompt ended ([`seq_mark`]). The full layers keep
/// every position, so the rings are all a deep cut lacks: a reply longer than a ring's slack leaves a
/// chat's next prompt, which drops the reply's reasoning, a cut to about here.
pub struct RingMark {
    at: u32,
    /// The greatest written end of the rings when they were copied: past `at` by the reply's rows, or
    /// what the prompt took back.
    end: u32,
    /// The rings; a full layer's entry holds no row.
    layers: Vec<SavedLayer>,
}

impl RingMark {
    /// The position the prompt ended at.
    pub(crate) fn at(&self) -> u32 {
        self.at
    }

    fn bytes(&self) -> usize {
        self.layers.iter().map(|l| l.storage.bytes()).sum()
    }

    /// Whether the rings as they were here keep a cut to `n` on stores of `ctx` positions.
    pub(crate) fn keeps(&self, n: u32, ctx: usize) -> bool {
        n > 0 && n <= self.at && rings_keep(&self.layers, self.end - n, ctx)
    }
}

/// Whether every layer keeps a cut `depth` positions below the written end.
fn rings_keep(layers: &[SavedLayer], depth: u32, ctx: usize) -> bool {
    layers.iter().all(|l| {
        runtime::stores::cut_depth_keeps(
            u64::from(depth),
            l.rows as u64,
            ctx as u64,
            l.window as u64,
        )
    })
}

impl GlimmerSeq {
    /// The positions it holds.
    #[must_use]
    pub fn positions(&self) -> u32 {
        self.positions
    }

    /// The host bytes of the saved K/V rows.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.layers
            .iter()
            .fold(0usize, |n, layer| n.saturating_add(layer.storage.bytes()))
            .saturating_add(self.mark.as_ref().map_or(0, |m| m.bytes()))
            .saturating_add(self.beside)
    }

    /// This state beside `bytes` more of the seat's own, whose draft goes on from the mark alone where
    /// `to_mark`.
    #[must_use]
    pub fn beside(mut self, bytes: usize, to_mark: bool) -> GlimmerSeq {
        self.beside = bytes;
        self.to_mark = to_mark;
        self
    }

    /// Whether the rings of the save itself keep a cut to `n`.
    fn rings_keep(&self, n: u32) -> bool {
        n <= self.written_end && rings_keep(&self.layers, self.written_end - n, self.who.ctx)
    }

    /// Longest prefix of at most `n` positions a resume can stand at: `n` where the rings or the mark's
    /// keep it, the mark's own position where only that is left, or `0`. A mark whose rings were already
    /// written past their slack when they were copied keeps not even its own position.
    #[must_use]
    pub fn keep_point(&self, n: u32) -> u32 {
        if self.positions == 0 || n == 0 {
            return 0;
        }
        let n = n.min(self.positions);
        let ctx = self.who.ctx;
        let mark = self.mark.as_ref();
        let keeps = |n: u32| self.rings_keep(n) || mark.is_some_and(|m| m.keeps(n, ctx));
        let at = mark.map(|m| m.at()).filter(|&at| at <= n && keeps(at));
        if let Some(at) = at.filter(|_| self.to_mark) {
            return at;
        }
        if keeps(n) {
            return n;
        }
        at.unwrap_or(0)
    }
}

impl SeqView for GlimmerSeq {
    fn positions(&self) -> u32 {
        GlimmerSeq::positions(self)
    }

    fn bytes(&self) -> usize {
        GlimmerSeq::bytes(self)
    }

    fn keep_point(&self, n: u32) -> u32 {
        GlimmerSeq::keep_point(self, n)
    }
}

/// Copy `m`'s live sequence to the host ([`GlimmerSeq`]). Refused by name on a poisoned model or
/// when a call left the stores out of sync with `m.pos()`.
pub fn seq_save(m: &mut GpuModel<GlimmerBody>) -> Result<GlimmerSeq, GpuError> {
    if let Some(fault) = m.poisoned() {
        return Err(GpuError::Poisoned { what: WHAT, fault });
    }
    let pos = m.pos();
    let (gpu, _, body) = m.body_parts(WHAT)?;
    body.save_seq(gpu, pos)
}

/// Note that a prompt ended where `m` stands, for a later cut back to here. The rings keep such a cut
/// until a reply runs past their slack; [`seq_mark`] copies them before that
/// ([`GlimmerBody::mark_due`]), so a short reply costs no copy.
pub fn seq_prompt_end(m: &mut GpuModel<GlimmerBody>) -> Result<(), GpuError> {
    let pos = m.pos();
    let (_, _, body) = m.body_parts(WHAT)?;
    body.due = (pos > 0 && body.held == pos).then_some(pos);
    Ok(())
}

/// Keep `m`'s window rings on the host as they stand, for a cut back to where the last prompt ended
/// deeper than the rings' slack will be ([`GlimmerBody::cut_keeps`]), and the host layers' keys such a
/// cut reads; nothing where the mark is taken already. One mark a sequence: the next replaces it.
/// Refused by name on a poisoned model.
pub fn seq_mark(m: &mut GpuModel<GlimmerBody>) -> Result<(), GpuError> {
    if let Some(fault) = m.poisoned() {
        return Err(GpuError::Poisoned { what: WHAT, fault });
    }
    let pos = m.pos();
    let (gpu, _, body) = m.body_parts(WHAT)?;
    let Some(at) = body.due.take().filter(|_| body.held == pos) else {
        return Ok(());
    };
    // The last mark's pages where no saved state holds it: this one's rings are as large.
    let last = body.mark.take().and_then(Arc::into_inner);
    let mut layers = last.map_or_else(Vec::new, |m| m.layers);
    for (store, binding) in body.stores.iter().zip(&body.bindings).skip(layers.len()) {
        let (rows, kv_heads) = (store.capacity(), binding.kv_heads());
        let take = if rows < body.ctx { rows } else { 0 };
        layers.push(SavedLayer {
            kv_heads,
            rows,
            window: binding.window(),
            take,
            storage: alloc_storage(gpu.stream(), store, kv_heads, take)?,
        });
    }
    let copied = read_layers(gpu.stream(), &body.stores, &mut layers);
    let synced = sync_stream(gpu.stream());
    copied.and(synced)?;
    body.mark = Some(Arc::new(RingMark {
        at,
        end: body.at.max(pos),
        layers,
    }));
    if let Some(host) = body.host.as_mut() {
        host.head_mut().mark(at as usize);
    }
    Ok(())
}

/// Restore `s` whole onto `m`. Refused by name for an empty state (reset instead).
pub fn seq_resume(m: &mut GpuModel<GlimmerBody>, s: &GlimmerSeq) -> Result<(), GpuError> {
    seq_resume_prefix(m, s, s.positions()).map(drop)
}

/// Restore the first `n` positions of `s` onto `m` ([`GlimmerSeq::keep_point`]). Returns the
/// position the model stands at after restoration.
pub fn seq_resume_prefix(
    m: &mut GpuModel<GlimmerBody>,
    s: &GlimmerSeq,
    n: u32,
) -> Result<u32, GpuError> {
    if let Some(fault) = m.poisoned() {
        return Err(GpuError::Poisoned { what: WHAT, fault });
    }
    if n == 0 || s.positions == 0 {
        return Err(shape(format!(
            "a prefix of 0 positions of a state of {} (asked {n}): reset the model instead",
            s.positions
        )));
    }
    m.body(WHAT)?.fits_seq(s)?;
    if n > s.positions {
        return Err(shape(format!(
            "a prefix of {n} positions of a state of {}",
            s.positions
        )));
    }
    let at = s.keep_point(n);
    if at == 0 {
        return Err(shape(format!(
            "a prefix of {n} positions of a state of {} whose written end is {} drops keys a ring \
             no longer holds",
            s.positions, s.written_end
        )));
    }
    m.reset()?;
    m.run_rows(at as usize, WHAT, |gpu, _, body, _, _| {
        body.put_seq(gpu, s, at)?;
        Ok(false)
    })?;
    let (_, _, body) = m.body_parts(WHAT)?;
    let mark = s.mark.as_ref();
    let end = match mark {
        Some(mark) if !s.rings_keep(at) => mark.end,
        _ => s.written_end,
    };
    body.stand_at(at, end);
    body.mark = mark.filter(|m| m.at() <= at).cloned();
    Ok(at)
}

/// Host bytes one saved state of `positions` holds at `ctx` on `inputs`: full-attention layers
/// count `positions` rows in `inputs.kv.full_kv()`; sliding-window layers count their full FP16
/// ring.
#[must_use]
pub fn seq_bytes(inputs: &PlanInputs, ctx: usize, positions: usize) -> u64 {
    if ctx == 0 || positions == 0 {
        return 0;
    }
    let ctx_u = ctx as u64;
    let full_kv = inputs.kv.full_kv();
    let mut bytes = 0u64;
    for (layer, spec) in inputs.spec.layers.iter().enumerate() {
        let Mixer::Gqa(g) = &spec.mixer else {
            continue;
        };
        let device_rows = inputs.kv.rows_at(layer, ctx_u);
        let host_rows = saved_rows(device_rows, ctx_u, positions as u64);
        let kv = if g.window.is_none() {
            full_kv
        } else {
            KvPair::F16
        };
        let pos_bytes = kv
            .position_bytes(
                u64::from(g.kv_heads),
                u64::from(g.head_dim),
                u64::from(g.value_dim),
            )
            .unwrap_or_else(|| {
                let width = u64::from(g.head_dim).saturating_add(u64::from(g.value_dim));
                u64::from(g.kv_heads)
                    .saturating_mul(width)
                    .saturating_mul(size_of::<u16>() as u64)
            });
        bytes = bytes.saturating_add(host_rows.saturating_mul(pos_bytes));
    }
    bytes
}

fn saved_rows(device_rows: u64, ctx: u64, positions: u64) -> u64 {
    if device_rows == 0 || positions == 0 {
        0
    } else if device_rows >= ctx {
        positions.min(ctx)
    } else {
        device_rows
    }
}

fn quant_strides(fmt: KvPair) -> Result<(usize, usize, usize, usize), GpuError> {
    let k_cw = fmt
        .k
        .row_code_words(HEAD)
        .ok_or_else(|| shape("invalid k_fmt for head 128"))?;
    let v_cw = fmt
        .v
        .row_code_words(HEAD)
        .ok_or_else(|| shape("invalid v_fmt for head 128"))?;
    let k_su = fmt
        .k
        .row_scale_u16s(HEAD)
        .ok_or_else(|| shape("invalid k_fmt scales for head 128"))?;
    let v_su = fmt
        .v
        .row_scale_u16s(HEAD)
        .ok_or_else(|| shape("invalid v_fmt scales for head 128"))?;
    Ok((k_cw, v_cw, k_su, v_su))
}

impl GlimmerBody {
    fn fits_seq(&self, s: &GlimmerSeq) -> Result<(), GpuError> {
        if s.who.arch != self.who.arch || s.who.file != self.who.file || s.who.card != self.who.card
        {
            return Err(shape(format!(
                "a state of {} put back on {}",
                s.who, self.who
            )));
        }
        if s.who.ctx != self.ctx {
            return Err(shape(format!(
                "a state of {} positions put back on a body of {} positions",
                s.who.ctx, self.ctx
            )));
        }
        if s.full_kv != self.full_kv() {
            return Err(shape(format!(
                "a state in KV format {} put back on a body in {}",
                s.full_kv,
                self.full_kv()
            )));
        }
        let end = usize::try_from(s.written_end).unwrap_or(usize::MAX);
        if s.written_end < s.positions || end > self.ctx {
            return Err(shape(format!(
                "a state of {} positions whose written end is {} on stores of {}",
                s.positions, s.written_end, self.ctx
            )));
        }
        if s.layers.len() != self.stores.len() || s.layers.len() != self.bindings.len() {
            return Err(shape(format!(
                "a state of {} layers put back on a body of {}",
                s.layers.len(),
                self.stores.len()
            )));
        }
        for (i, (layer, (store, binding))) in s
            .layers
            .iter()
            .zip(self.stores.iter().zip(&self.bindings))
            .enumerate()
        {
            if layer.kv_heads != binding.kv_heads()
                || layer.rows != store.capacity()
                || layer.window != binding.window()
                || layer.storage.fmt() != store.kv_format()
            {
                return Err(shape(format!(
                    "layer {i}: a state of {} heads, {} rows, window {}, format {} put back on {} \
                     heads, {} rows, window {}, format {}",
                    layer.kv_heads,
                    layer.rows,
                    layer.window,
                    layer.storage.fmt(),
                    binding.kv_heads(),
                    store.capacity(),
                    binding.window(),
                    store.kv_format()
                )));
            }
            let ring = store.capacity() < self.ctx;
            let expect = if s.positions == 0 {
                0
            } else if ring {
                store.capacity()
            } else {
                usize::try_from(s.positions).unwrap_or(usize::MAX)
            };
            if layer.take != expect {
                return Err(shape(format!(
                    "layer {i}: a state holds {} rows a head of a store of {} rows at {} positions",
                    layer.take,
                    store.capacity(),
                    s.positions
                )));
            }
            let rows_total = layer
                .kv_heads
                .checked_mul(layer.take)
                .ok_or_else(|| shape(format!("layer {i}: saved row count overflow")))?;
            match &layer.storage {
                SavedStorage::F16 { k, v } => {
                    let want = rows_total.checked_mul(HEAD);
                    if want != Some(k.len()) || want != Some(v.len()) {
                        return Err(shape(format!(
                            "layer {i}: the saved f16 K and V rows are another shape"
                        )));
                    }
                }
                SavedStorage::Quant {
                    fmt,
                    k_codes,
                    v_codes,
                    scales,
                } => {
                    let (k_cw, v_cw, k_su, v_su) = quant_strides(*fmt)?;
                    if rows_total.checked_mul(k_cw) != Some(k_codes.len())
                        || rows_total.checked_mul(v_cw) != Some(v_codes.len())
                        || rows_total.checked_mul(k_su + v_su) != Some(scales.len())
                    {
                        return Err(shape(format!(
                            "layer {i}: the saved quantized K and V planes are another shape"
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    fn save_seq(&self, gpu: &Gpu, pos: u32) -> Result<GlimmerSeq, GpuError> {
        if self.held != pos {
            return Err(shape(format!(
                "a save at position {pos}; the stores stand at {} (reset after a call that failed \
                 part-way)",
                self.held
            )));
        }
        let positions = usize::try_from(pos).unwrap_or(usize::MAX);
        if positions > self.ctx {
            return Err(shape(format!(
                "a position {pos} past the {} the stores hold",
                self.ctx
            )));
        }
        let end = self.at.max(pos);
        if usize::try_from(end).unwrap_or(usize::MAX) > self.ctx {
            return Err(shape(format!(
                "a written end {end} past the {} the stores hold",
                self.ctx
            )));
        }
        if self.stores.len() != self.bindings.len() {
            return Err(shape(format!(
                "{} stores and {} layers",
                self.stores.len(),
                self.bindings.len()
            )));
        }
        let mut layers = Vec::with_capacity(self.stores.len());
        for (i, (store, binding)) in self.stores.iter().zip(&self.bindings).enumerate() {
            let rows = store.capacity();
            let ring = rows < self.ctx;
            if !ring && positions > rows {
                return Err(shape(format!(
                    "layer {i}: a position {pos} past a plane of {rows} rows"
                )));
            }
            let take = if pos == 0 {
                0
            } else if ring {
                rows
            } else {
                positions
            };
            let kv_heads = binding.kv_heads();
            held_store(i, store, kv_heads)?;
            let storage = alloc_storage(gpu.stream(), store, kv_heads, take)?;
            layers.push(SavedLayer {
                kv_heads,
                rows,
                window: binding.window(),
                take,
                storage,
            });
        }
        if pos > 0 {
            let stream = gpu.stream();
            let copied = read_layers(stream, &self.stores, &mut layers);
            let synced = sync_stream(stream);
            copied.and(synced)?;
        }
        Ok(GlimmerSeq {
            who: self.who.clone(),
            full_kv: self.full_kv(),
            positions: pos,
            written_end: end,
            layers,
            mark: self.mark.clone(),
            to_mark: false,
            beside: 0,
        })
    }

    /// Put the rings back as `mark` holds them, the written end with them.
    pub(crate) fn put_rings(&mut self, gpu: &Gpu, mark: &RingMark) -> Result<(), GpuError> {
        let stream = gpu.stream();
        let wrote = write_layers(stream, &mut self.stores, &mark.layers, 0, self.ctx);
        let synced = sync_stream(stream);
        wrote.and(synced)?;
        self.at = mark.end;
        Ok(())
    }

    fn put_seq(&mut self, gpu: &Gpu, s: &GlimmerSeq, at: u32) -> Result<(), GpuError> {
        self.clear_stores(gpu)?;
        let stream = gpu.stream();
        let mut wrote = write_layers(stream, &mut self.stores, &s.layers, at, self.ctx);
        if let Some(mark) = s
            .mark
            .as_ref()
            .filter(|_| wrote.is_ok() && !s.rings_keep(at))
        {
            wrote = write_layers(stream, &mut self.stores, &mark.layers, 0, self.ctx);
        }
        let synced = sync_stream(stream);
        wrote.and(synced)?;
        self.held = at;
        Ok(())
    }
}

fn held_store(layer: usize, store: &Cache, kv_heads: usize) -> Result<(), GpuError> {
    let rows = kv_heads
        .checked_mul(store.capacity())
        .ok_or_else(|| shape(format!("layer {layer}: store row count overflow")))?;
    match store.storage() {
        CacheStorage::F16 { k, v } => {
            let want = rows.checked_mul(HEAD);
            if want.is_some_and(|n| k.len() >= n && v.len() >= n) {
                return Ok(());
            }
            Err(shape(format!(
                "layer {layer}: an f16 store of {} and {} values, short of {kv_heads} heads of {} rows",
                k.len(),
                v.len(),
                store.capacity()
            )))
        }
        CacheStorage::Quant {
            fmt,
            k_codes,
            v_codes,
            scales,
        } => {
            let (k_cw, v_cw, k_su, v_su) = quant_strides(*fmt)?;
            let ok = rows.checked_mul(k_cw).is_some_and(|n| k_codes.len() >= n)
                && rows.checked_mul(v_cw).is_some_and(|n| v_codes.len() >= n)
                && rows
                    .checked_mul(k_su + v_su)
                    .is_some_and(|n| scales.len() >= n);
            if ok {
                return Ok(());
            }
            Err(shape(format!(
                "layer {layer}: quantized store ({fmt}) buffers shorter than {kv_heads} heads of {} rows",
                store.capacity()
            )))
        }
    }
}

/// Host memory for `take` rows of `store`, every page written ([`host_filled_beside`]): a card that walks the host's page
/// tables faults on each page a copy is the first to write.
fn alloc_storage(
    stream: &CudaStream,
    store: &Cache,
    kv_heads: usize,
    take: usize,
) -> Result<SavedStorage, GpuError> {
    let rows = kv_heads
        .checked_mul(take)
        .ok_or_else(|| shape("a layer's saved rows overflow usize"))?;
    match store.storage() {
        CacheStorage::F16 { .. } => {
            let n = rows
                .checked_mul(HEAD)
                .ok_or_else(|| shape("a layer's K or V rows overflow usize"))?;
            Ok(SavedStorage::F16 {
                k: host_filled_beside(stream, n)?,
                v: host_filled_beside(stream, n)?,
            })
        }
        CacheStorage::Quant { fmt, .. } => {
            let (k_cw, v_cw, k_su, v_su) = quant_strides(*fmt)?;
            let k_len = rows
                .checked_mul(k_cw)
                .ok_or_else(|| shape("quantized k_codes host alloc overflow"))?;
            let v_len = rows
                .checked_mul(v_cw)
                .ok_or_else(|| shape("quantized v_codes host alloc overflow"))?;
            let s_len = rows
                .checked_mul(k_su + v_su)
                .ok_or_else(|| shape("quantized scales host alloc overflow"))?;
            Ok(SavedStorage::Quant {
                fmt: *fmt,
                k_codes: host_filled_beside(stream, k_len)?,
                v_codes: host_filled_beside(stream, v_len)?,
                scales: host_filled_beside(stream, s_len)?,
            })
        }
    }
}

fn sync_stream(stream: &CudaStream) -> Result<(), GpuError> {
    stream.synchronize().map_err(|source| GpuError::Driver {
        op: Some("cuStreamSynchronize"),
        source,
    })
}

fn read_layers(
    stream: &CudaStream,
    stores: &[Cache],
    layers: &mut [SavedLayer],
) -> Result<(), GpuError> {
    for (i, (store, layer)) in stores.iter().zip(layers.iter_mut()).enumerate() {
        let store_rows = store.capacity();
        let host_rows = layer.take;
        let copy_rows = layer.take;
        let heads = layer.kv_heads;
        match (store.storage(), &mut layer.storage) {
            (CacheStorage::F16 { k: dk, v: dv }, SavedStorage::F16 { k: hk, v: hv }) => {
                let g = StrideCopy {
                    heads,
                    store_rows,
                    host_rows,
                    copy_rows,
                    row_elems: HEAD,
                    dev_elem_off: 0,
                    host_elem_off: 0,
                };
                copy_to_host(stream, dk, hk, g).map_err(|e| layer_err(i, e))?;
                copy_to_host(stream, dv, hv, g).map_err(|e| layer_err(i, e))?;
            }
            (
                CacheStorage::Quant {
                    fmt: dfmt,
                    k_codes: dkc,
                    v_codes: dvc,
                    scales: ds,
                },
                SavedStorage::Quant {
                    fmt: hfmt,
                    k_codes: hkc,
                    v_codes: hvc,
                    scales: hs,
                },
            ) if dfmt == hfmt => {
                let (k_cw, v_cw, k_su, v_su) = quant_strides(*dfmt)?;
                copy_to_host(
                    stream,
                    dkc,
                    hkc,
                    StrideCopy {
                        heads,
                        store_rows,
                        host_rows,
                        copy_rows,
                        row_elems: k_cw,
                        dev_elem_off: 0,
                        host_elem_off: 0,
                    },
                )
                .map_err(|e| layer_err(i, e))?;
                copy_to_host(
                    stream,
                    dvc,
                    hvc,
                    StrideCopy {
                        heads,
                        store_rows,
                        host_rows,
                        copy_rows,
                        row_elems: v_cw,
                        dev_elem_off: 0,
                        host_elem_off: 0,
                    },
                )
                .map_err(|e| layer_err(i, e))?;
                if k_su > 0 {
                    copy_to_host(
                        stream,
                        ds,
                        hs,
                        StrideCopy {
                            heads,
                            store_rows,
                            host_rows,
                            copy_rows,
                            row_elems: k_su,
                            dev_elem_off: 0,
                            host_elem_off: 0,
                        },
                    )
                    .map_err(|e| layer_err(i, e))?;
                }
                if v_su > 0 {
                    copy_to_host(
                        stream,
                        ds,
                        hs,
                        StrideCopy {
                            heads,
                            store_rows,
                            host_rows,
                            copy_rows,
                            row_elems: v_su,
                            dev_elem_off: heads * store_rows * k_su,
                            host_elem_off: heads * host_rows * k_su,
                        },
                    )
                    .map_err(|e| layer_err(i, e))?;
                }
            }
            _ => {
                return Err(shape(format!("layer {i}: storage format mismatch on save")));
            }
        }
    }
    Ok(())
}

fn write_layers(
    stream: &CudaStream,
    stores: &mut [Cache],
    layers: &[SavedLayer],
    at: u32,
    ctx: usize,
) -> Result<(), GpuError> {
    let at = usize::try_from(at).unwrap_or(usize::MAX);
    for (i, (store, layer)) in stores.iter_mut().zip(layers.iter()).enumerate() {
        let store_rows = store.capacity();
        let host_rows = layer.take;
        let copy_rows = if store_rows < ctx { layer.take } else { at };
        let heads = layer.kv_heads;
        match (store.storage(), &layer.storage) {
            (CacheStorage::F16 { k: dk, v: dv }, SavedStorage::F16 { k: hk, v: hv }) => {
                let g = StrideCopy {
                    heads,
                    store_rows,
                    host_rows,
                    copy_rows,
                    row_elems: HEAD,
                    dev_elem_off: 0,
                    host_elem_off: 0,
                };
                copy_to_device(stream, dk, hk, g).map_err(|e| layer_err(i, e))?;
                copy_to_device(stream, dv, hv, g).map_err(|e| layer_err(i, e))?;
            }
            (
                CacheStorage::Quant {
                    fmt: dfmt,
                    k_codes: dkc,
                    v_codes: dvc,
                    scales: ds,
                },
                SavedStorage::Quant {
                    fmt: hfmt,
                    k_codes: hkc,
                    v_codes: hvc,
                    scales: hs,
                },
            ) if dfmt == hfmt => {
                let (k_cw, v_cw, k_su, v_su) = quant_strides(*dfmt)?;
                copy_to_device(
                    stream,
                    dkc,
                    hkc,
                    StrideCopy {
                        heads,
                        store_rows,
                        host_rows,
                        copy_rows,
                        row_elems: k_cw,
                        dev_elem_off: 0,
                        host_elem_off: 0,
                    },
                )
                .map_err(|e| layer_err(i, e))?;
                copy_to_device(
                    stream,
                    dvc,
                    hvc,
                    StrideCopy {
                        heads,
                        store_rows,
                        host_rows,
                        copy_rows,
                        row_elems: v_cw,
                        dev_elem_off: 0,
                        host_elem_off: 0,
                    },
                )
                .map_err(|e| layer_err(i, e))?;
                if k_su > 0 {
                    copy_to_device(
                        stream,
                        ds,
                        hs,
                        StrideCopy {
                            heads,
                            store_rows,
                            host_rows,
                            copy_rows,
                            row_elems: k_su,
                            dev_elem_off: 0,
                            host_elem_off: 0,
                        },
                    )
                    .map_err(|e| layer_err(i, e))?;
                }
                if v_su > 0 {
                    copy_to_device(
                        stream,
                        ds,
                        hs,
                        StrideCopy {
                            heads,
                            store_rows,
                            host_rows,
                            copy_rows,
                            row_elems: v_su,
                            dev_elem_off: heads * store_rows * k_su,
                            host_elem_off: heads * host_rows * k_su,
                        },
                    )
                    .map_err(|e| layer_err(i, e))?;
                }
            }
            _ => {
                return Err(shape(format!(
                    "layer {i}: storage format mismatch on restore"
                )));
            }
        }
    }
    Ok(())
}

fn layer_err(layer: usize, err: GpuError) -> GpuError {
    match err {
        GpuError::Shape { what, detail } => GpuError::Shape {
            what,
            detail: format!("layer {layer}: {detail}"),
        },
        other => other,
    }
}

fn stride_spans_fit(dev_len: usize, host_len: usize, g: StrideCopy) -> Result<(), GpuError> {
    if g.copy_rows == 0 || g.row_elems == 0 {
        return Ok(());
    }
    let store_span = g
        .heads
        .checked_mul(g.store_rows)
        .and_then(|n| n.checked_mul(g.row_elems))
        .and_then(|n| n.checked_add(g.dev_elem_off))
        .ok_or_else(|| shape("device copy span overflows usize"))?;
    let host_span = g
        .heads
        .checked_mul(g.host_rows)
        .and_then(|n| n.checked_mul(g.row_elems))
        .and_then(|n| n.checked_add(g.host_elem_off))
        .ok_or_else(|| shape("host copy span overflows usize"))?;
    if g.copy_rows > g.store_rows
        || g.copy_rows > g.host_rows
        || store_span > dev_len
        || host_span > host_len
    {
        return Err(shape(format!(
            "a copy of {} heads, {} of {} store rows and {} host rows (row_elems={}), into \
             {dev_len} and {host_len} values",
            g.heads, g.copy_rows, g.store_rows, g.host_rows, g.row_elems
        )));
    }
    Ok(())
}

#[allow(
    clippy::disallowed_methods,
    reason = "the destinations are `alloc_storage`'s, every page written"
)]
fn copy_to_host<T>(
    stream: &CudaStream,
    dev: &DeviceBuffer<T>,
    host: &mut [T],
    g: StrideCopy,
) -> Result<(), GpuError> {
    stride_spans_fit(dev.len(), host.len(), g)?;
    if g.copy_rows == 0 || g.row_elems == 0 {
        return Ok(());
    }
    let elem_bytes = size_of::<T>();
    let n_bytes = g
        .copy_rows
        .checked_mul(g.row_elems)
        .and_then(|n| n.checked_mul(elem_bytes))
        .ok_or_else(|| shape("copy byte count overflows usize"))?;
    for h in 0..g.heads {
        let dev_elems = g.dev_elem_off + h * g.store_rows * g.row_elems;
        let dev_at = u64::try_from(dev_elems)
            .ok()
            .and_then(|n| n.checked_mul(elem_bytes as u64))
            .ok_or_else(|| shape("device byte offset overflows u64"))?;
        let host_at = g.host_elem_off + h * g.host_rows * g.row_elems;
        let dst = host
            .get_mut(host_at..)
            .ok_or_else(|| shape("a copy leaves the host rows"))?
            .as_mut_ptr();
        // SAFETY: `stride_spans_fit` bounds both spans inside their allocations; the caller
        // synchronizes `stream` before `host` is read or dropped.
        unsafe {
            memcpy_dtoh_async(
                dst,
                dev.cu_deviceptr() + dev_at,
                n_bytes,
                stream.cu_stream(),
            )
            .map_err(|source| GpuError::Driver {
                op: Some("cuMemcpyDtoHAsync_v2"),
                source,
            })?;
        }
    }
    Ok(())
}

fn copy_to_device<T>(
    stream: &CudaStream,
    dev: &DeviceBuffer<T>,
    host: &[T],
    g: StrideCopy,
) -> Result<(), GpuError> {
    stride_spans_fit(dev.len(), host.len(), g)?;
    if g.copy_rows == 0 || g.row_elems == 0 {
        return Ok(());
    }
    let elem_bytes = size_of::<T>();
    let n_bytes = g
        .copy_rows
        .checked_mul(g.row_elems)
        .and_then(|n| n.checked_mul(elem_bytes))
        .ok_or_else(|| shape("copy byte count overflows usize"))?;
    for h in 0..g.heads {
        let dev_elems = g.dev_elem_off + h * g.store_rows * g.row_elems;
        let dev_at = u64::try_from(dev_elems)
            .ok()
            .and_then(|n| n.checked_mul(elem_bytes as u64))
            .ok_or_else(|| shape("device byte offset overflows u64"))?;
        let host_at = g.host_elem_off + h * g.host_rows * g.row_elems;
        let src = host
            .get(host_at..)
            .ok_or_else(|| shape("a copy leaves the host rows"))?
            .as_ptr();
        // SAFETY: `stride_spans_fit` bounds both spans inside their allocations; the caller
        // synchronizes `stream` before `host` is dropped.
        unsafe {
            memcpy_htod_async(
                dev.cu_deviceptr() + dev_at,
                src,
                n_bytes,
                stream.cu_stream(),
            )
            .map_err(|source| GpuError::Driver {
                op: Some("cuMemcpyHtoDAsync_v2"),
                source,
            })?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::body::outruns;
    use super::*;
    use std::path::PathBuf;

    fn layer(rows: usize, window: usize) -> SavedLayer {
        SavedLayer {
            kv_heads: 2,
            rows,
            window,
            take: 0,
            storage: SavedStorage::F16 {
                k: Vec::new(),
                v: Vec::new(),
            },
        }
    }

    /// A state of `positions` on stores of 8,192: a plane and a ring of 2,560 rows over a window of
    /// 2,048, whose cuts reach `2560 - 2048 + 1 = 513` positions below the written end.
    fn state(positions: u32, mark: Option<(u32, u32)>) -> GlimmerSeq {
        let layers = || vec![layer(8192, 0), layer(2560, 2048)];
        GlimmerSeq {
            who: Identity {
                arch: "muse-glimmer",
                file: PathBuf::from("test.gguf"),
                card: "test".to_owned(),
                ctx: 8192,
            },
            full_kv: KvPair::F16,
            positions,
            written_end: positions,
            layers: layers(),
            mark: mark.map(|(at, end)| {
                Arc::new(RingMark {
                    at,
                    end,
                    layers: layers(),
                })
            }),
            to_mark: false,
            beside: 0,
        }
    }

    #[test]
    fn keep_point_respects_sliding_window_reach() {
        let seq = state(3000, None);
        assert_eq!(seq.keep_point(3000), 3000);
        assert_eq!(seq.keep_point(2600), 2600);
        assert_eq!(seq.keep_point(2487), 2487);
        // Past the 513-position reach, the ring overwrote needed keys -> 0.
        assert_eq!(seq.keep_point(2486), 0);
        assert_eq!(seq.keep_point(0), 0);
    }

    /// A cut too deep for the rings goes back to the mark's: to within its own reach below it, to the
    /// mark itself from between the two, and nowhere below. A mark whose rings were written past it
    /// reaches less far, and a draft that goes on from the mark alone takes every cut past it there.
    #[test]
    fn keep_point_goes_back_to_the_mark() {
        let seq = state(6000, Some((3000, 3000)));
        assert_eq!(seq.keep_point(5900), 5900);
        assert_eq!(seq.keep_point(4000), 3000);
        assert_eq!(seq.keep_point(2990), 2990);
        assert_eq!(seq.keep_point(2487), 2487);
        assert_eq!(seq.keep_point(2486), 0);
        let seq = state(6000, Some((3000, 3100)));
        assert_eq!(seq.keep_point(2587), 2587);
        assert_eq!(seq.keep_point(2586), 0);
        let seq = state(6000, Some((3000, 3000))).beside(0, true);
        assert_eq!(seq.keep_point(6000), 3000);
        assert_eq!(seq.keep_point(2990), 2990);
    }

    /// The mark taken at the last row [`GlimmerBody::mark_due`] lets by keeps a cut 128 positions below
    /// the prompt's end, where a schema's opening ids rode the prompt's call.
    #[test]
    fn a_mark_taken_when_due_reaches_below_the_prompts_end() {
        let past = (0..).take_while(|&n| !outruns(n, 1)).count() as u32;
        let seq = state(6000, Some((3000, 3000 + past)));
        assert_eq!(seq.keep_point(2872), 2872);
        assert_eq!(seq.keep_point(4000), 3000);
    }

    /// A mark copied when its rings already stood past their slack above it (600 positions here, of a
    /// reach of 513) is no place to go back to: the rows below it are overwritten. What the save's own
    /// rings keep still stands, for a draft that goes on from the mark alone too.
    #[test]
    fn keep_point_passes_over_a_mark_past_its_slack() {
        for to_mark in [false, true] {
            let seq = state(6000, Some((3000, 3600))).beside(0, to_mark);
            assert_eq!(seq.keep_point(5900), 5900, "to_mark {to_mark}");
            assert_eq!(seq.keep_point(4000), 0, "to_mark {to_mark}");
            assert_eq!(seq.keep_point(3000), 0, "to_mark {to_mark}");
        }
        // The save's own rings reach a mark the mark's do not.
        let seq = state(3500, Some((3000, 3600))).beside(0, true);
        assert_eq!(seq.keep_point(3500), 3000);
    }
}
