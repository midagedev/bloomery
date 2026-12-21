//! A Muse Glimmer sequence on the host ([`GlimmerSeq`]): every layer's K and V rows up to the
//! saved position, and the written end a later cut measures from. A full-attention layer keeps
//! `0..pos` rows; a sliding-window layer keeps its entire ring (`capacity` rows) because a cut's
//! slack reaches past the attention window.
//!
//! A save copies on the model's stream and synchronizes once at the end. A resume is refused by
//! name before any row is copied: a poisoned model; another file, card or context; another store
//! shape; a prefix of 0 positions (reset instead); a prefix past the state; or a prefix whose
//! depth a sliding-window ring no longer holds.

use bloomery_gpu::attention_h128::Cache;
use bloomery_gpu::checkpoint::saved::{Identity, SeqView};
use bloomery_gpu::{Gpu, GpuError, GpuModel};
use cuda_core::memory::{memcpy_dtoh_async, memcpy_htod_async};
use cuda_core::{CudaStream, DeviceBuffer};
use model::arch::glimmer::place::PlanInputs;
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

/// One layer's K and V on the host, packed head-major at stride [`SavedLayer::take`].
struct SavedLayer {
    kv_heads: usize,
    /// Physical rows the device store holds per head (`ctx` on a full layer, ring height otherwise).
    rows: usize,
    /// Attention window (`0` on a full layer).
    window: usize,
    /// Rows saved per head: `rows` on a window layer, `positions` on a full layer (`0` when empty).
    take: usize,
    k: Vec<u16>,
    v: Vec<u16>,
}

/// Copy geometry for one layer's K or V buffer.
#[derive(Clone, Copy)]
struct Heads {
    heads: usize,
    store_rows: usize,
    host_rows: usize,
    copy_rows: usize,
}

/// A Muse Glimmer sequence state on the host ([`seq_save`]).
pub struct GlimmerSeq {
    who: Identity,
    positions: u32,
    written_end: u32,
    layers: Vec<SavedLayer>,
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
            .fold(0usize, |n, layer| {
                n.saturating_add(layer.k.len())
                    .saturating_add(layer.v.len())
            })
            .saturating_mul(size_of::<u16>())
    }

    /// Longest prefix of at most `n` positions a resume can stand at, or `0` if any sliding-window
    /// ring no longer retains the required depth from `written_end`.
    #[must_use]
    pub fn keep_point(&self, n: u32) -> u32 {
        if self.positions == 0 || n == 0 {
            return 0;
        }
        let n = n.min(self.positions);
        let end = self.written_end;
        if n > end {
            return 0;
        }
        let depth = u64::from(end - n);
        let ctx = self.who.ctx as u64;
        let keeps = self.layers.iter().all(|layer| {
            runtime::stores::cut_depth_keeps(depth, layer.rows as u64, ctx, layer.window as u64)
        });
        if keeps { n } else { 0 }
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
    body.stand_at(at, s.written_end);
    Ok(at)
}

/// Host bytes one saved state of `positions` holds at `ctx` on `inputs`: full-attention layers
/// count `positions` rows; sliding-window layers count their full ring.
#[must_use]
pub fn seq_bytes(inputs: &PlanInputs, ctx: usize, positions: usize) -> u64 {
    if ctx == 0 || positions == 0 {
        return 0;
    }
    let ctx_u = ctx as u64;
    let mut bytes = 0u64;
    for (layer, spec) in inputs.spec.layers.iter().enumerate() {
        let Mixer::Gqa(g) = &spec.mixer else {
            continue;
        };
        let device_rows = inputs.kv.rows_at(layer, ctx_u);
        let host_rows = saved_rows(device_rows, ctx_u, positions as u64);
        let width = u64::from(g.head_dim).saturating_add(u64::from(g.value_dim));
        bytes = bytes.saturating_add(
            u64::from(g.kv_heads)
                .saturating_mul(host_rows)
                .saturating_mul(width)
                .saturating_mul(size_of::<u16>() as u64),
        );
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
            {
                return Err(shape(format!(
                    "layer {i}: a state of {} heads, {} rows, window {} put back on {} heads, {} \
                     rows, window {}",
                    layer.kv_heads,
                    layer.rows,
                    layer.window,
                    binding.kv_heads(),
                    store.capacity(),
                    binding.window()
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
            let expect_len = plane_len(layer.kv_heads, layer.take);
            if expect_len != Some(layer.k.len()) || expect_len != Some(layer.v.len()) {
                return Err(shape(format!(
                    "layer {i}: the saved K and V rows are another shape"
                )));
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
            layers.push(SavedLayer {
                kv_heads,
                rows,
                window: binding.window(),
                take,
                k: alloc_plane(kv_heads, take)?,
                v: alloc_plane(kv_heads, take)?,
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
            positions: pos,
            written_end: end,
            layers,
        })
    }

    fn put_seq(&mut self, gpu: &Gpu, s: &GlimmerSeq, at: u32) -> Result<(), GpuError> {
        self.clear_stores(gpu)?;
        let stream = gpu.stream();
        let wrote = write_layers(stream, &mut self.stores, &s.layers, at, self.ctx);
        let synced = sync_stream(stream);
        wrote.and(synced)?;
        self.held = at;
        Ok(())
    }
}

fn held_store(layer: usize, store: &Cache, kv_heads: usize) -> Result<(), GpuError> {
    let want = plane_len(kv_heads, store.capacity());
    if want.is_some_and(|n| store.k.len() >= n && store.v.len() >= n) {
        return Ok(());
    }
    Err(shape(format!(
        "layer {layer}: a store of {} and {} values, short of {kv_heads} heads of {} rows",
        store.k.len(),
        store.v.len(),
        store.capacity()
    )))
}

fn plane_len(heads: usize, rows: usize) -> Option<usize> {
    heads.checked_mul(rows).and_then(|n| n.checked_mul(HEAD))
}

fn alloc_plane(heads: usize, rows: usize) -> Result<Vec<u16>, GpuError> {
    let n = plane_len(heads, rows).ok_or_else(|| shape("a layer's K or V rows overflow usize"))?;
    Ok(vec![0u16; n])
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
        let heads = Heads {
            heads: layer.kv_heads,
            store_rows: store.capacity(),
            host_rows: layer.take,
            copy_rows: layer.take,
        };
        move_to_host(stream, &store.k, &mut layer.k, heads).map_err(|e| layer_err(i, e))?;
        move_to_host(stream, &store.v, &mut layer.v, heads).map_err(|e| layer_err(i, e))?;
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
        let copy_rows = if store.capacity() < ctx {
            layer.take
        } else {
            at
        };
        let heads = Heads {
            heads: layer.kv_heads,
            store_rows: store.capacity(),
            host_rows: layer.take,
            copy_rows,
        };
        move_to_device(stream, &store.k, &layer.k, heads).map_err(|e| layer_err(i, e))?;
        move_to_device(stream, &store.v, &layer.v, heads).map_err(|e| layer_err(i, e))?;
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

fn spans_fit(dev_len: usize, host_len: usize, g: Heads) -> Result<(), GpuError> {
    if g.copy_rows == 0 {
        return Ok(());
    }
    let (Some(store), Some(host_n)) = (
        plane_len(g.heads, g.store_rows),
        plane_len(g.heads, g.host_rows),
    ) else {
        return Err(shape("a layer's K or V rows overflow usize"));
    };
    if g.copy_rows > g.store_rows
        || g.copy_rows > g.host_rows
        || store > dev_len
        || host_n > host_len
    {
        return Err(shape(format!(
            "a copy of {} heads, {} of {} store rows and {} host rows, into {dev_len} and \
             {host_len} values",
            g.heads, g.copy_rows, g.store_rows, g.host_rows
        )));
    }
    Ok(())
}

fn row_bytes(rows: usize) -> Result<usize, GpuError> {
    rows.checked_mul(HEAD)
        .and_then(|n| n.checked_mul(size_of::<u16>()))
        .ok_or_else(|| shape("a layer's K or V rows overflow usize"))
}

fn byte_off(elems: usize) -> Result<u64, GpuError> {
    u64::try_from(elems)
        .ok()
        .and_then(|n| n.checked_mul(size_of::<u16>() as u64))
        .ok_or_else(|| shape("a layer's K or V rows overflow"))
}

fn head_at(h: usize, rows: usize) -> Result<(usize, u64), GpuError> {
    let elems = plane_len(h, rows).ok_or_else(|| shape("a layer's K or V rows overflow usize"))?;
    Ok((elems, byte_off(elems)?))
}

fn move_to_host(
    stream: &CudaStream,
    dev: &DeviceBuffer<u16>,
    host: &mut [u16],
    g: Heads,
) -> Result<(), GpuError> {
    spans_fit(dev.len(), host.len(), g)?;
    let n_bytes = row_bytes(g.copy_rows)?;
    if g.copy_rows == 0 || n_bytes == 0 {
        return Ok(());
    }
    for h in 0..g.heads {
        let (_, dev_at) = head_at(h, g.store_rows)?;
        let (host_at, _) = head_at(h, g.host_rows)?;
        let dst = host
            .get_mut(host_at..)
            .ok_or_else(|| shape("a copy leaves the host rows"))?
            .as_mut_ptr();
        // SAFETY: `spans_fit` bounds both spans inside their allocations; `host_at` is inside
        // `host`, and the caller synchronizes `stream` before `host` is read or dropped.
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

fn move_to_device(
    stream: &CudaStream,
    dev: &DeviceBuffer<u16>,
    host: &[u16],
    g: Heads,
) -> Result<(), GpuError> {
    spans_fit(dev.len(), host.len(), g)?;
    let n_bytes = row_bytes(g.copy_rows)?;
    if g.copy_rows == 0 || n_bytes == 0 {
        return Ok(());
    }
    for h in 0..g.heads {
        let (_, dev_at) = head_at(h, g.store_rows)?;
        let (host_at, _) = head_at(h, g.host_rows)?;
        let src = host
            .get(host_at..)
            .ok_or_else(|| shape("a copy leaves the host rows"))?
            .as_ptr();
        // SAFETY: `spans_fit` bounds both spans inside their allocations; `host_at` is inside
        // `host`, and the caller synchronizes `stream` before `host` is dropped.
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
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn keep_point_respects_sliding_window_reach() {
        let seq = GlimmerSeq {
            who: Identity {
                arch: "muse-glimmer",
                file: PathBuf::from("test.gguf"),
                card: "test".to_owned(),
                ctx: 8192,
            },
            positions: 3000,
            written_end: 3000,
            layers: vec![
                SavedLayer {
                    kv_heads: 2,
                    rows: 8192,
                    window: 0,
                    take: 3000,
                    k: Vec::new(),
                    v: Vec::new(),
                },
                SavedLayer {
                    kv_heads: 2,
                    rows: 2560,
                    window: 2048,
                    take: 2560,
                    k: Vec::new(),
                    v: Vec::new(),
                },
            ],
        };
        // Full prefix and cuts within `ring_cut_reach(2560, 2048) = 2560 - 2048 + 1 = 513`
        // positions keep the prefix.
        assert_eq!(seq.keep_point(3000), 3000);
        assert_eq!(seq.keep_point(2600), 2600);
        assert_eq!(seq.keep_point(2487), 2487);
        // Past the 513-position reach, the ring overwrote needed keys -> 0.
        assert_eq!(seq.keep_point(2486), 0);
        assert_eq!(seq.keep_point(0), 0);
    }
}
