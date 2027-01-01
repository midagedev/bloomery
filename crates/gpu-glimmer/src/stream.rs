//! The host layers of a split trunk ([`crate::host`]) run on the card for a prompt's units: one
//! layer's worth of card room (the slots) takes each host layer's projections in turn, straight
//! from the file's map, beside every host layer's norms and joins, which stay resident. A unit of
//! [`STREAM_ROWS`] rows or more walks the host layers here over the pass's own buffers and launches
//! ([`Fixed::layers`]), its keys and values read back into the host's sequence, so a step, a verify
//! and a shorter unit go on from it on the host.
//!
//! The copy of every host layer's bytes is the unit's fixed cost, whatever its rows; the host's own
//! walk costs by the row. [`STREAM_ROWS`] is where the two meet.

use bloomery_gpu::attention_h128::{Binding, Cache};
use bloomery_gpu::model::refuse_reserve_past;
use bloomery_gpu::site::{SiteTy, WideActs, WideForms, of_resident};
use bloomery_gpu::weights::{DevWeight, Weights, resident_size};
use bloomery_gpu::{Gpu, GpuError};
use cuda_core::memory::{memcpy_dtoh_async, memcpy_htod_async};
use cuda_core::{CudaStream, DeviceBuffer, PinnedHostBuffer};
use gguf::{GgmlType, Split, TensorInfo};
use model::arch::glimmer::names;
use model::arch::glimmer::place::{self, PlanInputs};
use models::{Mixer, ModelSpec};

use crate::body::{GlimmerModel, HEAD, Layer, WHAT, shape};
use crate::host::HostHead;
use crate::pass::{PASS_ROWS, Pass};
use crate::step::{Fixed, Stores, Walk};

/// The fewest rows of a unit the card runs the host layers for: the copies of every layer's bytes cost
/// about what this many rows cost the host's own walk.
pub const STREAM_ROWS: usize = 24;

/// A layer's projections: what the slots hold.
const SITES: [&str; 8] = [
    names::ATTN_Q,
    names::ATTN_K,
    names::ATTN_V,
    names::ATTN_GATE,
    names::ATTN_OUTPUT,
    names::FFN_GATE,
    names::FFN_UP,
    names::FFN_DOWN,
];

/// A layer's norms.
const NORMS: [&str; 6] = [
    names::ATTN_NORM,
    names::ATTN_Q_NORM,
    names::ATTN_K_NORM,
    names::POST_ATTN_NORM,
    names::FFN_NORM,
    names::POST_FFW_NORM,
];

fn err(s: impl std::fmt::Display) -> GpuError {
    shape(format!("host layers on the card: {s}"))
}

fn driver(op: &'static str) -> impl Fn(cuda_core::DriverError) -> GpuError {
    move |source| GpuError::Driver {
        op: Some(op),
        source,
    }
}

fn info<'a>(split: &'a Split, l: usize, stem: &str) -> Result<&'a TensorInfo, GpuError> {
    let name = names::blk(l, stem);
    split
        .find(&name)
        .map(|(_, t)| t)
        .ok_or_else(|| err(format!("no {name}")))
}

/// The card room of one projection in one file type: a resident tensor under the name of the layer
/// whose bytes it was last given.
struct Slot {
    stem: &'static str,
    ty: GgmlType,
    layer: usize,
}

/// The slots `split`'s first `layers` layers need: one a projection and type, at the first layer
/// that has it.
fn slots_of(split: &Split, layers: usize) -> Result<Vec<Slot>, GpuError> {
    let mut slots: Vec<Slot> = Vec::new();
    for layer in 0..layers {
        for stem in SITES {
            let ty = info(split, layer, stem)?.ty;
            if !slots.iter().any(|s| s.stem == stem && s.ty == ty) {
                slots.push(Slot { stem, ty, layer });
            }
        }
    }
    Ok(slots)
}

/// The device bytes [`attach`] makes for the first `layers` layers of `split` at `ctx` positions,
/// at most: what the plan's prompt reserve holds beside the pass's own ([`crate::pass::pass_bytes_of`]).
pub fn stream_bytes(split: &Split, layers: usize, ctx: usize) -> Result<u64, GpuError> {
    if layers == 0 {
        return Ok(0);
    }
    let mut bytes = 0usize;
    for s in slots_of(split, layers)? {
        let t = info(split, s.layer, s.stem)?;
        let k = t.dims.first().copied().unwrap_or(1) as usize;
        let rows = t.dims.get(1).copied().unwrap_or(1) as usize;
        bytes += resident_size(t.ty, k, rows)
            .ok_or_else(|| err(format!("{}: no resident size as {:?}", t.name, t.ty)))?;
    }
    for l in 0..layers {
        for stem in NORMS {
            bytes += info(split, l, stem)?.nbytes as usize;
        }
        // The two joins: the post-norm's gain and the residual's, with their few words.
        bytes += 2 * (2 * info(split, l, names::POST_ATTN_NORM)?.nbytes as usize + 256);
    }
    let inputs = place::plan_inputs(split).map_err(err)?;
    let (mut ring, mut plane) = (0, 0);
    for s in &inputs.spec.layers[..layers] {
        let Mixer::Gqa(g) = &s.mixer else {
            return Err(err("a layer that is not GQA"));
        };
        let rows = runtime::stores::Rows::Ring.count(g.window.map(u64::from), ctx as u64) as usize;
        let one = 2 * g.kv_heads as usize * rows * HEAD * size_of::<u16>();
        let side = if g.window.is_some() {
            &mut ring
        } else {
            &mut plane
        };
        *side = one.max(*side);
    }
    Ok((bytes + ring + plane) as u64)
}

/// The forms the pass's activations take for the projections `stems` of layers `at`.
fn forms(split: &Split, at: std::ops::Range<usize>, stems: &[&str]) -> Result<WideForms, GpuError> {
    let mut tys = Vec::new();
    for l in at {
        for stem in stems {
            let t = info(split, l, stem)?;
            tys.push(SiteTy::of_ggml(t.ty).ok_or_else(|| err(format!("{}: {:?}", t.name, t.ty)))?);
        }
    }
    Ok(WideActs::wants_of(&tys))
}

/// The host layers' card side.
pub(crate) struct Stream {
    w: Weights,
    slots: Vec<Slot>,
    bindings: Vec<Binding>,
    layers: Vec<Layer>,
    /// Each layer's gate, up and down types.
    tys: Vec<[SiteTy; 3]>,
    /// A sliding layer's keys and values, and a full layer's: each layer's own are copied in before
    /// it runs.
    ring: Option<Cache>,
    plane: Option<Cache>,
    /// Where a unit's new keys and values land: a layer's K then V, `[head][row][HEAD]`.
    back: PinnedHostBuffer<u16>,
    ctx: usize,
}

impl Stream {
    fn new(
        gpu: &Gpu,
        split: &Split,
        spec: &ModelSpec,
        (layers, ctx): (usize, usize),
    ) -> Result<Stream, GpuError> {
        let stream = gpu.stream();
        let mut slots = slots_of(split, layers)?;
        let first: Vec<String> = slots.iter().map(|s| names::blk(s.layer, s.stem)).collect();
        let norms: Vec<String> = (0..layers)
            .flat_map(|l| NORMS.map(|n| names::blk(l, n)))
            .collect();
        let mut w = Weights::load_where(stream, split, |n| {
            first.iter().chain(&norms).any(|name| name == n)
        })?;
        let hidden = spec.hidden as usize;
        let (mut ring, mut plane) = (None, None);
        let (mut bindings, mut made, mut tys) = (Vec::new(), Vec::new(), Vec::new());
        for (l, s) in spec.layers[..layers].iter().enumerate() {
            name_slots(&mut w, &mut slots, split, l)?;
            let b = Binding::load(split, &w, l, s, hidden, spec.rms_eps, ctx)?;
            let cache = if b.window() == 0 {
                &mut plane
            } else {
                &mut ring
            };
            if cache.is_none() {
                *cache = Some(Cache::new(gpu, &b)?);
            }
            let (layer, _) = Layer::load(gpu, &w, (l, s), hidden)?;
            let ty = |name: &String| {
                of_resident(w.resident(WHAT, name)?)
                    .ok_or_else(|| err(format!("{name}: no site type")))
            };
            tys.push([
                ty(&layer.sites[0])?,
                ty(&layer.sites[1])?,
                ty(&layer.sites[2])?,
            ]);
            bindings.push(b);
            made.push(layer);
        }
        let kv = bindings.first().map_or(0, Binding::kv_heads);
        Ok(Stream {
            w,
            slots,
            bindings,
            layers: made,
            tys,
            ring,
            plane,
            back: bloomery_gpu::pinned_zeroed(
                gpu.context(),
                layers * 2 * kv * PASS_ROWS * HEAD,
                "cuMemAllocHost (the rolled-back rows)",
            )?,
            ctx,
        })
    }

    fn bytes(&self) -> usize {
        let caches = self.ring.iter().chain(&self.plane);
        let joins = self
            .layers
            .iter()
            .map(|l| l.attn_join.bytes() + l.ffn_join.bytes());
        self.w.resident_bytes() + caches.map(Cache::bytes).sum::<usize>() + joins.sum::<usize>()
    }

    /// Whether a unit of `m` rows from `at` runs here.
    pub(crate) fn takes(&self, m: usize, at: u32) -> bool {
        m >= STREAM_ROWS && at as usize + m <= self.ctx
    }

    /// Every host layer over `walk`'s rows (`b.s.x` in and out), `head`'s sequence the keys below
    /// them. The new keys and values are in flight to the read-back page on return, and the taps'
    /// rows to `head`'s.
    #[allow(
        clippy::disallowed_methods,
        reason = "a tap's rows are resized, so written, before the copy"
    )]
    pub(crate) fn walk(
        &mut self,
        fx: &Fixed<'_>,
        walk: &mut Walk<'_>,
        head: &mut HostHead,
    ) -> Result<(), GpuError> {
        let (stream, m, at) = (fx.gpu.stream(), walk.m, walk.at);
        for l in 0..self.layers.len() {
            head.tap(l, m, |rows| {
                // SAFETY: `s.x` holds the walk's `m` rows and `rows` that many floats, which the
                // caller leaves alone until it has waited for the stream.
                unsafe {
                    memcpy_dtoh_async(
                        rows.as_mut_ptr(),
                        walk.b.s.x.cu_deviceptr(),
                        size_of_val(rows),
                        stream.cu_stream(),
                    )
                }
                .map_err(driver("cuMemcpyDtoHAsync_v2"))
            })?;
            name_slots(&mut self.w, &mut self.slots, head.split(), l)?;
            self.fill_slots(stream, head.split(), l)?;
            let b = &self.bindings[l];
            let cache = if b.window() == 0 {
                self.plane.as_mut()
            } else {
                self.ring.as_mut()
            }
            .ok_or_else(|| err(format!("no store for layer {l}")))?;
            put_keys(stream, cache, head, l, at as usize)?;
            let wide = walk
                .wide
                .as_deref_mut()
                .ok_or_else(|| err("a walk without the wide arm"))?;
            let own = wide.set_first(self.tys[l]);
            let one = Fixed {
                w: &self.w,
                bindings: std::slice::from_ref(b),
                layers: std::slice::from_ref(&self.layers[l]),
                host: None,
                joins: false,
                ..*fx
            };
            let r = one.layers(
                &mut Walk {
                    m,
                    at,
                    stores: Stores::One(std::slice::from_mut(cache)),
                    words: None,
                    b: walk.b,
                    by: walk.by,
                    taps: &mut None,
                    draft: None,
                    wide: Some(wide),
                },
                None,
            );
            wide.set_first(own);
            r?;
            let page = 2 * b.kv_heads() * m * HEAD;
            let back = &mut self.back.as_mut_slice()[l * page..(l + 1) * page];
            take_keys(stream, cache, back, (at as usize, m))?;
        }
        Ok(())
    }

    /// The `m` rows' keys and values the last walk read back, layer by layer; the stream has been
    /// waited for.
    pub(crate) fn back(&self, m: usize) -> impl Iterator<Item = (&[u16], &[u16])> {
        let half = self.bindings.first().map_or(0, Binding::kv_heads) * m * HEAD;
        self.back
            .as_slice()
            .chunks_exact(2 * half)
            .take(self.layers.len())
            .map(move |p| p.split_at(half))
    }

    /// Layer `l`'s projections from the file's map into the slots that carry its names.
    fn fill_slots(&self, stream: &CudaStream, split: &Split, l: usize) -> Result<(), GpuError> {
        for stem in SITES {
            let name = names::blk(l, stem);
            let bytes = split.data(&name).map_err(err)?;
            let DevWeight::KQuant { w, .. } = self.w.resident(WHAT, &name)? else {
                return Err(err(format!("{name} is not held as the file's blocks")));
            };
            if bytes.len() > w.buf().num_bytes() {
                return Err(err(format!("{name}: {} bytes past its slot", bytes.len())));
            }
            // SAFETY: the slot holds at least the tensor's bytes, the map outlives the walk, and the
            // copy is ordered on the engine stream after the launches that read the slot's last layer
            // and before those that read this one.
            unsafe {
                memcpy_htod_async(
                    w.buf().cu_deviceptr(),
                    bytes.as_ptr(),
                    bytes.len(),
                    stream.cu_stream(),
                )
            }
            .map_err(driver("cuMemcpyHtoDAsync_v2"))?;
        }
        Ok(())
    }
}

/// Give the slots of layer `l`'s projection types its names, so its binding finds them.
fn name_slots(
    w: &mut Weights,
    slots: &mut [Slot],
    split: &Split,
    l: usize,
) -> Result<(), GpuError> {
    for stem in SITES {
        let ty = info(split, l, stem)?.ty;
        let slot = slots
            .iter_mut()
            .find(|s| s.stem == stem && s.ty == ty)
            .ok_or_else(|| err(format!("no slot for {stem} as {ty:?}")))?;
        if slot.layer != l {
            w.rename(&names::blk(slot.layer, stem), names::blk(l, stem))?;
            slot.layer = l;
        }
    }
    Ok(())
}

/// The runs of positions `from .. to` in a store of `rows` rows addressed by position: each a first
/// position, its row and its length.
fn runs(from: usize, to: usize, rows: usize) -> impl Iterator<Item = (usize, usize, usize)> {
    let mut p = from;
    std::iter::from_fn(move || {
        (p < to).then(|| {
            let (at, row) = (p, p % rows);
            let n = (to - p).min(rows - row);
            p += n;
            (at, row, n)
        })
    })
}

fn row_ptr(plane: &DeviceBuffer<u16>, row: usize) -> u64 {
    plane.cu_deviceptr() + (row * HEAD * size_of::<u16>()) as u64
}

/// The keys and values layer `l`'s rows from `at` on read, from the host's sequence into `cache`.
fn put_keys(
    stream: &CudaStream,
    cache: &mut Cache,
    head: &HostHead,
    l: usize,
    at: usize,
) -> Result<(), GpuError> {
    let rows = cache.capacity();
    for h in 0..cache.kv_heads() {
        let (from, k, v) = head.keys(l, h, at)?;
        for (plane, src) in [(cache.k_f16()?, k), (cache.v_f16()?, v)] {
            for (p, row, n) in runs(from, at, rows) {
                let src = &src[(p - from) * HEAD..][..n * HEAD];
                // SAFETY: `row + n <= rows`, so the run is inside head `h`'s rows of the plane; the
                // host's sequence is not written before the stream has been waited for.
                unsafe {
                    memcpy_htod_async(
                        row_ptr(plane, h * rows + row),
                        src.as_ptr(),
                        size_of_val(src),
                        stream.cu_stream(),
                    )
                }
                .map_err(driver("cuMemcpyHtoDAsync_v2"))?;
            }
        }
    }
    Ok(())
}

/// The `m` rows from `at` of `cache` into `back`: K then V, `[head][row][HEAD]`.
#[allow(
    clippy::disallowed_methods,
    reason = "the destination is the pinned read-back page"
)]
fn take_keys(
    stream: &CudaStream,
    cache: &Cache,
    back: &mut [u16],
    (at, m): (usize, usize),
) -> Result<(), GpuError> {
    let rows = cache.capacity();
    let mut heads = back.chunks_exact_mut(m * HEAD);
    for plane in [cache.k_f16()?, cache.v_f16()?] {
        for h in 0..cache.kv_heads() {
            let dst = heads.next().ok_or_else(|| err("a short read-back page"))?;
            for (p, row, n) in runs(at, at + m, rows) {
                let dst = &mut dst[(p - at) * HEAD..][..n * HEAD];
                // SAFETY: as `put_keys`'s; the page is read after the stream has been waited for.
                unsafe {
                    memcpy_dtoh_async(
                        dst.as_mut_ptr(),
                        row_ptr(plane, h * rows + row),
                        size_of_val(dst),
                        stream.cu_stream(),
                    )
                }
                .map_err(driver("cuMemcpyDtoHAsync_v2"))?;
            }
        }
    }
    Ok(())
}

/// Give the split trunk `m` the card side of its host layers, for units at positions below `ctx`:
/// after its host part and its pass, whose buffers the layers run over. `false`, and the host goes
/// on running every unit, where the pass holds no activation form a host layer's projection reads.
/// Refused by name: no host part, no pass, bytes past the plan's prompt reserve.
pub fn attach(m: &mut GlimmerModel, inputs: &PlanInputs, ctx: usize) -> Result<bool, GpuError> {
    const WHAT_A: &str = "glimmer::stream::attach";
    let (gpu, _, body) = m.body_parts(WHAT_A)?;
    let (Some(host), Some(pass)) = (body.host.as_mut(), body.pass.as_ref()) else {
        return Err(err("a trunk with no host part, or no prompt pass"));
    };
    let split = host.head().split();
    let layers = host.head().layers();
    let spec = place::plan_inputs(split).map_err(err)?.spec;
    let ctx = ctx.min(body.ctx);
    for stems in [&SITES[..4], &SITES[4..5], &SITES[5..7], &SITES[7..]] {
        let ours = forms(split, 0..layers, stems)?;
        if ours != WideForms::q8(true, false)
            || forms(split, layers..spec.layers.len(), stems)?.union(ours)
                != forms(split, layers..spec.layers.len(), stems)?
        {
            return Ok(false);
        }
    }
    let reserve = inputs.prompt_reserve.saturating_sub(Pass::planned(pass));
    let parts = "the host layers' slots, norms, joins and stores";
    let planned = stream_bytes(split, layers, ctx)?;
    refuse_reserve_past(WHAT_A, "host layers' card side", reserve, planned, parts)?;
    let made = Stream::new(gpu, split, &spec, (layers, ctx))?;
    refuse_reserve_past(
        WHAT_A,
        "host layers' card side",
        reserve,
        made.bytes() as u64,
        parts,
    )?;
    host.set_stream(made);
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::runs;

    /// A store's rows wrap at its capacity: the window before a unit is one run, or two around the
    /// end.
    #[test]
    fn runs_wrap_at_the_capacity() {
        assert_eq!(runs(0, 5, 8).collect::<Vec<_>>(), [(0, 0, 5)]);
        assert_eq!(runs(6, 11, 8).collect::<Vec<_>>(), [(6, 6, 2), (8, 0, 3)]);
        assert_eq!(runs(8, 16, 8).collect::<Vec<_>>(), [(8, 0, 8)]);
        assert_eq!(runs(3, 3, 8).count(), 0);
    }
}
