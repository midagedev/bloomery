//! The two primitives every module needs, written once — reference
//! implementations, fast path in `crates/q3k-cpu`. Accumulation is f32 in
//! ggml's own order (one row at a time, k ascending): a different order moves
//! the last bit, which is what lets the gates stay tight.

use crate::down_tap::DownTap;
use crate::ffn::swiglu_timed;
use crate::moe::TierSlots;
use crate::profile;
use crate::r8file::{R8Error, R8Source, Sidecar};
use gguf::{GgmlType, Gguf, Split, TensorInfo, dequant_row, quantize_activations};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;
use threads::CcdMap;

/// A 2-D activation block in ggml's layout: `ne0` contiguous, `ne1` strides by
/// `ne0`; token `t` lives at `data[t*ne0..(t+1)*ne0]` (oracle, `docs/oracle.md`).
///
/// Buffers are recycled: `Drop` hands `data` to a per-thread free list and the
/// constructors take from it, so a steady-state step does not go to malloc for
/// activations (`tests/alloc.rs` pins the count).
#[derive(PartialEq, Debug)]
pub struct Tensor2 {
    pub ne0: usize,
    pub ne1: usize,
    pub data: Vec<f32>,
}

thread_local! {
    /// Per-thread recycled `Vec<f32>` storage, bucketed by size class: the
    /// activations (`Tensor2`) and the scalar-path quantization buffers are the
    /// same shape of allocation, and a step cycles several sizes at once — a
    /// flat list that fills rejects every later drop and starves exactly the
    /// sizes it exists to serve.
    static F32_BLOCKS: RefCell<Vec<Vec<Vec<f32>>>> = const { RefCell::new(Vec::new()) };
    /// The byte-shaped sibling, for the fused path's quantized columns.
    static U8_BLOCKS: RefCell<Vec<Vec<Vec<u8>>>> = const { RefCell::new(Vec::new()) };
}
/// Free-list depth per size class. One decode step's working set fits: the
/// widest class holds the sixteen per-head activation blocks `wv_b_heads`
/// gathers, plus headroom for transients.
const CLASS_DEPTH: usize = 32;

/// The bucket a capacity of `n` lives in: the power-of-two floor. A take's
/// capacity window `[n, 2n)` never crosses more than one bucket boundary, so a
/// search walks at most two.
fn class_of(n: usize) -> usize {
    n.ilog2() as usize
}

fn take_f32(n: usize) -> Vec<f32> {
    if n == 0 {
        return Vec::new();
    }
    let hit = F32_BLOCKS
        .try_with(|p| {
            let mut p = p.borrow_mut();
            let c = class_of(n);
            [c, c + 1].into_iter().find_map(|cls| {
                p.get_mut(cls).and_then(|b| {
                    let i = b
                        .iter()
                        .position(|b| b.capacity() >= n && b.capacity() <= 2 * n)?;
                    Some(b.swap_remove(i))
                })
            })
        })
        .ok()
        .flatten();
    match hit {
        Some(mut b) => {
            // Stale cells stay: only a block shorter than `n` is extended.
            if b.len() >= n {
                b.truncate(n);
            } else {
                b.resize(n, 0.0);
            }
            b
        }
        None => vec![0.0f32; n],
    }
}

fn give_f32(b: Vec<f32>) {
    if b.capacity() == 0 {
        return;
    }
    let _ = F32_BLOCKS.try_with(|p| {
        let mut p = p.borrow_mut();
        let cls = class_of(b.capacity());
        if p.len() <= cls {
            p.resize_with(cls + 1, Vec::new);
        }
        if p[cls].len() < CLASS_DEPTH {
            p[cls].push(b);
        }
    });
}

fn take_u8(n: usize) -> Vec<u8> {
    if n == 0 {
        return Vec::new();
    }
    let hit = U8_BLOCKS
        .try_with(|p| {
            let mut p = p.borrow_mut();
            let c = class_of(n);
            [c, c + 1].into_iter().find_map(|cls| {
                p.get_mut(cls).and_then(|b| {
                    let i = b
                        .iter()
                        .position(|b| b.capacity() >= n && b.capacity() <= 2 * n)?;
                    Some(b.swap_remove(i))
                })
            })
        })
        .ok()
        .flatten();
    match hit {
        Some(mut b) => {
            // Stale cells stay: only a block shorter than `n` is extended.
            if b.len() >= n {
                b.truncate(n);
            } else {
                b.resize(n, 0);
            }
            b
        }
        None => vec![0u8; n],
    }
}

fn give_u8(b: Vec<u8>) {
    if b.capacity() == 0 {
        return;
    }
    let _ = U8_BLOCKS.try_with(|p| {
        let mut p = p.borrow_mut();
        let cls = class_of(b.capacity());
        if p.len() <= cls {
            p.resize_with(cls + 1, Vec::new);
        }
        if p[cls].len() < CLASS_DEPTH {
            p[cls].push(b);
        }
    });
}

/// `BLOOMERY_POISON=1` fills every `scratch` block with NaN, so a kernel that
/// leaves a cell unwritten fails the gates loudly instead of reading a stale value.
pub(crate) fn poison() -> bool {
    static P: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("BLOOMERY_POISON").is_ok_and(|v| v != "0"))
}

/// A block of `n` f32 off the free list, contents unspecified (stale, never
/// uninitialized). The capacity window keeps a logits-sized block from being spent
/// on a 2048-wide request.
fn take_block(n: usize) -> Vec<f32> {
    take_f32(n)
}

impl Drop for Tensor2 {
    fn drop(&mut self) {
        // `try_with`: a block dropped during thread teardown just frees.
        give_f32(std::mem::take(&mut self.data));
    }
}

impl Clone for Tensor2 {
    fn clone(&self) -> Self {
        let mut out = Self::scratch(self.ne0, self.ne1);
        out.data.copy_from_slice(&self.data);
        out
    }
}

impl Tensor2 {
    pub fn zeros(ne0: usize, ne1: usize) -> Self {
        let mut data = take_block(ne0 * ne1);
        data.fill(0.0);
        Self { ne0, ne1, data }
    }

    /// A block whose every cell the caller is about to write; reading one first
    /// is a bug (`BLOOMERY_POISON` makes it a NaN).
    pub fn scratch(ne0: usize, ne1: usize) -> Self {
        let mut data = take_block(ne0 * ne1);
        if poison() {
            data.fill(f32::NAN);
        }
        Self { ne0, ne1, data }
    }

    pub fn from_vec(ne0: usize, ne1: usize, data: Vec<f32>) -> Self {
        assert_eq!(
            data.len(),
            ne0 * ne1,
            "Tensor2 data length must be ne0 * ne1"
        );
        Self { ne0, ne1, data }
    }

    /// The values, leaving the free list out of it (`Drop` forbids moving `data` out).
    pub fn into_data(mut self) -> Vec<f32> {
        std::mem::take(&mut self.data)
    }

    /// Column `i`, i.e. token `i`'s `ne0` contiguous values.
    pub fn col(&self, i: usize) -> &[f32] {
        &self.data[i * self.ne0..(i + 1) * self.ne0]
    }

    pub fn col_mut(&mut self, i: usize) -> &mut [f32] {
        &mut self.data[i * self.ne0..(i + 1) * self.ne0]
    }

    /// Give the block `ne1` columns of its `ne0` in place, inside the capacity
    /// it was made with, so a block made once for its widest use serves
    /// narrower calls without a take. Cells past the old length are stale
    /// zeros (NaN under `BLOOMERY_POISON`); the caller writes every cell it
    /// reads. Growing past the capacity would allocate and panics instead.
    pub fn set_cols(&mut self, ne1: usize) {
        let n = self.ne0 * ne1;
        assert!(
            n <= self.data.capacity(),
            "Tensor2::set_cols: {ne1} columns of {} past the block's capacity {}",
            self.ne0,
            self.data.capacity()
        );
        self.data.resize(n, if poison() { f32::NAN } else { 0.0 });
        self.ne1 = ne1;
    }

    /// The whole block as a [`Tensor2View`]. A block whose `data` does not
    /// hold `ne0 · ne1` values (the fields are public) panics by name.
    pub fn view(&self) -> Tensor2View<'_> {
        assert!(
            self.ne0.checked_mul(self.ne1) == Some(self.data.len()),
            "Tensor2::view: {} values for [{}, {}]",
            self.data.len(),
            self.ne0,
            self.ne1
        );
        Tensor2View {
            ne0: self.ne0,
            ne1: self.ne1,
            data: &self.data,
        }
    }
}

/// A borrowed block in [`Tensor2`]'s layout: `ne1` columns of `ne0`
/// contiguous values, column `t` at `data[t·ne0..(t + 1)·ne0]`. Made over any
/// slice of exactly `ne0 · ne1` values ([`Tensor2View::new`]) — a window of a
/// page-locked buffer, say — or lent by a block ([`Tensor2::view`]). Every
/// read through it is a read of that slice, so a view of a block reads what
/// the block holds, value for value.
#[derive(Clone, Copy, Debug)]
pub struct Tensor2View<'a> {
    ne0: usize,
    ne1: usize,
    data: &'a [f32],
}

impl<'a> Tensor2View<'a> {
    /// `ne1` columns of `ne0` values over `data`; a `data` of any other
    /// length is refused by name.
    pub fn new(
        data: &'a [f32],
        ne0: usize,
        ne1: usize,
    ) -> Result<Tensor2View<'a>, crate::ModelError> {
        if ne0.checked_mul(ne1) != Some(data.len()) {
            return Err(crate::ModelError::Shape {
                what: "Tensor2View: data must hold ne0 · ne1 values",
                want_ne0: ne0,
                want_ne1: ne1,
                got_ne0: data.len(),
                got_ne1: 1,
            });
        }
        Ok(Tensor2View { ne0, ne1, data })
    }

    /// Values per column.
    pub fn ne0(self) -> usize {
        self.ne0
    }

    /// Columns.
    pub fn ne1(self) -> usize {
        self.ne1
    }

    /// Every value, column after column.
    pub fn data(self) -> &'a [f32] {
        self.data
    }

    /// Column `i`, i.e. token `i`'s `ne0` contiguous values.
    pub fn col(self, i: usize) -> &'a [f32] {
        &self.data[i * self.ne0..(i + 1) * self.ne0]
    }

    /// The same block: the same first value's address and the same shape —
    /// the identity a group's quantization sharing keys on.
    pub(crate) fn same_block(self, other: Tensor2View<'_>) -> bool {
        std::ptr::eq(self.data.as_ptr(), other.data.as_ptr())
            && (self.ne0, self.ne1) == (other.ne0, other.ne1)
    }
}

impl<'a> From<&'a Tensor2> for Tensor2View<'a> {
    fn from(t: &'a Tensor2) -> Tensor2View<'a> {
        t.view()
    }
}

/// An f32 tensor straight from the file — norm gains, router biases, anything the quantizer left alone; the crate's one little-endian byte walk.
pub fn f32_tensor(gguf: &Gguf, t: &TensorInfo) -> Result<Vec<f32>, crate::ModelError> {
    // Profiler hook: a flat read — `rows`/`k` are 0; the weight MB is the work.
    let lvl = profile::level();
    let t_call = if lvl > 0 { Some(Instant::now()) } else { None };
    let bytes = gguf.data(t)?;
    let out = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    if let Some(t_call) = t_call {
        let acc = profile::CallAcc::new();
        profile::record(
            "f32_tensor",
            GgmlType::F32,
            0,
            0,
            bytes.len() as u64,
            t_call.elapsed().as_nanos() as u64,
            &acc,
        );
    }
    Ok(out)
}

/// RMS norm with a learned gain, per column — ggml's form: mean of squares over the row, `eps` inside the sqrt (added to the mean, not the result).
pub fn rms_norm(x: &Tensor2, gain: &[f32], eps: f32) -> Tensor2 {
    let mut out = Tensor2::scratch(x.ne0, x.ne1);
    rms_norm_into(x, gain, eps, &mut out);
    out
}

/// [`rms_norm`] into a caller-provided destination tensor of shape `(x.ne0, x.ne1)`.
pub fn rms_norm_into(x: &Tensor2, gain: &[f32], eps: f32, out: &mut Tensor2) {
    // Profiler hook: `rows` = columns normed, `k` = elements each walks.
    let lvl = profile::level();
    let t_call = if lvl > 0 { Some(Instant::now()) } else { None };
    assert_eq!(gain.len(), x.ne0, "rms_norm gain must be ne0 long");
    assert!(
        out.ne0 == x.ne0 && out.ne1 == x.ne1 && out.data.len() == x.ne0 * x.ne1,
        "rms_norm_into out shape ({}, {}, len {}) must match input ({}, {})",
        out.ne0,
        out.ne1,
        out.data.len(),
        x.ne0,
        x.ne1
    );
    for t in 0..x.ne1 {
        let src = x.col(t);
        // The reference's fused norm: f32 squares summed in f64, the mean
        // narrowed to f32, then `(scale · gain) · x` in that order.
        let sum = qdot::sum_sq_f64(src);
        let mean = (sum / x.ne0 as f64) as f32;
        let scale = 1.0f32 / (mean + eps).sqrt();
        let dst = out.col_mut(t);
        for i in 0..x.ne0 {
            dst[i] = scale * gain[i] * src[i];
        }
    }
    if let Some(t_call) = t_call {
        let acc = profile::CallAcc::new();
        profile::record(
            "rms_norm",
            GgmlType::F32,
            x.ne1 as u64,
            (x.ne0 * x.ne1) as u64,
            gain.len() as u64 * 4,
            t_call.elapsed().as_nanos() as u64,
            &acc,
        );
    }
}

// Per-thread dequantized-row scratch for `matmul_q`: rows run on the pool, so every worker needs its own, grown to the largest `k` seen.
thread_local! {
    static ROW_BUF: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// One pool chunk's bookkeeping: row-range start (lowest-row-first error
/// precedence), stage timers, first error (quant or `qdot`). Values go to
/// `out` via `out_ptr`; crosses threads in one mutex take per chunk.
struct RowChunk {
    start: usize,
    /// The participant the profile's per-chunk busy table counts this chunk
    /// under, when the dispatch knows it: a CCD-major dispatch's participant
    /// `t`, a flat tile cut's lane. `None`: the chunk's place in `start`
    /// order, the flat byte cut's.
    who: Option<usize>,
    /// The chunk's own wall, profiled runs only.
    busy_ns: u64,
    /// When the chunk began, profiled runs only.
    began: Option<Instant>,
    acc: profile::CallAcc,
    err: Option<crate::ModelError>,
}

/// `matmul_q`'s activation columns in the form the row loop consumes — f32 round trip (scalar) or `qdot::quantize_col` bytes (fused, `cb`/column); an enum so the paths cannot swap inputs.
///
/// The buffers are recycled per thread: quantized activations are per-call
/// values in stable storage, so a steady decode step takes from the pool and
/// returns instead of going to malloc (`Tensor2`'s free list is the same
/// argument). Contents are rewritten before use — every column is a pure
/// function of its input, and the quantizer writes whole columns.
enum QuantCols {
    /// `quantize_activations(w.ty, ..)` — f32 round-trip representation.
    F32(Vec<f32>),
    /// `qdot::quantize_col(w.ty, ..)` — one `cb`-byte column per token.
    Bytes { cb: usize, buf: Vec<u8> },
    /// Columns the caller quantized ([`QuantizedCols`]): its read view, no
    /// buffer of the dispatch's own.
    Held(SharedQuantCols),
}

impl QuantCols {
    /// A buffer for one distinct input of `ne1` columns, off the pool.
    fn new(cb: Option<usize>, x: SlotBlock<'_>) -> QuantCols {
        // Stale contents, like `Tensor2::scratch`; poisoned the same way, so a
        // quantizer that leaves a byte of its column unwritten shows in the gates.
        match cb {
            Some(cb) => {
                let mut buf = take_u8(x.ne1() * cb);
                if poison() {
                    buf.fill(0xA5);
                }
                QuantCols::Bytes { cb, buf }
            }
            None => {
                let mut buf = take_f32(x.len());
                if poison() {
                    buf.fill(f32::NAN);
                }
                QuantCols::F32(buf)
            }
        }
    }

    /// The write view the pool workers quantize through; SAFETY: the pointer
    /// aliases this buffer, owned by the caller for the whole dispatch — the
    /// disjoint-cells argument at `run_group`'s construction site.
    fn shared(&mut self) -> SharedQuantCols {
        match self {
            QuantCols::Bytes { cb, buf } => SharedQuantCols::Bytes {
                cb: *cb,
                ptr: buf.as_mut_ptr(),
            },
            QuantCols::F32(q) => SharedQuantCols::F32(q.as_mut_ptr()),
            QuantCols::Held(view) => *view,
        }
    }

    /// Hand the storage back to the pool.
    fn release(self) {
        match self {
            QuantCols::Bytes { buf, .. } => give_u8(buf),
            QuantCols::F32(q) => give_f32(q),
            QuantCols::Held(_) => {}
        }
    }
}

/// `matmul_q`'s output pointer in the one form the pool closure can capture
/// (raw pointers are neither `Send` nor `Sync`); the impls add no safety of
/// their own — see the construction site.
pub(crate) struct SharedOut(pub(crate) *mut f32);
// SAFETY: the pointer is into the dispatch's own output block, which outlives the
// split, and it is only ever written through — never read, never freed, by a worker.
unsafe impl Send for SharedOut {}
// SAFETY: sharing adds no aliasing — the split's row ranges are disjoint, so a worker
// writes only cells no other worker touches, and the join precedes every read.
unsafe impl Sync for SharedOut {}

impl SharedOut {
    /// Write one output cell — a method so the call captures `&SharedOut` (`Sync`), not the raw pointer.
    ///
    /// # Safety
    ///
    /// `idx` must name a cell inside the caller's own row range of the split.
    pub(crate) unsafe fn write(&self, idx: usize, v: f32) {
        // SAFETY: the caller guarantees the disjointness contract above.
        unsafe { *self.0.add(idx) = v };
    }

    /// The block from cell `first` on: its cell `i` is this one's `first + i`.
    ///
    /// # Safety
    ///
    /// Cell `first` is inside the block this pointer's construction site
    /// borrowed (or its end), and every cell written through the result is
    /// too.
    pub(crate) unsafe fn offset(&self, first: usize) -> SharedOut {
        // SAFETY: the caller keeps `first` inside the block, so the offset is
        // in bounds of one allocation.
        SharedOut(unsafe { self.0.add(first) })
    }

    /// Cells `first..first + len` as a slice.
    ///
    /// # Safety
    ///
    /// The cells lie inside the block this pointer's construction site
    /// borrowed, and no other participant touches them while the slice lives.
    pub(crate) unsafe fn cells_mut<'a>(&self, first: usize, len: usize) -> &'a mut [f32] {
        // SAFETY: the caller's contract — in bounds, and this slice is the
        // cells' only access while it lives.
        unsafe { std::slice::from_raw_parts_mut(self.0.add(first), len) }
    }
}

/// [`SharedOut`] for a distinct input's quantized-column buffer; the impls add no safety of their own — see the `run_group` construction site.
#[derive(Clone, Copy)]
enum SharedQuantCols {
    /// `quantize_activations(w.ty, ..)` — f32 round trip, `k` cells per column.
    F32(*mut f32),
    /// `qdot::quantize_col(w.ty, ..)` — one `cb`-byte column per token.
    Bytes { cb: usize, ptr: *mut u8 },
}
// SAFETY: the pointer is into the dispatch's own quantized-column buffer, which
// outlives the split, and a worker only writes through it — never reads, never frees.
unsafe impl Send for SharedQuantCols {}
// SAFETY: sharing adds no aliasing — one column is one cell, and a column is written
// by exactly one participant (its pre-pass sub-range, or the claim that won the slot's
// compare-exchange); the join or the slot's DONE precedes every read.
unsafe impl Sync for SharedQuantCols {}

impl SharedQuantCols {
    /// Quantize one column into its cell — the exact call a serial pre-pass would make; the split changes WHO calls it, never the call.
    ///
    /// # Safety
    ///
    /// The caller owns column `t`'s cells — its own sub-range of the pre-pass
    /// split, or the whole slot through a deferred claim's compare-exchange;
    /// `x_col` is column `t` of this buffer's input.
    unsafe fn quantize_into(&self, ty: GgmlType, k: usize, x_col: &[f32], t: usize) {
        match self {
            SharedQuantCols::F32(ptr) => {
                // SAFETY: the disjoint-cell contract above; the cell is `k` f32s, as allocated.
                let cell = unsafe { std::slice::from_raw_parts_mut(ptr.add(t * k), k) };
                quantize_activations(ty, x_col, cell)
                    .expect("the scalar arm of the fused decision refused this type before its slot was built");
            }
            SharedQuantCols::Bytes { cb, ptr } => {
                // SAFETY: same contract; the cell is `cb` bytes, as `col_bytes` allocated.
                let cell = unsafe { std::slice::from_raw_parts_mut(ptr.add(t * cb), *cb) };
                qdot::quantize_col(ty, x_col, cell);
            }
        }
    }

    /// Quantized columns from column `col` on: column `t` of the result is
    /// this buffer's `col + t`. Only the byte form is cut this way; the f32
    /// form does not carry its column width.
    ///
    /// # Safety
    ///
    /// Column `col` is inside the buffer this pointer's construction site
    /// borrowed (or its end), and every column read or written through the
    /// result is too.
    unsafe fn offset_cols(self, col: usize) -> SharedQuantCols {
        match self {
            SharedQuantCols::Bytes { cb, ptr } => SharedQuantCols::Bytes {
                cb,
                // SAFETY: the caller keeps column `col` inside the buffer, so
                // the offset is in bounds of one allocation.
                ptr: unsafe { ptr.add(col * cb) },
            },
            SharedQuantCols::F32(_) => {
                unreachable!("only quantized byte columns are cut by column")
            }
        }
    }
}

/// A SwiGLU slot's par block in the one form the dispatch state can carry
/// (raw pointers are neither `Send` nor `Sync`); the impls add no safety of
/// their own — see the construction site in `matmul_q_group_swiglu`.
#[derive(Clone, Copy)]
pub(crate) struct ParWrite(*mut f32, usize);
// SAFETY: the pointer is into the SwiGLU slot's par block, which outlives the
// dispatch, and the length travels with it so the slice it becomes is in bounds.
unsafe impl Send for ParWrite {}
// SAFETY: sharing adds no aliasing — the block's only writer is the participant that
// claimed the slot, and no reader runs before that slot observes DONE or the join.
unsafe impl Sync for ParWrite {}

/// `y = W · x` for a quantized 2-D `W` straight from the file, ggml's
/// convention: `W.dims == [k, n]`, `k` contiguous; `x` must be `[k, n_tokens]`;
/// dequantizes one row at a time (the row buffer stays in L1).
///
/// Activations are quantized first into the format the weight type implies
/// (Q8_K for Q3_K, Q8_2_X4 for Q4_K/Q5_K/Q6_K/Q5_0/Q5_1/Q8_0, none for F32;
/// `gguf::activation_format` owns the table) — the oracle is ggml's output,
/// and the wrong format would force every gate open.
///
/// A quantized type with a fused kernel takes the fused path (`crates/qdot`):
/// k a multiple of `qdot::k_granularity(ty)` — 256 for Q3_K/Q4_K/Q6_K, 32
/// for Q5_0/Q5_1/Q8_0. The fused dot is deliberately NOT bit-identical to the
/// scalar path (it is more accurate than the dequant round trip) — gates
/// across it assert closeness to the oracle, never bit equality; all other
/// types keep the scalar path.
///
/// The single-pair shape: no `Vec` of pairs, no dedupe table, the one
/// quantization buffer off the per-thread pool — the form a decode step calls
/// hundreds of times per second.
pub fn matmul_q(gguf: &Gguf, w: &TensorInfo, x: &Tensor2) -> Result<Tensor2, crate::ModelError> {
    matmul_q_one("matmul_q", gguf, w, x)
}

/// [`matmul_q`] into a caller-provided destination tensor of shape `(n, x.ne1)`,
/// avoiding per-call allocation on repeated large projections (such as a host
/// lm_head).
pub fn matmul_q_into(
    gguf: &Gguf,
    w: &TensorInfo,
    x: &Tensor2,
    out: &mut Tensor2,
) -> Result<(), crate::ModelError> {
    matmul_q_one_into("matmul_q_into", gguf, w, x, out)
}

/// The batched sibling of [`matmul_q`]: `y_i = W_i · x_i` for same-`(k, n)`
/// weight views, one pool dispatch over the concatenated row space; rows split
/// only on the output row of one pair, so bit identity is unchanged
/// (`tests/ops.rs`: batched ≡ sequential). Pairs may share an activation
/// block — each DISTINCT block is quantized once (deterministic encoders);
/// `W_i` all agree on dims and type, `x_i` may differ in token count. The
/// homogeneity contract is [`batch_shape`]'s, checked here before the group
/// engine runs — a mixed list is [`matmul_q_group`]'s job, not this one's.
pub fn matmul_q_batch(
    gguf: &Gguf,
    ws: &[&TensorInfo],
    xs: &[&Tensor2],
) -> Result<Vec<Tensor2>, crate::ModelError> {
    batch_shape(ws, xs)?;
    matmul_q_multi("matmul_q_batch", gguf, ws, xs)
}

/// The heterogeneous sibling of [`matmul_q_batch`]: `y_i = W_i · x_i` where
/// every pair carries its own type, `k` and `n` — output `i` is
/// `{n_i, xs[i].ne1}`. One row dispatch over all pairs (lanes balanced by
/// weight bytes) and one quantization per DISTINCT (input, encoding). The
/// per-pair shape contract is `matmul_q`'s own input-width check, so a
/// mismatched pair errors exactly as the single-pair call would, and the
/// result is bit-identical to the per-pair `matmul_q` sequence
/// (`tests/ops.rs`).
pub fn matmul_q_group(
    gguf: &Gguf,
    ws: &[&TensorInfo],
    xs: &[&Tensor2],
) -> Result<Vec<Tensor2>, crate::ModelError> {
    matmul_q_multi("matmul_q_group", gguf, ws, xs)
}

/// One pair's input for [`matmul_q_group_swiglu`] and
/// [`matmul_q_group_swiglu_into`]: a ready activation block, some of a ready
/// block's columns, or the SwiGLU pair whose combine is the input.
#[derive(Clone, Copy)]
pub enum GroupInput<'a> {
    Ready(&'a Tensor2),
    /// (`x`, `cols`) — the pair's output column `t` is its weight times
    /// column `cols[t]` of `x`. `x` is quantized once, whole, like a ready
    /// block, and every pair that reads it shares that one quantization; a
    /// column past `x` is refused by name. The row loop dots each weight row
    /// against the listed columns only, so pairs of one expert over
    /// different token subsets read the weight once each. `x` is a view:
    /// the caller's own storage, a window of it, or a block's
    /// ([`Tensor2::view`]).
    Cols(Tensor2View<'a>, &'a [usize]),
    /// (`x`, `xq`, `cols`) — [`GroupInput::Cols`] of `x` whose columns `xq`
    /// already holds quantized (filled from this `x`, in the encoding the
    /// pair's weight type reads): the pair reads `xq`'s bytes and no dispatch
    /// quantizes `x`. Any other block or encoding is refused by name.
    Quantized(Tensor2View<'a>, &'a QuantizedCols, &'a [usize]),
    /// (`gate`, `up`) — `silu(gate) · up` feeds the pair's weight.
    Swiglu(&'a Tensor2, &'a Tensor2),
    /// (`gate`, `up`, `limit`) — `clamp(up, ±limit) · min(silu(gate), limit)`
    /// feeds the pair's weight ([`qdot::swiglu_clamp`]; a limit at or below
    /// 1e-6 clamps nothing).
    SwigluClamp(&'a Tensor2, &'a Tensor2, f32),
    /// (`gate`, `up`, `limit`) — `silu(min(gate, limit)) · clamp(up, ±limit)`
    /// feeds the pair's weight (ggml's `ggml_swiglu_clamp`,
    /// [`qdot::swiglu_gclamp`]; a limit at or below 1e-6 clamps nothing).
    SwigluGateFirst(&'a Tensor2, &'a Tensor2, f32),
    /// (`gate`, `up`, `alpha`, `limit`) — the OAI rule feeds the pair's
    /// weight: `x = min(gate, limit); y = clamp(up, -limit, limit);
    /// x / (1 + exp(-alpha x)) * (y + 1)` ([`qdot::swiglu_oai`]; `limit` finite
    /// and not negative).
    SwigluOai(&'a Tensor2, &'a Tensor2, f32, f32),
    /// (`gate`, `up`, `beta`, `linear_beta`) — the SiTU rule feeds the pair's weight
    /// ([`ExpertForm::Situ`], `situ_into`'s contract: `beta` and `linear_beta` finite and
    /// positive).
    Situ(&'a Tensor2, &'a Tensor2, f32, f32),
    /// (`up`) — `relu(up)²` feeds the pair's weight: the ungated expert form
    /// ([`ExpertForm::Relu2`]), whose layer holds no gate stack.
    Relu2(&'a Tensor2),
    /// (`up`, `scale`) — `relu(scale·tanh(up/scale))²` feeds the pair's weight
    /// ([`ExpertForm::Relu2Clamp`]), whose layer holds no gate stack.
    Relu2Clamp(&'a Tensor2, f32),
}

/// The combine a [`GroupInput::Swiglu`], [`GroupInput::SwigluClamp`],
/// [`GroupInput::SwigluGateFirst`], [`GroupInput::SwigluOai`],
/// [`GroupInput::Situ`] or [`GroupInput::Relu2`] input stands for: the
/// blocks it reads and the one call every path makes of them ([`InputCombine::write_par`]).
#[derive(Clone, Copy)]
enum InputCombine<'a> {
    /// `silu(gate) · up`, clamped with `limit`.
    Swiglu {
        gate: &'a Tensor2,
        up: &'a Tensor2,
        limit: Option<f32>,
    },
    /// The gate-first rule of `gate` and `up` ([`swiglu_gclamp_into`]).
    SwigluGateFirst {
        gate: &'a Tensor2,
        up: &'a Tensor2,
        limit: f32,
    },
    /// The OAI rule of `gate` and `up` ([`swiglu_oai_into`]).
    SwigluOai {
        gate: &'a Tensor2,
        up: &'a Tensor2,
        alpha: f32,
        limit: f32,
    },
    /// The SiTU rule of `gate` and `up` ([`situ_into`]).
    Situ {
        gate: &'a Tensor2,
        up: &'a Tensor2,
        beta: f32,
        linear_beta: f32,
    },
    /// `relu(up)²`.
    Relu2 { up: &'a Tensor2 },
    /// `relu(scale·tanh(up/scale))²`.
    Relu2Clamp { up: &'a Tensor2, scale: f32 },
}

impl InputCombine<'_> {
    /// The combine of every column, into `out`.
    fn write_par(&self, out: &mut [f32]) {
        match self {
            InputCombine::Swiglu { gate, up, limit } => {
                swiglu_into(&gate.data, &up.data, *limit, out)
            }
            InputCombine::SwigluGateFirst { gate, up, limit } => {
                swiglu_gclamp_into(&gate.data, &up.data, *limit, out)
            }
            InputCombine::SwigluOai {
                gate,
                up,
                alpha,
                limit,
            } => swiglu_oai_into(&gate.data, &up.data, *alpha, *limit, out),
            InputCombine::Situ {
                gate,
                up,
                beta,
                linear_beta,
            } => situ_into(&gate.data, &up.data, *beta, *linear_beta, out),
            InputCombine::Relu2 { up } => relu2_into(&up.data, out),
            InputCombine::Relu2Clamp { up, scale } => relu2_clamp_into(&up.data, *scale, out),
        }
    }

    /// The combine of column `t` alone, into `out`.
    fn col_into(&self, t: usize, out: &mut [f32]) {
        match self {
            InputCombine::Swiglu { gate, up, limit } => {
                swiglu_into(gate.col(t), up.col(t), *limit, out)
            }
            InputCombine::SwigluGateFirst { gate, up, limit } => {
                swiglu_gclamp_into(gate.col(t), up.col(t), *limit, out)
            }
            InputCombine::SwigluOai {
                gate,
                up,
                alpha,
                limit,
            } => swiglu_oai_into(gate.col(t), up.col(t), *alpha, *limit, out),
            InputCombine::Situ {
                gate,
                up,
                beta,
                linear_beta,
            } => situ_into(gate.col(t), up.col(t), *beta, *linear_beta, out),
            InputCombine::Relu2 { up } => relu2_into(up.col(t), out),
            InputCombine::Relu2Clamp { up, scale } => relu2_clamp_into(up.col(t), *scale, out),
        }
    }

    /// The profiler site the combine's time records under.
    fn site(&self) -> &'static str {
        match self {
            InputCombine::Swiglu { .. }
            | InputCombine::SwigluGateFirst { .. }
            | InputCombine::SwigluOai { .. }
            | InputCombine::Situ { .. } => "swiglu",
            InputCombine::Relu2 { .. } => "relu2",
            InputCombine::Relu2Clamp { .. } => "relu2_clamp",
        }
    }
}

impl<'a> GroupInput<'a> {
    /// The block whose shape is the pair's input shape: the ready block, or
    /// the gate the combine is made from.
    fn shape_of(self) -> Tensor2View<'a> {
        match self {
            GroupInput::Cols(x, _) | GroupInput::Quantized(x, _, _) => x,
            GroupInput::Ready(x) => x.view(),
            GroupInput::Swiglu(gate, _)
            | GroupInput::SwigluClamp(gate, _, _)
            | GroupInput::SwigluGateFirst(gate, _, _)
            | GroupInput::SwigluOai(gate, _, _, _)
            | GroupInput::Situ(gate, _, _, _) => gate.view(),
            GroupInput::Relu2(up) | GroupInput::Relu2Clamp(up, _) => up.view(),
        }
    }

    /// The column map of a [`GroupInput::Cols`] or [`GroupInput::Quantized`]
    /// input; `None` reads every column in order.
    fn cols(self) -> Option<&'a [usize]> {
        match self {
            GroupInput::Cols(_, cols) | GroupInput::Quantized(_, _, cols) => Some(cols),
            _ => None,
        }
    }

    /// The columns the pair's output has.
    fn out_cols(self) -> usize {
        self.cols().map_or(self.shape_of().ne1(), <[usize]>::len)
    }

    /// The combine this input stands for, or `None` for a ready block.
    fn combine(self) -> Option<InputCombine<'a>> {
        match self {
            GroupInput::Ready(_) | GroupInput::Cols(..) | GroupInput::Quantized(..) => None,
            GroupInput::Swiglu(gate, up) => Some(InputCombine::Swiglu {
                gate,
                up,
                limit: None,
            }),
            GroupInput::SwigluClamp(gate, up, limit) => Some(InputCombine::Swiglu {
                gate,
                up,
                limit: Some(limit),
            }),
            GroupInput::SwigluGateFirst(gate, up, limit) => {
                Some(InputCombine::SwigluGateFirst { gate, up, limit })
            }
            GroupInput::SwigluOai(gate, up, alpha, limit) => Some(InputCombine::SwigluOai {
                gate,
                up,
                alpha,
                limit,
            }),
            GroupInput::Situ(gate, up, beta, linear_beta) => Some(InputCombine::Situ {
                gate,
                up,
                beta,
                linear_beta,
            }),
            GroupInput::Relu2(up) => Some(InputCombine::Relu2 { up }),
            GroupInput::Relu2Clamp(up, scale) => Some(InputCombine::Relu2Clamp { up, scale }),
        }
    }
}

/// Every column of one activation block quantized once, in one weight type's
/// encoding, for many group dispatches to read ([`GroupInput::Quantized`]) —
/// each column's bytes exactly what a dispatch's own quantization writes for
/// it. Made empty; the first fill reserves its room and later fills reuse the
/// storage.
pub struct QuantizedCols {
    /// What the bytes are: `None` until the first fill.
    key: Option<QuantKey>,
    buf: Vec<u8>,
}

/// The block and encoding a [`QuantizedCols`] holds.
#[derive(Clone, Copy)]
struct QuantKey {
    /// The weight type whose activation format the bytes are in.
    ty: GgmlType,
    /// Values per column and columns.
    k: usize,
    ne1: usize,
    /// `qdot::col_bytes(ty, k)`.
    cb: usize,
    /// Address of the source block's data: identity only, never dereferenced.
    src: usize,
}

impl Default for QuantizedCols {
    fn default() -> Self {
        Self::new()
    }
}

impl QuantizedCols {
    pub fn new() -> QuantizedCols {
        QuantizedCols {
            key: None,
            buf: Vec::new(),
        }
    }

    /// Quantize every column of `x` over the pool in `ty`'s fused encoding —
    /// the one encoder call per column a dispatch makes. Room for `room`
    /// columns is reserved the first time, so a later fill of up to that many
    /// allocates nothing. `false` (and nothing held): `ty` has no fused
    /// kernel at `x`'s width, or `x` has no column.
    pub fn fill(&mut self, ty: GgmlType, x: Tensor2View<'_>, room: usize) -> bool {
        self.key = None;
        let (k, ne1) = (x.ne0(), x.ne1());
        if ne1 == 0 || !qdot::fuses(ty, k) {
            return false;
        }
        let cb = qdot::col_bytes(ty, k);
        self.buf
            .reserve_exact((room.max(ne1) * cb).saturating_sub(self.buf.len()));
        self.buf.resize(ne1 * cb, 0);
        // Poisoned like a dispatch's own buffer, so an unwritten byte shows.
        if poison() {
            self.buf.fill(0xA5);
        }
        quantize_cols_pool(x, (ty, &mut self.buf[..]), None);
        self.key = Some(QuantKey {
            ty,
            k,
            ne1,
            cb,
            src: x.data().as_ptr() as usize,
        });
        true
    }

    /// Whether a pair whose weight is `ty` with `k` values per row reads
    /// exactly these bytes: fused at `k`, and the same column bytes and
    /// activation format — the dispatch's sharing rule.
    pub fn serves(&self, ty: GgmlType, k: usize) -> bool {
        self.key.is_some_and(|q| {
            q.k == k
                && qdot::fuses(ty, k)
                && qdot::col_bytes(ty, k) == q.cb
                && gguf::activation_format(ty) == gguf::activation_format(q.ty)
        })
    }

    /// Whether the bytes were filled from `x`.
    fn is_of(&self, x: Tensor2View<'_>) -> bool {
        self.key
            .is_some_and(|q| (q.src, q.k, q.ne1) == (x.data().as_ptr() as usize, x.ne0(), x.ne1()))
    }

    /// The read view a pair's rows take; nothing writes through it — a slot
    /// of these bytes has no columns to quantize and no claim.
    fn shared(&self) -> SharedQuantCols {
        SharedQuantCols::Bytes {
            cb: self.key.map_or(0, |q| q.cb),
            ptr: self.buf.as_ptr().cast_mut(),
        }
    }
}

/// Every column of `x` quantized over the pool in one dispatch: into
/// `first.1` in `first.0`'s fused encoding and, when `second` is given, into
/// its destination in its encoding too — one encoder call per column and
/// encoding, the call a dispatch's own quantization makes. A destination
/// holds exactly `x`'s columns at its encoding's `qdot::col_bytes`.
fn quantize_cols_pool(
    x: Tensor2View<'_>,
    first: (GgmlType, &mut [u8]),
    second: Option<(GgmlType, &mut [u8])>,
) {
    let (k, ne1) = (x.ne0(), x.ne1());
    let shared = |(ty, dst): (GgmlType, &mut [u8])| {
        let cb = qdot::col_bytes(ty, k);
        assert_eq!(
            dst.len(),
            ne1 * cb,
            "quantized columns: {ne1} columns of {cb} bytes in {ty:?}"
        );
        (
            ty,
            SharedQuantCols::Bytes {
                cb,
                ptr: dst.as_mut_ptr(),
            },
        )
    };
    let shared = [Some(shared(first)), second.map(shared)];
    // SAFETY (construction site): each destination holds `ne1` columns of its
    // encoding, borrowed for the whole dispatch; each participant writes only
    // the columns of its own chunk of `0..ne1`, the chunks partition them, and
    // the join publishes the writes.
    threads::pool().for_each_chunk(ne1, |cols| {
        for t in cols {
            for (ty, dst) in shared.iter().flatten() {
                // SAFETY: column `t` is in this participant's chunk — see the construction site.
                unsafe { dst.quantize_into(*ty, k, x.col(t), t) };
            }
        }
    });
}

/// The first column of `x` holding a value that is not finite, or `None`:
/// one pool dispatch whose chunks of `0..ne1` are the ones a quantization of
/// `x` over the pool takes, so each participant first reads the columns it
/// quantizes next.
pub fn first_non_finite_col(x: Tensor2View<'_>) -> Option<usize> {
    let first = std::sync::atomic::AtomicUsize::new(usize::MAX);
    threads::pool().for_each_chunk(x.ne1(), |mut cols| {
        // A fold, not `all`: no early exit inside a column, so the test vectorizes.
        let bad = cols.find(|&t| !x.col(t).iter().fold(true, |ok, v| ok & v.is_finite()));
        if let Some(t) = bad {
            first.fetch_min(t, std::sync::atomic::Ordering::Relaxed);
        }
    });
    let t = first.into_inner();
    (t != usize::MAX).then_some(t)
}

/// The heterogeneous group whose pairs' inputs may be SwiGLU combines:
/// `y_i = W_i · silu(gate_i) · up_i` (clamped for a `SwigluClamp` input), one
/// pool dispatch for every projection. For a decode group (every input one
/// column, lever on) the dispatch's claimant produces each combine into a
/// poisoned scratch par (`qdot::swiglu`, the exact call `ffn::swiglu` makes,
/// or `qdot::swiglu_clamp`) and quantizes it before any row of its pair
/// runs — the caller never serializes on the combine or the encoder. Inputs
/// of more than one column, or the tests' pre-pass arm ([`set_defer_quant`]), keep today's shape:
/// the combine runs on the caller (its own `swiglu` profiler site) and the
/// group takes the ordinary pre-pass.
///
/// Returns the outputs and the produced `par` blocks — one per combine
/// input, pair order. A `Ready` or `Cols` input's block is the caller's own
/// and is not returned.
pub fn matmul_q_group_swiglu(
    gguf: &Gguf,
    ws: &[&TensorInfo],
    srcs: &[GroupInput<'_>],
) -> Result<(Vec<Tensor2>, Vec<Tensor2>), crate::ModelError> {
    let (mut outs, mut pars) = (Vec::new(), Vec::new());
    group_core(
        Weights::File(gguf, ws),
        Inputs::Mixed(srcs),
        Dest::Alloc {
            site: "matmul_q_group",
            outs: &mut outs,
            pars: &mut pars,
        },
        Entry::Plain,
        Lanes::Flat,
    )?;
    Ok((outs, pars))
}

/// A tensor of a split model together with the shard that holds its bytes.
/// It is made only by a lookup in the split ([`ShardTensor::find`]), and the
/// bytes a dispatch reads through it ([`ShardTensor::weight`],
/// [`ShardTensor::expert`]) come from that shard — no caller hands a reader
/// in, so a header cannot be paired with another shard's file. Owned: a plan
/// holds these past the lookup.
///
/// ```compile_fail,E0451
/// # fn forge(up: &model::ops::ShardTensor) -> model::ops::ShardTensor {
/// // A handle naming another shard than the one its header came from.
/// model::ops::ShardTensor {
///     shard: up.shard() + 1,
///     info: up.info().clone(),
///     runs: None,
///     scale: None,
/// }
/// # }
/// ```
#[derive(Clone, Debug)]
pub struct ShardTensor {
    shard: usize,
    info: TensorInfo,
    /// Where the stack's matrices lie when the split keeps them in runs of its
    /// files' own; `None`: the `n_expert` equal runs from the header's offset.
    runs: Option<Arc<StackRuns>>,
    /// The tensor scales a type that reads them ([`GgmlType::reads_scale`]) is
    /// dotted with, one an expert of a stack (one the tensor): the split's own
    /// placement carries them for a located stack, the `<stem>.scale` beside
    /// the tensor ([`gguf::tensor_scales`]) for any other. A block type a scale folds into
    /// ([`GgmlType::folds_scale`]) is dotted with the `.scale` beside it when the file holds
    /// one ([`gguf::folded_scales`]). The one owner of a
    /// tensor scale for both sources, and for both layouts; `None` for a type
    /// that reads none and a file that holds none.
    scale: Option<Arc<[f32]>>,
}

impl ShardTensor {
    /// The tensor `name` and the shard the split found it in, with the
    /// placement and the tensor scales the split keeps for it ([`placed`],
    /// [`gguf::tensor_scales`]). A tensor of a type that reads a tensor scale
    /// whose scales the split lacks or holds otherwise is refused by name
    /// here, at load.
    pub fn find(split: &Split, name: &str) -> Result<ShardTensor, crate::ModelError> {
        let (shard, info) = split
            .find(name)
            .ok_or_else(|| crate::ModelError::MissingTensor(name.to_string()))?;
        let (runs, scale) = match placed(split, name)? {
            Some(Placed { runs, scales }) => (Some(Arc::new(runs)), placed_scales(info, scales)?),
            None => {
                let find = |n: &str| {
                    let (s, i) = split.find(n)?;
                    Some((split.shard(s)?, i))
                };
                // A block type a scale folds into is dotted with the `.scale` beside it when the
                // file holds one (the card load folds it into the blocks instead).
                let scales = match gguf::tensor_scales(info, find)? {
                    Some(scales) => Some(scales),
                    None => gguf::folded_scales(info, find)?,
                };
                (None, scales.map(Arc::from))
            }
        };
        Ok(ShardTensor {
            shard,
            info: info.clone(),
            runs,
            scale,
        })
    }

    pub fn info(&self) -> &TensorInfo {
        &self.info
    }

    /// Where a stack's rows lie in each of its matrices.
    pub fn layout(&self) -> RowLayout {
        self.runs.as_ref().map_or(RowLayout::Rows, |r| r.layout)
    }

    /// The tensor scale expert `e` of a stack is dotted with (`e` 0 for a tensor
    /// that is not one): 1 for a type that reads none. A type that reads one
    /// on a handle that carries none, or none for `e`, is refused by name — a
    /// dot runs scaled or not at all.
    pub(crate) fn scale_of(&self, e: usize) -> Result<f32, crate::ModelError> {
        let reads = self.info.ty.reads_scale();
        if !reads && self.scale.is_none() {
            return Ok(1.0);
        }
        let scale = self.scale.as_deref().ok_or_else(|| unscaled(&self.info))?;
        scale.get(e).copied().ok_or_else(|| {
            crate::ModelError::MissingTensor(format!("expert {e} of {}", self.info.name))
        })
    }

    pub fn shard(&self) -> usize {
        self.shard
    }

    /// The shard's reader in `split`; a handle from a split of fewer shards
    /// is refused by name.
    fn file<'a>(&self, split: &'a Split) -> Result<&'a Gguf, crate::ModelError> {
        split.shard(self.shard).ok_or_else(|| {
            crate::ModelError::MissingTensor(format!("{} (shard {})", self.info.name, self.shard))
        })
    }

    /// The whole tensor — one or two dims — as a dispatch weight. A stacked
    /// tensor is cut per expert by [`ShardTensor::expert`] instead.
    pub fn weight<'a>(&self, split: &'a Split) -> Result<Weight<'a>, crate::ModelError> {
        if self.info.dims.len() > 2 {
            return Err(crate::ModelError::Shape {
                what: "weight dims (a stack is cut per expert)",
                want_ne0: 2,
                want_ne1: 1,
                got_ne0: self.info.dims.len(),
                got_ne1: 1,
            });
        }
        Ok(Weight {
            ty: self.info.ty,
            k: k_of(&self.info),
            n: n_of(&self.info),
            bytes: self.file(split)?.data(&self.info)?,
            scale_plane: &[],
            layout: RowLayout::Rows,
            scale: self.scale_of(0)?,
        })
    }

    /// Matrix `e` of a stacked tensor `{k, n, n_expert}` as a dispatch weight:
    /// the `e`-th of the stack's `n_expert` equal byte runs — the cut
    /// `moe::expert_view` makes, without a header of its own — or, for a
    /// located stack, the runs [`StackRuns`] puts it at, in the stack's layout;
    /// at the expert's tensor scale either way.
    pub fn expert<'a>(&self, split: &'a Split, e: usize) -> Result<Weight<'a>, crate::ModelError> {
        let file = self.file(split)?;
        let scale = self.scale_of(e)?;
        match &self.runs {
            None => expert_weight(
                &self.info,
                file.data(&self.info)?,
                e,
                RowLayout::Rows,
                scale,
            ),
            Some(runs) => runs.cut(&self.info, split, e, scale),
        }
    }

    /// One half of the fused gate·up stack `name`, `{k, 2 · n, n_expert}`, as a stack of its own
    /// `{k, n, n_expert}` over the same bytes: matrix `e` of the lower half (`upper` false, the
    /// gate) is the first `n` rows of expert `e`'s matrix of the fused stack and of the upper
    /// half (the up) the next `n` — the converter's un-interleaved form, each expert's gate rows
    /// above its up rows. The halves are file runs ([`StackRuns`]), so nothing is copied; the
    /// fused tensor's per-expert scale, for a type that reads one, is both halves'. Refused by
    /// name: a tensor that is not a stack of an even row count, and a stack the split keeps
    /// located or made rather than in one run of its shard.
    pub fn fused_half(
        split: &Split,
        name: &str,
        upper: bool,
    ) -> Result<ShardTensor, crate::ModelError> {
        let whole = ShardTensor::find(split, name)?;
        let refuse = |what: &'static str| crate::ModelError::HostLayout {
            what,
            tensor: name.to_string(),
            layout: RowLayout::Rows.name(),
        };
        if whole.runs.is_some() {
            return Err(refuse(
                "a fused stack is read from its tensor's one run of its shard",
            ));
        }
        let info = whole.info();
        let (n_expert, per) = stack_cut(info)?;
        let rows = n_of(info);
        if rows == 0 || !rows.is_multiple_of(2) || !per.is_multiple_of(2) {
            return Err(refuse(
                "a fused stack holds an even number of rows an expert",
            ));
        }
        let (shard, run) = split.run(name)?;
        let half = (per / 2) as u64;
        let at: Vec<u64> = (0..n_expert)
            .map(|e| run.start + (e * per) as u64 + if upper { half } else { 0 })
            .collect();
        let runs = StackRuns::new(
            RowLayout::Rows,
            (vec![shard; n_expert], at),
            (Vec::new(), Vec::new()),
            half,
            0,
        )?;
        let mut dims = info.dims.clone();
        dims[1] /= 2;
        Ok(ShardTensor {
            shard,
            info: TensorInfo {
                name: format!("{name}[{}]", if upper { "up" } else { "gate" }),
                dims,
                ty: info.ty,
                offset: info.offset,
                nbytes: half * n_expert as u64,
            },
            runs: Some(Arc::new(runs)),
            scale: whole.scale.clone(),
        })
    }

    /// The stacked tensor as a union call reads it, its bytes resolved once
    /// ([`ExpertStack`]).
    pub(crate) fn stack<'a>(
        &'a self,
        split: &'a Split,
    ) -> Result<ExpertStack<'a>, crate::ModelError> {
        let file = self.file(split)?;
        let scale = self.scale.as_deref();
        match &self.runs {
            None => ExpertStack::of(&self.info, file.data(&self.info)?, scale),
            Some(runs) => ExpertStack::located(&self.info, split, runs, scale),
        }
    }
}

/// The refusal of a dot over a tensor of a type that reads its tensor scale
/// ([`GgmlType::reads_scale`]) where no scale was carried to it: a header of a
/// one-file model holds none, and a dot without it is a defined wrong value.
fn unscaled(info: &TensorInfo) -> crate::ModelError {
    crate::ModelError::Gguf(gguf::LoadError::Scale {
        name: info.name.clone(),
        detail: format!(
            "a {} tensor is dotted with its tensor scale, which this entry carries none of \
             (a split's tensor carries it: `ShardTensor::find`)",
            info.ty
        ),
    })
}

/// The tensor scales a split's placement holds for stack `info`
/// ([`Placed::scales`]), as [`gguf::tensor_scales`] checks the ones beside a
/// tensor: one an expert, each finite, for a type that reads a tensor scale,
/// and none for another.
fn placed_scales(
    info: &TensorInfo,
    scales: Vec<f32>,
) -> Result<Option<Arc<[f32]>>, crate::ModelError> {
    let refuse = |detail: String| {
        crate::ModelError::Gguf(gguf::LoadError::Scale {
            name: info.name.clone(),
            detail,
        })
    };
    let want = if info.ty.reads_scale() {
        stack_cut(info)?.0
    } else {
        0
    };
    if scales.len() != want {
        return Err(refuse(format!(
            "the placement holds {} tensor scales for {} of {}: one an expert for a type that \
             reads a tensor scale, none for another",
            scales.len(),
            info.dims.get(2).copied().unwrap_or(0),
            info.ty
        )));
    }
    if let Some((e, v)) = scales.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(refuse(format!(
            "the placement's tensor scale [{e}] is {v}, not a finite value"
        )));
    }
    Ok((want > 0).then(|| Arc::from(scales)))
}

/// A stack header's cut: its `n_expert` and the bytes of one expert's matrix,
/// or the named error of a header that is not `{k, n, n_expert}` in equal
/// byte runs.
fn stack_cut(info: &TensorInfo) -> Result<(usize, usize), crate::ModelError> {
    let dims = &info.dims;
    let n_expert = dims.get(2).copied().unwrap_or(0);
    if dims.len() != 3 || n_expert == 0 || !info.nbytes.is_multiple_of(n_expert) {
        return Err(crate::ModelError::Shape {
            what: "expert stack",
            want_ne0: 3,
            want_ne1: n_expert as usize,
            got_ne0: dims.len(),
            got_ne1: n_expert as usize,
        });
    }
    let per = usize::try_from(info.nbytes / n_expert)
        .expect("one expert's bytes lie in a mapped file, so they fit in usize");
    Ok((n_expert as usize, per))
}

/// Matrix `e` of stack `info` over the stack's bytes `stack`, its rows in
/// `layout` and dotted with the tensor scale `scale`; an expert past the stack
/// is refused by name. A [`RowLayout::Planes`] matrix is cut as one run of its
/// codes then its group scales. The host tier's NVMe arena cuts the same matrix
/// over a slot's bytes (`e` 0, the slot holding one expert; `scale` that of its
/// own id).
pub(crate) fn expert_weight<'a>(
    info: &TensorInfo,
    stack: &'a [u8],
    e: usize,
    layout: RowLayout,
    scale: f32,
) -> Result<Weight<'a>, crate::ModelError> {
    let (n_expert, per) = stack_cut(info)?;
    if e >= n_expert {
        return Err(crate::ModelError::MissingTensor(format!(
            "expert {e} of {}",
            info.name
        )));
    }
    let (k, n) = (k_of(info), n_of(info));
    let matrix = &stack[e * per..(e + 1) * per];
    let (bytes, scale_plane) = match layout {
        RowLayout::Planes => matrix.split_at(n * k / 2),
        RowLayout::Rows | RowLayout::R8 => (matrix, &matrix[..0]),
    };
    Ok(Weight {
        ty: info.ty,
        k,
        n,
        bytes,
        scale_plane,
        layout,
        scale,
    })
}

/// How a matrix's rows lie in its bytes. Its type says how a row encodes its
/// values; the layout says which bytes a row is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowLayout {
    /// Row after row, each in its type's own blocks.
    Rows,
    /// Q3_K rows in groups of [`qdot::Q3K_R8_ROWS`], each group's
    /// super-blocks interleaved in place ([`qdot::repack_q3k_r8`]): the r8
    /// sidecar's layout, read only by [`qdot::dot_q3k_r8_cols`], a group at a
    /// time. Only the host tier's r8 stack makes a matrix of it.
    R8,
    /// [`GgmlType::NVFP4_ROWS`] and [`GgmlType::MXFP4_ROWS`] rows as a
    /// checkpoint stores a matrix: a run of the codes of every row (`k / 2`
    /// bytes a row, value `2i` the low nibble of byte `i`) and a run of the
    /// block scale of every group (the UE4M3 of each 16 values of NVFP4, the
    /// E8M0 of each 32 of MXFP4: [`plane_group`]; `k / group` bytes a row). The
    /// two runs lie wherever the file keeps them, so a row is not one slice:
    /// only the planes row dot of the type reads it, given its code row and
    /// its scale row.
    Planes,
}

impl RowLayout {
    /// Rows one unit of a row dispatch takes: a row, or a row-lane group,
    /// which the tile reads whole.
    fn grain(self) -> usize {
        match self {
            RowLayout::Rows | RowLayout::Planes => 1,
            RowLayout::R8 => qdot::Q3K_R8_ROWS,
        }
    }

    /// The layout's name in a refusal or a load line.
    pub(crate) fn name(self) -> &'static str {
        match self {
            RowLayout::Rows => "rows",
            RowLayout::R8 => "r8",
            RowLayout::Planes => "planes",
        }
    }
}

/// The values one block-scale byte covers in a type held in [`RowLayout::Planes`]: 16 for
/// [`GgmlType::NVFP4_ROWS`] (UE4M3), 32 for [`GgmlType::MXFP4_ROWS`] (E8M0). `None` for a type
/// with no planes layout, which is read in no other.
fn plane_group(ty: GgmlType) -> Option<usize> {
    match ty {
        GgmlType::NVFP4_ROWS => Some(16),
        GgmlType::MXFP4_ROWS => Some(32),
        _ => None,
    }
}

/// Bytes of the codes run of an `n`-row matrix of `k`-value rows of a planes type
/// ([`plane_group`]) in [`RowLayout::Planes`]: `n · k / 2`.
fn planes_codes_bytes(k: usize, n: usize) -> usize {
    n * (k / 2)
}

/// Bytes of the block scales run of the same matrix of type `ty`: `n · k / group`. A type with
/// no planes layout has none.
fn planes_scales_bytes(ty: GgmlType, k: usize, n: usize) -> usize {
    plane_group(ty).map_or(0, |group| n * (k / group))
}

/// Where a stack's matrices lie in the files that hold them, when they are
/// not the `n_expert` equal runs of one tensor: matrix `e` is the `codes_per`
/// bytes at file offset `codes_at[e]` of shard `codes_in[e]` (the offsets a
/// checkpoint folder's shard headers give, in no order) and, in
/// [`RowLayout::Planes`], the `scales_per` bytes of group scales at
/// `scales_at[e]` of shard `scales_in[e]`: wherever the folder keeps them,
/// adjacent to the codes, a region away or in another shard. Made only by
/// [`StackRuns::new`].
#[derive(Clone, Debug, PartialEq)]
pub struct StackRuns {
    layout: RowLayout,
    codes_in: Vec<usize>,
    codes_at: Vec<u64>,
    scales_in: Vec<usize>,
    scales_at: Vec<u64>,
    codes_per: u64,
    scales_per: u64,
    /// Per shard a run lies in, the largest offset of each table's runs
    /// there and its run's bytes, so a stack over its files checks its
    /// bounds once a shard.
    last: Vec<(usize, u64, u64)>,
}

/// The files a located stack's runs lie in ([`StackRuns`]), by shard: a
/// split's shard mappings.
pub(crate) trait Files: Sync {
    /// Shard `shard`'s bytes, file offset `o` at index `o`; `None` for a
    /// shard the files lack.
    fn file(&self, shard: usize) -> Option<&[u8]>;
}

impl Files for Split {
    fn file(&self, shard: usize) -> Option<&[u8]> {
        self.shard(shard).map(Gguf::mapping)
    }
}

impl StackRuns {
    /// The runs of `layout`: `codes_at` (file offsets, one an expert, in
    /// shards `codes_in`) of `codes_per` bytes and, for planes, `scales_at`
    /// (in shards `scales_in`) of `scales_per` bytes. Whether the counts and
    /// sizes fit a stack's header is checked where a stack is made over them
    /// ([`StackRuns::shape`]). Refused by name: the r8 layout, which reads a
    /// sidecar, not file runs; a second run for a layout that has none;
    /// planes without one a matrix; a run without its shard.
    pub fn new(
        layout: RowLayout,
        (codes_in, codes_at): (Vec<usize>, Vec<u64>),
        (scales_in, scales_at): (Vec<usize>, Vec<u64>),
        codes_per: u64,
        scales_per: u64,
    ) -> Result<StackRuns, crate::ModelError> {
        let refuse = |what: &'static str| {
            Err(crate::ModelError::HostLayout {
                what,
                tensor: String::new(),
                layout: layout.name(),
            })
        };
        match layout {
            RowLayout::R8 => {
                return refuse(
                    "located runs: the r8 layout is read from its sidecar, not from file runs",
                );
            }
            RowLayout::Rows if !scales_at.is_empty() || scales_per != 0 => {
                return refuse("located runs: the rows layout has no second run");
            }
            RowLayout::Planes if scales_at.len() != codes_at.len() || scales_per == 0 => {
                return refuse("located runs: planes hold one scales run for every codes run");
            }
            RowLayout::Rows | RowLayout::Planes => {}
        }
        if codes_in.len() != codes_at.len() || scales_in.len() != scales_at.len() {
            return refuse("located runs: every run names the shard it lies in");
        }
        let mut last: Vec<(usize, u64, u64)> = Vec::new();
        for (ins, ats, per) in [
            (&codes_in, &codes_at, codes_per),
            (&scales_in, &scales_at, scales_per),
        ] {
            let mut most: BTreeMap<usize, u64> = BTreeMap::new();
            for (&shard, &at) in ins.iter().zip(ats) {
                let m = most.entry(shard).or_insert(at);
                *m = (*m).max(at);
            }
            last.extend(most.into_iter().map(|(shard, at)| (shard, at, per)));
        }
        Ok(StackRuns {
            layout,
            codes_in,
            codes_at,
            scales_in,
            scales_at,
            codes_per,
            scales_per,
            last,
        })
    }

    /// Expert `e`'s shards and file ranges, its codes (or rows) run then its
    /// group scales run, which is empty, in the codes' shard, for a layout
    /// with one. `None` for an expert past the stack.
    pub(crate) fn ranges(&self, e: usize) -> Option<[(usize, Range<u64>); 2]> {
        let (codes_in, codes) = (*self.codes_in.get(e)?, *self.codes_at.get(e)?);
        let (scales_in, scales) = match self.scales_at.get(e) {
            Some(&at) => (self.scales_in[e], at),
            None => (codes_in, 0),
        };
        Some([
            (codes_in, codes..codes + self.codes_per),
            (scales_in, scales..scales + self.scales_per),
        ])
    }

    /// The experts the runs place.
    pub(crate) fn n_expert(&self) -> usize {
        self.codes_at.len()
    }

    /// The stack `info`'s `n_expert` and the bytes of one matrix, checked
    /// against these runs over `files`. Refused by name: a header that is
    /// not a stack, an offset count other than `n_expert`, the planes layout
    /// on a type that is not `NVFP4_ROWS` or `MXFP4_ROWS` (or the reverse),
    /// runs whose sizes are not the header's matrix (planes: `n · k / 2` code
    /// bytes and `n · k / group` scale bytes, [`plane_group`]), a run in a
    /// shard the files lack, and a run that ends past its file.
    fn shape(
        &self,
        info: &TensorInfo,
        files: &dyn Files,
    ) -> Result<(usize, usize), crate::ModelError> {
        let (n_expert, per) = stack_cut(info)?;
        if self.codes_at.len() != n_expert {
            return Err(crate::ModelError::Shape {
                what: "located stack: one offset an expert",
                want_ne0: n_expert,
                want_ne1: 1,
                got_ne0: self.codes_at.len(),
                got_ne1: 1,
            });
        }
        if (self.layout == RowLayout::Planes) != plane_group(info.ty).is_some() {
            return Err(crate::ModelError::HostLayout {
                what: "located stack: the planes layout holds NVFP4_ROWS and MXFP4_ROWS rows, and \
                       those rows are located in no other layout",
                tensor: info.name.clone(),
                layout: self.layout.name(),
            });
        }
        let (k, n) = (k_of(info), n_of(info));
        let (want_codes, want_scales) = match self.layout {
            RowLayout::Planes => (planes_codes_bytes(k, n), planes_scales_bytes(info.ty, k, n)),
            RowLayout::Rows | RowLayout::R8 => (per, 0),
        };
        if (self.codes_per, self.scales_per) != (want_codes as u64, want_scales as u64) {
            return Err(crate::ModelError::Shape {
                what: "located stack: the runs' bytes are the header's matrix (codes, then scales)",
                want_ne0: want_codes,
                want_ne1: want_scales,
                got_ne0: self.codes_per as usize,
                got_ne1: self.scales_per as usize,
            });
        }
        for &(shard, last, per) in &self.last {
            let len = files.file(shard).map(<[u8]>::len).ok_or_else(|| {
                crate::ModelError::MissingTensor(format!("{} (shard {shard})", info.name))
            })?;
            if last.checked_add(per).is_none_or(|end| end > len as u64) {
                return Err(crate::ModelError::Gguf(gguf::LoadError::OutOfBounds {
                    name: info.name.clone(),
                    base: 0,
                    off: last,
                    nbytes: per,
                    len: len as u64,
                }));
            }
        }
        Ok((n_expert, per))
    }

    /// Matrix `e` of stack `info` over `files` as a dispatch weight: its runs
    /// at their offsets, in the runs' layout, dotted at `scale`. An expert
    /// past the stack is refused by name, as [`StackRuns::shape`] refuses the
    /// rest.
    fn cut<'s>(
        &self,
        info: &TensorInfo,
        files: &'s dyn Files,
        e: usize,
        scale: f32,
    ) -> Result<Weight<'s>, crate::ModelError> {
        let (n_expert, _) = self.shape(info, files)?;
        if e >= n_expert {
            return Err(crate::ModelError::MissingTensor(format!(
                "expert {e} of {}",
                info.name
            )));
        }
        let (bytes, scale_plane) = self.runs_in(files, e);
        Ok(Weight {
            ty: info.ty,
            k: k_of(info),
            n: n_of(info),
            bytes,
            scale_plane,
            layout: self.layout,
            scale,
        })
    }

    /// Expert `e`'s runs of `files`: its codes (or rows) and its group
    /// scales, which are empty for a layout with none. `e` and the runs' fit
    /// to `files` are [`StackRuns::shape`]'s.
    fn runs_in<'s>(&self, files: &'s dyn Files, e: usize) -> (&'s [u8], &'s [u8]) {
        let run = |shard: usize, at: u64, len: u64| {
            let span = files
                .file(shard)
                .expect("StackRuns::shape checked every run's shard");
            &span[at as usize..(at + len) as usize]
        };
        let codes = run(self.codes_in[e], self.codes_at[e], self.codes_per);
        let scales = match self.scales_at.get(e) {
            Some(&at) => run(self.scales_in[e], at, self.scales_per),
            None => &[],
        };
        (codes, scales)
    }
}

/// What a split keeps for a stack it holds in runs of its own: where its
/// matrices lie and the tensor scale of each ([`ShardTensor::find`] carries
/// both).
pub(crate) struct Placed {
    runs: StackRuns,
    scales: Vec<f32>,
}

/// The placement `split` keeps for stack `name`: `Some` when its matrices lie
/// at offsets of their own in its shards — a checkpoint folder's experts, each
/// where the folder stores it — `None` for a tensor that is the `n_expert`
/// equal runs from its header's offset, as every GGUF's is. The one place a
/// split's own placement enters the host tier ([`ShardTensor::find`], and
/// the page walks of `placement::host_lock`): a split that keeps none
/// answers `None` for every name.
pub(crate) fn placed(split: &Split, name: &str) -> Result<Option<Placed>, crate::ModelError> {
    let Some(gguf::Place::Stack {
        codes_in,
        codes_at,
        scales_in,
        scales_at,
        codes_per,
        scales_per,
        layout,
        scales,
    }) = split.place(name)
    else {
        return Ok(None);
    };
    let layout = match layout {
        gguf::StackLayout::Rows => RowLayout::Rows,
        gguf::StackLayout::Planes => RowLayout::Planes,
    };
    Ok(Some(Placed {
        runs: StackRuns::new(
            layout,
            (codes_in.clone(), codes_at.clone()),
            (scales_in.clone(), scales_at.clone()),
            *codes_per,
            *scales_per,
        )?,
        scales: scales.clone(),
    }))
}

/// The runs of [`placed`], for a caller that walks bytes (the host tier's page
/// locks) and has no use for the tensor scales.
pub(crate) fn stack_runs(
    split: &Split,
    name: &str,
) -> Result<Option<StackRuns>, crate::ModelError> {
    Ok(placed(split, name)?.map(|p| p.runs))
}

/// A routed Q3_K stack of a split model read from its r8 sidecar
/// ([`crate::r8file`]): the same experts in the same byte ranges, each 8-row
/// group's super-blocks interleaved for [`qdot::dot_q3k_r8_cols`]. Made only
/// by [`R8Stack::of`], from a sidecar paired with the split ([`R8Source`]);
/// its matrices carry [`RowLayout::R8`], so no dispatch reads them as Q3_K
/// rows.
#[derive(Clone)]
pub(crate) struct R8Stack {
    /// The source's stack, the header the sidecar's tensor was checked
    /// against.
    source: ShardTensor,
    /// The sidecar's header entry of the same tensor.
    info: TensorInfo,
    sidecar: Arc<Sidecar>,
}

impl R8Stack {
    /// Stack `name` of `src`'s split as the sidecar `src` reads holds it. The
    /// pair's check is what makes the sidecar's tensor the private type with
    /// its source stack's dims and bytes, and that stack Q3_K `{k, n,
    /// n_expert}` on the tile's grids (`k` whole super-blocks, `n` whole
    /// groups — so every expert's range holds whole groups and is the same
    /// range in both files). Refused by name here besides: a pair that reads
    /// no sidecar, a name the split or the sidecar lacks, a stack its experts
    /// do not cut evenly, and a machine where qdot does not fuse Q3_K at `k`,
    /// whose columns the tile reads.
    pub(crate) fn of(src: R8Source<'_>, name: &str) -> Result<R8Stack, crate::ModelError> {
        let sidecar = src.sidecar().ok_or(R8Error::PairReadsNone {
            what: "an r8 stack",
        })?;
        let source = ShardTensor::find(src.split(), name)?;
        let info = sidecar.tensor(name)?.clone();
        let src = &source.info;
        stack_cut(src)?;
        let k = k_of(src);
        if !qdot::fuses(GgmlType::Q3_K, k) {
            return Err(crate::ModelError::HostStack {
                what: "an r8 stack: the row-lane tile reads fused Q3_K columns",
                tensor: name.to_string(),
                ty: GgmlType::Q3_K,
                k,
                why: qdot::QdotError::UnsupportedType(GgmlType::Q3_K),
            });
        }
        Ok(R8Stack {
            source,
            info,
            sidecar: Arc::clone(sidecar),
        })
    }

    /// The source's stack this copy was checked against.
    pub(crate) fn source(&self) -> &ShardTensor {
        &self.source
    }

    /// The open of the sidecar the stack reads.
    pub(crate) fn sidecar(&self) -> &Arc<Sidecar> {
        &self.sidecar
    }

    /// Matrix `e` as a dispatch weight: its rows in [`RowLayout::R8`].
    pub(crate) fn expert(&self, e: usize) -> Result<Weight<'_>, crate::ModelError> {
        let stack = self.sidecar.data_of(&self.info)?;
        expert_weight(
            &self.source.info,
            stack,
            e,
            RowLayout::R8,
            self.source.scale_of(e)?,
        )
    }

    /// The stack as a union call reads it, its bytes resolved once.
    pub(crate) fn stack(&self) -> Result<ExpertStack<'_>, crate::ModelError> {
        let bytes = self.sidecar.data_of(&self.info)?;
        let mut s = ExpertStack::of(&self.source.info, bytes, None)?;
        s.layout = RowLayout::R8;
        Ok(s)
    }
}

/// A stacked expert tensor `{k, n, n_expert}` as a union call reads it,
/// resolved once per call: matrix `e` is the `e`-th of the stack's `n_expert`
/// equal byte runs — the cut [`ShardTensor::expert`] and `moe::expert_view`
/// make — or, for a located stack ([`ExpertStack::located`]), the runs
/// [`StackRuns`] puts it at; either way every matrix has the stack's type,
/// shape and row layout. With a [`StackTier`] lent ([`ExpertStack::with_tier`]),
/// the matrix of an id outside the plan's host segment is the NVMe tier's slot
/// instead, the same bytes in the arena.
#[derive(Clone, Copy)]
pub(crate) struct ExpertStack<'w> {
    name: &'w str,
    ty: GgmlType,
    k: usize,
    n: usize,
    n_expert: usize,
    /// Bytes of one expert's matrix, all its runs.
    per: usize,
    /// The stack's bytes, matrix `e` the `per` bytes at `e · per`; empty for
    /// a located stack.
    bytes: &'w [u8],
    /// Where each matrix's runs lie in which files, for a located stack.
    runs: Option<(&'w StackRuns, &'w dyn Files)>,
    /// The tensor scale each expert's matrix is dotted with, `n_expert` of
    /// them for a type that reads one ([`GgmlType::reads_scale`]), indexed by
    /// id whichever bytes a tier lends; `None` for a type that reads none.
    scale: Option<&'w [f32]>,
    layout: RowLayout,
    tier: Option<StackTier<'w>>,
}

/// The NVMe tier's arena as one stack of a union call reads it
/// ([`ExpertStack::matrix`]): part `part` of layer `layer`'s ids outside the
/// plan's host segment `host_start..host_end` comes from the arena's slot,
/// every id inside it from the stack's own bytes. Copy, so a stack stays one.
#[derive(Clone, Copy)]
pub(crate) struct StackTier<'w> {
    slots: &'w dyn TierSlots,
    layer: usize,
    host_start: u32,
    host_end: u32,
    part: usize,
}

impl<'w> StackTier<'w> {
    /// `slots`' part `part` of layer `layer` for every id outside `host`.
    pub(crate) fn new(
        slots: &'w dyn TierSlots,
        layer: usize,
        host: &Range<u32>,
        part: usize,
    ) -> StackTier<'w> {
        StackTier {
            slots,
            layer,
            host_start: host.start,
            host_end: host.end,
            part,
        }
    }

    /// Whether expert `e` is the arena's: outside the plan's host segment.
    fn lends(&self, e: u32) -> bool {
        !(self.host_start..self.host_end).contains(&e)
    }
}

impl<'w> ExpertStack<'w> {
    /// The stack `info` over its bytes `bytes`, read from the file `info`
    /// came from, row after row, its experts dotted with `scale` — a type that
    /// reads a tensor scale takes one an expert and is refused by name without
    /// them; every other type takes none.
    pub(crate) fn of(
        info: &'w TensorInfo,
        bytes: &'w [u8],
        scale: Option<&'w [f32]>,
    ) -> Result<Self, crate::ModelError> {
        let (n_expert, per) = stack_cut(info)?;
        check_stack_scale(info, n_expert, scale)?;
        Ok(ExpertStack {
            name: &info.name,
            ty: info.ty,
            k: k_of(info),
            n: n_of(info),
            n_expert,
            per,
            bytes,
            runs: None,
            scale,
            layout: RowLayout::Rows,
            tier: None,
        })
    }

    /// The stack `info` whose matrices lie where `runs` puts them in `files`,
    /// in the runs' layout and dotted with `scale` as for [`ExpertStack::of`].
    /// Refused by name as [`StackRuns::shape`] refuses.
    pub(crate) fn located(
        info: &'w TensorInfo,
        files: &'w dyn Files,
        runs: &'w StackRuns,
        scale: Option<&'w [f32]>,
    ) -> Result<Self, crate::ModelError> {
        let (n_expert, per) = runs.shape(info, files)?;
        check_stack_scale(info, n_expert, scale)?;
        Ok(ExpertStack {
            name: &info.name,
            ty: info.ty,
            k: k_of(info),
            n: n_of(info),
            n_expert,
            per,
            bytes: &[],
            runs: Some((runs, files)),
            scale,
            layout: runs.layout,
            tier: None,
        })
    }

    /// Expert `e`'s tensor scale: 1 for a stack of a type that reads none.
    /// `e` is one of the stack's experts, as for [`ExpertStack::matrix`].
    fn scale(&self, e: u32) -> f32 {
        self.scale.map_or(1.0, |s| s[e as usize])
    }

    /// `info`, a stack of `gguf` — a one-file model's own header, which
    /// carries no tensor scale: a type that reads one is refused by name.
    pub(crate) fn in_file(gguf: &'w Gguf, info: &'w TensorInfo) -> Result<Self, crate::ModelError> {
        ExpertStack::of(info, gguf.data(info)?, None)
    }

    /// The stack with the NVMe tier's slots lent for every id outside the
    /// plan's host segment. The caller has filled the slot of every such id
    /// the call reads and checked that each lends one matrix, `per` bytes
    /// (`moe::HostLayer::experts_step_union_into`).
    pub(crate) fn with_tier(self, tier: StackTier<'w>) -> ExpertStack<'w> {
        ExpertStack {
            tier: Some(tier),
            ..self
        }
    }

    /// Bytes of one expert's matrix.
    pub(crate) fn per(&self) -> usize {
        self.per
    }

    /// The units of one matrix's row pass of a call of at most
    /// [`DEFER_MAX_COLS`] columns: its rows, or its r8 groups of rows (a wider
    /// union call's row-lane passes cut [`qdot::LANE_ROWS`] rows a unit,
    /// [`UnionRows::grain`]).
    pub(crate) fn units(&self) -> usize {
        self.n / self.layout.grain()
    }

    /// Expert `e`'s matrix as a warm fills it: the span of its rows' run and,
    /// for planes, the span of its group scales' run, each with the units a
    /// row pass over it cuts them in (a row of either run is a unit's share).
    /// `None` when `e` is a tier id whose slot is unfilled — a warm never
    /// fills one.
    pub(crate) fn warm_spans(&self, e: u32) -> Option<[Option<WarmSpan<'w>>; 2]> {
        let m = self.matrix_of(e)?;
        let units = self.units();
        Some([
            Some(WarmSpan {
                bytes: m.rows,
                units,
            }),
            (!m.scale_plane.is_empty()).then_some(WarmSpan {
                bytes: m.scale_plane,
                units,
            }),
        ])
    }

    /// Expert `e`'s matrix bytes: the tier's slot for an id the tier lends,
    /// else the stack's own. `e` is one of the stack's experts: a union call
    /// checks its ids against the stack by name before any pass.
    fn matrix(&self, e: u32) -> MatrixBytes<'w> {
        self.matrix_of(e).expect(
            "host union: a tier id's slot is filled and checked before the call \
             (HostLayer::experts_step_union_into)",
        )
    }

    /// [`ExpertStack::matrix`], `None` for a tier id whose slot is unfilled.
    /// A slot is one run of the matrix's `per` bytes, a planes matrix's codes
    /// then its group scales; one of another length is the tier check's
    /// refusal ([`StackTier`]), so this cut never reads past it.
    fn matrix_of(&self, e: u32) -> Option<MatrixBytes<'w>> {
        if let Some(t) = self.tier
            && t.lends(e)
        {
            let slot = t.slots.slot(t.layer, e, t.part)?;
            let codes = match self.layout {
                RowLayout::Planes => planes_codes_bytes(self.k, self.n).min(slot.len()),
                RowLayout::Rows | RowLayout::R8 => slot.len(),
            };
            let (rows, scale_plane) = slot.split_at(codes);
            return Some(MatrixBytes { rows, scale_plane });
        }
        let e = e as usize;
        Some(match self.runs {
            Some((runs, files)) => {
                let (rows, scale_plane) = runs.runs_in(files, e);
                MatrixBytes { rows, scale_plane }
            }
            None => MatrixBytes {
                rows: &self.bytes[e * self.per..(e + 1) * self.per],
                scale_plane: &[],
            },
        })
    }
}

/// The refusal of stack `info` of `n_expert` experts over `scale`: a type that
/// reads a tensor scale ([`GgmlType::reads_scale`]) takes one an expert and is
/// refused by name without them, where the dot would run unscaled.
fn check_stack_scale(
    info: &TensorInfo,
    n_expert: usize,
    scale: Option<&[f32]>,
) -> Result<(), crate::ModelError> {
    if (info.ty.reads_scale() || scale.is_some()) && scale.is_none_or(|s| s.len() != n_expert) {
        return Err(unscaled(info));
    }
    Ok(())
}

/// The bytes of one matrix as a pair reads them: its rows' run (a planes
/// matrix's codes) and, for [`RowLayout::Planes`], the run of its group
/// scales; empty for any other layout.
#[derive(Clone, Copy)]
struct MatrixBytes<'a> {
    rows: &'a [u8],
    scale_plane: &'a [u8],
}

impl MatrixBytes<'_> {
    /// Bytes of the matrix, every run.
    fn len(&self) -> usize {
        self.rows.len() + self.scale_plane.len()
    }
}

/// One weight matrix as a dispatch reads it — type, `k` × `n`, the bytes and
/// the layout of its rows in them — resolved from the file that holds it.
/// Outside this crate the only way to make one is through a [`ShardTensor`]
/// and its split; inside it, a one-file model's own headers and the host
/// tier's r8 stacks make one too. Copy and allocation-free: a host call cuts
/// its experts' matrices per token.
#[derive(Clone, Copy)]
pub struct Weight<'a> {
    ty: GgmlType,
    k: usize,
    n: usize,
    /// The rows' run; for [`RowLayout::Planes`], the codes of every row.
    bytes: &'a [u8],
    /// The run of group scales of a [`RowLayout::Planes`] matrix; empty for
    /// any other layout.
    scale_plane: &'a [u8],
    layout: RowLayout,
    /// The tensor scale every row dot is multiplied by (a type that reads
    /// one, [`GgmlType::reads_scale`]); 1 for any other matrix.
    scale: f32,
}

impl<'a> Weight<'a> {
    /// `info` read from `gguf`, which must be the file `info` came from — a
    /// one-file model, whose headers carry no tensor scale: a type that reads
    /// one is refused by name.
    pub(crate) fn in_file(
        gguf: &'a Gguf,
        info: &TensorInfo,
    ) -> Result<Weight<'a>, crate::ModelError> {
        if info.ty.reads_scale() {
            return Err(unscaled(info));
        }
        Ok(Weight {
            ty: info.ty,
            k: k_of(info),
            n: n_of(info),
            bytes: gguf.data(info)?,
            scale_plane: &[],
            layout: RowLayout::Rows,
            scale: 1.0,
        })
    }

    /// The matrix's runs as a pair reads them.
    fn matrix_bytes(&self) -> MatrixBytes<'a> {
        MatrixBytes {
            rows: self.bytes,
            scale_plane: self.scale_plane,
        }
    }

    pub fn ty(&self) -> GgmlType {
        self.ty
    }

    /// The contracted dimension: values per row.
    pub fn k(&self) -> usize {
        self.k
    }

    /// Rows: values per output column.
    pub fn n(&self) -> usize {
        self.n
    }

    /// The rows' bytes; for a planes matrix, the codes of every row.
    pub fn bytes(&self) -> &'a [u8] {
        self.bytes
    }
}

/// `k`, the contracted dimension of a header (0 for a header without dims).
fn k_of(w: &TensorInfo) -> usize {
    w.dims.first().copied().unwrap_or(0) as usize
}

/// `n`, the rows of a header (1 for a one-dim tensor).
fn n_of(w: &TensorInfo) -> usize {
    if w.dims.len() > 1 {
        w.dims[1] as usize
    } else {
        1
    }
}

/// What an `_into` group call cost, at profile level 1 and above (zeros when
/// the profiler is off): its wall, and the part of it the activation stage
/// held — the caller-side combines and pre-pass, or the longest claim pass of
/// a deferred dispatch (a claim is one input's combine and quantization, and
/// every row that reads that input waits for it).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GroupTimes {
    pub wall_ns: u64,
    pub stage_ns: u64,
}

/// [`matmul_q_group`] into the caller's blocks: `outs[i]` must already be
/// `{ws[i].n(), xs[i].ne1}`, and nothing is allocated for the outputs. The
/// profiler rows go under `site`, the activation stage left out of them —
/// the caller records it from the returned [`GroupTimes`]. The values are
/// the allocating entry's, bit for bit (`tests/ops.rs`).
pub fn matmul_q_group_into(
    site: &'static str,
    ws: &[Weight<'_>],
    xs: &[&Tensor2],
    outs: &mut [Tensor2],
) -> Result<GroupTimes, crate::ModelError> {
    matmul_q_group_into_on(Lanes::Flat, site, ws, xs, outs)
}

/// [`matmul_q_group_into`] with its rows laid over the pool's participants as
/// `lanes` says: the same values, bit for bit, whichever lanes.
pub fn matmul_q_group_into_on(
    lanes: Lanes,
    site: &'static str,
    ws: &[Weight<'_>],
    xs: &[&Tensor2],
    outs: &mut [Tensor2],
) -> Result<GroupTimes, crate::ModelError> {
    group_core(
        Weights::Resolved(ws),
        Inputs::Ready(xs),
        Dest::Into {
            site,
            outs,
            pars: &mut [],
        },
        Entry::Plain,
        lanes,
    )
}

/// [`matmul_q_group_swiglu`] into the caller's blocks: `outs[i]` must be
/// `{ws[i].n(), ne1}` and `pars[j]` `{k, ne1}` for the `j`-th combine input,
/// pair order; each par receives its combine. Profiler rows as
/// [`matmul_q_group_into`]'s — the combines are part of the stage.
pub fn matmul_q_group_swiglu_into(
    site: &'static str,
    ws: &[Weight<'_>],
    srcs: &[GroupInput<'_>],
    outs: &mut [Tensor2],
    pars: &mut [Tensor2],
) -> Result<GroupTimes, crate::ModelError> {
    matmul_q_group_swiglu_into_on(Lanes::Flat, site, ws, srcs, outs, pars)
}

/// [`matmul_q_group_swiglu_into`] with its rows laid over the pool's
/// participants as `lanes` says: the same values, bit for bit, whichever
/// lanes.
pub fn matmul_q_group_swiglu_into_on(
    lanes: Lanes,
    site: &'static str,
    ws: &[Weight<'_>],
    srcs: &[GroupInput<'_>],
    outs: &mut [Tensor2],
    pars: &mut [Tensor2],
) -> Result<GroupTimes, crate::ModelError> {
    group_core(
        Weights::Resolved(ws),
        Inputs::Mixed(srcs),
        Dest::Into { site, outs, pars },
        Entry::Plain,
        lanes,
    )
}

/// The most columns a slot of [`matmul_q_group_cols_into`] may carry and
/// still be claimed inside the dispatch: a claim quantizes (and combines)
/// the whole slot, so this bounds how long a row waits on one.
pub const DEFER_MAX_COLS: usize = 8;

/// [`matmul_q_group_swiglu_into`] for the few-column shape — a group of
/// experts over up to [`DEFER_MAX_COLS`] tokens, its inputs
/// [`GroupInput::Cols`] of one block or combines of a few columns each. The
/// engine's host union does not call it (its passes are [`UnionCall`]'s);
/// the host bench's per-chunk union arms do.
/// With the deferral lever on, a slot of up to that many columns is claimed
/// whole by one participant of the row dispatch (its combine, then each of
/// its columns quantized on its own) instead of the caller combining and the
/// pool pre-quantizing. The other entries keep the claim to one-column slots,
/// so a prefill group of a few tokens runs as before. A group with an input
/// wider than [`DEFER_MAX_COLS`] (a bench union arm's chunk) takes the
/// pre-pass, which then also produces each combine, column by column, and its
/// rows are cut into lanes by the tile kernel's cost.
/// Values are the pre-pass arm's, bit for bit: only who runs the combine and
/// the encoder, and which participant runs which rows, change.
pub fn matmul_q_group_cols_into(
    site: &'static str,
    ws: &[Weight<'_>],
    srcs: &[GroupInput<'_>],
    outs: &mut [Tensor2],
    pars: &mut [Tensor2],
) -> Result<GroupTimes, crate::ModelError> {
    group_core(
        Weights::Resolved(ws),
        Inputs::Mixed(srcs),
        Dest::Into { site, outs, pars },
        Entry::Cols,
        Lanes::Flat,
    )
}

/// The entry a group came through, for the rules only the union's entry has.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Entry {
    /// A deferred claim takes one-column slots only.
    Plain,
    /// [`matmul_q_group_cols_into`]: a claim takes slots of up to
    /// [`DEFER_MAX_COLS`] columns; a group with a wider input produces its
    /// combines in the pre-pass and cuts its lanes by the tile's cost.
    Cols,
}

impl Entry {
    /// The widest slot a deferred claim of this entry takes.
    fn defer_cols(self) -> usize {
        match self {
            Entry::Plain => 1,
            Entry::Cols => DEFER_MAX_COLS,
        }
    }
}

/// Where a group's weights come from: headers of one file and that file
/// (the entries that take a `Gguf`), or weights already resolved from the
/// file that holds each ([`Weight`]).
#[derive(Clone, Copy)]
enum Weights<'a> {
    File(&'a Gguf, &'a [&'a TensorInfo]),
    Resolved(&'a [Weight<'a>]),
}

impl<'a> Weights<'a> {
    fn len(self) -> usize {
        match self {
            Weights::File(_, ws) => ws.len(),
            Weights::Resolved(ws) => ws.len(),
        }
    }

    /// Pair `i`'s type, `k` and `n` — no byte read yet, so a bad input width
    /// is reported before a bad placement, as the single-pair call does.
    fn shape(self, i: usize) -> (GgmlType, usize, usize) {
        match self {
            Weights::File(_, ws) => (ws[i].ty, k_of(ws[i]), n_of(ws[i])),
            Weights::Resolved(ws) => (ws[i].ty, ws[i].k, ws[i].n),
        }
    }

    fn bytes(self, i: usize) -> Result<MatrixBytes<'a>, crate::ModelError> {
        match self {
            Weights::File(gguf, ws) => Ok(MatrixBytes {
                rows: gguf.data(ws[i])?,
                scale_plane: &[],
            }),
            Weights::Resolved(ws) => Ok(ws[i].matrix_bytes()),
        }
    }

    /// Pair `i`'s row layout: a file header's rows lie in their type's own
    /// order.
    fn layout(self, i: usize) -> RowLayout {
        match self {
            Weights::File(..) => RowLayout::Rows,
            Weights::Resolved(ws) => ws[i].layout,
        }
    }

    /// Pair `i`'s tensor scale ([`Weight::scale`]). A file header carries none,
    /// so one whose type reads a tensor scale is refused by name.
    fn scale(self, i: usize) -> Result<f32, crate::ModelError> {
        match self {
            Weights::File(_, ws) if ws[i].ty.reads_scale() => Err(unscaled(ws[i])),
            Weights::File(..) => Ok(1.0),
            Weights::Resolved(ws) => Ok(ws[i].scale),
        }
    }
}

/// A group's inputs: ready blocks only, or blocks and SwiGLU combines.
#[derive(Clone, Copy)]
enum Inputs<'a, 'x> {
    /// The deferral decision is `run_group`'s, by slot.
    Ready(&'a [&'x Tensor2]),
    /// The decision is made before any par exists: the claimants produce the
    /// combines only when every input is one column and the claim states
    /// fit; otherwise the caller combines and the group takes the pre-pass.
    Mixed(&'a [GroupInput<'x>]),
}

impl<'a, 'x> Inputs<'a, 'x> {
    fn len(self) -> usize {
        match self {
            Inputs::Ready(xs) => xs.len(),
            Inputs::Mixed(srcs) => srcs.len(),
        }
    }

    fn get(self, i: usize) -> GroupInput<'x> {
        match self {
            Inputs::Ready(xs) => GroupInput::Ready(xs[i]),
            Inputs::Mixed(srcs) => srcs[i],
        }
    }
}

/// Where a group's outputs and the pars of its combines go, and what its
/// profiler rows leave out.
enum Dest<'o> {
    /// Fresh blocks off the pool, one per pair and one per combine, pushed
    /// in pair order; the rows under `site` leave out the combines, which
    /// the `swiglu` site records.
    Alloc {
        site: &'static str,
        outs: &'o mut Vec<Tensor2>,
        pars: &'o mut Vec<Tensor2>,
    },
    /// The caller's blocks, already shaped; the rows under `site` leave out
    /// the activation stage, which the caller records from [`GroupTimes`].
    Into {
        site: &'static str,
        outs: &'o mut [Tensor2],
        pars: &'o mut [Tensor2],
    },
}

/// `silu(gate) · up` into `out`, clamped when the pair carries a limit — the
/// one call every gated combine makes, on a claimant or on the caller. A NaN
/// or an infinity in `gate` or `up` that the clamp would write as a finite
/// value is refused by name after the combine, which reads it in the same pass;
/// without the clamp it stays non-finite and the quantizer refuses it.
fn swiglu_into(gate: &[f32], up: &[f32], limit: Option<f32>, out: &mut [f32]) {
    match limit {
        None => qdot::swiglu(gate, up, out),
        Some(limit) => {
            if !qdot::swiglu_clamp(gate, up, limit, out) {
                let bad = gate.iter().chain(up).find(|v| !v.is_finite());
                panic!("swiglu: non-finite gate or up sum {bad:?}");
            }
        }
    }
}

/// The OAI rule into `out` ([`qdot::swiglu_oai`]) — the one call every OAI
/// combine makes, on a claimant or on the caller. A NaN or an infinity in
/// `gate` or `up` that the clamps would write as a finite value is refused by
/// name after the combine, which reads it in the same pass.
fn swiglu_oai_into(gate: &[f32], up: &[f32], alpha: f32, limit: f32, out: &mut [f32]) {
    if !qdot::swiglu_oai(gate, up, alpha, limit, out) {
        let bad = gate.iter().chain(up).find(|v| !v.is_finite());
        panic!("swigluoai: non-finite gate or up sum {bad:?}");
    }
}

/// The gate-first rule into `out` ([`qdot::swiglu_gclamp`]) — the one call
/// every gate-first combine makes, on a claimant or on the caller. A NaN or
/// an infinity in `gate` or `up` that the clamp would write as a finite value
/// is refused by name after the combine, which reads it in the same pass.
fn swiglu_gclamp_into(gate: &[f32], up: &[f32], limit: f32, out: &mut [f32]) {
    if !qdot::swiglu_gclamp(gate, up, limit, out) {
        let bad = gate.iter().chain(up).find(|v| !v.is_finite());
        panic!("swiglu gate-first: non-finite gate or up sum {bad:?}");
    }
}

/// The SiTU rule into `out`, in the card's op order (`gpu::kquant::act::situ`, the rule the card
/// leg's gate·up kernels run): each scale by its f32 reciprocal, the tanh, the scale back, σ with
/// ik's exponential ([`qdot::expf_ik_scalar`], bit-equal to the device's), then the two products
/// `(a · s) · v`. The tanh is the host libm's where the card's is libdevice's, so a value can
/// differ from the card's by ulps and the host-versus-card contract is a relative L2, not bits.
/// A NaN or an infinity in `gate` or `up` is refused by name after the loop (tanh and σ would
/// write an infinite sum as a finite value); the loop itself carries no branch.
fn situ_into(gate: &[f32], up: &[f32], beta: f32, linear_beta: f32, out: &mut [f32]) {
    assert!(
        beta.is_finite() && beta > 0.0 && linear_beta.is_finite() && linear_beta > 0.0,
        "situ: beta and linear beta must be finite and positive, got {beta} and {linear_beta}"
    );
    let (rb, rl) = (1.0 / beta, 1.0 / linear_beta);
    let mut invalid = false;
    for ((o, &g), &u) in out.iter_mut().zip(gate).zip(up) {
        invalid |= !(g.is_finite() && u.is_finite());
        let a = (g * rb).tanh() * beta;
        let s = 1.0 / (1.0 + qdot::expf_ik_scalar(0.0 - g));
        let v = (u * rl).tanh() * linear_beta;
        *o = (a * s) * v;
    }
    if invalid {
        let bad = gate.iter().chain(up).find(|v| !v.is_finite());
        panic!("situ: non-finite gate or up sum {bad:?}");
    }
}

/// `relu(scale·tanh(u/scale))²` of each `up` value into `out` ([`qdot::tanh::relu2_clamp`]): Mistral
/// 5's `clamped_relu2` (`model::arch::mistral5::moe::clamped_relu2` is the reference's, with libm's
/// `tanhf`). A non-finite input panics by name, as [`relu2_into`]'s does.
fn relu2_clamp_into(up: &[f32], scale: f32, out: &mut [f32]) {
    if !qdot::tanh::relu2_clamp(up, scale, out) {
        let bad = up.iter().find(|u| !u.is_finite());
        panic!("relu2_clamp: non-finite activation value {bad:?}");
    }
}

/// `relu(up)²` into `out`: `r = max(up[i], 0)` then `r · r` of the f32,
/// written once — the one call every relu² combine makes, on a claimant or on
/// the caller. A NaN or an infinity in `up` is refused by name after the loop
/// (the `max` would turn a NaN, and a negative infinity, into zero before the
/// quantizer could see it); the loop itself carries no branch.
fn relu2_into(up: &[f32], out: &mut [f32]) {
    let mut invalid = false;
    for (o, &u) in out.iter_mut().zip(up) {
        invalid |= !u.is_finite();
        let r = u.max(0.0);
        *o = r * r;
    }
    if invalid {
        let bad = up.iter().find(|u| !u.is_finite());
        panic!("relu2: non-finite activation value {bad:?}");
    }
}

/// The allocating entry's caller-side combine: a fresh block and its time,
/// recorded under the combine's site. A plain pair is `ffn::swiglu_timed`
/// itself; a clamped one is the same shape with the clamped call.
fn combine_timed(combine: InputCombine<'_>) -> (Tensor2, u64) {
    if let InputCombine::Swiglu {
        gate,
        up,
        limit: None,
    } = combine
    {
        return swiglu_timed(gate, up);
    }
    let lvl = profile::level();
    let t_call = if lvl > 0 { Some(Instant::now()) } else { None };
    let (rows, cols) = match combine {
        InputCombine::Swiglu { gate, .. }
        | InputCombine::SwigluGateFirst { gate, .. }
        | InputCombine::SwigluOai { gate, .. }
        | InputCombine::Situ { gate, .. } => (gate.ne0, gate.ne1),
        InputCombine::Relu2 { up } | InputCombine::Relu2Clamp { up, .. } => (up.ne0, up.ne1),
    };
    let mut out = Tensor2::scratch(rows, cols);
    combine.write_par(&mut out.data);
    let ns = match t_call {
        Some(t_call) => {
            let ns = t_call.elapsed().as_nanos() as u64;
            profile::record_time(combine.site(), ns);
            ns
        }
        None => 0,
    };
    (out, ns)
}

/// The group engine every multi-pair entry rides: per pair the input-width
/// check, the fused decision, the combine's par (produced by a claimant, by
/// the pre-pass or here), the slot and the output block; then `run_group` and
/// the profiler rows. `entry` sets the widest slot the deferred claim may
/// take and whether a wide group takes the union's pre-pass combine and tile
/// lane cut ([`Entry`]).
fn group_core(
    ws: Weights<'_>,
    inputs: Inputs<'_, '_>,
    dest: Dest<'_>,
    entry: Entry,
    lanes: Lanes,
) -> Result<GroupTimes, crate::ModelError> {
    let n_pairs = ws.len();
    if n_pairs != inputs.len() {
        return Err(crate::ModelError::Shape {
            what: "matmul_q batch",
            want_ne0: n_pairs,
            want_ne1: n_pairs,
            got_ne0: inputs.len(),
            got_ne1: inputs.len(),
        });
    }
    if n_pairs == 0 {
        return Ok(GroupTimes::default());
    }
    // Profiler hook: level 0 one compare, level 1 one `Instant` pair, level 2
    // two more per row, none touching the arithmetic; chunks merge into one
    // `CallAcc` per weight type, so `record` fires once per (call, type).
    let lvl = profile::level();
    let mut pacc = profile::CallAcc::new();
    let t_call = if lvl > 0 { Some(Instant::now()) } else { None };
    let n_combine = (0..n_pairs)
        .filter(|&i| inputs.get(i).combine().is_some())
        .count();
    // One combine form a group (one leg, one form): the site its deferred
    // claim time records under.
    let combine_site = (0..n_pairs)
        .find_map(|i| inputs.get(i).combine().map(|c| c.site()))
        .unwrap_or("swiglu");
    let defer = match inputs {
        Inputs::Ready(_) => defer_quant(),
        Inputs::Mixed(srcs) => {
            defer_quant()
                && n_pairs <= MAX_DEFER_SLOTS
                && srcs
                    .iter()
                    .all(|s| s.shape_of().ne1() <= entry.defer_cols())
        }
    };
    // A bench union arm's chunk: an input wider than any claim takes,
    // so the group is on the pre-pass arm whatever the lever says. Narrower
    // groups — every decode and verify call — never set it.
    let wide = entry == Entry::Cols
        && (0..n_pairs).any(|i| inputs.get(i).shape_of().ne1() > DEFER_MAX_COLS);
    // Who writes a combine's par: the claimant (deferred), the pre-pass
    // column by column (wide), or the caller before the dispatch.
    let caller_combines = !defer && !wide;
    let (site, mut sink) = match dest {
        Dest::Alloc { site, outs, pars } => {
            // Exact capacities: a slot names its par where it sits, so the
            // Vec must never grow past its reservation.
            pars.reserve_exact(n_combine);
            outs.reserve_exact(n_pairs);
            (site, Sink::Alloc { outs, pars })
        }
        Dest::Into { site, outs, pars } => {
            if outs.len() != n_pairs || pars.len() != n_combine {
                return Err(crate::ModelError::Shape {
                    what: "group into: one out per pair, one par per combine",
                    want_ne0: n_pairs,
                    want_ne1: n_combine,
                    got_ne0: outs.len(),
                    got_ne1: pars.len(),
                });
            }
            // One base pointer for the whole call: a slot names each par
            // through it while that par's claimant writes the cells.
            (
                site,
                Sink::Into {
                    outs,
                    pars: pars.as_mut_ptr(),
                },
            )
        }
    };
    let into = matches!(sink, Sink::Into { .. });
    let mut bytes: Flex<MatrixBytes> = Flex::new();
    let mut meta: Flex<PairMeta> = Flex::new();
    let mut slot_of: Flex<usize> = Flex::new();
    let mut cols_of: Flex<Option<&[usize]>> = Flex::new();
    let mut slots: Flex<QuantSlot> = Flex::new();
    let mut caller_combine_ns: u64 = 0;
    let mut j = 0usize;
    for i in 0..n_pairs {
        let (ty, k, n) = ws.shape(i);
        let src = inputs.get(i);
        let xin = src.shape_of();
        if xin.ne0() != k {
            return Err(crate::ModelError::Shape {
                what: "matmul_q input",
                want_ne0: k,
                want_ne1: xin.ne1(),
                got_ne0: xin.ne0(),
                got_ne1: xin.ne1(),
            });
        }
        if let Some(&c) = src
            .cols()
            .and_then(|cols| cols.iter().find(|&&c| c >= xin.ne1()))
        {
            return Err(crate::ModelError::Shape {
                what: "group cols: a listed column past the block",
                want_ne0: k,
                want_ne1: xin.ne1(),
                got_ne0: k,
                got_ne1: c,
            });
        }
        let out_cols = src.out_cols();
        let scale = ws.scale(i)?;
        let b = ws.bytes(i)?;
        // Fused path decided per pair, exactly the single-pair rule: qdot
        // dots the quantized codes directly, so activations are quantized
        // into `qdot::quantize_col`'s layout, and `qdot::fuses` owns the
        // per-type block contract (256 for the K-quants, 32 for Q5_0/Q5_1/Q8_0).
        let fused = qdot::fuses(ty, k);
        let layout = ws.layout(i);
        assert!(
            matches!(layout, RowLayout::Rows | RowLayout::Planes)
                || (fused && n.is_multiple_of(layout.grain())),
            "a row-lane matrix is made only where qdot fuses Q3_K at its k, of whole row-lane \
             groups (R8Stack::of): n = {n}"
        );
        assert!(
            layout != RowLayout::Planes
                || (plane_group(ty).is_some()
                    && fused
                    && b.rows.len() == planes_codes_bytes(k, n)
                    && b.scale_plane.len() == planes_scales_bytes(ty, k, n)),
            "a planes matrix is made only for fused NVFP4_ROWS or MXFP4_ROWS rows, a codes run \
             and a scales run (StackRuns::shape): {ty} with {} and {} bytes for {n} rows of {k} \
             values",
            b.rows.len(),
            b.scale_plane.len()
        );
        let cb = if fused {
            Some(qdot::col_bytes(ty, k))
        } else {
            // The scalar path quantizes into the weight type's activation format;
            // a type without one is refused here, before any column exists.
            gguf::activation_format(ty)?;
            None
        };
        // The combine: produced by the dispatch's claimant (deferred), by the
        // pre-pass (wide) or here on the caller — the same call either way,
        // into the pair's par.
        let (x, swiglu) = match src.combine() {
            None => (SlotBlock::Input(xin), None),
            Some(combine) => {
                if let InputCombine::Swiglu { gate, up, .. }
                | InputCombine::SwigluGateFirst { gate, up, .. }
                | InputCombine::SwigluOai { gate, up, .. }
                | InputCombine::Situ { gate, up, .. } = combine
                    && (up.ne0, up.ne1) != (gate.ne0, gate.ne1)
                {
                    return Err(crate::ModelError::Shape {
                        what: "swiglu up",
                        want_ne0: gate.ne0,
                        want_ne1: gate.ne1,
                        got_ne0: up.ne0,
                        got_ne1: up.ne1,
                    });
                }
                let blk: *mut Tensor2 = match &mut sink {
                    Sink::Alloc { pars, .. } => {
                        let par = if caller_combines {
                            let (par, ns) = combine_timed(combine);
                            caller_combine_ns += ns;
                            par
                        } else {
                            Tensor2::scratch(k, xin.ne1())
                        };
                        pars.push(par);
                        pars.last_mut().expect("just pushed")
                    }
                    Sink::Into { pars, .. } => {
                        // SAFETY: `j < n_combine`, the length checked above;
                        // each index is taken once.
                        let blk = unsafe { pars.add(j) };
                        // SAFETY: the caller's block, lent for the call; no
                        // slot names it yet, so this read and the combine
                        // below are its only accesses.
                        let (ne0, ne1, len) =
                            unsafe { ((*blk).ne0, (*blk).ne1, (*blk).data.len()) };
                        if (ne0, ne1, len) != (k, xin.ne1(), k * xin.ne1()) {
                            return Err(crate::ModelError::Shape {
                                what: "group into par",
                                want_ne0: k,
                                want_ne1: xin.ne1(),
                                got_ne0: ne0,
                                got_ne1: ne1,
                            });
                        }
                        if caller_combines {
                            let t_c = if lvl > 0 { Some(Instant::now()) } else { None };
                            // SAFETY: as the read above.
                            combine.write_par(unsafe { &mut (*blk).data });
                            if let Some(t_c) = t_c {
                                caller_combine_ns += t_c.elapsed().as_nanos() as u64;
                            }
                        }
                        blk
                    }
                };
                j += 1;
                // The cells, not the block: the claimant's `&mut` covers the
                // heap cells only, never the header the slot table reads.
                // SAFETY: `blk` is the par just placed or checked above.
                let write = unsafe { ParWrite((*blk).data.as_mut_ptr(), (*blk).data.len()) };
                // SAFETY: the block never moves during the call (the Vec sits
                // at its exact final capacity, or the caller lent it); the
                // write view goes to exactly one claimant through the slot,
                // and no reader runs before the slot observes DONE or the
                // dispatch joins — this shared ref only names the block for
                // the slot table (metadata reads).
                let par: &Tensor2 = unsafe { &*blk };
                (
                    SlotBlock::Par(par),
                    Some(Combine {
                        combine,
                        par: write,
                    }),
                )
            }
        };
        // The sharing rule — one quantized buffer per DISTINCT (input,
        // encoding): same input block AND same fused-ness AND same activation
        // format. Sound both ways. Sharers write identical bytes: `k` is
        // pinned to the input's `ne0` by the check above, the encoders are
        // pure functions of (activation format, k) — `quantize_col`'s arm
        // and `quantize_activations` both key on the format, never the
        // weight type — and equal format with equal `k` yields equal
        // `col_bytes`. Non-sharers never collide: a different format or
        // fused-ness means the encoders disagree on at least the buffer's
        // representation, so sharing would feed one pair the other's bytes.
        // A combine's par is a distinct block by construction, so it never
        // shares. Bytes the caller quantized ([`GroupInput::Quantized`]) are a
        // slot of their own kind, shared by every pair that names them, after
        // the same rule decided they are this pair's bytes.
        let pre = match src {
            GroupInput::Quantized(_, xq, _) => {
                if !xq.is_of(xin) || !xq.serves(ty, k) {
                    return Err(crate::ModelError::Shape {
                        what: "group quantized cols: filled from another block or for another encoding",
                        want_ne0: xin.ne0(),
                        want_ne1: xin.ne1(),
                        got_ne0: xq.key.map_or(0, |q| q.k),
                        got_ne1: xq.key.map_or(0, |q| q.ne1),
                    });
                }
                Some(xq)
            }
            _ => None,
        };
        let slot = match (swiglu, pre) {
            (Some(..), _) => {
                slots.push(QuantSlot {
                    x,
                    ty,
                    k,
                    cb,
                    swiglu,
                    produced: caller_combines,
                    pre: None,
                });
                slots.len() - 1
            }
            (None, Some(xq)) => (0..slots.len())
                .find(|&s| slots.get(s).pre.is_some_and(|q| std::ptr::eq(q, xq)))
                .unwrap_or_else(|| {
                    slots.push(QuantSlot {
                        x,
                        ty,
                        k,
                        cb,
                        swiglu: None,
                        produced: false,
                        pre: Some(xq),
                    });
                    slots.len() - 1
                }),
            (None, None) => (0..slots.len())
                .find(|&s| {
                    let q = slots.get(s);
                    q.swiglu.is_none()
                        && q.pre.is_none()
                        && q.x.is_input(xin)
                        && q.cb == cb
                        && gguf::activation_format(q.ty) == gguf::activation_format(ty)
                })
                .unwrap_or_else(|| {
                    slots.push(QuantSlot {
                        x,
                        ty,
                        k,
                        cb,
                        swiglu: None,
                        produced: false,
                        pre: None,
                    });
                    slots.len() - 1
                }),
        };
        bytes.push(b);
        meta.push(PairMeta {
            ty,
            k,
            n,
            row_bytes: (b.rows.len() + b.scale_plane.len()) / n,
            layout,
            scale,
        });
        slot_of.push(slot);
        cols_of.push(src.cols());
        match &mut sink {
            Sink::Alloc { outs, .. } => outs.push(Tensor2::scratch(n, out_cols)),
            Sink::Into { outs, .. } => {
                let o = &outs[i];
                if (o.ne0, o.ne1, o.data.len()) != (n, out_cols, n * out_cols) {
                    return Err(crate::ModelError::Shape {
                        what: "group into out",
                        want_ne0: n,
                        want_ne1: out_cols,
                        got_ne0: o.ne0,
                        got_ne1: o.ne1,
                    });
                }
            }
        }
    }
    LAST_QUANT_SLOTS.store(slots.len(), std::sync::atomic::Ordering::Relaxed);

    let outs: &mut [Tensor2] = match sink {
        Sink::Alloc { outs, .. } => outs,
        Sink::Into { outs, .. } => outs,
    };
    // SAFETY: the construction-site argument in `run_group`'s pair build.
    let rt = run_group(
        &slots,
        &PairMap {
            slot_of: &slot_of,
            cols_of: &cols_of,
        },
        &bytes,
        &meta,
        outs,
        lvl,
        &mut pacc,
        Arm {
            defer_cols: defer.then_some(entry.defer_cols()),
            tile_lanes: wide,
            lanes,
        },
    )?;
    // What the rows leave out: the combines, which the allocating entry's
    // `swiglu` site records; or the whole activation stage, which an `_into`
    // caller records.
    let left_out = if into {
        caller_combine_ns + rt.stage_ns
    } else {
        if defer && lvl > 0 && n_combine > 0 {
            profile::record_time(combine_site, rt.swiglu_ns);
        }
        caller_combine_ns + rt.swiglu_ns
    };
    let mut times = GroupTimes::default();
    if let Some(t_call) = t_call {
        let wall_ns = t_call.elapsed().as_nanos() as u64;
        record_rows(site, &meta, &bytes, wall_ns.saturating_sub(left_out), &pacc);
        if into {
            times = GroupTimes {
                wall_ns,
                stage_ns: left_out,
            };
        }
    }
    Ok(times)
}

/// [`Dest`] inside the pair loop: the allocating entry's Vecs, or the
/// caller's outputs and the base pointer of its pars.
enum Sink<'o> {
    Alloc {
        outs: &'o mut Vec<Tensor2>,
        pars: &'o mut Vec<Tensor2>,
    },
    Into {
        outs: &'o mut [Tensor2],
        pars: *mut Tensor2,
    },
}

/// One profiler row per distinct weight type the group carried: rows, `k`
/// and weight bytes exact per type; `ns` and the stage accumulators split by
/// weight-byte share — the honest per-type statement without per-type
/// timers. The shares sum to `ns`, so `instrumented_ns` never counts a group
/// twice, and a single-type group records exactly the homogeneous values.
fn record_rows(
    site: &'static str,
    meta: &Flex<PairMeta>,
    bytes: &Flex<MatrixBytes<'_>>,
    ns: u64,
    pacc: &profile::CallAcc,
) {
    let wb_total: u64 = (0..bytes.len()).map(|i| bytes.get(i).len() as u64).sum();
    let mut tys: Flex<(GgmlType, u64, u64, u64)> = Flex::new();
    for i in 0..meta.len() {
        let m = *meta.get(i);
        let wb = bytes.get(i).len() as u64;
        let mut j = 0;
        while j < tys.len() && tys.get(j).0 != m.ty {
            j += 1;
        }
        if j == tys.len() {
            tys.push((m.ty, m.n as u64, m.k as u64 * m.n as u64, wb));
        } else {
            let e = tys.get_mut(j);
            *e = (
                e.0,
                e.1 + m.n as u64,
                e.2 + m.k as u64 * m.n as u64,
                e.3 + wb,
            );
        }
    }
    for t in 0..tys.len() {
        let &(ty, rows, k_total, wb) = tys.get(t);
        let share = |ns: u64| {
            u64::try_from((u128::from(ns) * u128::from(wb)) / u128::from(wb_total))
                .expect("a byte share of ns is at most ns")
        };
        profile::record(
            site,
            ty,
            rows,
            k_total,
            wb,
            share(ns),
            &pacc.scaled(wb, wb_total),
        );
    }
}

/// Pairs a group carries before its bookkeeping spills to the heap. The
/// step's widest group is MoE gate/up — `2·n_used + 2 = 14` at `n_used = 6` —
/// and `wv_b`'s per-head batch is 16; both stay inline, so a decode step's
/// groups allocate nothing but their outputs.
const GROUP_INLINE: usize = 16;

/// Per-call group bookkeeping: a fixed stack block for the first
/// [`GROUP_INLINE`] entries, the heap past that. Indexed access only — the
/// walkers advance monotonically and never need a contiguous slice.
struct Flex<T> {
    inline: [Option<T>; GROUP_INLINE],
    heap: Vec<T>,
    len: usize,
}

impl<T> Flex<T> {
    fn new() -> Self {
        Flex {
            inline: std::array::from_fn(|_| None),
            heap: Vec::new(),
            len: 0,
        }
    }

    fn push(&mut self, v: T) {
        if self.len < GROUP_INLINE {
            self.inline[self.len] = Some(v);
        } else {
            self.heap.push(v);
        }
        self.len += 1;
    }

    fn len(&self) -> usize {
        self.len
    }

    /// An index below `len`; the inline tail above it is never read.
    fn get(&self, i: usize) -> &T {
        if i < GROUP_INLINE {
            self.inline[i].as_ref().expect("index below len is filled")
        } else {
            &self.heap[i - GROUP_INLINE]
        }
    }

    fn get_mut(&mut self, i: usize) -> &mut T {
        if i < GROUP_INLINE {
            self.inline[i].as_mut().expect("index below len is filled")
        } else {
            &mut self.heap[i - GROUP_INLINE]
        }
    }
}

impl Flex<QuantCols> {
    /// Hand every buffer back to its pool — the heap arm drains from the
    /// end because `swap_remove` shortens it.
    fn release_all(&mut self) {
        while let Some(q) = self.heap.pop() {
            q.release();
        }
        for slot in &mut self.inline {
            if let Some(q) = slot.take() {
                q.release();
            }
        }
        self.len = 0;
    }
}

impl<T> Default for Flex<T> {
    fn default() -> Self {
        Self::new()
    }
}

/// One (weight view, activation block) pair plus everything a row needs. Its
/// rows run in [`PairWork::compute_rows`]: file rows there, row-lane groups in
/// [`PairWork::compute_groups`]. The two cut a row's columns into tile runs
/// differently — greedy runs of [`qdot::TILE_COLS`] (of [`qdot::WIDE_COLS`]
/// for a type with a wide kernel) against even runs — and
/// write the same values, because every qdot tile writes each (row, column)'s
/// `dot_row` value bit for bit.
/// A group is heterogeneous: `ty`/`k`/`n` are this pair's own, not the call's.
struct PairWork<'a> {
    ty: GgmlType,
    k: usize,
    n: usize,
    /// The rows' run; for [`RowLayout::Planes`], the codes of every row.
    bytes: &'a [u8],
    /// The run of group scales of a [`RowLayout::Planes`] pair; empty for any
    /// other layout.
    scale_plane: &'a [u8],
    row_bytes: usize,
    /// Fused qdot columns: (stride `cb`, quantized byte buffer) as raw parts
    /// — a deferred dispatch's claimer may still be writing them when this
    /// pair is built, so `compute_rows` forms the slice only after the slot
    /// observes DONE.
    fused_cols: Option<(usize, *const u8)>,
    /// Scalar-path f32 round trip; null on the fused path. Same raw-parts
    /// contract as `fused_cols`.
    q_f32: *const f32,
    /// The slot's columns — what `fused_cols` / `q_f32` hold.
    src_ne1: usize,
    /// Output column `t` reads slot column `cols[t]`; `None` is `t` itself.
    cols: Option<&'a [usize]>,
    /// Output columns.
    ne1: usize,
    out: SharedOut,
    /// Where each row's bytes lie: a row-lane pair computes its rows a group
    /// at a time.
    layout: RowLayout,
    /// The tensor scale each of the pair's dots is multiplied by, once, after
    /// the dot ([`PairMeta::scale`]): 1 for a pair of a type that reads none
    /// and a file holds none beside, and for an r8 pair, which is of one.
    scale: f32,
    /// The slot whose columns this pair reads, and the claim table when
    /// quantization is deferred into the dispatch (`None`: the pre-pass
    /// completed every column before any row runs).
    slot: usize,
    defer: Option<&'a DeferredSlots<'a>>,
}
// SAFETY: `fused_cols` and `q_f32` are bare pointers — the type does not bind them
// to `'a`, so the contract is the `run_group` construction site's: they point into
// column buffers that outlive the dispatch, and `compute_rows` forms a slice only
// after the slot observes DONE (deferred) or the pre-pass join (ordinary).
unsafe impl<'a> Send for PairWork<'a> {}
// SAFETY: sharing one table across the dispatch adds no aliasing — the column cells
// are read-only once published, and each participant writes only the output cells its
// own row range owns.
unsafe impl<'a> Sync for PairWork<'a> {}

/// The per-pair facts resolved before any output block exists.
#[derive(Clone, Copy)]
struct PairMeta {
    ty: GgmlType,
    k: usize,
    n: usize,
    /// Bytes of one row, every run of it.
    row_bytes: usize,
    layout: RowLayout,
    /// The tensor scale each of the pair's dots is multiplied by
    /// ([`Weight::scale`]).
    scale: f32,
}

impl<'a> PairWork<'a> {
    /// The one construction path both dispatch shapes ride; the SAFETY
    /// argument for the output pointer lives at the callers, where the split
    /// is decided. `src` is the slot's write view, its column count and the
    /// pair's column map.
    fn new(
        out: &mut Tensor2,
        bytes: MatrixBytes<'a>,
        src: (SharedQuantCols, usize, Option<&'a [usize]>),
        m: PairMeta,
        slot: usize,
        defer: Option<&'a DeferredSlots<'a>>,
    ) -> PairWork<'a> {
        let ne1 = out.ne1;
        PairWork::at(
            (SharedOut(out.data.as_mut_ptr()), ne1),
            bytes,
            src,
            m,
            slot,
            defer,
        )
    }

    /// [`PairWork::new`] over an output block named by its first cell and its
    /// columns: `n · ne1` cells from there, column `t` at `t · n`.
    fn at(
        (out_ptr, ne1): (SharedOut, usize),
        bytes: MatrixBytes<'a>,
        src: (SharedQuantCols, usize, Option<&'a [usize]>),
        m: PairMeta,
        slot: usize,
        defer: Option<&'a DeferredSlots<'a>>,
    ) -> PairWork<'a> {
        let (q, src_ne1, cols) = src;
        let (fused_cols, q_f32) = match q {
            SharedQuantCols::Bytes { cb, ptr } => (Some((cb, ptr as *const u8)), std::ptr::null()),
            SharedQuantCols::F32(ptr) => (None, ptr as *const f32),
        };
        PairWork {
            ty: m.ty,
            k: m.k,
            n: m.n,
            bytes: bytes.rows,
            scale_plane: bytes.scale_plane,
            row_bytes: m.row_bytes,
            fused_cols,
            q_f32,
            src_ne1,
            cols,
            ne1,
            out: out_ptr,
            layout: m.layout,
            scale: m.scale,
            slot,
            defer,
        }
    }

    /// The slot column output column `t` reads.
    #[inline(always)]
    fn col(&self, t: usize) -> usize {
        match self.cols {
            Some(cols) => cols[t],
            None => t,
        }
    }

    /// Rows `rows` of this pair across every token column → cells `t * n + r`; ROW_BUF is borrowed once per call.
    ///
    /// # Safety
    ///
    /// `rows` lies inside `0..n` (whole groups of [`qdot::Q3K_R8_ROWS`] for a
    /// row-lane pair), and no other participant computes any of those rows,
    /// or touches their output cells, until the dispatch joins. The column
    /// buffer this pair was built over holds `src_ne1` columns for the whole
    /// call, and every write to it happens before this call's reads: the
    /// pre-pass join, the slot's DONE that `defer` waits for here, or a union
    /// pass's claim wait in its `compute`.
    unsafe fn compute_rows(
        &self,
        rows: Range<usize>,
        lvl: u8,
        acc: &mut profile::CallAcc,
    ) -> Result<(), crate::ModelError> {
        let (ty, k, n) = (self.ty, self.k, self.n);
        // A deferred slot's columns must be complete before its rows read
        // them; on the pre-pass arm this is a no-op (no claim table).
        if let Some(defer) = self.defer {
            defer.wait_ready(self.slot);
        }
        if let Some((cb, aptr)) = self.fused_cols {
            // SAFETY: the slot's buffer is `src_ne1 * cb` bytes as allocated,
            // and its writes happen before this read (this fn's `# Safety`;
            // on the deferred arm, the DONE the wait above just observed).
            let acol = unsafe { std::slice::from_raw_parts(aptr, self.src_ne1 * cb) };
            if self.layout == RowLayout::R8 {
                return self.compute_groups(rows, acol, cb, lvl, acc);
            }
            if self.layout == RowLayout::Planes {
                return self.compute_planes(rows, acol, cb, lvl, acc);
            }
            // Fused rows: `qdot` dots the weight bytes and the quantized
            // columns directly — no f32 row, ROW_BUF untouched;
            // `add_dequant_w` stays 0 (the dequant is in the dot timer). A
            // lone column takes `qdot::dot_row`; runs of up to
            // `qdot::TILE_COLS` columns take `qdot::dot_row_cols`, which
            // unpacks the row's blocks once per run, and a type with a wide
            // kernel (`qdot::has_wide`) takes runs of up to `qdot::WIDE_COLS`
            // through `qdot::dot_row_cols_wide`, which unpacks them once per
            // run of that width; each writes each column's `dot_row` value
            // bit for bit.
            let wide = qdot::has_wide(ty);
            let run = if wide {
                qdot::WIDE_COLS
            } else {
                qdot::TILE_COLS
            };
            // Validate shapes/features and build column pointers once per row
            // chunk (or 32-row L2 block for large column counts) instead of
            // per row.
            if self.ne1 == 1 {
                let nrows = rows.len();
                let c = self.col(0);
                let col0 = &acol[c * cb..(c + 1) * cb];
                let wchunk = &self.bytes[rows.start * self.row_bytes..rows.end * self.row_bytes];
                // SAFETY: cells `rows.start..rows.end` belong exclusively to this chunk.
                let out_col = unsafe { self.out.cells_mut(rows.start, nrows) };
                let t_dot = if lvl >= 2 { Some(Instant::now()) } else { None };
                qdot::dot_rows_cols(
                    ty,
                    wchunk,
                    self.row_bytes,
                    &[col0],
                    k,
                    self.scale,
                    &mut [out_col],
                )?;
                if let Some(t_dot) = t_dot {
                    acc.add_dot(t_dot.elapsed().as_nanos() as u64);
                }
            } else if self.ne1 <= run {
                let m = self.ne1;
                let nrows = rows.len();
                let wchunk = &self.bytes[rows.start * self.row_bytes..rows.end * self.row_bytes];
                let cols: [&[u8]; qdot::WIDE_COLS] = std::array::from_fn(|i| {
                    let c = self.col(i.min(m - 1));
                    &acol[c * cb..(c + 1) * cb]
                });
                let mut out_cols: [&mut [f32]; qdot::WIDE_COLS] = std::array::from_fn(|i| {
                    if i < m {
                        // SAFETY: cells `i * n + rows` belong exclusively to this chunk and `i` is distinct.
                        unsafe { self.out.cells_mut(i * n + rows.start, nrows) }
                    } else {
                        &mut []
                    }
                });
                let t_dot = if lvl >= 2 { Some(Instant::now()) } else { None };
                qdot::dot_rows_cols(
                    ty,
                    wchunk,
                    self.row_bytes,
                    &cols[..m],
                    k,
                    self.scale,
                    &mut out_cols[..m],
                )?;
                if let Some(t_dot) = t_dot {
                    acc.add_dot(t_dot.elapsed().as_nanos() as u64);
                }
            } else {
                const ROW_BLOCK: usize = 32;
                let t_dot = if lvl >= 2 { Some(Instant::now()) } else { None };
                let mut r0 = rows.start;
                while r0 < rows.end {
                    let r1 = (r0 + ROW_BLOCK).min(rows.end);
                    let nr = r1 - r0;
                    let wblock = &self.bytes[r0 * self.row_bytes..r1 * self.row_bytes];
                    let mut t0 = 0;
                    while t0 < self.ne1 {
                        let m = (self.ne1 - t0).min(run);
                        let cols: [&[u8]; qdot::WIDE_COLS] = std::array::from_fn(|i| {
                            let c = self.col(t0 + i.min(m - 1));
                            &acol[c * cb..(c + 1) * cb]
                        });
                        let mut out_cols: [&mut [f32]; qdot::WIDE_COLS] =
                            std::array::from_fn(|i| {
                                if i < m {
                                    // SAFETY: `(t0 + i) * n + r0..r1` belongs exclusively to this chunk.
                                    unsafe { self.out.cells_mut((t0 + i) * n + r0, nr) }
                                } else {
                                    &mut []
                                }
                            });
                        qdot::dot_rows_cols(
                            ty,
                            wblock,
                            self.row_bytes,
                            &cols[..m],
                            k,
                            self.scale,
                            &mut out_cols[..m],
                        )?;
                        t0 += m;
                    }
                    r0 = r1;
                }
                if let Some(t_dot) = t_dot {
                    acc.add_dot(t_dot.elapsed().as_nanos() as u64);
                }
            }
            Ok(())
        } else {
            assert!(
                self.layout == RowLayout::Rows,
                "a row-lane matrix is read only on the fused path (R8Stack::of)"
            );
            // SAFETY: `k * src_ne1` f32s as allocated, ordered before this
            // read exactly as the fused arm above.
            let q_f32 = unsafe { std::slice::from_raw_parts(self.q_f32, k * self.src_ne1) };
            let use_dot_f32 = ty == GgmlType::F32 && qdot::has_dot_f32(k);
            if use_dot_f32 {
                let nrows = rows.len();
                let wchunk = &self.bytes[rows.start * self.row_bytes..rows.end * self.row_bytes];
                let t_dot = if lvl >= 2 { Some(Instant::now()) } else { None };
                for t in 0..self.ne1 {
                    let c = self.col(t);
                    let xc = &q_f32[c * k..(c + 1) * k];
                    // SAFETY: cells `t * n + rows` belong exclusively to this chunk.
                    let out_col = unsafe { self.out.cells_mut(t * n + rows.start, nrows) };
                    let ok = qdot::dot_f32_rows(wchunk, self.row_bytes, xc, self.scale, out_col);
                    assert!(ok, "has_dot_f32(k) was verified above");
                }
                if let Some(t_dot) = t_dot {
                    acc.add_dot(t_dot.elapsed().as_nanos() as u64);
                }
                return Ok(());
            }
            ROW_BUF.with(|cell| {
                let mut scratch = cell.borrow_mut();
                if scratch.len() < k {
                    scratch.resize(k, 0.0);
                }
                let row = &mut scratch[..k];
                for r in rows {
                    let src = &self.bytes[r * self.row_bytes..(r + 1) * self.row_bytes];
                    // Weight side: dequant_row, or the byte walk in its place for F32 rows.
                    let t_d = if lvl >= 2 { Some(Instant::now()) } else { None };
                    if ty == GgmlType::F32 {
                        let (words, _) = src.as_chunks::<4>();
                        let words = &words[..row.len()];
                        for (v, w) in row.iter_mut().zip(words) {
                            *v = f32::from_le_bytes(*w);
                        }
                    } else {
                        dequant_row(ty, src, row)?;
                    }
                    if let Some(t_d) = t_d {
                        acc.add_dequant_w(t_d.elapsed().as_nanos() as u64);
                    }
                    let t_dot = if lvl >= 2 { Some(Instant::now()) } else { None };
                    for t in 0..self.ne1 {
                        let c = self.col(t);
                        let xc = &q_f32[c * k..(c + 1) * k];
                        let mut a = 0.0f32;
                        for i in 0..k {
                            a += row[i] * xc[i];
                        }
                        // SAFETY: cell `t * n + r` is inside this chunk's row range — see the SharedOut construction site.
                        unsafe { self.out.write(t * n + r, a * self.scale) };
                    }
                    if let Some(t_dot) = t_dot {
                        acc.add_dot(t_dot.elapsed().as_nanos() as u64);
                    }
                }
                Ok(())
            })
        }
    }

    /// Rows `rows` of a row-lane pair across every token column, whole
    /// groups of [`qdot::Q3K_R8_ROWS`] — the units a row dispatch hands a
    /// row-lane pair — against the quantized columns `acol` of `cb` bytes:
    /// each group through [`qdot::dot_q3k_r8_cols`] in ⌈`ne1` /
    /// [`qdot::TILE_COLS`]⌉ runs of columns cut evenly. The tile writes each
    /// (row, column)'s `dot_row` value bit for bit, so neither the cut nor
    /// the grouping moves a value.
    fn compute_groups(
        &self,
        rows: Range<usize>,
        acol: &[u8],
        cb: usize,
        lvl: u8,
        acc: &mut profile::CallAcc,
    ) -> Result<(), crate::ModelError> {
        const G: usize = qdot::Q3K_R8_ROWS;
        assert!(
            rows.start.is_multiple_of(G) && rows.end.is_multiple_of(G),
            "a row-lane pair's rows {rows:?} run in whole groups of {G}"
        );
        if self.ne1 == 0 {
            return Ok(());
        }
        let (k, n) = (self.k, self.n);
        let group_bytes = G * self.row_bytes;
        let runs = self.ne1.div_ceil(qdot::TILE_COLS);
        let (base, extra) = (self.ne1 / runs, self.ne1 % runs);
        for g in rows.start / G..rows.end / G {
            let src = &self.bytes[g * group_bytes..(g + 1) * group_bytes];
            let t_dot = if lvl >= 2 { Some(Instant::now()) } else { None };
            let mut t0 = 0;
            for run in 0..runs {
                let m = base + usize::from(run < extra);
                let cols: [&[u8]; qdot::TILE_COLS] = std::array::from_fn(|i| {
                    let c = self.col(t0 + i.min(m - 1));
                    &acol[c * cb..(c + 1) * cb]
                });
                let mut v = [[0.0f32; G]; qdot::TILE_COLS];
                qdot::dot_q3k_r8_cols(src, &cols[..m], k, &mut v[..m])?;
                for (i, col) in v[..m].iter().enumerate() {
                    for (r, &val) in col.iter().enumerate() {
                        // SAFETY: row `g·G + r` is inside `rows`, whole groups
                        // of this chunk's own (the assert above) — see the
                        // SharedOut construction site.
                        unsafe { self.out.write((t0 + i) * n + g * G + r, val) };
                    }
                }
                t0 += m;
            }
            if let Some(t_dot) = t_dot {
                acc.add_dot(t_dot.elapsed().as_nanos() as u64);
            }
        }
        Ok(())
    }

    /// Rows `rows` of a [`RowLayout::Planes`] pair across every token column
    /// against the quantized columns `acol` of `cb` bytes: each row's code
    /// row and scale row, one in each run of the matrix, in one call of the
    /// planes entry over the chunk's rows and every column
    /// ([`qdot::dot_nvfp4_planes_rows_cols`] or
    /// [`qdot::dot_mxfp4_planes_rows_cols`] by the type, each column's
    /// [`qdot::dot_nvfp4_planes_row`] or [`qdot::dot_mxfp4_planes_row`] value
    /// bit for bit), times the matrix's tensor scale (1 for MXFP4_ROWS, which
    /// has none).
    fn compute_planes(
        &self,
        rows: Range<usize>,
        acol: &[u8],
        cb: usize,
        lvl: u8,
        acc: &mut profile::CallAcc,
    ) -> Result<(), crate::ModelError> {
        let (k, n) = (self.k, self.n);
        let group = plane_group(self.ty)
            .unwrap_or_else(|| panic!("a planes pair of {}: no planes type", self.ty));
        let (code_row, scale_row) = (k / 2, k / group);
        let (codes, scales) = (self.bytes, self.scale_plane);
        assert!(
            codes.len() == n * code_row && scales.len() == n * scale_row,
            "a planes pair's runs are {} code and {} scale bytes, got {} and {}",
            n * code_row,
            n * scale_row,
            codes.len(),
            scales.len()
        );
        let t_dot = if lvl >= 2 { Some(Instant::now()) } else { None };
        let col = |t: usize| {
            let c = self.col(t);
            &acol[c * cb..(c + 1) * cb]
        };
        let emit = |r: usize, t: usize, v: f32| {
            // SAFETY: cell `t * n + r` is inside this chunk's row range — see the SharedOut construction site.
            unsafe { self.out.write(t * n + r, v * self.scale) };
        };
        match self.ty {
            GgmlType::MXFP4_ROWS => {
                qdot::dot_mxfp4_planes_rows_cols((codes, scales), rows, k, (self.ne1, col), emit)
            }
            _ => qdot::dot_nvfp4_planes_rows_cols((codes, scales), rows, k, (self.ne1, col), emit),
        }
        if let Some(t_dot) = t_dot {
            acc.add_dot(t_dot.elapsed().as_nanos() as u64);
        }
        Ok(())
    }

    /// Rows `rows` — whole groups of [`qdot::LANE_ROWS`] — of a Q4_K, Q5_K or
    /// Q6_K pair read row after row, across every token column, through qdot's row
    /// lanes: each group unpacked once into this participant's [`LANE_BUF`]
    /// ([`qdot::pack_lanes`]), then dotted with the columns in runs of up to
    /// [`qdot::TILE_COLS`] ([`qdot::dot_lanes_cols`]), which writes each (row,
    /// column)'s `dot_row` value bit for bit. Under [`lane_prefetch`] each
    /// group's pack also prefetches the group after it in `rows`.
    ///
    /// # Safety
    ///
    /// [`PairWork::compute_rows`]' contract, with `rows` in whole groups.
    unsafe fn compute_lanes(
        &self,
        rows: Range<usize>,
        lvl: u8,
        acc: &mut profile::CallAcc,
    ) -> Result<(), crate::ModelError> {
        const G: usize = qdot::LANE_ROWS;
        assert!(
            rows.start.is_multiple_of(G) && rows.end.is_multiple_of(G),
            "a row-lane pair's rows {rows:?} run in whole groups of {G}"
        );
        assert!(
            self.layout == RowLayout::Rows,
            "row lanes read a stack's rows row after row"
        );
        let Some((cb, aptr)) = self.fused_cols else {
            panic!("row lanes read quantized columns: the pair has f32 columns");
        };
        if let Some(defer) = self.defer {
            defer.wait_ready(self.slot);
        }
        if self.ne1 == 0 {
            return Ok(());
        }
        // SAFETY: the slot's buffer is `src_ne1 * cb` bytes as allocated, and
        // its writes happen before this read (`compute_rows`' `# Safety`).
        let acol = unsafe { std::slice::from_raw_parts(aptr, self.src_ne1 * cb) };
        let (ty, k, n) = (self.ty, self.k, self.n);
        let group_bytes = G * self.row_bytes;
        let ahead = lane_prefetch();
        let last = rows.end / G;
        LANE_BUF.with(|cell| {
            let mut buf = cell.borrow_mut();
            let len = qdot::lane_pack_bytes(k);
            if buf.len() < len {
                buf.resize(len, 0);
            }
            let packed = &mut buf[..len];
            for g in rows.start / G..rows.end / G {
                let t_dot = if lvl >= 2 { Some(Instant::now()) } else { None };
                let next: &[u8] = if ahead && g + 1 < last {
                    &self.bytes[(g + 1) * group_bytes..(g + 2) * group_bytes]
                } else {
                    &[]
                };
                qdot::pack_lanes(
                    ty,
                    &self.bytes[g * group_bytes..(g + 1) * group_bytes],
                    next,
                    k,
                    packed,
                )?;
                let mut t0 = 0;
                while t0 < self.ne1 {
                    let m = (self.ne1 - t0).min(qdot::TILE_COLS);
                    let cols: [&[u8]; qdot::TILE_COLS] = std::array::from_fn(|i| {
                        let c = self.col(t0 + i.min(m - 1));
                        &acol[c * cb..(c + 1) * cb]
                    });
                    let mut v = [[0.0f32; G]; qdot::TILE_COLS];
                    qdot::dot_lanes_cols(ty, packed, &cols[..m], k, &mut v[..m])?;
                    for (i, col) in v[..m].iter().enumerate() {
                        for (r, &val) in col.iter().enumerate() {
                            // SAFETY: row `g·G + r` is inside `rows`, whole groups
                            // of this chunk's own (the assert above) — see the
                            // SharedOut construction site.
                            unsafe { self.out.write((t0 + i) * n + g * G + r, val * self.scale) };
                        }
                    }
                    t0 += m;
                }
                if let Some(t_dot) = t_dot {
                    acc.add_dot(t_dot.elapsed().as_nanos() as u64);
                }
            }
            Ok(())
        })
    }
}

// Per-thread row-lane group of the union's row-lane passes
// ([`PairWork::compute_lanes`]), grown to the widest `k` seen.
thread_local! {
    static LANE_BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// Shape contract of a batch: equal-length lists; every `W_i` agrees on
/// `k`, `n`, type (one expert stack) and every input is `k` wide. `Ok(None)`
/// is the empty batch, not an error.
fn batch_shape(
    ws: &[&TensorInfo],
    xs: &[&Tensor2],
) -> Result<Option<(usize, usize, GgmlType)>, crate::ModelError> {
    if ws.len() != xs.len() {
        return Err(crate::ModelError::Shape {
            what: "matmul_q batch",
            want_ne0: ws.len(),
            want_ne1: ws.len(),
            got_ne0: xs.len(),
            got_ne1: xs.len(),
        });
    }
    let Some(w0) = ws.first() else {
        return Ok(None);
    };
    let k = w0.dims[0] as usize;
    let n = if w0.dims.len() > 1 {
        w0.dims[1] as usize
    } else {
        1
    };
    let ty = w0.ty;
    for (w, x) in ws.iter().zip(xs) {
        let wk = w.dims.first().copied().unwrap_or(0) as usize;
        let wn = if w.dims.len() > 1 {
            w.dims[1] as usize
        } else {
            1
        };
        if wk != k || wn != n || w.ty != ty {
            return Err(crate::ModelError::Shape {
                what: "matmul_q batch",
                want_ne0: k,
                want_ne1: n,
                got_ne0: wk,
                got_ne1: wn,
            });
        }
        if x.ne0 != k {
            return Err(crate::ModelError::Shape {
                what: "matmul_q input",
                want_ne0: k,
                want_ne1: x.ne1,
                got_ne0: x.ne0,
                got_ne1: x.ne1,
            });
        }
    }
    Ok(Some((k, n, ty)))
}

/// One distinct quantization job: an input block plus the single encoding
/// every pair that lands on this slot reads. The dedupe key at the
/// construction site is (input identity, fused, activation format); `k` is
/// pinned to the input's `ne0` by the per-pair shape check, so key equality
/// implies equal columns.
struct QuantSlot<'a> {
    /// The block whose columns are quantized — a ready input, or the par
    /// block the slot's SwiGLU source produces (see `swiglu`).
    x: SlotBlock<'a>,
    ty: GgmlType,
    k: usize,
    /// `qdot::col_bytes(ty, k)` on the fused path, `None` on the scalar one.
    cb: Option<usize>,
    /// The SwiGLU producer, when `x` is not a ready input: the claimer (or,
    /// unless `produced`, the pre-pass) writes the combine through its `par`
    /// (which aliases `x`) before quantizing `x`'s columns. `None` on ready
    /// inputs — nothing writes `x`.
    swiglu: Option<Combine<'a>>,
    /// The caller wrote the combine before the dispatch; the pre-pass only
    /// quantizes.
    produced: bool,
    /// The caller quantized `x` already: the slot has no column to quantize
    /// and no claim, and its rows read these bytes.
    pre: Option<&'a QuantizedCols>,
}

impl QuantSlot<'_> {
    /// Columns the pre-pass quantizes for this slot: none for bytes the
    /// caller quantized.
    fn todo_cols(&self) -> usize {
        if self.pre.is_some() { 0 } else { self.x.ne1() }
    }
}

/// A slot's block: a ready input, read through its view, or the par block
/// its combine writes. A par is named by its header alone: its cells are
/// written through the slot's producer (`QuantSlot::swiglu`) and read as
/// columns only once written — by the caller before the dispatch
/// (`QuantSlot::produced`), or by the producer that reads them back.
#[derive(Clone, Copy)]
enum SlotBlock<'a> {
    Input(Tensor2View<'a>),
    Par(&'a Tensor2),
}

impl<'a> SlotBlock<'a> {
    fn ne1(self) -> usize {
        match self {
            SlotBlock::Input(x) => x.ne1(),
            SlotBlock::Par(p) => p.ne1,
        }
    }

    /// The values the block holds, `k · ne1`.
    fn len(self) -> usize {
        match self {
            SlotBlock::Input(x) => x.data().len(),
            SlotBlock::Par(p) => p.data.len(),
        }
    }

    /// Column `t`: an input's, or a par's once it is written.
    fn col(self, t: usize) -> &'a [f32] {
        match self {
            SlotBlock::Input(x) => x.col(t),
            SlotBlock::Par(p) => p.col(t),
        }
    }

    /// Whether this is the ready input `x` — a par never is.
    fn is_input(self, x: Tensor2View<'_>) -> bool {
        matches!(self, SlotBlock::Input(v) if v.same_block(x))
    }
}

/// A combine slot's producer: the combine the slot's input stands for and the
/// write view of the par block the slot's `x` names.
#[derive(Clone, Copy)]
struct Combine<'a> {
    combine: InputCombine<'a>,
    par: ParWrite,
}

/// The column walker both dispatch shapes ride: quantize columns `cols` of the
/// concatenated slot space, one `quantize_into` call per column,
/// chunk-straddling slots handled segment-wise.
///
/// # Safety
///
/// `shared` are the write views of `slots`' buffers, and of each unproduced
/// combine's par block, live for the call; columns `cols` of the slot space
/// are this caller's alone — no other participant combines, quantizes or
/// reads them until the dispatch joins.
unsafe fn quant_range(
    slots: &Flex<QuantSlot<'_>>,
    col_starts: &Flex<usize>,
    shared: &Flex<SharedQuantCols>,
    cols: Range<usize>,
    lvl: u8,
    acc: &mut profile::CallAcc,
) {
    let n = slots.len();
    let mut c = cols.start;
    // The slot whose column range contains `c`: `col_starts` is sorted and
    // `c` only advances within a call, so a forward scan never rewinds and
    // skips zero-width slots instead of landing inside one. Progress holds —
    // `c < cols.end` sits strictly inside slot `d`'s range, so every pass
    // writes at least one column.
    let mut d = 0usize;
    while c < cols.end {
        while d + 1 < n && *col_starts.get(d + 1) <= c {
            d += 1;
        }
        let t0 = c - *col_starts.get(d);
        let t_end = t0 + (cols.end - c).min(slots.get(d).todo_cols() - t0);
        let t_q = if lvl >= 2 { Some(Instant::now()) } else { None };
        let s = slots.get(d);
        match s.swiglu {
            // A combine nobody produced yet: this column's combine, then its
            // quantization — the calls a claimant makes, one column at a time.
            Some(comb) if !s.produced => {
                for t in t0..t_end {
                    debug_assert!(
                        (t + 1) * s.k <= comb.par.1,
                        "column {t} inside the par block"
                    );
                    // SAFETY: `comb.par` holds the par block's `k · ne1` cells, lent for the
                    // call, and column `t` of it is this caller's alone (this fn's
                    // `# Safety`); nothing reads the block before the join.
                    let par =
                        unsafe { std::slice::from_raw_parts_mut(comb.par.0.add(t * s.k), s.k) };
                    comb.combine.col_into(t, par);
                    // SAFETY: column `t` of slot `d` is inside `cols`, this caller's alone (this fn's `# Safety`).
                    unsafe { shared.get(d).quantize_into(s.ty, s.k, par, t) };
                }
            }
            _ => {
                for t in t0..t_end {
                    // SAFETY: column `t` of slot `d` is inside `cols`, this caller's alone (this fn's `# Safety`).
                    unsafe { shared.get(d).quantize_into(s.ty, s.k, s.x.col(t), t) };
                }
            }
        }
        if let Some(t_q) = t_q {
            acc.add_quant_act(t_q.elapsed().as_nanos() as u64);
        }
        c = *col_starts.get(d) + t_end;
    }
}

/// Column count under which the caller-side pre-pass runs inline. A pool
/// dispatch has a fixed floor — the pool bench's empty-closure dispatch —
/// that a handful of columns cannot repay, and a pre-pass group carries one
/// column per slot. Either way the encoder runs once per column, so the
/// bytes are identical; only WHO calls it changes. The decode shape pays no
/// pre-pass at all while the deferral lever is on: the row dispatch's
/// participants claim the slots themselves ([`DeferredSlots`]), so the cap
/// bounds the pre-pass arms only.
const QUANT_INLINE_COLS: usize = 8;

/// Ceiling on the slots a deferred dispatch carries: the claim states sit
/// inline in the dispatch state, so a deferred dispatch never allocates. A
/// wider one-column group keeps the caller-side pre-pass; the step's decode
/// groups (one slot for the attention pair, one for gate/up, one `par` per
/// down pair) all sit far below it.
const MAX_DEFER_SLOTS: usize = 16;

/// The deferral tests' oracle arm: `2` runs the caller-side pre-pass, the
/// twin the deferred path is compared against; anything else defers. Same
/// bytes either way: only who quantizes changes.
static DEFER_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// The deferral tests' switch: `Some(false)` runs the caller-side pre-pass,
/// `Some(true)` and `None` the deferred path the engine runs.
#[doc(hidden)]
pub fn set_defer_quant(mode: Option<bool>) {
    DEFER_OVERRIDE.store(
        match mode {
            Some(true) => 1,
            Some(false) => 2,
            None => 0,
        },
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// Whether the row dispatch quantizes its activations itself: always, unless
/// a test picked the pre-pass ([`set_defer_quant`]).
pub(crate) fn defer_quant() -> bool {
    DEFER_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) != 2
}

/// Whether a union call of `cols` columns claims its quantizations inside its
/// two row dispatches: at most [`DEFER_MAX_COLS`] columns, with the deferral
/// on. The one owner of the rule, for [`UnionCall::run`] and a step served in
/// two groups.
pub(crate) fn defers(cols: usize) -> bool {
    cols <= DEFER_MAX_COLS && defer_quant()
}

/// [`lane_prefetch`]'s value: the registry's default until a binary's `main`
/// sets its parsed lever ([`set_lane_prefetch`]).
static LANE_PREFETCH: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(bloomery_levers::LANE_PREFETCH_DEFAULT);

/// `BLOOMERY_LANE_PREFETCH` as a binary's `main` parsed it
/// (`bloomery_levers::Levers::lane_prefetch`), set once before the first
/// union call; a binary that does not act on the lever keeps the registry's
/// default.
pub fn set_lane_prefetch(on: bool) {
    LANE_PREFETCH.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the union's row-lane passes prefetch each group's successor while
/// they pack it ([`PairWork::compute_lanes`]). Either way every value is
/// `dot_row`'s.
pub fn lane_prefetch() -> bool {
    LANE_PREFETCH.load(std::sync::atomic::Ordering::Relaxed)
}

/// The effective kernel choices a host-union calibration must identify. Read after the
/// binary sets its levers; the calibration's batched union uses flat participant lanes.
#[must_use]
pub fn host_kernels() -> runtime::costs::HostKernels {
    runtime::costs::HostKernels {
        q4k_avx512: qdot::q4k_avx512(),
        lane_prefetch: lane_prefetch(),
        steal: steal_enabled(),
        defer_quant: defer_quant(),
    }
}

/// A deferred slot's claim state.
const SLOT_TODO: u8 = 0;
const SLOT_CLAIMED: u8 = 1;
const SLOT_DONE: u8 = 2;

/// Publishes DONE when a claim's scope ends, on unwind too: a producer that
/// panics must not leave waiters spinning past the pool's barrier — the
/// panic unwinds every participant's chunk and the dispatcher rethrows it
/// once the join completes, discarding the outputs with it.
struct ClaimDone<'a>(&'a std::sync::atomic::AtomicU8);
impl Drop for ClaimDone<'_> {
    fn drop(&mut self) {
        self.0
            .store(SLOT_DONE, std::sync::atomic::Ordering::Release);
    }
}

/// The claim table of a deferred dispatch: the slot list, the shared write
/// views, and one state per slot. The decode shape carries one column per
/// slot ([`matmul_q_group_cols_into`] at most [`DEFER_MAX_COLS`]), so a
/// claim is one SwiGLU combine at most plus one encoder call per column,
/// and every wait is bounded by exactly that.
struct DeferredSlots<'a> {
    slots: &'a Flex<QuantSlot<'a>>,
    shared: &'a Flex<SharedQuantCols>,
    states: [std::sync::atomic::AtomicU8; MAX_DEFER_SLOTS],
    /// SwiGLU combine time, summed by the claimers (level >= 1) and recorded
    /// once on the caller after the join — the profiler's lock stays out of
    /// the workers.
    swiglu_ns: std::sync::atomic::AtomicU64,
    /// The longest claim pass of the dispatch, from its first claim to its
    /// end (level >= 1): the stage every row of a claimed slot waits behind.
    claim_ns: std::sync::atomic::AtomicU64,
}

impl<'a> DeferredSlots<'a> {
    fn new(slots: &'a Flex<QuantSlot<'a>>, shared: &'a Flex<SharedQuantCols>) -> Self {
        DeferredSlots {
            slots,
            shared,
            // Bytes the caller quantized start DONE: nothing claims or writes them.
            states: std::array::from_fn(|s| {
                let held = s < slots.len() && slots.get(s).pre.is_some();
                std::sync::atomic::AtomicU8::new(if held { SLOT_DONE } else { SLOT_TODO })
            }),
            swiglu_ns: std::sync::atomic::AtomicU64::new(0),
            claim_ns: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// A participant's first work in the dispatch: walk every slot and claim
    /// each still-todo one, producing and quantizing it. A claim is held
    /// only across the slot's own produce+quantize, which waits on
    /// nothing — so no participant can wait on a slot whose claim is
    /// stalled behind another wait, and the wait graph stays acyclic.
    fn claim_pass(&self, lvl: u8, acc: &mut profile::CallAcc) {
        let mut t_first: Option<Instant> = None;
        for s in 0..self.slots.len() {
            // Cheap look first: a finished or claimed slot costs a load.
            if self.states[s].load(std::sync::atomic::Ordering::Relaxed) != SLOT_TODO {
                continue;
            }
            if self.states[s]
                .compare_exchange(
                    SLOT_TODO,
                    SLOT_CLAIMED,
                    std::sync::atomic::Ordering::Acquire,
                    std::sync::atomic::Ordering::Relaxed,
                )
                .is_err()
            {
                continue;
            }
            if lvl >= 1 && t_first.is_none() {
                t_first = Some(Instant::now());
            }
            let _done = ClaimDone(&self.states[s]);
            // SAFETY: the compare-exchange above won slot `s`'s claim, and
            // `_done` releases it only after `produce` returns.
            unsafe { self.produce(s, lvl, acc) };
        }
        if let Some(t_first) = t_first {
            self.claim_ns.fetch_max(
                t_first.elapsed().as_nanos() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
        }
    }

    /// Produce and quantize claimed slot `s` — the exact calls the inline
    /// pre-pass and `ffn::swiglu` make today, whole columns, one encoder
    /// call per column; only WHICH thread runs them changes. Timers match
    /// those call sites: the combine at level 1, the encoder at level 2.
    ///
    /// # Safety
    ///
    /// The caller holds slot `s`'s claim: it won the slot's TODO → CLAIMED
    /// compare-exchange and has not stored DONE yet, so it is the only
    /// participant that writes the slot's par block and columns.
    unsafe fn produce(&self, s: usize, lvl: u8, acc: &mut profile::CallAcc) {
        let q = self.slots.get(s);
        let ne1 = q.x.ne1();
        if let Some(c) = q.swiglu {
            let t_s = if lvl >= 1 { Some(Instant::now()) } else { None };
            // SAFETY: `c.par` is this slot's par block, `c.par.1` cells, and
            // this claimer its only writer until DONE (this fn's `# Safety`);
            // the caller reads it only after the join.
            let par = unsafe { std::slice::from_raw_parts_mut(c.par.0, c.par.1) };
            c.combine.write_par(par);
            if let Some(t_s) = t_s {
                self.swiglu_ns.fetch_add(
                    t_s.elapsed().as_nanos() as u64,
                    std::sync::atomic::Ordering::Relaxed,
                );
            }
            let t_q = if lvl >= 2 { Some(Instant::now()) } else { None };
            for t in 0..ne1 {
                // SAFETY: every column of the slot is this claimer's
                // exclusively (this fn's `# Safety`); the par block was
                // written by this same thread just above.
                unsafe {
                    self.shared
                        .get(s)
                        .quantize_into(q.ty, q.k, &par[t * q.k..(t + 1) * q.k], t);
                }
            }
            if let Some(t_q) = t_q {
                acc.add_quant_act(t_q.elapsed().as_nanos() as u64);
            }
        } else {
            let t_q = if lvl >= 2 { Some(Instant::now()) } else { None };
            for t in 0..ne1 {
                // SAFETY: every column of the slot is this claimer's
                // exclusively (this fn's `# Safety`).
                unsafe { self.shared.get(s).quantize_into(q.ty, q.k, q.x.col(t), t) };
            }
            if let Some(t_q) = t_q {
                acc.add_quant_act(t_q.elapsed().as_nanos() as u64);
            }
        }
    }

    /// Block until slot `s` is quantized. Bounded: the claimer is a
    /// participant already inside this dispatch, and a slot is at most
    /// [`DEFER_MAX_COLS`] columns of production and quantization.
    fn wait_ready(&self, s: usize) {
        while self.states[s].load(std::sync::atomic::Ordering::Acquire) != SLOT_DONE {
            std::hint::spin_loop();
        }
    }

    /// The claimers' SwiGLU time, read on the caller after the join (the
    /// pool's completion protocol orders the adds before the return).
    fn total_swiglu_ns(&self) -> u64 {
        self.swiglu_ns.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The longest claim pass, read on the caller after the join.
    fn longest_claim_ns(&self) -> u64 {
        self.claim_ns.load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// The caller-side pre-pass: quantize every slot's activation columns before
/// any row runs — one pool dispatch over the concatenated column space
/// (inline for the small counts below), chunk-straddling slots handled
/// segment-wise. The decode shape does not come through here while the
/// pre-pass arm is off (see [`run_group`]); the tests' pre-pass arm and
/// multi-column inputs do (past [`DEFER_MAX_COLS`] for
/// [`matmul_q_group_cols_into`]).
///
/// Bit identity: each column is a pure function of its own input, and the
/// split partitions the output cells; splitting WITHIN a column would need
/// its own argument (block-local scales).
fn quantize_slots(
    slots: &Flex<QuantSlot<'_>>,
    shared: &Flex<SharedQuantCols>,
    lvl: u8,
    pacc: &mut profile::CallAcc,
) {
    let n = slots.len();
    let mut col_starts: Flex<usize> = Flex::new();
    let mut total_cols = 0usize;
    for s in 0..n {
        col_starts.push(total_cols);
        total_cols += slots.get(s).todo_cols();
    }
    // SAFETY (construction site, referenced by every write): the pointers
    // alias buffers owned for the whole call; each participant writes only
    // its own sub-range's columns — and, for a combine the pre-pass produces,
    // only those columns of the par block — the join publishes the writes,
    // and a boundary-straddling column is two segments, never quantized twice.
    // Only a profiled dispatch pays for the chunk collector; the quantizer
    // cannot fail, so an unprofiled one needs no error channel either.
    let collected = if lvl > 0 {
        Some(profile::ChunkSlots::<profile::CallAcc>::new())
    } else {
        None
    };
    // Inline only the decode shape — one column per slot. A multi-column input
    // (prefill) is real work and goes to the pool whatever the count.
    if total_cols > QUANT_INLINE_COLS || total_cols > n {
        threads::pool().for_each_chunk(total_cols, |cols| {
            let mut acc = profile::CallAcc::new();
            // SAFETY: the construction site above; the pool's chunks partition
            // `0..total_cols`, so `cols` is this participant's alone.
            unsafe { quant_range(slots, &col_starts, shared, cols, lvl, &mut acc) };
            if let Some(collected) = &collected {
                collected.push(acc);
            }
        });
    } else if total_cols > 0 {
        // The inline shape: the walker runs on the caller, no split —
        // deterministic, `tests/mt.rs` covers this branch too.
        let mut acc = profile::CallAcc::new();
        // SAFETY: the construction site above; no split, so every column is
        // the caller's.
        unsafe { quant_range(slots, &col_starts, shared, 0..total_cols, lvl, &mut acc) };
        if let Some(collected) = &collected {
            collected.push(acc);
        }
    }
    if let Some(collected) = collected {
        for acc in collected.into_vec() {
            pacc.add_acc(&acc);
        }
    }
}

/// Which slot each pair reads, and the columns of it (`None`: all, in order).
struct PairMap<'m, 'c> {
    slot_of: &'m Flex<usize>,
    cols_of: &'m Flex<Option<&'c [usize]>>,
}

/// How [`run_group`] quantizes a group's slots and cuts its rows into lanes.
#[derive(Clone, Copy)]
struct Arm {
    /// The caller's lever reading ([`defer_quant`], or the entry's own
    /// shape-constrained variant) with the widest slot the entry lets a claim
    /// take; `None` is the pre-pass.
    defer_cols: Option<usize>,
    /// Lanes cut by the tile kernel's cost, participant `t` on lane `t`
    /// ([`run_row_pool`]) — a wide group of [`Entry::Cols`].
    tile_lanes: bool,
    /// How the rows are laid over the participants.
    lanes: Lanes,
}

/// Quantize `slots` and run every pair's rows over one pool dispatch — the
/// engine all three entry shapes ride. The shape checks here are the single
/// owner of the deferral decision ([`Arm::defer_cols`]): the decode shape
/// (every slot one column — or, for [`matmul_q_group_cols_into`], at most
/// [`DEFER_MAX_COLS`]) with inline claim states skips the pre-pass, and the
/// row dispatch's participants claim the slots as their first work. A slot
/// of caller-quantized bytes ([`GroupInput::Quantized`]) is neither claimed
/// nor pre-quantized: its rows read those bytes. Returns,
/// at level >= 1, the SwiGLU nanoseconds the claims spent (worker-side, so
/// the caller's profiler wall can hand them to the `swiglu` site instead of
/// counting them twice) and the activation stage's share of the wall (the
/// pre-pass, or the longest claim pass).
#[allow(clippy::too_many_arguments)]
fn run_group(
    slots: &Flex<QuantSlot<'_>>,
    map: &PairMap<'_, '_>,
    bytes: &Flex<MatrixBytes<'_>>,
    meta: &Flex<PairMeta>,
    outs: &mut [Tensor2],
    lvl: u8,
    pacc: &mut profile::CallAcc,
    arm: Arm,
) -> Result<RunTimes, crate::ModelError> {
    let n_slots = slots.len();
    let mut quantized: Flex<QuantCols> = Flex::new();
    for s in 0..n_slots {
        let q = slots.get(s);
        quantized.push(match q.pre {
            Some(xq) => QuantCols::Held(xq.shared()),
            None => QuantCols::new(q.cb, q.x),
        });
    }
    let mut shared: Flex<SharedQuantCols> = Flex::new();
    for s in 0..n_slots {
        shared.push(quantized.get_mut(s).shared());
    }
    let deferred = arm
        .defer_cols
        .filter(|&w| {
            n_slots > 0
                && n_slots <= MAX_DEFER_SLOTS
                && (0..n_slots).all(|s| slots.get(s).x.ne1() <= w)
        })
        .map(|_| DeferredSlots::new(slots, &shared));
    let mut prepass_ns = 0u64;
    if deferred.is_none() {
        let t_q = if lvl > 0 { Some(Instant::now()) } else { None };
        quantize_slots(slots, &shared, lvl, pacc);
        if let Some(t_q) = t_q {
            prepass_ns = t_q.elapsed().as_nanos() as u64;
        }
    }
    let mut pairs: Flex<PairWork> = Flex::new();
    for (i, out) in outs.iter_mut().enumerate() {
        // SAFETY (construction site, referenced by every write): each pair's
        // output pointer aliases that pair's `out.data`, caller-owned for the
        // whole call. Each participant writes only cells `t * n + r` with
        // `r` inside its own sub-range of the row split, which partitions
        // the rows; the join publishes the writes; an early error discards
        // the outputs either way. The quantized-column pointers alias the
        // slot buffers, caller-owned for the whole call: on the pre-pass arm
        // the columns are complete before any row runs; on the deferred arm
        // a participant forms the slice only after the slot's state observes
        // DONE (the claim's release store), which orders the claimer's
        // writes before its read. A column-mapped pair reads only the
        // slot's columns its map names, each checked against the slot's
        // width at the entry.
        let s = *map.slot_of.get(i);
        pairs.push(PairWork::new(
            out,
            *bytes.get(i),
            (*shared.get(s), slots.get(s).x.ne1(), *map.cols_of.get(i)),
            *meta.get(i),
            s,
            deferred.as_ref(),
        ));
    }
    run_row_pool(
        &GroupRows::new(&pairs, deferred.as_ref()),
        lvl,
        pacc,
        arm.tile_lanes,
        arm.lanes,
    )?;
    quantized.release_all();
    Ok(match deferred {
        Some(d) => RunTimes {
            swiglu_ns: d.total_swiglu_ns(),
            stage_ns: d.longest_claim_ns(),
        },
        None => RunTimes {
            swiglu_ns: 0,
            stage_ns: prepass_ns,
        },
    })
}

/// What [`run_group`] hands back, level >= 1 only (zeros when off).
struct RunTimes {
    /// The claims' SwiGLU combines, summed over the claimers.
    swiglu_ns: u64,
    /// The activation stage's share of the wall: the pre-pass, or the
    /// longest claim pass.
    stage_ns: u64,
}

/// What one unit of a pair costs a lane — a row, or a row-lane pair's group
/// ([`RowLayout::grain`]): its weight bytes once per input column — a unit is
/// dotted against every column, and a prefill group mixes pairs of one column
/// with pairs of many.
fn row_cost(p: &PairWork<'_>) -> u64 {
    (p.row_bytes * p.layout.grain()) as u64 * p.ne1.max(1) as u64
}

/// Instructions per super-block of qdot's tile kernels, in half-instruction
/// units: the fixed unpack of one run of a weight row, and each column's
/// share (the block loop of `qdot::tile::<C>` in the disassembly, an inner
/// loop counted at its trips, C = 2 and 4, fitted as fixed + C · per column;
/// a type with a wide kernel, `qdot::has_wide`, the wide kernel's block loop
/// at runs of 16 and 32 columns, the runs it is priced at). A lone column's
/// `dot_row` costs about a run of one. `None`: no tile kernel.
/// `tools/ref/tile-units.sh` derives every row from the kernels and ends 1 on
/// a row the code has left behind.
fn tile_units(ty: GgmlType) -> Option<(u64, u64)> {
    match ty {
        GgmlType::Q2_K => Some((78, 94)),
        GgmlType::Q3_K => Some((192, 63)),
        GgmlType::Q4_K => Some((96, 97)),
        GgmlType::Q5_K => Some((156, 98)),
        GgmlType::Q6_K => Some((172, 118)),
        GgmlType::IQ4_XS => Some((124, 134)),
        // The grid types decode a super-block's eight sub-blocks in a loop, so their fixed part is large.
        GgmlType::IQ2_XS => Some((624, 102)),
        // IQ2_S has no hand kernel: its tile is the generic Q8_K tile (`qdot::generic::dot_q8k_tile_avx2`) over
        // the type's vector decode, the eight sub-blocks' grid, sign and scale decoded once a run and each column's
        // eight sub-blocks (a sign fold, `maddubs`, `madd`) against it.
        GgmlType::IQ2_S => Some((656, 109)),
        // The IQ2_XXS wide kernel (`qdot::dot_row_cols_wide`): the block's pack, the signed and
        // offset values and the scales of its eight sub-blocks, then each column's eight sub-blocks
        // against it in groups of eight, its sum in a register.
        GgmlType::IQ2_XXS => Some((600, 75)),
        GgmlType::IQ3_XXS => Some((692, 106)),
        GgmlType::IQ3_S => Some((780, 96)),
        // The IQ1_S wide tile packs a super-block's scaled grid values and its delta fold once
        // (`qdot::iq1s_pack`), then each column runs its `iq1s_block_step` onto its own sum; the
        // rows kernel that `qdot::dot_rows_cols` runs is that tile over a band of rows.
        GgmlType::IQ1_S => Some((314, 63)),
        // The IQ1_M tile packs a super-block's grid lookups, its delta signs and its scale vector once
        // (`qdot::iq1m_pack`), then each column runs its `iq1m_block_step` onto its own sum.
        GgmlType::IQ1_M => Some((330, 52)),
        // The Q1_0 tile (`qdot`'s `q1f0::dot_tile_avx2`): two blocks' set-bit bytes made once, then each
        // column's eight `maddubs` and its one closing fma.
        GgmlType::Q1_0 => Some((74, 65)),
        // Per 32-value block (`qdot::k_granularity`): a quarter of an x4 group's instructions.
        GgmlType::Q5_1 => Some((34, 17)),
        GgmlType::Q8_0 => Some((14, 16)),
        GgmlType::IQ4_NL => Some((22, 16)),
        GgmlType::MXFP4 => Some((16, 16)),
        // Derived from `qdot::mxfp8::dot_tile_avx2::<C>` disassembly at C = 2 (406 insns / 4 blks)
        // and C = 4 (578 insns / 4 blks), in half-instruction units per 32-value block.
        GgmlType::MXFP8 => Some((117, 43)),
        _ => None,
    }
}

/// What one unit of a pair costs a lane when its columns go through the tile
/// kernel in runs of up to [`qdot::TILE_COLS`] — [`qdot::WIDE_COLS`] for a type
/// with a wide kernel ([`qdot::has_wide`]) — as `compute_rows` walks them: per
/// super-block one fixed unpack per run plus each column's share. `None` for a
/// pair without a tile kernel on this machine.
fn tile_cost(p: &PairWork<'_>) -> Option<u64> {
    p.fused_cols
        .and_then(|_| unit_tile_cost(p.ty, p.layout, p.k, p.ne1))
}

/// [`tile_cost`] of one unit of `layout` — a row of `ty`, or a row-lane
/// group — over `k` values against `ne1` columns.
fn unit_tile_cost(ty: GgmlType, layout: RowLayout, k: usize, ne1: usize) -> Option<u64> {
    match layout {
        RowLayout::Rows => tile_cost_of(ty, k, ne1),
        RowLayout::R8 => r8_tile_cost(k, ne1),
        // The planes tiles (`qdot::dot_nvfp4_planes_rows_cols`, `qdot::dot_mxfp4_planes_rows_cols`) have no
        // `tile_units` row, so a planes pair is cut by `row_cost`.
        RowLayout::Planes => None,
    }
}

/// Instructions per group super-block of qdot's row-lane Q3_K tile, in
/// [`tile_units`]' half-instruction units: the fixed unpack of one 8-row
/// group per run of columns, and each column's share (the loop body of
/// `qdot::dot_q3k_r8_cols` in the disassembly at C = 1 and 8, fitted as
/// fixed + C · per column). Its unit is a group and [`tile_units`]' a row,
/// so one lane cut weighs both.
const R8_TILE_UNITS: (u64, u64) = (540, 506);

/// The cost of one row-lane Q3_K group over `k` values against `ne1` columns
/// in runs of up to [`qdot::TILE_COLS`], as `compute_groups` walks them;
/// `None` where qdot has no Q3_K tile kernel ([`qdot::has_tile`]; the row-lane
/// tile needs the same ISA), so its scalar mirror reads the group once a column.
fn r8_tile_cost(k: usize, ne1: usize) -> Option<u64> {
    if !qdot::has_tile(GgmlType::Q3_K) {
        return None;
    }
    let (fixed, per_col) = R8_TILE_UNITS;
    let m = ne1.max(1) as u64;
    let sb = (k / 256) as u64;
    Some(sb * (m.div_ceil(qdot::TILE_COLS as u64) * fixed + m * per_col))
}

/// Instructions per group super-block of qdot's row lanes, in
/// [`tile_units`]' half-instruction units: the pack of one 8-row group
/// (`pack_lanes`), once a group, and each column's share (`dot_lanes_cols`).
/// Q4_K and Q5_K are counted off the kernels' source: the pack's scales and
/// mins, transposes and code nibbles (Q5_K's high bits on top), and a
/// column's eight lanes of a min fma and two halves of four maddubs, a madd
/// and a scaled fma. Q6_K is counted off the release disassembly: the pack's
/// super-block loop (scales, transposes, six-bit codes), and a column's share
/// of the four-column kernel — eight lanes of two halves of four maddubs, two
/// madds, an add, the code-sum subtract and a scaled fma, and the column's
/// `dy` and code sums. Its unit is a group and [`tile_units`]' a row, so one
/// lane cut weighs both.
fn lane_units(ty: GgmlType) -> Option<(u64, u64)> {
    match ty {
        GgmlType::Q4_K => Some((1184, 612)),
        GgmlType::Q5_K => Some((1648, 612)),
        GgmlType::Q6_K => Some((1594, 868)),
        _ => None,
    }
}

/// The cost of one row-lane group of `ty` over `k` values against `ne1`
/// columns, as `PairWork::compute_lanes` walks it: the pack once, then every
/// column's share; `None` where qdot runs no row lanes for `ty`.
fn lane_tile_cost(ty: GgmlType, k: usize, ne1: usize) -> Option<u64> {
    if !qdot::has_lanes(ty) {
        return None;
    }
    let (fixed, per_col) = lane_units(ty)?;
    let sb = (k / 256) as u64;
    Some(sb * (fixed + ne1.max(1) as u64 * per_col))
}

/// [`tile_cost`] of a fused row of `ty` over `k` values against `ne1` columns.
/// A type with a wide kernel unpacks a row once a run of [`qdot::WIDE_COLS`]
/// and is priced at its tile's units ([`tile_units`]): its tile is the wide
/// kernel's one group, so the row's fixed part is the wide run's unpack and
/// its per-column part a column of a group.
fn tile_cost_of(ty: GgmlType, k: usize, ne1: usize) -> Option<u64> {
    let (fixed, per_col) = tile_units(ty)?;
    if !qdot::has_tile(ty) {
        return None;
    }
    let m = ne1.max(1) as u64;
    let sb = (k / qdot::k_granularity(ty)) as u64;
    let run = if qdot::has_wide(ty) {
        qdot::WIDE_COLS
    } else {
        qdot::TILE_COLS
    };
    Some(sb * (m.div_ceil(run as u64) * fixed + m * per_col))
}

/// One lane of a row dispatch: the next unclaimed unit ([`RowSet`]) and the
/// lane's end, on its own cache line so an owner's claims do not fight its
/// neighbours'.
#[repr(align(64))]
struct Lane {
    next: std::sync::atomic::AtomicUsize,
    end: usize,
    /// Units per claim. Per lane, not per dispatch: cost-cut lanes differ in
    /// unit count, and a lane of few expensive units claimed as one block
    /// leaves its tail nothing to share.
    block: usize,
}
const MAX_LANES: usize = 64;

impl Lane {
    /// The lane over the walk's positions `start..end`: its steal block a
    /// quarter of it ([`STEAL_BLOCKS`]), capped by the set's
    /// [`RowSet::block_cap`]; with stealing off the whole lane is one block.
    fn of(start: usize, end: usize, steal: bool, total_rows: usize, cap: Option<usize>) -> Lane {
        let block = if steal {
            let block = ((end - start) / STEAL_BLOCKS).max(1);
            cap.map_or(block, |cap| block.min(cap))
        } else {
            total_rows.max(1)
        };
        Lane {
            next: std::sync::atomic::AtomicUsize::new(start),
            end,
            block,
        }
    }

    /// The next block of the lane — its positions — for this caller alone, or
    /// `None` once the lane is done. A cheap look comes first: a finished lane
    /// costs a read, not a write.
    #[inline]
    fn claim(&self) -> Option<Range<usize>> {
        if self.next.load(std::sync::atomic::Ordering::Relaxed) >= self.end {
            return None;
        }
        let from = self
            .next
            .fetch_add(self.block, std::sync::atomic::Ordering::Relaxed);
        (from < self.end).then(|| from..self.end.min(from + self.block))
    }
}

/// `BLOOMERY_STEAL`: `1` (or unset) lets a participant take blocks off other
/// lanes once its own are done; `0` is the A/B lever, whole-lane blocks on
/// home lanes only. Any other value panics by name.
fn steal_enabled() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| parse_steal(lever_var("BLOOMERY_STEAL").as_deref()))
}

/// A lever's value, `None` when unset; one that is not UTF-8 panics by name.
fn lever_var(name: &str) -> Option<String> {
    match std::env::var(name) {
        Ok(v) => Some(v),
        Err(std::env::VarError::NotPresent) => None,
        Err(std::env::VarError::NotUnicode(v)) => panic!("{name}={v:?}: not UTF-8"),
    }
}

/// [`steal_enabled`]'s reading of the variable's value (`None`: unset).
fn parse_steal(v: Option<&str>) -> bool {
    match v.map(str::trim) {
        None | Some("1") => true,
        Some("0") => false,
        Some(other) => panic!("BLOOMERY_STEAL={other:?}: want 0 (home lanes only) or 1"),
    }
}

/// Blocks a lane is cut into: the barrier waits for at most one block per
/// participant once every block is claimed.
const STEAL_BLOCKS: usize = 4;

/// The most rows one steal block of a union pass takes: 18 groups of 8 rows,
/// so a block's cells in each output column are 144 · 4 = 576 bytes, nine
/// whole cache lines when the block starts on one — two blocks share a line
/// only at their ends — and the join waits for at most that many rows per
/// participant, where a lane cut by four is a quarter of a layer-wide lane.
const UNION_BLOCK_ROWS: usize = 144;

// A block's cells of one output column (f32) are whole 64-byte lines, so two
// blocks share a line only where one ends and the next begins.
const _: () = assert!((UNION_BLOCK_ROWS * 4).is_multiple_of(64));

// A row-lane pass's block is whole groups: 18 of them.
const _: () = assert!(UNION_BLOCK_ROWS.is_multiple_of(qdot::Q3K_R8_ROWS));

/// The units one row dispatch computes, as [`run_row_pool`] walks them: pairs
/// laid end to end in one space, a unit a matrix row or, for a row-lane pair,
/// a group of [`qdot::Q3K_R8_ROWS`] rows ([`RowLayout::grain`]) — the "rows"
/// of the walk. Each unit is a function of its pair and its index alone, so
/// who computes it and where the space is cut change no bit.
trait RowSet: Sync {
    /// The pairs.
    fn pairs(&self) -> usize;
    /// The first unit of pair `p`; `start(pairs())` is the unit count.
    fn start(&self, p: usize) -> usize;
    /// The pair whose units hold unit `r`, searched from pair `from` (at or
    /// before it) on.
    fn pair_at(&self, r: usize, from: usize) -> usize;
    /// The units of every pair when they are all the same count, so a unit's
    /// pair is a division; `None` when the pairs differ.
    fn uniform_units(&self) -> Option<usize>;
    /// Pair `p`'s per-unit lane cost: the tile's with `tile` ([`tile_cost`]),
    /// else its weight bytes once per input column ([`row_cost`]).
    fn cost(&self, p: usize, tile: bool) -> u64;
    /// Whether every pair has a tile cost, so the lanes may be cut by it.
    fn tile_costs(&self) -> bool;
    /// The most units a steal block takes; `None`, no cap.
    fn block_cap(&self) -> Option<usize>;
    /// A participant's first work, before any unit: the dispatch's claims.
    fn claim_pass(&self, lvl: u8, acc: &mut profile::CallAcc);
    /// Units `units` of pair `p`.
    ///
    /// # Safety
    ///
    /// `p < pairs()`, `units` lies inside pair `p`'s units (`units.end <=
    /// start(p + 1) - start(p)`), and no other participant computes any of
    /// those units until the dispatch joins; the dispatch reads their output
    /// cells only after the join.
    unsafe fn compute(
        &self,
        p: usize,
        units: Range<usize>,
        lvl: u8,
        acc: &mut profile::CallAcc,
    ) -> Result<(), crate::ModelError>;
}

/// The group engine's pairs as a [`RowSet`]: their unit starts, and the
/// claim table of a deferred dispatch.
struct GroupRows<'g, 'a> {
    pairs: &'g Flex<PairWork<'a>>,
    starts: Flex<usize>,
    /// The units of every pair, when they are all the same count.
    uniform: Option<usize>,
    deferred: Option<&'g DeferredSlots<'a>>,
}

impl<'g, 'a> GroupRows<'g, 'a> {
    fn new(pairs: &'g Flex<PairWork<'a>>, deferred: Option<&'g DeferredSlots<'a>>) -> Self {
        let mut starts: Flex<usize> = Flex::new();
        let mut total_units = 0usize;
        starts.push(0);
        let mut uniform = None;
        for p in 0..pairs.len() {
            let w = pairs.get(p);
            let units = w.n / w.layout.grain();
            uniform = match (p, uniform) {
                (0, _) => Some(units),
                (_, Some(first)) if first == units => Some(first),
                _ => None,
            };
            total_units += units;
            starts.push(total_units);
        }
        GroupRows {
            pairs,
            starts,
            uniform,
            deferred,
        }
    }
}

impl RowSet for GroupRows<'_, '_> {
    fn pairs(&self) -> usize {
        self.pairs.len()
    }

    fn start(&self, p: usize) -> usize {
        *self.starts.get(p)
    }

    fn pair_at(&self, r: usize, from: usize) -> usize {
        let mut p = from;
        while p + 1 < self.pairs.len() && r >= *self.starts.get(p + 1) {
            p += 1;
        }
        p
    }

    fn uniform_units(&self) -> Option<usize> {
        self.uniform
    }

    fn cost(&self, p: usize, tile: bool) -> u64 {
        let w = self.pairs.get(p);
        match tile.then(|| tile_cost(w)).flatten() {
            Some(c) => c,
            None => row_cost(w),
        }
    }

    fn tile_costs(&self) -> bool {
        (0..self.pairs.len()).all(|p| tile_cost(self.pairs.get(p)).is_some())
    }

    fn block_cap(&self) -> Option<usize> {
        None
    }

    fn claim_pass(&self, lvl: u8, acc: &mut profile::CallAcc) {
        if let Some(deferred) = self.deferred {
            deferred.claim_pass(lvl, acc);
        }
    }

    unsafe fn compute(
        &self,
        p: usize,
        units: Range<usize>,
        lvl: u8,
        acc: &mut profile::CallAcc,
    ) -> Result<(), crate::ModelError> {
        let w = self.pairs.get(p);
        let g = w.layout.grain();
        // SAFETY: the units are pair `p`'s (`n / grain` a pair) and this
        // participant's alone by this fn's `# Safety`; the columns and their
        // ordering are `run_group`'s construction site.
        unsafe { w.compute_rows(units.start * g..units.end * g, lvl, acc) }
    }
}

/// The unprofiled dispatch's error channel: no chunk collector, no
/// allocation — a clean chunk touches nothing, and the mutex only locks when
/// an error exists. The winning error is the one the profiled path's sorted
/// scan picks: the lowest `start` among the chunks that failed. A chunk's
/// `start` is the first row of its lane, and under [`Lanes::Ccd`] the first
/// row of the run that failed; with nothing stealing that is the lowest failing
/// row's, and a participant that steals may have a failing run below the one
/// its error names.
pub(crate) struct ErrGate {
    any: std::sync::atomic::AtomicBool,
    slot: std::sync::Mutex<Option<(usize, crate::ModelError)>>,
}

impl ErrGate {
    pub(crate) fn new() -> Self {
        ErrGate {
            any: std::sync::atomic::AtomicBool::new(false),
            slot: std::sync::Mutex::new(None),
        }
    }

    /// Offer the error of the chunk that starts at `start`; a lower start
    /// replaces a higher one. Compared under the lock, so the payload and the
    /// minimum cannot come from different chunks.
    pub(crate) fn offer(&self, start: usize, e: crate::ModelError) {
        let mut slot = self.slot.lock().expect("row error slot");
        if slot.as_ref().is_none_or(|(s, _)| start < *s) {
            *slot = Some((start, e));
        }
        self.any.store(true, std::sync::atomic::Ordering::Release);
    }

    pub(crate) fn take(&self) -> Option<crate::ModelError> {
        if !self.any.load(std::sync::atomic::Ordering::Acquire) {
            return None;
        }
        self.slot
            .lock()
            .expect("row error slot")
            .take()
            .map(|(_, e)| e)
    }
}

/// How a row dispatch lays its units over the pool's participants.
#[derive(Clone, Copy, Debug)]
pub enum Lanes {
    /// The units of every pair end to end in one space, cut into one lane a
    /// participant: any participant may meet any unit.
    Flat,
    /// The units visited CCD-major: each pair's units are cut over the CCDs
    /// ([`CcdMap::span`]) and a CCD's participants take its CCD's share of
    /// every pair, taking from the other CCDs' lanes only once their own are
    /// done. A participant's reads of a row are then on the CCD that a warm
    /// routine ([`warm_share`]) filled with it.
    Ccd(CcdMap),
}

/// Whether `BLOOMERY_HOST_LANES` is `ccd` ([`Lanes::host_tier`]'s reading): the
/// registry's default until a binary's `main` sets its parsed lever
/// ([`set_host_lanes`]).
static HOST_LANES_CCD: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(matches!(
        bloomery_levers::HOST_LANES_DEFAULT,
        bloomery_levers::HostLanes::Ccd
    ));

/// `BLOOMERY_HOST_LANES` as a binary's `main` parsed it
/// (`bloomery_levers::Levers::host_lanes`), set once before the first step
/// leg; a binary that does not act on the lever keeps the registry's default.
pub fn set_host_lanes(lanes: bloomery_levers::HostLanes) {
    HOST_LANES_CCD.store(
        matches!(lanes, bloomery_levers::HostLanes::Ccd),
        std::sync::atomic::Ordering::Relaxed,
    );
}

impl Lanes {
    /// The lanes the host tier's step legs run on: the pool's CCD map when
    /// `BLOOMERY_HOST_LANES` is `ccd` (the default) and the pool has one, flat
    /// otherwise — the lever says `flat`, or the pool's caller or a worker is
    /// unpinned.
    #[must_use]
    pub fn host_tier() -> Lanes {
        if HOST_LANES_CCD.load(std::sync::atomic::Ordering::Relaxed) {
            threads::pool().ccd_map().map_or(Lanes::Flat, Lanes::Ccd)
        } else {
            Lanes::Flat
        }
    }
}

/// The row dispatch and its gather: one pool job over the concatenated rows
/// of every pair (a chunk may straddle pair boundaries; the walker hands each
/// pair its own sub-range), then the sort, error scan and accumulator fold.
/// The split axis is the output row `r` and only that — each element still
/// accumulates its k products ascending, so the worker split cannot change a
/// bit (`tests/mt.rs`, `tests/ops.rs`); splitting k or the token axis is
/// forbidden.
///
/// Lanes are cut by cumulative COST (`row_cost`: weight bytes × input columns), not row count: a group's pairs
/// differ in per-row cost, so a row-count cut would stack the cheap pairs on
/// some lanes and the expensive ones on others. Lane `t` is the rows where
/// the running byte cost crosses `t/nlanes` of the total — deterministic,
/// row-granular; a uniform group degenerates to a row-count cut.
///
/// With `tile_lanes` (a wide group of the bench's union arms, every union
/// pass) and a tile
/// kernel for every pair, the cost is `tile_cost` — a fixed unpack per run of
/// columns plus each column — and participant `t` starts on lane `t`: the
/// pool splits the lane indices, not the rows, so every lane the cut balanced
/// has the participant it was cut for. Otherwise the row split names the
/// home lanes, as below. A lane's steal block is a quarter of it
/// ([`STEAL_BLOCKS`]), capped by the set's [`RowSet::block_cap`].
///
/// With [`Lanes::Ccd`] the same cost rules cut each CCD's region of the walk
/// into a lane for each of its participants ([`CcdCut`]); participant `t`
/// starts on its CCD's lane `rank(t)` and walks its CCD's other lanes before
/// any other CCD's.
///
/// A profiled dispatch pays the chunk collector (one `Vec` of pool-width
/// slots); an unprofiled one runs the error channel above and allocates
/// nothing unless a chunk fails. A set with claims runs them as the
/// participants' first work ([`RowSet::claim_pass`]); a claim's state gates
/// every read of what it writes ([`RowSet::compute`]).
fn run_row_pool<S: RowSet>(
    set: &S,
    lvl: u8,
    pacc: &mut profile::CallAcc,
    tile_lanes: bool,
    lanes: Lanes,
) -> Result<(), crate::ModelError> {
    run_row_pool_with(set, lvl, pacc, tile_lanes, lanes, steal_enabled())
}

/// [`run_row_pool`] with `BLOOMERY_STEAL`'s reading ([`steal_enabled`]) an
/// argument, so a gate can run both arms in one process.
fn run_row_pool_with<S: RowSet>(
    set: &S,
    lvl: u8,
    pacc: &mut profile::CallAcc,
    tile_lanes: bool,
    lanes: Lanes,
    steal: bool,
) -> Result<(), crate::ModelError> {
    let collected = if lvl > 0 {
        Some(profile::ChunkSlots::<RowChunk>::new())
    } else {
        None
    };
    let gate = ErrGate::new();
    let t_span = if lvl >= 1 { Some(Instant::now()) } else { None };
    match lanes {
        Lanes::Flat => dispatch_flat(set, lvl, tile_lanes, steal, collected.as_ref(), &gate),
        Lanes::Ccd(map) => dispatch_ccd(
            set,
            lvl,
            tile_lanes && set.tile_costs(),
            map,
            steal,
            collected.as_ref(),
            &gate,
        ),
    }

    let span_ns = t_span.map(|t| t.elapsed().as_nanos() as u64);
    if let Some(collected) = collected {
        // Arrival order is nondeterministic; sorting by `start` keeps the first
        // error the lowest failing row's, as a sequential `?` would return.
        let t_gather = if lvl >= 2 { Some(Instant::now()) } else { None };
        let mut chunks = collected.into_vec();
        chunks.sort_by_key(|c| c.start);
        if let Some(e) = chunks.iter_mut().find_map(|c| c.err.take()) {
            return Err(e);
        }
        for c in &chunks {
            pacc.add_acc(&c.acc);
        }
        if lvl >= 1 {
            for (i, c) in chunks.iter().enumerate() {
                profile::add_chunk_busy(c.who.unwrap_or(i), c.busy_ns);
            }
        }
        if let (Some(span_ns), Some(t_span)) = (span_ns, t_span) {
            pacc.add_span(span_ns, chunks.iter().map(|c| c.busy_ns).max().unwrap_or(0));
            let n = chunks.len().max(1) as u64;
            let mean_busy = chunks.iter().map(|c| c.busy_ns).sum::<u64>() / n;
            let late = chunks
                .iter()
                .filter_map(|c| c.began)
                .map(|b| b.saturating_duration_since(t_span).as_nanos() as u64)
                .sum::<u64>()
                / n;
            pacc.add_idle(span_ns.saturating_sub(mean_busy), late);
        }
        if let Some(t_gather) = t_gather {
            pacc.add_gather(t_gather.elapsed().as_nanos() as u64);
        }
    } else if let Some(e) = gate.take() {
        return Err(e);
    }
    Ok(())
}

/// A participant's last act in a dispatch: its chunk to the collector of a
/// profiled one, or its error to the gate of an unprofiled one — a clean
/// unprofiled chunk has nothing to report.
fn finish_chunk(
    mut chunk: RowChunk,
    t_busy: Option<Instant>,
    collected: Option<&profile::ChunkSlots<RowChunk>>,
    gate: &ErrGate,
) {
    if let Some(t_busy) = t_busy {
        chunk.busy_ns = t_busy.elapsed().as_nanos() as u64;
    }
    if let Some(collected) = collected {
        collected.push(chunk);
    } else if let Some(e) = chunk.err {
        gate.offer(chunk.start, e);
    }
}

/// One row dispatch over the pool. With `steal` every participant walks every
/// lane and takes its blocks from the lanes' counters, so the calling thread's
/// own walk ends with no block left to take: a claiming job
/// ([`threads::Pool::for_each_claiming`]), whose join waits for the
/// participants inside a block and not for one that never came. Without, a
/// lane is its owner's alone and the join waits for every participant.
fn for_each_participant(n: usize, steal: bool, f: impl Fn(Range<usize>) + Sync) {
    if steal {
        threads::pool().for_each_claiming(n, f);
    } else {
        threads::pool().for_each_chunk(n, f);
    }
}

/// The flat dispatch ([`Lanes::Flat`]).
fn dispatch_flat<S: RowSet>(
    set: &S,
    lvl: u8,
    tile_lanes: bool,
    steal: bool,
    collected: Option<&profile::ChunkSlots<RowChunk>>,
    gate: &ErrGate,
) {
    let npairs = set.pairs();
    let total_rows = set.start(npairs);
    // Lanes: the pool's own static split, one cursor each. A participant walks
    // its home lanes front to back in blocks, then takes blocks off the front of
    // whatever lanes are still unfinished. The slowest chunk of a dispatch runs
    // 20–40 % over the mean and which chunk that is changes every dispatch, so
    // the barrier waits on noise; the tail is the only part worth sharing, and
    // the owner still streams its rows contiguously. A row's value does not
    // depend on who computes it.
    let nlanes = threads::pool().threads();
    assert!(nlanes <= MAX_LANES, "row pool lanes: {nlanes} threads");
    // One cost model for the whole cut: the tile's for every pair, or bytes.
    let tile = tile_lanes && set.tile_costs();
    let rows_of = |p: usize| (set.start(p + 1) - set.start(p)) as u64;
    let mut lane_bounds = [0usize; MAX_LANES + 1];
    {
        let total_cost: u64 = (0..npairs).map(|p| rows_of(p) * set.cost(p, tile)).sum();
        // Closed form per pair — a pair's rows cost the same, so the first row
        // where `nlanes·cost` reaches `t·total_cost` is a division, not a walk
        // over the rows (a walk is O(rows) on the calling thread, per dispatch).
        let nl = nlanes as u64;
        let mut p = 0usize;
        let mut before = 0u64; // cost of every pair ahead of `p`
        for (t, bound) in lane_bounds.iter_mut().enumerate().take(nlanes).skip(1) {
            let target = t as u64 * total_cost;
            loop {
                if p >= npairs {
                    *bound = total_rows;
                    break;
                }
                let c = set.cost(p, tile);
                let n_p = rows_of(p);
                if c == 0 || (before + n_p * c) * nl < target {
                    before += n_p * c;
                    p += 1;
                    continue;
                }
                // Smallest j with (before + j·c)·nl >= target.
                let need = target.saturating_sub(before * nl);
                let j = need.div_ceil(c * nl).min(n_p);
                *bound = set.start(p) + j as usize;
                break;
            }
        }
        lane_bounds[nlanes] = total_rows;
    }
    // `BLOOMERY_STEAL=0` is the A/B lever: whole-lane blocks, home lanes only.
    let cap = set.block_cap();
    let lanes: [Lane; MAX_LANES] = std::array::from_fn(|t| {
        let (start, end) = if t < nlanes {
            (lane_bounds[t], lane_bounds[t + 1])
        } else {
            (0, 0)
        };
        Lane::of(start, end, steal, total_rows, cap)
    });
    // The tile cut hands participant `t` the index `t` (`nlanes` is the pool's
    // width, so each chunk is one index); the byte cut hands it rows.
    let items = if tile { nlanes } else { total_rows };
    for_each_participant(items, steal, |r| {
        let t_busy = if lvl >= 1 { Some(Instant::now()) } else { None };
        let mut chunk = RowChunk {
            // A tile participant's errors are ordered by its lane's first row.
            start: if tile { lane_bounds[r.start] } else { r.start },
            who: tile.then_some(r.start),
            busy_ns: 0,
            began: t_busy,
            acc: profile::CallAcc::new(),
            err: None,
        };
        // Claims come first, before any row and any wait — a claim never
        // waits on anything, so claim order cannot cycle.
        set.claim_pass(lvl, &mut chunk.acc);
        let (origin, span) = if tile {
            // Lane `t` is this participant's (the pool hands each participant
            // one index here); with stealing it walks on through the others.
            (r.start, if steal { nlanes } else { r.len() })
        } else {
            // Home lanes: the lane containing this chunk's start, plus every
            // lane that starts inside the chunk. Byte-cut boundaries need not
            // align with the pool's row-count chunks, and a start-match lookup
            // would leave an interior-starting lane ownerless when stealing is
            // off — the chunk that contains a lane's start owns it, so every
            // lane has exactly one. An empty chunk owns none, and with
            // stealing walks them all as every participant does: the calling
            // thread's chunk is empty when the rows are fewer than the
            // participants. The aligned (uniform) case reduces to one home
            // lane per chunk.
            let rows = r;
            let mut first = 0usize;
            while first + 1 < nlanes && lane_bounds[first + 1] <= rows.start {
                first += 1;
            }
            let mut last = first + 1;
            while last < nlanes && lane_bounds[last] < rows.end {
                last += 1;
            }
            if steal {
                (first, nlanes)
            } else if rows.is_empty() {
                (first, 0)
            } else {
                (first, last - first)
            }
        };
        'lanes: for off in 0..span {
            let lane = &lanes[(origin + off) % nlanes];
            while let Some(block) = lane.claim() {
                let to = block.end;
                let mut gr = block.start;
                let mut p = set.pair_at(gr, 0);
                while gr < to {
                    let sub_end = to.min(set.start(p + 1));
                    let r0 = gr - set.start(p);
                    if let Err(e) =
                        // SAFETY: `gr..sub_end` is inside pair `p` (`pair_at`); the
                        // lanes partition the units and each `fetch_add` hands its
                        // block to one participant; the join precedes every read.
                        unsafe {
                            set.compute(p, r0..r0 + (sub_end - gr), lvl, &mut chunk.acc)
                        }
                    {
                        chunk.err = Some(e);
                        break 'lanes;
                    }
                    gr = sub_end;
                    p = set.pair_at(gr, p);
                }
            }
        }
        finish_chunk(chunk, t_busy, collected, gate);
    });
}

/// Where participant `t` sits among a CCD-major dispatch's lanes, and the order
/// it visits them in.
#[derive(Clone, Copy, Debug)]
struct Seat {
    /// Its CCD's first lane, and how many lanes the CCD has.
    first: usize,
    width: usize,
    /// Its place among its CCD's lanes: its home lane is `first + rank`.
    rank: usize,
    /// Every lane of the dispatch.
    lanes: usize,
}

impl Seat {
    fn of(map: CcdMap, t: usize) -> Seat {
        let c = map.ccd_of(t);
        Seat {
            first: map.first_lane(c),
            width: map.width(c),
            rank: map.rank_of(t),
            lanes: map.threads(),
        }
    }

    /// The lane of the `off`-th visit, `off < lanes`: its CCD's lanes from the
    /// home lane on, then every other CCD's, the ones after its own in
    /// CCD-major order and wrapping, entered `rank` lanes in so the
    /// participants of a CCD begin their steals on different lanes and not all
    /// on one lane's cache line. Over `off in 0..lanes` every lane once, and
    /// the first visit (the only one with nothing stealing) is the home lane,
    /// one participant's each.
    fn visit(self, off: usize) -> usize {
        if off < self.width {
            self.first + (self.rank + off) % self.width
        } else {
            let others = self.lanes - self.width;
            (self.first + self.width + (off - self.width + self.rank) % others) % self.lanes
        }
    }
}

/// The CCD-major dispatch ([`Lanes::Ccd`]): participant `t` starts on its
/// CCD's lane `rank(t)` and, stealing, walks its CCD's other lanes and then
/// the other CCDs' ([`Seat::visit`]). The cut is [`CcdCut`]'s, one lane an
/// index of the pool as the tile cut hands them out.
fn dispatch_ccd<S: RowSet>(
    set: &S,
    lvl: u8,
    tile: bool,
    map: CcdMap,
    steal: bool,
    collected: Option<&profile::ChunkSlots<RowChunk>>,
    gate: &ErrGate,
) {
    let nlanes = threads::pool().threads();
    assert_eq!(
        map.threads(),
        nlanes,
        "a CCD map names the pool's participants"
    );
    assert!(nlanes <= MAX_LANES, "row pool lanes: {nlanes} threads");
    let total_rows = set.start(set.pairs());
    let cut = CcdCut::of(set, map, tile);
    let cap = set.block_cap();
    let lanes: [Lane; MAX_LANES] = std::array::from_fn(|l| {
        let (start, end) = if l < nlanes {
            (cut.bounds[l], cut.bounds[l + 1])
        } else {
            (0, 0)
        };
        Lane::of(start, end, steal, total_rows, cap)
    });
    for_each_participant(nlanes, steal, |r| {
        let t_busy = if lvl >= 1 { Some(Instant::now()) } else { None };
        let t = r.start;
        let seat = Seat::of(map, t);
        let mut chunk = RowChunk {
            // Errors are ordered by the first row of the participant's lane,
            // then by the first row of the run that failed.
            start: cut.first_unit(set, seat.first + seat.rank, total_rows + t),
            who: Some(t),
            busy_ns: 0,
            began: t_busy,
            acc: profile::CallAcc::new(),
            err: None,
        };
        // Claims come first, before any row and any wait.
        set.claim_pass(lvl, &mut chunk.acc);
        let visits = if steal { nlanes } else { 1 };
        'lanes: for off in 0..visits {
            let id = seat.visit(off);
            let lane = &lanes[id];
            let lane_ccd = usize::from(cut.lane_ccd[id]);
            while let Some(block) = lane.claim() {
                let mut failed_at = chunk.start;
                let done = cut.for_each_run(set, lane_ccd, block, |p, units| {
                    let at = set.start(p) + units.start;
                    // SAFETY: the runs of `block` are units of the lane's CCD
                    // region, which the lane's claim handed to this
                    // participant alone; the walk maps its positions one to one
                    // onto the units of every pair, and `p < set.pairs()`; the
                    // join precedes every read.
                    unsafe { set.compute(p, units, lvl, &mut chunk.acc) }
                        .inspect_err(|_| failed_at = at)
                });
                if let Err(e) = done {
                    (chunk.start, chunk.err) = (failed_at, Some(e));
                    break 'lanes;
                }
            }
        }
        finish_chunk(chunk, t_busy, collected, gate);
    });
}

/// Each active CCD's span length of a pair of `n` units, found again only
/// when `n` differs from the last pair's — a group's pairs mostly share it.
struct PairSpans {
    map: CcdMap,
    n: usize,
    lens: [usize; MAX_LANES],
}

impl PairSpans {
    fn new(map: CcdMap) -> PairSpans {
        PairSpans {
            map,
            n: usize::MAX,
            lens: [0; MAX_LANES],
        }
    }

    fn of(&mut self, n: usize) -> &[usize; MAX_LANES] {
        if n != self.n {
            for c in 0..self.map.active() {
                self.lens[c] = self.map.span(n, c).len();
            }
            self.n = n;
        }
        &self.lens
    }
}

/// The geometry of a CCD-major dispatch ([`Lanes::Ccd`]): the order its units
/// are walked in and where each lane's share begins and ends. Pure — the pool
/// is never asked, so a test cuts a set by any map.
///
/// The walk is CCD 0's region, then CCD 1's, and so on; CCD `c`'s region holds
/// the units of each pair's span of CCD `c` ([`CcdMap::span`]) pair by pair.
/// A region is cut into one lane for each participant of its CCD by
/// cumulative cost, as the flat dispatch cuts its lanes, and the lanes are
/// numbered CCD-major: CCD `c`'s are `firsts[c]..firsts[c + 1]`. Every unit of
/// every pair is one position of the walk, so the lanes partition the units.
struct CcdCut {
    map: CcdMap,
    /// Lane `l` is the walk's positions `bounds[l]..bounds[l + 1]`.
    bounds: [usize; MAX_LANES + 1],
    /// `map.first_lane(c)` for every CCD up to and past the active ones.
    firsts: [usize; MAX_LANES + 1],
    /// Each lane's CCD.
    lane_ccd: [u8; MAX_LANES],
}

impl CcdCut {
    /// The cut of `set` over `map`, lanes weighed by the tile's cost when
    /// `tile`, else by bytes ([`RowSet::cost`]).
    fn of<S: RowSet>(set: &S, map: CcdMap, tile: bool) -> CcdCut {
        let (active, npairs) = (map.active(), set.pairs());
        assert!(
            map.threads() <= MAX_LANES,
            "row pool lanes: {} threads",
            map.threads()
        );
        let mut firsts = [map.threads(); MAX_LANES + 1];
        let mut lane_ccd = [0u8; MAX_LANES];
        for c in 0..active {
            firsts[c] = map.first_lane(c);
            firsts[c + 1] = map.first_lane(c + 1);
            let id = u8::try_from(c).expect("a CCD below the lane count fits a byte");
            lane_ccd[firsts[c]..firsts[c + 1]].fill(id);
        }
        let rows = |p: usize| set.start(p + 1) - set.start(p);
        let mut spans = PairSpans::new(map);
        let (mut cost_of, mut units_of) = ([0u64; MAX_LANES], [0usize; MAX_LANES]);
        for p in 0..npairs {
            let lens = spans.of(rows(p));
            let cost = set.cost(p, tile);
            for c in 0..active {
                cost_of[c] += lens[c] as u64 * cost;
                units_of[c] += lens[c];
            }
        }
        let mut bounds = [0usize; MAX_LANES + 1];
        let mut region = [0usize; MAX_LANES];
        let mut at = 0usize;
        for c in 0..active {
            (region[c], bounds[firsts[c]]) = (at, at);
            at += units_of[c];
        }
        bounds[map.threads()] = at;
        // The cost rule per region: lane `k` of CCD `c` starts at the first
        // position where `width · cost so far` reaches `k · region cost`.
        let (mut before, mut walked, mut k) =
            ([0u64; MAX_LANES], [0usize; MAX_LANES], [1usize; MAX_LANES]);
        let mut spans = PairSpans::new(map);
        for p in 0..npairs {
            let lens = spans.of(rows(p));
            let cost = set.cost(p, tile);
            for c in 0..active {
                let (width, len) = ((firsts[c + 1] - firsts[c]) as u64, lens[c] as u64);
                while cost > 0
                    && (k[c] as u64) < width
                    && (before[c] + len * cost) * width >= k[c] as u64 * cost_of[c]
                {
                    let target = k[c] as u64 * cost_of[c];
                    let j = target
                        .saturating_sub(before[c] * width)
                        .div_ceil(cost * width)
                        .min(len);
                    bounds[firsts[c] + k[c]] = region[c] + walked[c] + j as usize;
                    k[c] += 1;
                }
                before[c] += len * cost;
                walked[c] += lens[c];
            }
        }
        // A boundary no pair's cost crossed — a region that costs nothing —
        // is the region's end.
        for c in 0..active {
            while firsts[c] + k[c] < firsts[c + 1] {
                bounds[firsts[c] + k[c]] = region[c] + units_of[c];
                k[c] += 1;
            }
        }
        CcdCut {
            map,
            bounds,
            firsts,
            lane_ccd,
        }
    }

    /// The first unit, in `set`'s flat order, that lane `lane` holds; `none`
    /// for an empty lane.
    fn first_unit<S: RowSet>(&self, set: &S, lane: usize, none: usize) -> usize {
        let at = self.bounds[lane];
        if at >= self.bounds[lane + 1] {
            return none;
        }
        let (p, u) = self.locate(set, usize::from(self.lane_ccd[lane]), at);
        set.start(p) + u
    }

    /// The pair and the unit of it that the walk's position `pos` is, `pos`
    /// being in CCD `c`'s region.
    fn locate<S: RowSet>(&self, set: &S, c: usize, pos: usize) -> (usize, usize) {
        let mut left = pos - self.bounds[self.firsts[c]];
        if let Some(units) = set.uniform_units() {
            let span = self.map.span(units, c);
            return (left / span.len(), span.start + left % span.len());
        }
        for p in 0..set.pairs() {
            let span = self.map.span(set.start(p + 1) - set.start(p), c);
            if left < span.len() {
                return (p, span.start + left);
            }
            left -= span.len();
        }
        unreachable!("a position of CCD {c}'s region is a unit of one of its pairs")
    }

    /// The walk's positions `block`, which lie in CCD `c`'s region, as the
    /// runs of one pair's units they are, in order — `run(pair, units)` each,
    /// never an empty one, none for an empty block — ending at the first error.
    fn for_each_run<S: RowSet, E>(
        &self,
        set: &S,
        c: usize,
        block: Range<usize>,
        mut run: impl FnMut(usize, Range<usize>) -> Result<(), E>,
    ) -> Result<(), E> {
        if block.is_empty() {
            return Ok(());
        }
        let (mut p, mut u) = self.locate(set, c, block.start);
        let mut left = block.len();
        while left > 0 {
            let span = self.map.span(set.start(p + 1) - set.start(p), c);
            let take = left.min(span.end - u);
            if take > 0 {
                run(p, u..u + take)?;
            }
            left -= take;
            p += 1;
            if left > 0 {
                u = self.map.span(set.start(p + 1) - set.start(p), c).start;
            }
        }
        Ok(())
    }
}

// Per-thread combine scratch of the union's passes: a slot's `silu(gate) · up`
// is formed here, then quantized into the slot.
thread_local! {
    static PAR_BUF: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    // The tap pass's per-worker rows: a slot's combine, then the running sums of its expert's squares.
    static TAP_BUF: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// Columns up to which a union call sums on the caller: the decode and verify
/// shapes, whose sums are shorter than a pool dispatch pays back. A wider
/// call splits its sums by column across the pool.
const UNION_INLINE_COLS: usize = 8;

// One width flips the call's form: a call that claims its quantizations
// inside its two row passes also sums on the caller, and a wider one runs all
// five passes over the pool.
const _: () = assert!(UNION_INLINE_COLS == DEFER_MAX_COLS);

/// The most bytes one activation column of `k` values takes in an encoding a
/// fused kernel reads at `k` — q8_K, or q8_2_x4 with its q8_2 tail — and 0
/// when none does: what a union scratch holds per column before it knows its
/// stacks' types. Q2_0's q8_0 column, 34 bytes per 32 values, is never the
/// larger one: q8_2_x4 takes 36 at every `k` Q2_0 takes.
pub(crate) fn col_bytes_max(k: usize) -> usize {
    let q8k = if k.is_multiple_of(256) {
        qdot::col_bytes(GgmlType::Q3_K, k)
    } else {
        0
    };
    let q82 = if k.is_multiple_of(32) {
        qdot::col_bytes(GgmlType::Q5_0, k)
    } else {
        0
    };
    q8k.max(q82)
}

/// A union call's plan as its passes read it (`moe` builds it): the distinct
/// experts in ascending id, and expert `d`'s columns `cols[off[d]..off[d + 1]]`,
/// ascending, at least one. The same range names expert `d`'s slots in every
/// slab a pass writes — its gate and up outputs, its combines, its downs.
#[derive(Clone, Copy)]
pub(crate) struct UnionPlanView<'p> {
    pub(crate) ids: &'p [u32],
    pub(crate) off: &'p [usize],
    pub(crate) cols: &'p [usize],
}

impl<'p> UnionPlanView<'p> {
    /// Distinct experts.
    fn n(self) -> usize {
        self.ids.len()
    }

    /// Slots: the listed (expert, column) pairs.
    fn slots(self) -> usize {
        self.off[self.ids.len()]
    }

    /// Expert `d`'s columns.
    fn cols(self, d: usize) -> &'p [usize] {
        &self.cols[self.off[d]..self.off[d + 1]]
    }

    /// The expert whose slots hold slot `q`, searched from expert `d` (at or
    /// before it) on.
    fn expert_at(self, q: usize, mut d: usize) -> usize {
        while self.off[d + 1] <= q {
            d += 1;
        }
        d
    }

    /// Column `j`'s weighted sum into `o`, from zero in the order of its list
    /// `list` — the one-column call's order — over the downs in `store`, slot
    /// `q`'s at `store[q·w..(q + 1)·w]`, `w` the width of `o`; with `post`,
    /// each down normed before its weight ([`PostNorm::add_normed`]). Expert
    /// `d`'s slots are the ones from `slot[d]` on: `off` for a call that ran
    /// whole, the batch order's for one served in batches.
    fn sum_col(
        self,
        slot: &[usize],
        store: &[f32],
        list: &[(u32, f32)],
        post: Option<&PostNorm>,
        j: usize,
        o: &mut [f32],
    ) {
        let w_col = o.len();
        if list.is_empty() {
            o.fill(0.0);
            return;
        }
        // Resolve the listed experts' rows once, then write `o` in 64-float
        // strips (with or without `PostNorm`): preserves exact left-to-right
        // float addition order while cutting `o` memory traffic to 1 write pass.
        const STACK_EXPERTS: usize = 16;
        const STRIP: usize = 64;
        let resolve = |e: u32, w: f32| -> (u32, f32, &[f32]) {
            let d = self
                .ids
                .binary_search(&e)
                .expect("every listed expert is in the union");
            let t = self
                .cols(d)
                .binary_search(&j)
                .expect("a listing column is in its expert's columns");
            let q = slot[d] + t;
            (e, w, &store[q * w_col..(q + 1) * w_col])
        };
        let mut stack_rows: [(u32, f32, &[f32]); STACK_EXPERTS] = [(0, 0.0, &[]); STACK_EXPERTS];
        let mut heap_rows = Vec::new();
        let rows: &[(u32, f32, &[f32])] = if list.len() <= STACK_EXPERTS {
            for (dst, &(e, w)) in stack_rows.iter_mut().zip(list) {
                *dst = resolve(e, w);
            }
            &stack_rows[..list.len()]
        } else {
            heap_rows.reserve(list.len());
            for &(e, w) in list {
                heap_rows.push(resolve(e, w));
            }
            &heap_rows
        };
        if let Some(post) = post {
            post.write_normed_rows(o, rows);
            return;
        }
        let mut at = 0usize;
        while at < w_col {
            let len = (w_col - at).min(STRIP);
            let mut acc = [0.0f32; STRIP];
            for &(_, w, row) in rows {
                for (a, &dv) in acc[..len].iter_mut().zip(&row[at..at + len]) {
                    *a += w * dv;
                }
            }
            o[at..at + len].copy_from_slice(&acc[..len]);
            at += len;
        }
    }
}

/// Whether the host tier runs a routed stack of type `ty` whose rows contract
/// `k` values, by the rule the plan's split asks too
/// ([`crate::placement::kernels::host_stack`]). Otherwise
/// [`crate::ModelError::HostStack`], naming
/// `what`, the stack `tensor`, its type and `k`, which every expert of the
/// stack shares. The one check [`UnionStack::of`] makes of a stack, and the
/// one a load that hands a layer to the host tier asks before it uploads. A
/// Q4_K stack first fixes qdot's Q4_K body here ([`qdot::q4k_avx512`]), so a
/// `BLOOMERY_QDOT_AVX512` value it refuses stops the load by name on any CPU.
pub fn host_stack_runs(
    what: &'static str,
    tensor: &str,
    ty: GgmlType,
    k: usize,
) -> Result<(), crate::ModelError> {
    if ty == GgmlType::Q4_K {
        let _ = qdot::q4k_avx512();
    }
    crate::placement::kernels::host_stack(ty, k).map_err(|why| crate::ModelError::HostStack {
        what,
        tensor: tensor.to_owned(),
        ty,
        k,
        why,
    })
}

/// The form of a layer's routed experts — which stacks the layer holds and
/// the combine between them. An activation fact the architecture decides,
/// not a model: the host union serves either form of any layer's stacks, so
/// it lives here, beside the combines that read it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ExpertForm {
    /// Gated SwiGLU: `[gate, up, down]`, the combine `silu(gate·x) ⊙ (up·x)`
    /// — `clamp(up, ±limit) · min(silu(gate), limit)` with a limit above
    /// 1e-6; at or below it the plain combine ([`qdot::swiglu_clamp`]'s
    /// contract).
    Gated { limit: f32 },
    /// Gated gate-first SwiGLU: `[gate, up, down]`, the combine
    /// `silu(min(gate·x, limit)) · clamp(up·x, ±limit)` — ggml's
    /// `ggml_swiglu_clamp`, the gate clamped from above before the
    /// activation ([`qdot::swiglu_gclamp`]'s contract; a limit at or below
    /// 1e-6 clamps nothing). The layer holds the same stacks as
    /// [`ExpertForm::Gated`].
    GatedGateFirst { limit: f32 },
    /// Gated SwiGLU-OAI: `[gate, up, down]`, the combine `x = min(gate,
    /// limit); y = clamp(up, -limit, limit); x / (1 + exp(-alpha x)) * (y + 1)`
    /// ([`qdot::swiglu_oai`]'s contract, `limit` finite and not negative). The
    /// layer holds the same stacks as [`ExpertForm::Gated`].
    GatedOai { alpha: f32, limit: f32 },
    /// Gated SiTU: `[gate, up, down]`, the combine `beta · tanh(gate / beta) · σ(gate) ·
    /// linear_beta · tanh(up / linear_beta)` ([`situ_into`]'s contract, `beta` and `linear_beta`
    /// finite and positive). The layer holds the same stacks as [`ExpertForm::Gated`].
    Situ { beta: f32, linear_beta: f32 },
    /// Ungated relu²: `[up, down]`, the combine `relu(up·x)²`
    /// ([`relu2_into`]). A layer of this form holds no gate stack, and the
    /// union reads its up where the gated form reads the gate and the up.
    Relu2,
    /// Ungated tanh-clamped relu²: `[up, down]`, the combine `relu(scale·tanh(up·x/scale))²`
    /// ([`relu2_clamp_into`], `scale` finite and above 0): Mistral 5's routed experts. Its
    /// stacks and passes are [`ExpertForm::Relu2`]'s; only the combine differs.
    Relu2Clamp { scale: f32 },
}

/// How an activated routed expert enters its down projection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ExpertInput {
    /// Quantize the activation unchanged.
    #[default]
    Direct,
    /// Rescale each expert/token activation for F16 activation-block sums,
    /// then restore the down output before applying its router weight.
    AmaxF16,
}

impl ExpertInput {
    /// Divide one activated expert/token column by the oracle's scale.
    /// The returned factor restores its down output.
    pub(crate) fn protect(self, h: &mut [f32]) -> f32 {
        match self {
            ExpertInput::Direct => 1.0,
            ExpertInput::AmaxF16 => {
                let mut amax = 0.0f32;
                let mut non_finite = false;
                for &v in h.iter() {
                    non_finite |= !v.is_finite();
                    amax = amax.max(v.abs());
                }
                if non_finite {
                    let bad = h
                        .iter()
                        .copied()
                        .find(|v| !v.is_finite())
                        .expect("non_finite flag implies at least one non-finite element");
                    panic!("expert input: non-finite activation {bad}");
                }
                let exponent = ((amax / 1024.0).ln() * std::f32::consts::LOG2_E)
                    .ceil()
                    .clamp(0.0, 127.0);
                let scale = (exponent * std::f32::consts::LN_2).exp();
                if scale != 1.0 {
                    for v in h {
                        *v /= scale;
                    }
                }
                scale
            }
        }
    }
}

impl ExpertForm {
    pub(crate) fn combine_into(self, gate: &[f32], up: &[f32], out: &mut [f32]) {
        match self {
            ExpertForm::Gated { limit } => swiglu_into(gate, up, Some(limit), out),
            ExpertForm::GatedGateFirst { limit } => swiglu_gclamp_into(gate, up, limit, out),
            ExpertForm::GatedOai { alpha, limit } => swiglu_oai_into(gate, up, alpha, limit, out),
            ExpertForm::Situ { beta, linear_beta } => situ_into(gate, up, beta, linear_beta, out),
            ExpertForm::Relu2 => relu2_into(up, out),
            ExpertForm::Relu2Clamp { scale } => relu2_clamp_into(up, scale, out),
        }
    }
}

/// A layer's norm of each routed expert's down row before the row's router
/// weight applies, at `eps`, in one of the two orders an architecture states
/// (`models::PostExpNorm`):
/// - the layer's one gain ([`PostNorm::new`]): the row scaled by the gain,
///   then divided by the root of its mean square plus `eps` (the card's
///   `gain_rms_norm`; muse-spark's `ffn_post_exp_norm`);
/// - a gain row an expert ([`PostNorm::per_expert`]): the row divided by the
///   root of its own mean square plus `eps`, then scaled by its expert's row
///   (Ergo's `ffn_post_exp_norm`, `[embd, n_expert]`: llama.cpp's
///   `build_moe_ffn` runs `ggml_rms_norm`, then `ggml_mul` by the rows
///   `ggml_get_rows` picks by expert id).
///
/// Either way the leg's sum cannot add the weighted rows first, so it takes
/// each row through the norm as it adds it ([`PostNorm::add_normed`]). An
/// activation fact the architecture decides, beside the sums that read it.
pub struct PostNorm {
    /// One row of `width` values, or (per expert) `n_expert` rows back to
    /// back, expert `e`'s at `e · width`.
    gain: Box<[f32]>,
    width: usize,
    order: PostOrder,
    eps: f32,
}

/// Which of [`PostNorm`]'s two orders a norm runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PostOrder {
    /// The layer's one gain, then the norm over the products.
    Scaled,
    /// The norm over the row, then its expert's own gain row, one of
    /// `n_expert`.
    PerExpert { n_expert: usize },
}

impl PostNorm {
    /// The layer-gain norm of rows as wide as `gain` at `eps`; `None` for an
    /// epsilon that is not finite and positive.
    #[must_use]
    pub fn new(gain: Vec<f32>, eps: f32) -> Option<PostNorm> {
        (eps.is_finite() && eps > 0.0).then(|| PostNorm {
            width: gain.len(),
            gain: gain.into_boxed_slice(),
            order: PostOrder::Scaled,
            eps,
        })
    }

    /// The per-expert norm over `gains`: `n_expert` rows of
    /// `gains.len() / n_expert` values back to back, expert `e`'s at
    /// `e · width` — the data of a GGUF `[embd, n_expert]` f32 tensor as it
    /// lies — at `eps`. `None` for an epsilon that is not finite and
    /// positive, no experts, or gains that are not `n_expert` whole rows of at
    /// least one value.
    #[must_use]
    pub fn per_expert(gains: Vec<f32>, n_expert: usize, eps: f32) -> Option<PostNorm> {
        let whole = n_expert > 0 && !gains.is_empty() && gains.len().is_multiple_of(n_expert);
        (eps.is_finite() && eps > 0.0 && whole).then(|| PostNorm {
            width: gains.len() / n_expert,
            gain: gains.into_boxed_slice(),
            order: PostOrder::PerExpert { n_expert },
            eps,
        })
    }

    /// The width of the rows it norms.
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    /// The experts a per-expert norm holds a gain row for; `None` for a
    /// layer-gain norm, whose one row serves every expert.
    #[must_use]
    pub fn experts(&self) -> Option<usize> {
        match self.order {
            PostOrder::Scaled => None,
            PostOrder::PerExpert { n_expert } => Some(n_expert),
        }
    }

    /// The gain row expert `e`'s down row takes: the layer's one row, or the
    /// expert's own. An expert past a per-expert norm's rows panics by name:
    /// the layer refuses such an id before any sum
    /// ([`crate::moe::HostLayer::set_post_norm`] holds the norm to the
    /// layer's expert count).
    fn gain_of(&self, e: u32) -> &[f32] {
        match self.order {
            PostOrder::Scaled => &self.gain,
            PostOrder::PerExpert { n_expert } => {
                let e = e as usize;
                assert!(
                    e < n_expert,
                    "post-expert norm: expert {e} past the norm's {n_expert} gain rows"
                );
                &self.gain[e * self.width..(e + 1) * self.width]
            }
        }
    }

    /// The reciprocal root a row scales by: in the layer-gain order over the
    /// products `row ⊙ gain`, in the per-expert order over the row itself
    /// ([`rsqrt_mean_sq`]).
    fn scale(&self, row: &[f32], gain: &[f32]) -> f32 {
        match self.order {
            PostOrder::Scaled => rsqrt_mean_sq(row, Some(gain), self.eps),
            PostOrder::PerExpert { .. } => rsqrt_mean_sq(row, None, self.eps),
        }
    }

    /// `row` normed in place as expert `e`'s down row: each value
    /// `(row · gain) · scale` in the layer-gain order, `(row · scale) · gain`
    /// in the per-expert one (llama.cpp's `ggml_rms_norm` then `ggml_mul`),
    /// the scale [`PostNorm::scale`]'s.
    pub fn norm_expert(&self, e: u32, row: &mut [f32]) {
        let gain = self.gain_of(e);
        let scale = self.scale(row, gain);
        match self.order {
            PostOrder::Scaled => {
                for (r, &g) in row.iter_mut().zip(gain) {
                    *r = *r * g * scale;
                }
            }
            PostOrder::PerExpert { .. } => {
                for (r, &g) in row.iter_mut().zip(gain) {
                    *r = *r * scale * g;
                }
            }
        }
    }

    /// [`PostNorm::norm_expert`] of a layer-gain norm, whose rows read no
    /// expert. A per-expert norm panics by name: its rows need their expert.
    pub fn norm(&self, row: &mut [f32]) {
        assert!(
            self.order == PostOrder::Scaled,
            "post-expert norm: a per-expert norm norms a row as its expert's (PostNorm::norm_expert)"
        );
        self.norm_expert(0, row);
    }

    /// `o += w · norm(row)`, value by value, `row` expert `e`'s down row: the
    /// same products and scale as [`PostNorm::norm_expert`], so the sum is
    /// the one over the normed row, with `row` left as it is.
    pub fn add_normed(&self, o: &mut [f32], e: u32, w: f32, row: &[f32]) {
        let gain = self.gain_of(e);
        let scale = self.scale(row, gain);
        match self.order {
            PostOrder::Scaled => {
                for ((o, &r), &g) in o.iter_mut().zip(row).zip(gain) {
                    *o += w * (r * g * scale);
                }
            }
            PostOrder::PerExpert { .. } => {
                for ((o, &r), &g) in o.iter_mut().zip(row).zip(gain) {
                    *o += w * (r * scale * g);
                }
            }
        }
    }

    /// Fused [`PostNorm::add_normed`] across multiple `(expert, weight, row)`
    /// entries in 64-float strips, replacing `o` in a single write pass while
    /// preserving exact left-to-right float addition and `PostOrder` order.
    pub fn write_normed_rows(&self, o: &mut [f32], entries: &[(u32, f32, &[f32])]) {
        self.fold_normed_rows(o, true, entries);
    }

    /// Fused [`PostNorm::add_normed`] across multiple `(expert, weight, row)`
    /// entries in 64-float strips, accumulating into `o` in a single RMW pass
    /// while preserving exact left-to-right float addition and `PostOrder` order.
    pub fn add_normed_rows(&self, o: &mut [f32], entries: &[(u32, f32, &[f32])]) {
        self.fold_normed_rows(o, false, entries);
    }

    fn fold_normed_rows(&self, o: &mut [f32], clear: bool, entries: &[(u32, f32, &[f32])]) {
        if entries.is_empty() {
            if clear {
                o.fill(0.0);
            }
            return;
        }
        const STACK_EXPERTS: usize = 16;
        const STRIP: usize = 64;
        let mut stack_prep: [(&[f32], &[f32], f32, f32); STACK_EXPERTS] =
            [(&[], &[], 0.0, 0.0); STACK_EXPERTS];
        let mut heap_prep = Vec::new();
        let prep: &[(&[f32], &[f32], f32, f32)] = if entries.len() <= STACK_EXPERTS {
            for (dst, &(e, w, row)) in stack_prep.iter_mut().zip(entries) {
                let gain = self.gain_of(e);
                let scale = self.scale(row, gain);
                *dst = (row, gain, scale, w);
            }
            &stack_prep[..entries.len()]
        } else {
            heap_prep.reserve(entries.len());
            for &(e, w, row) in entries {
                let gain = self.gain_of(e);
                let scale = self.scale(row, gain);
                heap_prep.push((row, gain, scale, w));
            }
            &heap_prep
        };
        #[inline(always)]
        fn strip_fold(
            o: &mut [f32],
            clear: bool,
            prep: &[(&[f32], &[f32], f32, f32)],
            term: impl Fn(f32, f32, f32, f32) -> f32,
        ) {
            let width = o.len();
            let mut at = 0usize;
            while at < width {
                let len = (width - at).min(STRIP);
                let mut acc = [0.0f32; STRIP];
                if !clear {
                    acc[..len].copy_from_slice(&o[at..at + len]);
                }
                for &(row, gain, scale, w) in prep {
                    for ((a, &r), &g) in acc[..len]
                        .iter_mut()
                        .zip(&row[at..at + len])
                        .zip(&gain[at..at + len])
                    {
                        *a += term(w, r, g, scale);
                    }
                }
                o[at..at + len].copy_from_slice(&acc[..len]);
                at += len;
            }
        }
        match self.order {
            PostOrder::Scaled => strip_fold(o, clear, prep, |w, r, g, scale| w * (r * g * scale)),
            PostOrder::PerExpert { .. } => {
                strip_fold(o, clear, prep, |w, r, g, scale| w * (r * scale * g))
            }
        }
    }
}

/// A sublayer's gated residual join (`models::Residual::Gated`, Ergo's): the branch row goes through a weighted
/// RMS norm — the row over the root of its mean square plus `eps`, then the gain row, llama.cpp's `ggml_rms_norm`
/// then `ggml_mul` — and joins the stream as `normed + stream ⊙ scale`, the stream scaled per channel. The
/// checkpoint's one gate vector `w` is folded at conversion, the gain carrying `σ(w)` and the scale
/// `sqrt(1 + σ(w))·exp(−½·softplus(w))` (llama.cpp `conversion/ergo.py`), so the file states both rows and nothing here
/// derives them. A layer has two joins, after the attention and after the feed-forward block, each its own pair.
///
/// Each value takes four roundings, the graph's four nodes: `row·root`, `·gain`, `stream·scale`, and the sum. The
/// card's owner of the same join is `bloomery_gpu::elem::GatedJoin`; the two sum the squares in their own fixed
/// orders, so they agree to the last ulps of the root and not bit for bit.
pub struct GatedJoin {
    gain: Box<[f32]>,
    scale: Box<[f32]>,
    eps: f32,
}

impl GatedJoin {
    /// The join of rows as wide as `gain` at `eps`; `None` for an epsilon that is not finite and positive, no
    /// values, or a `scale` of another width than `gain`.
    #[must_use]
    pub fn new(gain: Vec<f32>, scale: Vec<f32>, eps: f32) -> Option<GatedJoin> {
        (eps.is_finite() && eps > 0.0 && !gain.is_empty() && gain.len() == scale.len()).then(|| {
            GatedJoin {
                gain: gain.into_boxed_slice(),
                scale: scale.into_boxed_slice(),
                eps,
            }
        })
    }

    /// The width of the rows it joins.
    #[must_use]
    pub fn width(&self) -> usize {
        self.gain.len()
    }

    /// The whole rows `branch` holds, or a panic by name: an empty slice, or one that is not whole rows.
    fn rows(&self, what: &str, len: usize) -> usize {
        let n = self.width();
        assert!(
            len > 0 && len.is_multiple_of(n),
            "gated join: {what} holds {len} values, not whole rows of {n}"
        );
        len / n
    }

    /// `out = rms_norm(branch) ⊙ gain` over each row of `branch`: the join's branch term alone (the node mainline
    /// names `attn_post_norm` or `ffn_post_norm`). `out` holds as many values as `branch`, whole rows; any
    /// other length is a panic by name.
    pub fn post(&self, branch: &[f32], out: &mut [f32]) {
        let n = self.width();
        self.rows("the branch", branch.len());
        assert_eq!(
            out.len(),
            branch.len(),
            "gated join: out holds {} values, the branch {}",
            out.len(),
            branch.len()
        );
        for (b, o) in branch.chunks_exact(n).zip(out.chunks_exact_mut(n)) {
            let root = rsqrt_mean_sq(b, None, self.eps);
            for ((o, &b), &g) in o.iter_mut().zip(b).zip(&self.gain) {
                *o = b * root * g;
            }
        }
    }

    /// `out = rms_norm(branch) ⊙ gain + stream ⊙ scale` over each row: the stream after the join. The three
    /// slices hold the same whole rows; any other lengths are a panic by name.
    pub fn join(&self, branch: &[f32], stream: &[f32], out: &mut [f32]) {
        let n = self.width();
        self.rows("the branch", branch.len());
        assert!(
            stream.len() == branch.len() && out.len() == branch.len(),
            "gated join: the stream holds {} values and out {}, the branch {}",
            stream.len(),
            out.len(),
            branch.len()
        );
        for ((b, s), o) in branch
            .chunks_exact(n)
            .zip(stream.chunks_exact(n))
            .zip(out.chunks_exact_mut(n))
        {
            let root = rsqrt_mean_sq(b, None, self.eps);
            for (i, o) in o.iter_mut().enumerate() {
                *o = b[i] * root * self.gain[i] + s[i] * self.scale[i];
            }
        }
    }
}

/// `1 / sqrt(Σ v² / n + eps)` over a row of `n` values, `v` each value times
/// `gain`'s where a gain is given and the value itself otherwise: the squares
/// summed in eight running sums (lane `i` takes the values at `i` mod 8),
/// added lane 0 to 7. That order is the host's one result.
fn rsqrt_mean_sq(row: &[f32], gain: Option<&[f32]>, eps: f32) -> f32 {
    let n = row.len();
    let body = n - n % 8;
    let (row_body, row_tail) = row.split_at(body);
    let row_chunks = row_body.as_chunks::<8>().0;
    let mut lanes = [0.0f32; 8];
    match gain {
        Some(gain) => {
            debug_assert_eq!(n, gain.len(), "a gain of the row's width");
            let (gain_body, gain_tail) = gain.split_at(body);
            for (r, g) in row_chunks.iter().zip(gain_body.as_chunks::<8>().0) {
                for ((&r, &g), l) in r.iter().zip(g).zip(&mut lanes) {
                    let v = r * g;
                    *l += v * v;
                }
            }
            for ((&r, &g), l) in row_tail.iter().zip(gain_tail).zip(&mut lanes) {
                let v = r * g;
                *l += v * v;
            }
        }
        None => {
            for r in row_chunks {
                for (&r, l) in r.iter().zip(&mut lanes) {
                    *l += r * r;
                }
            }
            for (&r, l) in row_tail.iter().zip(&mut lanes) {
                *l += r * r;
            }
        }
    }
    let sum_sq: f32 = lanes.iter().sum();
    1.0 / (sum_sq / n as f32 + eps).sqrt()
}

/// One stack of a union call, read off its [`ExpertStack`]: the weight type,
/// the values a row contracts, its rows, the bytes of a row, the bytes of one
/// input column in the type's encoding, and where its rows lie.
#[derive(Clone, Copy)]
pub(crate) struct UnionStack {
    ty: GgmlType,
    k: usize,
    n: usize,
    row_bytes: usize,
    cb: usize,
    layout: RowLayout,
}

impl UnionStack {
    /// `s` as a stack of `n` rows of `k` values the union's passes can run —
    /// they run fused rows only. A stack of another shape is the named error
    /// `what`; rows that are not whole units of the stack's row layout (a
    /// row-lane stack's groups) are [`crate::ModelError::HostLayout`]; a type
    /// without a fused kernel at `k` is
    /// [`crate::ModelError::HostStack`], naming `what`, the stack, its type
    /// and `k`, which every expert of the stack shares. Also refused by name:
    /// the planes layout on a type that is not `NVFP4_ROWS` or `MXFP4_ROWS`,
    /// and those types in any other layout. (A type that reads a tensor scale never reaches a
    /// stack without one an expert: [`ExpertStack::of`] refuses it.)
    pub(crate) fn of(
        s: &ExpertStack<'_>,
        what: &'static str,
        k: usize,
        n: usize,
    ) -> Result<UnionStack, crate::ModelError> {
        if (s.k, s.n) != (k, n) || n == 0 || !s.per.is_multiple_of(n) {
            return Err(crate::ModelError::Shape {
                what,
                want_ne0: k,
                want_ne1: n,
                got_ne0: s.k,
                got_ne1: s.n,
            });
        }
        if !n.is_multiple_of(s.layout.grain()) {
            return Err(crate::ModelError::HostLayout {
                what: "host union: a stack's rows must be whole units of its row layout",
                tensor: s.name.to_owned(),
                layout: s.layout.name(),
            });
        }
        // The planes layout is NVFP4_ROWS' and MXFP4_ROWS', which have no other the
        // host reads: a mismatch would dot bytes as rows they are not.
        if (s.layout == RowLayout::Planes) != plane_group(s.ty).is_some() {
            return Err(crate::ModelError::HostLayout {
                what: "host union: the planes layout holds NVFP4_ROWS and MXFP4_ROWS rows, and \
                       those rows are read in no other layout",
                tensor: s.name.to_owned(),
                layout: s.layout.name(),
            });
        }
        host_stack_runs(what, s.name, s.ty, k)?;
        Ok(UnionStack {
            ty: s.ty,
            k,
            n,
            row_bytes: s.per / n,
            cb: qdot::col_bytes(s.ty, k),
            layout: s.layout,
        })
    }

    /// A union call's `[gate, up, down]` stacks, each checked by
    /// [`UnionStack::of`]: gate and up map `embd -> ff`, down maps
    /// `ff -> embd`; the gate and the up share one row layout, so their pass
    /// walks one kind of unit, and the down is read a row at a time (rows or
    /// planes, never r8: the r8 sidecar holds gates and ups only). The one
    /// check both a call and a host tier's load make.
    pub(crate) fn of_call(
        stacks: &[ExpertStack<'_>; 3],
        embd: usize,
        ff: usize,
    ) -> Result<[UnionStack; 3], crate::ModelError> {
        let call = [
            UnionStack::of(
                &stacks[0],
                "host union: the gate must map embd -> ff",
                embd,
                ff,
            )?,
            UnionStack::of(
                &stacks[1],
                "host union: the up must map embd -> ff",
                embd,
                ff,
            )?,
            UnionStack::of(
                &stacks[2],
                "host union: the down must map ff -> embd",
                ff,
                embd,
            )?,
        ];
        let layout_refusal = |what: &'static str, s: &ExpertStack<'_>| {
            Err(crate::ModelError::HostLayout {
                what,
                tensor: s.name.to_owned(),
                layout: s.layout.name(),
            })
        };
        if call[2].layout == RowLayout::R8 {
            return layout_refusal(
                "host union: the down must be read row after row",
                &stacks[2],
            );
        }
        if call[0].layout != call[1].layout {
            return layout_refusal(
                "host union: the up must share the gate's row layout",
                &stacks[1],
            );
        }
        Ok(call)
    }

    /// Whether `other`'s rows read this stack's input bytes: the same `k`,
    /// column bytes and activation format — the group engine's sharing rule.
    pub(crate) fn shares_input(&self, other: &UnionStack) -> bool {
        (self.k, self.cb) == (other.k, other.cb)
            && gguf::activation_format(self.ty) == gguf::activation_format(other.ty)
    }

    /// The pair facts of one expert's matrix of this stack; `scale` is the
    /// expert's tensor scale ([`ExpertStack::scale`]).
    fn meta(&self, scale: f32) -> PairMeta {
        PairMeta {
            ty: self.ty,
            k: self.k,
            n: self.n,
            row_bytes: self.row_bytes,
            layout: self.layout,
            scale,
        }
    }

    /// A unit's lane cost against `m` columns: the tile's with `tile`, else
    /// its bytes once per column ([`row_cost`]).
    fn cost(&self, m: usize, tile: bool) -> u64 {
        match tile
            .then(|| unit_tile_cost(self.ty, self.layout, self.k, m))
            .flatten()
        {
            Some(c) => c,
            None => (self.row_bytes * self.layout.grain()) as u64 * m.max(1) as u64,
        }
    }

    /// Whether a union pass can run this stack through qdot's row lanes
    /// ([`PairWork::compute_lanes`]): a Q4_K, Q5_K or Q6_K stack read row
    /// after row, its rows whole groups of [`qdot::LANE_ROWS`], on a CPU with
    /// the lane kernels.
    fn lanes(&self) -> bool {
        self.layout == RowLayout::Rows
            && qdot::has_lanes(self.ty)
            && self.n.is_multiple_of(qdot::LANE_ROWS)
    }

    /// [`UnionStack::cost`] of one row-lane group of [`qdot::LANE_ROWS`] rows
    /// against `m` columns: [`lane_tile_cost`] with `tile`, else the group's
    /// bytes once per column.
    fn lane_cost(&self, m: usize, tile: bool) -> u64 {
        match tile.then(|| lane_tile_cost(self.ty, self.k, m)).flatten() {
            Some(c) => c,
            None => (self.row_bytes * qdot::LANE_ROWS) as u64 * m.max(1) as u64,
        }
    }
}

/// Where a union call's combines come from: slot `q` of expert `d` is its form's combine — `silu(gate) ·
/// up` (clamped with the limit), the OAI or the SiTU rule of its gate and up columns, or `relu(up)²` of its up
/// column — in `gu`.
#[derive(Clone, Copy)]
struct CombineRows<'c> {
    plan: UnionPlanView<'c>,
    gu: &'c [f32],
    ff: usize,
    form: ExpertForm,
}

impl CombineRows<'_> {
    /// Slot `q`, column `q − off[d]` of expert `d`: the form's combine of its gate and up columns into `par`
    /// (`ff` values), before any input scaling and before the encoder, the one call every path makes for a
    /// column.
    fn fill(&self, d: usize, q: usize, par: &mut [f32]) {
        let (o, m) = (self.plan.off[d], self.plan.off[d + 1] - self.plan.off[d]);
        let t = q - o;
        match self.form {
            ExpertForm::Gated { limit } => {
                let gate = &self.gu[(2 * o + t) * self.ff..][..self.ff];
                let up = &self.gu[(2 * o + m + t) * self.ff..][..self.ff];
                swiglu_into(gate, up, Some(limit), par);
            }
            ExpertForm::GatedGateFirst { limit } => {
                let gate = &self.gu[(2 * o + t) * self.ff..][..self.ff];
                let up = &self.gu[(2 * o + m + t) * self.ff..][..self.ff];
                swiglu_gclamp_into(gate, up, limit, par);
            }
            ExpertForm::GatedOai { alpha, limit } => {
                let gate = &self.gu[(2 * o + t) * self.ff..][..self.ff];
                let up = &self.gu[(2 * o + m + t) * self.ff..][..self.ff];
                swiglu_oai_into(gate, up, alpha, limit, par);
            }
            ExpertForm::Situ { beta, linear_beta } => {
                let gate = &self.gu[(2 * o + t) * self.ff..][..self.ff];
                let up = &self.gu[(2 * o + m + t) * self.ff..][..self.ff];
                situ_into(gate, up, beta, linear_beta, par);
            }
            // A relu² layer's first pass wrote the up at the slot itself.
            ExpertForm::Relu2 => {
                let up = &self.gu[q * self.ff..][..self.ff];
                relu2_into(up, par);
            }
            ExpertForm::Relu2Clamp { scale } => {
                let up = &self.gu[q * self.ff..][..self.ff];
                relu2_clamp_into(up, scale, par);
            }
        }
    }
}

/// Where a union call's combines go: slot `q` of expert `d` is its [`CombineRows`] combine, quantized in
/// `ty`'s encoding into slot `q` of `qc`.
#[derive(Clone, Copy)]
struct Combines<'c> {
    rows: CombineRows<'c>,
    scales: Option<&'c [std::sync::atomic::AtomicU32]>,
    ty: GgmlType,
    qc: SharedQuantCols,
}

impl Combines<'_> {
    /// Slot `q`, column `q − off[d]` of expert `d`: the combine and encoder calls every path makes for a
    /// column, one column at a time.
    ///
    /// # Safety
    ///
    /// The caller owns slot `q` of `qc` — its own chunk of the slots, or the claim of expert `d` — and `qc`
    /// holds the plan's slots.
    unsafe fn slot(&self, d: usize, q: usize) {
        let ff = self.rows.ff;
        PAR_BUF.with(|b| {
            let mut par = b.borrow_mut();
            if par.len() < ff {
                par.resize(ff, 0.0);
            }
            let par = &mut par[..ff];
            self.rows.fill(d, q, par);
            if let Some(scales) = self.scales {
                let scale = ExpertInput::AmaxF16.protect(par);
                scales[q].store(scale.to_bits(), std::sync::atomic::Ordering::Relaxed);
            }
            // SAFETY: the caller owns slot `q` of `qc`.
            unsafe { self.qc.quantize_into(self.ty, ff, par, q) };
        });
    }
}

/// A claim counter alone on one cache line. Every participant of a narrow
/// union dispatch reads or bumps the claim counter at the start of its pass,
/// and the waiters spin on the done count; on lines of their own, neither
/// invalidates the other nor the fields every row reads beside them (the
/// view, the encodings, the combines' source).
#[repr(align(64))]
struct CounterLine(std::sync::atomic::AtomicUsize);

impl CounterLine {
    const fn new() -> Self {
        CounterLine(std::sync::atomic::AtomicUsize::new(0))
    }
}

const _: () = assert!(
    std::mem::size_of::<CounterLine>() == 64,
    "CounterLine pads its counter to one 64-byte line"
);

/// Counts a claimed unit done when its scope ends, on unwind too: a claimer
/// that panics must not leave the waiters spinning past the pool's barrier —
/// the dispatcher rethrows the panic once the join completes, discarding the
/// outputs with it.
struct UnitDone<'a>(&'a std::sync::atomic::AtomicUsize);
impl Drop for UnitDone<'_> {
    fn drop(&mut self) {
        self.0.fetch_add(1, std::sync::atomic::Ordering::Release);
    }
}

/// A claim pass's time at level >= 1: into the participant's quantization
/// stage, and into `longest` if it is the longest so far.
fn claim_time(
    t0: Option<Instant>,
    acc: &mut profile::CallAcc,
    longest: &std::sync::atomic::AtomicU64,
) {
    if let Some(t0) = t0 {
        let ns = t0.elapsed().as_nanos() as u64;
        acc.add_quant_act(ns);
        longest.fetch_max(ns, std::sync::atomic::Ordering::Relaxed);
    }
}

/// x's columns quantized as claims of a narrow union call's gate/up pass:
/// unit `u` is column `u % cols` in encoding `u / cols` (the gate's, then the
/// up's when its rows read other bytes), taken off one counter — the encoder
/// call a pre-pass makes for that column — and a row reads x only once every
/// unit is done, so the pass waits about one column's quantization, not a
/// slot's.
struct XClaims<'c> {
    x: Tensor2View<'c>,
    encs: [Option<(GgmlType, SharedQuantCols)>; 2],
    next: CounterLine,
    done: CounterLine,
    /// The longest claim pass (level >= 1).
    claim_ns: std::sync::atomic::AtomicU64,
}

impl XClaims<'_> {
    fn units(&self) -> usize {
        self.x.ne1() * self.encs.iter().flatten().count()
    }

    fn claim_pass(&self, lvl: u8, acc: &mut profile::CallAcc) {
        let t0 = if lvl >= 1 { Some(Instant::now()) } else { None };
        let (cols, units) = (self.x.ne1(), self.units());
        loop {
            // A look before the bump: `next` only grows, so once it reaches
            // `units` every later bump would return past the end too. A late
            // participant reads the line instead of queueing for its
            // ownership behind every other participant's bump.
            if self.next.0.load(std::sync::atomic::Ordering::Relaxed) >= units {
                break;
            }
            let u = self
                .next
                .0
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if u >= units {
                break;
            }
            let _done = UnitDone(&self.done.0);
            let (ty, dst) = self.encs[u / cols].expect("a unit's encoding is one the pass reads");
            let c = u % cols;
            // SAFETY: unit `u` — column `c` in this encoding — is this claimer's
            // alone (the counter) and inside the destination's `cols` columns;
            // no row reads it before `done` counts every unit (Release on the
            // count, Acquire in `wait`).
            unsafe { dst.quantize_into(ty, self.x.ne0(), self.x.col(c), c) };
        }
        claim_time(t0, acc, &self.claim_ns);
    }

    /// Block until every unit is quantized. Bounded: every claimer is a
    /// participant already inside this dispatch, and a unit is one column.
    fn wait(&self) {
        let units = self.units();
        while self.done.0.load(std::sync::atomic::Ordering::Acquire) < units {
            std::hint::spin_loop();
        }
    }
}

/// Each expert's combines produced as claims of a narrow union call's down
/// pass: expert `d`'s claim runs [`Combines::slot`] for each of its slots —
/// the calls the wide pass makes slot by slot — and only expert `d`'s rows
/// wait for it.
struct CombineClaims<'c> {
    src: Combines<'c>,
    next: CounterLine,
    /// One per distinct expert of the plan, the front of the scratch's
    /// claim states.
    states: &'c [std::sync::atomic::AtomicU8],
    /// The longest claim pass (level >= 1).
    claim_ns: std::sync::atomic::AtomicU64,
}

impl CombineClaims<'_> {
    fn claim_pass(&self, lvl: u8, acc: &mut profile::CallAcc) {
        let t0 = if lvl >= 1 { Some(Instant::now()) } else { None };
        let plan = self.src.rows.plan;
        loop {
            // A look before the bump, as in [`XClaims::claim_pass`]: `next`
            // only grows, so a read past the end ends the pass the same way.
            if self.next.0.load(std::sync::atomic::Ordering::Relaxed) >= plan.n() {
                break;
            }
            let d = self
                .next
                .0
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if d >= plan.n() {
                break;
            }
            let _done = ClaimDone(&self.states[d]);
            for q in plan.off[d]..plan.off[d + 1] {
                // SAFETY: expert `d`'s slots are this claimer's alone (the
                // counter); no row reads them before its state observes DONE
                // (the guard's Release store, Acquire in `wait`).
                unsafe { self.src.slot(d, q) };
            }
        }
        claim_time(t0, acc, &self.claim_ns);
    }

    /// Block until expert `d`'s combines are quantized. Bounded: its claimer
    /// is a participant already inside this dispatch.
    fn wait(&self, d: usize) {
        while self.states[d].load(std::sync::atomic::Ordering::Acquire) != SLOT_DONE {
            std::hint::spin_loop();
        }
    }
}

/// What a union row pass claims before its rows: nothing (the pre-pass ran),
/// x's columns, or each expert's combines.
#[derive(Clone, Copy)]
enum UnionClaims<'c> {
    None,
    X(&'c XClaims<'c>),
    Combine(&'c CombineClaims<'c>),
}

/// Which rows a union pass runs: every expert's gate and up (pair `2d` is
/// expert `d`'s gate, `2d + 1` its up, over the columns of x that list it),
/// every expert's up alone (pair `d`, a relu² layer's first pass), or every
/// expert's down (pair `d`, over its combines).
#[derive(Clone, Copy, PartialEq, Eq)]
enum UnionPass {
    GateUp,
    Up,
    Down,
}

/// A union pass as a [`RowSet`]: pairs of equal unit counts in expert order —
/// the pass's stacks share one row layout ([`UnionStack::of_call`]), so a
/// unit is a row of every pair or a row-lane group of every pair — pair `p`
/// writing its expert's slots of the output slab: slot `q`'s column at
/// `q · n` of the gate/up slab (expert `d`'s gate at slots `2·off[d]..`, its
/// up right after) or of the down store (slots `off[d]..`).
struct UnionRows<'p, 'w> {
    pass: UnionPass,
    plan: UnionPlanView<'p>,
    /// The pass's stacks and their bytes: gate and up, or the down twice.
    stacks: [UnionStack; 2],
    sources: [ExpertStack<'w>; 2],
    /// Each stack's input bytes: x in its encoding, `x_cols` columns read
    /// through the expert's column list (gate/up), or the combines' slab,
    /// slot-indexed (down).
    inputs: [SharedQuantCols; 2],
    x_cols: usize,
    /// The output slab's first cell; the slab holds every slot of the plan.
    out: SharedOut,
    claims: UnionClaims<'p>,
    /// Whether the pass runs its rows through qdot's row lanes
    /// ([`UnionCall::lanes`]). A unit is then a group of [`qdot::LANE_ROWS`]
    /// rows.
    lanes: bool,
}

impl UnionRows<'_, '_> {
    /// Pair `p`'s expert and stack.
    fn split(&self, p: usize) -> (usize, usize) {
        match self.pass {
            UnionPass::GateUp => (p / 2, p % 2),
            UnionPass::Up => (p, 1),
            UnionPass::Down => (p, 0),
        }
    }

    /// Rows of one unit: a row-lane group, or the stacks' layout's unit.
    fn grain(&self) -> usize {
        if self.lanes {
            qdot::LANE_ROWS
        } else {
            self.stacks[0].layout.grain()
        }
    }

    /// Units of every pair.
    fn units(&self) -> usize {
        self.stacks[0].n / self.grain()
    }
}

impl RowSet for UnionRows<'_, '_> {
    fn pairs(&self) -> usize {
        match self.pass {
            UnionPass::GateUp => 2 * self.plan.n(),
            UnionPass::Up | UnionPass::Down => self.plan.n(),
        }
    }

    fn start(&self, p: usize) -> usize {
        p * self.units()
    }

    fn pair_at(&self, r: usize, _from: usize) -> usize {
        let p = r / self.units();
        // Unit `start(pairs())` is the walk's end marker: it names the last
        // pair, the one it ends. Every unit before it lies inside pair `p`.
        if p == self.pairs() { p - 1 } else { p }
    }

    fn uniform_units(&self) -> Option<usize> {
        Some(self.units())
    }

    fn cost(&self, p: usize, tile: bool) -> u64 {
        let (d, s) = self.split(p);
        let m = self.plan.off[d + 1] - self.plan.off[d];
        if self.lanes {
            self.stacks[s].lane_cost(m, tile)
        } else {
            self.stacks[s].cost(m, tile)
        }
    }

    fn tile_costs(&self) -> bool {
        self.stacks.iter().all(|s| {
            if self.lanes {
                lane_tile_cost(s.ty, s.k, 1).is_some()
            } else {
                unit_tile_cost(s.ty, s.layout, s.k, 1).is_some()
            }
        })
    }

    fn block_cap(&self) -> Option<usize> {
        Some(UNION_BLOCK_ROWS / self.grain())
    }

    fn claim_pass(&self, lvl: u8, acc: &mut profile::CallAcc) {
        match self.claims {
            UnionClaims::None => {}
            UnionClaims::X(c) => c.claim_pass(lvl, acc),
            UnionClaims::Combine(c) => c.claim_pass(lvl, acc),
        }
    }

    unsafe fn compute(
        &self,
        p: usize,
        units: Range<usize>,
        lvl: u8,
        acc: &mut profile::CallAcc,
    ) -> Result<(), crate::ModelError> {
        let (d, s) = self.split(p);
        match self.claims {
            UnionClaims::None => {}
            UnionClaims::X(c) => c.wait(),
            UnionClaims::Combine(c) => c.wait(d),
        }
        let st = &self.stacks[s];
        let bytes = self.sources[s].matrix(self.plan.ids[d]);
        let (o, m) = (self.plan.off[d], self.plan.off[d + 1] - self.plan.off[d]);
        let (src, first) = match self.pass {
            UnionPass::GateUp => (
                (self.inputs[s], self.x_cols, Some(self.plan.cols(d))),
                2 * o + s * m,
            ),
            UnionPass::Up => ((self.inputs[1], self.x_cols, Some(self.plan.cols(d))), o),
            UnionPass::Down => {
                // SAFETY: the method's contract — slots `o..o + m` are expert
                // `d`'s, inside the combines' slab, which holds every slot of
                // the plan (asserted where the pass is built).
                let input = unsafe { self.inputs[0].offset_cols(o) };
                ((input, m, None), o)
            }
        };
        // SAFETY: the method's contract — slots `first..first + m` of `n`
        // cells each are pair `p`'s, inside the output slab, which holds every
        // slot of the plan (asserted where the pass is built).
        let out = unsafe { self.out.offset(first * st.n) };
        let g = self.grain();
        let meta = st.meta(self.sources[s].scale(self.plan.ids[d]));
        let work = PairWork::at((out, m), bytes, src, meta, 0, None);
        let rows = units.start * g..units.end * g;
        // SAFETY: the units are pair `p`'s and this participant's alone (this
        // fn's `# Safety`); the input columns were written before this read,
        // by the caller or by the claim waited for above.
        unsafe {
            if self.lanes {
                work.compute_lanes(rows, lvl, acc)
            } else {
                work.compute_rows(rows, lvl, acc)
            }
        }
    }
}

/// The profiler rows of a union row pass over `experts` experts of each of
/// `stacks`: one per distinct weight type, rows, `k` and bytes exact, `ns`
/// and the stage accumulators split by byte share ([`record_rows`]'s
/// statement).
fn record_union_rows(
    site: &'static str,
    stacks: &[UnionStack],
    experts: usize,
    ns: u64,
    pacc: &profile::CallAcc,
) {
    let bytes = |s: &UnionStack| (s.n * s.row_bytes * experts) as u64;
    let total: u64 = stacks.iter().map(bytes).sum();
    for (i, s) in stacks.iter().enumerate() {
        if stacks[..i].iter().any(|o| o.ty == s.ty) {
            continue;
        }
        let (rows, k_total, wb) =
            stacks
                .iter()
                .filter(|o| o.ty == s.ty)
                .fold((0u64, 0u64, 0u64), |(r, kt, wb), o| {
                    let rows = (o.n * experts) as u64;
                    (r + rows, kt + rows * o.k as u64, wb + bytes(o))
                });
        let share = u64::try_from((u128::from(ns) * u128::from(wb)) / u128::from(total.max(1)))
            .expect("a byte share of ns is at most ns");
        profile::record(
            site,
            s.ty,
            rows,
            k_total,
            wb,
            share,
            &pacc.scaled(wb, total.max(1)),
        );
    }
}

/// The slabs a union call runs through — its scratch's, made once for a
/// column count and held across calls — each with room for the widest call
/// the scratch takes; a call uses the front of each.
pub(crate) struct UnionSlabs<'s> {
    /// x in the gate's encoding.
    pub(crate) xq: &'s mut [u8],
    /// x in the up's encoding, used when the up's rows read other bytes.
    pub(crate) xq_up: &'s mut [u8],
    /// Two columns of `ff` a slot: expert `d`'s gate at slots `2·off[d]` on,
    /// its up at the `m` after them (`m` its columns).
    pub(crate) gu: &'s mut [f32],
    /// Slot `q`'s combine in the down's encoding at `q · cb`, `cb` the down's
    /// column bytes.
    pub(crate) qc: &'s mut [u8],
    /// Slot `q`'s down output at `store[q·embd..(q + 1)·embd]`.
    pub(crate) store: &'s mut [f32],
    /// A narrow call's claim state per distinct expert, made at load for
    /// every expert such a call can list.
    pub(crate) claims: &'s mut [std::sync::atomic::AtomicU8],
}

/// A union call's `x` quantized for the batches of one call
/// ([`UnionCall::quantize_batched`]): in the gate's encoding and, when the
/// up's rows read other bytes, in the up's.
pub(crate) struct UnionXq<'s> {
    gate: &'s mut [u8],
    up: Option<&'s mut [u8]>,
}

/// The claim states of a narrow batch ([`UnionCall::run_batch`]): whether its
/// gate/up pass quantizes `x` (the call's first batch), and the scratch's
/// per-expert states its down pass claims the combines through.
pub(crate) struct GroupClaims<'a> {
    pub(crate) x: bool,
    pub(crate) states: &'a mut [std::sync::atomic::AtomicU8],
}

/// The front `len` cells of `slab`, or a named panic when the scratch has no
/// room for them — a scratch made for fewer columns or narrower encodings
/// than the call's.
fn room<'s, T>(slab: &'s mut [T], len: usize, what: &str) -> &'s mut [T] {
    assert!(
        len <= slab.len(),
        "host union: {what} takes {len} cells, the scratch holds {}",
        slab.len()
    );
    &mut slab[..len]
}

/// One union call — the host leg of `x`'s columns over the union of their
/// experts — and the one owner of its passes' order ([`UnionCall::run`]): x
/// quantized, every expert's gate and up, every slot's combine quantized,
/// every expert's down, every column's sum. Every (row, column) dot is
/// `compute_rows`' — the tile kernel over runs of up to [`qdot::TILE_COLS`]
/// of the expert's columns, or the wide kernel over runs of up to
/// [`qdot::WIDE_COLS`] for a type with one — every column's quantization and combine is the
/// one call any path makes for it, and none depends on the call's width or
/// on who runs it.
pub(crate) struct UnionCall<'c, 'w> {
    plan: UnionPlanView<'c>,
    sources: [ExpertStack<'w>; 3],
    x: Tensor2View<'c>,
    form: ExpertForm,
    gate: UnionStack,
    up: UnionStack,
    down: UnionStack,
    /// How the two row passes lay their units over the participants.
    spread: Lanes,
    /// The norm each down takes before its weight in the sums, when the
    /// layer has one.
    post: Option<&'c PostNorm>,
    scales: Option<&'c [std::sync::atomic::AtomicU32]>,
    /// Where the pass between the gate/up rows and the down rows sums the combines' squares by expert,
    /// when the call feeds an importance collector ([`UnionCall::tap_down`]).
    tap: Option<&'c DownTap>,
}

impl<'c, 'w> UnionCall<'c, 'w> {
    /// The call over `plan`'s experts of `sources` (`[gate, up, down]` — for
    /// a relu² layer the up again in the gate's slot, the form reading one
    /// stack where the gated reads two), for `x`'s columns and experts as
    /// wide as the up's rows: the stacks checked ([`UnionStack::of_call`])
    /// and every id of the plan one of every stack's experts, each failure
    /// its named error before any pass runs. The layer's own width, never
    /// the scratch's: a scratch may be made for a wider layer.
    pub(crate) fn new(
        plan: UnionPlanView<'c>,
        sources: [ExpertStack<'w>; 3],
        x: Tensor2View<'c>,
        form: ExpertForm,
    ) -> Result<Self, crate::ModelError> {
        let ff = sources[1].n;
        let [gate, up, down] = UnionStack::of_call(&sources, x.ne0(), ff)?;
        // The ids ascend: the last is the largest.
        if let Some(&e) = plan.ids.last()
            && let Some(s) = sources.iter().find(|s| e as usize >= s.n_expert)
        {
            return Err(crate::ModelError::MissingTensor(format!(
                "expert {e} of {}",
                s.name
            )));
        }
        Ok(UnionCall {
            plan,
            sources,
            x,
            form,
            gate,
            up,
            down,
            spread: Lanes::Flat,
            post: None,
            scales: None,
            tap: None,
        })
    }

    /// The call with its row passes laid over the participants as `spread`
    /// says (flat by default): the same values, bit for bit, whichever lanes.
    pub(crate) fn spread_over(self, spread: Lanes) -> Self {
        UnionCall { spread, ..self }
    }

    /// The call whose sums take each down through `post` before its weight
    /// ([`PostNorm::add_normed`]); `None`, the plain weighted sum (the
    /// default).
    pub(crate) fn post_normed(self, post: Option<&'c PostNorm>) -> Self {
        UnionCall { post, ..self }
    }

    /// The call whose combines' squares are summed into `tap` by expert ([`UnionCall::tap_down`]'s pass);
    /// `None`, the call as it was (the default): no pass, no lock.
    pub(crate) fn tap_down(self, tap: Option<&'c DownTap>) -> Self {
        UnionCall { tap, ..self }
    }

    /// Apply the loaded activation policy, using load-allocated slot scales.
    pub(crate) fn expert_input(
        self,
        input: ExpertInput,
        scales: &'c [std::sync::atomic::AtomicU32],
    ) -> Result<Self, crate::ModelError> {
        let scales = match input {
            ExpertInput::Direct => None,
            ExpertInput::AmaxF16 => {
                if scales.len() < self.plan.slots() {
                    return Err(crate::ModelError::Metadata {
                        key: "host union expert input".to_string(),
                        detail: "AmaxF16 requires UnionScratch::set_expert_input at load"
                            .to_string(),
                    });
                }
                Some(scales)
            }
        };
        Ok(UnionCall { scales, ..self })
    }

    /// The cells the gate/up pass writes: two columns a slot gated — the
    /// gate's and the up's — one a slot for a relu² layer, the up's alone.
    fn gu_cells(&self) -> usize {
        let cells = self.plan.slots() * self.gate.n;
        match self.form {
            ExpertForm::Gated { .. }
            | ExpertForm::GatedGateFirst { .. }
            | ExpertForm::GatedOai { .. }
            | ExpertForm::Situ { .. } => 2 * cells,
            ExpertForm::Relu2 | ExpertForm::Relu2Clamp { .. } => cells,
        }
    }

    /// The call's passes, in order, through `slabs` into `out`: column `j`
    /// of `out` (`out[j·embd..(j + 1)·embd]`) is `lists[j]`'s weighted sum of
    /// its experts' downs of column `j` of x, from zero in list order, each
    /// down normed first for a call with a post-norm
    /// ([`UnionCall::post_normed`]). `lists` are the lists the plan was built
    /// from, one per column of x.
    ///
    /// A call past [`DEFER_MAX_COLS`] columns runs five passes over the pool:
    /// x quantized — once more in the up's encoding when the up's rows read
    /// other bytes than the gate's ([`UnionStack::shares_input`]) — every
    /// expert's gate and up rows (the up alone, one dispatch, for a relu²
    /// layer), every slot's combine quantized, every expert's down rows,
    /// every column's sum. A narrower one claims the
    /// quantizations inside its two row passes (x column by column, each
    /// expert's combines at once) and sums on the caller; with the deferral
    /// lever off it runs the quantize and combine passes too, four. Each
    /// pass that completes adds one to `passes`; a failing pass ends the call
    /// and adds nothing.
    pub(crate) fn run(
        &self,
        slabs: UnionSlabs<'_>,
        lists: &[&[(u32, f32)]],
        out: &mut [f32],
        passes: &mut u64,
    ) -> Result<(), crate::ModelError> {
        let (cols, embd, slots) = (self.x.ne1(), self.down.n, self.plan.slots());
        assert_eq!(lists.len(), cols, "host union: one list a column of x");
        assert_eq!(
            out.len(),
            cols * embd,
            "host union: out holds every column's sum"
        );
        let xq = room(slabs.xq, cols * self.gate.cb, "x in the gate's encoding");
        let mut xq_up = if self.gate.shares_input(&self.up) {
            None
        } else {
            Some(room(
                slabs.xq_up,
                cols * self.up.cb,
                "x in the up's encoding",
            ))
        };
        let gu = room(slabs.gu, self.gu_cells(), "the gate/up slab");
        let qc = room(slabs.qc, slots * self.down.cb, "the combines' slab");
        let store = room(slabs.store, slots * embd, "the down store");
        // Poisoned like a dispatch's own buffers, so an unwritten cell shows.
        if poison() {
            xq.fill(0xA5);
            if let Some(xq_up) = xq_up.as_deref_mut() {
                xq_up.fill(0xA5);
            }
            gu.fill(f32::NAN);
            qc.fill(0xA5);
            store.fill(f32::NAN);
        }
        let lvl = profile::level();
        let timer = || (lvl > 0).then(Instant::now);
        let since = |t: Option<Instant>| t.map_or(0, |t| t.elapsed().as_nanos() as u64);
        let claim = defers(cols);
        let (mut x_ns, mut h_ns) = (0u64, 0u64);
        if !claim {
            let t = timer();
            self.quantize_x(xq, xq_up.as_deref_mut());
            *passes += 1;
            x_ns += since(t);
        }
        x_ns += self.gate_up(xq, xq_up, gu, claim, lvl)?;
        *passes += 1;
        self.sum_squares(gu)?;
        if !claim {
            let t = timer();
            self.combine(gu, qc);
            *passes += 1;
            h_ns += since(t);
        }
        h_ns += self.down(gu, qc, store, claim.then_some(slabs.claims), lvl)?;
        *passes += 1;
        let t_sum = timer();
        if self.sum(store, lists, out) {
            *passes += 1;
        }
        if lvl > 0 {
            profile::record_time("host_x_quant", x_ns);
            profile::record_time("host_h_quant", h_ns);
            profile::record_time("host_sum", since(t_sum));
        }
        Ok(())
    }

    /// The rooms of `x` in the gate's encoding and, when the up's rows read
    /// other bytes, in the up's: the front of `xq` and `xq_up`, poisoned
    /// like a dispatch's own buffers, not yet written.
    pub(crate) fn x_rooms<'s>(&self, xq: &'s mut [u8], xq_up: &'s mut [u8]) -> UnionXq<'s> {
        let cols = self.x.ne1();
        let xq = room(xq, cols * self.gate.cb, "x in the gate's encoding");
        let mut xq_up = if self.gate.shares_input(&self.up) {
            None
        } else {
            Some(room(xq_up, cols * self.up.cb, "x in the up's encoding"))
        };
        if poison() {
            xq.fill(0xA5);
            if let Some(xq_up) = xq_up.as_deref_mut() {
                xq_up.fill(0xA5);
            }
        }
        UnionXq {
            gate: xq,
            up: xq_up,
        }
    }

    /// x quantized once for a call served in batches of experts: the pass
    /// [`UnionCall::run`] opens with, into the rooms [`UnionCall::x_rooms`]
    /// cuts. Every batch's [`UnionCall::run_batch`] reads the returned rooms.
    pub(crate) fn quantize_batched<'s>(
        &self,
        xq: &'s mut [u8],
        xq_up: &'s mut [u8],
        passes: &mut u64,
    ) -> UnionXq<'s> {
        let mut rooms = self.x_rooms(xq, xq_up);
        let t = (profile::level() > 0).then(Instant::now);
        self.quantize_x(rooms.gate, rooms.up.as_deref_mut());
        *passes += 1;
        if let Some(t) = t {
            profile::record_time("host_x_quant", t.elapsed().as_nanos() as u64);
        }
        rooms
    }

    /// One batch of a call served in batches: this call's plan is the
    /// batch's experts alone (compact, from slot 0) and the three row passes
    /// run over them — gate and up, the combines, the downs — from the
    /// call's `x` as [`UnionCall::quantize_batched`] left it, into the front
    /// of `gu` and `qc` (the batch's own, reused by the next) and of `store`,
    /// where the caller placed the batch's downs. Without `claims` the
    /// quantizations are whole before the first batch, whatever the width.
    /// With them (a narrow call served in two groups, [`defers`]) the batch
    /// runs the two claiming passes of [`UnionCall::run`]: its gate/up pass
    /// quantizes `x` first when `claims.x` (the call's first batch, over rooms
    /// [`UnionCall::x_rooms`] cut), and its down pass claims the batch's
    /// combines through `claims.states`. Every value is the one
    /// [`UnionCall::run`] writes for the same (expert, column).
    pub(crate) fn run_batch(
        &self,
        xq: &mut UnionXq<'_>,
        gu: &mut [f32],
        qc: &mut [u8],
        store: &mut [f32],
        claims: Option<GroupClaims<'_>>,
        passes: &mut u64,
    ) -> Result<(), crate::ModelError> {
        let (embd, slots) = (self.down.n, self.plan.slots());
        let gu = room(gu, self.gu_cells(), "the gate/up slab");
        let qc = room(qc, slots * self.down.cb, "the combines' slab");
        let store = room(store, slots * embd, "the down store");
        if poison() {
            gu.fill(f32::NAN);
            qc.fill(0xA5);
            store.fill(f32::NAN);
        }
        let lvl = profile::level();
        let (claim_x, states) = match claims {
            Some(c) => (c.x, Some(c.states)),
            None => (false, None),
        };
        self.gate_up(xq.gate, xq.up.as_deref_mut(), gu, claim_x, lvl)?;
        *passes += 1;
        self.sum_squares(gu)?;
        if states.is_none() {
            let t = (lvl > 0).then(Instant::now);
            self.combine(gu, qc);
            *passes += 1;
            if let Some(t) = t {
                profile::record_time("host_h_quant", t.elapsed().as_nanos() as u64);
            }
        }
        self.down(gu, qc, store, states, lvl)?;
        *passes += 1;
        Ok(())
    }

    /// The last pass of a call served in batches: every column's sum from
    /// `store` into its column of `out` ([`UnionCall::run`]'s own), this call
    /// holding the whole call's plan, ascending, with expert `d`'s downs at
    /// slot `slot[d]` on in `store` — where each batch's
    /// [`UnionCall::run_batch`] was given them.
    pub(crate) fn sum_batched(
        &self,
        slot: &[usize],
        store: &[f32],
        lists: &[&[(u32, f32)]],
        out: &mut [f32],
        passes: &mut u64,
    ) {
        let (cols, embd) = (self.x.ne1(), self.down.n);
        assert_eq!(lists.len(), cols, "host union: one list a column of x");
        assert_eq!(
            out.len(),
            cols * embd,
            "host union: out holds every column's sum"
        );
        assert!(
            slot.len() >= self.plan.n(),
            "host union: a slot for every expert of the plan"
        );
        let t = (profile::level() > 0).then(Instant::now);
        if self.sum_at(slot, store, lists, out) {
            *passes += 1;
        }
        if let Some(t) = t {
            profile::record_time("host_sum", t.elapsed().as_nanos() as u64);
        }
    }

    /// Whether a pass over `stacks` runs qdot's row lanes: a call wider than
    /// [`DEFER_MAX_COLS`] columns — a prompt batch's, whose experts' columns
    /// pay the group's pack back; the decode, verify and draft calls keep the
    /// one-row tile — over stacks that can ([`UnionStack::lanes`]). Either way
    /// every value is `dot_row`'s.
    fn lanes(&self, stacks: &[UnionStack]) -> bool {
        self.x.ne1() > DEFER_MAX_COLS && stacks.iter().all(UnionStack::lanes)
    }

    /// x quantized over the pool, one dispatch: in the gate's encoding into
    /// `xq`, and in the up's into `xq_up` when the up reads other bytes.
    fn quantize_x(&self, xq: &mut [u8], xq_up: Option<&mut [u8]>) {
        quantize_cols_pool(
            self.x,
            (self.gate.ty, xq),
            xq_up.map(|xq_up| (self.up.ty, xq_up)),
        );
    }

    /// Every expert's gate and up rows over the columns that list it, into
    /// `gu`, one dispatch; the up reads `xq_up` when given, else the gate's
    /// `xq`. A relu² layer's pass reads the up alone: one pair an expert,
    /// one column a slot. With `claim` x is quantized as the dispatch's first
    /// work, column by column; without, `xq` and `xq_up` hold it. Returns the
    /// longest claim pass at level >= 1.
    fn gate_up(
        &self,
        xq: &mut [u8],
        xq_up: Option<&mut [u8]>,
        gu: &mut [f32],
        claim: bool,
        lvl: u8,
    ) -> Result<u64, crate::ModelError> {
        let x_gate = SharedQuantCols::Bytes {
            cb: self.gate.cb,
            ptr: xq.as_mut_ptr(),
        };
        let x_up = xq_up.map(|xq_up| SharedQuantCols::Bytes {
            cb: self.up.cb,
            ptr: xq_up.as_mut_ptr(),
        });
        let claims = XClaims {
            x: self.x,
            encs: [
                Some((self.gate.ty, x_gate)),
                x_up.map(|x_up| (self.up.ty, x_up)),
            ],
            next: CounterLine::new(),
            done: CounterLine::new(),
            claim_ns: std::sync::atomic::AtomicU64::new(0),
        };
        // A relu² layer's first pass reads the up alone: one pair an expert,
        // the up's slots the store's shape.
        let (pass, site, rec) = match self.form {
            ExpertForm::Gated { .. }
            | ExpertForm::GatedGateFirst { .. }
            | ExpertForm::GatedOai { .. }
            | ExpertForm::Situ { .. } => {
                (UnionPass::GateUp, "host_gate_up", &[self.gate, self.up][..])
            }
            ExpertForm::Relu2 | ExpertForm::Relu2Clamp { .. } => {
                (UnionPass::Up, "host_up", &[self.up][..])
            }
        };
        // SAFETY (construction site, referenced by every access): the slabs are
        // the caller's, borrowed for the whole dispatch, each holding the call's
        // columns or the plan's slots (`run`'s `room`). A pair writes only its
        // expert's gate or up slots, rows of its own blocks of the lane walk,
        // which partitions them; x's bytes are complete before any row reads
        // them — the quantize dispatch joined, or every claim counted done —
        // and each claim writes one column alone.
        let set = UnionRows {
            pass,
            plan: self.plan,
            stacks: [self.gate, self.up],
            sources: [self.sources[0], self.sources[1]],
            inputs: [x_gate, x_up.unwrap_or(x_gate)],
            x_cols: self.x.ne1(),
            out: SharedOut(gu.as_mut_ptr()),
            claims: if claim {
                UnionClaims::X(&claims)
            } else {
                UnionClaims::None
            },
            lanes: self.lanes(&[self.gate, self.up]),
        };
        let mut pacc = profile::CallAcc::new();
        let t0 = if lvl > 0 { Some(Instant::now()) } else { None };
        run_row_pool(&set, lvl, &mut pacc, true, self.spread)?;
        let claim_ns = claims.claim_ns.into_inner();
        if let Some(t0) = t0 {
            let wall = t0.elapsed().as_nanos() as u64;
            record_union_rows(
                site,
                rec,
                self.plan.n(),
                wall.saturating_sub(claim_ns),
                &pacc,
            );
        }
        Ok(claim_ns)
    }

    /// The combines of the call: slot `q`'s form's combine of its columns in
    /// `gu`, quantized in the down's encoding into slot `q` of `qc`.
    fn combines<'a>(&self, gu: &'a [f32], qc: &mut [u8]) -> Combines<'a>
    where
        'c: 'a,
    {
        Combines {
            rows: CombineRows {
                plan: self.plan,
                gu,
                ff: self.gate.n,
                form: self.form,
            },
            scales: self.scales,
            ty: self.down.ty,
            qc: SharedQuantCols::Bytes {
                cb: self.down.cb,
                ptr: qc.as_mut_ptr(),
            },
        }
    }

    /// The importance collector's feed over the rows the down reads: for each distinct expert, the column
    /// sums of squares of its slots' combines (the rows in `gu`, in column order, in f32) added to the
    /// call's tap under the down stack's own name, with the expert's number of rows. One dispatch over the
    /// plan's experts, so an expert's rows are one worker's and the sums never depend on how the pool split
    /// the call; the combines are formed again here, before any input scaling, because the combine pass
    /// that follows quantizes them in place. Nothing, no dispatch and no lock, for a call without a tap.
    fn sum_squares(&self, gu: &[f32]) -> Result<(), crate::ModelError> {
        let Some(tap) = self.tap else {
            return Ok(());
        };
        let n = self.plan.n();
        if n == 0 {
            return Ok(());
        }
        let down = &self.sources[2];
        let stack = tap.stack(down.name, down.n_expert, self.gate.n)?;
        let rows = CombineRows {
            plan: self.plan,
            gu,
            ff: self.gate.n,
            form: self.form,
        };
        threads::pool().for_each_chunk(n, |experts| {
            TAP_BUF.with(|b| {
                let mut b = b.borrow_mut();
                if b.len() < 2 * rows.ff {
                    b.resize(2 * rows.ff, 0.0);
                }
                let (par, acc) = b[..2 * rows.ff].split_at_mut(rows.ff);
                for d in experts {
                    acc.fill(0.0);
                    for q in rows.plan.off[d]..rows.plan.off[d + 1] {
                        rows.fill(d, q, par);
                        for (a, &v) in acc.iter_mut().zip(par.iter()) {
                            *a += v * v;
                        }
                    }
                    stack.add(
                        rows.plan.ids[d],
                        rows.plan.off[d + 1] - rows.plan.off[d],
                        acc,
                    );
                }
            });
        });
        Ok(())
    }

    /// Every slot's combine, quantized in the down's encoding into `qc`, one
    /// dispatch over the slots.
    fn combine(&self, gu: &[f32], qc: &mut [u8]) {
        let src = self.combines(gu, qc);
        // SAFETY (construction site): `qc` holds the plan's slots in the down's
        // encoding (`run`'s `room`), borrowed for the whole dispatch; each
        // participant writes only the slots of its own chunk of `0..slots`, the
        // chunks partition them, and the join publishes the writes.
        threads::pool().for_each_chunk(self.plan.slots(), |qs| {
            let Some(q0) = qs.clone().next() else {
                return;
            };
            let mut d = self.plan.off.partition_point(|&o| o <= q0) - 1;
            for q in qs {
                d = self.plan.expert_at(q, d);
                // SAFETY: slot `q` is in this participant's chunk — see the construction site.
                unsafe { src.slot(d, q) };
            }
        });
    }

    /// Every expert's down rows over its combines, into `store`, one
    /// dispatch. With `claims` — the scratch's claim states — each expert's
    /// combines are the dispatch's first work, from `gu` into `qc`; without,
    /// `qc` holds them. Returns the longest claim pass at level >= 1.
    fn down(
        &self,
        gu: &[f32],
        qc: &mut [u8],
        store: &mut [f32],
        claims: Option<&mut [std::sync::atomic::AtomicU8]>,
        lvl: u8,
    ) -> Result<u64, crate::ModelError> {
        let n = self.plan.n();
        let claim = claims.is_some();
        let states: &[std::sync::atomic::AtomicU8] = match claims {
            Some(states) => {
                assert!(
                    n <= states.len(),
                    "host union: {n} experts past the scratch's {} claim states",
                    states.len()
                );
                for s in &mut states[..n] {
                    *s.get_mut() = SLOT_TODO;
                }
                &states[..n]
            }
            None => &[],
        };
        let src = self.combines(gu, qc);
        let claims = CombineClaims {
            src,
            next: CounterLine::new(),
            states,
            claim_ns: std::sync::atomic::AtomicU64::new(0),
        };
        // SAFETY (construction site, referenced by every access): the slabs are
        // the caller's, borrowed for the whole dispatch, each holding the plan's
        // slots (`run`'s `room`). A pair writes only its expert's store slots,
        // rows of its own blocks of the lane walk, which partitions them; an
        // expert's combines are complete before its rows read them — the
        // combine dispatch joined, or its claim observed DONE — and each claim
        // writes its expert's slots alone.
        let set = UnionRows {
            pass: UnionPass::Down,
            plan: self.plan,
            stacks: [self.down, self.down],
            sources: [self.sources[2], self.sources[2]],
            inputs: [src.qc, src.qc],
            x_cols: 0,
            out: SharedOut(store.as_mut_ptr()),
            claims: if claim {
                UnionClaims::Combine(&claims)
            } else {
                UnionClaims::None
            },
            lanes: self.lanes(&[self.down]),
        };
        let mut pacc = profile::CallAcc::new();
        let t0 = if lvl > 0 { Some(Instant::now()) } else { None };
        run_row_pool(&set, lvl, &mut pacc, true, self.spread)?;
        if let Some(scales) = self.scales {
            rescale_rows(store, self.down.n, scales);
        }
        let claim_ns = claims.claim_ns.into_inner();
        if let Some(t0) = t0 {
            let wall = t0.elapsed().as_nanos() as u64;
            record_union_rows(
                "host_down",
                &[self.down],
                self.plan.n(),
                wall.saturating_sub(claim_ns),
                &pacc,
            );
        }
        Ok(claim_ns)
    }

    /// Every column's sum from `store` straight into its column of `out`
    /// ([`UnionPlanView::sum_col`]): on the caller up to
    /// [`UNION_INLINE_COLS`] columns, else one dispatch over the columns.
    /// Returns whether it dispatched.
    fn sum(&self, store: &[f32], lists: &[&[(u32, f32)]], out: &mut [f32]) -> bool {
        self.sum_at(self.plan.off, store, lists, out)
    }

    /// [`UnionCall::sum`] over a `store` that holds expert `d`'s slots from
    /// slot `slot[d]` on ([`UnionPlanView::sum_col`]).
    fn sum_at(
        &self,
        slot: &[usize],
        store: &[f32],
        lists: &[&[(u32, f32)]],
        out: &mut [f32],
    ) -> bool {
        let (cols, embd) = (self.x.ne1(), self.down.n);
        if cols <= UNION_INLINE_COLS {
            for (j, o) in out.chunks_exact_mut(embd).enumerate() {
                self.plan.sum_col(slot, store, lists[j], self.post, j, o);
            }
            return false;
        }
        // SAFETY (construction site): `out` holds `cols` columns of `embd`
        // cells (`run`'s assert), borrowed for the whole dispatch; each
        // participant writes only the columns of its own chunk of `0..cols`,
        // the chunks partition them, and the join publishes the writes.
        let out = SharedOut(out.as_mut_ptr());
        threads::pool().for_each_chunk(cols, |js| {
            for j in js {
                // SAFETY: the method's contract — column `j` is in this
                // participant's chunk, inside `out` (see the construction site).
                let o = unsafe { out.cells_mut(j * embd, embd) };
                self.plan.sum_col(slot, store, lists[j], self.post, j, o);
            }
        });
        true
    }
}

/// Rescale each row `r` of `store` (`width` floats per row) by `scales[r]`,
/// skipping unit scales. Parallelizes once there are more than 16 rows and at
/// least 16,384 floats (64 KiB) so the thread-pool dispatch pays off over a
/// single-threaded scan.
fn rescale_rows(store: &mut [f32], width: usize, scales: &[std::sync::atomic::AtomicU32]) {
    let n_rows = (store.len() / width).min(scales.len());
    if n_rows > 16 && store.len() >= 16_384 {
        // SAFETY: `store` holds at least `n_rows * width` cells borrowed for
        // the dispatch; each participant rescales disjoint rows `rs`, and the
        // join publishes every write.
        let out = SharedOut(store.as_mut_ptr());
        threads::pool().for_each_chunk(n_rows, |rs| {
            for r in rs {
                let scale = f32::from_bits(scales[r].load(std::sync::atomic::Ordering::Relaxed));
                if scale != 1.0 {
                    // SAFETY: row `r` is inside `rs`, disjoint across workers.
                    let row = unsafe { out.cells_mut(r * width, width) };
                    for v in row {
                        *v *= scale;
                    }
                }
            }
        });
    } else {
        for (row, scale) in store.chunks_exact_mut(width).zip(scales) {
            let scale = f32::from_bits(scale.load(std::sync::atomic::Ordering::Relaxed));
            if scale != 1.0 {
                for v in row {
                    *v *= scale;
                }
            }
        }
    }
}

/// The single-pair dispatch `matmul_q` rides: one weight, one input, no
/// per-call `Vec`s — the quantization buffer off the thread pool, the one
/// `PairWork` inline. Same row loop, same `batch_shape` contract, same
/// profiler row as the batch shape; only the bookkeeping is narrower. The
/// decode shape (one column) defers its quantization into the row dispatch
/// like every other group.
fn matmul_q_one(
    site: &'static str,
    gguf: &Gguf,
    w: &TensorInfo,
    x: &Tensor2,
) -> Result<Tensor2, crate::ModelError> {
    let Some((_, n, _)) = batch_shape(std::slice::from_ref(&w), std::slice::from_ref(&x))? else {
        unreachable!("a one-pair batch is not empty")
    };
    let mut out = Tensor2::scratch(n, x.ne1);
    matmul_q_one_into(site, gguf, w, x, &mut out)?;
    Ok(out)
}

fn matmul_q_one_into(
    site: &'static str,
    gguf: &Gguf,
    w: &TensorInfo,
    x: &Tensor2,
    out: &mut Tensor2,
) -> Result<(), crate::ModelError> {
    let Some((k, n, ty)) = batch_shape(std::slice::from_ref(&w), std::slice::from_ref(&x))? else {
        unreachable!("a one-pair batch is not empty")
    };
    if out.ne0 != n || out.ne1 != x.ne1 || out.data.len() != n * x.ne1 {
        return Err(crate::ModelError::Shape {
            what: "matmul_q_into out",
            want_ne0: n,
            want_ne1: x.ne1,
            got_ne0: out.ne0,
            got_ne1: out.ne1,
        });
    }
    // Profiler hook: level 0 one compare, level 1 one `Instant` pair, level 2
    // two more per row, none touching the arithmetic; chunks merge into one
    // `CallAcc`, so `record` fires once per call.
    let lvl = profile::level();
    let mut pacc = profile::CallAcc::new();
    let t_call = if lvl > 0 { Some(Instant::now()) } else { None };
    // A header of a one-file model carries no tensor scale (see `unscaled`).
    if ty.reads_scale() {
        return Err(unscaled(w));
    }
    let bytes = gguf.data(w)?;
    let row_bytes = bytes.len() / n;
    let fused = qdot::fuses(ty, k);
    let cb = if fused {
        Some(qdot::col_bytes(ty, k))
    } else {
        // The scalar path quantizes into the weight type's activation format;
        // a type without one is refused here, before any column exists.
        gguf::activation_format(ty)?;
        None
    };

    let mut slots: Flex<QuantSlot> = Flex::new();
    slots.push(QuantSlot {
        x: SlotBlock::Input(x.view()),
        ty,
        k,
        cb,
        swiglu: None,
        produced: false,
        pre: None,
    });
    let mut slot_of: Flex<usize> = Flex::new();
    slot_of.push(0);
    let mut cols_of: Flex<Option<&[usize]>> = Flex::new();
    cols_of.push(None);
    let mut bytes_f: Flex<MatrixBytes> = Flex::new();
    bytes_f.push(MatrixBytes {
        rows: bytes,
        scale_plane: &[],
    });
    let mut meta: Flex<PairMeta> = Flex::new();
    meta.push(PairMeta {
        ty,
        k,
        n,
        row_bytes,
        layout: RowLayout::Rows,
        scale: 1.0,
    });
    // SAFETY: the construction-site argument in `run_group`'s pair build —
    // one pair, the whole row split, the join publishes the writes.
    run_group(
        &slots,
        &PairMap {
            slot_of: &slot_of,
            cols_of: &cols_of,
        },
        &bytes_f,
        &meta,
        std::slice::from_mut(out),
        lvl,
        &mut pacc,
        Arm {
            defer_cols: defer_quant().then_some(1),
            tile_lanes: false,
            lanes: Lanes::Flat,
        },
    )?;

    if let Some(t_call) = t_call {
        profile::record(
            site,
            ty,
            n as u64,
            k as u64 * n as u64,
            bytes.len() as u64,
            t_call.elapsed().as_nanos() as u64,
            &pacc,
        );
    }
    Ok(())
}

/// `matmul_q_one` for a one-column input, on the calling thread, no pool
/// dispatch: the fused attention round calls it from inside one pool row,
/// where a nested dispatch would idle every worker for a barrier per head.
/// This is the `ne1 = 1` shape of `PairWork::compute_rows` — same `fused`
/// decision, same `quantize_col`/`quantize_activations` encoder into the
/// same recycled poisoned buffers, same per-row op order — so the values are
/// those of a one-column `matmul_q` and only WHICH thread computes them
/// changes (`tests/attn.rs` pins the bit identity end to end).
pub(crate) fn matvec_q_local(
    gguf: &Gguf,
    w: &TensorInfo,
    x_col: &[f32],
    out: &mut [f32],
) -> Result<(), crate::ModelError> {
    let k = w.dims.first().copied().unwrap_or(0) as usize;
    let n = if w.dims.len() > 1 {
        w.dims[1] as usize
    } else {
        1
    };
    let ty = w.ty;
    if x_col.len() != k {
        return Err(crate::ModelError::Shape {
            what: "matmul_q input",
            want_ne0: k,
            want_ne1: 1,
            got_ne0: x_col.len(),
            got_ne1: 1,
        });
    }
    if out.len() != n {
        return Err(crate::ModelError::Shape {
            what: "matvec_q out",
            want_ne0: n,
            want_ne1: 1,
            got_ne0: out.len(),
            got_ne1: 1,
        });
    }
    // A header of a one-file model carries no tensor scale (see `unscaled`).
    if ty.reads_scale() {
        return Err(unscaled(w));
    }
    let bytes = gguf.data(w)?;
    let row_bytes = bytes.len() / n;
    let fused = qdot::fuses(ty, k);
    if fused {
        // The QuantCols::new contract: recycled byte buffer, poisoned under
        // BLOOMERY_POISON, one `quantize_col` writing the whole column.
        let mut buf = take_u8(qdot::col_bytes(ty, k));
        if poison() {
            buf.fill(0xA5);
        }
        qdot::quantize_col(ty, x_col, &mut buf);
        qdot::dot_rows_cols(ty, bytes, row_bytes, &[&buf], k, 1.0, &mut [out])?;
        give_u8(buf);
    } else {
        let mut qbuf = take_f32(k);
        if poison() {
            qbuf.fill(f32::NAN);
        }
        quantize_activations(ty, x_col, &mut qbuf)?;
        if ty == GgmlType::F32 && qdot::dot_f32_rows(bytes, row_bytes, &qbuf[..k], 1.0, out) {
            give_f32(qbuf);
            return Ok(());
        }
        ROW_BUF.with(|cell| -> Result<(), crate::ModelError> {
            let mut scratch = cell.borrow_mut();
            if scratch.len() < k {
                scratch.resize(k, 0.0);
            }
            let row = &mut scratch[..k];
            for r in 0..n {
                let src = &bytes[r * row_bytes..(r + 1) * row_bytes];
                if ty == GgmlType::F32
                    && let Some(v) = qdot::dot_f32(src, &qbuf[..k])
                {
                    out[r] = v;
                    continue;
                }
                // Weight side: dequant_row, or the byte walk in its place for F32 rows.
                if ty == GgmlType::F32 {
                    let (words, _) = src.as_chunks::<4>();
                    let words = &words[..row.len()];
                    for (v, w) in row.iter_mut().zip(words) {
                        *v = f32::from_le_bytes(*w);
                    }
                } else {
                    dequant_row(ty, src, row)?;
                }
                let xc = &qbuf[..k];
                let mut a = 0.0f32;
                for i in 0..k {
                    a += row[i] * xc[i];
                }
                out[r] = a;
            }
            Ok(())
        })?;
        give_f32(qbuf);
    }
    Ok(())
}

/// Quantization slots the most recent `matmul_q_multi` call built — the
/// sharing rule's observable for `tests/ops.rs`: pairs over one input with
/// one encoding must collapse to a single slot, pairs whose encodings differ
/// must not.
static LAST_QUANT_SLOTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The reading side of [`LAST_QUANT_SLOTS`].
#[doc(hidden)]
pub fn last_quant_slots() -> usize {
    LAST_QUANT_SLOTS.load(std::sync::atomic::Ordering::Relaxed)
}

/// One pool dispatch over the concatenated rows of every `(W_i, x_i)` pair —
/// heterogeneous: each pair carries its own type, `k`, `n` and row bytes, and
/// the lanes balance weight bytes. `site` names the profiler row;
/// [`matmul_q_batch`] is the homogeneous front (`batch_shape` checked first)
/// and [`matmul_q_group`] the heterogeneous one.
fn matmul_q_multi(
    site: &'static str,
    gguf: &Gguf,
    ws: &[&TensorInfo],
    xs: &[&Tensor2],
) -> Result<Vec<Tensor2>, crate::ModelError> {
    let (mut outs, mut pars) = (Vec::new(), Vec::new());
    group_core(
        Weights::File(gguf, ws),
        Inputs::Ready(xs),
        Dest::Alloc {
            site,
            outs: &mut outs,
            pars: &mut pars,
        },
        Entry::Plain,
        Lanes::Flat,
    )?;
    Ok(outs)
}

// ------------------------------------------------------------------- warm

/// Bytes of a cache line.
const LINE: usize = 64;

/// Lines of a 4 KB page: a warm walk's paced load is the first of each.
const PAGE_LINES: usize = 4096 / LINE;

/// Lines a warm walk touches between two looks at its stop.
const STOP_POLL_LINES: usize = 16;

/// One matrix a warm routine fills into the CCDs' L3s: its bytes, and the
/// units — its rows, or its r8 groups of rows — of the row pass that reads it
/// (`n / grain`, [`ExpertStack::units`]). A matrix is split over CCDs by
/// [`CcdMap::span`] of `units`, the rule the pass cuts its walk by
/// ([`Lanes::Ccd`]), so the CCD that computes a unit is the CCD that warms
/// its bytes — for the pass of a call of at most [`DEFER_MAX_COLS`] columns,
/// the step legs'. A wider union call runs row-lane passes whose unit is a
/// group of [`qdot::LANE_ROWS`] rows, so its CCD cut falls on other rows than
/// these units' when the two grains differ: the warm still fills the bytes, in
/// some rows of another CCD's L3 than the one that computes them.
#[derive(Clone, Copy, Debug)]
pub struct WarmSpan<'a> {
    pub bytes: &'a [u8],
    pub units: usize,
}

/// What one participant's [`warm_share`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WarmDone {
    /// Bytes of the matrices its walk reached, each line counted for the bytes
    /// of it that lie in its matrix.
    pub bytes: u64,
    /// Whether the stop cut the walk short.
    pub cut: bool,
}

/// The cache lines participant `t` warms of `span`: absolute line numbers
/// (address / 64), each line of the matrix exactly once over every
/// participant. A line belongs to the share that holds its first byte inside
/// the matrix; CCD `c`'s bytes are its span of units, and its participants
/// split the lines of them by rank ([`threads::chunk_bounds`]).
fn warm_lines(span: WarmSpan<'_>, map: &CcdMap, t: usize) -> Range<usize> {
    let WarmSpan { bytes, units } = span;
    if units == 0 || bytes.is_empty() {
        return 0..0;
    }
    assert!(
        bytes.len().is_multiple_of(units),
        "a warm span's {} bytes are not whole units of {units}",
        bytes.len()
    );
    let (c, rank) = (map.ccd_of(t), map.rank_of(t));
    let row = bytes.len() / units;
    let units_of_c = map.span(units, c);
    let (b0, b1) = (units_of_c.start * row, units_of_c.end * row);
    if b0 == b1 {
        return 0..0;
    }
    // The first line of the matrix holds its first byte whatever its
    // alignment; every later share starts at the first line that begins
    // inside its bytes.
    let base = bytes.as_ptr() as usize;
    let lo = if b0 == 0 {
        base / LINE
    } else {
        (base + b0).div_ceil(LINE)
    };
    let hi = (base + b1).div_ceil(LINE);
    let (from, to) = threads::chunk_bounds(hi.saturating_sub(lo), map.width(c), rank);
    lo + from..lo + to
}

/// Participant `t`'s walk of its share of `spans`, in order, calling
/// `touch(bytes, offset, paced)` once for the first byte of each line it owns
/// that lies in its matrix: `paced` is the first line of its share in a 4 KB
/// page, the others follow it without waiting. `stop` is looked at before
/// every 16th line, so a walk ends within 16 lines of the stop.
fn warm_walk(
    spans: &[WarmSpan<'_>],
    map: &CcdMap,
    t: usize,
    stop: impl Fn() -> bool,
    touch: &mut impl FnMut(&[u8], usize, bool),
) -> WarmDone {
    let mut done = WarmDone::default();
    let mut lines = 0usize;
    for &span in spans {
        let base = span.bytes.as_ptr() as usize;
        let mine = warm_lines(span, map, t);
        let first = mine.start;
        for l in mine {
            if lines.is_multiple_of(STOP_POLL_LINES) && stop() {
                done.cut = true;
                return done;
            }
            lines += 1;
            let at = (l * LINE).max(base) - base;
            let end = ((l + 1) * LINE).min(base + span.bytes.len()) - base;
            touch(span.bytes, at, l == first || l.is_multiple_of(PAGE_LINES));
            done.bytes += (end - at) as u64;
        }
    }
    done
}

/// One line of a warm walk: a paced line is read, a demand load the walk's
/// later lines are issued behind, so the issue rate follows the memory's fill
/// rate within the core's reorder window instead of running past it; every
/// other line of its page is prefetched into the cache the reads fill, with no
/// load to wait for. An `off` outside `bytes` is an index panic.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn warm_touch(bytes: &[u8], off: usize, paced: bool) {
    let line = &bytes[off];
    if paced {
        std::hint::black_box(*line);
    } else {
        // SAFETY: a prefetch of the address of `line`, a byte of the matrix,
        // which reads nothing into the program.
        unsafe {
            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                std::ptr::from_ref(line).cast::<i8>(),
            );
        }
    }
}

/// Off x86_64 every line of a warm walk is a read: the prefetch is x86's.
#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
fn warm_touch(bytes: &[u8], off: usize, _: bool) {
    std::hint::black_box(bytes[off]);
}

/// Participant `t`'s share of a warm of `spans`, in priority order: of each
/// matrix, the lines of its rank's share of CCD `ccd_of(t)`'s span ([`CcdMap`]),
/// so the lines land in the L3 of the CCD whose participants compute those
/// rows ([`Lanes::Ccd`]). Paced: the first line of each 4 KB page is a demand
/// load, the page's other lines prefetched behind it, so the walk issues at the
/// memory's fill rate within the core's reorder window instead of past it.
/// `stop` is looked at before every 16th line (a flag the go sets, say); the
/// walk then ends and says so. A walk writes nothing and takes no lock.
pub fn warm_share(
    spans: &[WarmSpan<'_>],
    map: &CcdMap,
    t: usize,
    stop: impl Fn() -> bool,
) -> WarmDone {
    warm_walk(spans, map, t, stop, &mut warm_touch)
}

#[cfg(test)]
mod tests {

    /// `relu2_clamp_into` is Mistral 5's `clamped_relu2` (the host reference's) within 1e-6 of the value, the
    /// clamp bites past the scale and a negative input is 0; a non-finite input panics by name.
    /// PIN(2026-12-23): it was bit for bit while both called libm's `tanhf`. The combine runs
    /// `qdot::tanh` now: 3 ulp of its own and libm's 2.5 at most, twice through the square, is 6.6e-7 [derived];
    /// the reference's own test against its frozen values holds the same 1e-6.
    #[test]
    fn relu2_clamp_is_the_reference_clamp() {
        let up = [-40.0f32, -1.5, 0.0, 0.25, 3.0, 15.9, 16.0, 40.0, 1.0e4];
        let mut out = [0.0f32; 9];
        super::relu2_clamp_into(&up, 16.0, &mut out);
        for (o, u) in out.iter().zip(up) {
            let want = crate::arch::mistral5::moe::clamped_relu2(u, 16.0);
            assert!((o - want).abs() <= 1e-6 * want, "{u}: {o} vs {want}");
        }
        assert_eq!(out[0], 0.0);
        assert!(out[8] <= 256.0 && out[8] > 255.0, "{}", out[8]);
        let bad = std::panic::catch_unwind(|| {
            let mut o = [0.0f32; 1];
            super::relu2_clamp_into(&[f32::NAN], 16.0, &mut o);
        });
        assert!(bad.is_err());
    }
    use super::{
        ExpertStack, GatedJoin, GroupInput, PostNorm, RowLayout, Tensor2, UnionCall, UnionPlanView,
        UnionStack, Weight, first_non_finite_col, matmul_q, matmul_q_group, matmul_q_group_into,
        matmul_q_group_swiglu, matvec_q_local, parse_steal, rsqrt_mean_sq, tile_cost_of,
        tile_units, unit_tile_cost,
    };
    use gguf::{GgmlType, Gguf};

    /// The host's SiTU combine is the card's rule at its own betas: `beta · tanh(g / beta) ·
    /// σ(g) · lb · tanh(u / lb)` against the f64 reference over the gate's and the up's whole
    /// useful range, each value within 1e-5 relative (the host's tanh and the device's differ by
    /// ulps, so the contract between them is a relative error, not bits); an infinity or a NaN in
    /// either input is refused by name where the rule would write a finite value. The tolerance is
    /// ten times the rule's own f32 rounding: about 8 ulp (2⁻²³ each) over the four scalings, the
    /// two tanh, ik's exponential, the add and the divide, and the two products, under 1e-6.
    /// Mutants: the gate scaled by the up's beta, and the check of the inputs left out.
    #[test]
    fn the_host_situ_combine_is_the_rule_at_its_betas() {
        use super::ExpertForm;
        let (beta, lb) = (8.0f32, 25.0f32);
        let n = 1024;
        let gate: Vec<f32> = (0..n).map(|i| (i as f32 - 512.0) * 0.07).collect();
        let up: Vec<f32> = (0..n)
            .map(|i| ((i * 37 % n) as f32 - 512.0) * 0.1)
            .collect();
        let mut out = vec![0f32; n];
        ExpertForm::Situ {
            beta,
            linear_beta: lb,
        }
        .combine_into(&gate, &up, &mut out);
        for ((&g, &u), &o) in gate.iter().zip(&up).zip(&out) {
            let (g, u) = (f64::from(g), f64::from(u));
            let (b, l) = (f64::from(beta), f64::from(lb));
            let want = b * (g / b).tanh() * (1.0 / (1.0 + (-g).exp())) * (l * (u / l).tanh());
            let err = (f64::from(o) - want).abs();
            assert!(
                err <= 1e-5 * want.abs() + 1e-30,
                "g {g}, u {u}: {o} against {want}"
            );
        }
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for in_up in [false, true] {
                let (mut g, mut u) = (gate.clone(), up.clone());
                *(if in_up { &mut u } else { &mut g })
                    .last_mut()
                    .expect("a value") = bad;
                let caught = std::panic::catch_unwind(|| {
                    super::situ_into(&g, &u, beta, lb, &mut vec![0f32; n]);
                });
                let msg = caught
                    .expect_err("a non-finite sum is refused")
                    .downcast::<String>()
                    .expect("a formatted message");
                assert!(msg.starts_with("situ: non-finite"), "{msg}");
            }
        }
    }

    #[test]
    fn expert_range_protection_preserves_values_and_bounds_large_activated_inputs() {
        use super::ExpertInput;
        for peak in [0.0f32, 1024.0, 1024.125, 2048.0, 2048.25, 1.0e8] {
            let original = [peak, -peak * 0.5, peak * 0.25];
            let mut direct = original;
            assert_eq!(ExpertInput::Direct.protect(&mut direct), 1.0);
            assert_eq!(direct, original);
            let mut protected = original;
            let scale = ExpertInput::AmaxF16.protect(&mut protected);
            assert!(
                protected
                    .iter()
                    .all(|v| v.abs() <= 1024.0 * (1.0 + 4.0 * f32::EPSILON))
            );
            if peak <= 1024.0 {
                assert_eq!(scale, 1.0);
                assert_eq!(protected, original);
            } else {
                assert!(scale > 1.0);
                for (actual, expected) in protected.into_iter().zip(original) {
                    assert!(
                        (actual * scale - expected).abs() <= expected.abs() * 2.0 * f32::EPSILON
                    );
                }
            }
        }
    }

    /// A GGUF v3 file holding one `[k, 2]` tensor `w` of type `ty` over zero bytes —
    /// the least the strict reader opens.
    fn one_tensor_file(ty: GgmlType, k: usize) -> std::path::PathBuf {
        let (k, rows) = (k as u64, 2u64);
        let bytes = ty.type_size().unwrap() * (k / ty.blck_size().unwrap()) * rows;
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes()); // tensors
        b.extend_from_slice(&0u64.to_le_bytes()); // metadata pairs
        b.extend_from_slice(&1u64.to_le_bytes());
        b.push(b'w');
        b.extend_from_slice(&2u32.to_le_bytes());
        b.extend_from_slice(&k.to_le_bytes());
        b.extend_from_slice(&rows.to_le_bytes());
        b.extend_from_slice(&ty.as_u32().to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes()); // offset
        b.resize(b.len().div_ceil(32) * 32 + bytes as usize, 0);
        let path =
            std::env::temp_dir().join(format!("bloomery-ops-{}-{ty}.gguf", std::process::id()));
        std::fs::write(&path, b).unwrap();
        path
    }

    fn refusal<T>(r: Result<T, crate::ModelError>) -> String {
        match r {
            Ok(_) => panic!("a CPU matmul over this weight type must be refused"),
            Err(e) => e.to_string(),
        }
    }

    /// `n` rows of `k` values of `ty` over finite bytes: a Q8_0 block's f16
    /// scale 2^-4 and varied codes, f32 or f16 values from a short cycle.
    fn finite_rows(ty: GgmlType, k: usize, n: usize) -> Vec<u8> {
        let f16 = [0x3C00u16, 0xB800, 0x3400, 0xBC00, 0x4000, 0x3800];
        let f32s = [1.0f32, -0.5, 0.25, -2.0, 0.75, 3.0];
        match ty {
            GgmlType::Q8_0 => (0..n * k / 32)
                .flat_map(|b| {
                    let codes = (0..32).map(move |i| ((b * 7 + i * 5) % 41) as i8 - 20);
                    0x2C00u16
                        .to_le_bytes()
                        .into_iter()
                        .chain(codes.map(|c| c as u8))
                })
                .collect(),
            GgmlType::F16 => (0..n * k)
                .flat_map(|i| f16[i % f16.len()].to_le_bytes())
                .collect(),
            GgmlType::F32 => (0..n * k)
                .flat_map(|i| f32s[i % f32s.len()].to_le_bytes())
                .collect(),
            other => panic!("no finite rows for {other}"),
        }
    }

    /// The pair's tensor scale multiplies every cell the rows arm writes,
    /// once, after the dot, in each of its write sites: a fused row against
    /// one column and against a tile of columns (Q8_0), an f32 row against
    /// f32 columns (F32) and the dequantized row (F16). A scale of 1 leaves
    /// the cell's bits, and a power of two moves them exactly, so each cell at
    /// scale `s` is the cell at scale 1 times `s`, bit for bit.
    #[test]
    fn a_rows_pair_is_multiplied_by_its_tensor_scale_in_every_write_site() {
        for (ty, k) in [
            (GgmlType::Q8_0, 64),
            (GgmlType::F32, 32),
            (GgmlType::F16, 32),
        ] {
            let n = 5;
            let bytes = finite_rows(ty, k, n);
            for cols in [1usize, 3] {
                let x = Tensor2::from_vec(
                    k,
                    cols,
                    (0..k * cols)
                        .map(|i| (i % 13) as f32 / 13.0 - 0.4)
                        .collect(),
                );
                let run = |scale: f32| {
                    let w = Weight {
                        ty,
                        k,
                        n,
                        bytes: &bytes,
                        scale_plane: &[],
                        layout: RowLayout::Rows,
                        scale,
                    };
                    let mut out = [Tensor2::zeros(n, cols)];
                    matmul_q_group_into("test", &[w], &[&x], &mut out).unwrap();
                    out[0].data.clone()
                };
                let base = run(1.0);
                assert!(
                    base.iter().any(|v| v.abs() > 1e-3),
                    "{ty} {cols} columns: the cells are not all zero"
                );
                for scale in [0.5f32, 4.0] {
                    let want: Vec<u32> = base.iter().map(|v| (v * scale).to_bits()).collect();
                    let got: Vec<u32> = run(scale).iter().map(|v| v.to_bits()).collect();
                    assert_eq!(got, want, "{ty} {cols} columns at scale {scale}");
                }
            }
        }
    }

    /// A type that reads a tensor scale ([`GgmlType::reads_scale`]) is dotted at
    /// it or not at all: every entry that takes a header of a one-file model,
    /// which carries no scale, refuses such a tensor by name — the tensor, its
    /// type and its scale — before qdot is asked for a kernel, instead of
    /// running the dot unscaled. Over zero bytes an unscaled dot would be 0,
    /// so the refusal is the only thing that tells. The headers are the file's
    /// NVFP4 tensor and the same header given each of bloomery's own scale
    /// types, which a located split's shards carry.
    #[test]
    fn a_header_of_a_scale_reading_type_is_refused_by_every_entry_that_carries_no_scale() {
        let path = one_tensor_file(GgmlType::NVFP4, 64);
        let g = Gguf::open(&path).unwrap();
        let file_header = g.find("w").unwrap();
        let x = Tensor2::zeros(64, 1);
        let mut out = [0.0f32; 2];
        for ty in [GgmlType::NVFP4, GgmlType::NVFP4_ROWS, GgmlType::F8E4M3_ROWS] {
            assert!(ty.reads_scale());
            let mut header = file_header.clone();
            header.ty = ty;
            let w = &header;
            let errors = [
                ("matmul_q", refusal(matmul_q(&g, w, &x))),
                ("matmul_q_group", refusal(matmul_q_group(&g, &[w], &[&x]))),
                (
                    "matmul_q_group_swiglu",
                    refusal(matmul_q_group_swiglu(&g, &[w], &[GroupInput::Ready(&x)])),
                ),
                (
                    "matvec_q_local",
                    refusal(matvec_q_local(&g, w, x.col(0), &mut out)),
                ),
                ("Weight::in_file", refusal(Weight::in_file(&g, w))),
            ];
            for (entry, e) in &errors {
                assert!(
                    e.contains('w') && e.contains(&ty.to_string()) && e.contains("tensor scale"),
                    "{entry} over {ty}: the refusal names the tensor, the type and its scale, got {e:?}"
                );
            }
        }
        std::fs::remove_file(&path).unwrap();
    }

    /// No CPU matmul takes a BF16 weight: every entry that reaches the scalar arm of the
    /// fused decision refuses it with an error naming the type, instead of running it
    /// against f32 activations. A Q8_0 or Q2_0 weight takes the fused arm in every entry
    /// alike (`qdot::fuses`, the Q8_0 x q8_2_x4 and Q2_0 x q8_0 kernels): over zero bytes
    /// every output is 0.
    // PIN(2026-09-27): Q8_0 moved from the refusals to the fused arm — qdot fuses Q8_0 (q8qdot).
    // PIN(2026-10-12): Q2_0 joins the fused arm: qdot fuses Q2_0 against mainline's q8_0 column.
    #[test]
    fn matmul_refuses_weight_types_without_an_activation_format() {
        let ty = GgmlType::BF16;
        let path = one_tensor_file(ty, 32);
        let g = Gguf::open(&path).unwrap();
        let w = g.find("w").unwrap();
        let x = Tensor2::zeros(32, 1);
        let mut out = [0.0f32; 2];
        let errors = [
            refusal(matmul_q(&g, w, &x)),
            refusal(matmul_q_group(&g, &[w], &[&x])),
            refusal(matmul_q_group_swiglu(&g, &[w], &[GroupInput::Ready(&x)])),
            refusal(matvec_q_local(&g, w, x.col(0), &mut out)),
        ];
        for e in &errors {
            assert!(
                e.contains(&ty.to_string()),
                "{ty}: the refusal must name the type, got {e:?}"
            );
        }
        std::fs::remove_file(&path).unwrap();

        for (ty, k) in [(GgmlType::Q8_0, 32), (GgmlType::Q2_0, 64)] {
            assert!(qdot::fuses(ty, k), "{ty}: qdot fuses a {k}-value row");
            let path = one_tensor_file(ty, k);
            let g = Gguf::open(&path).unwrap();
            let w = g.find("w").unwrap();
            let x = Tensor2::zeros(k, 1);
            let fused = |r: Result<Tensor2, crate::ModelError>, entry: &str| {
                let y =
                    r.unwrap_or_else(|e| panic!("{ty}: {entry} must take the fused arm, got {e}"));
                assert_eq!(
                    (y.ne0, y.ne1, y.data.as_slice()),
                    (2, 1, &[0.0f32; 2][..]),
                    "{ty}: {entry}"
                );
            };
            fused(matmul_q(&g, w, &x), "matmul_q");
            fused(
                matmul_q_group(&g, &[w], &[&x]).map(|mut v| v.remove(0)),
                "matmul_q_group",
            );
            fused(
                matmul_q_group_swiglu(&g, &[w], &[GroupInput::Ready(&x)])
                    .map(|(mut v, _)| v.remove(0)),
                "matmul_q_group_swiglu",
            );
            out = [f32::NAN; 2];
            matvec_q_local(&g, w, x.col(0), &mut out).unwrap_or_else(|e| {
                panic!("{ty}: matvec_q_local must take the fused arm, got {e}")
            });
            assert_eq!(out, [0.0f32; 2], "{ty}: matvec_q_local");
            std::fs::remove_file(&path).unwrap();
        }
    }

    /// A column-mapped input's output has one column per listed column, a
    /// repeat included, and a listed column past the block is refused by
    /// name before any byte is read — never clamped to the last column.
    #[test]
    fn cols_input_shapes_its_output_and_refuses_a_column_past_the_block() {
        let path = one_tensor_file(GgmlType::F32, 32);
        let g = Gguf::open(&path).unwrap();
        let w = g.find("w").unwrap();
        let x = Tensor2::zeros(32, 2);
        let (outs, pars) =
            matmul_q_group_swiglu(&g, &[w], &[GroupInput::Cols(x.view(), &[1, 0, 1])]).unwrap();
        assert_eq!(
            (outs[0].ne0, outs[0].ne1),
            (2, 3),
            "one output column per listed column"
        );
        assert!(
            pars.is_empty(),
            "a column-mapped input is the caller's block"
        );
        let e = refusal(matmul_q_group_swiglu(
            &g,
            &[w],
            &[GroupInput::Cols(x.view(), &[0, 2])],
        ));
        assert!(
            e.contains("past the block") && e.contains("got [32, 2]"),
            "the refusal names the column, got {e:?}"
        );
        std::fs::remove_file(&path).unwrap();
    }

    /// The steal lever reads unset as its default and a usable value as
    /// itself; anything else panics by name — never a quiet default.
    #[test]
    fn steal_levers_refuse_an_unusable_value_by_name() {
        assert!(parse_steal(None) && parse_steal(Some("1")) && !parse_steal(Some(" 0 ")));
        let refusal = |f: fn()| {
            let e = std::panic::catch_unwind(f).expect_err("an unusable lever value must panic");
            e.downcast_ref::<String>()
                .cloned()
                .unwrap_or_else(|| "a panic without a message".to_string())
        };
        let cases: [(fn(), &str); 2] = [
            (|| _ = parse_steal(Some("")), "BLOOMERY_STEAL=\"\""),
            (|| _ = parse_steal(Some("yes")), "BLOOMERY_STEAL=\"yes\""),
        ];
        for (f, lever) in cases {
            let e = refusal(f);
            assert!(
                e.contains(lever) && e.contains("want"),
                "the refusal names {lever}, got {e:?}"
            );
            println!("refusal {lever}: {e}");
        }
    }

    /// A stack `name` of `n_expert` zero matrices of `ty`, `k` × `n`, over
    /// `bytes` (grown to fit) — the stack's type and shape are what a union
    /// call checks; no row of it is read here.
    fn stack<'w>(
        name: &'w str,
        ty: GgmlType,
        [k, n, n_expert]: [usize; 3],
        bytes: &'w mut Vec<u8>,
    ) -> ExpertStack<'w> {
        let per = ty.type_size().unwrap() as usize * (k / ty.blck_size().unwrap() as usize) * n;
        bytes.resize(per * n_expert, 0);
        ExpertStack {
            name,
            ty,
            k,
            n,
            n_expert,
            per,
            bytes,
            runs: None,
            scale: None,
            layout: RowLayout::Rows,
            tier: None,
        }
    }

    /// Every refusal a union call's stacks can meet is its named error with
    /// its context: a stack of another shape names which matrix; a type with
    /// no fused kernel, or a row width off the type's granularity, names the
    /// matrix, the stack's tensor, its type, `k` and qdot's reason; and an id
    /// past a stack names the expert and the stack — each before any pass.
    #[test]
    fn union_stack_refusals_carry_their_context() {
        let (embd, ff) = (256, 256);
        let (mut b0, mut b1, mut b2, mut b3) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let gate = stack("stack.gate", GgmlType::Q4_K, [embd, ff, 2], &mut b0);
        let up = stack("stack.up", GgmlType::Q4_K, [embd, ff, 2], &mut b1);
        let down = stack("stack.down", GgmlType::Q4_K, [ff, embd, 2], &mut b2);
        assert!(
            UnionStack::of_call(&[gate, up, down], embd, ff).is_ok(),
            "fused Q4_K stacks of the call's widths are a union call's"
        );
        let refusal = |r: Result<[UnionStack; 3], crate::ModelError>| match r {
            Ok(_) => panic!("the stacks must be refused"),
            Err(e) => e.to_string(),
        };

        // No fused kernel: an f32 up.
        let f32_up = stack("stack.up", GgmlType::F32, [embd, ff, 2], &mut b3);
        let e = refusal(UnionStack::of_call(&[gate, f32_up, down], embd, ff));
        for want in [
            "host union: the up must map embd -> ff",
            "every expert of stack.up",
            &format!("({}, k = {embd})", GgmlType::F32),
            "no fused qdot kernel",
        ] {
            assert!(e.contains(want), "the refusal names {want:?}, got {e:?}");
        }
        println!("refusal no fused kernel: {e}");

        // A row width off the type's 256-value granularity: a Q4_K down of
        // 128-value rows (no file holds one; the check stands anyway).
        let (mut b4, mut b5, mut b6) = (Vec::new(), Vec::new(), Vec::new());
        let gate128 = stack("stack.gate", GgmlType::Q4_K, [embd, 128, 2], &mut b4);
        let up128 = stack("stack.up", GgmlType::Q4_K, [embd, 128, 2], &mut b5);
        let narrow = stack("stack.down", GgmlType::Q4_K, [128, embd, 2], &mut b6);
        let e = refusal(UnionStack::of_call(&[gate128, up128, narrow], embd, 128));
        for want in [
            "host union: the down must map ff -> embd",
            "every expert of stack.down",
            &format!("({}, k = 128)", GgmlType::Q4_K),
            "whole 256-value super-blocks",
        ] {
            assert!(e.contains(want), "the refusal names {want:?}, got {e:?}");
        }
        println!("refusal unaligned k: {e}");

        // Another shape: stacks of other widths than the call's, named by the
        // first matrix that differs.
        let e = refusal(UnionStack::of_call(&[gate, up, down], embd, ff / 2));
        assert!(
            e.contains("host union: the gate must map embd -> ff")
                && e.contains(&format!("got [{embd}, {ff}]")),
            "the shape refusal names the matrix and what it is, got {e:?}"
        );
        println!("refusal shape: {e}");

        // An id past the stacks: named by the expert and the stack, before
        // any pass.
        let x = Tensor2::zeros(embd, 1);
        let plan = UnionPlanView {
            ids: &[0, 2],
            off: &[0, 1, 2],
            cols: &[0, 0],
        };
        let e = match UnionCall::new(
            plan,
            [gate, up, down],
            x.view(),
            crate::ops::ExpertForm::Gated { limit: 0.0 },
        ) {
            Ok(_) => panic!("an id past the stacks must be refused"),
            Err(e) => e.to_string(),
        };
        assert!(
            e.contains("expert 2 of stack.gate"),
            "the refusal names the expert and the stack, got {e:?}"
        );
        println!("refusal id past the stack: {e}");
    }

    /// A stack in the row-lane layout is a union call's gate and up only, and
    /// both or neither: an r8 down, an up whose layout is not the gate's, and
    /// a row-lane stack whose rows are not whole groups are each refused by
    /// name with the stack and its layout; an r8 gate and up over a row-order
    /// down pass.
    #[test]
    fn union_stack_refuses_row_lane_layouts_where_they_do_not_stand() {
        fn r8(s: ExpertStack<'_>) -> ExpertStack<'_> {
            ExpertStack {
                layout: RowLayout::R8,
                ..s
            }
        }
        let (embd, ff) = (256, 256);
        let (mut b0, mut b1, mut b2) = (Vec::new(), Vec::new(), Vec::new());
        let gate = stack("stack.gate", GgmlType::Q3_K, [embd, ff, 2], &mut b0);
        let up = stack("stack.up", GgmlType::Q3_K, [embd, ff, 2], &mut b1);
        let down = stack("stack.down", GgmlType::Q3_K, [ff, embd, 2], &mut b2);
        let refusal = |r: Result<[UnionStack; 3], crate::ModelError>| match r {
            Ok(_) => panic!("the stacks must be refused"),
            Err(e) => e.to_string(),
        };
        let call = UnionStack::of_call(&[r8(gate), r8(up), down], embd, ff).unwrap();
        assert_eq!(
            call.map(|s| s.layout),
            [RowLayout::R8, RowLayout::R8, RowLayout::Rows]
        );
        for (stacks, want) in [
            (
                [r8(gate), r8(up), r8(down)],
                "host union: the down must be read row after row: stack.down is in the r8 row layout",
            ),
            (
                [r8(gate), up, down],
                "host union: the up must share the gate's row layout: stack.up is in the rows row layout",
            ),
            (
                [gate, r8(up), down],
                "host union: the up must share the gate's row layout: stack.up is in the r8 row layout",
            ),
        ] {
            let e = refusal(UnionStack::of_call(&stacks, embd, ff));
            assert_eq!(e, want);
            println!("refusal layout: {e}");
        }
        let (mut b3, mut b4) = (Vec::new(), Vec::new());
        let gate12 = stack("stack.gate", GgmlType::Q3_K, [embd, 12, 2], &mut b3);
        let up12 = stack("stack.up", GgmlType::Q3_K, [embd, 12, 2], &mut b4);
        let e = refusal(UnionStack::of_call(&[r8(gate12), r8(up12), down], embd, 12));
        assert_eq!(
            e,
            "host union: a stack's rows must be whole units of its row layout: stack.gate is in the r8 row layout"
        );
        println!("refusal rows off the group grid: {e}");
    }

    /// Q3_K rows of random codes and scales, each block's f16 `d` 2^-7: finite
    /// values of every magnitude the codes reach.
    fn q3k_rows(k: usize, n: usize, seed: u64) -> Vec<u8> {
        let mut state = seed | 1;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut b: Vec<u8> = (0..k / 256 * 110 * n).map(|_| next() as u8).collect();
        for blk in b.as_chunks_mut::<110>().0 {
            blk[108..110].copy_from_slice(&0x2000u16.to_le_bytes());
        }
        b
    }

    /// A row-lane Q3_K matrix — `qdot::repack_q3k_r8` of a matrix's rows —
    /// writes through the group engine the values its source rows write, bit
    /// for bit: alone, and in one dispatch with a row-order pair (a unit is a
    /// group of the one and a row of the other), at column counts that cut
    /// the tile's runs evenly and unevenly (1, 2, 3, 8, 9, 17).
    #[test]
    #[ignore = "hw: the box's CPU (the row-lane tile runs on AVX2 and F16C)"]
    fn hw_row_lane_pairs_write_their_source_rows_values() {
        let (k, n) = (512, 48);
        let rows = q3k_rows(k, n, 0x8a11);
        let mut lanes = vec![0u8; rows.len()];
        qdot::repack_q3k_r8(&rows, n, k, &mut lanes).unwrap();
        let file = Weight {
            ty: GgmlType::Q3_K,
            k,
            n,
            bytes: &rows,
            scale_plane: &[],
            layout: RowLayout::Rows,
            scale: 1.0,
        };
        let r8 = Weight {
            bytes: &lanes,
            layout: RowLayout::R8,
            ..file
        };
        let bits = |t: &Tensor2| t.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for cols in [1, 2, 3, 8, 9, 17] {
            let x = Tensor2::from_vec(
                k,
                cols,
                (0..k * cols)
                    .map(|i| ((i * 7919) % 1013) as f32 / 1013.0 - 0.5)
                    .collect(),
            );
            let mut want = [Tensor2::zeros(n, cols)];
            matmul_q_group_into("test", &[file], &[&x], &mut want).unwrap();
            let mut alone = [Tensor2::zeros(n, cols)];
            matmul_q_group_into("test", &[r8], &[&x], &mut alone).unwrap();
            let mut mixed = [Tensor2::zeros(n, cols), Tensor2::zeros(n, cols)];
            matmul_q_group_into("test", &[file, r8], &[&x, &x], &mut mixed).unwrap();
            assert!(
                want[0].data.iter().all(|v| v.is_finite() && *v != 0.0),
                "{cols} columns: the oracle's values are finite and not zero"
            );
            for (what, got) in [
                ("alone", &alone[0]),
                ("beside a row-order pair", &mixed[1]),
                ("the row-order pair", &mixed[0]),
            ] {
                assert_eq!(
                    bits(got),
                    bits(&want[0]),
                    "{cols} columns, {what}: not the source rows' values"
                );
            }
        }
        println!("row-lane pairs: equal to their source rows at 1, 2, 3, 8, 9 and 17 columns");
    }

    /// A row-lane matrix whose rows are not whole groups is refused by name
    /// before any row runs, not cut to its whole groups with the rest of its
    /// output left unwritten: 12 rows are one group and half of another.
    #[test]
    #[ignore = "hw: the box's CPU (the row-lane tile runs on AVX2 and F16C)"]
    #[should_panic(expected = "of whole row-lane groups")]
    fn hw_a_row_lane_matrix_of_part_of_a_group_is_refused() {
        let (k, n) = (512, 12);
        let rows = q3k_rows(k, 16, 0x8a12);
        let mut lanes = vec![0u8; rows.len()];
        qdot::repack_q3k_r8(&rows, 16, k, &mut lanes).unwrap();
        let r8 = Weight {
            ty: GgmlType::Q3_K,
            k,
            n,
            bytes: &lanes[..rows.len() / 16 * n],
            scale_plane: &[],
            layout: RowLayout::R8,
            scale: 1.0,
        };
        let x = Tensor2::from_vec(k, 1, (0..k).map(|i| i as f32 / k as f32 - 0.5).collect());
        let mut out = [Tensor2::zeros(n, 1)];
        let r = matmul_q_group_into("test", &[r8], &[&x], &mut out);
        println!(
            "12 rows of a row-lane matrix ran: {:?}",
            r.map(|_| &out[0].data[8..])
        );
    }

    /// Every type qdot runs a tile kernel for has a `tile_units` row, so a dispatch of any mix of them (a Q4_K gate/up
    /// beside a Q6_K down) is cut by the tile's cost and not by bytes × columns, and no other type has a row.
    #[test]
    fn tile_units_has_a_row_for_exactly_the_types_qdot_tiles() {
        // The types of `qdot::tile_kind`.
        const TILED: [GgmlType; 19] = [
            GgmlType::Q2_K,
            GgmlType::Q3_K,
            GgmlType::Q4_K,
            GgmlType::Q5_K,
            GgmlType::Q6_K,
            GgmlType::Q5_1,
            GgmlType::Q8_0,
            GgmlType::IQ2_XS,
            GgmlType::IQ2_S,
            GgmlType::IQ2_XXS,
            GgmlType::IQ1_S,
            GgmlType::IQ1_M,
            GgmlType::Q1_0,
            GgmlType::IQ3_XXS,
            GgmlType::IQ3_S,
            GgmlType::IQ4_XS,
            GgmlType::IQ4_NL,
            GgmlType::MXFP4,
            GgmlType::MXFP8,
        ];
        for raw in (0..64).chain(2000..2016) {
            let ty = GgmlType::from_u32(raw);
            if matches!(ty, GgmlType::Unknown(_)) {
                continue;
            }
            assert_eq!(
                tile_units(ty).is_some(),
                TILED.contains(&ty),
                "{ty:?}: tile_units holds a row for exactly the types of qdot::tile_kind"
            );
            // A CPU without the tile kernels prices no tile; one with them prices every type qdot tiles.
            assert_eq!(
                tile_cost_of(ty, 2048, 16).is_some(),
                qdot::has_tile(ty),
                "{ty:?}: qdot tiles it exactly when tile_cost_of prices it"
            );
        }
        // A pair set is cut by the tile when every pair has a tile cost (`RowSet::tile_costs`): a Q4_K gate/up pair
        // beside a Q6_K down pair does on a CPU with both kernels.
        let mixed = [GgmlType::Q4_K, GgmlType::Q6_K]
            .iter()
            .all(|&ty| unit_tile_cost(ty, RowLayout::Rows, 2048, 16).is_some());
        assert_eq!(
            mixed,
            qdot::has_tile(GgmlType::Q4_K) && qdot::has_tile(GgmlType::Q6_K)
        );
    }

    /// The first column holding a value that is not finite is found wherever
    /// it sits — the first column overall, and the first, a middle and the
    /// last column of a pool chunk that holds several — and of two, the
    /// earlier one; all finite is `None`.
    #[test]
    fn first_non_finite_col_finds_every_position_in_a_chunk() {
        let t = threads::pool().threads();
        let (ne0, ne1) = (37, 3 * t + 1);
        let (s, e) = threads::chunk_bounds(ne1, t, (t - 1) / 2);
        assert!(e - s >= 3, "the chunk holds several columns");
        let with = |bad: &[(usize, f32)]| {
            let mut x = Tensor2::zeros(ne0, ne1);
            for (i, v) in x.data.iter_mut().enumerate() {
                *v = (i % 11) as f32 - 5.0;
            }
            for &(c, v) in bad {
                x.data[c * ne0 + (c % ne0)] = v;
            }
            first_non_finite_col(x.view())
        };
        assert_eq!(with(&[]), None, "every value finite");
        let mut cases = vec![
            ("the first column overall", vec![(0, f32::NAN)], 0),
            ("a chunk's first column", vec![(s, f32::NAN)], s),
            (
                "a chunk's middle column",
                vec![(s + (e - s) / 2, f32::INFINITY)],
                s + (e - s) / 2,
            ),
            (
                "a chunk's last column",
                vec![(e - 1, f32::NEG_INFINITY)],
                e - 1,
            ),
            (
                "the overall last column",
                vec![(ne1 - 1, f32::NAN)],
                ne1 - 1,
            ),
            (
                "two in one chunk",
                vec![(e - 1, f32::NAN), (s, f32::INFINITY)],
                s,
            ),
        ];
        if e < ne1 {
            cases.push((
                "a chunk's last and the next chunk's first",
                vec![(e, f32::NAN), (e - 1, f32::NAN)],
                e - 1,
            ));
        }
        let n_cases = 1 + cases.len();
        for (what, bad, want) in cases {
            assert_eq!(
                with(&bad),
                Some(want),
                "{what} ({t} pool threads, {ne1} columns)"
            );
        }
        println!(
            "first_non_finite_col: {n_cases} cases over {ne1} columns, {t} pool threads, chunk \
             {s}..{e}"
        );
    }

    /// The norm is the gain, then the row over the root of its mean square plus
    /// the epsilon: a width of whole eights and one with a tail both match the
    /// rule in f64 to the f32 sums' rounding.
    #[test]
    fn the_post_norm_is_the_gain_then_the_rms_rule() {
        for n in [256usize, 261] {
            let gain: Vec<f32> = (0..n).map(|i| 0.5 + 0.01 * (i % 17) as f32).collect();
            let row: Vec<f32> = (0..n)
                .map(|i| ((i * 37) % 101) as f32 / 50.0 - 1.0)
                .collect();
            let eps = 1e-5f32;
            let post = PostNorm::new(gain.clone(), eps).unwrap();
            let mut got = row.clone();
            post.norm(&mut got);
            let scaled: Vec<f64> = row
                .iter()
                .zip(&gain)
                .map(|(&r, &g)| f64::from(r) * f64::from(g))
                .collect();
            let mean_sq = scaled.iter().map(|v| v * v).sum::<f64>() / n as f64;
            let scale = 1.0 / (mean_sq + f64::from(eps)).sqrt();
            let peak = scaled.iter().map(|v| (v * scale).abs()).fold(0.0, f64::max);
            for (i, (&g, v)) in got.iter().zip(&scaled).enumerate() {
                let want = v * scale;
                assert!(
                    (f64::from(g) - want).abs() <= 1e-5 * peak,
                    "width {n} value {i}: {g} against the rule's {want}"
                );
            }
        }
    }

    /// Ergo's per-expert norm is the row over the root of its own mean square
    /// plus the epsilon, then the row's expert's gain: at a width of whole
    /// eights and one with a tail, each of three experts' rows matches the
    /// rule in f64 to the f32 sums' rounding (the derivation below), and
    /// `add_normed` adds the weight times the very values `norm_expert`
    /// writes. The same gains in the layer-gain order give another result
    /// (the gains spread over 0.25..3, so the two roots differ). Refused by
    /// name: an epsilon that is not finite and positive, no experts, gains
    /// that are not whole rows, an expert past the rows, and the expert-free
    /// `norm` on a per-expert norm.
    ///
    /// The band [derived]: the sum of squares takes at most n/8 + 1 + 3
    /// roundings a term (a lane, then the eight lanes' sum), the mean, the
    /// epsilon's add and the root one each, the reciprocal one, and each value
    /// two products — about n/8 + 10 roundings of u = 2^-24, under 1e-5
    /// relative at n = 261 (43 · 2^-24 ≈ 2.6e-6), so 1e-5 of the row's peak
    /// covers every value.
    #[test]
    fn the_expert_norm_is_the_rms_rule_then_the_expert_gain() {
        let n_expert = 3usize;
        for n in [256usize, 261] {
            let gains: Vec<f32> = (0..n_expert * n)
                .map(|i| 0.25 + ((i * 7 + i / n * 13) % 23) as f32 / 8.0)
                .collect();
            let row: Vec<f32> = (0..n)
                .map(|i| ((i * 37) % 101) as f32 / 50.0 - 1.0)
                .collect();
            let eps = 1e-12f32;
            let post = PostNorm::per_expert(gains.clone(), n_expert, eps).unwrap();
            assert_eq!((post.width(), post.experts()), (n, Some(n_expert)));
            let mean_sq = row.iter().map(|&r| f64::from(r).powi(2)).sum::<f64>() / n as f64;
            let scale = 1.0 / (mean_sq + f64::from(eps)).sqrt();
            for e in 0..n_expert {
                let g = &gains[e * n..(e + 1) * n];
                let mut got = row.clone();
                post.norm_expert(e as u32, &mut got);
                let want: Vec<f64> = row
                    .iter()
                    .zip(g)
                    .map(|(&r, &g)| f64::from(r) * scale * f64::from(g))
                    .collect();
                let peak = want.iter().map(|v| v.abs()).fold(0.0, f64::max);
                for (i, (&v, w)) in got.iter().zip(&want).enumerate() {
                    assert!(
                        (f64::from(v) - w).abs() <= 1e-5 * peak,
                        "width {n} expert {e} value {i}: {v} against the rule's {w}"
                    );
                }
                let mut o: Vec<f32> = (0..n).map(|i| i as f32 / 64.0).collect();
                let before = o.clone();
                post.add_normed(&mut o, e as u32, 0.375, &row);
                for (i, ((&o, &b), &v)) in o.iter().zip(&before).zip(&got).enumerate() {
                    assert_eq!(
                        o.to_bits(),
                        (b + 0.375 * v).to_bits(),
                        "width {n} expert {e} value {i}: add_normed adds the weighted norm"
                    );
                }
                let layer = PostNorm::new(g.to_vec(), eps).unwrap();
                let mut other = row.clone();
                layer.norm(&mut other);
                let apart = other
                    .iter()
                    .zip(&want)
                    .map(|(&v, w)| (f64::from(v) - w).abs())
                    .fold(0.0, f64::max);
                assert!(
                    apart > 0.05 * peak,
                    "width {n} expert {e}: the layer-gain order must differ ({apart} of {peak})"
                );
            }
        }
        for (gains, n_expert, eps, what) in [
            (vec![1.0; 8], 2, 0.0, "a zero epsilon"),
            (vec![1.0; 8], 2, f32::NAN, "a NaN epsilon"),
            (vec![1.0; 8], 0, 1e-6, "no experts"),
            (vec![1.0; 9], 2, 1e-6, "gains that are not whole rows"),
            (vec![], 2, 1e-6, "no gains"),
        ] {
            assert!(
                PostNorm::per_expert(gains, n_expert, eps).is_none(),
                "{what} is refused"
            );
        }
        let post = PostNorm::per_expert(vec![1.0; 16], 2, 1e-6).unwrap();
        let named = |f: &dyn Fn()| {
            let e = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f))
                .expect_err("a refused row must panic");
            e.downcast_ref::<String>()
                .cloned()
                .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default()
        };
        let e = named(&|| post.add_normed(&mut [0.0; 8], 2, 1.0, &[1.0; 8]));
        assert!(e.contains("expert 2 past the norm's 2 gain rows"), "{e}");
        let e = named(&|| post.norm(&mut [1.0; 8]));
        assert!(
            e.contains("a per-expert norm norms a row as its expert's"),
            "{e}"
        );
    }

    /// The rows of the gated join's tests: the gain and the scale spread over 0.25..3 and 0.5..1.7 (so a swap, a
    /// gain inside the norm and a plain add each move the result far past the band), three branch rows of
    /// different magnitudes (so the root differs a row), a stream of its own.
    fn gated_rows(n: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let gain: Vec<f32> = (0..n).map(|i| 0.25 + ((i * 7) % 23) as f32 / 8.0).collect();
        let scale: Vec<f32> = (0..n)
            .map(|i| 0.5 + ((i * 11) % 19) as f32 / 16.0)
            .collect();
        let branch: Vec<f32> = (0..3 * n)
            .map(|i| {
                (((i * 37 + i / n * 13) % 101) as f32 / 50.0 - 1.0) * (1.0 + 3.0 * (i / n) as f32)
            })
            .collect();
        let stream: Vec<f32> = (0..3 * n)
            .map(|i| ((i * 29 + i / n * 5) % 97) as f32 / 40.0 - 1.2)
            .collect();
        (gain, scale, branch, stream)
    }

    /// The gated join is the row over the root of its mean square plus the epsilon, then the gain, then the
    /// stream times its scale added: at a width of whole eights and one with a tail, with an epsilon that moves
    /// the root (0.05, so one outside the square root reads wrong) and the file's 1e-12, each of three rows' normed
    /// branch and joined value matches the rule in f64 to the f32 sums' rounding. `post` is the branch term
    /// alone and `join` adds the stream's term to those very values, bit for bit, in the graph's four roundings.
    ///
    /// The band [derived], as the per-expert norm's: the sum of squares takes n/8 + 4 roundings a term, the mean,
    /// the epsilon's add, the root and the reciprocal one each, and a value two products, about n/8 + 10 roundings
    /// of u = 2^-24, 2.6e-6 relative at n = 261; the join's product and sum add three more, so 1e-5 of the row's
    /// largest branch term plus largest stream term covers every value.
    #[test]
    fn the_gated_join_is_the_rms_rule_then_the_gain_then_the_scaled_stream() {
        for (n, eps) in [(256usize, 0.05f32), (261, 1e-12)] {
            let (gain, scale, branch, stream) = gated_rows(n);
            let join = GatedJoin::new(gain.clone(), scale.clone(), eps).unwrap();
            assert_eq!(join.width(), n);
            let mut post = vec![0.0f32; 3 * n];
            let mut out = vec![0.0f32; 3 * n];
            join.post(&branch, &mut post);
            join.join(&branch, &stream, &mut out);
            for r in 0..3 {
                let row = &branch[r * n..(r + 1) * n];
                let mean_sq = row.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / n as f64;
                let root = 1.0 / (mean_sq + f64::from(eps)).sqrt();
                let want_post: Vec<f64> = row
                    .iter()
                    .zip(&gain)
                    .map(|(&b, &g)| f64::from(b) * root * f64::from(g))
                    .collect();
                let want_join: Vec<f64> = (0..n)
                    .map(|i| want_post[i] + f64::from(stream[r * n + i]) * f64::from(scale[i]))
                    .collect();
                let peak_post = want_post.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                let peak_stream = (0..n).fold(0.0f64, |m, i| {
                    m.max((f64::from(stream[r * n + i]) * f64::from(scale[i])).abs())
                });
                let band = 1e-5 * (peak_post + peak_stream);
                for i in 0..n {
                    let (p, o) = (post[r * n + i], out[r * n + i]);
                    assert!(
                        (f64::from(p) - want_post[i]).abs() <= band,
                        "width {n} eps {eps} row {r} value {i}: post {p} against the rule's {}",
                        want_post[i]
                    );
                    assert!(
                        (f64::from(o) - want_join[i]).abs() <= band,
                        "width {n} eps {eps} row {r} value {i}: join {o} against the rule's {}",
                        want_join[i]
                    );
                    let sum = p + stream[r * n + i] * scale[i];
                    assert_eq!(
                        o.to_bits(),
                        sum.to_bits(),
                        "width {n} row {r} value {i}: join adds the stream's term to post"
                    );
                    let root_f32 = rsqrt_mean_sq(row, None, eps);
                    assert_eq!(
                        p.to_bits(),
                        (row[i] * root_f32 * gain[i]).to_bits(),
                        "width {n} row {r} value {i}: post is the row times the root, then the gain"
                    );
                }
            }
            // A row alone is its place in the rows' call, bit for bit.
            for r in 0..3 {
                let mut alone = vec![0.0f32; n];
                join.join(
                    &branch[r * n..(r + 1) * n],
                    &stream[r * n..(r + 1) * n],
                    &mut alone,
                );
                assert!(
                    alone
                        .iter()
                        .zip(&out[r * n..(r + 1) * n])
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "width {n}: row {r} joined alone differs from its place in three rows"
                );
            }
        }
    }

    /// Refused by name: an epsilon that is not finite and positive, no values, and a scale of another width than
    /// the gain; a branch that is empty or not whole rows, and a stream or an out of another length.
    #[test]
    fn the_gated_join_refuses_what_it_cannot_join() {
        for (gain, scale, eps, what) in [
            (vec![1.0; 8], vec![1.0; 8], 0.0, "a zero epsilon"),
            (vec![1.0; 8], vec![1.0; 8], f32::NAN, "a NaN epsilon"),
            (
                vec![1.0; 8],
                vec![1.0; 8],
                f32::INFINITY,
                "an infinite epsilon",
            ),
            (vec![], vec![], 1e-6, "no values"),
            (vec![1.0; 8], vec![1.0; 7], 1e-6, "a scale of another width"),
        ] {
            assert!(
                GatedJoin::new(gain, scale, eps).is_none(),
                "{what} is refused"
            );
        }
        let join = GatedJoin::new(vec![1.0; 8], vec![1.0; 8], 1e-6).unwrap();
        let named = |f: &dyn Fn()| {
            let e = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f))
                .expect_err("a refused row must panic");
            e.downcast_ref::<String>()
                .cloned()
                .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default()
        };
        let e = named(&|| join.join(&[], &[], &mut []));
        assert!(
            e.contains("the branch holds 0 values, not whole rows of 8"),
            "{e}"
        );
        let e = named(&|| join.join(&[1.0; 12], &[1.0; 12], &mut [0.0; 12]));
        assert!(
            e.contains("the branch holds 12 values, not whole rows of 8"),
            "{e}"
        );
        let e = named(&|| join.join(&[1.0; 16], &[1.0; 8], &mut [0.0; 16]));
        assert!(
            e.contains("the stream holds 8 values and out 16, the branch 16"),
            "{e}"
        );
        let e = named(&|| join.post(&[1.0; 16], &mut [0.0; 8]));
        assert!(e.contains("out holds 8 values, the branch 16"), "{e}");
    }
}

#[cfg(test)]
mod ccd_tests {
    use super::{
        CcdCut, Lanes, RowSet, Seat, WarmSpan, profile, run_row_pool_with, warm_lines, warm_share,
        warm_touch, warm_walk,
    };
    use std::cell::Cell;
    use std::ops::Range;
    use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};
    use std::time::{Duration, Instant};
    use threads::CcdMap;

    /// Pairs by unit count and per-unit cost, as a [`RowSet`] that records
    /// who computed every unit: how often, and on which cpu.
    struct Pairs {
        units: Vec<usize>,
        cost: Vec<u64>,
        starts: Vec<usize>,
        /// Whether the set says its pairs are all one size, when they are.
        say_uniform: bool,
        seen: Vec<AtomicU32>,
        cpu: Vec<AtomicI32>,
        /// Flat units whose compute fails, by name.
        fail: Vec<usize>,
        /// A flat unit whose compute spins for the duration first.
        heavy: Option<(usize, Duration)>,
    }

    impl Pairs {
        fn new(units: &[usize], cost: &[u64], say_uniform: bool) -> Pairs {
            let mut starts = vec![0];
            for &u in units {
                starts.push(starts.last().unwrap() + u);
            }
            let total = *starts.last().unwrap();
            Pairs {
                units: units.to_vec(),
                cost: cost.to_vec(),
                starts,
                say_uniform,
                seen: (0..total).map(|_| AtomicU32::new(0)).collect(),
                cpu: (0..total).map(|_| AtomicI32::new(-1)).collect(),
                fail: Vec::new(),
                heavy: None,
            }
        }

        fn forget(&self) {
            for h in &self.seen {
                h.store(0, Ordering::Relaxed);
            }
        }
    }

    impl RowSet for Pairs {
        fn pairs(&self) -> usize {
            self.units.len()
        }
        fn start(&self, p: usize) -> usize {
            self.starts[p]
        }
        fn pair_at(&self, r: usize, from: usize) -> usize {
            let mut p = from;
            while p + 1 < self.units.len() && r >= self.starts[p + 1] {
                p += 1;
            }
            p
        }
        fn uniform_units(&self) -> Option<usize> {
            let first = *self.units.first()?;
            (self.say_uniform && self.units.iter().all(|&u| u == first)).then_some(first)
        }
        fn cost(&self, p: usize, _tile: bool) -> u64 {
            self.cost[p]
        }
        fn tile_costs(&self) -> bool {
            true
        }
        fn block_cap(&self) -> Option<usize> {
            None
        }
        fn claim_pass(&self, _lvl: u8, _acc: &mut profile::CallAcc) {}
        unsafe fn compute(
            &self,
            p: usize,
            units: Range<usize>,
            _lvl: u8,
            _acc: &mut profile::CallAcc,
        ) -> Result<(), crate::ModelError> {
            let cpu = running_cpu();
            for u in units {
                let flat = self.starts[p] + u;
                if let Some((at, spin)) = self.heavy
                    && at == flat
                {
                    let t0 = Instant::now();
                    while t0.elapsed() < spin {
                        std::hint::spin_loop();
                    }
                }
                if self.fail.contains(&flat) {
                    return Err(crate::ModelError::MissingTensor(format!("unit {flat}")));
                }
                self.seen[flat].fetch_add(1, Ordering::Relaxed);
                self.cpu[flat].store(cpu, Ordering::Relaxed);
            }
            Ok(())
        }
    }

    /// The cpu the calling thread runs on; -1, no cpu, where the platform does not say, and the
    /// tests that read it are ignored there.
    fn running_cpu() -> i32 {
        if !cfg!(any(target_os = "linux", windows)) {
            return -1;
        }
        let cpu = os::running_cpu().expect("the running cpu is read");
        i32::try_from(cpu).expect("a cpu number fits an i32")
    }

    /// The sets the cut is held to: pairs of one size with costs that differ
    /// (a union pass), pairs of many sizes (a group), and the thin cases.
    fn shapes(say_uniform: bool) -> Vec<Pairs> {
        let mixed: Vec<u64> = (0..12).map(|p| 7 * (p % 3 + 1)).collect();
        vec![
            Pairs::new(&[300; 12], &mixed, say_uniform),
            Pairs::new(&[300; 12], &[5; 12], say_uniform),
            Pairs::new(
                &[300, 300, 37, 301, 0, 5, 1024],
                &[3, 9, 4, 4, 8, 1, 2],
                say_uniform,
            ),
            Pairs::new(&[1], &[11], say_uniform),
            Pairs::new(&[0, 0], &[2, 2], say_uniform),
            Pairs::new(&[7; 40], &[1; 40], say_uniform),
        ]
    }

    /// The (threads, CCDs) the cut is held at: one CCD, an uneven spread
    /// (3/3/2, 8/8/7/7), the box's even four, fewer participants than CCDs.
    const MAPS: [(usize, usize); 8] = [
        (1, 1),
        (2, 1),
        (8, 3),
        (30, 4),
        (32, 4),
        (5, 8),
        (64, 16),
        (1, 4),
    ];

    /// The CCD whose span of `n` units holds unit `u`.
    fn span_ccd(map: &CcdMap, n: usize, u: usize) -> usize {
        (0..map.ccds())
            .find(|&c| map.span(n, c).contains(&u))
            .expect("the spans cover every unit")
    }

    /// The cut partitions the units — each (pair, unit) one position of one
    /// lane — and puts every unit of CCD `c`'s lanes inside the pair's span
    /// of CCD `c` ([`CcdMap::span`]): the locality the CCD-major dispatch
    /// exists for, with nothing stealing. The lanes of a CCD hold its cost to
    /// within one unit of an even share, a lane's first unit is the lowest
    /// of its units, and a set that says its pairs are one size and one that
    /// does not agree on every position.
    #[test]
    fn a_ccd_cut_gives_each_unit_to_one_lane_of_its_span_ccd() {
        for (threads, ccds) in MAPS {
            let map = CcdMap::new(threads, ccds, 0);
            for say_uniform in [true, false] {
                for set in shapes(say_uniform) {
                    let cut = CcdCut::of(&set, map, true);
                    let total = set.start(set.pairs());
                    let what = format!("threads={threads} ccds={ccds} units={:?}", set.units);
                    assert_eq!(cut.bounds[0], 0, "{what}");
                    assert_eq!(cut.bounds[threads], total, "{what}");
                    let mut hits: Vec<u32> = vec![0; total];
                    for lane in 0..threads {
                        let (from, to) = (cut.bounds[lane], cut.bounds[lane + 1]);
                        assert!(from <= to, "{what}: lane {lane} runs backwards");
                        let c = usize::from(cut.lane_ccd[lane]);
                        assert_eq!(c, map.lane_ccd(lane), "{what}: lane {lane}'s CCD");
                        let mut lowest = usize::MAX;
                        for pos in from..to {
                            let (p, u) = cut.locate(&set, c, pos);
                            let span = map.span(set.units[p], c);
                            assert!(
                                span.contains(&u),
                                "{what}: lane {lane} of CCD {c} holds unit {u} of pair {p}, outside {span:?}"
                            );
                            hits[set.start(p) + u] += 1;
                            lowest = lowest.min(set.start(p) + u);
                        }
                        // The runs a lane's block is handed to the compute in
                        // are never empty — a pair whose span of this CCD is
                        // empty is stepped over, not computed — and add up to
                        // the block's positions.
                        let mut walked = 0;
                        cut.for_each_run(&set, c, from..to, |p, units| {
                            assert!(
                                !units.is_empty(),
                                "{what}: lane {lane} of CCD {c} was handed an empty run of pair {p}"
                            );
                            walked += units.len();
                            Ok::<(), ()>(())
                        })
                        .unwrap();
                        assert_eq!(walked, to - from, "{what}: lane {lane}'s runs");
                        assert_eq!(
                            cut.first_unit(&set, lane, usize::MAX),
                            lowest,
                            "{what}: lane {lane}'s first unit"
                        );
                    }
                    assert!(
                        hits.iter().all(|&h| h == 1),
                        "{what}: a unit missed or twice"
                    );
                    // Each CCD's lanes share its cost evenly, to one unit's.
                    let top = set.cost.iter().copied().max().unwrap_or(0);
                    for c in 0..map.active() {
                        let lanes = map.first_lane(c)..map.first_lane(c + 1);
                        let costs: Vec<u64> = lanes
                            .clone()
                            .map(|l| {
                                (cut.bounds[l]..cut.bounds[l + 1])
                                    .map(|pos| set.cost[cut.locate(&set, c, pos).0])
                                    .sum()
                            })
                            .collect();
                        let region: u64 = costs.iter().sum();
                        let w = lanes.len() as u64;
                        for &lc in &costs {
                            assert!(
                                lc * w <= region + w * top && lc * w + w * top >= region,
                                "{what}: CCD {c}'s lane costs {costs:?} are not an even share"
                            );
                        }
                    }
                }
            }
        }
    }

    /// 30 threads on four CCDs are 8/8/7/7: the regions of a pass of twelve
    /// pairs of 300 units hold 960/960/840/840 units, not four equal quarters.
    #[test]
    fn a_ccd_cut_weighs_a_region_by_its_participants() {
        let map = CcdMap::new(30, 4, 0);
        let set = Pairs::new(&[300; 12], &[5; 12], true);
        let cut = CcdCut::of(&set, map, true);
        let regions: Vec<usize> = (0..4)
            .map(|c| cut.bounds[cut.firsts[c + 1]] - cut.bounds[cut.firsts[c]])
            .collect();
        assert_eq!(regions, [960, 960, 840, 840]);
        let lanes: Vec<usize> = (0..4).map(|c| cut.firsts[c + 1] - cut.firsts[c]).collect();
        assert_eq!(lanes, [8, 8, 7, 7]);
    }

    /// A participant visits every lane once, its CCD's lanes first and its home
    /// lane — the lane `CcdMap::lane_of` gives it, one participant's each —
    /// before them all, so with nothing stealing every lane has its one owner,
    /// whatever the widths of the CCDs (8/8/7/7 of 30 threads: CCD 2 starts at
    /// lane 16, not at twice a width). The participants of a CCD enter the
    /// other CCDs' lanes on different lanes, as many different ones as there
    /// are lanes outside their CCD.
    #[test]
    fn a_seat_visits_every_lane_once_its_own_ccd_first() {
        // The spread the uneven widths were first read in (30 threads on four
        // CCDs, 8/8/7/7), then every spread up to 64 threads on 16 CCDs.
        let every = (1..=64usize).flat_map(|threads| (1..=16usize).map(move |c| (threads, c)));
        for (threads, ccds) in std::iter::once((30, 4)).chain(every) {
            let map = CcdMap::new(threads, ccds, 0);
            let what = format!("threads={threads} ccds={ccds}");
            let mut homes = vec![0u32; threads];
            let mut foreign: Vec<Vec<usize>> = vec![Vec::new(); ccds];
            for t in 0..threads {
                let (c, seat) = (map.ccd_of(t), Seat::of(map, t));
                let order: Vec<usize> = (0..threads).map(|off| seat.visit(off)).collect();
                assert_eq!(
                    order[0],
                    map.lane_of(t),
                    "{what}: participant {t}'s first visit"
                );
                homes[order[0]] += 1;
                let own = map.first_lane(c)..map.first_lane(c + 1);
                assert!(
                    order[..own.len()].iter().all(|l| own.contains(l)),
                    "{what}: participant {t} leaves its CCD's lanes {own:?} early: {order:?}"
                );
                if own.len() < threads {
                    foreign[c].push(order[own.len()]);
                }
                let mut once = order;
                once.sort_unstable();
                assert!(
                    once.iter().copied().eq(0..threads),
                    "{what}: participant {t} does not visit every lane once"
                );
            }
            assert!(
                homes.iter().all(|&h| h == 1),
                "{what}: a lane is no one's home or two's"
            );
            for (c, entries) in foreign.iter_mut().enumerate() {
                let others = threads - map.width(c);
                let ranks = entries.len();
                entries.sort_unstable();
                entries.dedup();
                assert_eq!(
                    entries.len(),
                    ranks.min(others),
                    "{what}: CCD {c}'s participants enter the other lanes on {entries:?}"
                );
            }
        }
    }

    /// With stealing the dispatch ends without the participants that never came, so the calling
    /// thread's own walk must reach every lane: every unit is computed once over the flat byte cut,
    /// the flat tile cut and any spread of CCDs, sets of fewer units than participants included,
    /// whose calling thread's chunk is empty. Each round's first dispatch finds the workers parked.
    /// FAIL-first: a participant that walks no lane when its chunk is empty leaves the one-unit set
    /// to a worker the job is shut on.
    #[test]
    fn a_stealing_dispatch_computes_every_unit_without_the_late_ones() {
        let threads = threads::pool().threads();
        let ccds = |n| Lanes::Ccd(CcdMap::new(threads, n, 0));
        for round in 0..20 {
            for set in shapes(round % 2 == 0) {
                for (what, tile, lanes) in [
                    ("flat, by bytes", false, Lanes::Flat),
                    ("flat, by tiles", true, Lanes::Flat),
                    ("one CCD", true, ccds(1)),
                    ("three CCDs", true, ccds(3)),
                ] {
                    std::thread::sleep(Duration::from_millis(1));
                    for _ in 0..5 {
                        set.forget();
                        let mut acc = profile::CallAcc::new();
                        run_row_pool_with(&set, 0, &mut acc, tile, lanes, true).unwrap();
                        assert!(
                            set.seen.iter().all(|h| h.load(Ordering::Relaxed) == 1),
                            "{what}, units {:?}: a unit missed or twice",
                            set.units
                        );
                    }
                }
            }
        }
    }

    /// A dispatch visits every unit once under either stealing arm, and with
    /// nothing stealing each unit of CCD `c`'s span runs on a cpu of CCD `c`.
    /// The flat dispatch is the control: with nothing stealing it puts units on
    /// CCDs that are not their span's, which is what a locality read has to see
    /// go wrong.
    #[test]
    #[ignore = "hw: pins the calling thread and reads the box's CCD topology"]
    fn hw_a_ccd_dispatch_runs_each_unit_on_its_ccd_when_nothing_steals() {
        let pool = threads::pool();
        assert!(pool.pin_caller(), "pinning must succeed on the box");
        let map = pool.ccd_map().expect("every participant is pinned");
        let ccd_of_cpu = |cpu: i32| {
            let cpu = u32::try_from(cpu).expect("a unit was computed");
            pool.topology()
                .iter()
                .position(|g| g.contains(&cpu))
                .expect("a cpu of some CCD")
        };
        for say_uniform in [true, false] {
            for set in shapes(say_uniform) {
                let total = set.start(set.pairs());
                for steal in [true, false] {
                    set.forget();
                    let mut acc = profile::CallAcc::new();
                    run_row_pool_with(&set, 0, &mut acc, true, Lanes::Ccd(map), steal).unwrap();
                    assert!(
                        set.seen.iter().all(|h| h.load(Ordering::Relaxed) == 1),
                        "units {:?}, steal {steal}: a unit missed or twice",
                        set.units
                    );
                    if steal {
                        continue;
                    }
                    for p in 0..set.pairs() {
                        for u in 0..set.units[p] {
                            let on = ccd_of_cpu(set.cpu[set.start(p) + u].load(Ordering::Relaxed));
                            assert_eq!(
                                on,
                                span_ccd(&map, set.units[p], u),
                                "units {:?}: unit {u} of pair {p}",
                                set.units
                            );
                        }
                    }
                }
                // Over any spread of the participants, uneven ones too, nothing
                // stealing still computes every unit once: each participant
                // starts on a lane of its own, so no lane is left unowned.
                for ccds in [1, 2, 3, 5, 12] {
                    set.forget();
                    let spread = CcdMap::new(pool.threads(), ccds, 0);
                    let mut acc = profile::CallAcc::new();
                    run_row_pool_with(&set, 0, &mut acc, true, Lanes::Ccd(spread), false).unwrap();
                    assert!(
                        set.seen.iter().all(|h| h.load(Ordering::Relaxed) == 1),
                        "units {:?} over {ccds} CCDs, nothing stealing: a unit missed or twice",
                        set.units
                    );
                }
                // The control: the flat cut, nothing stealing.
                if map.active() < 2 || total < 4 * map.threads() {
                    continue;
                }
                set.forget();
                let mut acc = profile::CallAcc::new();
                run_row_pool_with(&set, 0, &mut acc, true, Lanes::Flat, false).unwrap();
                let misplaced = (0..set.pairs())
                    .flat_map(|p| (0..set.units[p]).map(move |u| (p, u)))
                    .filter(|&(p, u)| {
                        let on = ccd_of_cpu(set.cpu[set.start(p) + u].load(Ordering::Relaxed));
                        on != span_ccd(&map, set.units[p], u)
                    })
                    .count();
                assert!(
                    misplaced > 0,
                    "units {:?}: the flat cut is no control",
                    set.units
                );
            }
        }
    }

    /// The host tier's lanes are the pool's own CCD map by default, and flat
    /// when the lever says so.
    #[test]
    #[ignore = "hw: pins the calling thread and reads the box's CCD topology"]
    fn hw_host_tier_lanes_follow_the_lever() {
        let pool = threads::pool();
        assert!(pool.pin_caller(), "pinning must succeed on the box");
        let map = pool.ccd_map().expect("every participant is pinned");
        assert!(
            matches!(Lanes::host_tier(), Lanes::Ccd(m) if m == map),
            "the default lanes are the pool's own map"
        );
        super::set_host_lanes(bloomery_levers::HostLanes::Flat);
        let flat = matches!(Lanes::host_tier(), Lanes::Flat);
        super::set_host_lanes(bloomery_levers::HOST_LANES_DEFAULT);
        assert!(flat, "`flat` runs the host tier flat on a pinned pool");
        assert!(matches!(Lanes::host_tier(), Lanes::Ccd(m) if m == map));
    }

    /// Over CCDs the winning error is the failing run with the lowest first
    /// unit in the set's order, not the lowest first unit of the lane it was
    /// in: a lane holds the CCD's share of several pairs, so the first unit of
    /// a lane that also fails far above it must not outrank another lane's
    /// failure in between. Nothing steals; both error channels.
    #[cfg_attr(
        not(any(target_os = "linux", windows)),
        ignore = "the Linux and Windows fact it reads: the processor topology"
    )]
    #[test]
    fn a_ccd_dispatch_returns_the_error_of_the_lowest_failing_run() {
        if !crate::test_process::in_process(
            concat!(
                module_path!(),
                "::a_ccd_dispatch_returns_the_error_of_the_lowest_failing_run"
            ),
            ("BLOOMERY_THREADS", "8"),
        ) {
            return;
        }
        assert_eq!(threads::pool().threads(), 8);
        let pool = threads::pool();
        let map = CcdMap::new(pool.threads(), 2, 0);
        // Five pairs over four lanes per CCD put units 0 and 16 in CCD 0's first lane,
        // with unit 8 in CCD 1's first lane between them in the set's order.
        let (high, low) = (16, 8);
        for lvl in [0, 1] {
            let mut set = Pairs::new(&[16; 5], &[1; 5], true);
            set.fail = vec![high, low];
            let mut acc = profile::CallAcc::new();
            let err = run_row_pool_with(&set, lvl, &mut acc, true, Lanes::Ccd(map), false)
                .expect_err("two units fail");
            assert_eq!(
                err.to_string(),
                crate::ModelError::MissingTensor(format!("unit {low}")).to_string(),
                "level {lvl}: units {low} and {high} fail, in lanes of CCD 1 and CCD 0"
            );
        }
    }

    /// The profile's per-chunk busy table is by participant: with one slow
    /// unit, the index that holds the time is the participant that owns the
    /// unit's lane. The chunks sorted by their first unit are in lane order,
    /// which is not participant order, so a table by sorted position puts the
    /// time under another index.
    #[cfg_attr(
        not(any(target_os = "linux", windows)),
        ignore = "the Linux and Windows fact it reads: the processor topology"
    )]
    #[test]
    fn a_profiled_ccd_dispatch_counts_busy_time_by_participant() {
        if !crate::test_process::in_process(
            concat!(
                module_path!(),
                "::a_profiled_ccd_dispatch_counts_busy_time_by_participant"
            ),
            ("BLOOMERY_THREADS", "8"),
        ) {
            return;
        }
        assert_eq!(threads::pool().threads(), 8);
        let pool = threads::pool();
        let ccds = 4;
        let map = CcdMap::new(pool.threads(), ccds, 0);
        // The first lane whose participant is neither the lane nor its CCD number: a table indexed
        // by sorted position or by CCD puts the time under another index.
        // Lane 1 (CCD 0's rank 1, participant 4) is one once CCD 0 holds two: from 5 threads.
        let (lane, t) = (0..map.threads())
            .map(|lane| {
                let t = (0..map.threads())
                    .find(|&t| map.lane_of(t) == lane)
                    .expect("a lane is some participant's");
                (lane, t)
            })
            .find(|&(lane, t)| t != lane && t != map.ccd_of(t))
            .expect("a lane whose participant is neither the lane nor its CCD number");
        let mut set = Pairs::new(&[8 * pool.threads()], &[1], true);
        let cut = CcdCut::of(&set, map, true);
        let slow = cut.first_unit(&set, lane, 0);
        set.heavy = Some((slow, Duration::from_millis(40)));
        profile::reset();
        let mut acc = profile::CallAcc::new();
        run_row_pool_with(&set, 1, &mut acc, true, Lanes::Ccd(map), false).unwrap();
        let busy: Vec<u64> = (0..map.threads()).map(profile::chunk_busy_ns).collect();
        let most = (0..busy.len()).max_by_key(|&i| busy[i]).unwrap();
        assert_eq!(
            most, t,
            "unit {slow} spins 40 ms in lane {lane}, participant {t}'s: busy ns by index {busy:?}"
        );
        assert!(busy[t] >= 40_000_000, "{busy:?}");
        assert!(
            busy.iter()
                .enumerate()
                .all(|(i, &b)| i == t || b < 20_000_000),
            "no other participant ran long: {busy:?}"
        );
    }

    /// A line past the end of its matrix is an index panic by name, whether the
    /// walk loads it or prefetches it: a prefetch of a stray address reads
    /// nothing and would pass without a word.
    #[test]
    fn a_warm_touch_past_its_matrix_panics() {
        let buf = vec![0u8; 256];
        for paced in [true, false] {
            let caught = std::panic::catch_unwind(|| warm_touch(&buf[..128], 128, paced));
            assert!(caught.is_err(), "paced={paced}: a line past the matrix");
            warm_touch(&buf[..128], 127, paced);
        }
    }

    /// A buffer's slice at an offset, so the matrix starts anywhere in a line.
    fn matrix(buf: &[u8], off: usize, units: usize, row: usize) -> WarmSpan<'_> {
        WarmSpan {
            bytes: &buf[off..off + units * row],
            units,
        }
    }

    /// Every line of a matrix is touched exactly once over every participant
    /// and every matrix of a warm, the bytes counted are the matrices' own, the
    /// lines of CCD `c`'s participants lie in CCD `c`'s span of the units, a
    /// CCD's participants take shares of its lines in rank order that differ by
    /// at most one line, and the paced lines of a participant's walk are the
    /// first of its share and the first of each page after it.
    #[test]
    fn a_warm_touches_every_line_of_a_matrix_once() {
        let buf = vec![0u8; 1 << 22];
        for (threads, ccds) in [(1, 1), (8, 3), (30, 4), (32, 4), (3, 8)] {
            let map = CcdMap::new(threads, ccds, 0);
            // Starts inside a line and across them; rows that are no multiple of a line.
            for (off, units, row) in [
                (0, 64, 1152),
                (1, 100, 880),
                (37, 17, 4096),
                (64, 9, 100),
                (100, 2, 1),
            ] {
                let spans = [
                    matrix(&buf, off, units, row),
                    matrix(&buf, 1 << 21, 33, 3000),
                ];
                let what = format!("threads={threads} ccds={ccds} off={off} {units}x{row}");
                let mut lines: Vec<(usize, usize, bool)> = Vec::new();
                let mut bytes = 0u64;
                for t in 0..threads {
                    let mut mine = Vec::new();
                    let done = warm_walk(&spans, &map, t, || false, &mut |b: &[u8], off, paced| {
                        mine.push(((b.as_ptr() as usize + off) / 64, paced));
                    });
                    assert!(!done.cut, "{what}");
                    bytes += done.bytes;
                    lines.extend(mine.into_iter().map(|(l, paced)| (l, t, paced)));
                }
                assert_eq!(
                    bytes,
                    spans.iter().map(|s| s.bytes.len() as u64).sum::<u64>(),
                    "{what}: the bytes counted"
                );
                let mut want: Vec<usize> = Vec::new();
                for s in &spans {
                    let base = s.bytes.as_ptr() as usize;
                    want.extend(base / 64..(base + s.bytes.len()).div_ceil(64));
                }
                let mut got: Vec<usize> = lines.iter().map(|&(l, _, _)| l).collect();
                got.sort_unstable();
                want.sort_unstable();
                assert_eq!(got, want, "{what}: every line once");
                for span in &spans {
                    let base = span.bytes.as_ptr() as usize;
                    let row = span.bytes.len() / span.units;
                    for t in 0..threads {
                        let c = map.ccd_of(t);
                        let share = warm_lines(*span, &map, t);
                        let units_c = map.span(span.units, c);
                        for l in share.clone() {
                            let at = (l * 64).max(base) - base;
                            assert!(
                                (units_c.start * row..units_c.end * row).contains(&at),
                                "{what}: participant {t}'s line {l} (byte {at}) is outside CCD {c}'s units {units_c:?}"
                            );
                        }
                        // The next rank's share follows, at most a line shorter.
                        if map.rank_of(t) + 1 < map.width(c) {
                            let next = warm_lines(*span, &map, t + ccds);
                            if !share.is_empty() || !next.is_empty() {
                                assert_eq!(share.end, next.start, "{what}: ranks of {t}");
                                assert!(
                                    share.len() >= next.len() && share.len() <= next.len() + 1,
                                    "{what}: ranks of {t}"
                                );
                            }
                        }
                        let paced = lines
                            .iter()
                            .filter(|&&(l, who, p)| who == t && p && share.contains(&l))
                            .count();
                        let want_paced = share
                            .clone()
                            .filter(|&l| l == share.start || l % 64 == 0)
                            .count();
                        assert_eq!(paced, want_paced, "{what}: participant {t}'s paced lines");
                    }
                }
            }
        }
    }

    /// A walk stops within 16 lines of its stop: with the stop raised after
    /// 100 touches it ends having touched at least those and at most 16 more,
    /// says it was cut and counts the bytes of the lines it reached.
    #[test]
    fn a_warm_stops_within_sixteen_lines_of_its_stop() {
        let buf = vec![0u8; 8 << 20];
        let map = CcdMap::new(4, 2, 0);
        let spans = [matrix(&buf, 0, 2048, 4096)];
        let touched = Cell::new(0usize);
        let done = warm_walk(
            &spans,
            &map,
            0,
            || touched.get() >= 100,
            &mut |_: &[u8], _, _| touched.set(touched.get() + 1),
        );
        assert!(done.cut);
        let n = touched.get();
        assert!(
            (100..=116).contains(&n),
            "{n} lines touched after a stop at 100"
        );
        assert!(done.bytes <= 64 * n as u64 && done.bytes + 64 >= 64 * n as u64);
        // Never raised: not cut, and the routine itself walks the same bytes.
        let full = warm_walk(&spans, &map, 1, || false, &mut |_: &[u8], _, _| {});
        assert!(!full.cut);
        assert_eq!(warm_share(&spans, &map, 1, || false), full);
    }
}

/// The planes layout's gates: where a located stack's matrices lie, what the
/// tensor scale of a stack is and where it is refused, what a planes row dots
/// to, and the fixtures the union call's gate reads (`moe::planes_union_tests`).
#[cfg(test)]
pub(crate) mod planes_tests {
    use super::{
        ExpertStack, Files, RowLayout, ShardTensor, StackRuns, Tensor2, UnionStack,
        matmul_q_group_into, placed_scales, planes_codes_bytes, planes_scales_bytes,
    };
    use gguf::quant::Nvfp4Rows;
    use gguf::write::{Layout, TensorDecl, Writer};
    use gguf::{GgmlType, Split, TensorInfo};
    use std::sync::Arc;

    fn next(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state >> 33
    }

    /// An `n`-row matrix of `k`-value `NVFP4_ROWS` rows in the planes layout,
    /// as made: random code bytes, then a defined UE4M3 scale a group (exponent
    /// 3 to 10, any mantissa).
    pub(crate) fn planes_matrix(k: usize, n: usize, seed: u64) -> Vec<u8> {
        planes_matrix_of(GgmlType::NVFP4_ROWS, k, n, seed)
    }

    /// [`planes_matrix`] of the planes type `ty`: `MXFP4_ROWS` takes an E8M0 scale a 32-value
    /// block, 2^(e - 128) with `e` 100 to 139.
    pub(crate) fn planes_matrix_of(ty: GgmlType, k: usize, n: usize, seed: u64) -> Vec<u8> {
        let mut st = seed;
        let mut m: Vec<u8> = (0..planes_codes_bytes(k, n))
            .map(|_| next(&mut st) as u8)
            .collect();
        m.extend((0..planes_scales_bytes(ty, k, n)).map(|_| match ty {
            GgmlType::MXFP4_ROWS => (100 + next(&mut st) % 40) as u8,
            _ => (((3 + next(&mut st) % 8) << 3) | (next(&mut st) % 8)) as u8,
        }));
        m
    }

    /// The header of an `NVFP4_ROWS` stack `{k, n, n_expert}`.
    pub(crate) fn stack_info(name: &str, dims: [usize; 3]) -> TensorInfo {
        stack_info_of(GgmlType::NVFP4_ROWS, name, dims)
    }

    /// The header of a planes stack of type `ty` `{k, n, n_expert}`.
    pub(crate) fn stack_info_of(
        ty: GgmlType,
        name: &str,
        [k, n, n_expert]: [usize; 3],
    ) -> TensorInfo {
        TensorInfo {
            name: name.to_string(),
            dims: vec![k as u64, n as u64, n_expert as u64],
            ty,
            offset: 0,
            nbytes: (n_expert * (planes_codes_bytes(k, n) + planes_scales_bytes(ty, k, n))) as u64,
        }
    }

    /// Files of the spans' bytes, shard `s` the `s`-th ([`Files`]).
    pub(crate) struct Shards<'a>(pub(crate) Vec<&'a [u8]>);

    impl Files for Shards<'_> {
        fn file(&self, shard: usize) -> Option<&[u8]> {
            self.0.get(shard).copied()
        }
    }

    /// How a checkpoint folder keeps a stack's two runs.
    #[derive(Clone, Copy, Debug)]
    pub(crate) enum Order {
        /// An expert's scales run right after its codes run.
        Adjacent,
        /// Every expert's codes in one region of the file, every expert's
        /// scales in another, the two in different expert orders.
        Separated,
    }

    pub(crate) const ORDERS: [Order; 2] = [Order::Adjacent, Order::Separated];

    /// The matrices `mats` (each codes then scales, `n` rows of `k` values) of
    /// one stack, appended to `span` in a scrambled expert order with junk
    /// between the runs, as `order` keeps them: the runs that name where.
    pub(crate) fn place(
        span: &mut Vec<u8>,
        mats: &[Vec<u8>],
        kn: (usize, usize),
        order: Order,
    ) -> StackRuns {
        place_of(GgmlType::NVFP4_ROWS, span, mats, kn, order)
    }

    /// [`place`] of matrices of the planes type `ty`.
    pub(crate) fn place_of(
        ty: GgmlType,
        span: &mut Vec<u8>,
        mats: &[Vec<u8>],
        (k, n): (usize, usize),
        order: Order,
    ) -> StackRuns {
        let (cp, sp) = (planes_codes_bytes(k, n), planes_scales_bytes(ty, k, n));
        let n_expert = mats.len();
        let scrambled: Vec<usize> = (0..n_expert)
            .rev()
            .filter(|e| e % 2 == 0)
            .chain((0..n_expert).filter(|e| e % 2 == 1))
            .collect();
        let (mut codes_at, mut scales_at) = (vec![0u64; n_expert], vec![0u64; n_expert]);
        let put = |span: &mut Vec<u8>, bytes: &[u8], junk: usize| {
            let at = span.len() as u64;
            span.extend(bytes);
            span.extend(std::iter::repeat_n(0xEE, junk));
            at
        };
        match order {
            Order::Adjacent => {
                for &e in &scrambled {
                    codes_at[e] = put(span, &mats[e][..cp], 0);
                    scales_at[e] = put(span, &mats[e][cp..], 7);
                }
            }
            Order::Separated => {
                for &e in &scrambled {
                    codes_at[e] = put(span, &mats[e][..cp], 5);
                }
                span.extend([0xEE; 40]);
                for e in (0..n_expert).rev() {
                    scales_at[e] = put(span, &mats[e][cp..], 3);
                }
            }
        }
        StackRuns::new(
            RowLayout::Planes,
            (vec![0; n_expert], codes_at),
            (vec![0; n_expert], scales_at),
            cp as u64,
            sp as u64,
        )
        .expect("planes runs of equal counts")
    }

    /// The runs of `n_expert` matrices of `n` rows of `k` values laid expert
    /// after expert, each expert's codes then its scales: the stack a GGUF
    /// would hold, named as located runs.
    pub(crate) fn contiguous(k: usize, n: usize, n_expert: usize) -> StackRuns {
        contiguous_of(GgmlType::NVFP4_ROWS, k, n, n_expert)
    }

    /// [`contiguous`] of matrices of the planes type `ty`.
    pub(crate) fn contiguous_of(ty: GgmlType, k: usize, n: usize, n_expert: usize) -> StackRuns {
        let (cp, sp) = (
            planes_codes_bytes(k, n) as u64,
            planes_scales_bytes(ty, k, n) as u64,
        );
        let at = |e: usize| e as u64 * (cp + sp);
        StackRuns::new(
            RowLayout::Planes,
            (vec![0; n_expert], (0..n_expert).map(at).collect()),
            (
                vec![0; n_expert],
                (0..n_expert).map(|e| at(e) + cp).collect(),
            ),
            cp,
            sp,
        )
        .expect("planes runs of equal counts")
    }

    /// Stack `{k, n, 5}` whose matrices lie in `span` as `order` keeps them,
    /// after some junk: the matrices as made, the span and the runs.
    fn scattered(k: usize, n: usize, order: Order) -> (Vec<Vec<u8>>, Vec<u8>, StackRuns) {
        let mats: Vec<Vec<u8>> = (0..5).map(|e| planes_matrix(k, n, 100 + e)).collect();
        let mut span = vec![0xEE; 17];
        let runs = place(&mut span, &mats, (k, n), order);
        (mats, span, runs)
    }

    fn scales_of_five() -> Vec<f32> {
        (0..5).map(|e| 0.5 + e as f32).collect()
    }

    /// A located stack's matrix `e` is its two runs at their offsets and its
    /// scale `scale[e]`, wherever the experts lie and whether an expert's
    /// scales run follows its codes run, lies a region away or in another
    /// file. The equal-run cut a stack had before reads another matrix for the
    /// same span. FAIL-first: every run read from the first file reads
    /// another matrix for a stack over two.
    #[test]
    fn a_located_stack_cuts_its_matrices_at_its_runs() {
        let (k, n) = (96, 4);
        let scale = scales_of_five();
        for order in super::planes_tests::ORDERS {
            let (mats, span, runs) = scattered(k, n, order);
            let files = Shards(vec![&span]);
            let info = stack_info("exps", [k, n, 5]);
            let stack = ExpertStack::located(&info, &files, &runs, Some(&scale)).unwrap();
            let equal = ExpertStack::of(&info, &span, Some(&scale)).unwrap();
            for (e, want) in mats.iter().enumerate() {
                let (codes, scales) = want.split_at(planes_codes_bytes(k, n));
                let m = stack.matrix(e as u32);
                assert_eq!(
                    (m.rows, m.scale_plane),
                    (codes, scales),
                    "{order:?}: expert {e}'s runs"
                );
                assert_eq!(stack.scale(e as u32), scale[e], "{order:?}: expert {e}");
                let w = runs.cut(&info, &files, e, scale[e]).unwrap();
                assert_eq!(
                    (w.bytes, w.scale_plane, w.layout, w.scale, w.ty),
                    (
                        codes,
                        scales,
                        RowLayout::Planes,
                        scale[e],
                        GgmlType::NVFP4_ROWS
                    ),
                    "{order:?}: expert {e}'s weight"
                );
                let [(0, c), (0, sc)] = runs.ranges(e).unwrap() else {
                    panic!("{order:?}: expert {e}'s runs in the one file")
                };
                match order {
                    Order::Adjacent => assert_eq!(sc.start, c.end, "{order:?}: adjacent runs"),
                    Order::Separated => assert!(sc.start > c.end, "{order:?}: a region away"),
                }
            }
            assert_ne!(
                equal.matrix(0).rows,
                &mats[0][..planes_codes_bytes(k, n)],
                "{order:?}: the stack's old cut reads another matrix for a scattered expert"
            );
            let past = runs
                .cut(&info, &files, 5, 1.0)
                .map(drop)
                .unwrap_err()
                .to_string();
            assert!(past.contains("expert 5 of exps"), "{past}");
        }
        // Over two files: expert `e`'s codes in file `e % 2`, its scales in
        // the other, each file's runs at the same offsets.
        let mats: Vec<Vec<u8>> = (0..5).map(|e| planes_matrix(k, n, 100 + e)).collect();
        let (cp, sp) = (
            planes_codes_bytes(k, n),
            planes_scales_bytes(GgmlType::NVFP4_ROWS, k, n),
        );
        let mut spans = [vec![0xEE; 5 * (cp + sp)], vec![0xDD; 5 * (cp + sp)]];
        let (codes_at, scales_at): (Vec<u64>, Vec<u64>) = (0..5)
            .map(|e| ((e * cp) as u64, (5 * cp + e * sp) as u64))
            .unzip();
        for (e, m) in mats.iter().enumerate() {
            let (codes, scales) = m.split_at(cp);
            let (c, s) = (codes_at[e] as usize, scales_at[e] as usize);
            spans[e % 2][c..c + cp].copy_from_slice(codes);
            spans[1 - e % 2][s..s + sp].copy_from_slice(scales);
        }
        let runs = StackRuns::new(
            RowLayout::Planes,
            ((0..5).map(|e| e % 2).collect(), codes_at),
            ((0..5).map(|e| 1 - e % 2).collect(), scales_at),
            cp as u64,
            sp as u64,
        )
        .unwrap();
        let files = Shards(spans.iter().map(Vec::as_slice).collect());
        let info = stack_info("exps", [k, n, 5]);
        let stack = ExpertStack::located(&info, &files, &runs, Some(&scale)).unwrap();
        for (e, want) in mats.iter().enumerate() {
            let m = stack.matrix(e as u32);
            assert_eq!(
                (m.rows, m.scale_plane),
                want.split_at(cp),
                "expert {e} over two files"
            );
            let w = runs.cut(&info, &files, e, scale[e]).unwrap();
            assert_eq!(
                (w.bytes, w.scale_plane),
                want.split_at(cp),
                "expert {e}'s weight"
            );
            let [(c, _), (s, _)] = runs.ranges(e).unwrap();
            assert_eq!((c, s), (e % 2, 1 - e % 2), "expert {e}'s shards");
        }
    }

    /// Every way located runs do not fit their stack is a named error, none
    /// a clamped or a defaulted read.
    #[test]
    fn located_runs_are_refused_by_name_where_they_do_not_fit() {
        let (k, n) = (96, 4);
        let (_, span, runs) = scattered(k, n, Order::Separated);
        let info = stack_info("exps", [k, n, 5]);
        let scale = scales_of_five();
        let (cp, sp) = (
            planes_codes_bytes(k, n) as u64,
            planes_scales_bytes(GgmlType::NVFP4_ROWS, k, n) as u64,
        );
        let files = Shards(vec![&span]);
        let refused = |info: &TensorInfo, runs: &StackRuns, scale: Option<&[f32]>| {
            ExpertStack::located(info, &files, runs, scale)
                .map(drop)
                .unwrap_err()
                .to_string()
        };
        let zero = |at: &[u64]| vec![0; at.len()];
        let planes = |codes: Vec<u64>, scales: Vec<u64>, cp: u64, sp: u64| {
            StackRuns::new(
                RowLayout::Planes,
                (zero(&codes), codes),
                (zero(&scales), scales),
                cp,
                sp,
            )
        };
        let (codes_at, scales_at) = (runs.codes_at.clone(), runs.scales_at.clone());

        let few = planes(codes_at[..4].to_vec(), scales_at[..4].to_vec(), cp, sp).unwrap();
        assert!(refused(&info, &few, Some(&scale)).contains("one offset an expert"));
        let lone = planes(codes_at.clone(), scales_at[..4].to_vec(), cp, sp).unwrap_err();
        assert!(
            lone.to_string()
                .contains("one scales run for every codes run")
        );
        let empty = planes(codes_at.clone(), scales_at.clone(), cp, 0).unwrap_err();
        assert!(
            empty
                .to_string()
                .contains("one scales run for every codes run")
        );
        let wide = planes(codes_at.clone(), scales_at.clone(), cp + 1, sp).unwrap();
        let wide = refused(&info, &wide, Some(&scale));
        assert!(
            wide.contains("the runs' bytes are the header's matrix"),
            "{wide}"
        );
        let past = |mut at: Vec<u64>| {
            at[2] = span.len() as u64 - 3;
            at
        };
        for (what, far) in [
            (
                "codes",
                planes(past(codes_at.clone()), scales_at.clone(), cp, sp),
            ),
            (
                "scales",
                planes(codes_at.clone(), past(scales_at.clone()), cp, sp),
            ),
        ] {
            let far = refused(&info, &far.unwrap(), Some(&scale));
            assert!(
                far.contains("exceeds the file"),
                "a {what} run past the file: {far}"
            );
        }

        let mut q4k = info.clone();
        q4k.ty = GgmlType::Q4_K;
        let planes_of_q4k = refused(&q4k, &runs, None);
        assert!(
            planes_of_q4k.contains("planes layout holds NVFP4_ROWS"),
            "{planes_of_q4k}"
        );
        let in_two = StackRuns::new(
            RowLayout::Planes,
            ([0, 0, 1, 0, 0].into(), codes_at.clone()),
            (zero(&scales_at), scales_at.clone()),
            cp,
            sp,
        )
        .unwrap();
        let in_two = refused(&info, &in_two, Some(&scale));
        assert!(in_two.contains("exps (shard 1)"), "{in_two}");
        let unnamed = StackRuns::new(
            RowLayout::Planes,
            (vec![0; 4], codes_at.clone()),
            (zero(&scales_at), scales_at.clone()),
            cp,
            sp,
        )
        .unwrap_err();
        assert!(
            unnamed.to_string().contains("names the shard it lies in"),
            "{unnamed}"
        );
        let rows = StackRuns::new(
            RowLayout::Rows,
            (zero(&codes_at), codes_at.clone()),
            (Vec::new(), Vec::new()),
            cp + sp,
            0,
        )
        .unwrap();
        let rows_of_fp4 = refused(&info, &rows, Some(&scale));
        assert!(
            rows_of_fp4.contains("located in no other layout"),
            "{rows_of_fp4}"
        );
        let second = StackRuns::new(
            RowLayout::Rows,
            (zero(&codes_at), codes_at.clone()),
            (zero(&scales_at), scales_at),
            cp,
            sp,
        );
        assert!(
            second
                .unwrap_err()
                .to_string()
                .contains("rows layout has no second run")
        );
        let r8 = StackRuns::new(
            RowLayout::R8,
            (zero(&codes_at), codes_at),
            (Vec::new(), Vec::new()),
            cp + sp,
            0,
        )
        .unwrap_err();
        assert!(r8.to_string().contains("r8 layout"), "{r8}");

        let none = refused(&info, &runs, None);
        assert!(
            none.contains("exps") && none.contains("tensor scale"),
            "{none}"
        );
        let short = refused(&info, &runs, Some(&scale[..4]));
        assert!(short.contains("tensor scale"), "{short}");
    }

    /// The scales a placement holds are checked as the ones beside a tensor
    /// are ([`gguf::tensor_scales`]): one an expert, each finite, for a type
    /// that reads a tensor scale, and none for another.
    #[test]
    fn a_placements_tensor_scales_are_checked_as_the_siblings_are() {
        let info = stack_info("exps", [96, 4, 5]);
        let scale = scales_of_five();
        let ok = placed_scales(&info, scale.clone()).unwrap().unwrap();
        assert_eq!(&ok[..], &scale[..]);
        let refused = |info: &TensorInfo, scales: Vec<f32>| {
            placed_scales(info, scales)
                .map(drop)
                .unwrap_err()
                .to_string()
        };
        let count = refused(&info, scale[..4].to_vec());
        assert!(
            count.contains("4 tensor scales") && count.contains("one an expert"),
            "{count}"
        );
        let none = refused(&info, Vec::new());
        assert!(none.contains("0 tensor scales"), "{none}");
        let mut nan = scale.clone();
        nan[3] = f32::NAN;
        assert!(refused(&info, nan).contains("[3] is NaN, not a finite value"));
        let mut q4k = info;
        q4k.ty = GgmlType::Q4_K;
        assert!(placed_scales(&q4k, Vec::new()).unwrap().is_none());
        assert!(refused(&q4k, scale).contains("none for another"));
    }

    /// A GGUF of the tensors `(name, type, dims, bytes)`, opened as a split in
    /// a directory of its own (removed on drop).
    pub(crate) struct File {
        dir: std::path::PathBuf,
        pub(crate) split: Split,
    }

    impl File {
        pub(crate) fn write(tag: &str, tensors: &[(&str, GgmlType, &[u64], &[u8])]) -> File {
            let dir =
                std::env::temp_dir().join(format!("bloomery-ops-{tag}-{}", std::process::id()));
            if dir.exists() {
                std::fs::remove_dir_all(&dir).unwrap();
            }
            std::fs::create_dir_all(&dir).unwrap();
            let path = dir.join("m.gguf");
            let decls = tensors
                .iter()
                .map(|&(name, ty, dims, b)| TensorDecl {
                    name: name.to_string(),
                    dims: dims.to_vec(),
                    type_id: ty.as_u32(),
                    nbytes: b.len() as u64,
                })
                .collect();
            let layout = Layout::new(&[], decls).unwrap();
            let mut w = Writer::new(std::fs::File::create(&path).unwrap(), layout).unwrap();
            for &(name, _, _, b) in tensors {
                w.tensor(name, b).unwrap();
            }
            w.finish().unwrap();
            File {
                split: Split::open(&path).unwrap(),
                dir,
            }
        }
    }

    impl Drop for File {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    /// The tensor scale of a stack has one owner whichever source filled it:
    /// the `<stem>.scale` sibling of a GGUF stack (read by `find`, refused by
    /// name where it is missing) or the placement's scales of a located stack.
    /// Either way `scale_of(e)` is the expert's, `expert(e)` carries it in its
    /// weight and `stack()` in its stack — for the equal runs of a GGUF's
    /// NVFP4 blocks and for the located runs of NVFP4_ROWS planes.
    #[test]
    fn a_stack_carries_its_expert_scales_from_either_source() {
        let (k, n, n_expert) = (64usize, 2usize, 3usize);
        let blocks = vec![0u8; n_expert * n * 36];
        let sibling: Vec<u8> = [0.25f32, 0.5, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let dims = [k as u64, n as u64, n_expert as u64];
        let sc_dims = [n_expert as u64];
        let bare = File::write("bare", &[("x.weight", GgmlType::NVFP4, &dims, &blocks)]);
        let missing = ShardTensor::find(&bare.split, "x.weight")
            .unwrap_err()
            .to_string();
        assert!(
            missing.contains("x.weight") && missing.contains("x.scale"),
            "{missing}"
        );
        let gguf = File::write(
            "sibling",
            &[
                ("x.weight", GgmlType::NVFP4, &dims, &blocks),
                ("x.scale", GgmlType::F32, &sc_dims, &sibling),
            ],
        );
        let t = ShardTensor::find(&gguf.split, "x.weight").unwrap();
        assert_eq!(t.layout(), RowLayout::Rows);
        let want = [0.25f32, 0.5, 4.0];
        for (e, &s) in want.iter().enumerate() {
            assert_eq!(t.scale_of(e).unwrap(), s, "sibling: expert {e}");
            assert_eq!(
                t.expert(&gguf.split, e).unwrap().scale,
                s,
                "sibling weight {e}"
            );
            assert_eq!(
                t.stack(&gguf.split).unwrap().scale(e as u32),
                s,
                "sibling stack {e}"
            );
        }
        assert!(
            t.scale_of(3)
                .unwrap_err()
                .to_string()
                .contains("expert 3 of x.weight")
        );

        // A located stack of planes in a file's own bytes, its scales the
        // placement's: the handle the split's placement makes.
        let (k, n) = (96, 4);
        let mats: Vec<Vec<u8>> = (0..5).map(|e| planes_matrix(k, n, 40 + e)).collect();
        let mut local = Vec::new();
        let at_local = place(&mut local, &mats, (k, n), Order::Separated);
        let file = File::write(
            "span",
            &[("span", GgmlType::I8, &[local.len() as u64], &local)],
        );
        let base = file.split.shard(0).unwrap().data_base();
        let shift = |v: &[u64]| v.iter().map(|&o| o + base).collect::<Vec<u64>>();
        let runs = StackRuns::new(
            RowLayout::Planes,
            (vec![0; 5], shift(&at_local.codes_at)),
            (vec![0; 5], shift(&at_local.scales_at)),
            at_local.codes_per,
            at_local.scales_per,
        )
        .unwrap();
        let info = stack_info("exps", [k, n, 5]);
        let scales = scales_of_five();
        let located = ShardTensor {
            shard: 0,
            scale: placed_scales(&info, scales.clone()).unwrap(),
            info,
            runs: Some(Arc::new(runs)),
        };
        assert_eq!(located.layout(), RowLayout::Planes);
        for (e, mat) in mats.iter().enumerate() {
            let (codes, plane) = mat.split_at(planes_codes_bytes(k, n));
            let w = located.expert(&file.split, e).unwrap();
            assert_eq!(
                (w.bytes, w.scale_plane, w.scale),
                (codes, plane, scales[e]),
                "located {e}"
            );
            let m = located.stack(&file.split).unwrap();
            assert_eq!(m.scale(e as u32), scales[e], "located stack {e}");
            assert_eq!(
                (m.matrix(e as u32).rows, m.matrix(e as u32).scale_plane),
                (codes, plane),
                "located stack {e}'s runs"
            );
        }
    }

    /// The union call takes `NVFP4_ROWS` in the planes layout and only there,
    /// and a type that reads a tensor scale only over a stack made with one an
    /// expert: each refusal is by name, before any kernel is asked for.
    #[test]
    fn a_union_stack_refuses_what_would_be_dotted_at_the_wrong_layout_or_scale() {
        let (k, n) = (128, 4);
        let info = stack_info("exps", [k, n, 3]);
        let (cp, sp) = (
            planes_codes_bytes(k, n),
            planes_scales_bytes(GgmlType::NVFP4_ROWS, k, n),
        );
        let bytes = vec![0u8; 3 * (cp + sp)];
        let scale = [1.0f32; 3];
        let rows = ExpertStack::of(&info, &bytes, Some(&scale)).unwrap();
        let e = UnionStack::of(&rows, "the gate", k, n)
            .map(drop)
            .unwrap_err();
        assert!(e.to_string().contains("read in no other layout"), "{e}");
        let at = |s: usize, e: usize| (e * (cp + sp) + s * cp) as u64;
        let runs = StackRuns::new(
            RowLayout::Planes,
            (vec![0; 3], (0..3).map(|e| at(0, e)).collect()),
            (vec![0; 3], (0..3).map(|e| at(0, e) + cp as u64).collect()),
            cp as u64,
            sp as u64,
        )
        .unwrap();
        let files = Shards(vec![&bytes]);
        let planes = ExpertStack::located(&info, &files, &runs, Some(&scale)).unwrap();
        UnionStack::of(&planes, "the gate", k, n).expect("planes NVFP4_ROWS with its scales");
        for ty in [GgmlType::NVFP4, GgmlType::NVFP4_ROWS] {
            let mut unscaled = info.clone();
            unscaled.ty = ty;
            let e = ExpertStack::of(&unscaled, &bytes, None)
                .map(drop)
                .unwrap_err();
            let e = e.to_string();
            assert!(
                e.contains("exps") && e.contains("tensor scale"),
                "{ty}: {e}"
            );
        }
    }

    /// `n` rows of `k` values whose every 32-value block has one scale, a
    /// power of two in both its groups: the rows an MXFP4 kernel reads too.
    fn pow2_matrix(k: usize, n: usize, seed: u64) -> Vec<u8> {
        let mut m = planes_matrix(k, n, seed);
        let mut st = seed ^ 0x5eed;
        let codes = n * k / 2;
        for r in 0..n {
            for b in 0..k / 32 {
                let byte = ((3 + next(&mut st) % 8) << 3) as u8;
                m[codes + r * (k / 16) + 2 * b..][..2].fill(byte);
            }
        }
        m
    }

    /// One planes row as the MXFP4 row of the same values: block `b`'s E8M0
    /// scale (2^(e − 7) as `e + 120`) then its 16 bytes, value `j` the low
    /// nibble of byte `j` and `j + 16` the high.
    fn mxfp4_row(codes: &[u8], scales: &[u8], k: usize) -> Vec<u8> {
        let mut row = Vec::new();
        for b in 0..k / 32 {
            let code = |j: usize| {
                let byte = codes[16 * b + j / 2];
                if j.is_multiple_of(2) {
                    byte & 0xF
                } else {
                    byte >> 4
                }
            };
            row.push((scales[2 * b] >> 3) + 120);
            row.extend((0..16).map(|j| code(j) | (code(j + 16) << 4)));
        }
        row
    }

    fn column(k: usize, c: usize, seed: u64) -> Vec<f32> {
        let mut st = seed + c as u64;
        (0..k)
            .map(|_| (next(&mut st) % 2001) as f32 / 2000.0 - 0.5)
            .collect()
    }

    /// A planes matrix through the dispatch writes, for every (row, column),
    /// the planes row dot times its tensor scale, whether its scales run
    /// follows its codes run or lies a region away and whether its columns
    /// fit one tile run or take two (eleven: eight and three); that dot is
    /// qdot's own MXFP4 kernel's value on the same rows (a layout both
    /// kernels read: within f32's summation order), and the dequantized
    /// row's against the unquantized column within the activation's half
    /// step a value.
    #[test]
    fn a_planes_matrix_dots_to_its_dequantized_rows() {
        for (order, (k, cols)) in super::planes_tests::ORDERS
            .into_iter()
            .flat_map(|o| [(96, 1), (160, 3), (640, 2), (160, 11)].map(|kc| (o, kc)))
        {
            let n = 9;
            let scale = 0.37f32;
            let m = pow2_matrix(k, n, 7 + k as u64);
            let info = stack_info("w", [k, n, 1]);
            let mut span = vec![0xEE; 3];
            let runs = place(&mut span, std::slice::from_ref(&m), (k, n), order);
            let files = Shards(vec![&span]);
            let w = runs.cut(&info, &files, 0, scale).unwrap();
            let xs: Vec<Vec<f32>> = (0..cols).map(|c| column(k, c, 41)).collect();
            let x = Tensor2::from_vec(k, cols, xs.concat());
            let mut out = [Tensor2::zeros(n, cols)];
            matmul_q_group_into("test", &[w], &[&x], &mut out).unwrap();
            let (codes, scales) = m.split_at(n * k / 2);
            for (c, xc) in xs.iter().enumerate() {
                let mut acol = vec![0u8; qdot::col_bytes(GgmlType::NVFP4_ROWS, k)];
                qdot::quantize_col(GgmlType::NVFP4_ROWS, xc, &mut acol);
                for r in 0..n {
                    let (cr, sr) = (
                        &codes[r * k / 2..][..k / 2],
                        &scales[r * k / 16..][..k / 16],
                    );
                    let got = out[0].data[c * n + r];
                    let dot = qdot::dot_nvfp4_planes_row(cr, sr, &acol, k);
                    assert_eq!(
                        got.to_bits(),
                        (dot * scale).to_bits(),
                        "{order:?} k {k} row {r} column {c}"
                    );
                    let mx =
                        qdot::dot_row(GgmlType::MXFP4, &mxfp4_row(cr, sr, k), &acol, k).unwrap();
                    assert!(
                        (dot - mx).abs() <= 1e-5 * (mx.abs() + 1.0),
                        "k {k} row {r} column {c}: planes {dot} against qdot's MXFP4 {mx}"
                    );
                    let mut w = vec![0.0f32; k];
                    Nvfp4Rows::new(1.0).decode_planes(cr, sr, &mut w).unwrap();
                    let exact: f64 = w
                        .iter()
                        .zip(xc)
                        .map(|(a, b)| f64::from(*a) * f64::from(*b))
                        .sum();
                    let half_step: f64 = (0..k / 32)
                        .map(|b| {
                            let xb = &xc[32 * b..32 * b + 32];
                            let amax = xb.iter().fold(0.0f32, |a, v| a.max(v.abs()));
                            let wsum: f32 = w[32 * b..32 * b + 32].iter().map(|v| v.abs()).sum();
                            f64::from(wsum) * f64::from(amax) / 127.0 / 2.0
                        })
                        .sum();
                    let band = f64::from(scale) * (half_step * 1.05 + 1e-5 * exact.abs() + 1e-4);
                    assert!(
                        (f64::from(got) - f64::from(scale) * exact).abs() <= band,
                        "k {k} row {r} column {c}: {got} against the dequantized {}",
                        f64::from(scale) * exact
                    );
                }
            }
        }
    }

    /// One `MXFP4_ROWS` planes row as ggml's MXFP4 blocks: per 32-value block its scale byte, then
    /// 16 bytes with value `j` the low nibble of byte `j` and value `j + 16` the high, where the
    /// planes hold value `2i` and `2i + 1` of code byte `i`.
    fn mxfp4_blocks(codes: &[u8], scales: &[u8], k: usize) -> Vec<u8> {
        let mut row = Vec::new();
        for b in 0..k / 32 {
            let code = |j: usize| {
                let byte = codes[16 * b + j / 2];
                if j.is_multiple_of(2) {
                    byte & 0xF
                } else {
                    byte >> 4
                }
            };
            row.push(scales[b]);
            row.extend((0..16).map(|j| code(j) | (code(j + 16) << 4)));
        }
        row
    }

    /// An `MXFP4_ROWS` stack is the folder's own planes of OCP MXFP4 and holds no tensor scale:
    /// located over scattered runs it cuts each matrix at its two runs with the scale 1, and every
    /// (row, column) the dispatch writes is qdot's planes dot and, bit for bit, its MXFP4 kernel's on
    /// the same row in ggml's blocks, whether the scales run follows the codes run or lies a region
    /// away and whether the columns take one tile run or two. That value is within the activation's
    /// half step of the dequantized row against the unquantized column. Runs sized as NVFP4's (a scale
    /// a 16 values) or a rows layout are refused by name. FAIL-first: the scale plane cut at k / 16
    /// bytes a row reads another block's scale for every row but the first.
    #[test]
    fn a_located_mxfp4_stack_holds_no_tensor_scale_and_dots_as_the_blocks_do() {
        let ty = GgmlType::MXFP4_ROWS;
        for (order, (k, cols)) in super::planes_tests::ORDERS
            .into_iter()
            .flat_map(|o| [(96, 1), (160, 3), (640, 2), (160, 11)].map(|kc| (o, kc)))
        {
            let n = 9;
            let mats: Vec<Vec<u8>> = (0..3)
                .map(|e| planes_matrix_of(ty, k, n, 7 + e + k as u64))
                .collect();
            let info = stack_info_of(ty, "w", [k, n, 3]);
            let mut span = vec![0xEE; 3];
            let runs = place_of(ty, &mut span, &mats, (k, n), order);
            let files = Shards(vec![&span]);
            let stack = ExpertStack::located(&info, &files, &runs, None).unwrap();
            for (e, m) in mats.iter().enumerate() {
                let (codes, scales) = m.split_at(n * k / 2);
                let got = stack.matrix(e as u32);
                assert_eq!(
                    (got.rows, got.scale_plane),
                    (codes, scales),
                    "{order:?} k {k} expert {e}'s runs"
                );
                assert_eq!(stack.scale(e as u32), 1.0, "{order:?} k {k} expert {e}");
                let w = runs.cut(&info, &files, e, 1.0).unwrap();
                assert_eq!(
                    (w.ty, w.layout, w.scale, w.bytes, w.scale_plane),
                    (ty, RowLayout::Planes, 1.0, codes, scales),
                    "{order:?} k {k} expert {e}'s weight"
                );
            }
            let m = &mats[1];
            let w = runs.cut(&info, &files, 1, 1.0).unwrap();
            let xs: Vec<Vec<f32>> = (0..cols).map(|c| column(k, c, 53)).collect();
            let x = Tensor2::from_vec(k, cols, xs.concat());
            let mut out = [Tensor2::zeros(n, cols)];
            matmul_q_group_into("test", &[w], &[&x], &mut out).unwrap();
            let (codes, scales) = m.split_at(n * k / 2);
            for (c, xc) in xs.iter().enumerate() {
                let mut acol = vec![0u8; qdot::col_bytes(ty, k)];
                qdot::quantize_col(ty, xc, &mut acol);
                for r in 0..n {
                    let (cr, sr) = (
                        &codes[r * k / 2..][..k / 2],
                        &scales[r * k / 32..][..k / 32],
                    );
                    let at = format!("{order:?} k {k} row {r} column {c}");
                    let got = out[0].data[c * n + r];
                    let planes = qdot::dot_mxfp4_planes_row(cr, sr, &acol, k);
                    assert_eq!(
                        got.to_bits(),
                        planes.to_bits(),
                        "{at}: dispatch against the planes dot"
                    );
                    let blocks = mxfp4_blocks(cr, sr, k);
                    let via = qdot::dot_row(GgmlType::MXFP4, &blocks, &acol, k).unwrap();
                    assert_eq!(
                        planes.to_bits(),
                        via.to_bits(),
                        "{at}: planes against ggml's blocks"
                    );
                    let mut w = vec![0.0f32; k];
                    gguf::quant::dequant_row(GgmlType::MXFP4, &blocks, &mut w).unwrap();
                    let exact: f64 = w
                        .iter()
                        .zip(xc)
                        .map(|(a, b)| f64::from(*a) * f64::from(*b))
                        .sum();
                    let half_step: f64 = (0..k / 32)
                        .map(|b| {
                            let xb = &xc[32 * b..32 * b + 32];
                            let amax = xb.iter().fold(0.0f32, |a, v| a.max(v.abs()));
                            let wsum: f32 = w[32 * b..32 * b + 32].iter().map(|v| v.abs()).sum();
                            f64::from(wsum) * f64::from(amax) / 127.0 / 2.0
                        })
                        .sum();
                    let band = half_step * 1.05 + 1e-5 * exact.abs() + 1e-4;
                    assert!(
                        (f64::from(got) - exact).abs() <= band,
                        "{at}: {got} against the dequantized {exact}"
                    );
                }
            }
        }
        // Runs of NVFP4's scale plane (a scale a 16 values), and the rows layout, fit no MXFP4_ROWS stack.
        let (k, n) = (96, 4);
        let info = stack_info_of(ty, "w", [k, n, 3]);
        let bytes = vec![0u8; 3 * (planes_codes_bytes(k, n) + planes_scales_bytes(ty, k, n))];
        let files = Shards(vec![&bytes]);
        let (cp, sp) = (
            planes_codes_bytes(k, n) as u64,
            planes_scales_bytes(ty, k, n) as u64,
        );
        let runs = |layout, sp: u64, scales: Vec<u64>| {
            StackRuns::new(
                layout,
                (vec![0; 3], (0..3).map(|e| e as u64 * (cp + sp)).collect()),
                (vec![0; scales.len()], scales),
                cp,
                sp,
            )
            .unwrap()
        };
        let at = |sp: u64| {
            (0..3)
                .map(|e| e as u64 * (cp + sp) + cp)
                .collect::<Vec<_>>()
        };
        let nvfp4_sized = runs(RowLayout::Planes, sp * 2, at(sp * 2));
        let e = ExpertStack::located(&info, &files, &nvfp4_sized, None)
            .map(drop)
            .unwrap_err()
            .to_string();
        assert!(e.contains("the runs' bytes are the header's matrix"), "{e}");
        let rows = StackRuns::new(
            RowLayout::Rows,
            (vec![0; 3], (0..3).map(|e| e * (cp + sp)).collect()),
            (vec![], vec![]),
            cp + sp,
            0,
        )
        .unwrap();
        let e = ExpertStack::located(&info, &files, &rows, None)
            .map(drop)
            .unwrap_err()
            .to_string();
        assert!(e.contains("located in no other layout"), "{e}");
        let mut blocks = info;
        blocks.ty = GgmlType::MXFP4;
        let good = runs(RowLayout::Planes, sp, at(sp));
        let e = ExpertStack::located(&blocks, &files, &good, None)
            .map(drop)
            .unwrap_err()
            .to_string();
        assert!(e.contains("located in no other layout"), "{e}");
    }

    #[test]
    fn post_norm_add_normed_rows_matches_add_normed_bit_for_bit() {
        let width = 137usize;
        for n_entries in [1usize, 6, 17] {
            let rows: Vec<Vec<f32>> = (0..n_entries)
                .map(|i| {
                    (0..width)
                        .map(|j| ((i * 31 + j * 17) as f32 * 0.13).sin())
                        .collect()
                })
                .collect();
            let entries: Vec<(u32, f32, &[f32])> = rows
                .iter()
                .enumerate()
                .map(|(i, r)| (i as u32, 0.15 + i as f32 * 0.07, r.as_slice()))
                .collect();

            let gain_scaled: Vec<f32> = (0..width).map(|j| 0.8 + (j as f32 * 0.01)).collect();
            let post_scaled =
                super::PostNorm::new(gain_scaled, 1e-6).expect("valid scaled PostNorm");

            let gain_per_expert: Vec<f32> = (0..n_entries * width)
                .map(|j| 0.7 + ((j % 29) as f32 * 0.03))
                .collect();
            let post_per_expert = super::PostNorm::per_expert(gain_per_expert, n_entries, 1e-6)
                .expect("valid per-expert PostNorm");

            for post in [&post_scaled, &post_per_expert] {
                for clear in [true, false] {
                    let seed: Vec<f32> = (0..width).map(|j| (j as f32 * 0.05).cos()).collect();
                    let mut want = seed.clone();
                    if clear {
                        want.fill(0.0);
                    }
                    for &(e, w, row) in &entries {
                        post.add_normed(&mut want, e, w, row);
                    }
                    let mut got = seed;
                    if clear {
                        post.write_normed_rows(&mut got, &entries);
                    } else {
                        post.add_normed_rows(&mut got, &entries);
                    }
                    for j in 0..width {
                        assert_eq!(
                            got[j].to_bits(),
                            want[j].to_bits(),
                            "n_entries={n_entries} clear={clear} idx={j} differs"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn rescale_rows_parallel_matches_serial_bit_for_bit() {
        let width = 1024usize;
        let n_rows = 17usize;
        let scales: Vec<std::sync::atomic::AtomicU32> = (0..n_rows)
            .map(|r| {
                let s = if r % 3 == 0 {
                    1.0f32
                } else {
                    2.0f32.powi((r % 5) as i32 + 1)
                };
                std::sync::atomic::AtomicU32::new(s.to_bits())
            })
            .collect();
        let seed: Vec<f32> = (0..n_rows * width)
            .map(|i| ((i % 251) as f32 - 125.0) * 0.01)
            .collect();
        let mut want = seed.clone();
        for (row, scale) in want.chunks_exact_mut(width).zip(&scales) {
            let s = f32::from_bits(scale.load(std::sync::atomic::Ordering::Relaxed));
            for v in row {
                *v *= s;
            }
        }
        let mut got = seed;
        super::rescale_rows(&mut got, width, &scales);
        for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "parallel rescale differed at idx {i}"
            );
        }
    }
}
