//! A block draft whose head corrects each row's logits by the id the row before took, through a
//! low-rank gated product of the row itself and that id's embedding ([`HeadTail::Correction`],
//! Hy4.1-flash's DFly2.1), and the launches such a draft's block needs around the latent flash.
//!
//! [`HeadTail::Correction`]: super::head::HeadTail::Correction
//!
//! # The correction
//!
//! Row `c` of a block of `m`, `h_c` its row after the head's norm, `p` the id before it (`first[0]`
//! for row 0, row `c − 1`'s argmax after it):
//!
//! ```text
//! g, u    = GU_h · norm_h(h_c) + GU_e · norm_e(E[p])     (gate rows, then up rows)
//! low     = slot_scale[c] · D · (silu(g) ⊙ u)            (rank values)
//! logits += O · low
//! conf    = sigmoid(w · [h_c | low] + b)
//! ```
//!
//! The hidden half `GU_h · norm_h(h)` runs once over all rows before the loop, so a row's own launch
//! reads the embedding half alone. `norm_e(E[p])` is read from a table of the normed rows in f16, made
//! at load, in mapped host memory (a 120,832 × 3,072 table is 742 MB the card does not hold): a row
//! reads one table row of it. The confidences are one product over the block's `[h | low]` rows after
//! the loop, before the bias and the sigmoid, which the host takes with the readback.
//!
//! A row is eight launches ([`ROW_LAUNCHES`]); an id at or past the table raises
//! [`FaultSite::TokenId`] and fills the row with NaN.
//!
//! # The block's launches
//!
//! [`CorrectionKernels::enqueue_lists`] writes a draft layer's list of cache rows a block row: the
//! target's list of its last kept row, then the block's rows up to the row's own (the block is
//! causal). [`CorrectionKernels::enqueue_fuse`] adds the fused row under a gate a block row.

use std::sync::Arc;

use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::float::{add_rn_f32, mul_rn_f32};
use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread};
use cuda_host::cuda_module;
use gguf::quant::f32_to_f16_bits;

use super::{InPlace, Q8Rows};
use crate::cores::half_to_f32;
use crate::elem::silu_mul;
use crate::graph::MappedHost;
use crate::{DeviceTensor, FaultSink, FaultSite, GpuError, launch_u32};

const THREADS: u32 = 256;

/// Launches of one row of the loop: the embedding row, its half of the gate and up product, the
/// gated product, the down product, the scale, the out product, its add and the argmax.
pub const ROW_LAUNCHES: usize = 8;

/// Launches of a block outside the loop: the hidden norm, the hidden half, the confidence product.
pub const BLOCK_LAUNCHES: usize = 3;

#[cuda_module]
mod correction_kernels {
    use super::*;

    /// Row `row`'s previous id's table row, widened to f32 (module doc). Thread `i < hidden`.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            table.len() >= n_ids * hidden,
            first.len() >= 1,
            tok.len() >= m,
            row < m,
            y.len() >= hidden
        )
    )]
    #[allow(clippy::too_many_arguments)]
    pub fn correction_embed(
        table: &[u16],
        first: &[u32],
        tok: &[u32],
        n_ids: u32,
        hidden: u32,
        m: u32,
        row: u32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
    ) {
        // `m` is read by the launch contract only (`row < m`).
        let _ = m;
        let i = thread::index_1d().get();
        // SAFETY: first.len() >= 1, and row - 1 < m <= tok.len() for a row past the first, by the
        // launch contract.
        let p = unsafe {
            if row == 0 {
                *first.get_unchecked(0)
            } else {
                *tok.get_unchecked(row as usize - 1)
            }
        };
        if i == 0 && p >= n_ids {
            fault.raise(FaultSite::TokenId);
        }
        if i >= hidden as usize {
            return;
        }
        let v = if p < n_ids {
            // SAFETY: p < n_ids and i < hidden, so the value is inside n_ids * hidden <= table.len().
            half_to_f32(unsafe { *table.get_unchecked(p as usize * hidden as usize + i) })
        } else {
            f32::NAN
        };
        // SAFETY: i < hidden <= y.len(); thread i alone writes it.
        unsafe {
            *y.get_unchecked_mut(i) = v;
        }
    }

    /// `y[i] = silu(h[i] + e[i]) · (h[inter + i] + e[inter + i])`, `h` row `row` of `gu` (`2 · inter`
    /// values a row, gate then up).
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            gu.len() >= (row + 1) * 2 * inter,
            e.len() >= 2 * inter,
            y.len() >= inter
        )
    )]
    pub fn correction_gated(
        gu: &[f32],
        e: &[f32],
        inter: u32,
        row: u32,
        mut y: DisjointSlice<f32>,
    ) {
        let i = thread::index_1d().get();
        let n = inter as usize;
        if i >= n {
            return;
        }
        let at = row as usize * 2 * n + i;
        // SAFETY: i < n, so at + n < (row + 1) * 2n <= gu.len() and i + n < 2n <= e.len(); thread i
        // alone writes y[i], i < n <= y.len().
        unsafe {
            let g = add_rn_f32(*gu.get_unchecked(at), *e.get_unchecked(i));
            let u = add_rn_f32(*gu.get_unchecked(at + n), *e.get_unchecked(i + n));
            *y.get_unchecked_mut(i) = silu_mul(g, u);
        }
    }

    /// Row `row`'s scaled low row `low[i] · scale[row]` into `s` (`rank` values), and the confidence
    /// product's input row `[normed row | scaled low]` into `cx` at row `row`.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            low.len() >= rank,
            scale.len() >= row + 1,
            normed.len() >= (row + 1) * hidden,
            s.len() >= rank,
            cx.len() >= (row + 1) * (hidden + rank)
        )
    )]
    #[allow(clippy::too_many_arguments)]
    pub fn correction_low(
        low: &[f32],
        scale: &[f32],
        normed: &[f32],
        hidden: u32,
        rank: u32,
        row: u32,
        mut s: DisjointSlice<f32>,
        mut cx: DisjointSlice<f32>,
    ) {
        let i = thread::index_1d().get();
        let (h, r, row) = (hidden as usize, rank as usize, row as usize);
        if i >= h + r {
            return;
        }
        let v = if i < h {
            // SAFETY: row * h + i < (row + 1) * h <= normed.len() by the launch contract.
            unsafe { *normed.get_unchecked(row * h + i) }
        } else {
            let k = i - h;
            // SAFETY: k < rank <= low.len() and row < scale.len() by the launch contract.
            let v = unsafe { mul_rn_f32(*low.get_unchecked(k), *scale.get_unchecked(row)) };
            // SAFETY: k < rank <= s.len(); thread h + k alone writes it.
            unsafe {
                *s.get_unchecked_mut(k) = v;
            }
            v
        };
        // SAFETY: row * (h + r) + i < (row + 1) * (h + r) <= cx.len(); one thread a value.
        unsafe {
            *cx.get_unchecked_mut(row * (h + r) + i) = v;
        }
    }

    /// Block row `j`'s list of cache rows (module doc): the first `counts[src]` words of the target's
    /// list row `src = words[1]`, then `words[0] ..= words[0] + j`; `out_n[j]` its length. A count
    /// past the target's list width, a source row past `src_rows` or a block row past `cache_rows`
    /// raises [`FaultSite::KeyCount`], and the row's list is then store row 0 alone, which any store
    /// holds.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            words.len() >= 2,
            list.len() >= src_rows * top_k,
            counts.len() >= src_rows,
            src_rows >= 1,
            stride >= top_k + m,
            out.len() >= m * stride,
            out_n.len() >= m
        )
    )]
    #[allow(clippy::too_many_arguments)]
    pub fn correction_lists(
        words: &[u32],
        list: &[u32],
        counts: &[u32],
        src_rows: u32,
        top_k: u32,
        cache_rows: u32,
        stride: u32,
        m: u32,
        fault: FaultSink,
        mut out: DisjointSlice<u32>,
        mut out_n: DisjointSlice<u32>,
    ) {
        let t = thread::index_1d().get();
        let (stride, m, top_k) = (stride as usize, m as usize, top_k as usize);
        if t >= m * stride {
            return;
        }
        let (j, i) = (t / stride, t % stride);
        // SAFETY: words.len() >= 2 by the launch contract.
        let (pos, src) = unsafe { (*words.get_unchecked(0), *words.get_unchecked(1)) };
        let live = src < src_rows;
        let src = if live { src as usize } else { 0 };
        // SAFETY: src < src_rows <= counts.len().
        let n = unsafe { *counts.get_unchecked(src) } as usize;
        let ok = live && n <= top_k && pos as usize + m <= cache_rows as usize;
        if !ok && t == 0 {
            fault.raise(FaultSite::KeyCount);
        }
        let (n, rows) = if ok { (n, j + 1) } else { (0, 1) };
        let v = if i < n {
            // SAFETY: src < src_rows and i < n <= top_k, inside src_rows * top_k <= list.len().
            unsafe { *list.get_unchecked(src * top_k + i) }
        } else if i < n + rows {
            if ok { pos + (i - n) as u32 } else { 0 }
        } else {
            return;
        };
        // SAFETY: t < m * stride <= out.len(), one thread a word; j < m <= out_n.len(), written by
        // the row's thread i = 0 alone.
        unsafe {
            *out.get_unchecked_mut(t) = v;
            if i == 0 {
                *out_n.get_unchecked_mut(j) = (n + rows) as u32;
            }
        }
    }

    /// `x[r][i] += gates[r][i] · f[i]` over the first `rows` rows of `hidden` values.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            gates.len() >= rows * hidden,
            f.len() >= hidden,
            x.len() >= rows * hidden
        )
    )]
    pub fn correction_fuse(
        gates: &[f32],
        f: &[f32],
        hidden: u32,
        rows: u32,
        mut x: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get();
        let h = hidden as usize;
        if t >= rows as usize * h {
            return;
        }
        // SAFETY: t < rows * h <= gates.len(), x.len() and t % h < h <= f.len(); one thread a value.
        unsafe {
            let v = mul_rn_f32(*gates.get_unchecked(t), *f.get_unchecked(t % h));
            let x = x.get_unchecked_mut(t);
            *x = add_rn_f32(*x, v);
        }
    }
}

/// An id's embedding row, written into the slice.
pub type EmbedRow<'a> = dyn Fn(u32, &mut [f32]) -> Result<(), GpuError> + Sync + 'a;

/// The correction's previous ids' rows: `norm_e(E[id])` for every id of the vocabulary, f16, in host
/// memory the card reads in place.
pub struct EmbedRows {
    /// Declared first: the window goes before the memory it names.
    view: InPlace<u16>,
    _page: MappedHost,
}

impl EmbedRows {
    /// The table of `n_ids` rows of `hidden` values, `row(id, out)` writing id `id`'s embedding: each
    /// row RMS-normed (`eps`) under `gain` and rounded to f16. A row past f16 is refused by name.
    /// Load-time only.
    pub fn new(
        ctx: &Arc<CudaContext>,
        (n_ids, hidden): (usize, usize),
        (gain, eps): (&[f32], f32),
        row: &EmbedRow<'_>,
    ) -> Result<EmbedRows, GpuError> {
        const WHAT: &str = "dspark::EmbedRows";
        let refuse = |detail: String| GpuError::shape(WHAT, detail);
        let vals = n_ids
            .checked_mul(hidden)
            .filter(|&n| n > 0 && gain.len() == hidden && u32::try_from(n_ids).is_ok())
            .ok_or_else(|| {
                refuse(format!(
                    "{n_ids} rows of {hidden} values under a gain of {}",
                    gain.len()
                ))
            })?;
        let page = MappedHost::new(ctx, vals * size_of::<u16>(), WHAT)?;
        // SAFETY: the page holds `vals` u16 (its allocation is page-aligned), zeroed, and nothing else
        // reaches it before this function returns.
        let table = unsafe { std::slice::from_raw_parts_mut(page.host_at(0).cast::<u16>(), vals) };
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(16));
        let per = n_ids.div_ceil(threads);
        std::thread::scope(|sc| {
            let hands: Vec<_> = table
                .chunks_mut(per * hidden)
                .enumerate()
                .map(|(c, chunk)| {
                    sc.spawn(move || {
                        let mut e = vec![0f32; hidden];
                        for (r, dst) in chunk.chunks_exact_mut(hidden).enumerate() {
                            let id = c * per + r;
                            row(id as u32, &mut e)?;
                            normed_f16(&e, gain, eps, dst).map_err(|why| {
                                GpuError::shape(WHAT, format!("id {id}'s embedding {why}"))
                            })?;
                        }
                        Ok::<(), GpuError>(())
                    })
                })
                .collect();
            for h in hands {
                h.join().map_err(|_| GpuError::State {
                    what: WHAT,
                    missing: "a table thread that ran to its end",
                })??;
            }
            Ok::<(), GpuError>(())
        })?;
        // SAFETY: the window is the page's own `n_ids * hidden` u16 at its device address, and the
        // page outlives it (`EmbedRows` drops the view first).
        let w = unsafe { DeviceTensor::window(page.dev_at(0), n_ids, hidden, ctx) };
        let view = InPlace { w };
        Ok(EmbedRows { view, _page: page })
    }

    /// The table's ids.
    #[must_use]
    pub fn ids(&self) -> usize {
        self.view.w.rows()
    }

    /// The host bytes it holds.
    #[must_use]
    pub fn host_bytes(&self) -> usize {
        self._page.bytes()
    }

    fn hidden(&self) -> usize {
        self.view.w.cols()
    }
}

/// `x / rms(x) · gain` rounded to f16, or why the row has no such form.
fn normed_f16(x: &[f32], gain: &[f32], eps: f32, out: &mut [u16]) -> Result<(), &'static str> {
    let ms = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (ms + f64::from(eps)).sqrt();
    for ((o, &v), &g) in out.iter_mut().zip(x).zip(gain) {
        let y = (f64::from(v) * inv * f64::from(g)) as f32;
        if !y.is_finite() || y.abs() > 65504.0 {
            return Err("has a normed value past f16");
        }
        *o = f32_to_f16_bits(y);
    }
    Ok(())
}

/// The correction's weights on the card (module doc's names).
pub struct CorrectionTail {
    /// The gain of `norm_h`, over the rows the head's norm leaves.
    pub hidden_norm: DeviceBuffer<f32>,
    /// `norm_h`'s epsilon.
    pub eps: f32,
    /// The hidden half of the gate and up rows: `2 · inter` rows of `hidden` values, gate then up.
    pub gu_h: Q8Rows,
    /// Their embedding half.
    pub gu_e: Q8Rows,
    /// `D`: `rank` rows of `inter` values.
    pub down: Q8Rows,
    /// `O`: a row of `rank` values a head id.
    pub out: Q8Rows,
    /// A scale a drafting row.
    pub slot_scale: DeviceBuffer<f32>,
    /// `norm_e(E)`.
    pub embed: EmbedRows,
    /// The confidence head's weight, one row of `hidden + rank` values.
    pub conf: DeviceTensor<f32>,
    /// Its bias.
    pub conf_b: f32,
}

impl CorrectionTail {
    /// The low row's values.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.out.d.cols() * 32
    }

    /// The gated product's width.
    #[must_use]
    pub fn inter(&self) -> usize {
        self.down.d.cols() * 32
    }

    /// The rows that draft: one a slot scale.
    #[must_use]
    pub fn slots(&self) -> usize {
        self.slot_scale.len()
    }

    /// Refuse by name weights the loop has no launch for, over a head of `n_head` ids and rows of
    /// `hidden` values.
    pub(super) fn check(&self, n_head: usize, hidden: usize) -> Result<(), GpuError> {
        let (rank, inter) = (self.rank(), self.inter());
        let q8 = |name: &'static str, w: &Q8Rows, rows: usize, k: usize| {
            (name, (w.d.rows(), w.d.cols() * 32), (rows, k))
        };
        let want = [
            q8("the hidden half", &self.gu_h, 2 * inter, hidden),
            q8("the embedding half", &self.gu_e, 2 * inter, hidden),
            q8("down_proj", &self.down, rank, inter),
            q8("out_proj", &self.out, n_head, rank),
            (
                "the embedding rows",
                (self.embed.ids(), self.embed.hidden()),
                (n_head, hidden),
            ),
            (
                "the confidence row",
                (self.conf.rows(), self.conf.cols()),
                (1, hidden + rank),
            ),
            ("hidden_norm", (1, self.hidden_norm.len()), (1, hidden)),
        ];
        for (name, have, need) in want {
            if have != need || need.0 == 0 || need.1 == 0 {
                return Err(GpuError::shape(
                    "dspark::CorrectionTail",
                    format!("{name} is {have:?}; the head needs {need:?}"),
                ));
            }
        }
        if self.slots() == 0 {
            return Err(GpuError::shape(
                "dspark::CorrectionTail",
                "no slot scale: a scale a drafting row",
            ));
        }
        Ok(())
    }
}

/// Where a layer's lists come from: the target's list of its last pass and the words that say which
/// of its rows and where the block stands.
pub struct ListArgs<'a> {
    /// `[the block's first cache row, the target list's row]`.
    pub words: &'a DeviceBuffer<u32>,
    /// The target's lists, rows of `top_k` words.
    pub list: &'a DeviceBuffer<u32>,
    /// Each row's live length.
    pub counts: &'a DeviceBuffer<u32>,
    pub top_k: usize,
    /// The cache's rows: a block row past them faults.
    pub cache_rows: usize,
    /// Words a written row holds.
    pub stride: usize,
    pub m: usize,
    pub fault: FaultSink,
    pub out: &'a mut DeviceBuffer<u32>,
    pub out_n: &'a mut DeviceBuffer<u32>,
}

/// The loaded module. Owns no stream.
pub struct CorrectionKernels {
    module: correction_kernels::LoadedModule,
}

/// The one-dimensional launch over `n` threads' work.
fn grid(what: &'static str, n: usize) -> Result<LaunchConfig1D, GpuError> {
    let grid = launch_u32(what, "grid", n.div_ceil(THREADS as usize))?;
    Ok(LaunchConfig1D::new(grid, THREADS, 0))
}

impl CorrectionKernels {
    /// Load this module's device bundle into `ctx`. Load-time only.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<CorrectionKernels, GpuError> {
        // SAFETY: this crate owns the embedded device bundle produced for the module above; the
        // launchers check its launch contracts.
        let module = unsafe { crate::shared_module!(correction_kernels, ctx)? };
        Ok(CorrectionKernels { module })
    }

    /// Row `row`'s previous id's table row into `y` (`correction_embed`). Asynchronous,
    /// allocation-free, capturable, as every launcher here.
    pub(super) fn enqueue_embed(
        &self,
        stream: &CudaStream,
        embed: &EmbedRows,
        (first, tok): (&DeviceBuffer<u32>, &DeviceBuffer<u32>),
        (m, row): (usize, usize),
        fault: FaultSink,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "CorrectionKernels::enqueue_embed";
        let (n_ids, hidden) = (embed.ids(), embed.hidden());
        if first.is_empty() || tok.len() < m || row >= m || y.len() < hidden {
            return Err(GpuError::shape(
                what,
                format!(
                    "row {row} of {m} over {} ids of words, a row of {hidden} into {}",
                    tok.len(),
                    y.len()
                ),
            ));
        }
        let prep = self.module.prepare_correction_embed(grid(what, hidden)?)?;
        self.module.correction_embed(
            stream,
            &prep,
            embed.view.w.buf(),
            first,
            tok,
            launch_u32(what, "n_ids", n_ids)?,
            launch_u32(what, "hidden", hidden)?,
            launch_u32(what, "m", m)?,
            launch_u32(what, "row", row)?,
            fault,
            y,
        )?;
        Ok(())
    }

    /// Row `row`'s gated product into `y` (`correction_gated`).
    pub(super) fn enqueue_gated(
        &self,
        stream: &CudaStream,
        (gu, e): (&DeviceBuffer<f32>, &DeviceBuffer<f32>),
        (inter, row): (usize, usize),
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "CorrectionKernels::enqueue_gated";
        if inter == 0 || gu.len() < (row + 1) * 2 * inter || e.len() < 2 * inter || y.len() < inter
        {
            return Err(GpuError::shape(
                what,
                format!(
                    "row {row} of width {inter} over {} and {} into {}",
                    gu.len(),
                    e.len(),
                    y.len()
                ),
            ));
        }
        let prep = self.module.prepare_correction_gated(grid(what, inter)?)?;
        self.module.correction_gated(
            stream,
            &prep,
            gu,
            e,
            launch_u32(what, "inter", inter)?,
            launch_u32(what, "row", row)?,
            y,
        )?;
        Ok(())
    }

    /// Row `row`'s scaled low row into `s` and its confidence input into `cx` (`correction_low`).
    #[allow(
        clippy::too_many_arguments,
        reason = "two inputs a side and two outputs, each its own buffer (rust-quality R8)"
    )]
    pub(super) fn enqueue_low(
        &self,
        stream: &CudaStream,
        (low, scale): (&DeviceBuffer<f32>, &DeviceBuffer<f32>),
        normed: &DeviceBuffer<f32>,
        (hidden, rank, row): (usize, usize, usize),
        s: &mut DeviceBuffer<f32>,
        cx: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "CorrectionKernels::enqueue_low";
        if low.len() < rank
            || scale.len() <= row
            || normed.len() < (row + 1) * hidden
            || s.len() < rank
            || cx.len() < (row + 1) * (hidden + rank)
        {
            return Err(GpuError::shape(
                what,
                format!(
                    "row {row} of rank {rank} and hidden {hidden}: low {}, scales {}, normed {}, \
                     into {} and {}",
                    low.len(),
                    scale.len(),
                    normed.len(),
                    s.len(),
                    cx.len()
                ),
            ));
        }
        let prep = self
            .module
            .prepare_correction_low(grid(what, hidden + rank)?)?;
        self.module.correction_low(
            stream,
            &prep,
            low,
            scale,
            normed,
            launch_u32(what, "hidden", hidden)?,
            launch_u32(what, "rank", rank)?,
            launch_u32(what, "row", row)?,
            s,
            cx,
        )?;
        Ok(())
    }

    /// A layer's lists of cache rows, one a block row (`correction_lists`).
    pub fn enqueue_lists(&self, stream: &CudaStream, a: ListArgs<'_>) -> Result<(), GpuError> {
        let what = "CorrectionKernels::enqueue_lists";
        let ListArgs {
            words,
            list,
            counts,
            top_k,
            cache_rows,
            stride,
            m,
            fault,
            out,
            out_n,
        } = a;
        let src_rows = counts.len();
        if m == 0
            || top_k == 0
            || src_rows == 0
            || words.len() < 2
            || list.len() < src_rows * top_k
            || stride < top_k + m
            || out.len() < m * stride
            || out_n.len() < m
        {
            return Err(GpuError::shape(
                what,
                format!(
                    "{m} rows of {stride} words over {src_rows} lists of {top_k} in {}: out {}, \
                     lengths {}, words {}",
                    list.len(),
                    out.len(),
                    out_n.len(),
                    words.len()
                ),
            ));
        }
        let prep = self
            .module
            .prepare_correction_lists(grid(what, m * stride)?)?;
        self.module.correction_lists(
            stream,
            &prep,
            words,
            list,
            counts,
            launch_u32(what, "src_rows", src_rows)?,
            launch_u32(what, "top_k", top_k)?,
            launch_u32(what, "cache_rows", cache_rows)?,
            launch_u32(what, "stride", stride)?,
            launch_u32(what, "m", m)?,
            fault,
            out,
            out_n,
        )?;
        Ok(())
    }

    /// The fused row under each row's gate, added into the first `rows` rows of `x`
    /// (`correction_fuse`).
    pub fn enqueue_fuse(
        &self,
        stream: &CudaStream,
        (gates, f): (&DeviceBuffer<f32>, &DeviceBuffer<f32>),
        (rows, hidden): (usize, usize),
        x: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "CorrectionKernels::enqueue_fuse";
        let n = rows * hidden;
        if n == 0 || gates.len() < n || f.len() < hidden || x.len() < n {
            return Err(GpuError::shape(
                what,
                format!(
                    "{rows} rows of {hidden}: gates {}, fused {}, x {}",
                    gates.len(),
                    f.len(),
                    x.len()
                ),
            ));
        }
        let prep = self.module.prepare_correction_fuse(grid(what, n)?)?;
        self.module.correction_fuse(
            stream,
            &prep,
            gates,
            f,
            launch_u32(what, "hidden", hidden)?,
            launch_u32(what, "rows", rows)?,
            x,
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_table_row_is_the_normed_embedding() {
        let x = [3.0f32, -4.0, 0.0, 5.0];
        let gain = [1.0f32, 2.0, 1.0, 0.5];
        let mut out = [0u16; 4];
        normed_f16(&x, &gain, 1e-5, &mut out).expect("a row f16 holds");
        let rms = (50.0f32 / 4.0 + 1e-5).sqrt();
        for i in 0..4 {
            let want = x[i] / rms * gain[i];
            let got = gguf::quant::half_to_f32(out[i]);
            assert!((got - want).abs() <= want.abs() * 6e-4, "{i}: {got} {want}");
        }
        assert!(normed_f16(&x, &[1e6; 4], 1e-5, &mut out).is_err());
    }
}
