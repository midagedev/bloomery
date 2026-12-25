//! Fused block kernels: the dense FFN half as four launches, bit-identical
//! to the eight-launch op path, plus the two attention-chain fusions built
//! on the same rule — `norm_quant`'s f32 side-output (the norm's two
//! consumers from one launch) and the MLA key path's `rope + rms_norm +
//! gather + kv_append` as one launch, which has a rows form for a prompt's
//! tokens: block `r` is the one-row body at its own row, table and position. A
//! cache whose latent is packed takes the key path as two launches, since the
//! packer's block is another width: the same norm and rope, then the store.

use crate::GpuError;
use crate::cores::q3k_row_dot;
use crate::elem::{
    RMS_THREADS, RMS_THREADS_U32, RMS_WARPS, rms_partial_sq, rms_scale, rms_scale_checked,
    rms_warp_tree, rope_pair_core, silu_mul,
};
use crate::fault::{FaultSink, FaultSite};
use crate::flash::{f16_finite, f32_to_f16_bits};
use crate::latent::{LATENT, ROT};
use crate::launch_u32;
use crate::q5::{Q8Blocks32, q5_row_dot};
use crate::q8_1_quant_vals;
use crate::tensor::{DeviceTensor, Q8Act};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{
    DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, thread, warp,
};
use cuda_host::cuda_module;
use model::arch::kv_quant::KvSideFmt;
use std::sync::Arc;

// Fusion rule (docs/gpu-design.md "P0b의 모양"): merge launches wherever
// there is NO true cross-thread dependency, keep a launch boundary where
// there is one — a grid-wide barrier, plus the cooperative launch it
// requires, costs more than the one node it saves. That is a measurement,
// not a belief: the `gap_*` arms of `gate_p8 --bench-kernels` price the
// barrier and the cooperative launch separately at the grids a fold here
// would use.
// The op path's eight launches:
//   rms_norm -> quantize q8_1(128) -> gate gemv -> up gemv -> swiglu
//   -> quantize q8(32) -> down gemv -> residual add
// The two boundaries that stay: a gemv reads the WHOLE quantized input, and
// the down gemv reads ALL 342 32-value blocks of the 10944 intermediates
// (one block spans 32 rows = 32 warps = 4 CUDA blocks, so it cannot close
// inside the gate/up launch). Everything else merges:
//   [norm+quantize] [gate·up·swiglu] [32-value quantize] [down+residual]
// m = 1 (decode) only. The arithmetic bodies are the cores the op-path
// kernels run (`cores::q3k_row_dot`, `elem::{rms_scale, silu_mul}`,
// `q5::q5_row_dot`, the quantizer tail), so the gate's contract with the op
// path is bit identity, not a band.

/// Threads of a `norm_quant` block: its first [`RMS_THREADS`] run the sum of
/// squares exactly as `elem::rms_norm` does (the same threads, loads and
/// tree), and all of them take the quantizer's 128-value blocks, whose work
/// is warp-local — more warps to run the quantizer's serial chains on the
/// launch's one SM per token.
pub const NORM_QUANT_THREADS: usize = 1024;
const NORM_QUANT_THREADS_U32: u32 = 1024;
const _: () = assert!(NORM_QUANT_THREADS_U32 as usize == NORM_QUANT_THREADS);
/// Warps of a `norm_quant` block, the stride of its quantizer blocks.
const NORM_QUANT_WARPS: usize = NORM_QUANT_THREADS / 32;
/// Split blocks a one-column (`m = 1`) `norm_quant` launch deals its
/// column's 128-value quantizer blocks over: split block `g` of the column
/// takes quantizer blocks `g, g + NORM_QUANT_SPLIT, …`. A one-column launch
/// is one block on one SM and a quantizer block's chain is warp-serial, so
/// without a split the whole quantizer tail runs on that one SM; each split
/// block recomputes the column's sum of squares — the same loads and tree
/// over the same row — so the scale, and with it every quantized byte and
/// every `y` value, is the unsplit launch's own whichever block computes it.
/// A launch of more than one column takes no split: its blocks are its
/// tokens already, and a column wider than
/// `128 · NORM_QUANT_SPLIT · NORM_QUANT_WARPS` values simply deals its split
/// blocks more than one quantizer block a warp.
pub const NORM_QUANT_SPLIT: u32 = 4;
// The sum of squares runs on the block's first RMS_THREADS threads; the
// kernel's `launch_bounds` and `launch_contract` spell the width out.
const _: () = assert!(NORM_QUANT_THREADS >= RMS_THREADS && NORM_QUANT_THREADS == 1024);

/// Values of a roped latent's row before a packed format stores it: [`ROT`] roped key values,
/// then the latent.
const ROPED_ROW: usize = ROT + LATENT;
/// Threads of a [`fused_kernels::roped_latent_pack`] block, the packer's own.
const PACK_THREADS: usize = 128;
const PACK_THREADS_U32: u32 = 128;
const _: () = assert!(PACK_THREADS_U32 as usize == PACK_THREADS);
// The kernel's `launch_contract` and shared array spell these out.
const _: () = assert!(ROPED_ROW == 576 && ROT == 64 && LATENT == 512);

/// The MLA key path's body for one row, written once and expanded by
/// [`fused_kernels::kv_norm_rope_append`] (row 0 of a one-row launch),
/// [`fused_kernels::kv_norm_rope_append_rows`] and
/// [`fused_kernels::kv_norm_rope_rows`] (row `r` in block `r`): the
/// latent norm, the rope of the tail, the `[k_rope | kv_compressed]`
/// permutation and the f16 cache append, in the order the one-row entry
/// documents. A macro, not a function: the body holds the block's shared sum
/// and its `sync_threads`, which each entry keeps in its own text as
/// [`crate::mma_segment_walk`] does.
///
/// Arguments: the kernel's own buffers and scalars by name (`kv_a`, `gain`,
/// `cs`, `eps`, `latent`, `rope`, `kv_s`, `kvr`, `fault`); `row`, the row of `kv_a`, `cs`, `kv_s` and `kvr` the block owns
/// (`kv_a`, `kv_s` and `kvr` rows are `latent + rope` wide, `cs` rows `rope`);
/// and, for an entry that stores the row in f16 itself, `append`: the cache, its
/// rows, its fault sink and `pos`, the cache row to append, evaluated once the
/// norm's scale is known and outside any `unsafe` block, so a device load in it
/// keeps its own `SAFETY`.
///
/// The expansion's `unsafe` blocks rest on the caller's contract: the launch
/// contract bounds `kv_a`, `kv_s` and `kvr` at `(row + 1) · (latent + rope)`,
/// `cs` at `(row + 1) · rope`, `gain` at `latent` and `cache` at `dst_rows ·
/// (latent + rope)`; the block is [`RMS_THREADS`] threads and the only one
/// that owns `row`; every thread of the block runs the expansion, which holds
/// a barrier. `latent` is a positive multiple of 32 and `rope` even and at
/// most `2 · RMS_THREADS` (the launcher checks both).
macro_rules! kv_norm_rope_row {
    (
        kv_a: $kv_a:ident,
        gain: $gain:ident,
        cs: $cs:ident,
        eps: $eps:ident,
        latent: $latent:ident,
        rope: $rope:ident,
        kv_s: $kv_s:ident,
        kvr: $kvr:ident,
        fault: $fault:ident,
        row: $row:expr $(,
        append: (
            cache: $cache:ident,
            dst_rows: $dst_rows:ident,
            fault: $cache_fault:ident,
            pos: $pos:expr $(,)?
        ))? $(,)?
    ) => {{
        static mut WSUM: SharedArray<f32, RMS_WARPS> = SharedArray::UNINIT;

        let tid = thread::threadIdx_x() as usize;
        let lane = warp::lane_id() as usize;
        let k = $latent as usize;
        let nd = $rope as usize;
        let width = k + nd;
        let row: usize = $row;
        // The row's first value in the f32 buffers, and its rope table.
        let base = row * width;
        let cbase = row * nd;

        // Phase A: `elem::rms_norm`'s sum of squares over the latent head.
        // SAFETY: WSUM is this block's own shared allocation; the raw form is
        // the only way to reach it without a reference to a `static mut`.
        // Every access is below RMS_WARPS and ordered by `sync_threads`.
        let ws = unsafe { SharedArray::as_raw_mut_ptr(&raw mut WSUM) };
        // SAFETY: base + latent <= (row + 1) * (latent + rope) <=
        // kv_a.len() (the caller's contract); tid < RMS_THREADS, the
        // contract's exact block width.
        let part = warp::reduce_sum_f32(unsafe { rms_partial_sq($kv_a, base, k, tid) });
        if lane == 0 {
            // SAFETY: tid / 32 < RMS_WARPS; one lane per warp writes its slot.
            unsafe {
                *ws.add(tid / 32) = part;
            }
        }
        thread::sync_threads();
        // SAFETY: every slot was written above and is visible past the
        // barrier.
        let sums = unsafe {
            [
                *ws.add(0),
                *ws.add(1),
                *ws.add(2),
                *ws.add(3),
                *ws.add(4),
                *ws.add(5),
                *ws.add(6),
                *ws.add(7),
            ]
        };
        // A latent whose sum of squares is not finite (non-finite values, or
        // finite ones whose squares overflow the sum) raises, as
        // `elem::rms_norm` does, and leaves NaN in `kv_s`, `kvr` and the
        // cache row, not the zeros an infinite sum would scale them to.
        let scale = rms_scale_checked(rms_warp_tree(sums), $latent, $eps, $fault, tid == 0);

        $(
        let pos: usize = $pos;
        // The append's own bound: `pos` comes from device memory, so a row
        // at or past the cache's height is refused, not clamped. Row
        // uniform — every thread reads the same slot.
        let live = pos < $dst_rows as usize;
        if !live && tid == 0 {
            $cache_fault.raise(FaultSite::CachePos);
        }
        let crow = pos * width;
        let mut past_f16 = false;
        )?

        // The latent half, on `elem::rms_norm`'s own loop order. Each value
        // lands in `kv_s` (the norm's output), at `kvr`'s permuted slot and,
        // rounded once, in the cache row.
        let mut not_finite = false;
        let mut it = tid;
        while it < k {
            // SAFETY: it < k bounds the gain and kv_a reads by the caller's
            // contract; the kv_s slot is base + it < (row + 1) * width <=
            // kv_s.len(), the kvr slot is base + nd + it < (row + 1) * width
            // <= kvr.len(), and the cache slot is crow + nd + it < (pos + 1) *
            // width <= dst_rows * width <= cache.len() because `live` bounds
            // pos below dst_rows. Each slot is this thread's alone: `it` is
            // its own stride of the block that owns the row.
            unsafe {
                let g = *$gain.get_unchecked(it);
                let v = *$kv_a.get_unchecked(base + it);
                let nv = (scale * g) * v;
                *$kv_s.get_unchecked_mut(base + it) = nv;
                *$kvr.get_unchecked_mut(base + nd + it) = nv;
                not_finite |= !nv.is_finite();
                $(
                if live {
                    let h = f32_to_f16_bits(nv);
                    *$cache.get_unchecked_mut(crow + nd + it) = h;
                    past_f16 |= nv.is_finite() & !f16_finite(h);
                }
                )?
            }
            it += RMS_THREADS;
        }

        // The rope tail: one thread per pair of the last 64-value column,
        // which `elem::rope` addresses as column `width/nd - 1` of the row's
        // token — so its cos/sin slots are `cs[d]`, `cs[d + 1]` of the row's
        // table.
        if 2 * tid < nd {
            let d = 2 * tid;
            // SAFETY: d + 1 < nd, so the kv_a reads stay below base + k + nd
            // <= kv_a.len(), the cs reads below cbase + nd <= cs.len(), the
            // kv_s slots below base + width <= kv_s.len(), the kvr slots
            // below base + nd <= kvr.len(), and the cache slots below (pos +
            // 1) * width <= cache.len() under `live`; the pair is this
            // thread's alone in the block that owns the row.
            unsafe {
                let x0 = *$kv_a.get_unchecked(base + k + d);
                let x1 = *$kv_a.get_unchecked(base + k + d + 1);
                let c = *$cs.get_unchecked(cbase + d);
                let s = *$cs.get_unchecked(cbase + d + 1);
                let (y0, y1) = rope_pair_core(x0, x1, c, s);
                *$kv_s.get_unchecked_mut(base + k + d) = y0;
                *$kv_s.get_unchecked_mut(base + k + d + 1) = y1;
                *$kvr.get_unchecked_mut(base + d) = y0;
                *$kvr.get_unchecked_mut(base + d + 1) = y1;
                let (finite0, finite1) = (y0.is_finite(), y1.is_finite());
                not_finite |= !(finite0 & finite1);
                $(
                if live {
                    let (h0, h1) = (f32_to_f16_bits(y0), f32_to_f16_bits(y1));
                    *$cache.get_unchecked_mut(crow + d) = h0;
                    *$cache.get_unchecked_mut(crow + d + 1) = h1;
                    // Per value: a pair with one value past f32 and the other
                    // finite past f16 raises both sites.
                    past_f16 |= (finite0 & !f16_finite(h0)) | (finite1 & !f16_finite(h1));
                }
                )?
            }
        }

        // Every value is written as computed; one that is not finite, or a
        // finite one the cache's f16 cannot hold, is named, never left to
        // read as a plausible key.
        if not_finite {
            $fault.raise(FaultSite::F32Product);
        }
        $(
        if past_f16 {
            $cache_fault.raise(FaultSite::CacheValue);
        }
        )?
    }};
}

#[cuda_module]
mod fused_kernels {
    use super::*;

    /// rms_norm + 128-value q8_1 quantization, 1 to [`NORM_QUANT_SPLIT`]
    /// [`NORM_QUANT_THREADS`] blocks per column (token): phase A, on each
    /// block's first [`RMS_THREADS`] threads, is `elem::rms_norm`'s body
    /// verbatim (`rms_partial_sq` per thread, the fixed butterfly per warp,
    /// `rms_warp_tree`, `rms_scale`), phase B is
    /// `kernels::q3k_quantize_q8_1`'s body (`q8_1_quant_vals`) per 128-value
    /// block with the normalized value computed in registers as
    /// `(scale · gain) · x` — the same expression and order `elem::rms_norm`
    /// stores — split block `g` of the column's `bpc`, warp `w` of the
    /// block's `NORM_QUANT_WARPS`, taking blocks `g + bpc·w,
    /// g + bpc·(w + NORM_QUANT_WARPS), …`.
    /// Every block of a column running phase A over that whole column is
    /// what removes the launch boundary: the 128-value amax needs the
    /// normalized values, the normalized values need the row's sum of
    /// squares, and both reductions close inside each block — no grid
    /// barrier — because each block recomputes the same sum over the same
    /// values, so its scale is every other block's scale bit for bit and a
    /// quantizer block's bytes do not depend on which block or warp of the
    /// launch computes them. `k` a multiple of 128 (every `Q8Act` k is a
    /// multiple of 256); `bpc` at least 1 (the launcher passes 1 or
    /// [`NORM_QUANT_SPLIT`]); the column guard is block-uniform, so no
    /// barrier is skipped and every warp collective sees a full warp.
    ///
    /// `y` takes the f32 normalized vector as well — the same registers the
    /// quantizer consumes, so it holds `elem::rms_norm`'s store bit for bit.
    /// The attention norm's tap and the MoE router read it; a site with no
    /// f32 consumer passes a buffer it is about to overwrite anyway.
    ///
    /// A column whose normalized values are not all finite, or whose scale
    /// is not positive (a sum of squares that overflowed), has no q8_1 form.
    /// A scale that is not positive hands the quantizer NaN values, and the
    /// quantizer refuses every 128-value block holding a non-finite value —
    /// its scale in `d8` NaN, its codes zero — which raises
    /// [`FaultSite::NormQuant`] on `fault` and lands every value of the
    /// block in `y` as NaN, so every consumer's dot over it is NaN. A finite
    /// block is stored as always.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(1024)]
    #[launch_contract(
        domain = 1,
        block = (1024, 1, 1),
        requires = (
            x.len() >= k * m,
            gain.len() >= k,
            q3.len() >= m * 64 * half_it,
            q4.len() >= m * 256 * quad_it,
            q6.len() >= m * 128 * half_it,
            s8.len() >= m * 8 * n_sb,
            d8.len() >= m * 2 * n_sb,
            y.len() >= k * m
        )
    )]
    pub fn norm_quant(
        x: &[f32],
        gain: &[f32],
        eps: f32,
        k: u32,
        m: u32,
        bpc: u32,
        n_sb: u32,
        half_it: u32,
        quad_it: u32,
        mut q3: DisjointSlice<u64>,
        mut q4: DisjointSlice<u32>,
        mut q6: DisjointSlice<u32>,
        mut s8: DisjointSlice<i32>,
        mut d8: DisjointSlice<f32>,
        mut y: DisjointSlice<f32>,
        fault: FaultSink,
    ) {
        // The launch's blocks are its columns' bpc split blocks: `col` is the
        // COLUMN index (the block index over bpc), `g` the split index, not
        // the thread id.
        static mut WSUM: SharedArray<f32, RMS_WARPS> = SharedArray::UNINIT;

        let t = thread::blockIdx_x() as usize;
        let bpc = bpc as usize;
        let col = t / bpc;
        if col >= m as usize {
            return;
        }
        let g = t - col * bpc;
        let tid = thread::threadIdx_x() as usize;
        let lane = warp::lane_id() as usize;
        let warp_of = tid / 32;
        let k = k as usize;
        let n_sb = n_sb as usize;
        let base = col * k;

        // Phase A: the sum of squares, exactly `elem::rms_norm`'s cores and
        // reduction tree.
        // SAFETY: WSUM is this block's own shared allocation; the raw form is
        // the only way to reach it without a reference to a `static mut`.
        // Every access is below RMS_WARPS and ordered by `sync_threads`.
        let ws = unsafe { SharedArray::as_raw_mut_ptr(&raw mut WSUM) };
        // The first RMS_WARPS warps only: the condition is warp-uniform, so
        // the butterfly sees a full warp.
        if tid < RMS_THREADS {
            // SAFETY: base + k = (col + 1)·k <= m·k <= x.len() (the
            // `col < m` guard and the launcher-checked `requires`);
            // tid < RMS_THREADS by the branch.
            let part = warp::reduce_sum_f32(unsafe { rms_partial_sq(x, base, k, tid) });
            if lane == 0 {
                // SAFETY: warp_of < RMS_WARPS here; one lane per warp writes
                // its slot.
                unsafe {
                    *ws.add(warp_of) = part;
                }
            }
        }
        thread::sync_threads();
        // SAFETY: every slot was written above and is visible past the
        // barrier.
        let sums = unsafe {
            [
                *ws.add(0),
                *ws.add(1),
                *ws.add(2),
                *ws.add(3),
                *ws.add(4),
                *ws.add(5),
                *ws.add(6),
                *ws.add(7),
            ]
        };
        let scale = rms_scale(rms_warp_tree(sums), k as u32, eps);

        // Phase B: the quantizer's body per 128-value block, reading the
        // raw x and gain at the quantizer's four-consecutive-values
        // geometry (the op path round-trips through the norm's store; the
        // recomputation reproduces those bits). A block belongs wholly to
        // one warp, so every collective below stays warp-uniform. The
        // column's blocks are dealt over its bpc split blocks and each
        // block's NORM_QUANT_WARPS warps: a block's work is
        // warp-local, so which warp or split block takes it moves no bit.
        let blocks = k / 128; // = 2 * n_sb
        let mut b = g + bpc * warp_of;
        while b < blocks {
            let vb = base + 128 * b + 4 * lane;
            // SAFETY: vb + 3 < base + k <= x.len() and the gain reads stay
            // below 128*b + 4*lane + 3 < k <= gain.len() by the launch
            // contract.
            let (v0, v1, v2, v3, gn0, gn1, gn2, gn3) = unsafe {
                (
                    *x.get_unchecked(vb),
                    *x.get_unchecked(vb + 1),
                    *x.get_unchecked(vb + 2),
                    *x.get_unchecked(vb + 3),
                    *gain.get_unchecked(128 * b + 4 * lane),
                    *gain.get_unchecked(128 * b + 4 * lane + 1),
                    *gain.get_unchecked(128 * b + 4 * lane + 2),
                    *gain.get_unchecked(128 * b + 4 * lane + 3),
                )
            };
            // `elem::rms_norm`'s store expression, per value; a scale that
            // is not positive (NaN, or 0 from an overflowed sum of squares)
            // leaves finite values with no norm behind them, so the
            // quantizer is handed NaN and refuses the block. The scale is the
            // whole block's, so the select is block-uniform.
            let nv = if scale > 0.0 {
                [
                    (scale * gn0) * v0,
                    (scale * gn1) * v1,
                    (scale * gn2) * v2,
                    (scale * gn3) * v3,
                ]
            } else {
                [f32::NAN; 4]
            };
            // SAFETY: column col < m and b < k/128 = 2*n_sb (the host passes
            // n_sb = k/256), the output bounds are the launch contract's, the
            // whole warp is here with the same `(col, b)` (one warp of one
            // split block owns the quantizer block), and `nv` holds values
            // 128*b + 4*lane .. +3 of column col.
            let refused = unsafe {
                q8_1_quant_vals(
                    nv, col, b, n_sb, half_it, quad_it, lane, &mut q3, &mut q4, &mut q6, &mut s8,
                    &mut d8,
                )
            };
            if refused && lane == 0 {
                fault.raise(FaultSite::NormQuant);
            }
            let nv = if refused { [f32::NAN; 4] } else { nv };
            // SAFETY: vb + 3 < base + k <= k*m <= y.len() by the launch
            // contract; each value of the column is written by exactly one
            // lane of exactly one warp of exactly one split block.
            unsafe {
                *y.get_unchecked_mut(vb) = nv[0];
                *y.get_unchecked_mut(vb + 1) = nv[1];
                *y.get_unchecked_mut(vb + 2) = nv[2];
                *y.get_unchecked_mut(vb + 3) = nv[3];
            }

            b += bpc * NORM_QUANT_WARPS;
        }
    }

    /// The MLA key path of one decode step as ONE launch: the latent norm,
    /// the rope of the key's rope tail, the `[k_rope | kv_compressed]`
    /// permutation and the f16 cache append, all off the single `kv_a` row
    /// of `latent + rope` f32. One [`RMS_THREADS`] block, m = 1.
    ///
    /// Bit identity with the four launches it replaces comes from running
    /// their bodies unchanged: the norm is `elem::rms_norm` at `k = latent`
    /// (`rms_partial_sq` on the same per-thread stride, the same warp
    /// butterfly, `rms_warp_tree`, `rms_scale`, the same
    /// `(scale · gain) · x` store), the tail is `elem::rope`'s
    /// `rope_pair_core` on the LAST 64-value column (the only column the
    /// chain reads back: the op path rotates all of them into `kv_s` and the
    /// norm immediately overwrites the first `latent`, so writing just these
    /// two spans leaves `kv_s` in the same state), the permutation is the
    /// `[k_rope | kv_compressed]` concat written from registers instead of
    /// through a gather's pair table, and the cache row is
    /// `flash::kv_append_pos_buf`'s `f32_to_f16_bits` at `pos_buf[0]`. A
    /// position at or past the cache's height has no row: it raises
    /// [`FaultSite::CachePos`] on `fault` and appends nothing, as
    /// `kv_append_pos_buf` does. A latent whose sum of squares is not finite
    /// raises [`FaultSite::F32Product`] as `elem::rms_norm` does, and the
    /// latent half of `kv_s`, `kvr` and the cache row is NaN. A value written
    /// to `kv_s` that is not finite (the latent's scaled values, or the rope
    /// tail's turned pair past f32's range or from a non-finite input) raises
    /// the same site; a finite one the f16 cache row cannot hold raises
    /// [`FaultSite::CacheValue`], as `latent`'s appends do. Every value is
    /// written as computed.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            kv_a.len() >= latent + rope,
            gain.len() >= latent,
            cs.len() >= rope,
            pos_buf.len() >= 1,
            kv_s.len() >= latent + rope,
            kvr.len() >= latent + rope,
            cache.len() >= dst_rows * (latent + rope)
        )
    )]
    pub fn kv_norm_rope_append(
        kv_a: &[f32],
        gain: &[f32],
        cs: &[f32],
        pos_buf: &[u32],
        eps: f32,
        latent: u32,
        rope: u32,
        dst_rows: u32,
        mut kv_s: DisjointSlice<f32>,
        mut kvr: DisjointSlice<f32>,
        mut cache: DisjointSlice<u16>,
        fault: FaultSink,
    ) {
        // One block: the kernel has no row index — every block would write the
        // same `kv_s`, `kvr` and cache cells. The launcher's grid is exactly 1,
        // so this fires only on a larger grid, whose extra blocks it keeps off
        // every buffer. Block-uniform, before any access or barrier.
        if thread::blockIdx_x() != 0 {
            return;
        }
        kv_norm_rope_row! {
            kv_a: kv_a,
            gain: gain,
            cs: cs,
            eps: eps,
            latent: latent,
            rope: rope,
            kv_s: kv_s,
            kvr: kvr,
            fault: fault,
            row: 0usize,
            append: (
                cache: cache,
                dst_rows: dst_rows,
                fault: fault,
                // SAFETY: pos_buf.len() >= 1 by the launch contract.
                pos: unsafe { *pos_buf.get_unchecked(0) } as usize,
            ),
        }
    }

    /// [`kv_norm_rope_append`] over `rows` tokens in one launch: block `r` is
    /// that kernel's body — the same macro, so the same statements in the
    /// same order — on row `r` of `kv_a` (`rows` rows of `latent + rope` f32,
    /// token-major), with its own rope table `cs[r·rope ..]` and its own
    /// cache row `pos_buf[r]`, writing row `r` of `kv_s` and `kvr`. A row's
    /// outputs are therefore the one-row launch's bits at that row's input
    /// and position, whatever the other rows hold. A position at or past the
    /// cache's height refuses that row alone, as the one-row entry does
    /// ([`FaultSite::CachePos`], no cache row written, the norm's outputs
    /// still written); the rows of one launch land in distinct cache rows
    /// (the caller's positions), since two blocks writing one row would race.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            kv_a.len() >= rows * (latent + rope),
            gain.len() >= latent,
            cs.len() >= rows * rope,
            pos_buf.len() >= rows,
            kv_s.len() >= rows * (latent + rope),
            kvr.len() >= rows * (latent + rope),
            cache.len() >= dst_rows * (latent + rope)
        )
    )]
    pub fn kv_norm_rope_append_rows(
        kv_a: &[f32],
        gain: &[f32],
        cs: &[f32],
        pos_buf: &[u32],
        eps: f32,
        latent: u32,
        rope: u32,
        rows: u32,
        dst_rows: u32,
        mut kv_s: DisjointSlice<f32>,
        mut kvr: DisjointSlice<f32>,
        mut cache: DisjointSlice<u16>,
        fault: FaultSink,
    ) {
        // Block `r` owns row `r`. A block past the rows leaves before any
        // access or barrier, block-uniform.
        let r = thread::blockIdx_x() as usize;
        if r >= rows as usize {
            return;
        }
        kv_norm_rope_row! {
            kv_a: kv_a,
            gain: gain,
            cs: cs,
            eps: eps,
            latent: latent,
            rope: rope,
            kv_s: kv_s,
            kvr: kvr,
            fault: fault,
            row: r,
            append: (
                cache: cache,
                dst_rows: dst_rows,
                fault: fault,
                // SAFETY: r < rows <= pos_buf.len() by the guard above and the
                // launch contract.
                pos: unsafe { *pos_buf.get_unchecked(r) } as usize,
            ),
        }
    }

    /// [`kv_norm_rope_append_rows`] without its store: row `r` of `kv_a` normed and roped into row
    /// `r` of `kv_s` and `kvr`, the same bits, for a cache whose format is not f16
    /// ([`roped_latent_pack`] stores `kvr`'s rows).
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            kv_a.len() >= rows * (latent + rope),
            gain.len() >= latent,
            cs.len() >= rows * rope,
            kv_s.len() >= rows * (latent + rope),
            kvr.len() >= rows * (latent + rope)
        )
    )]
    pub fn kv_norm_rope_rows(
        kv_a: &[f32],
        gain: &[f32],
        cs: &[f32],
        eps: f32,
        latent: u32,
        rope: u32,
        rows: u32,
        mut kv_s: DisjointSlice<f32>,
        mut kvr: DisjointSlice<f32>,
        fault: FaultSink,
    ) {
        // Block `r` owns row `r`. A block past the rows leaves before any
        // access or barrier, block-uniform.
        let r = thread::blockIdx_x() as usize;
        if r >= rows as usize {
            return;
        }
        kv_norm_rope_row! {
            kv_a: kv_a,
            gain: gain,
            cs: cs,
            eps: eps,
            latent: latent,
            rope: rope,
            kv_s: kv_s,
            kvr: kvr,
            fault: fault,
            row: r,
        }
    }

    /// The cached rows of a roped latent in format `fmt`, one block per row: row `t` of `rows`
    /// ([`ROPED_ROW`] f32: 64 roped key values, then the normed latent, what [`kv_norm_rope_rows`]
    /// leaves in `kvr`) goes to row `pos[t]` of `cache` (`cache_rows` rows of `row_u16s` values),
    /// the rope values rounded to f16, then the latent packed as [`crate::kv_quant_mla512`] packs
    /// it. A position at or past the cache's height writes nothing and raises `CachePos`; a rope
    /// value f16 cannot hold raises `CacheValue`, and a latent block with a value that is not
    /// finite `KvQuant`.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(128)]
    #[launch_contract(
        domain = 1,
        block = (128, 1, 1),
        requires = (
            rows.len() >= m * 576,
            pos.len() >= m,
            cache.len() >= cache_rows * row_u16s
        )
    )]
    pub fn roped_latent_pack(
        rows: &[f32],
        pos: &[u32],
        cache_rows: u32,
        row_u16s: u32,
        fmt: u32,
        m: u32,
        fault: FaultSink,
        mut cache: DisjointSlice<u16>,
    ) {
        static mut ROW: SharedArray<f32, 512> = SharedArray::UNINIT;

        let t = thread::blockIdx_x() as usize;
        if t >= m as usize {
            return; // block-uniform
        }
        let tid = thread::threadIdx_x() as usize;
        // SAFETY: t < m <= pos.len() by the launch contract.
        let p = unsafe { *pos.get_unchecked(t) } as usize;
        if p >= cache_rows as usize {
            if tid == 0 {
                fault.raise(FaultSite::CachePos);
            }
            return; // block-uniform: p is the row's
        }
        let base = t * ROPED_ROW;
        if tid < ROT {
            // SAFETY: base + tid < (t + 1) * 576 <= rows.len(), and the slot is inside row
            // p < cache_rows, whose first 64 values this block's first 64 threads own.
            let h = unsafe {
                let h = f32_to_f16_bits(*rows.get_unchecked(base + tid));
                *cache.get_unchecked_mut(p * row_u16s as usize + tid) = h;
                h
            };
            if !f16_finite(h) {
                fault.raise(FaultSite::CacheValue);
            }
        }
        // SAFETY: ROW is this block's own shared allocation; the raw form is the only way to reach
        // it without a reference to a `static mut`.
        let smem = unsafe { SharedArray::as_raw_mut_ptr(&raw mut ROW) };
        let mut i = 0usize;
        #[unroll]
        while i < LATENT / PACK_THREADS {
            let at = tid + PACK_THREADS * i;
            // SAFETY: at < LATENT, so the load is inside row t and the store inside smem[0..512],
            // owned by this thread alone.
            unsafe { *smem.add(at) = *rows.get_unchecked(base + ROT + at) };
            i += 1;
        }
        thread::sync_threads();
        // SAFETY: all 128 threads published smem[0..512] above, p < cache_rows, and a cache row is
        // the 64 rope values and the packed latent (host-checked), so `cache` holds row p.
        unsafe {
            crate::kv_quant_mla512::write_latent_row_128t_from_smem::<ROT>(
                fmt, tid, p, &mut cache, smem, fault,
            );
        }
    }

    /// `h[r] = silu(gate_r · act) · (up_r · act)`, one warp per output row:
    /// `cores::q3k_row_dot` twice — the same body `q3k_gemv` and
    /// `q3k_gemv_sel` run — reduced with the same fixed warp tree, then the
    /// `elem::silu_mul` core on the two row dots. A row's output depends
    /// only on its own two weight rows and the shared quantized input, so
    /// gate·up·swiglu closes in the warp that owns the row. m = 1: every
    /// row dots the ONE quantized column of `q`/`d8` (gate and up read the
    /// same input). Weights as `enqueue_gemv_q3k` (rows of `110 * n_sb / 4`
    /// u32 words, even n_sb), gate and up of the same row count.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            4 * wg.len() >= n_rows * 110 * n_sb,
            4 * wu.len() >= n_rows * 110 * n_sb,
            q.len() >= 64 * iters,
            d8.len() >= 2 * n_sb,
            h.len() >= n_rows
        )
    )]
    pub fn gate_up_swiglu_q3k(
        wg: &[u32],
        wu: &[u32],
        q: &[u64],
        d8: &[f32],
        n_rows: u32,
        n_sb: u32,
        iters: u32,
        mut h: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get() % 256;
        let row = (thread::index_1d().get() / 256) * 8 + t / 32;
        if row >= n_rows as usize {
            return;
        }
        let lane = warp::lane_id() as usize;
        let fg = q3k_row_dot(wg, q, d8, n_sb as usize, iters, row, 0, 1, lane);
        let fu = q3k_row_dot(wu, q, d8, n_sb as usize, iters, row, 0, 1, lane);
        // The op path's per-row values: each gemv reduces its lane partials
        // with the fixed warp tree, then swiglu combines the two row dots.
        let g = warp::reduce_sum_f32(fg[0]);
        let u = warp::reduce_sum_f32(fu[0]);
        if lane == 0 {
            // SAFETY: only lane 0 writes; warp `row` owns h[row].
            unsafe {
                *h.get_unchecked_mut(row) = silu_mul(g, u);
            }
        }
    }

    /// `y[row] = down_row(row0 + row) · act + resid[row]`, one warp per
    /// output row: `q5::q5_row_dot` (the body `q5_1_gemv` runs) against the
    /// ONE quantized column, the warp-summed dot, and the residual folded
    /// into the store as the same single f32 add `elem::add` performs —
    /// a = the down dot (the op path's ffn_out operand), b = `resid` (its
    /// ffn_inp operand). Weight layout as `enqueue_gemv_q5_1`
    /// (`q_stride + 2*k_blocks` words per row). m = 1.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            w.len() >= (row0 + n_rows) * (q_stride + 2 * k_blocks),
            q.len() >= q_stride,
            d8.len() >= k_blocks,
            s8.len() >= k_blocks,
            resid.len() >= n_rows,
            y.len() >= n_rows
        )
    )]
    pub fn down_add_q5_1(
        w: &[u32],
        q: &[u32],
        d8: &[f32],
        s8: &[i32],
        resid: &[f32],
        k_blocks: u32,
        q_stride: u32,
        row0: u32,
        n_rows: u32,
        mut y: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get() % 256;
        let row = (thread::index_1d().get() / 256) * 8 + t / 32;
        if row >= n_rows as usize {
            return;
        }
        let lane = warp::lane_id() as usize;
        // SAFETY: row < n_rows, so `requires` bounds w at row0 + row and q, d8,
        // s8 at one column; m_cols is 1; `enqueue_down_add_q5_1` passes the
        // activation's own q_stride.
        let f = unsafe {
            q5_row_dot(
                w,
                q,
                d8,
                s8,
                k_blocks as usize,
                q_stride as usize,
                q_stride as usize + 2 * k_blocks as usize,
                row0 as usize + row,
                0,
                1,
                lane,
                true,
            )
        };
        // `q5_1_gemv`'s m = 1 reduction is this one warp tree over f[0].
        let a = warp::reduce_sum_f32(f[0]);
        if lane == 0 {
            // SAFETY: row < n_rows bounds the resid read and the y store by
            // the launch contract; only lane 0 of the warp writes y[row].
            unsafe {
                let b = *resid.get_unchecked(row);
                *y.get_unchecked_mut(row) = a + b;
            }
        }
    }
}

/// What the buffers of one key-path launch hold, as [`check_key_path`] reads
/// them: lengths in elements, and the row width of the cache a launch stores f16 rows in, `None`
/// for one that stores none.
struct KeyLens {
    kv_a: usize,
    gain: usize,
    cs: usize,
    pos: usize,
    kv_s: usize,
    kvr: usize,
    cache_cols: Option<usize>,
}

/// The shape checks of both key-path launchers, for `rows` rows of one launch
/// at `(latent, rope)`: the norm's and the rope tail's geometry, the cache's
/// row width, and every buffer holding its `rows` rows.
fn check_key_path(
    what: &'static str,
    lens: &KeyLens,
    (latent, rope): (usize, usize),
    rows: usize,
) -> Result<(), GpuError> {
    let width = latent + rope;
    if latent == 0 || !latent.is_multiple_of(32) {
        return Err(GpuError::shape(
            what,
            format!(
                "the norm's geometry needs a positive multiple of \
                 32, got latent {latent}"
            ),
        ));
    }
    if rope < 2 || !rope.is_multiple_of(2) || rope > 2 * RMS_THREADS {
        return Err(GpuError::shape(
            what,
            format!(
                "the rope tail is one pair per thread of the one \
                 {RMS_THREADS}-thread block, so rope must be even and at most {}, got {rope}",
                2 * RMS_THREADS
            ),
        ));
    }
    if let Some(cols) = lens.cache_cols
        && cols != width
    {
        return Err(GpuError::shape(
            what,
            format!(
                "cache rows are {cols} wide, the kvr row is \
                 latent + rope = {width}"
            ),
        ));
    }
    if lens.kv_a < rows * width || lens.gain < latent || lens.cs < rows * rope {
        return Err(GpuError::shape(
            what,
            format!(
                "kv_a.len() {} (need {}), gain.len() {} \
                 (need {latent}), cs.len() {} (need {})",
                lens.kv_a,
                rows * width,
                lens.gain,
                lens.cs,
                rows * rope
            ),
        ));
    }
    if lens.kv_s < rows * width || lens.kvr < rows * width {
        return Err(GpuError::shape(
            what,
            format!(
                "kv_s.len() {} and kvr.len() {} vs {rows} rows of width \
                 {width}",
                lens.kv_s, lens.kvr
            ),
        ));
    }
    if lens.pos < rows {
        return Err(GpuError::shape(
            what,
            format!("pos_buf must hold {rows} u32"),
        ));
    }
    Ok(())
}

/// The loaded P0b device module and its enqueue API. Owns no context and no
/// stream — every enqueue takes the engine stream (`Gpu::stream()`), so
/// launches order with the rest of the step and are capturable.
pub struct FusedKernels {
    module: fused_kernels::LoadedModule,
}

impl FusedKernels {
    /// Load this file's device bundle into `ctx`. Load-time only.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<FusedKernels, GpuError> {
        // SAFETY: this package owns the embedded device bundle produced for
        // the module above; every launcher checks its launch contract.
        let module = unsafe { crate::shared_module!(fused_kernels, ctx)? };
        Ok(FusedKernels { module })
    }

    /// Enqueue rms_norm + 128-value q8_1 quantization of `x` (`act.m()`
    /// columns of `act.k()` f32, token-major, one to [`NORM_QUANT_SPLIT`]
    /// blocks per column, a split only a one-column launch takes) by
    /// `gain`/`eps` into `act`, and the f32 normed vector into `y` — the
    /// same six buffers `elem::rms_norm` followed by
    /// `Gpu::enqueue_quantize_q8_1` produce, bit for bit. `y` holds
    /// `act.m() * act.k()` f32; a caller with no f32 consumer passes a
    /// buffer of that width it overwrites later in the chain. `act.k()`
    /// must be a multiple of 128 (every `Q8Act` k is a multiple of 256).
    /// A non-finite normalized value raises `fault` (the launch's layer) and
    /// its 128-value block is written as NaN: its values in `y`, its scale
    /// in `act`. Asynchronous, allocation-free, capturable.
    #[allow(
        clippy::too_many_arguments,
        reason = "the launcher's inputs are the kernel's; a fault sink joined the six"
    )]
    pub fn enqueue_norm_quant(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<f32>,
        gain: &DeviceBuffer<f32>,
        eps: f32,
        act: &mut Q8Act,
        y: &mut DeviceBuffer<f32>,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        let (m, k, n_sb) = (act.m(), act.k(), act.n_sb());
        if k % 128 != 0 {
            return Err(GpuError::shape(
                "enqueue_norm_quant",
                format!(
                    "k must be a multiple of 128 (one q8_1 \
                 block per four lanes), got {k}"
                ),
            ));
        }
        if x.len() < m * k || gain.len() < k || y.len() < m * k {
            return Err(GpuError::shape(
                "enqueue_norm_quant",
                format!(
                    "x.len() {} (need m*k = {mk}), gain.len() {gl} (need {k}), \
                 y.len() {yl} (need {mk})",
                    x.len(),
                    mk = m * k,
                    gl = gain.len(),
                    yl = y.len()
                ),
            ));
        }
        let what = "enqueue_norm_quant";
        let k = launch_u32(what, "k", k)?;
        let m = launch_u32(what, "m", m)?;
        let n_sb = launch_u32(what, "n_sb", n_sb)?;
        // A one-column launch splits its column's quantizer blocks over
        // NORM_QUANT_SPLIT blocks (each recomputes the column's scale, so no
        // stored byte moves); a wider launch already runs a block a token.
        let bpc = if m == 1 { NORM_QUANT_SPLIT } else { 1 };
        let prep = self.module.prepare_norm_quant(LaunchConfig1D::new(
            m * bpc,
            NORM_QUANT_THREADS_U32,
            0,
        ))?;
        self.module.norm_quant(
            stream,
            &prep,
            x,
            gain,
            eps,
            k,
            m,
            bpc,
            n_sb,
            n_sb.div_ceil(2),
            n_sb.div_ceil(4),
            &mut act.q3,
            &mut act.q4,
            &mut act.q6,
            &mut act.s8,
            &mut act.d8,
            y,
            fault,
        )?;
        Ok(())
    }

    /// Enqueue the MLA key path of one decode step: `kv_a` (the
    /// `latent + rope` f32 projection) normed by `gain`/`eps` over its
    /// latent head and roped over its rope tail into `kv_s`
    /// (`[kv_compressed | k_rope]`), permuted into `kvr`
    /// (`[k_rope | kv_compressed]`) and appended as f16 at row
    /// `pos_buf[0]` of `cache` — the same three buffers
    /// `elem::rope` + `elem::rms_norm` + the `kvr` gather +
    /// `FlashKernels::enqueue_kv_append_pos_buf` produce, bit for bit.
    /// `cache` rows are `latent + rope` wide; a position at or past its
    /// height leaves the cache untouched and raises [`FaultSite::CachePos`]
    /// on `fault`. m = 1. Asynchronous, allocation-free, capturable.
    #[allow(
        clippy::too_many_arguments,
        reason = "host launcher; folding these into a *Args struct is the R8 round"
    )]
    pub fn enqueue_kv_norm_rope_append(
        &self,
        stream: &CudaStream,
        kv_a: &DeviceBuffer<f32>,
        gain: &DeviceBuffer<f32>,
        cs: &DeviceBuffer<f32>,
        pos_buf: &DeviceBuffer<u32>,
        eps: f32,
        latent: usize,
        rope: usize,
        kv_s: &mut DeviceBuffer<f32>,
        kvr: &mut DeviceBuffer<f32>,
        cache: &mut DeviceTensor<u16>,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        check_key_path(
            "enqueue_kv_norm_rope_append",
            &KeyLens {
                kv_a: kv_a.len(),
                gain: gain.len(),
                cs: cs.len(),
                pos: pos_buf.len(),
                kv_s: kv_s.len(),
                kvr: kvr.len(),
                cache_cols: Some(cache.cols()),
            },
            (latent, rope),
            1,
        )?;
        let what = "enqueue_kv_norm_rope_append";
        let latent = launch_u32(what, "latent", latent)?;
        let rope = launch_u32(what, "rope", rope)?;
        let rows = launch_u32(what, "cache.rows()", cache.rows())?;
        let prep = self
            .module
            .prepare_kv_norm_rope_append(LaunchConfig1D::new(1, RMS_THREADS_U32, 0))?;
        self.module.kv_norm_rope_append(
            stream,
            &prep,
            kv_a,
            gain,
            cs,
            pos_buf,
            eps,
            latent,
            rope,
            rows,
            kv_s,
            kvr,
            cache.buf_mut(),
            fault,
        )?;
        Ok(())
    }

    /// Enqueue the MLA key path of `rows` tokens as one launch: row `r` of
    /// `kv_a` (`rows` rows of `latent + rope` f32, token-major) normed,
    /// roped by its own table `cs[r·rope ..]` and appended at its own row
    /// `pos_buf[r]` of `cache`, into row `r` of `kv_s` and `kvr` — each row
    /// the bits [`FusedKernels::enqueue_kv_norm_rope_append`] writes for that
    /// row's input and position. `cache` rows are `latent + rope` wide; a
    /// position at or past its height refuses that row alone (no cache row
    /// written, [`FaultSite::CachePos`] on `fault`), and the positions of one
    /// launch must be distinct. Asynchronous, allocation-free, capturable.
    #[allow(
        clippy::too_many_arguments,
        reason = "host launcher; folding these into a *Args struct is the R8 round"
    )]
    pub fn enqueue_kv_norm_rope_append_rows(
        &self,
        stream: &CudaStream,
        kv_a: &DeviceBuffer<f32>,
        gain: &DeviceBuffer<f32>,
        cs: &DeviceBuffer<f32>,
        pos_buf: &DeviceBuffer<u32>,
        eps: f32,
        latent: usize,
        rope: usize,
        rows: usize,
        kv_s: &mut DeviceBuffer<f32>,
        kvr: &mut DeviceBuffer<f32>,
        cache: &mut DeviceTensor<u16>,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        let what = "enqueue_kv_norm_rope_append_rows";
        if rows == 0 {
            return Err(GpuError::shape(what, "need rows >= 1"));
        }
        check_key_path(
            what,
            &KeyLens {
                kv_a: kv_a.len(),
                gain: gain.len(),
                cs: cs.len(),
                pos: pos_buf.len(),
                kv_s: kv_s.len(),
                kvr: kvr.len(),
                cache_cols: Some(cache.cols()),
            },
            (latent, rope),
            rows,
        )?;
        let latent = launch_u32(what, "latent", latent)?;
        let rope = launch_u32(what, "rope", rope)?;
        let rows = launch_u32(what, "rows", rows)?;
        let dst_rows = launch_u32(what, "cache.rows()", cache.rows())?;
        let prep = self
            .module
            .prepare_kv_norm_rope_append_rows(LaunchConfig1D::new(rows, RMS_THREADS_U32, 0))?;
        self.module.kv_norm_rope_append_rows(
            stream,
            &prep,
            kv_a,
            gain,
            cs,
            pos_buf,
            eps,
            latent,
            rope,
            rows,
            dst_rows,
            kv_s,
            kvr,
            cache.buf_mut(),
            fault,
        )?;
        Ok(())
    }

    /// The MLA key path of `rows` tokens into a cache whose latent is stored in `fmt`
    /// ([`KvSideFmt::packed_row_u16s`]) behind the row's rope values, which stay f16. `F16` is
    /// [`FusedKernels::enqueue_kv_norm_rope_append`] or its rows form. Any other format takes two
    /// launches: the norm and the rope into `kv_s` and `kvr`, the f16 path's own bits, then the
    /// store of `kvr`'s rows, which
    /// [`crate::flash::FlashKernels::enqueue_flash_latent_mma_sel_fmt`] reads. Refused before a
    /// launch as the f16 path refuses, and for a row that is not [`ROT`] rope values and
    /// [`LATENT`] latent ones or a cache of another width. A position at or past the cache's
    /// height writes nothing and raises [`FaultSite::CachePos`]. Asynchronous, allocation-free,
    /// capturable.
    #[allow(
        clippy::too_many_arguments,
        reason = "host launcher; folding these into a *Args struct is the R8 round"
    )]
    pub fn enqueue_kv_norm_rope_append_fmt(
        &self,
        stream: &CudaStream,
        kv_a: &DeviceBuffer<f32>,
        gain: &DeviceBuffer<f32>,
        cs: &DeviceBuffer<f32>,
        pos_buf: &DeviceBuffer<u32>,
        eps: f32,
        latent: usize,
        rope: usize,
        rows: usize,
        kv_s: &mut DeviceBuffer<f32>,
        kvr: &mut DeviceBuffer<f32>,
        cache: &mut DeviceTensor<u16>,
        fault: FaultSink,
        fmt: KvSideFmt,
    ) -> Result<(), GpuError> {
        let what = "enqueue_kv_norm_rope_append_fmt";
        if fmt == KvSideFmt::F16 {
            return if rows == 1 {
                self.enqueue_kv_norm_rope_append(
                    stream, kv_a, gain, cs, pos_buf, eps, latent, rope, kv_s, kvr, cache, fault,
                )
            } else {
                self.enqueue_kv_norm_rope_append_rows(
                    stream, kv_a, gain, cs, pos_buf, eps, latent, rope, rows, kv_s, kvr, cache,
                    fault,
                )
            };
        }
        if rows == 0 {
            return Err(GpuError::shape(what, "need rows >= 1"));
        }
        check_key_path(
            what,
            &KeyLens {
                kv_a: kv_a.len(),
                gain: gain.len(),
                cs: cs.len(),
                pos: pos_buf.len(),
                kv_s: kv_s.len(),
                kvr: kvr.len(),
                cache_cols: None,
            },
            (latent, rope),
            rows,
        )?;
        let row_u16s = fmt.packed_row_u16s(latent).map(|w| rope + w);
        if (rope, latent) != (ROT, LATENT) || cache.rows() == 0 || Some(cache.cols()) != row_u16s {
            return Err(GpuError::shape(
                what,
                format!(
                    "rows of {rope} rope values and a latent of {latent} in {fmt} over a {}x{} \
                     cache: the packed store takes {ROT} and {LATENT}, and rows of {row_u16s:?} \
                     values",
                    cache.rows(),
                    cache.cols()
                ),
            ));
        }
        let latent = launch_u32(what, "latent", latent)?;
        let rope = launch_u32(what, "rope", rope)?;
        let rows = launch_u32(what, "rows", rows)?;
        let cache_rows = launch_u32(what, "cache.rows()", cache.rows())?;
        let row_u16s = launch_u32(what, "cache.cols()", cache.cols())?;
        let prep =
            self.module
                .prepare_kv_norm_rope_rows(LaunchConfig1D::new(rows, RMS_THREADS_U32, 0))?;
        self.module.kv_norm_rope_rows(
            stream, &prep, kv_a, gain, cs, eps, latent, rope, rows, kv_s, kvr, fault,
        )?;
        let prep = self.module.prepare_roped_latent_pack(LaunchConfig1D::new(
            rows,
            PACK_THREADS_U32,
            0,
        ))?;
        self.module.roped_latent_pack(
            stream,
            &prep,
            kvr,
            pos_buf,
            cache_rows,
            row_u16s,
            fmt.tag(),
            rows,
            fault,
            cache.buf_mut(),
        )?;
        Ok(())
    }

    /// Enqueue `h[r] = silu(gate_r · act) · (up_r · act)` for the m = 1
    /// decode shape: `wg`/`wu` are the gate/up weights (Q3_K, `w.rows()`
    /// rows of `110 * n_sb / 4` u32 words, even n_sb — as
    /// `Gpu::enqueue_gemv_q3k` takes), both of the SAME row count, dotted
    /// against the ONE quantized column of `act`. `h` holds `rows` f32.
    /// Asynchronous, allocation-free, capturable.
    pub fn enqueue_gate_up_swiglu(
        &self,
        stream: &CudaStream,
        wg: &DeviceTensor<u32>,
        wu: &DeviceTensor<u32>,
        act: &Q8Act,
        h: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let n_sb = act.n_sb();
        if act.m() != 1 {
            return Err(GpuError::shape(
                "enqueue_gate_up_swiglu",
                format!("m = 1 only (the decode shape), got act.m() = {}", act.m()),
            ));
        }
        if !n_sb.is_multiple_of(2) {
            return Err(GpuError::shape(
                "enqueue_gate_up_swiglu",
                format!(
                    "odd super-block count {n_sb} (K={}) leaves rows \
                 unaligned; repack rows at load time",
                    act.k()
                ),
            ));
        }
        if wg.cols() != 110 * n_sb / 4 || wu.cols() != 110 * n_sb / 4 {
            return Err(GpuError::shape(
                "enqueue_gate_up_swiglu",
                format!(
                    "Q3_K rows are 110*{n_sb}/4 = {} words at K={}, got \
                 gate {} x {}, up {} x {}",
                    110 * n_sb / 4,
                    act.k(),
                    wg.rows(),
                    wg.cols(),
                    wu.rows(),
                    wu.cols()
                ),
            ));
        }
        if wg.rows() != wu.rows() {
            return Err(GpuError::shape(
                "enqueue_gate_up_swiglu",
                format!("gate rows {} != up rows {}", wg.rows(), wu.rows()),
            ));
        }
        let n_rows = wg.rows();
        if n_rows == 0 {
            return Err(GpuError::shape("enqueue_gate_up_swiglu", "empty weight"));
        }
        if h.len() < n_rows {
            return Err(GpuError::shape(
                "enqueue_gate_up_swiglu",
                format!("h.len() {} < rows {n_rows}", h.len()),
            ));
        }
        let what = "enqueue_gate_up_swiglu";
        let n_rows = launch_u32(what, "rows", n_rows)?;
        let n_sb = launch_u32(what, "n_sb", n_sb)?;
        let prep = self.module.prepare_gate_up_swiglu_q3k(LaunchConfig1D::new(
            n_rows.div_ceil(8),
            256,
            0,
        ))?;
        self.module.gate_up_swiglu_q3k(
            stream,
            &prep,
            wg.buf(),
            wu.buf(),
            &act.q3,
            &act.d8,
            n_rows,
            n_sb,
            n_sb.div_ceil(2),
            h,
        )?;
        Ok(())
    }

    /// Enqueue `y[row] = w_row(row0 + row) · act + resid[row]` (Q5_1, the
    /// down projection with the residual folded into the store): `w` packed
    /// by `q5::pack_q5_1` with `cols = q_stride + 2*k/32` over the whole
    /// flat stack (`row0` reaches experts without a gather copy), `act` the
    /// ONE quantized 32-value-block column (m = 1), `resid`/`y` `n_rows`
    /// f32 each. Asynchronous, allocation-free, capturable.
    pub fn enqueue_down_add_q5_1(
        &self,
        stream: &CudaStream,
        w: &DeviceTensor<u32>,
        act: &Q8Blocks32,
        resid: &DeviceBuffer<f32>,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let k_blocks = act.k() / 32;
        if act.m() != 1 {
            return Err(GpuError::shape(
                "enqueue_down_add_q5_1",
                format!("m = 1 only (the decode shape), got act.m() = {}", act.m()),
            ));
        }
        if w.cols() != act.q_stride() + 2 * k_blocks {
            return Err(GpuError::shape(
                "enqueue_down_add_q5_1",
                format!(
                    "Q5_1 row is q_stride + 2*k/32 = {} words, got cols {}",
                    act.q_stride() + 2 * k_blocks,
                    w.cols()
                ),
            ));
        }
        let n_rows = w.rows();
        if n_rows == 0 {
            return Err(GpuError::shape("enqueue_down_add_q5_1", "empty weight"));
        }
        if resid.len() < n_rows || y.len() < n_rows {
            return Err(GpuError::shape(
                "enqueue_down_add_q5_1",
                format!(
                    "resid.len() {} and y.len() {} vs rows {n_rows}",
                    resid.len(),
                    y.len()
                ),
            ));
        }
        let what = "enqueue_down_add_q5_1";
        let k_blocks = launch_u32(what, "k_blocks", k_blocks)?;
        let q_stride = launch_u32(what, "q_stride", act.q_stride())?;
        let n_rows = launch_u32(what, "rows", n_rows)?;
        let prep =
            self.module
                .prepare_down_add_q5_1(LaunchConfig1D::new(n_rows.div_ceil(8), 256, 0))?;
        self.module.down_add_q5_1(
            stream,
            &prep,
            w.buf(),
            &act.q,
            &act.d8,
            &act.s8,
            resid,
            k_blocks,
            q_stride,
            0,
            n_rows,
            y,
        )?;
        Ok(())
    }
}

/// The five buffers of a `Q8Act` on the host — the gate's step-1 comparison
/// between the op and fused paths (`Q8Act`'s fields are crate-private).
/// Diagnostic readback: synchronizes, so load-time/gate use only, never
/// inside a graph capture.
pub struct Q8ActHost {
    pub q3: Vec<u64>,
    pub q4: Vec<u32>,
    pub q6: Vec<u32>,
    pub s8: Vec<i32>,
    pub d8: Vec<f32>,
}

/// Read a `Q8Act`'s buffers back to the host. Synchronizes `stream`.
pub fn readback_q8act(stream: &CudaStream, act: &Q8Act) -> Result<Q8ActHost, GpuError> {
    Ok(Q8ActHost {
        q3: act.q3.to_host_vec(stream)?,
        q4: act.q4.to_host_vec(stream)?,
        q6: act.q6.to_host_vec(stream)?,
        s8: act.s8.to_host_vec(stream)?,
        d8: act.d8.to_host_vec(stream)?,
    })
}
