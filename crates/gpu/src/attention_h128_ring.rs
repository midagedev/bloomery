//! Ring-addressed head-128 primitives. Logical positions index RoPE; only KV addresses wrap.
//! The f16 appends raise [`FaultSite::CacheValue`] on a non-finite source or
//! f16 overflow and mark that cache value NaN.

use crate::GpuError;
use crate::attention_h128::Turn;
use crate::elem::rms_scale_of_mean_checked;
use crate::fault::{FaultSink, FaultSite};
use crate::flash::cache_f16_pair;
use crate::flash::{MERGE_BATCH, online_fold};
use crate::flash_gqa::{
    GROUP, GROUP_16, HEAD, KEY_TILE, SEG_KEYS, merge_sink_body, seg_span, window_cut,
    window_segments,
};
use crate::flash_gqa_h128_swa::{
    GROUP_4, H128SwaArgs, K_STRIDE, MERGE_THREADS, PACKS_16, ROW_QWORDS, THREADS_G4_U32,
    THREADS_U32, group_refusal, group_sinks_refusal, launch_key_heads, live_keys, seg_h128,
    served_group,
};
use crate::launch_u32;
use crate::rope_neox::NeoxArgs;
use crate::rope_neox::neox_pair;
use crate::rope_table::rope_pair_rn;
use cuda_core::{CudaContext, CudaStream, LaunchConfig1D};
use cuda_device::{
    DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, thread, warp,
};
use cuda_host::cuda_module;
use std::sync::Arc;

#[cuda_module]
mod append_kernels {
    use super::*;
    const THREADS: usize = 64;
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(64)]
    #[launch_contract(
        domain = 1,
        block = (64, 1, 1),
        requires = (
            rows >= 1,
            rows <= ctx,
            q.len() >= m * n_head * 128,
            k.len() >= m * n_kv * 128,
            v.len() >= m * n_kv * 128,
            gq.len() >= 128,
            gk.len() >= 128,
            pos.len() >= m,
            cache_k.len() >= n_kv * rows * 128,
            cache_v.len() >= n_kv * rows * 128
        )
    )]
    pub fn qk_rms_append_ring(
        gq: &[f32],
        gk: &[f32],
        pos: &[u32],
        v: &[f32],
        eps: f32,
        n_head: u32,
        n_kv: u32,
        ctx: u32,
        rows: u32,
        m: u32,
        fault: FaultSink,
        mut q: DisjointSlice<f32>,
        mut k: DisjointSlice<f32>,
        mut cache_k: DisjointSlice<u16>,
        mut cache_v: DisjointSlice<u16>,
    ) {
        static mut WSUM: SharedArray<f64, 2> = SharedArray::UNINIT;

        let heads = (n_head + n_kv) as usize;
        let b = thread::blockIdx_x() as usize;
        if b >= m as usize * heads {
            return; // block-uniform
        }
        let t = b / heads;
        let h = b - t * heads;
        let tid = thread::threadIdx_x() as usize;
        let is_q = h < n_head as usize;
        let kh = h.wrapping_sub(n_head as usize);
        let base = if is_q {
            (t * n_head as usize + h) * HEAD
        } else {
            (t * n_kv as usize + kh) * HEAD
        };
        // SAFETY: t < m <= pos.len() by the launch contract.
        let p = unsafe { *pos.get_unchecked(t) } as usize;

        // SAFETY: base + tid + 64 is inside the head's buffer by the launch
        // contract. One thread per value pair.
        let (x0, x1) = unsafe {
            if is_q {
                (
                    *q.get_unchecked_mut(base + tid),
                    *q.get_unchecked_mut(base + tid + THREADS),
                )
            } else {
                (
                    *k.get_unchecked_mut(base + tid),
                    *k.get_unchecked_mut(base + tid + THREADS),
                )
            }
        };
        let mut acc = f64::from(x0 * x0) + f64::from(x1 * x1);
        acc += warp::shuffle_xor_f64(acc, 16);
        acc += warp::shuffle_xor_f64(acc, 8);
        acc += warp::shuffle_xor_f64(acc, 4);
        acc += warp::shuffle_xor_f64(acc, 2);
        acc += warp::shuffle_xor_f64(acc, 1);
        // SAFETY: WSUM is this block's own shared allocation. Two slots, one
        // per warp, written before the barrier that publishes them.
        let ws = unsafe { SharedArray::as_raw_mut_ptr(&raw mut WSUM) };
        if warp::lane_id() == 0 {
            // SAFETY: tid / 32 < 2. One lane per warp writes its slot.
            unsafe { *ws.add(tid / 32) = acc };
        }
        thread::sync_threads();
        // SAFETY: both slots were written before the barrier above.
        let sum = unsafe { *ws.add(0) + *ws.add(1) };
        let mean = (sum / HEAD as f64) as f32;
        let scale = rms_scale_of_mean_checked(mean, eps, fault, tid == 0);

        if p >= ctx as usize {
            if tid == 0 {
                fault.raise(FaultSite::CachePos);
            }
            // SAFETY: the positions read above. This thread owns them.
            unsafe {
                if is_q {
                    *q.get_unchecked_mut(base + tid) = f32::NAN;
                    *q.get_unchecked_mut(base + tid + THREADS) = f32::NAN;
                } else {
                    *k.get_unchecked_mut(base + tid) = f32::NAN;
                    *k.get_unchecked_mut(base + tid + THREADS) = f32::NAN;
                }
            }
            return; // block-uniform: p is the token's
        }
        // SAFETY: tid + 64 < 128 <= the gain's length.
        let (g0, g1) = unsafe {
            let g = if is_q { gq } else { gk };
            (*g.get_unchecked(tid), *g.get_unchecked(tid + THREADS))
        };
        let n0 = (scale * g0) * x0;
        let n1 = (scale * g1) * x1;

        if is_q {
            // SAFETY: the positions read above. This thread owns them.
            unsafe {
                *q.get_unchecked_mut(base + tid) = n0;
                *q.get_unchecked_mut(base + tid + THREADS) = n1;
            }
            return;
        }
        // SAFETY: the positions read above. This thread owns them.
        unsafe {
            *k.get_unchecked_mut(base + tid) = n0;
            *k.get_unchecked_mut(base + tid + THREADS) = n1;
        }
        let row = (kh * rows as usize + p % rows as usize) * HEAD;
        // SAFETY: kh < n_kv and p % rows < rows, so the row is inside both rings.
        // base + tid + 64 is inside v. One thread per pair. The tokens of
        // one launch hold distinct positions, so no two blocks write one row.
        unsafe {
            let (k0, k1) = cache_f16_pair(n0, n1, fault);
            let (v0, v1) = cache_f16_pair(
                *v.get_unchecked(base + tid),
                *v.get_unchecked(base + tid + THREADS),
                fault,
            );
            *cache_k.get_unchecked_mut(row + tid) = k0;
            *cache_k.get_unchecked_mut(row + tid + THREADS) = k1;
            *cache_v.get_unchecked_mut(row + tid) = v0;
            *cache_v.get_unchecked_mut(row + tid + THREADS) = v1;
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(64)]
    #[launch_contract(
        domain = 1,
        block = (64, 1, 1),
        requires = (
            rows >= 1,
            rows <= ctx,
            q.len() >= m * n_head * 128,
            k.len() >= m * n_kv * 128,
            v.len() >= m * n_kv * 128,
            gq.len() >= 128,
            gk.len() >= 128,
            table.len() >= ctx * 128,
            pos.len() >= m,
            cache_k.len() >= n_kv * rows * 128,
            cache_v.len() >= n_kv * rows * 128
        )
    )]
    pub fn head_norm_neox_append_ring(
        gq: &[f32],
        gk: &[f32],
        table: &[f32],
        pos: &[u32],
        v: &[f32],
        eps: f32,
        n_head: u32,
        n_kv: u32,
        ctx: u32,
        rows: u32,
        m: u32,
        fault: FaultSink,
        mut q: DisjointSlice<f32>,
        mut k: DisjointSlice<f32>,
        mut cache_k: DisjointSlice<u16>,
        mut cache_v: DisjointSlice<u16>,
    ) {
        static mut WSUM: SharedArray<f64, 2> = SharedArray::UNINIT;

        let heads = (n_head + n_kv) as usize;
        let b = thread::blockIdx_x() as usize;
        if b >= m as usize * heads {
            return; // block-uniform
        }
        let t = b / heads;
        let h = b - t * heads;
        let tid = thread::threadIdx_x() as usize;
        let is_q = h < n_head as usize;
        let kh = h.wrapping_sub(n_head as usize);
        let base = if is_q {
            (t * n_head as usize + h) * HEAD
        } else {
            (t * n_kv as usize + kh) * HEAD
        };
        // SAFETY: t < m <= pos.len() by the launch contract.
        let p = unsafe { *pos.get_unchecked(t) } as usize;

        // SAFETY: base + tid + 64 < (t·n + h + 1)·128 <= m·n·128, inside the
        // head's buffer by the launch contract; one thread per value pair.
        let (x0, x1) = unsafe {
            if is_q {
                (
                    *q.get_unchecked_mut(base + tid),
                    *q.get_unchecked_mut(base + tid + THREADS),
                )
            } else {
                (
                    *k.get_unchecked_mut(base + tid),
                    *k.get_unchecked_mut(base + tid + THREADS),
                )
            }
        };
        let mut acc = f64::from(x0 * x0) + f64::from(x1 * x1);
        acc += warp::shuffle_xor_f64(acc, 16);
        acc += warp::shuffle_xor_f64(acc, 8);
        acc += warp::shuffle_xor_f64(acc, 4);
        acc += warp::shuffle_xor_f64(acc, 2);
        acc += warp::shuffle_xor_f64(acc, 1);
        // SAFETY: WSUM is this block's own shared allocation; the raw form is
        // the only way to reach it without a reference to a `static mut`.
        // Two slots, one per warp, written before the barrier that publishes
        // them.
        let ws = unsafe { SharedArray::as_raw_mut_ptr(&raw mut WSUM) };
        if warp::lane_id() == 0 {
            // SAFETY: tid / 32 < 2; one lane per warp writes its slot.
            unsafe { *ws.add(tid / 32) = acc };
        }
        thread::sync_threads();
        // SAFETY: both slots were written before the barrier above.
        let sum = unsafe { *ws.add(0) + *ws.add(1) };
        let mean = (sum / HEAD as f64) as f32;
        let scale = rms_scale_of_mean_checked(mean, eps, fault, tid == 0);

        if p >= ctx as usize {
            if tid == 0 {
                fault.raise(FaultSite::CachePos);
            }
            // SAFETY: the positions read above; this thread owns them.
            unsafe {
                if is_q {
                    *q.get_unchecked_mut(base + tid) = f32::NAN;
                    *q.get_unchecked_mut(base + tid + THREADS) = f32::NAN;
                } else {
                    *k.get_unchecked_mut(base + tid) = f32::NAN;
                    *k.get_unchecked_mut(base + tid + THREADS) = f32::NAN;
                }
            }
            return; // block-uniform: p is the token's
        }
        // SAFETY: tid + 64 < 128 <= the gain's length; p < ctx and 2·tid + 1
        // < 128, so the table pair is inside row p of the table's ctx rows.
        let (g0, g1, c, s) = unsafe {
            let g = if is_q { gq } else { gk };
            (
                *g.get_unchecked(tid),
                *g.get_unchecked(tid + THREADS),
                *table.get_unchecked(p * HEAD + 2 * tid),
                *table.get_unchecked(p * HEAD + 2 * tid + 1),
            )
        };
        let n0 = (scale * g0) * x0;
        let n1 = (scale * g1) * x1;
        let (y0, y1) = neox_pair(n0, n1, c, s);

        if is_q {
            // SAFETY: the positions read above; this thread owns them.
            unsafe {
                *q.get_unchecked_mut(base + tid) = y0;
                *q.get_unchecked_mut(base + tid + THREADS) = y1;
            }
            return;
        }
        // SAFETY: the positions read above; this thread owns them.
        unsafe {
            *k.get_unchecked_mut(base + tid) = y0;
            *k.get_unchecked_mut(base + tid + THREADS) = y1;
        }
        let row = (kh * rows as usize + p % rows as usize) * HEAD;
        // SAFETY: kh < n_kv and p % rows < rows, so row + 127 < n_kv·rows·128 <= the
        // planes' lengths; base + tid + 64 < m·n_kv·128 <= v.len(). One
        // thread per pair of the row; the tokens of one launch hold distinct
        // positions (the launch contract; the engine's embedding launch
        // writes consecutive ones), so no two blocks write one row.
        unsafe {
            let (k0, k1) = cache_f16_pair(y0, y1, fault);
            let (v0, v1) = cache_f16_pair(
                *v.get_unchecked(base + tid),
                *v.get_unchecked(base + tid + THREADS),
                fault,
            );
            *cache_k.get_unchecked_mut(row + tid) = k0;
            *cache_k.get_unchecked_mut(row + tid + THREADS) = k1;
            *cache_v.get_unchecked_mut(row + tid) = v0;
            *cache_v.get_unchecked_mut(row + tid + THREADS) = v1;
        }
    }
}

/// The head-norm append whose turn is NORM pairs over the whole head (GPT-J, llama's NORM rope:
/// pairs `(2i, 2i + 1)`, pair `i` by the table's pair `i`), a module of its own so the bundles of
/// the NeoX and NoPE appends above keep their code. One entry serves the plane (`rows == ctx`)
/// and the ring (`rows < ctx`): key position `p` lands in row `p mod rows`.
#[cuda_module]
mod norm_pair_kernels {
    use super::*;
    const THREADS: usize = 64;

    /// The head RMS norm, the NORM-pair turn and the f16 append of `m` tokens. Block `b =
    /// t·(n_head + n_kv) + h`, 64 threads; thread `tid` owns a head's values `tid` and `tid + 64`.
    /// The norm is `head_norm_neox_append_ring`'s bit for bit (each square in f32, the two added
    /// in f64, the warp butterfly in f64, the two warps' sums in warp order, `(sum / 128) as f32`,
    /// `rms_scale_of_mean_checked`), each value `(scale · gain) · x`. The turn is
    /// [`rope_pair_rn`] on the pair's two normalized values — the partner of value `i` is value
    /// `i ^ 1`, which the adjacent lane holds in the same slot, read by a shuffle — by the table's
    /// row `pos[t]`: values `tid` and `tid ^ 1` by pair `tid / 2`, values `tid + 64` and
    /// `(tid + 64) ^ 1` by pair `tid / 2 + 32`. A query head is written back in place; a key head
    /// is written back in place and appended, rounded once to f16, with value head `j` of `v`, at
    /// ring row `j·rows + pos[t] mod rows`. A position at or past `ctx` raises
    /// [`FaultSite::CachePos`], writes NaN over the head in place and appends nothing; a
    /// non-finite or overflowing cache value raises [`FaultSite::CacheValue`] and is stored NaN.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(64)]
    #[launch_contract(
        domain = 1,
        block = (64, 1, 1),
        requires = (
            rows >= 1,
            rows <= ctx,
            q.len() >= m * n_head * 128,
            k.len() >= m * n_kv * 128,
            v.len() >= m * n_kv * 128,
            gq.len() >= 128,
            gk.len() >= 128,
            table.len() >= ctx * 128,
            pos.len() >= m,
            cache_k.len() >= n_kv * rows * 128,
            cache_v.len() >= n_kv * rows * 128
        )
    )]
    pub fn head_norm_rope_norm_append_ring(
        gq: &[f32],
        gk: &[f32],
        table: &[f32],
        pos: &[u32],
        v: &[f32],
        eps: f32,
        n_head: u32,
        n_kv: u32,
        ctx: u32,
        rows: u32,
        m: u32,
        fault: FaultSink,
        mut q: DisjointSlice<f32>,
        mut k: DisjointSlice<f32>,
        mut cache_k: DisjointSlice<u16>,
        mut cache_v: DisjointSlice<u16>,
    ) {
        static mut WSUM: SharedArray<f64, 2> = SharedArray::UNINIT;

        let heads = (n_head + n_kv) as usize;
        let b = thread::blockIdx_x() as usize;
        if b >= m as usize * heads {
            return; // block-uniform
        }
        let t = b / heads;
        let h = b - t * heads;
        let tid = thread::threadIdx_x() as usize;
        let is_q = h < n_head as usize;
        let kh = h.wrapping_sub(n_head as usize);
        let base = if is_q {
            (t * n_head as usize + h) * HEAD
        } else {
            (t * n_kv as usize + kh) * HEAD
        };
        // SAFETY: t < m <= pos.len() by the launch contract.
        let p = unsafe { *pos.get_unchecked(t) } as usize;

        // SAFETY: base + tid + 64 < (t·n + h + 1)·128 <= m·n·128, inside the
        // head's buffer by the launch contract; the thread owns the two values.
        let (x0, x1) = unsafe {
            if is_q {
                (
                    *q.get_unchecked_mut(base + tid),
                    *q.get_unchecked_mut(base + tid + THREADS),
                )
            } else {
                (
                    *k.get_unchecked_mut(base + tid),
                    *k.get_unchecked_mut(base + tid + THREADS),
                )
            }
        };
        let mut acc = f64::from(x0 * x0) + f64::from(x1 * x1);
        acc += warp::shuffle_xor_f64(acc, 16);
        acc += warp::shuffle_xor_f64(acc, 8);
        acc += warp::shuffle_xor_f64(acc, 4);
        acc += warp::shuffle_xor_f64(acc, 2);
        acc += warp::shuffle_xor_f64(acc, 1);
        // SAFETY: WSUM is this block's own shared allocation; the raw form is
        // the only way to reach it without a reference to a `static mut`.
        // Two slots, one per warp, written before the barrier that publishes
        // them.
        let ws = unsafe { SharedArray::as_raw_mut_ptr(&raw mut WSUM) };
        if warp::lane_id() == 0 {
            // SAFETY: tid / 32 < 2; one lane per warp writes its slot.
            unsafe { *ws.add(tid / 32) = acc };
        }
        thread::sync_threads();
        // SAFETY: both slots were written before the barrier above.
        let sum = unsafe { *ws.add(0) + *ws.add(1) };
        let mean = (sum / HEAD as f64) as f32;
        let scale = rms_scale_of_mean_checked(mean, eps, fault, tid == 0);

        if p >= ctx as usize {
            if tid == 0 {
                fault.raise(FaultSite::CachePos);
            }
            // SAFETY: the positions read above; this thread owns them.
            unsafe {
                if is_q {
                    *q.get_unchecked_mut(base + tid) = f32::NAN;
                    *q.get_unchecked_mut(base + tid + THREADS) = f32::NAN;
                } else {
                    *k.get_unchecked_mut(base + tid) = f32::NAN;
                    *k.get_unchecked_mut(base + tid + THREADS) = f32::NAN;
                }
            }
            return; // block-uniform: p is the token's
        }
        // SAFETY: tid + 64 < 128 <= the gain's length.
        let (g0, g1) = unsafe {
            let g = if is_q { gq } else { gk };
            (*g.get_unchecked(tid), *g.get_unchecked(tid + THREADS))
        };
        let n0 = (scale * g0) * x0;
        let n1 = (scale * g1) * x1;
        // The value at the index xor 1 is the adjacent lane's: tid and tid + 64
        // keep their parity, so the partner of each is the other lane's same slot.
        let (m0, m1) = (warp::shuffle_xor_f32(n0, 1), warp::shuffle_xor_f32(n1, 1));
        let at = p * HEAD + (tid - tid % 2);
        // SAFETY: p < ctx and tid - tid % 2 + 65 < 128, so both pairs are inside
        // row p of the table's ctx rows.
        let (c0, s0, c1, s1) = unsafe {
            (
                *table.get_unchecked(at),
                *table.get_unchecked(at + 1),
                *table.get_unchecked(at + THREADS),
                *table.get_unchecked(at + THREADS + 1),
            )
        };
        let odd = tid % 2 == 1;
        let (a0, b0) = if odd { (m0, n0) } else { (n0, m0) };
        let (a1, b1) = if odd { (m1, n1) } else { (n1, m1) };
        let (r00, r01) = rope_pair_rn(a0, b0, c0, s0);
        let (r10, r11) = rope_pair_rn(a1, b1, c1, s1);
        let y0 = if odd { r01 } else { r00 };
        let y1 = if odd { r11 } else { r10 };

        if is_q {
            // SAFETY: the positions read above; this thread owns them.
            unsafe {
                *q.get_unchecked_mut(base + tid) = y0;
                *q.get_unchecked_mut(base + tid + THREADS) = y1;
            }
            return;
        }
        // SAFETY: the positions read above; this thread owns them.
        unsafe {
            *k.get_unchecked_mut(base + tid) = y0;
            *k.get_unchecked_mut(base + tid + THREADS) = y1;
        }
        let row = (kh * rows as usize + p % rows as usize) * HEAD;
        // SAFETY: kh < n_kv and p % rows < rows, so row + 127 < n_kv·rows·128 <= the
        // planes' lengths; base + tid + 64 < m·n_kv·128 <= v.len(). One
        // thread per two values of the row; the tokens of one launch hold distinct
        // positions modulo rows (the launch contract), so no two blocks write one row.
        unsafe {
            let (k0, k1) = cache_f16_pair(y0, y1, fault);
            let (v0, v1) = cache_f16_pair(
                *v.get_unchecked(base + tid),
                *v.get_unchecked(base + tid + THREADS),
                fault,
            );
            *cache_k.get_unchecked_mut(row + tid) = k0;
            *cache_k.get_unchecked_mut(row + tid + THREADS) = k1;
            *cache_v.get_unchecked_mut(row + tid) = v0;
            *cache_v.get_unchecked_mut(row + tid + THREADS) = v1;
        }
    }
}

#[cuda_module]
mod flash_kernels {
    use super::*;
    /// Segment pass at [`GROUP`] query heads a key head (`seg_h128` under
    /// `RING`): a block of 256 threads, warp `w` is query head `kh·8 + w`.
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
            rows >= 1,
            rows <= ctx,
            n_keys_buf.len() >= m,
            segs >= 1,
            q.len() >= m * n_kv * 8 * 128,
            kc.len() >= n_kv * rows * 128,
            vc.len() >= n_kv * rows * 128,
            part_v.len() >= m * n_kv * 8 * segs * 128,
            part_ms.len() >= m * n_kv * 8 * segs * 2
        )
    )]
    pub fn gqa_flash_seg_h128_swa_ring(
        q: &[f32],
        kc: &[u16],
        vc: &[u16],
        n_keys_buf: &[u32],
        scale: f32,
        n_kv: u32,
        ctx: u32,
        segs: u32,
        seg_keys: u32,
        rows: u32,
        m: u32,
        window: u32,
        part_v: DisjointSlice<f32>,
        part_ms: DisjointSlice<f32>,
    ) {
        static mut QS: SharedArray<f32, { GROUP * HEAD }> = SharedArray::UNINIT;
        static mut KS: SharedArray<u32, { KEY_TILE * K_STRIDE }> = SharedArray::UNINIT;
        static mut VS: SharedArray<u64, { KEY_TILE * ROW_QWORDS }> = SharedArray::UNINIT;
        static mut WS: SharedArray<f32, { GROUP * KEY_TILE }> = SharedArray::UNINIT;

        // SAFETY: each `static mut` above is this block's own shared
        // allocation, sized for GROUP query heads; the raw form reaches it
        // without a reference. The launch contract is `seg_h128`'s under
        // RING at GROUP, and the block is GROUP · 32 threads.
        unsafe {
            seg_h128::<GROUP, true, 1>(
                q,
                kc,
                vc,
                n_keys_buf,
                scale,
                n_kv,
                ctx,
                rows,
                segs,
                seg_keys,
                m,
                window,
                part_v,
                part_ms,
                SharedArray::as_raw_mut_ptr(&raw mut QS),
                SharedArray::as_raw_mut_ptr(&raw mut KS),
                SharedArray::as_raw_mut_ptr(&raw mut VS),
                SharedArray::as_raw_mut_ptr(&raw mut WS),
            )
        };
    }

    /// [`gqa_flash_seg_h128_swa_ring`] at [`GROUP_4`] query heads a key head
    /// (`seg_h128` under `RING`): a block of 128 threads, warp `w` is query
    /// head `kh·4 + w`, and a head's partials are the group of eight's for the
    /// same keys.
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
            rows >= 1,
            rows <= ctx,
            n_keys_buf.len() >= m,
            segs >= 1,
            q.len() >= m * n_kv * 4 * 128,
            kc.len() >= n_kv * rows * 128,
            vc.len() >= n_kv * rows * 128,
            part_v.len() >= m * n_kv * 4 * segs * 128,
            part_ms.len() >= m * n_kv * 4 * segs * 2
        )
    )]
    pub fn gqa_flash_seg_h128_swa_ring_g4(
        q: &[f32],
        kc: &[u16],
        vc: &[u16],
        n_keys_buf: &[u32],
        scale: f32,
        n_kv: u32,
        ctx: u32,
        segs: u32,
        seg_keys: u32,
        rows: u32,
        m: u32,
        window: u32,
        part_v: DisjointSlice<f32>,
        part_ms: DisjointSlice<f32>,
    ) {
        static mut QS: SharedArray<f32, { GROUP_4 * HEAD }> = SharedArray::UNINIT;
        static mut KS: SharedArray<u32, { KEY_TILE * K_STRIDE }> = SharedArray::UNINIT;
        static mut VS: SharedArray<u64, { KEY_TILE * ROW_QWORDS }> = SharedArray::UNINIT;
        static mut WS: SharedArray<f32, { GROUP_4 * KEY_TILE }> = SharedArray::UNINIT;

        // SAFETY: each `static mut` above is this block's own shared
        // allocation, sized for GROUP_4 query heads; the raw form reaches it
        // without a reference. The launch contract is `seg_h128`'s under
        // RING at GROUP_4, and the block is GROUP_4 · 32 threads.
        unsafe {
            seg_h128::<GROUP_4, true, 1>(
                q,
                kc,
                vc,
                n_keys_buf,
                scale,
                n_kv,
                ctx,
                rows,
                segs,
                seg_keys,
                m,
                window,
                part_v,
                part_ms,
                SharedArray::as_raw_mut_ptr(&raw mut QS),
                SharedArray::as_raw_mut_ptr(&raw mut KS),
                SharedArray::as_raw_mut_ptr(&raw mut VS),
                SharedArray::as_raw_mut_ptr(&raw mut WS),
            )
        };
    }

    /// [`gqa_flash_seg_h128_swa_ring`] over `n_kv` virtual key heads, two a
    /// ring (`seg_h128` under `RING` at `PACKS` 2): the group-16 launch. Block
    /// key head `kh` reads the ring of key head `kh / 2`, warp `w` is query
    /// head `kh·8 + w`, and a head's partials are the group of eight's for the
    /// same keys. `n_kv` is even.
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
            rows >= 1,
            rows <= ctx,
            n_keys_buf.len() >= m,
            segs >= 1,
            q.len() >= m * n_kv * 8 * 128,
            kc.len() >= n_kv * rows * 64,
            vc.len() >= n_kv * rows * 64,
            part_v.len() >= m * n_kv * 8 * segs * 128,
            part_ms.len() >= m * n_kv * 8 * segs * 2
        )
    )]
    pub fn gqa_flash_seg_h128_swa_ring_p2(
        q: &[f32],
        kc: &[u16],
        vc: &[u16],
        n_keys_buf: &[u32],
        scale: f32,
        n_kv: u32,
        ctx: u32,
        segs: u32,
        seg_keys: u32,
        rows: u32,
        m: u32,
        window: u32,
        part_v: DisjointSlice<f32>,
        part_ms: DisjointSlice<f32>,
    ) {
        static mut QS: SharedArray<f32, { GROUP * HEAD }> = SharedArray::UNINIT;
        static mut KS: SharedArray<u32, { KEY_TILE * K_STRIDE }> = SharedArray::UNINIT;
        static mut VS: SharedArray<u64, { KEY_TILE * ROW_QWORDS }> = SharedArray::UNINIT;
        static mut WS: SharedArray<f32, { GROUP * KEY_TILE }> = SharedArray::UNINIT;

        // SAFETY: each `static mut` above is this block's own shared
        // allocation, sized for GROUP query heads; the raw form reaches it
        // without a reference. The launch contract is `seg_h128`'s under
        // RING at GROUP with two key heads a ring, and the block is GROUP ·
        // 32 threads.
        unsafe {
            seg_h128::<GROUP, true, PACKS_16>(
                q,
                kc,
                vc,
                n_keys_buf,
                scale,
                n_kv,
                ctx,
                rows,
                segs,
                seg_keys,
                m,
                window,
                part_v,
                part_ms,
                SharedArray::as_raw_mut_ptr(&raw mut QS),
                SharedArray::as_raw_mut_ptr(&raw mut KS),
                SharedArray::as_raw_mut_ptr(&raw mut VS),
                SharedArray::as_raw_mut_ptr(&raw mut WS),
            )
        };
    }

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
            n_keys_buf.len() >= m,
            segs >= 1,
            sinks.len() >= n_head,
            part_v.len() >= m * n_head * segs * 128,
            part_ms.len() >= m * n_head * segs * 2,
            y.len() >= m * n_head * 128
        )
    )]
    pub fn gqa_flash_merge_h128_swa_ring(
        part_v: &[f32],
        part_ms: &[f32],
        n_keys_buf: &[u32],
        sinks: &[f32],
        n_head: u32,
        ctx: u32,
        segs: u32,
        seg_keys: u32,
        m: u32,
        window: u32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
    ) {
        let b = thread::blockIdx_x() as usize;
        let nh = n_head as usize;
        if b >= m as usize * nh {
            return; // block-uniform
        }
        let t = b / nh;
        let h = b - t * nh;
        let d = thread::threadIdx_x() as usize;
        let n_seg = segs as usize;
        // SAFETY: t < m <= n_keys_buf.len() by the launch contract.
        let limit = live_keys(unsafe { *n_keys_buf.get_unchecked(t) }, ctx as usize);
        if limit == 0 {
            if d == 0 {
                fault.raise(FaultSite::KeyCount);
            }
            // SAFETY: b·HEAD + d is inside y; thread d owns it.
            unsafe { *y.get_unchecked_mut(b * HEAD + d) = f32::NAN };
            return; // block-uniform: the row is the block's
        }
        let (_, n_w) = window_cut(limit, window as usize);
        let live = n_w.div_ceil(seg_span(n_w, n_seg, seg_keys as usize));
        let mut mx = f32::NEG_INFINITY;
        let mut s = 0.0f32;
        let mut acc = 0.0f32;
        let mut j = 0usize;
        while j < live {
            let mut ms = [0.0f32; 2 * MERGE_BATCH];
            let mut vs = [0.0f32; MERGE_BATCH];
            for i in 0..MERGE_BATCH {
                cuda_device::thread::__unroll_config::<0>();
                if j + i < live {
                    let idx = b * n_seg + j + i;
                    // SAFETY: idx is inside the row's segments, so both
                    // partials and the value dim are inside the buffers.
                    unsafe {
                        ms[2 * i] = *part_ms.get_unchecked(2 * idx);
                        ms[2 * i + 1] = *part_ms.get_unchecked(2 * idx + 1);
                        vs[i] = *part_v.get_unchecked(idx * HEAD + d);
                    }
                }
            }
            for i in 0..MERGE_BATCH {
                cuda_device::thread::__unroll_config::<0>();
                if j + i < live && ms[2 * i + 1] != 0.0 {
                    (mx, s, acc) = online_fold(mx, s, acc, ms[2 * i], ms[2 * i + 1], vs[i]);
                }
            }
            j += MERGE_BATCH;
        }
        // SAFETY: h < n_head <= sinks.len() by the launch contract.
        let sink = unsafe { *sinks.get_unchecked(h) };
        // The sink joins last, after every live segment.
        let (_, s, acc) = online_fold(mx, s, acc, sink, 1.0, 0.0);
        let out = if sink.is_nan() || sink == f32::INFINITY {
            f32::NAN
        } else {
            acc * (1.0 / s)
        };
        // SAFETY: b·HEAD + d is inside y; thread d owns it.
        unsafe { *y.get_unchecked_mut(b * HEAD + d) = out };
    }

    /// The merge of a layer with no sinks: [`gqa_flash_merge_h128_swa_ring`]'s
    /// walk over the segments (`merge_sink_body` without the sink),
    /// `acc · (1/s)`. Segments ascending: this order is the gate.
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
            n_keys_buf.len() >= m,
            segs >= 1,
            part_v.len() >= m * n_head * segs * 128,
            part_ms.len() >= m * n_head * segs * 2,
            y.len() >= m * n_head * 128
        )
    )]
    pub fn gqa_flash_merge_h128_swa_ring_nosink(
        part_v: &[f32],
        part_ms: &[f32],
        n_keys_buf: &[u32],
        n_head: u32,
        ctx: u32,
        segs: u32,
        seg_keys: u32,
        m: u32,
        window: u32,
        fault: FaultSink,
        y: DisjointSlice<f32>,
    ) {
        // SAFETY: the launch contract is `merge_sink_body`'s at HEAD without
        // the sink, and the block is HEAD threads.
        unsafe {
            merge_sink_body::<HEAD, false>(
                part_v,
                part_ms,
                n_keys_buf,
                &[],
                n_head,
                ctx,
                segs,
                seg_keys,
                m,
                window as usize,
                fault,
                y,
            )
        };
    }
}

/// New ring entries; legacy plane entries stay in their original modules. The NORM-pair append
/// serves the plane too (`rows == ctx`): it has no legacy plane entry.
pub(crate) struct Kernels {
    append: append_kernels::LoadedModule,
    norm_pair: norm_pair_kernels::LoadedModule,
    flash: flash_kernels::LoadedModule,
}

impl Kernels {
    pub(crate) fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: the embedded modules belong to this crate; every launch is checked below.
        let append = unsafe { crate::shared_module!(append_kernels, ctx)? };
        // SAFETY: this crate owns this embedded module too.
        let norm_pair = unsafe { crate::shared_module!(norm_pair_kernels, ctx)? };
        // SAFETY: this crate owns this embedded module too.
        let flash = unsafe { crate::shared_module!(flash_kernels, ctx)? };
        Ok(Self {
            append,
            norm_pair,
            flash,
        })
    }

    /// The head-norm append of `args.m` tokens into `rows` rows a key head, turned by `turn`
    /// (no turn, NeoX halves or NORM pairs, each over the whole head). `rows < ctx` is a ring
    /// (key position `p` in row `p mod rows`); `rows == ctx` is a plane, which only the NORM-pair
    /// turn takes here (the others' plane entries are `rope_neox`'s and `qk_rms`'s).
    ///
    /// # Safety
    /// Valid positions are distinct modulo `rows`.
    pub(crate) unsafe fn append(
        &self,
        stream: &CudaStream,
        args: NeoxArgs<'_>,
        rows: usize,
        turn: Turn,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "attention_h128::ring_append";
        let NeoxArgs {
            q,
            k,
            v,
            gq,
            gk,
            table,
            pos,
            eps,
            n_head,
            n_kv,
            ctx,
            m,
            fault,
            cache_k,
            cache_v,
        } = args;
        if n_head == 0 || n_kv == 0 || ctx == 0 || rows == 0 || rows > ctx || m == 0 || m > rows {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "need heads/kv >=1, 1<=rows<=ctx and 1<=m<=rows: heads={n_head} kv={n_kv} ctx={ctx} rows={rows} m={m}"
                ),
            ));
        }
        let plane = n_kv
            .checked_mul(rows)
            .and_then(|n| n.checked_mul(HEAD))
            .ok_or_else(|| GpuError::shape(WHAT, "cache shape overflow"))?;
        let q_len = m
            .checked_mul(n_head)
            .and_then(|n| n.checked_mul(HEAD))
            .ok_or_else(|| GpuError::shape(WHAT, "query shape overflow"))?;
        let kv_len = m
            .checked_mul(n_kv)
            .and_then(|n| n.checked_mul(HEAD))
            .ok_or_else(|| GpuError::shape(WHAT, "key shape overflow"))?;
        for (name, got, need) in [
            ("q", q.len(), q_len),
            ("k", k.len(), kv_len),
            ("v", v.len(), kv_len),
            ("gq", gq.len(), HEAD),
            ("gk", gk.len(), HEAD),
            ("pos", pos.len(), m),
            ("cache_k", cache_k.len(), plane),
            ("cache_v", cache_v.len(), plane),
            (
                "table",
                table.len(),
                if turn != Turn::None {
                    ctx.checked_mul(HEAD)
                        .ok_or_else(|| GpuError::shape(WHAT, "table shape overflow"))?
                } else {
                    0
                },
            ),
        ] {
            if got < need {
                return Err(GpuError::shape(
                    WHAT,
                    format!("{name}.len() {got} < {need}"),
                ));
            }
        }
        let grid = launch_u32(
            WHAT,
            "grid",
            m.checked_mul(
                n_head
                    .checked_add(n_kv)
                    .ok_or_else(|| GpuError::shape(WHAT, "head count overflow"))?,
            )
            .ok_or_else(|| GpuError::shape(WHAT, "grid overflow"))?,
        )?;
        let nh = launch_u32(WHAT, "heads", n_head)?;
        let nkv = launch_u32(WHAT, "kv", n_kv)?;
        let ctx = launch_u32(WHAT, "ctx", ctx)?;
        let rows = launch_u32(WHAT, "rows", rows)?;
        let m = launch_u32(WHAT, "m", m)?;
        match turn {
            Turn::NormPair => {
                let prep = self
                    .norm_pair
                    .prepare_head_norm_rope_norm_append_ring(LaunchConfig1D::new(grid, 64, 0))?;
                self.norm_pair.head_norm_rope_norm_append_ring(
                    stream, &prep, gq, gk, table, pos, v, eps, nh, nkv, ctx, rows, m, fault, q, k,
                    cache_k, cache_v,
                )?;
            }
            Turn::Neox => {
                let prep = self
                    .append
                    .prepare_head_norm_neox_append_ring(LaunchConfig1D::new(grid, 64, 0))?;
                self.append.head_norm_neox_append_ring(
                    stream, &prep, gq, gk, table, pos, v, eps, nh, nkv, ctx, rows, m, fault, q, k,
                    cache_k, cache_v,
                )?;
            }
            Turn::None => {
                let prep = self
                    .append
                    .prepare_qk_rms_append_ring(LaunchConfig1D::new(grid, 64, 0))?;
                self.append.qk_rms_append_ring(
                    stream, &prep, gq, gk, pos, v, eps, nh, nkv, ctx, rows, m, fault, q, k,
                    cache_k, cache_v,
                )?;
            }
        }
        Ok(())
    }

    /// Enqueue `m` rows of a window layer over a ring of `rows` rows. `n_head`
    /// is `8 · n_kv`, `4 · n_kv` or `16 · n_kv` (two blocks a key head); any
    /// other group is refused by name. `sinks` `None` runs the merge with no
    /// sink term; sinks at a group of four or sixteen are refused by name
    /// (`group_sinks_refusal`).
    pub(crate) fn attention(
        &self,
        stream: &CudaStream,
        args: H128SwaArgs<'_>,
        n_head: usize,
        rows: usize,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "attention_h128::ring_attention";
        let H128SwaArgs {
            q,
            kc,
            vc,
            n_keys,
            scale,
            n_kv,
            ctx,
            m,
            window,
            sinks,
            part_v,
            part_ms,
            fault,
            y,
        } = args;
        if n_kv == 0
            || ctx == 0
            || rows == 0
            || rows > ctx
            || m == 0
            || !scale.is_finite()
            || window == 0
            || window > rows
            || m > rows - window + 1
        {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "invalid ring geometry: heads={n_head} kv={n_kv} ctx={ctx} rows={rows} m={m} window={window} scale={scale}"
                ),
            ));
        }
        let Some(group) = served_group(n_head, n_kv) else {
            return Err(GpuError::shape(
                WHAT,
                group_refusal("ring kernels", n_head, n_kv),
            ));
        };
        if let Some(why) = group_sinks_refusal(group, sinks.is_some()) {
            return Err(GpuError::shape(WHAT, why));
        }
        let segs = window_segments(window);
        let heads = m
            .checked_mul(n_head)
            .ok_or_else(|| GpuError::shape(WHAT, "heads overflow"))?;
        let partials = heads
            .checked_mul(segs)
            .ok_or_else(|| GpuError::shape(WHAT, "partials overflow"))?;
        for (name, got, need) in [
            ("q", q.len(), heads.checked_mul(HEAD)),
            (
                "kc",
                kc.len(),
                n_kv.checked_mul(rows).and_then(|n| n.checked_mul(HEAD)),
            ),
            (
                "vc",
                vc.len(),
                n_kv.checked_mul(rows).and_then(|n| n.checked_mul(HEAD)),
            ),
            ("n_keys", n_keys.len(), Some(m)),
            ("part_v", part_v.len(), partials.checked_mul(HEAD)),
            ("part_ms", part_ms.len(), partials.checked_mul(2)),
            ("y", y.len(), heads.checked_mul(HEAD)),
        ] {
            let need =
                need.ok_or_else(|| GpuError::shape(WHAT, format!("{name} shape overflow")))?;
            if got < need {
                return Err(GpuError::shape(
                    WHAT,
                    format!("{name}.len() {got} < {need}"),
                ));
            }
        }
        if let Some(sinks) = sinks
            && sinks.len() < n_head
        {
            return Err(GpuError::shape(
                WHAT,
                format!("sinks.len() {} < {n_head}", sinks.len()),
            ));
        }
        let key_heads = launch_key_heads(group, n_kv);
        let grid = launch_u32(
            WHAT,
            "grid",
            m.checked_mul(key_heads)
                .and_then(|n| n.checked_mul(segs))
                .ok_or_else(|| GpuError::shape(WHAT, "grid overflow"))?,
        )?;
        let nkv = launch_u32(WHAT, "kv", key_heads)?;
        let ctx = launch_u32(WHAT, "ctx", ctx)?;
        let rows = launch_u32(WHAT, "rows", rows)?;
        let ns = launch_u32(WHAT, "segments", segs)?;
        let sk = launch_u32(WHAT, "segment keys", SEG_KEYS)?;
        let mu = launch_u32(WHAT, "m", m)?;
        let window = launch_u32(WHAT, "window", window)?;
        let nh = launch_u32(WHAT, "heads", n_head)?;
        match group {
            GROUP_4 => {
                let prep =
                    self.flash
                        .prepare_gqa_flash_seg_h128_swa_ring_g4(LaunchConfig1D::new(
                            grid,
                            THREADS_G4_U32,
                            0,
                        ))?;
                self.flash.gqa_flash_seg_h128_swa_ring_g4(
                    stream,
                    &prep,
                    q,
                    kc,
                    vc,
                    n_keys,
                    scale,
                    nkv,
                    ctx,
                    ns,
                    sk,
                    rows,
                    mu,
                    window,
                    &mut *part_v,
                    &mut *part_ms,
                )?;
            }
            GROUP => {
                let prep = self
                    .flash
                    .prepare_gqa_flash_seg_h128_swa_ring(LaunchConfig1D::new(
                        grid,
                        THREADS_U32,
                        0,
                    ))?;
                self.flash.gqa_flash_seg_h128_swa_ring(
                    stream,
                    &prep,
                    q,
                    kc,
                    vc,
                    n_keys,
                    scale,
                    nkv,
                    ctx,
                    ns,
                    sk,
                    rows,
                    mu,
                    window,
                    &mut *part_v,
                    &mut *part_ms,
                )?;
            }
            GROUP_16 => {
                let prep =
                    self.flash
                        .prepare_gqa_flash_seg_h128_swa_ring_p2(LaunchConfig1D::new(
                            grid,
                            THREADS_U32,
                            0,
                        ))?;
                self.flash.gqa_flash_seg_h128_swa_ring_p2(
                    stream,
                    &prep,
                    q,
                    kc,
                    vc,
                    n_keys,
                    scale,
                    nkv,
                    ctx,
                    ns,
                    sk,
                    rows,
                    mu,
                    window,
                    &mut *part_v,
                    &mut *part_ms,
                )?;
            }
            other => {
                return Err(GpuError::shape(
                    WHAT,
                    format!("no segment entry for a group of {other}, which served_group admitted"),
                ));
            }
        }
        let merge = LaunchConfig1D::new(launch_u32(WHAT, "merge grid", heads)?, MERGE_THREADS, 0);
        if let Some(sinks) = sinks {
            let prep = self.flash.prepare_gqa_flash_merge_h128_swa_ring(merge)?;
            self.flash.gqa_flash_merge_h128_swa_ring(
                stream, &prep, part_v, part_ms, n_keys, sinks, nh, ctx, ns, sk, mu, window, fault,
                y,
            )?;
        } else {
            let prep = self
                .flash
                .prepare_gqa_flash_merge_h128_swa_ring_nosink(merge)?;
            self.flash.gqa_flash_merge_h128_swa_ring_nosink(
                stream, &prep, part_v, part_ms, n_keys, nh, ctx, ns, sk, mu, window, fault, y,
            )?;
        }
        Ok(())
    }
}
