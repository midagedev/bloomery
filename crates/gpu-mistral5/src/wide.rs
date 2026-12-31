//! The wide residual of Mistral 5 on the card: a token's state is `streams` rows of `dim` values
//! (3 at Nano and Flash), a sublayer reads one normed mix of them and writes its output back into
//! all of them (the host reference and its sources: `model::arch::mistral5::wide`).
//!
//! - read: `mix = sum_s f_s · x_s` (an FMA chain in stream order from 0), then
//!   `mix · rsqrt(mean(mix²) + eps) · w` (the weight multiplies directly, no `1 + w`);
//! - write: `x_s <- update · c_s + x_s · r_s`, one FMA over the separately rounded product.
//!
//! One entry, `wide_write_read`, one block of [`WIDE_THREADS`] a token: the write of one sublayer's
//! output fused with the reads of the next sublayer(s), so a sublayer boundary is one launch — the
//! reference fuses them the same way (`_fused_wide_read_rms_norm_kernel`). It optionally starts
//! the streams from the embedding rows (each repeated into every stream, `model.py:798`), adds a
//! second update (the MoE's shared expert beside its routed output), and makes one or two reads
//! (a MoE block's mixer row and its shortcut row read the same block-start streams). The last
//! block's read is the model's readout (`wide_residual_readout` and the final norm).
//!
//! A step and a verify's few rows at Nano's width take a second form of the same arithmetic
//! ([`LANE_ROWS`]), `wide_write_read_3x3072` over the trunk's three streams and
//! `wide_write_read_1x3072` over the draft block's one: one block of [`WIDE_LANES`] lanes a token,
//! three values a lane, every load issued before the first use, the row held in registers through
//! its norm, and the sum of squares kept in pairs of f32 ([`crate::dsum`]) instead of on the card's
//! FP64 units. The draft's input pack of so few rows, two norms of a row each, takes the same form
//! (`draft_pack_3072`).
//!
//! The per-sublayer factors `f_s` (read), `c_s` (write) and `r_s` (keep) do not depend on the
//! token: the header holds them (`model::arch::mistral5::wide`'s, made of the checkpoint's logits
//! where it is read) and [`Coef`] lays them out once at load, so the card and the host share their
//! bits. With `bf16` (the header sets no `residual.fp32`: bf16 streams)
//! the fused kernel's rounding points are kept: the read factor (at load), each update, each stored
//! stream value, the mix before the norm and the norm's output are rounded to bf16 (ties to even)
//! and held in f32; without it nothing is rounded. The norm squares in f32, sums the
//! squares in f64 and narrows the mean to f32, as the host reference does (`qdot::sum_sq_f64`).

use bloomery_gpu::{FaultSink, FaultSite, GpuError, launch_u32};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::float::{add_rn_f32, div_rn_f32, mul_rn_f32, sqrt_rn_f32};
use cuda_device::{DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, thread};
use cuda_host::cuda_module;
use std::sync::Arc;

use crate::dsum::Pair;

/// Threads of a wide block: one block a token, each thread a stride of the row.
pub const WIDE_THREADS: usize = 256;
const WIDE_THREADS_U32: u32 = WIDE_THREADS as u32;
// The entry's `launch_bounds`, contract block and shared arrays are literals.
const _: () = assert!(WIDE_THREADS == 256);

/// Lanes of a block of the lane forms: one block a token, three values a lane.
pub const WIDE_LANES: usize = 1024;
const WIDE_LANES_U32: u32 = WIDE_LANES as u32;
/// The one width the lane forms run: Nano's rows of 3072 values, over one stream or three.
const LANE_DIM: usize = 3072;
/// The most tokens a boundary takes through a lane form: a step's row and a draft window's. A prompt
/// pass's rows keep the entry of 256 threads, whose blocks share an SM.
pub const LANE_ROWS: usize = 8;
// The entries' `launch_bounds`, contract blocks, lane strides and shared arrays are literals.
const _: () = assert!(WIDE_LANES == 1024 && LANE_DIM == 3 * WIDE_LANES);
/// Every verify's rows run a lane form.
const _: () = assert!(LANE_ROWS >= crate::body::VERIFY_ROWS);

/// The most streams a launch takes: the factors of one sublayer are this many values at most.
pub const MAX_STREAMS: usize = 4;

/// `flags` bits of the entry.
mod flag {
    /// Write the update into the streams before the reads.
    pub const WRITE: u32 = 1;
    /// Add the second update to the first.
    pub const EXTRA: u32 = 2;
    /// Make the second read.
    pub const READ_B: u32 = 4;
    /// The bf16 rounding points.
    pub const BF16: u32 = 8;
    /// Start every stream from the update rows (the embedding), no write.
    pub const INIT: u32 = 16;
}

/// `x` rounded to the nearest bf16 (ties to even), held in f32. A NaN stays a NaN.
#[inline(always)]
pub fn round_bf16(x: f32) -> f32 {
    let b = x.to_bits();
    if x.is_nan() {
        return x;
    }
    let r = b.wrapping_add(0x7fff + ((b >> 16) & 1)) & 0xffff_0000;
    f32::from_bits(r)
}

/// The norm's scale from a row's sum of squares: `1 / sqrt(mean + eps)`, the mean narrowed to f32,
/// each step correctly rounded (the host's `1.0 / (mean + eps).sqrt()`).
#[inline(always)]
pub fn norm_scale(sum_sq: f64, n: u32, eps: f32) -> f32 {
    let mean = (sum_sq / f64::from(n)) as f32;
    div_rn_f32(1.0, sqrt_rn_f32(add_rn_f32(mean, eps)))
}

/// `x`, rounded to bf16 under `bf16`.
#[inline(always)]
fn rnd(x: f32, bf16: bool) -> f32 {
    if bf16 { round_bf16(x) } else { x }
}

/// The three values lane `i` owns of the 3072-value row at `p`.
///
/// # Safety
/// `p .. p + 3072` is readable and no other lane writes the values `i + 1024·v` while this reads.
#[inline(always)]
unsafe fn lane3(p: *const f32, i: usize) -> [f32; 3] {
    // SAFETY: i < 1024, so i + 2048 < 3072 (the caller's contract).
    unsafe { [*p.add(i), *p.add(i + 1024), *p.add(i + 2048)] }
}

/// Stores `v` where [`lane3`] reads lane `i`'s values.
///
/// # Safety
/// `p .. p + 3072` is writable and lane `i` alone reaches the values `i + 1024·v`.
#[inline(always)]
unsafe fn put3(p: *mut f32, i: usize, v: [f32; 3]) {
    // SAFETY: i < 1024, so i + 2048 < 3072 (the caller's contract).
    unsafe {
        *p.add(i) = v[0];
        *p.add(i + 1024) = v[1];
        *p.add(i + 2048) = v[2];
    }
}

/// The factors of `S` streams at `p`, 0 past them.
///
/// # Safety
/// `p .. p + S` is readable; `S` is 1 or 3.
#[inline(always)]
unsafe fn factors<const S: usize>(p: *const f32) -> [f32; 3] {
    // SAFETY: the caller's contract.
    unsafe {
        if S == 3 {
            [*p, *p.add(1), *p.add(2)]
        } else {
            [*p, 0.0, 0.0]
        }
    }
}

/// One stream's three values after the write: `fma(u, c, x·r)`, rounded under `bf16`.
#[inline(always)]
fn write3(u: [f32; 3], x: [f32; 3], c: f32, r: f32, bf16: bool) -> [f32; 3] {
    [
        rnd(u[0].mul_add(c, mul_rn_f32(x[0], r)), bf16),
        rnd(u[1].mul_add(c, mul_rn_f32(x[1], r)), bf16),
        rnd(u[2].mul_add(c, mul_rn_f32(x[2], r)), bf16),
    ]
}

/// The read's mix of one value over `S` streams: the FMA chain in stream order from 0.
#[inline(always)]
fn mix1<const S: usize>(f: [f32; 3], x0: f32, x1: f32, x2: f32, bf16: bool) -> f32 {
    let mut v = f[0].mul_add(x0, 0.0);
    if S == 3 {
        v = f[2].mul_add(x2, f[1].mul_add(x1, v));
    }
    rnd(v, bf16)
}

/// [`mix1`] of a lane's three values.
#[inline(always)]
fn mix3<const S: usize>(
    f: [f32; 3],
    x0: [f32; 3],
    x1: [f32; 3],
    x2: [f32; 3],
    bf16: bool,
) -> [f32; 3] {
    [
        mix1::<S>(f, x0[0], x1[0], x2[0], bf16),
        mix1::<S>(f, x0[1], x1[1], x2[1], bf16),
        mix1::<S>(f, x0[2], x1[2], x2[2], bf16),
    ]
}

/// A lane's three squares, summed.
#[inline(always)]
fn squares3(v: [f32; 3]) -> Pair {
    Pair::of3([
        mul_rn_f32(v[0], v[0]),
        mul_rn_f32(v[1], v[1]),
        mul_rn_f32(v[2], v[2]),
    ])
}

/// A lane's three normed values: `(v·k)·g`, rounded under `bf16`.
#[inline(always)]
fn norm3(v: [f32; 3], k: f32, g: [f32; 3], bf16: bool) -> [f32; 3] {
    [
        rnd(mul_rn_f32(mul_rn_f32(v[0], k), g[0]), bf16),
        rnd(mul_rn_f32(mul_rn_f32(v[1], k), g[1]), bf16),
        rnd(mul_rn_f32(mul_rn_f32(v[2], k), g[2]), bf16),
    ]
}

/// Where a lane form's block reads and writes: the launch's buffers.
#[derive(Clone, Copy)]
struct LaneBufs {
    upd: *const f32,
    extra: *const f32,
    coef: *const f32,
    norm_a: *const f32,
    norm_b: *const f32,
    streams: *mut f32,
    out_a: *mut f32,
    out_b: *mut f32,
}

/// The norm scales of two rows of [`LANE_DIM`] values, `a` and `b` lane `tid`'s three of each: the
/// sums of squares as [`Pair`]s, joined in f64 by one lane. A sum that is not finite raises
/// [`FaultSite::HcMix`], the second's only with `read_b`.
///
/// # Safety
/// Every lane of a block of 1024 calls it; `shared` is the block's own arrays of 64, 64 and 2 values,
/// which nothing else uses across the call.
#[inline(always)]
unsafe fn scales2(
    (a, b): ([f32; 3], [f32; 3]),
    read_b: bool,
    (tid, eps): (usize, f32),
    shared: (*mut f32, *mut f32, *mut f32),
    fault: FaultSink,
) -> (f32, f32) {
    let sa = squares3(a).warp_sum();
    let sb = squares3(b).warp_sum();
    let (pa, pb, ps) = shared;
    let (warp, lane) = (tid / 32, tid % 32);
    if lane == 0 {
        // SAFETY: warp < 32, two values a warp in 64 slots; its lane 0 alone writes them before
        // the barrier that publishes them.
        unsafe {
            *pa.add(2 * warp) = sa.hi;
            *pa.add(2 * warp + 1) = sa.lo;
            *pb.add(2 * warp) = sb.hi;
            *pb.add(2 * warp + 1) = sb.lo;
        }
    }
    thread::sync_threads();
    if warp == 0 {
        // SAFETY: lane < 32; every warp's pair was written before the barrier above.
        let (a, b) = unsafe {
            (
                Pair {
                    hi: *pa.add(2 * lane),
                    lo: *pa.add(2 * lane + 1),
                },
                Pair {
                    hi: *pb.add(2 * lane),
                    lo: *pb.add(2 * lane + 1),
                },
            )
        };
        let (a, b) = (a.warp_sum(), b.warp_sum());
        if lane == 0 {
            let (ta, tb) = (a.wide(), b.wide());
            if !ta.is_finite() || (read_b && !tb.is_finite()) {
                fault.raise(FaultSite::HcMix);
            }
            // SAFETY: two slots, thread 0 alone writes them before the barrier below.
            unsafe {
                *ps = norm_scale(ta, 3072, eps);
                *ps.add(1) = norm_scale(tb, 3072, eps);
            }
        }
    }
    thread::sync_threads();
    // SAFETY: thread 0 wrote both slots before the barrier above.
    unsafe { (*ps, *ps.add(1)) }
}

/// Token `blockIdx.x` of a lane form over `S` streams of [`LANE_DIM`] values: the values of
/// `wide_write_read`, each lane the three at `tid + 1024·v`. Its sums of squares are [`Pair`]s,
/// joined in f64 by one lane, so a normed row is the other entry's bit for bit unless the mean
/// stands on a rounding boundary of f32 ([`crate::dsum`]). `at` holds the places of the write's
/// factors and the two reads'.
///
/// # Safety
///
/// A launch of blocks of 1024 threads under the entry's contract at `S` streams (1 or 3), `b` its
/// buffers, `shared` the block's own arrays of 64, 64 and 2 values.
#[inline(always)]
unsafe fn lane_block<const S: usize>(
    b: LaneBufs,
    (flags, m, eps): (u32, u32, f32),
    at: [u32; 3],
    shared: (*mut f32, *mut f32, *mut f32),
    fault: FaultSink,
) {
    let t = thread::blockIdx_x() as usize;
    // Block-uniform: no barrier below is skipped by part of a block.
    if t >= m as usize {
        return;
    }
    let tid = thread::threadIdx_x() as usize;
    let write = flags & flag::WRITE != 0;
    let has_extra = flags & flag::EXTRA != 0;
    let read_b = flags & flag::READ_B != 0;
    let bf16 = flags & flag::BF16 != 0;
    let row = t * LANE_DIM;
    // SAFETY: t < m, so each row's 3072 values (and the token's S·3072 of the streams) lie in
    // their buffers by the launch contract, the factors' S and 2·S values too. Lane `tid` (< 1024)
    // alone reaches the values tid + 1024·v of this token's rows.
    let (xs, u, e, wc, wr, fa, fb, ga, gb) = unsafe {
        let w = b.coef.add(at[0] as usize);
        (
            b.streams.add(row * S),
            lane3(b.upd.add(row), tid),
            if has_extra {
                lane3(b.extra.add(row), tid)
            } else {
                [0.0; 3]
            },
            factors::<S>(w),
            factors::<S>(w.add(S)),
            factors::<S>(b.coef.add(at[1] as usize)),
            factors::<S>(b.coef.add(at[2] as usize)),
            lane3(b.norm_a, tid),
            lane3(b.norm_b, tid),
        )
    };
    let (x0, x1, x2) = if write {
        // SAFETY: as above; the streams are 3072 values apart.
        let (x0, x1, x2) = unsafe {
            (
                lane3(xs, tid),
                if S == 3 {
                    lane3(xs.add(3072), tid)
                } else {
                    [0.0; 3]
                },
                if S == 3 {
                    lane3(xs.add(6144), tid)
                } else {
                    [0.0; 3]
                },
            )
        };
        let one = |v: f32, w: f32| {
            let v = rnd(v, bf16);
            if has_extra { v + rnd(w, bf16) } else { v }
        };
        let u = [one(u[0], e[0]), one(u[1], e[1]), one(u[2], e[2])];
        (
            write3(u, x0, wc[0], wr[0], bf16),
            write3(u, x1, wc[1], wr[1], bf16),
            write3(u, x2, wc[2], wr[2], bf16),
        )
    } else {
        // The embedding's start: every stream is the token's row as it stands.
        (u, u, u)
    };
    // SAFETY: as the loads above; no lane reads another's values.
    unsafe {
        put3(xs, tid, x0);
        if S == 3 {
            put3(xs.add(3072), tid, x1);
            put3(xs.add(6144), tid, x2);
        }
    }
    let ma = mix3::<S>(fa, x0, x1, x2, bf16);
    let mb = if read_b {
        mix3::<S>(fb, x0, x1, x2, bf16)
    } else {
        [0.0; 3]
    };
    // SAFETY: the caller's shared arrays, which nothing else of the block uses.
    let (ka, kb) = unsafe { scales2((ma, mb), read_b, (tid, eps), shared, fault) };
    // SAFETY: t < m, so the token's 3072 values lie in each output by the launch contract; lane
    // `tid` alone writes its three.
    unsafe {
        put3(b.out_a.add(row), tid, norm3(ma, ka, ga, bf16));
        if read_b {
            put3(b.out_b.add(row), tid, norm3(mb, kb, gb, bf16));
        }
    }
}

#[cuda_module]
mod wide_kernels {
    use super::*;

    /// One sublayer boundary for token `blockIdx.x` of `m`: under [`flag::INIT`] every stream
    /// starts from the token's row of `upd`; under [`flag::WRITE`] each stream `s` becomes
    /// `fma(u, coef[w_at + s], x_s · coef[w_at + n_s + s])`, `u` the token's update (plus its
    /// `extra` row under [`flag::EXTRA`]); then the read with the factors at `a_at` and the norm
    /// weight `norm_a` into `out_a`, and under [`flag::READ_B`] the one at `b_at` with `norm_b`
    /// into `out_b`. Streams are token-major, `[m][n_s][dim]`, updated in place; the reads are
    /// `[m][dim]`. A read whose sum of squares is not finite raises [`FaultSite::HcMix`].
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
            n_s >= 1,
            n_s <= 4,
            streams.len() >= m * n_s * dim,
            upd.len() >= m * dim,
            extra.len() >= m * dim,
            coef.len() >= w_at + 2 * n_s,
            coef.len() >= a_at + n_s,
            coef.len() >= b_at + n_s,
            norm_a.len() >= dim,
            norm_b.len() >= dim,
            out_a.len() >= m * dim,
            out_b.len() >= m * dim
        )
    )]
    pub fn wide_write_read(
        upd: &[f32],
        extra: &[f32],
        coef: &[f32],
        norm_a: &[f32],
        norm_b: &[f32],
        flags: u32,
        n_s: u32,
        dim: u32,
        m: u32,
        eps: f32,
        w_at: u32,
        a_at: u32,
        b_at: u32,
        mut streams: DisjointSlice<f32>,
        mut out_a: DisjointSlice<f32>,
        mut out_b: DisjointSlice<f32>,
        fault: FaultSink,
    ) {
        static mut SA: SharedArray<f64, 256> = SharedArray::UNINIT;
        static mut SB: SharedArray<f64, 256> = SharedArray::UNINIT;
        static mut SCALE: SharedArray<f32, 2> = SharedArray::UNINIT;
        let t = thread::blockIdx_x() as usize;
        // Block-uniform: no barrier below is skipped by part of a block.
        if t >= m as usize {
            return;
        }
        let tid = thread::threadIdx_x() as usize;
        let (ns, d) = (n_s as usize, dim as usize);
        let write = flags & flag::WRITE != 0;
        let has_extra = flags & flag::EXTRA != 0;
        let read_b = flags & flag::READ_B != 0;
        let bf16 = flags & flag::BF16 != 0;
        let init = flags & flag::INIT != 0;
        let (w_at, a_at, b_at) = (w_at as usize, a_at as usize, b_at as usize);
        let base = t * ns * d;
        let row = t * d;
        let (mut sa, mut sb) = (0.0f64, 0.0f64);
        let mut i = tid;
        while i < d {
            let u = if write {
                let u = rnd(upd[row + i], bf16);
                if has_extra {
                    u + rnd(extra[row + i], bf16)
                } else {
                    u
                }
            } else {
                0.0
            };
            let (mut ma, mut mb) = (0.0f32, 0.0f32);
            let mut s = 0usize;
            while s < ns {
                // SAFETY: base + s·d + i < (t + 1)·n_s·d <= m·n_s·dim <= streams.len() by the
                // launch contract (t < m, s < n_s, i < d); this thread is the only one that
                // reads or writes index i of token t's rows.
                let p = unsafe { streams.get_unchecked_mut(base + s * d + i) };
                let mut x = *p;
                if init {
                    x = upd[row + i];
                    *p = x;
                } else if write {
                    let keep = mul_rn_f32(x, coef[w_at + ns + s]);
                    x = rnd(u.mul_add(coef[w_at + s], keep), bf16);
                    *p = x;
                }
                ma = coef[a_at + s].mul_add(x, ma);
                if read_b {
                    mb = coef[b_at + s].mul_add(x, mb);
                }
                s += 1;
            }
            let ma = rnd(ma, bf16);
            // SAFETY: row + i < m·dim <= out_a.len() by the launch contract; this thread owns i.
            unsafe { *out_a.get_unchecked_mut(row + i) = ma };
            sa += f64::from(mul_rn_f32(ma, ma));
            if read_b {
                let mb = rnd(mb, bf16);
                // SAFETY: as out_a's, for out_b.
                unsafe { *out_b.get_unchecked_mut(row + i) = mb };
                sb += f64::from(mul_rn_f32(mb, mb));
            }
            i += WIDE_THREADS;
        }
        // SAFETY: SA, SB and SCALE are this block's own shared arrays; the raw form reaches each
        // `static mut` without a reference.
        let (pa, pb, ps) = unsafe {
            (
                SharedArray::as_raw_mut_ptr(&raw mut SA),
                SharedArray::as_raw_mut_ptr(&raw mut SB),
                SharedArray::as_raw_mut_ptr(&raw mut SCALE),
            )
        };
        // SAFETY: tid < 256, the arrays' length; each thread writes its own slot before the
        // barrier that publishes it.
        unsafe {
            *pa.add(tid) = sa;
            *pb.add(tid) = sb;
        }
        thread::sync_threads();
        if tid == 0 {
            let (mut ta, mut tb) = (0.0f64, 0.0f64);
            let mut j = 0usize;
            while j < WIDE_THREADS {
                // SAFETY: j < 256; every slot was written before the barrier above.
                unsafe {
                    ta += *pa.add(j);
                    tb += *pb.add(j);
                }
                j += 1;
            }
            if !ta.is_finite() || (read_b && !tb.is_finite()) {
                fault.raise(FaultSite::HcMix);
            }
            // SAFETY: two slots, thread 0 alone writes them before the barrier below.
            unsafe {
                *ps = norm_scale(ta, dim, eps);
                *ps.add(1) = norm_scale(tb, dim, eps);
            }
        }
        thread::sync_threads();
        // SAFETY: thread 0 wrote both slots before the barrier above.
        let (ka, kb) = unsafe { (*ps, *ps.add(1)) };
        let mut i = tid;
        while i < d {
            // SAFETY: row + i < m·dim, the same index this thread wrote in the pass above.
            let pa = unsafe { out_a.get_unchecked_mut(row + i) };
            *pa = rnd(mul_rn_f32(mul_rn_f32(*pa, ka), norm_a[i]), bf16);
            if read_b {
                // SAFETY: as out_a's, for out_b.
                let pb = unsafe { out_b.get_unchecked_mut(row + i) };
                *pb = rnd(mul_rn_f32(mul_rn_f32(*pb, kb), norm_b[i]), bf16);
            }
            i += WIDE_THREADS;
        }
    }

    /// [`wide_write_read`] at three streams of 3072 values, a lane a third of a stride ([`lane_block`]).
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
            streams.len() >= m * 9216,
            upd.len() >= m * 3072,
            extra.len() >= m * 3072,
            coef.len() >= w_at + 6,
            coef.len() >= a_at + 3,
            coef.len() >= b_at + 3,
            norm_a.len() >= 3072,
            norm_b.len() >= 3072,
            out_a.len() >= m * 3072,
            out_b.len() >= m * 3072
        )
    )]
    pub fn wide_write_read_3x3072(
        upd: &[f32],
        extra: &[f32],
        coef: &[f32],
        norm_a: &[f32],
        norm_b: &[f32],
        flags: u32,
        m: u32,
        eps: f32,
        w_at: u32,
        a_at: u32,
        b_at: u32,
        mut streams: DisjointSlice<f32>,
        mut out_a: DisjointSlice<f32>,
        mut out_b: DisjointSlice<f32>,
        fault: FaultSink,
    ) {
        static mut SA: SharedArray<f32, 64> = SharedArray::UNINIT;
        static mut SB: SharedArray<f32, 64> = SharedArray::UNINIT;
        static mut SCALE: SharedArray<f32, 2> = SharedArray::UNINIT;
        let bufs = LaneBufs {
            upd: upd.as_ptr(),
            extra: extra.as_ptr(),
            coef: coef.as_ptr(),
            norm_a: norm_a.as_ptr(),
            norm_b: norm_b.as_ptr(),
            streams: streams.as_mut_ptr(),
            out_a: out_a.as_mut_ptr(),
            out_b: out_b.as_mut_ptr(),
        };
        // SAFETY: the launch contract's lengths and block, forwarded; SA, SB and SCALE are this block's
        // own shared arrays, and the raw form reaches each `static mut` without a reference.
        unsafe {
            let shared = (
                SharedArray::as_raw_mut_ptr(&raw mut SA),
                SharedArray::as_raw_mut_ptr(&raw mut SB),
                SharedArray::as_raw_mut_ptr(&raw mut SCALE),
            );
            lane_block::<3>(bufs, (flags, m, eps), [w_at, a_at, b_at], shared, fault);
        }
    }

    /// [`wide_write_read`] at one stream of 3072 values, a lane a third of a stride ([`lane_block`]).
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
            streams.len() >= m * 3072,
            upd.len() >= m * 3072,
            extra.len() >= m * 3072,
            coef.len() >= w_at + 2,
            coef.len() >= a_at + 1,
            coef.len() >= b_at + 1,
            norm_a.len() >= 3072,
            norm_b.len() >= 3072,
            out_a.len() >= m * 3072,
            out_b.len() >= m * 3072
        )
    )]
    pub fn wide_write_read_1x3072(
        upd: &[f32],
        extra: &[f32],
        coef: &[f32],
        norm_a: &[f32],
        norm_b: &[f32],
        flags: u32,
        m: u32,
        eps: f32,
        w_at: u32,
        a_at: u32,
        b_at: u32,
        mut streams: DisjointSlice<f32>,
        mut out_a: DisjointSlice<f32>,
        mut out_b: DisjointSlice<f32>,
        fault: FaultSink,
    ) {
        static mut SA: SharedArray<f32, 64> = SharedArray::UNINIT;
        static mut SB: SharedArray<f32, 64> = SharedArray::UNINIT;
        static mut SCALE: SharedArray<f32, 2> = SharedArray::UNINIT;
        let bufs = LaneBufs {
            upd: upd.as_ptr(),
            extra: extra.as_ptr(),
            coef: coef.as_ptr(),
            norm_a: norm_a.as_ptr(),
            norm_b: norm_b.as_ptr(),
            streams: streams.as_mut_ptr(),
            out_a: out_a.as_mut_ptr(),
            out_b: out_b.as_mut_ptr(),
        };
        // SAFETY: the launch contract's lengths and block, forwarded; SA, SB and SCALE are this block's
        // own shared arrays, and the raw form reaches each `static mut` without a reference.
        unsafe {
            let shared = (
                SharedArray::as_raw_mut_ptr(&raw mut SA),
                SharedArray::as_raw_mut_ptr(&raw mut SB),
                SharedArray::as_raw_mut_ptr(&raw mut SCALE),
            );
            lane_block::<1>(bufs, (flags, m, eps), [w_at, a_at, b_at], shared, fault);
        }
    }

    /// The draft's input pack at 3072 values: row `blockIdx.x` of `out` is the embedding row `e`
    /// normed with the gain `enorm`, then the hidden row `h` with `hnorm`, each `(x·k)·g` with
    /// `k = 1 / sqrt(mean(x²) + eps)` over its own row. A lane takes three values of each row, every
    /// load issued before the first use. A row whose sum of squares is not finite raises
    /// [`FaultSite::HcMix`].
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
            e.len() >= m * 3072,
            h.len() >= m * 3072,
            enorm.len() >= 3072,
            hnorm.len() >= 3072,
            out.len() >= m * 6144
        )
    )]
    pub fn draft_pack_3072(
        e: &[f32],
        h: &[f32],
        enorm: &[f32],
        hnorm: &[f32],
        m: u32,
        eps: f32,
        mut out: DisjointSlice<f32>,
        fault: FaultSink,
    ) {
        static mut SA: SharedArray<f32, 64> = SharedArray::UNINIT;
        static mut SB: SharedArray<f32, 64> = SharedArray::UNINIT;
        static mut SCALE: SharedArray<f32, 2> = SharedArray::UNINIT;
        let t = thread::blockIdx_x() as usize;
        // Block-uniform: no barrier below is skipped by part of a block.
        if t >= m as usize {
            return;
        }
        let tid = thread::threadIdx_x() as usize;
        // SAFETY: t < m, so the row's 3072 values lie in each input by the launch contract, which only
        // reads them; tid < 1024.
        let (ve, vh, ge, gh) = unsafe {
            (
                lane3(e.as_ptr().add(t * 3072), tid),
                lane3(h.as_ptr().add(t * 3072), tid),
                lane3(enorm.as_ptr(), tid),
                lane3(hnorm.as_ptr(), tid),
            )
        };
        // SAFETY: SA, SB and SCALE are this block's own shared arrays, reached without a reference to a
        // `static mut`; every lane of the block calls.
        let (ke, kh) = unsafe {
            let shared = (
                SharedArray::as_raw_mut_ptr(&raw mut SA),
                SharedArray::as_raw_mut_ptr(&raw mut SB),
                SharedArray::as_raw_mut_ptr(&raw mut SCALE),
            );
            scales2((ve, vh), true, (tid, eps), shared, fault)
        };
        // SAFETY: the row's 6144 values lie in `out` by the launch contract; lane `tid` alone writes its
        // three of each half.
        unsafe {
            let row = out.as_mut_ptr().add(t * 6144);
            put3(row, tid, norm3(ve, ke, ge, false));
            put3(row.add(3072), tid, norm3(vh, kh, gh, false));
        }
    }
}

/// The residual's shape and arithmetic (`params.json` `dim`, `wide_residual.num_residuals`,
/// `norm_eps`, and whether the streams are bf16).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WideSpec {
    pub dim: usize,
    pub streams: usize,
    pub eps: f32,
    /// The bf16 rounding points; f32 streams have none.
    pub bf16: bool,
}

impl WideSpec {
    /// Values in one token's streams.
    #[must_use]
    pub fn row_len(&self) -> usize {
        self.dim * self.streams
    }

    /// A width the entry runs: `dim` above 0 and `streams` in `1..=MAX_STREAMS`.
    pub fn check(&self, what: &'static str) -> Result<(), GpuError> {
        if self.dim == 0 || !(1..=MAX_STREAMS).contains(&self.streams) {
            return Err(GpuError::shape(
                what,
                format!(
                    "a wide residual of {} streams of {} values: streams 1..={MAX_STREAMS}, dim above 0",
                    self.streams, self.dim
                ),
            ));
        }
        Ok(())
    }
}

/// A sublayer's factors as the card reads them, laid out once at load.
pub struct Coef;

impl Coef {
    /// A reader's factors `read[streams]`, rounded to bf16 under `spec.bf16` (the fused kernel
    /// casts the factor to the stream's type).
    pub fn reader(spec: &WideSpec, read: &[f32]) -> Result<Vec<f32>, GpuError> {
        expect(spec, "read factors", read)?;
        Ok(read.iter().map(|&f| rnd(f, spec.bf16)).collect())
    }

    /// A writer's factors: `write[streams]`, then `keep[streams]`.
    pub fn writer(spec: &WideSpec, write: &[f32], keep: &[f32]) -> Result<Vec<f32>, GpuError> {
        expect(spec, "write factors", write)?;
        expect(spec, "keep factors", keep)?;
        Ok([write, keep].concat())
    }
}

/// `factors` holds one finite value a stream.
fn expect(spec: &WideSpec, what: &'static str, factors: &[f32]) -> Result<(), GpuError> {
    if factors.len() != spec.streams || factors.iter().any(|l| !l.is_finite()) {
        return Err(GpuError::shape(
            "mistral5::Coef",
            format!(
                "{what}: {} values, want {} finite ones (one a stream)",
                factors.len(),
                spec.streams
            ),
        ));
    }
    Ok(())
}

/// What a boundary writes before its reads.
#[derive(Clone, Copy)]
pub enum Write<'a> {
    /// The first boundary: every stream starts from the token's embedding row.
    Init(&'a DeviceBuffer<f32>),
    /// A sublayer's output (and a second one, the shared expert's) through the writer whose
    /// factors start at `at` in the coefficient buffer.
    Update {
        upd: &'a DeviceBuffer<f32>,
        extra: Option<&'a DeviceBuffer<f32>>,
        at: usize,
    },
}

/// A read: its factors' place in the coefficient buffer and its norm weight.
#[derive(Clone, Copy)]
pub struct Read<'a> {
    pub at: usize,
    pub norm: &'a DeviceBuffer<f32>,
}

/// What the draft's input pack reads ([`WideKernels::enqueue_pack`]): `m` embedding rows and hidden rows
/// of [`LANE_DIM`] values and each one's gain.
pub struct Pack<'a> {
    pub e: &'a DeviceBuffer<f32>,
    pub h: &'a DeviceBuffer<f32>,
    pub enorm: &'a DeviceBuffer<f32>,
    pub hnorm: &'a DeviceBuffer<f32>,
    pub m: usize,
    pub eps: f32,
}

/// Whether `m` rows of `dim` values take the lane forms.
#[must_use]
pub fn in_lanes(dim: usize, m: usize) -> bool {
    dim == LANE_DIM && m <= LANE_ROWS
}

/// The loaded wide module.
pub struct WideKernels {
    module: wide_kernels::LoadedModule,
}

impl WideKernels {
    /// Load this crate's wide entry into `ctx`. Load-time only.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<WideKernels, GpuError> {
        // SAFETY: this package owns the embedded device bundle produced for the module above;
        // the launcher checks its launch contract.
        let module = unsafe { bloomery_gpu::shared_module!(wide_kernels, ctx)? };
        Ok(WideKernels { module })
    }

    /// Enqueue the draft's input pack of `p` into `out`, `m` rows of twice [`LANE_DIM`] values: the
    /// common pack's arithmetic (`bloomery_gpu::mtp`) in lanes, for rows [`in_lanes`] takes. Its sums
    /// of squares are kept in pairs, so a scale may differ from the common pack's in the last place.
    /// Shapes outside the buffers are refused by name. One launch. Asynchronous, allocation-free,
    /// capturable.
    pub fn enqueue_pack(
        &self,
        stream: &CudaStream,
        p: &Pack<'_>,
        out: &mut DeviceBuffer<f32>,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "mistral5::WideKernels::enqueue_pack";
        let (m, d) = (p.m, LANE_DIM);
        if m == 0
            || p.e.len() < m * d
            || p.h.len() < m * d
            || p.enorm.len() < d
            || p.hnorm.len() < d
            || out.len() < m * 2 * d
        {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{m} rows (at least one) of {d}: embedding {}, hidden {}, gains {} and {}, out {}",
                    p.e.len(),
                    p.h.len(),
                    p.enorm.len(),
                    p.hnorm.len(),
                    out.len()
                ),
            ));
        }
        let grid = launch_u32(WHAT, "m", m)?;
        let prep =
            self.module
                .prepare_draft_pack_3072(LaunchConfig1D::new(grid, WIDE_LANES_U32, 0))?;
        self.module.draft_pack_3072(
            stream, &prep, p.e, p.h, p.enorm, p.hnorm, grid, p.eps, out, fault,
        )?;
        Ok(())
    }

    /// Enqueue one boundary over `m` tokens: `write` into `streams`, then the read `a` into
    /// `out_a` and, with `b`, the read `b` into `out_b` (the second read's rows; a boundary with
    /// one read leaves `out_b` alone). `coef` holds every factor the reads and the write name.
    /// Shapes outside the spec or the buffers are refused by name before the launch. One launch.
    /// Asynchronous, allocation-free, capturable.
    #[allow(
        clippy::too_many_arguments,
        reason = "the boundary's write, its two reads and their outputs (rust-quality R8)"
    )]
    pub fn enqueue(
        &self,
        stream: &CudaStream,
        spec: &WideSpec,
        (m, coef): (usize, &DeviceBuffer<f32>),
        write: Write<'_>,
        streams: &mut DeviceBuffer<f32>,
        (a, out_a): (Read<'_>, &mut DeviceBuffer<f32>),
        (b, out_b): (Option<Read<'_>>, &mut DeviceBuffer<f32>),
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "mistral5::WideKernels::enqueue";
        spec.check(WHAT)?;
        let (d, ns) = (spec.dim, spec.streams);
        let (upd, extra, w_at, mut flags) = match write {
            Write::Init(rows) => (rows, rows, 0, flag::INIT),
            Write::Update { upd, extra, at } => match extra {
                Some(e) => (upd, e, at, flag::WRITE | flag::EXTRA),
                None => (upd, upd, at, flag::WRITE),
            },
        };
        if spec.bf16 {
            flags |= flag::BF16;
        }
        let b_at = match b {
            Some(r) => {
                flags |= flag::READ_B;
                r.at
            }
            None => a.at,
        };
        let norm_b = b.map_or(a.norm, |r| r.norm);
        let short = m == 0
            || streams.len() < m * ns * d
            || upd.len() < m * d
            || extra.len() < m * d
            || coef.len() < w_at + 2 * ns
            || coef.len() < a.at + ns
            || coef.len() < b_at + ns
            || a.norm.len() < d
            || norm_b.len() < d
            || out_a.len() < m * d
            || out_b.len() < m * d;
        if short {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{m} tokens (at least one) of {ns} streams of {d}: streams {}, update {}, \
                     extra {}, factors {} (write at {w_at}, reads at {} and {b_at}), norms {} and \
                     {}, reads {} and {}",
                    streams.len(),
                    upd.len(),
                    extra.len(),
                    coef.len(),
                    a.at,
                    a.norm.len(),
                    norm_b.len(),
                    out_a.len(),
                    out_b.len()
                ),
            ));
        }
        let grid = launch_u32(WHAT, "m", m)?;
        let lanes = in_lanes(d, m);
        if lanes && ns == 3 {
            let prep = self
                .module
                .prepare_wide_write_read_3x3072(LaunchConfig1D::new(grid, WIDE_LANES_U32, 0))?;
            self.module.wide_write_read_3x3072(
                stream,
                &prep,
                upd,
                extra,
                coef,
                a.norm,
                norm_b,
                flags,
                grid,
                spec.eps,
                launch_u32(WHAT, "w_at", w_at)?,
                launch_u32(WHAT, "a_at", a.at)?,
                launch_u32(WHAT, "b_at", b_at)?,
                streams,
                out_a,
                out_b,
                fault,
            )?;
            return Ok(());
        }
        if lanes && ns == 1 {
            let prep = self
                .module
                .prepare_wide_write_read_1x3072(LaunchConfig1D::new(grid, WIDE_LANES_U32, 0))?;
            self.module.wide_write_read_1x3072(
                stream,
                &prep,
                upd,
                extra,
                coef,
                a.norm,
                norm_b,
                flags,
                grid,
                spec.eps,
                launch_u32(WHAT, "w_at", w_at)?,
                launch_u32(WHAT, "a_at", a.at)?,
                launch_u32(WHAT, "b_at", b_at)?,
                streams,
                out_a,
                out_b,
                fault,
            )?;
            return Ok(());
        }
        let prep =
            self.module
                .prepare_wide_write_read(LaunchConfig1D::new(grid, WIDE_THREADS_U32, 0))?;
        self.module.wide_write_read(
            stream,
            &prep,
            upd,
            extra,
            coef,
            a.norm,
            norm_b,
            flags,
            launch_u32(WHAT, "streams", ns)?,
            launch_u32(WHAT, "dim", d)?,
            grid,
            spec.eps,
            launch_u32(WHAT, "w_at", w_at)?,
            launch_u32(WHAT, "a_at", a.at)?,
            launch_u32(WHAT, "b_at", b_at)?,
            streams,
            out_a,
            out_b,
            fault,
        )?;
        Ok(())
    }
}
