//! The gated-residual mix of [`crate::hc_gated`] at one to eight columns on
//! the BF16 tensor cores: the narrow arm a step and a verify run where a
//! site's down and up are Q8_0 and its rank is 256 ([`HcNarrowKernels::serves`]).
//!
//! Three launches a mix, as the f32 arm's, and the same rule:
//! - `hc_narrow_norm_4` — `hc_gated_norm_4`, also writing the normed streams
//!   as BF16 pairs;
//! - `hc_narrow_down_4` — sixteen down rows over one stream a block, eight
//!   warps splitting its values ([`crate::q8f32::w8a16_held`]), each sum
//!   beside the other streams' of its row and column; at an inject site
//!   sixteen more blocks take the F32 inject rows as `hc_gated_down_4x256`'s
//!   do;
//! - `hc_narrow_up_mix_4` — a block first adds the streams' sums in order and
//!   holds `silu(·/4)` of them, the bottleneck, as BF16 pairs; then a warp
//!   takes the four up rows of four hidden values, whose sixteen gates stay in
//!   its accumulators: each lane mixes two streams of two columns and adds its
//!   peer's two, into the f32 rows and into their BF16 pairs, which the block's
//!   dense sites read (`site::narrow_on`).
//!
//! From two columns on ([`mix_form`]) the norm and the up are other entries of the same values: `hc_narrow_norm_ahead_4`
//! lets the down and the up start under it, and `hc_narrow_up_mix_ahead_4`'s block asks for its bottleneck's sums in one
//! trip, four more warps beside the four that mix.
//!
//! Numeric contract: a down row and an up row are the tensor core's sums of
//! products rounded to BF16, so an output is within rounding of the f32
//! arm's; a column's values are a function of that column alone, so they are
//! the same bits at every column count, and reruns are bit-identical. The
//! mix adds streams 0 and 2, streams 1 and 3, then the two sums. The same
//! values raise [`SITE`] as in the f32 arm.

use crate::cores::{next_may_start, still_written, wait_for_last};
use crate::fault::FaultSink;
use crate::hc_gated::ahead::norm_held;
use crate::hc_gated::{
    Before, DOWN_INJ_BLOCKS, HcMatrix, INV, MixArgs, RANK_256, SITE, STREAMS, SiteWeights, Slots,
    check_mix, down_inject, from_row, gate_value, inject_weights, mix_step, norm_stream, refused,
    store_mix, takes_ahead,
};
use crate::linear::silu;
use crate::q8f32::{Held, w8a16_held, w8a16_hold};
use crate::tensor::check_alignment;
use crate::{GpuError, launch_u32};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::convert::cvt_bf16x2_f32;
use cuda_device::float::add_rn_f32;
use cuda_device::vector::{F32x4, U32x4, as_vectors};
use cuda_device::{
    DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, thread, warp,
};
use cuda_host::cuda_module;
use runtime::hc_gated::card::{NORM_THREADS, NORM_WARPS};
use runtime::hc_gated::{Geometry, MixForm, mix_form};
use std::sync::Arc;

/// Rows a down block takes: a tensor-core tile's.
const DOWN_ROWS: usize = 16;
/// Threads of a down block: eight warps split the row's values.
const DOWN_THREADS: u32 = 256;
/// Cells of a down block's tile, sixteen rows of eight columns, a warp.
const TILE: usize = 128;
/// Threads of an up block, and the hidden values it mixes, four a warp.
const UP_THREADS: u32 = 128;
const UP_HIDDEN: usize = 16;
/// Threads of an up block that reads its bottleneck's sums in one trip: the four warps that mix, and as many that only
/// take their share of it; and its passes over the widest.
const UP_AHEAD_THREADS: u32 = 256;
const UP_AHEAD_PASSES: usize = LOW_WORDS / UP_AHEAD_THREADS as usize;

/// Words of an up block's bottleneck: eight columns of 256 values in BF16.
const LOW_WORDS: usize = 8 * RANK_256 / 2;

/// Two values as one word of BF16 pairs held as f32 bits, `a` in the low
/// half: `elem::to_bf16_pairs`' word.
#[inline(always)]
fn pair(a: f32, b: f32) -> f32 {
    f32::from_bits(cvt_bf16x2_f32(a, b))
}

/// The normed streams as f32 values and as BF16 pairs. A store of value `i`
/// exchanges it with value `i ^ 1`, the neighbouring lane's, so every lane of
/// a warp stores together: a stream of a multiple of 256 values.
struct WithPairs<'a, 'x, 'p> {
    xn: &'a mut DisjointSlice<'x, f32>,
    xb: &'a mut DisjointSlice<'p, f32>,
}

impl Slots for WithPairs<'_, '_, '_> {
    #[inline(always)]
    unsafe fn load(&mut self, i: usize) -> f32 {
        // SAFETY: this thread's own live value (this fn's contract).
        unsafe { self.xn.load(i) }
    }

    #[inline(always)]
    unsafe fn store(&mut self, i: usize, v: f32) -> f32 {
        let peer = warp::shuffle_xor_f32(v, 1);
        // SAFETY: this thread's own live value, and the word of the pair whose
        // even value it is (this fn's contract).
        unsafe {
            if i.is_multiple_of(2) {
                *self.xb.get_unchecked_mut(i / 2) = pair(v, peer);
            }
            self.xn.store(i, v)
        }
    }
}

// ---------------------------------------------------------------- kernels

#[cuda_module]
mod hc_narrow_kernels {
    use super::*;

    /// `hc_gated_norm_4` with the normed streams' BF16 pairs in `xb` too.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            m <= 8,
            combine + init <= 1,
            y.len() >= (combine + init) * m * hidden,
            wgt.len() >= combine * m * 4,
            gamma.len() >= 4 * hidden,
            res.len() >= m * 4 * hidden,
            xn.len() >= m * 4 * hidden,
            2 * xb.len() >= m * 4 * hidden
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    pub fn hc_narrow_norm_4(
        y: &[f32],
        wgt: &[f32],
        gamma: &[f32],
        hidden: u32,
        eps: f32,
        m: u32,
        combine: u32,
        init: u32,
        fault: FaultSink,
        mut res: DisjointSlice<f32>,
        mut xn: DisjointSlice<f32>,
        mut xb: DisjointSlice<f32>,
    ) {
        static mut WS: SharedArray<f32, NORM_WARPS> = SharedArray::UNINIT;
        let b = thread::blockIdx_x() as usize;
        let (s, c) = (b % STREAMS, b / STREAMS);
        if c >= m as usize {
            return; // block-uniform
        }
        // SAFETY: this block's own shared allocation, reached without a
        // reference; `norm_stream`'s `block_sum` is its only user.
        let ws = unsafe { SharedArray::as_raw_mut_ptr(&raw mut WS) };
        let tid = thread::threadIdx_x() as usize;
        let mut out = WithPairs {
            xn: &mut xn,
            xb: &mut xb,
        };
        // SAFETY: the launch contract above holds, c < m, s < 4 and tid <
        // 256 (the contract's block), every thread of the block is here,
        // `ws` is this block's NORM_WARPS f32, and the launcher checked
        // `hidden` a multiple of 256, so a chunk's 32 lanes store together.
        unsafe {
            norm_stream(
                y,
                wgt,
                gamma,
                (hidden, eps),
                (combine, init),
                fault,
                (&mut res, &mut out),
                (s, c, tid),
                ws,
            );
        }
    }

    /// [`hc_narrow_norm_4`]'s values, for streams of at most 4,096 values: the gains asked for ahead of the wait
    /// ([`norm_held`]), and the launches behind it let to start at once.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            m <= 8,
            hidden <= 4096,
            combine + init <= 1,
            y.len() >= (combine + init) * m * hidden,
            wgt.len() >= combine * m * 4,
            gamma.len() >= 4 * hidden,
            res.len() >= m * 4 * hidden,
            xn.len() >= m * 4 * hidden,
            2 * xb.len() >= m * 4 * hidden
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    pub fn hc_narrow_norm_ahead_4(
        y: &[f32],
        wgt: &[f32],
        gamma: &[f32],
        hidden: u32,
        eps: f32,
        m: u32,
        combine: u32,
        init: u32,
        fault: FaultSink,
        mut res: DisjointSlice<f32>,
        mut xn: DisjointSlice<f32>,
        mut xb: DisjointSlice<f32>,
    ) {
        static mut WS: SharedArray<f32, NORM_WARPS> = SharedArray::UNINIT;
        next_may_start();
        still_written(y);
        still_written(wgt);
        let b = thread::blockIdx_x() as usize;
        let (s, c) = (b % STREAMS, b / STREAMS);
        if c >= m as usize {
            return; // block-uniform
        }
        // SAFETY: this block's own shared allocation, reached without a
        // reference; `norm_held`'s `block_sum` is its only user.
        let ws = unsafe { SharedArray::as_raw_mut_ptr(&raw mut WS) };
        let tid = thread::threadIdx_x() as usize;
        let mut out = WithPairs {
            xn: &mut xn,
            xb: &mut xb,
        };
        // SAFETY: the launch contract above holds, c < m, s < 4 and tid <
        // 256 (the contract's block), every thread of the block is here,
        // `ws` is this block's NORM_WARPS f32, and the launcher checked
        // `hidden` a multiple of 256, so a chunk's 32 lanes store together.
        unsafe {
            norm_held(
                (y, wgt, gamma),
                (hidden, eps),
                (combine, init),
                fault,
                (&mut res, &mut out),
                (s, c, tid),
                ws,
            );
        }
    }

    /// The down's rows on the tensor cores and the inject's partials (module
    /// doc): block `b < streams · rank / 16` takes rows `16r ..`, `r = b mod
    /// (rank / 16)`, over stream `s = b / (rank / 16)` of the pairs `xb`, each
    /// sum into `sums`, `[m][rank][streams]`; past them, with `inject` 1,
    /// `hc_gated`'s inject blocks into `ipart`.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            m >= 1,
            m <= 8,
            qs.len() >= rank * hidden,
            8 * d.len() >= rank * hidden,
            inj.len() >= inject * 16 * hidden,
            xn.len() >= m * 4 * hidden,
            2 * xb.len() >= m * 4 * hidden,
            sums.len() >= m * rank * 4,
            ipart.len() >= inject * m * 16
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    pub fn hc_narrow_down_4(
        qs: &[u32],
        d: &[u16],
        inj: &[f32],
        xn: &[f32],
        xb: &[f32],
        rank: u32,
        hidden: u32,
        m: u32,
        inject: u32,
        fault: FaultSink,
        mut sums: DisjointSlice<f32>,
        mut ipart: DisjointSlice<f32>,
    ) {
        static mut PART: SharedArray<f32, { 8 * TILE }> = SharedArray::UNINIT;
        // SAFETY: this block's own shared allocation, without a reference.
        let part = unsafe { SharedArray::as_raw_mut_ptr(&raw mut PART) };
        let (rank, hid) = (rank as usize, hidden as usize);
        next_may_start();
        still_written(xn);
        still_written(xb);
        let b = thread::blockIdx_x() as usize;
        let tiles = rank / DOWN_ROWS;
        let down = STREAMS * tiles;
        if b >= down {
            wait_for_last();
            if inject == 1 && b - down < DOWN_INJ_BLOCKS {
                // SAFETY: the launch contract holds with inject 1, `hidden` is
                // a multiple of 256 (the launcher's check), every thread of
                // the block is here and PART holds the 64 slots it asks.
                unsafe { down_inject(inj, xn, (hid, m, b - down), fault, &mut ipart, part) };
            }
            return; // block-uniform
        }
        // SAFETY: u32 and f32 have one size and alignment, every bit pattern a u32.
        let xw = unsafe { core::slice::from_raw_parts(xb.as_ptr().cast::<u32>(), xb.len()) };
        let (Some(qv), Some(xv)) = (as_vectors::<U32x4>(qs), as_vectors::<U32x4>(xw)) else {
            wait_for_last();
            fault.raise(SITE);
            return;
        };
        let m = m as usize;
        let n_blk = STREAMS * hid / 32;
        // Stream s's 128-value steps of the row.
        let (row0, s, per) = (b % tiles * DOWN_ROWS, b / tiles, hid / 128);
        let tid = thread::threadIdx_x() as usize;
        let (w, lane) = (tid / 32, tid % 32);
        let (g, t) = (lane >> 2, lane & 3);
        let rows = (row0 + g, row0 + g + 8);
        let col = if g < m { g } else { 0 };
        let steps = (s * per + w, (s + 1) * per, 8);
        // SAFETY: the rows lie below `rank`, a multiple of 16, the column below
        // m, n_blk, a multiple of 4, is the row's blocks and stream s < 4 ends
        // within its 4·per steps, two a warp at a stream of 2,048; every lane is here.
        let acc = unsafe {
            let held = w8a16_hold::<2>((qv, d), rows, (n_blk, t), steps);
            wait_for_last();
            w8a16_held::<2>(&held, xv, col, (n_blk, t), steps)
        };
        // SAFETY: warp w's lane owns four slots of its own TILE.
        unsafe {
            let at = part.add(w * TILE + lane * 4);
            *at = acc[0];
            *at.add(1) = acc[1];
            *at.add(2) = acc[2];
            *at.add(3) = acc[3];
        }
        thread::sync_threads();
        if tid >= TILE {
            return; // warp-uniform
        }
        let (fg, ft, i) = ((tid >> 4) & 7, (tid >> 2) & 3, tid & 3);
        let (r, c) = (row0 + fg + 8 * (i >> 1), 2 * ft + (i & 1));
        let mut v = 0.0f32;
        for k in 0..8 {
            thread::__unroll_config::<0>();
            // SAFETY: slot tid of tile k, written before the barrier.
            v += unsafe { *part.add(k * TILE + tid) };
        }
        if c < m {
            // SAFETY: c < m, r < rank and s < STREAMS: a slot of `sums` this
            // thread alone writes.
            unsafe { *sums.get_unchecked_mut((c * rank + r) * STREAMS + s) = v };
        }
    }

    /// The up's four rows a hidden value against the bottleneck, `silu(·/4)`
    /// of the down's stream sums `sums`, mixed in the warp's accumulators
    /// (module doc) into `mixed` and its pairs `pairs`; block 0 also the
    /// combine's weights from `ipart`.
    #[kernel]
    #[allow(
        clippy::needless_range_loop,
        reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
    )]
    #[launch_bounds(128)]
    #[launch_contract(
        domain = 1,
        block = (128, 1, 1),
        requires = (
            m >= 1,
            m <= 8,
            qs.len() >= rank * hidden,
            8 * d.len() >= rank * hidden,
            rank <= 256,
            sums.len() >= m * rank * 4,
            ipart.len() >= inject * m * 16,
            xn.len() >= m * 4 * hidden,
            wgt.len() >= inject * m * 4,
            mixed.len() >= m * hidden,
            2 * pairs.len() >= m * hidden
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    pub fn hc_narrow_up_mix_4(
        qs: &[u32],
        d: &[u16],
        sums: &[f32],
        ipart: &[f32],
        xn: &[f32],
        rank: u32,
        hidden: u32,
        m: u32,
        inject: u32,
        fault: FaultSink,
        mut wgt: DisjointSlice<f32>,
        mut mixed: DisjointSlice<f32>,
        mut pairs: DisjointSlice<f32>,
    ) {
        static mut LOW: SharedArray<f32, LOW_WORDS, 16> = SharedArray::UNINIT;
        // SAFETY: this block's own shared allocation, without a reference.
        let low = unsafe { SharedArray::as_raw_mut_ptr(&raw mut LOW) };
        next_may_start();
        still_written(sums);
        still_written(ipart);
        still_written(xn);
        let b = thread::blockIdx_x() as usize;
        let tid = thread::threadIdx_x() as usize;
        let cols = m;
        let (Some(qv), Some(sv)) = (as_vectors::<U32x4>(qs), as_vectors::<F32x4>(sums)) else {
            wait_for_last();
            fault.raise(SITE);
            return;
        };
        let (hid, m, r) = (hidden as usize, m as usize, rank as usize);
        let lane = tid % 32;
        let (g, t) = (lane >> 2, lane & 3);
        // Group g holds hidden value q's streams sa and sa + 2.
        let (q, sa) = (g & 3, g >> 2);
        let h = b * UP_HIDDEN + 4 * (tid / 32) + q;
        if b * UP_HIDDEN >= hid {
            return; // block-uniform
        }
        let rows = (sa * hid + h, (sa + 2) * hid + h);
        let steps = (0, r / 128, 1);
        // SAFETY: the rows lie below 4·hidden, rank / 32 blocks a row; every lane is here.
        let held = unsafe { w8a16_hold::<2>((qv, d), rows, (r / 32, t), steps) };
        // The loads above are of weights; everything below is a value the grids before this one write.
        wait_for_last();
        if b == 0 && inject == 1 {
            // SAFETY: the launch contract holds with inject 1; block 0 alone
            // writes wgt, thread tid its own slot.
            unsafe { inject_weights(ipart, cols, tid, fault, &mut wgt) };
        }
        // The bottleneck's pairs, two of its values a thread and pass.
        let mut i = tid;
        while i < m * r / 2 {
            let mut l = [0.0f32; 2];
            for j in 0..2 {
                thread::__unroll_config::<0>();
                // SAFETY: 2i + j < m·rank, and sums holds four values for each.
                let [s0, s1, s2, s3] = unsafe { sv.get_unchecked(2 * i + j) }.0;
                let v = s0 + s1 + s2 + s3;
                l[j] = if v.is_finite() {
                    silu(v * INV)
                } else {
                    f32::NAN
                };
                if b == 0 && !l[j].is_finite() {
                    fault.raise(SITE);
                }
            }
            // SAFETY: i < m·rank / 2 <= LOW_WORDS (m <= 8, rank <= 256), this
            // thread's own slot.
            unsafe { *low.add(i) = pair(l[0], l[1]) };
            i += UP_THREADS as usize;
        }
        thread::sync_threads();
        // SAFETY: LOW's words before m·rank / 2 are written and published by the
        // barrier, 16-byte aligned, any bits a u32, and no thread writes them again.
        let xv = unsafe { core::slice::from_raw_parts(low.cast::<U32x4>(), m * r / 8) };
        let col = if g < m { g } else { 0 };
        // The lane's normed values, asked for before the walk so that the warp
        // waits once: columns 2t and 2t + 1 of streams sa and sa + 2.
        let mut xs = [[0.0f32; 2]; 2];
        for j in 0..2 {
            thread::__unroll_config::<0>();
            let c = if 2 * t + j < m { 2 * t + j } else { 0 };
            for k in 0..2 {
                thread::__unroll_config::<0>();
                // SAFETY: column c < m, stream sa + 2k < 4, h < hidden.
                xs[j][k] = unsafe { *xn.get_unchecked((c * STREAMS + sa + 2 * k) * hid + h) };
            }
        }
        // SAFETY: `hidden` is a multiple of 16, so the block's hidden values
        // are live and the rows below 4·hidden; the column lies below m and
        // rank / 32 blocks a row is a multiple of 4; every lane is here.
        let acc = unsafe { w8a16_held::<2>(&held, xv, col, (r / 32, t), steps) };
        for j in 0..2 {
            thread::__unroll_config::<0>();
            let c = 2 * t + j;
            let live = c < m;
            let mut p = 0.0f32;
            if live {
                for k in 0..2 {
                    thread::__unroll_config::<0>();
                    p = mix_step(p, xs[j][k], gate_value(acc[2 * k + j]), k);
                }
            }
            // The other two streams' sum is lane ^ 16's; the sum of the two is
            // one value on both lanes. Hidden value h ^ 1 is lane ^ 4's.
            let sum = add_rn_f32(p, warp::shuffle_xor_f32(p, 16));
            let peer = warp::shuffle_xor_f32(sum, 4);
            if live {
                let at = c * hid + h;
                if sa == 0 {
                    // SAFETY: at < m·hidden <= mixed.len(), this lane's alone.
                    unsafe { store_mix(sum, at, fault, &mut mixed) };
                } else if q.is_multiple_of(2) {
                    // SAFETY: at / 2 < m·hidden / 2 <= pairs.len(); this lane
                    // owns the pair of its even value.
                    unsafe { *pairs.get_unchecked_mut(at / 2) = pair(sum * INV, peer * INV) };
                }
            }
        }
    }

    /// [`hc_narrow_up_mix_4`]'s values, its waits for memory one: the down's sums of the whole bottleneck and the lane's
    /// normed values are asked for together, before the first of them is used, and four more warps a block share the
    /// bottleneck's work and leave. From `w8a16_held` on it is that entry's text, written out in both: whether one inlined body
    /// keeps each entry's registers and spill, only a device build's scan shows.
    #[kernel]
    #[allow(
        clippy::needless_range_loop,
        reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
    )]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            m >= 1,
            m <= 8,
            qs.len() >= rank * hidden,
            8 * d.len() >= rank * hidden,
            rank <= 256,
            sums.len() >= m * rank * 4,
            ipart.len() >= inject * m * 16,
            xn.len() >= m * 4 * hidden,
            wgt.len() >= inject * m * 4,
            mixed.len() >= m * hidden,
            2 * pairs.len() >= m * hidden
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    pub fn hc_narrow_up_mix_ahead_4(
        qs: &[u32],
        d: &[u16],
        sums: &[f32],
        ipart: &[f32],
        xn: &[f32],
        rank: u32,
        hidden: u32,
        m: u32,
        inject: u32,
        fault: FaultSink,
        mut wgt: DisjointSlice<f32>,
        mut mixed: DisjointSlice<f32>,
        mut pairs: DisjointSlice<f32>,
    ) {
        static mut LOW: SharedArray<f32, LOW_WORDS, 16> = SharedArray::UNINIT;
        // SAFETY: this block's own shared allocation, without a reference.
        let low = unsafe { SharedArray::as_raw_mut_ptr(&raw mut LOW) };
        next_may_start();
        still_written(sums);
        still_written(ipart);
        still_written(xn);
        let b = thread::blockIdx_x() as usize;
        let tid = thread::threadIdx_x() as usize;
        let cols = m;
        let (Some(qv), Some(sv)) = (as_vectors::<U32x4>(qs), as_vectors::<F32x4>(sums)) else {
            wait_for_last();
            fault.raise(SITE);
            return;
        };
        let (hid, m, r) = (hidden as usize, m as usize, rank as usize);
        let lane = tid % 32;
        let (g, t) = (lane >> 2, lane & 3);
        // Group g holds hidden value q's streams sa and sa + 2.
        let (q, sa) = (g & 3, g >> 2);
        let h = b * UP_HIDDEN + 4 * (tid / 32) + q;
        if b * UP_HIDDEN >= hid {
            return; // block-uniform
        }
        let rows = (sa * hid + h, (sa + 2) * hid + h);
        let steps = (0, r / 128, 1);
        let mixes = tid < UP_THREADS as usize; // warp-uniform
        let held = if mixes {
            // SAFETY: the rows lie below 4·hidden, rank / 32 blocks a row; every lane is here.
            unsafe { w8a16_hold::<2>((qv, d), rows, (r / 32, t), steps) }
        } else {
            Held::none()
        };
        // The loads above are of weights; everything below is a value the grids before this one write.
        wait_for_last();
        // The sums of the thread's bottleneck values, two a pass, and its lane's normed values: columns 2t and 2t + 1 of
        // streams sa and sa + 2.
        let words = m * r / 2;
        let mut part = [[[0.0f32; 4]; 2]; UP_AHEAD_PASSES];
        for p in 0..UP_AHEAD_PASSES {
            thread::__unroll_config::<0>();
            let i = tid + p * UP_AHEAD_THREADS as usize;
            if i < words {
                for j in 0..2 {
                    thread::__unroll_config::<0>();
                    // SAFETY: 2i + j < m·rank, and sums holds four values for each.
                    part[p][j] = unsafe { sv.get_unchecked(2 * i + j) }.0;
                }
            }
        }
        let mut xs = [[0.0f32; 2]; 2];
        if mixes {
            for j in 0..2 {
                thread::__unroll_config::<0>();
                let c = if 2 * t + j < m { 2 * t + j } else { 0 };
                for k in 0..2 {
                    thread::__unroll_config::<0>();
                    // SAFETY: column c < m, stream sa + 2k < 4, h < hidden.
                    xs[j][k] = unsafe { *xn.get_unchecked((c * STREAMS + sa + 2 * k) * hid + h) };
                }
            }
        }
        if b == 0 && inject == 1 {
            // SAFETY: the launch contract holds with inject 1; block 0 alone
            // writes wgt, thread tid its own slot.
            unsafe { inject_weights(ipart, cols, tid, fault, &mut wgt) };
        }
        for p in 0..UP_AHEAD_PASSES {
            thread::__unroll_config::<0>();
            let i = tid + p * UP_AHEAD_THREADS as usize;
            if i < words {
                let mut l = [0.0f32; 2];
                for j in 0..2 {
                    thread::__unroll_config::<0>();
                    let [s0, s1, s2, s3] = part[p][j];
                    let v = s0 + s1 + s2 + s3;
                    l[j] = if v.is_finite() {
                        silu(v * INV)
                    } else {
                        f32::NAN
                    };
                    if b == 0 && !l[j].is_finite() {
                        fault.raise(SITE);
                    }
                }
                // SAFETY: i < m·rank / 2 <= LOW_WORDS (m <= 8, rank <= 256), this thread's own slot.
                unsafe { *low.add(i) = pair(l[0], l[1]) };
            }
        }
        thread::sync_threads();
        if !mixes {
            return; // warp-uniform
        }
        // SAFETY: LOW's words before m·rank / 2 are written and published by the
        // barrier, 16-byte aligned, any bits a u32, and no thread writes them again.
        let xv = unsafe { core::slice::from_raw_parts(low.cast::<U32x4>(), m * r / 8) };
        let col = if g < m { g } else { 0 };
        // SAFETY: `hidden` is a multiple of 16, so the block's hidden values
        // are live and the rows below 4·hidden; the column lies below m and
        // rank / 32 blocks a row is a multiple of 4; every lane is here.
        let acc = unsafe { w8a16_held::<2>(&held, xv, col, (r / 32, t), steps) };
        for j in 0..2 {
            thread::__unroll_config::<0>();
            let c = 2 * t + j;
            let live = c < m;
            let mut p = 0.0f32;
            if live {
                for k in 0..2 {
                    thread::__unroll_config::<0>();
                    p = mix_step(p, xs[j][k], gate_value(acc[2 * k + j]), k);
                }
            }
            // The other two streams' sum is lane ^ 16's; the sum of the two is
            // one value on both lanes. Hidden value h ^ 1 is lane ^ 4's.
            let sum = add_rn_f32(p, warp::shuffle_xor_f32(p, 16));
            let peer = warp::shuffle_xor_f32(sum, 4);
            if live {
                let at = c * hid + h;
                if sa == 0 {
                    // SAFETY: at < m·hidden <= mixed.len(), this lane's alone.
                    unsafe { store_mix(sum, at, fault, &mut mixed) };
                } else if q.is_multiple_of(2) {
                    // SAFETY: at / 2 < m·hidden / 2 <= pairs.len(); this lane
                    // owns the pair of its even value.
                    unsafe { *pairs.get_unchecked_mut(at / 2) = pair(sum * INV, peer * INV) };
                }
            }
        }
    }
}

/// The BF16 pairs a narrow mix writes beside the f32 scratch: the normed
/// streams' `[m][streams][hidden]`; and the f32 sums of its down,
/// `[m][rank][streams]`.
pub struct HcPairs {
    xb: DeviceBuffer<f32>,
    sums: DeviceBuffer<f32>,
}

impl HcPairs {
    /// Allocate for `cols` columns of `geo`. Load-time only.
    pub fn new(stream: &CudaStream, geo: Geometry, cols: usize) -> Result<HcPairs, GpuError> {
        Ok(HcPairs {
            xb: DeviceBuffer::zeroed(stream, cols * geo.wide() / 2)?,
            sums: DeviceBuffer::zeroed(stream, cols * geo.r() * STREAMS)?,
        })
    }

    /// Device bytes.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.xb.num_bytes() + self.sums.num_bytes()
    }
}

/// The loaded module. Owns no stream: each enqueue takes the engine stream.
pub struct HcNarrowKernels {
    module: hc_narrow_kernels::LoadedModule,
    /// [`takes_ahead`] of the device.
    takes_ahead: bool,
}

impl HcNarrowKernels {
    /// Load this file's device bundle into `ctx`. Load-time only.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<HcNarrowKernels, GpuError> {
        // SAFETY: this package owns the embedded device bundle produced for
        // the module above; the launchers check its launch contracts.
        let module = unsafe { crate::shared_module!(hc_narrow_kernels, ctx)? };
        Ok(HcNarrowKernels {
            module,
            takes_ahead: takes_ahead(ctx)?,
        })
    }

    /// Whether these launches run a site whose down is `down` and up `up`:
    /// both Q8_0 planes, a bottleneck of [`RANK_256`] values and streams of
    /// 1,024 to 2,048 values, a multiple of 256: a down warp holds one or two
    /// steps of a stream, never none and never three. Another site is `HcGatedKernels::enqueue_mix`'s.
    #[must_use]
    pub fn serves(geo: Geometry, down: HcMatrix<'_>, up: HcMatrix<'_>) -> bool {
        matches!((down, up), (HcMatrix::Q8_0 { .. }, HcMatrix::Q8_0 { .. }))
            && geo.s() == STREAMS
            && geo.r() == RANK_256
            && geo.d().is_multiple_of(256)
            && (1024..=2048).contains(&geo.d())
    }

    /// Enqueue one site's mix over `m` columns, as
    /// `HcGatedKernels::enqueue_mix` (its arguments, its order, its scratch's
    /// combine weights), also leaving `mixed`'s BF16 pairs in `pairs`. A site
    /// [`HcNarrowKernels::serves`] does not name is refused. Asynchronous,
    /// allocation-free, capturable.
    pub fn enqueue_mix(
        &self,
        stream: &CudaStream,
        a: MixArgs<'_>,
        p: &mut HcPairs,
        pairs: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let form = mix_form(self.takes_ahead, a.m);
        self.enqueue_mix_in(stream, form, a, p, pairs)
    }

    /// [`HcNarrowKernels::enqueue_mix`] in the form `form`, the same bits in
    /// either. [`MixForm::Held`], a BF16 site's, is refused by name.
    pub fn enqueue_mix_in(
        &self,
        stream: &CudaStream,
        form: MixForm,
        a: MixArgs<'_>,
        p: &mut HcPairs,
        pairs: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "hc_narrow::enqueue_mix";
        let ahead = match form {
            MixForm::Behind => false,
            MixForm::Ahead => true,
            MixForm::Held => {
                return Err(GpuError::shape(
                    what,
                    "the form whose down and up hold their rows runs BF16 sites",
                ));
            }
        };
        let geo = a.scratch.geometry();
        let m = geo.cols(a.m).map_err(|e| refused(what, e))?;
        let SiteWeights {
            gamma,
            down,
            up,
            inject,
        } = a.w;
        let (HcMatrix::Q8_0 { qs: dq, d: dd }, HcMatrix::Q8_0 { qs: uq, d: ud }, true) =
            (down, up, HcNarrowKernels::serves(geo, down, up))
        else {
            return Err(GpuError::shape(
                what,
                format!(
                    "a site of rank {} over streams of {}: the narrow arm runs Q8_0 sites of rank \
                     {RANK_256} over streams of 1024 to 2048, a multiple of 256",
                    geo.r(),
                    geo.d()
                ),
            ));
        };
        let (y, combine, init) = match a.before {
            Before::Plain => (None, 0u32, 0u32),
            Before::Combine { y } => (Some(y), 1, 0),
            Before::CombineFrom { row, .. } => return Err(from_row(what, row)),
            Before::Init { y } => (Some(y), 0, 1),
        };
        check_mix(what, (geo, geo.sizes(m)), (a.res.len(), y, &*a.mixed), &a.w)?;
        let (wide, rank) = (geo.wide(), geo.r());
        for (name, got, need) in [
            ("the streams' pairs", p.xb.len(), m * wide / 2),
            ("the down's sums", p.sums.len(), m * rank * STREAMS),
            ("the mixed rows' pairs", pairs.len(), m * geo.d() / 2),
        ] {
            if got < need {
                return Err(GpuError::shape(what, format!("{name}: {got} < {need}")));
            }
        }
        for (name, qs) in [("down", dq), ("up", uq)] {
            check_alignment::<U32x4, _>(what, name, qs.buf())?;
        }
        let hidden = launch_u32(what, "hidden", geo.d())?;
        let (mu, r) = (launch_u32(what, "m", m)?, launch_u32(what, "rank", rank)?);
        let inj = u32::from(inject.is_some());
        let s = &mut *a.scratch;
        let grid = launch_u32(what, "norm grid", STREAMS * m)?;
        let cfg = LaunchConfig1D::new(grid, NORM_THREADS as u32, 0);
        // Without a combine or an init the norm reads neither `y` nor `wgt`,
        // and its contract asks nothing of their lengths: `γ` stands in.
        macro_rules! norm {
            ($prepare:ident, $enqueue:ident) => {{
                let prep = self.module.$prepare(cfg)?;
                self.module.$enqueue(
                    stream,
                    &prep,
                    y.unwrap_or(gamma),
                    &s.wgt,
                    gamma,
                    hidden,
                    a.eps,
                    mu,
                    combine,
                    init,
                    a.fault,
                    a.res,
                    &mut s.xn,
                    &mut p.xb,
                )?;
            }};
        }
        if ahead {
            norm!(prepare_hc_narrow_norm_ahead_4, hc_narrow_norm_ahead_4);
        } else {
            norm!(prepare_hc_narrow_norm_4, hc_narrow_norm_4);
        }
        let grid = STREAMS * rank / DOWN_ROWS + if inj == 1 { DOWN_INJ_BLOCKS } else { 0 };
        let prep = self.module.prepare_hc_narrow_down_4(LaunchConfig1D::new(
            launch_u32(what, "down grid", grid)?,
            DOWN_THREADS,
            0,
        ))?;
        self.module.hc_narrow_down_4(
            stream,
            &prep,
            dq.buf(),
            dd.buf(),
            // The down takes this slice for settled, so without an inject it gets one no launch writes.
            inject.map_or(gamma, |t| t.buf()),
            &s.xn,
            &p.xb,
            r,
            hidden,
            mu,
            inj,
            a.fault,
            &mut p.sums,
            &mut s.ipart,
        )?;
        let grid = launch_u32(what, "up grid", geo.d() / UP_HIDDEN)?;
        macro_rules! up {
            ($threads:expr, $prepare:ident, $enqueue:ident) => {{
                let prep = self
                    .module
                    .$prepare(LaunchConfig1D::new(grid, $threads, 0))?;
                self.module.$enqueue(
                    stream,
                    &prep,
                    uq.buf(),
                    ud.buf(),
                    &p.sums,
                    &s.ipart,
                    &s.xn,
                    r,
                    hidden,
                    mu,
                    inj,
                    a.fault,
                    &mut s.wgt,
                    a.mixed,
                    pairs,
                )?;
            }};
        }
        if ahead {
            up!(
                UP_AHEAD_THREADS,
                prepare_hc_narrow_up_mix_ahead_4,
                hc_narrow_up_mix_ahead_4
            );
        } else {
            up!(UP_THREADS, prepare_hc_narrow_up_mix_4, hc_narrow_up_mix_4);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Gpu;
    use crate::overlap::tests::{behind_a_slow_launch, bits, q8_0_noise};
    use std::cell::RefCell;

    /// The norm after an init, the down and both ups behind a slow launch whose values are what they read of the launches
    /// before them ([`behind_a_slow_launch`]), with the inject: each asks for its weights early and waits before it
    /// reads any of them, the inject's streams and partials too. Mutants: the down's wait moved behind [`w8a16_held`],
    /// its inject blocks' behind [`down_inject`], either up's behind the bottleneck's pass, and [`norm_held`]'s behind its
    /// read of the row; a down or an up without one of its `still_written`.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_each_launch_waits_for_the_launch_before_it() {
        let gpu = Gpu::new().expect("card");
        let stream = gpu.stream();
        let k = HcNarrowKernels::load(gpu.context()).expect("the kernels");
        let (rank, hidden, m) = (RANK_256, 1024usize, 8usize);
        let (q, d) = q8_0_noise(&gpu, STREAMS * hidden, rank);
        let sink = gpu.unlabelled_sink();
        let floats = |n: usize| DeviceBuffer::<f32>::zeroed(stream, n).expect("a buffer");
        let (r, h, mu) = (rank as u32, hidden as u32, m as u32);

        let sums = RefCell::new(floats(m * rank * STREAMS));
        let part = RefCell::new(floats(m * 16));
        let noise: Vec<f32> = (0..16 * hidden)
            .map(|i| ((i as u32).wrapping_mul(0x9e37_79b9) >> 20) as f32 * 1e-6 - 2e-3)
            .collect();
        let inj = DeviceBuffer::from_host(stream, &noise).expect("the inject's weight");
        behind_a_slow_launch(
            &gpu,
            "hc_narrow_down_4",
            &|s, x| {
                let grid = (STREAMS * rank / DOWN_ROWS + DOWN_INJ_BLOCKS) as u32;
                let cfg = LaunchConfig1D::new(grid, DOWN_THREADS, 0);
                let prep = k.module.prepare_hc_narrow_down_4(cfg)?;
                let (sums, part) = (&mut *sums.borrow_mut(), &mut *part.borrow_mut());
                let (qs, ds) = (q.buf(), d.buf());
                k.module.hc_narrow_down_4(
                    s, &prep, qs, ds, &inj, x, x, r, h, mu, 1, sink, sums, part,
                )?;
                Ok(())
            },
            &|| {
                let mut v = bits(stream, &sums.borrow());
                v.extend(bits(stream, &part.borrow()));
                v
            },
        );

        let (mixed, pairs) = (floats(m * hidden), floats(m * hidden / 2));
        let (mixed, pairs) = (RefCell::new(mixed), RefCell::new(pairs));
        let wgt = RefCell::new(floats(m * STREAMS));
        macro_rules! up_waits {
            ($threads:expr, $prepare:ident, $enqueue:ident) => {
                behind_a_slow_launch(
                    &gpu,
                    stringify!($enqueue),
                    &|s, x| {
                        let cfg = LaunchConfig1D::new((hidden / UP_HIDDEN) as u32, $threads, 0);
                        let prep = k.module.$prepare(cfg)?;
                        let (wgt, mixed) = (&mut *wgt.borrow_mut(), &mut *mixed.borrow_mut());
                        let pairs = &mut *pairs.borrow_mut();
                        let (qs, ds) = (q.buf(), d.buf());
                        k.module.$enqueue(
                            s, &prep, qs, ds, x, x, x, r, h, mu, 1, sink, wgt, mixed, pairs,
                        )?;
                        Ok(())
                    },
                    &|| {
                        let mut v = bits(stream, &mixed.borrow());
                        v.extend(bits(stream, &pairs.borrow()));
                        v.extend(bits(stream, &wgt.borrow()));
                        v
                    },
                );
            };
        }
        up_waits!(UP_THREADS, prepare_hc_narrow_up_mix_4, hc_narrow_up_mix_4);
        up_waits!(
            UP_AHEAD_THREADS,
            prepare_hc_narrow_up_mix_ahead_4,
            hc_narrow_up_mix_ahead_4
        );

        let n = m * STREAMS * hidden;
        let (res, xn) = (RefCell::new(floats(n)), RefCell::new(floats(n)));
        let xb = RefCell::new(floats(n / 2));
        behind_a_slow_launch(
            &gpu,
            "hc_narrow_norm_ahead_4",
            &|s, x| {
                let cfg = LaunchConfig1D::new((STREAMS * m) as u32, NORM_THREADS as u32, 0);
                let prep = k.module.prepare_hc_narrow_norm_ahead_4(cfg)?;
                let (res, xn) = (&mut *res.borrow_mut(), &mut *xn.borrow_mut());
                let xb = &mut *xb.borrow_mut();
                k.module.hc_narrow_norm_ahead_4(
                    s, &prep, x, x, &inj, h, 1e-6, mu, 0, 1, sink, res, xn, xb,
                )?;
                Ok(())
            },
            &|| {
                let mut v = bits(stream, &res.borrow());
                v.extend(bits(stream, &xn.borrow()));
                v.extend(bits(stream, &xb.borrow()));
                v
            },
        );
    }
}
