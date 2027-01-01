//! The narrow mix over BF16 matrices with every launch's weights on their way before the launch ahead of it has ended:
//! [`super::HcGatedKernels::enqueue_mix`]'s values bit for bit, in its three launches.
//!
//! - `hc_ahead_norm_4` asks for its gains, lets the down and the up start, and waits.
//! - `hc_ahead_down_bf16_4` asks L2 for its rows and for the up's ([`l2_prefetch`]: no register waits for them), waits, and
//!   a warp then walks four rows against one read of the streams.
//! - `hc_ahead_up_mix_bf16_4` holds its four rows, waits, and asks for the down's sums and the normed values of its column
//!   together.
//!
//! Order of arithmetic: a down row's lane adds `w·x` at values `32t + lane` in increasing `t`, one fused multiply-add each
//! from 0.0, and the warp's butterfly adds the lanes; an inject row is its eight chunks' sums in order; an up row is the
//! down's walk over the bottleneck. That is the f32 arm's order, so its bits.

use super::*;
use crate::cores::{next_may_start, still_written, wait_for_last};
use cuda_device::vector::as_vectors;

/// The widest stream these launches walk.
const WIDEST: usize = 2560;
/// A stream is a multiple of this: a trip of the down's walk takes sixteen steps of 32 values.
const TRIP: usize = 16 * 32;
/// Rows a down block takes of one stream.
const TILE_ROWS: usize = 8;
/// Threads of a down block: two warps of [`WARP_ROWS`] rows.
const TILE_THREADS: usize = 64;
const TILE_WARPS: usize = TILE_THREADS / 32;
const WARP_ROWS: usize = TILE_ROWS / TILE_WARPS;
/// Chunks of an inject row a warp takes, and the steps of one.
const WARP_CHUNKS: usize = DOWN_WARPS / TILE_WARPS;
const CHUNK_STEPS: usize = WIDEST / 32 / DOWN_WARPS;
/// Bytes of an L2 line.
const LINE: usize = 128;
/// Passes of an up block's threads over the bottleneck.
const UP_PASSES: usize = (MAX_COLS * RANK).div_ceil(UP_THREADS as usize);

/// [`norm_stream`] for a stream of one chunk a thread, its gains asked for ahead of the entry's wait, which this makes:
/// the same arithmetic in the same order.
///
/// # Safety
/// [`norm_stream`]'s, `hidden` is a multiple of [`NORM_THREADS`] and at most [`NORM_CHUNK`] of them, and the entry has
/// handed `y` and `wgt` to `still_written`.
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    reason = "device core with a kernel entry's flat arguments; a range `for` is the loop the unroller recognizes"
)]
pub(crate) unsafe fn norm_held<R: Slots, X: Slots>(
    (y, wgt, gamma): (&[f32], &[f32], &[f32]),
    (hidden, eps): (u32, f32),
    (combine, init): (u32, u32),
    fault: FaultSink,
    (res, xn): (&mut R, &mut X),
    (s, c, tid): (usize, usize, usize),
    ws: *mut f32,
) {
    let hid = hidden as usize;
    let mine = hid / NORM_THREADS;
    let mut gv = [0.0f32; NORM_CHUNK];
    for j in 0..NORM_CHUNK {
        thread::__unroll_config::<0>();
        if j < mine {
            // SAFETY: s·hidden + tid + 256·j < 4·hidden <= gamma.len().
            gv[j] = unsafe { *gamma.get_unchecked(s * hid + tid + j * NORM_THREADS) };
        }
    }
    wait_for_last();
    let base = (c * STREAMS + s) * hid;
    let w = if combine == 1 {
        // SAFETY: c·4 + s < m·4 <= wgt.len() when combine is 1.
        unsafe { *wgt.get_unchecked(c * STREAMS + s) }
    } else {
        0.0
    };
    let reads_y = combine == 1 || init == 1;
    let (mut xv, mut yv) = ([0.0f32; NORM_CHUNK], [0.0f32; NORM_CHUNK]);
    for j in 0..NORM_CHUNK {
        thread::__unroll_config::<0>();
        if j < mine {
            let i = tid + j * NORM_THREADS;
            // SAFETY: base + i < m·4·hidden values of res, this thread's own; c·hidden + i < m·hidden <= y.len() when
            // combine or init is 1.
            unsafe {
                xv[j] = res.load(base + i);
                if reads_y {
                    yv[j] = *y.get_unchecked(c * hid + i);
                }
            }
        }
    }
    let mut acc = 0.0f32;
    for j in 0..NORM_CHUNK {
        thread::__unroll_config::<0>();
        if j < mine {
            let x = if combine == 1 {
                f32::mul_add(w, yv[j], xv[j])
            } else if init == 1 {
                yv[j]
            } else {
                xv[j]
            };
            let x = if reads_y {
                // SAFETY: this thread's own value of res, as above.
                unsafe { res.store(base + tid + j * NORM_THREADS, x) }
            } else {
                x
            };
            xv[j] = x;
            acc = f32::mul_add(x, x, acc);
        }
    }
    // SAFETY: every thread of the block is here, and `ws` is as `block_sum` asks (# Safety).
    let sum = unsafe { block_sum(acc, tid, ws) };
    let mean = sum / hidden as f32 + eps;
    let r = if sum.is_finite() && mean.is_finite() {
        1.0 / mean.sqrt()
    } else {
        if tid == 0 {
            fault.raise(SITE);
        }
        f32::NAN
    };
    for j in 0..NORM_CHUNK {
        thread::__unroll_config::<0>();
        if j < mine {
            // SAFETY: base + i < m·4·hidden values of xn, this thread's own.
            unsafe { xn.store(base + tid + j * NORM_THREADS, (xv[j] * r) * gv[j]) };
        }
    }
}

/// Block `b` of `blocks` asks L2 for its share of the lines of `w`, each of its `threads` threads for the same number.
#[inline(always)]
fn ask_share(w: &[u32], (b, blocks): (usize, usize), (tid, threads): (usize, usize)) {
    let lines = (4 * w.len()).div_ceil(LINE);
    let each = lines.div_ceil(blocks * threads);
    let mut p = 0;
    while p < each {
        let line = (b * each + p) * threads + tid;
        if line < lines {
            l2_prefetch(w, line * LINE, 1, 0);
        }
        p += 1;
    }
}

/// The lane partials of the [`WARP_ROWS`] rows from `row` of a BF16 down's stream `s` against the `M` columns of `xn`: a
/// trip asks for `T` steps of the rows and of every column, then adds their products.
///
/// # Safety
/// `w` holds rows of `STREAMS·hid` values two a word past row `row + 3`, `xn` `M` columns of `STREAMS·hid`, `hid` is a
/// positive multiple of `32·T`, `s < STREAMS`, `lane < 32`.
#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
unsafe fn walk_rows<const M: usize, const T: usize>(
    w: &[u32],
    xn: &[f32],
    (hid, row, s, lane): (usize, usize, usize, usize),
) -> [[f32; MAX_COLS]; WARP_ROWS] {
    let mut f = [[0.0f32; MAX_COLS]; WARP_ROWS];
    let mut at = lane;
    while at < hid {
        let mut q = [[0u32; T]; WARP_ROWS];
        let mut x = [[0.0f32; T]; M];
        for r in 0..WARP_ROWS {
            thread::__unroll_config::<0>();
            for t in 0..T {
                thread::__unroll_config::<0>();
                let i = ((row + r) * STREAMS + s) * hid + at + 32 * t;
                // SAFETY: at + 32·t < hid: a value of row `row + r`'s stream s.
                q[r][t] = unsafe { *w.get_unchecked(i / 2) };
            }
        }
        for c in 0..M {
            thread::__unroll_config::<0>();
            for t in 0..T {
                thread::__unroll_config::<0>();
                // SAFETY: column c < M, stream s, value at + 32·t < hid.
                x[c][t] = unsafe { *xn.get_unchecked((c * STREAMS + s) * hid + at + 32 * t) };
            }
        }
        for t in 0..T {
            thread::__unroll_config::<0>();
            for r in 0..WARP_ROWS {
                thread::__unroll_config::<0>();
                // A stream starts on a word, so the lane names the half.
                let v = Bf16Words::widen(q[r][t], lane % 2 == 1);
                for c in 0..M {
                    thread::__unroll_config::<0>();
                    f[r][c] = f32::mul_add(v, x[c][t], f[r][c]);
                }
            }
        }
        at += 32 * T;
    }
    f
}

/// A warp's [`WARP_ROWS`] rows of a down block: [`walk_rows`], each row's sums, and lane 0's stores.
///
/// # Safety
/// [`walk_rows`]'s, `part` holds `M·rank·STREAMS` slots, `row + 3 < rank`, and this warp owns its rows' stream `s`.
#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
unsafe fn down_rows<const M: usize, const T: usize>(
    w: &[u32],
    xn: &[f32],
    (hid, rank, row, s): (usize, usize, usize, usize),
    fault: FaultSink,
    part: &mut DisjointSlice<f32>,
) {
    let lane = warp::lane_id() as usize;
    // SAFETY: this fn's contract.
    let f = unsafe { walk_rows::<M, T>(w, xn, (hid, row, s, lane)) };
    for r in 0..WARP_ROWS {
        thread::__unroll_config::<0>();
        let sums = gemv_lane_sums(f[r], M as u32);
        if lane == 0 {
            let mut finite = true;
            for c in 0..M {
                thread::__unroll_config::<0>();
                finite &= sums[c].is_finite();
            }
            if !finite {
                fault.raise(SITE);
            }
            // SAFETY: the slots (c·rank + row + r)·STREAMS + s, c < M, are this warp's.
            unsafe { store_cols(part, (row + r) * STREAMS + s, rank * STREAMS, M, sums) };
        }
    }
}

/// Inject block `ib` of the down ([`down_inject`]'s values): each of the block's `WARPS` warps `CHUNKS` of the row's eight
/// chunks, its weights held ahead of the entry's wait, which this makes, and two columns of the streams a trip.
///
/// # Safety
/// [`down_inject`]'s, for a block of `WARPS` warps, `WARPS · CHUNKS` the row's chunks, `hid` at most [`WIDEST`].
#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
pub(super) unsafe fn down_inject_held<const WARPS: usize, const CHUNKS: usize>(
    inj: &[f32],
    xn: &[f32],
    (hid, m, ib): (usize, usize, usize),
    fault: FaultSink,
    ipart: &mut DisjointSlice<f32>,
    ip: *mut f32,
) {
    let tid = thread::threadIdx_x() as usize;
    let (wp, lane) = (tid / 32, tid % 32);
    let (o, s) = (ib / STREAMS, ib % STREAMS);
    let chunk = hid / DOWN_WARPS;
    let steps = chunk / 32;
    let mut wv = [[0.0f32; CHUNK_STEPS]; CHUNKS];
    for k in 0..CHUNKS {
        thread::__unroll_config::<0>();
        for t in 0..CHUNK_STEPS {
            thread::__unroll_config::<0>();
            if t < steps {
                let at = s * hid + (wp + k * WARPS) * chunk + 32 * t + lane;
                // SAFETY: at < STREAMS·hid, a value of inject row o < 4.
                wv[k][t] = unsafe { *inj.get_unchecked(o * STREAMS * hid + at) };
            }
        }
    }
    wait_for_last();
    let mut c0 = 0;
    while c0 < m {
        let mut xv = [[[0.0f32; CHUNK_STEPS]; CHUNKS]; 2];
        for c in 0..2 {
            thread::__unroll_config::<0>();
            if c0 + c < m {
                for k in 0..CHUNKS {
                    thread::__unroll_config::<0>();
                    for t in 0..CHUNK_STEPS {
                        thread::__unroll_config::<0>();
                        if t < steps {
                            let at = s * hid + (wp + k * WARPS) * chunk + 32 * t + lane;
                            // SAFETY: column c0 + c < m of STREAMS·hid values.
                            xv[c][k][t] =
                                unsafe { *xn.get_unchecked((c0 + c) * STREAMS * hid + at) };
                        }
                    }
                }
            }
        }
        for c in 0..2 {
            thread::__unroll_config::<0>();
            if c0 + c < m {
                for k in 0..CHUNKS {
                    thread::__unroll_config::<0>();
                    let mut f = 0.0f32;
                    for t in 0..CHUNK_STEPS {
                        thread::__unroll_config::<0>();
                        if t < steps {
                            f = f32::mul_add(wv[k][t], xv[c][k][t], f);
                        }
                    }
                    let v = warp::reduce_sum_f32(f);
                    if lane == 0 {
                        // SAFETY: chunk wp + k·WARPS < DOWN_WARPS of column c0 + c < MAX_COLS.
                        unsafe { *ip.add((wp + k * WARPS) * MAX_COLS + c0 + c) = v };
                    }
                }
            }
        }
        c0 += 2;
    }
    thread::sync_threads();
    if tid < m {
        // SAFETY: slots tid, tid + 8, … written before the barrier.
        let mut v = unsafe { *ip.add(tid) };
        for w in 1..DOWN_WARPS {
            thread::__unroll_config::<0>();
            // SAFETY: w < DOWN_WARPS and tid < MAX_COLS.
            v += unsafe { *ip.add(w * MAX_COLS + tid) };
        }
        if !v.is_finite() {
            fault.raise(SITE);
        }
        // SAFETY: (tid·4 + o)·4 + s < m·16 <= ipart.len(), this block's (o, s) and this thread's column.
        unsafe { *ipart.get_unchecked_mut((tid * STREAMS + o) * STREAMS + s) = v };
    }
}

/// An up block over BF16 rows of `R` values ([`up_bf16`]'s values): warp `h mod 16` holds hidden value `h`'s four rows,
/// waits once, asks for the down's sums of its share of the bottleneck and the normed values of its lane's column
/// together, and after the block's barrier walks the rows column by column.
///
/// # Safety
/// The entry's launch contract with `rank` `R`; every thread of an [`UP_THREADS`] block calls it, and `lo_s` is
/// `MAX_COLS·RANK` f32 of the block's shared memory nothing else uses.
#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
unsafe fn up_ahead<const R: usize>(
    w: &[u32],
    (sums, ipart, xn): (&[f32], &[f32], &[f32]),
    (hidden, m, inject): (u32, u32, u32),
    fault: FaultSink,
    (lo, wgt, mixed): (
        &mut DisjointSlice<f32>,
        &mut DisjointSlice<f32>,
        &mut DisjointSlice<f32>,
    ),
    lo_s: *mut f32,
) {
    let (b, tid) = (
        thread::blockIdx_x() as usize,
        thread::threadIdx_x() as usize,
    );
    let (hid, cols) = (hidden as usize, m as usize);
    let (h, lane) = (b * UP_WARPS + tid / 32, tid % 32);
    if h >= hid {
        return; // block-uniform: hidden is a multiple of UP_WARPS
    }
    // SAFETY: h < hidden and lane < 32: four rows of R values inside the words.
    let v = unsafe { up_rows_bf16::<R>(w, (hid, h, lane)) };
    // The loads above are of weights; everything below is a value the launches before this one write.
    wait_for_last();
    let Some(sv) = as_vectors::<F32x4>(sums) else {
        fault.raise(SITE);
        return;
    };
    let mut part = [[0.0f32; 4]; UP_PASSES];
    for p in 0..UP_PASSES {
        thread::__unroll_config::<0>();
        let e = tid + p * UP_THREADS as usize;
        if e < cols * R {
            // SAFETY: sums holds four values for each of the m·R of the bottleneck.
            part[p] = unsafe { sv.get_unchecked(e).0 };
        }
    }
    let mut xs = [0.0f32; STREAMS];
    if lane < cols {
        for s in 0..STREAMS {
            thread::__unroll_config::<0>();
            // SAFETY: column lane < m, stream s, h < hidden.
            xs[s] = unsafe { *xn.get_unchecked((lane * STREAMS + s) * hid + h) };
        }
    }
    if b == 0 && inject == 1 {
        // SAFETY: the launch contract holds with inject 1; block 0 alone writes wgt, each thread its own slot.
        unsafe { inject_weights(ipart, m, tid, fault, wgt) };
    }
    for p in 0..UP_PASSES {
        thread::__unroll_config::<0>();
        let e = tid + p * UP_THREADS as usize;
        if e < cols * R {
            let [s0, s1, s2, s3] = part[p];
            let sum = ((s0 + s1) + s2) + s3;
            let l = if sum.is_finite() {
                silu(sum * INV)
            } else {
                f32::NAN
            };
            // SAFETY: e < m·R <= MAX_COLS·R, this thread's slot.
            unsafe { *lo_s.add(e) = l };
            if b == 0 {
                if !l.is_finite() {
                    fault.raise(SITE);
                }
                // SAFETY: e < m·R <= lo.len(); block 0 alone writes lo.
                unsafe { *lo.get_unchecked_mut(e) = l };
            }
        }
    }
    thread::sync_threads();
    let mut mine = [0.0f32; STREAMS];
    let mut c = 0;
    while c < cols {
        // SAFETY: c < m, whose m·R values lo_s holds since the barrier.
        let f = unsafe { up_col_bf16::<R>(&v, lo_s, (c, lane)) };
        keep_sums(&f, lane == c, &mut mine);
        c += 1;
    }
    if lane < cols {
        let mut acc = 0.0f32;
        for s in 0..STREAMS {
            thread::__unroll_config::<0>();
            acc = mix_step(acc, xs[s], gate_value(mine[s]), s);
        }
        // SAFETY: lane·hidden + h < m·hidden <= mixed.len(); this warp owns h.
        unsafe { store_mix(acc, lane * hid + h, fault, mixed) };
    }
}

// ---------------------------------------------------------------- kernels

#[cuda_module]
mod ahead_kernels {
    use super::*;

    /// `hc_gated_norm_4` in its arguments and its values, for streams of at most 4,096 values: the gains asked for ahead
    /// of the wait ([`norm_held`]), and the launches behind it let to start at once.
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
            xn.len() >= m * 4 * hidden
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    pub fn hc_ahead_norm_4(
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
        // SAFETY: this block's own shared allocation, which `block_sum` alone uses.
        let ws = unsafe { SharedArray::as_raw_mut_ptr(&raw mut WS) };
        let tid = thread::threadIdx_x() as usize;
        // SAFETY: the launch contract above holds, c < m, s < 4, tid < 256, every thread of the block is here, `ws` is
        // this block's NORM_WARPS f32, and the launcher checked `hidden` a multiple of 256.
        unsafe {
            norm_held(
                (y, wgt, gamma),
                (hidden, eps),
                (combine, init),
                fault,
                (&mut res, &mut xn),
                (s, c, tid),
                ws,
            );
        }
    }

    /// The down over BF16 words whose blocks ask L2 for their rows and for a share of the up's before they wait (module
    /// doc): block `b < rank / 8 · 4` takes stream `b mod 4` of the eight rows from `8·(b / 4)`, four a warp; with
    /// `inject` 1 the sixteen behind them are `down_inject`'s.
    #[kernel]
    #[launch_bounds(64)]
    #[launch_contract(
        domain = 1,
        block = (64, 1, 1),
        requires = (
            m >= 1,
            m <= 8,
            inject <= 1,
            hidden <= 2560,
            2 * w.len() >= 4 * rank * hidden,
            inj.len() >= inject * 16 * hidden,
            xn.len() >= m * 4 * hidden,
            dpart.len() >= m * 4 * rank,
            ipart.len() >= m * 16
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    pub fn hc_ahead_down_bf16_4(
        w: &[u32],
        inj: &[f32],
        up: &[u32],
        xn: &[f32],
        rank: u32,
        hidden: u32,
        m: u32,
        inject: u32,
        fault: FaultSink,
        mut dpart: DisjointSlice<f32>,
        mut ipart: DisjointSlice<f32>,
    ) {
        static mut IP: SharedArray<f32, { DOWN_WARPS * MAX_COLS }> = SharedArray::UNINIT;
        next_may_start();
        still_written(xn);
        let (b, tid) = (
            thread::blockIdx_x() as usize,
            thread::threadIdx_x() as usize,
        );
        let (hid, r) = (hidden as usize, rank as usize);
        let blocks = r / TILE_ROWS * STREAMS;
        if b >= blocks {
            if inject == 1 && b - blocks < DOWN_INJ_BLOCKS {
                // SAFETY: the launch contract holds with inject 1, every thread of the block is here, and IP is this
                // block's private DOWN_WARPS * MAX_COLS allocation.
                unsafe {
                    let ip = SharedArray::as_raw_mut_ptr(&raw mut IP);
                    let at = (hid, m as usize, b - blocks);
                    down_inject_held::<TILE_WARPS, WARP_CHUNKS>(inj, xn, at, fault, &mut ipart, ip);
                }
            }
            return; // block-uniform
        }
        let (s, row0) = (b % STREAMS, b / STREAMS * TILE_ROWS);
        // The block's lines: `hidden / 64` of each of its rows.
        let per = hid / (LINE / 2);
        let mut l = tid;
        while l < TILE_ROWS * per {
            let row = row0 + l / per;
            l2_prefetch(w, 2 * (row * STREAMS + s) * hid + l % per * LINE, 1, 0);
            l += TILE_THREADS;
        }
        ask_share(up, (b, blocks), (tid, TILE_THREADS));
        wait_for_last();
        let at = (hid, r, row0 + tid / 32 * WARP_ROWS, s);
        // SAFETY: the rows lie below rank, a multiple of 8, the words cover rank rows of 4·hidden values and xn m columns
        // by the launch contract; hidden is a positive multiple of 512 (the launcher's check).
        unsafe {
            match m {
                1 => down_rows::<1, 16>(w, xn, at, fault, &mut dpart),
                2 => down_rows::<2, 16>(w, xn, at, fault, &mut dpart),
                3 => down_rows::<3, 16>(w, xn, at, fault, &mut dpart),
                4 => down_rows::<4, 16>(w, xn, at, fault, &mut dpart),
                5 => down_rows::<5, 8>(w, xn, at, fault, &mut dpart),
                6 => down_rows::<6, 8>(w, xn, at, fault, &mut dpart),
                7 => down_rows::<7, 8>(w, xn, at, fault, &mut dpart),
                8 => down_rows::<8, 8>(w, xn, at, fault, &mut dpart),
                _ => fault.raise(SITE),
            }
        }
    }

    /// `hc_gated_up_mix_bf16_4x320` and `_4x256` in their values, at 1 to 8 columns ([`up_ahead`]).
    #[kernel]
    #[launch_bounds(512)]
    #[launch_contract(
        domain = 1,
        block = (512, 1, 1),
        requires = (
            m >= 1,
            m <= 8,
            inject <= 1,
            rank <= 320,
            2 * w.len() >= 4 * rank * hidden,
            sums.len() >= m * 4 * rank,
            ipart.len() >= m * 16,
            xn.len() >= m * 4 * hidden,
            lo.len() >= m * rank,
            wgt.len() >= m * 4,
            mixed.len() >= m * hidden
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    pub fn hc_ahead_up_mix_bf16_4(
        w: &[u32],
        sums: &[f32],
        ipart: &[f32],
        xn: &[f32],
        rank: u32,
        hidden: u32,
        m: u32,
        inject: u32,
        fault: FaultSink,
        mut lo: DisjointSlice<f32>,
        mut wgt: DisjointSlice<f32>,
        mut mixed: DisjointSlice<f32>,
    ) {
        static mut LO: SharedArray<f32, { MAX_COLS * RANK }> = SharedArray::UNINIT;
        // SAFETY: LO owns MAX_COLS * RANK values in this block.
        let lo_s = unsafe { SharedArray::as_raw_mut_ptr(&raw mut LO) };
        next_may_start();
        still_written(sums);
        still_written(ipart);
        still_written(xn);
        let (ins, geo) = ((sums, ipart, xn), (hidden, m, inject));
        let outs = (&mut lo, &mut wgt, &mut mixed);
        // SAFETY: the launch contract holds and `rank` is the arm's R; every thread takes the same arm.
        unsafe {
            match rank {
                320 => up_ahead::<RANK>(w, ins, geo, fault, outs, lo_s),
                256 => up_ahead::<RANK_256>(w, ins, geo, fault, outs, lo_s),
                _ => fault.raise(SITE),
            }
        }
    }
}

/// The loaded module.
pub struct AheadKernels {
    module: ahead_kernels::LoadedModule,
}

impl AheadKernels {
    /// Load the device bundle into `ctx`. Load-time only.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<AheadKernels, GpuError> {
        // SAFETY: this package owns the embedded device bundle produced for the module above; the launcher checks its
        // launch contracts.
        let module = unsafe { crate::shared_module!(ahead_kernels, ctx)? };
        Ok(AheadKernels { module })
    }
}

impl HcGatedKernels {
    /// Whether a site whose down is `down` and up `up` has the launches of [`MixForm::Ahead`]: both BF16 words, streams of
    /// 2,048 or 2,560 values.
    #[must_use]
    pub fn goes_ahead(geo: Geometry, down: HcMatrix<'_>, up: HcMatrix<'_>) -> bool {
        matches!((down, up), (HcMatrix::Bf16(_), HcMatrix::Bf16(_)))
            && geo.s() == STREAMS
            && [RANK, RANK_256].contains(&geo.r())
            && [2048, WIDEST].contains(&geo.d())
            && geo.d().is_multiple_of(TRIP)
    }

    /// [`HcGatedKernels::enqueue_mix_in`]'s [`MixForm::Ahead`] (module doc of [`self`]) and [`MixForm::Held`] (of
    /// [`super::held`]), which share the norm. Refused by name: a site [`HcGatedKernels::goes_ahead`] does not take, and
    /// what the form behind its norm refuses.
    pub(super) fn enqueue_ahead_mix(
        &self,
        what: &'static str,
        stream: &CudaStream,
        form: MixForm,
        a: MixArgs<'_>,
    ) -> Result<(), GpuError> {
        let geo = a.scratch.geo;
        let m = geo.cols(a.m).map_err(|e| refused(what, e))?;
        let (HcMatrix::Bf16(down), HcMatrix::Bf16(up), true) = (
            a.w.down,
            a.w.up,
            HcGatedKernels::goes_ahead(geo, a.w.down, a.w.up),
        ) else {
            return Err(GpuError::shape(
                what,
                format!(
                    "a site of rank {} over streams of {}: the launches ahead of their waits run BF16 sites over streams \
                     of 2048 or 2560",
                    geo.r(),
                    geo.d()
                ),
            ));
        };
        let (y, combine, init, row) = match a.before {
            Before::Plain => (None, 0u32, 0u32, 0),
            Before::Combine { y } => (Some(y), 1, 0, 0),
            Before::CombineFrom { y, row } => (Some(y), 1, 0, row),
            Before::Init { y } => (Some(y), 0, 1, 0),
        };
        let z = geo.sizes(m);
        check_mix(what, (geo, z), (a.res.len(), y, &*a.mixed), &a.w)?;
        let s = &mut *a.scratch;
        check_alignment::<F32x4, _>(what, "the down's sums", &s.dpart)?;
        let (hidden, mu) = (
            launch_u32(what, "hidden", geo.d())?,
            launch_u32(what, "m", m)?,
        );
        let rank = launch_u32(what, "rank", geo.r())?;
        let inject = u32::from(a.w.inject.is_some());
        let k = &self.ahead.module;
        let wgt = Window::<f32>::of(&s.wgt, row * geo.s() * size_of::<f32>(), z.wgt)?;
        let grid = launch_u32(what, "norm grid", STREAMS * m)?;
        let prep = k.prepare_hc_ahead_norm_4(LaunchConfig1D::new(grid, NORM_THREADS as u32, 0))?;
        // Without a combine or an init the norm reads neither `y` nor `wgt`, and its contract asks nothing of their
        // lengths: `γ` stands in.
        k.hc_ahead_norm_4(
            stream,
            &prep,
            y.unwrap_or(a.w.gamma),
            &wgt,
            a.w.gamma,
            hidden,
            a.eps,
            mu,
            combine,
            init,
            a.fault,
            a.res,
            &mut s.xn,
        )?;
        drop(wgt);
        // A site without an inject hands the down a slice no launch writes, since it takes that one for settled.
        let inj = a.w.inject.map_or(a.w.gamma, |t| t.buf());
        if form == MixForm::Held {
            let a = held::HeldArgs {
                down: down.buf(),
                up: up.buf(),
                inj,
                inject,
                m: mu,
                fault: a.fault,
                scratch: s,
                mixed: a.mixed,
            };
            return self.held.enqueue_products(what, stream, a);
        }
        let grid = geo.r() / TILE_ROWS * STREAMS + if inject == 1 { DOWN_INJ_BLOCKS } else { 0 };
        let grid = launch_u32(what, "down grid", grid)?;
        let cfg = LaunchConfig1D::new(grid, TILE_THREADS as u32, 0);
        let prep = k.prepare_hc_ahead_down_bf16_4(cfg)?;
        k.hc_ahead_down_bf16_4(
            stream,
            &prep,
            down.buf(),
            inj,
            up.buf(),
            &s.xn,
            rank,
            hidden,
            mu,
            inject,
            a.fault,
            &mut s.dpart,
            &mut s.ipart,
        )?;
        let grid = launch_u32(what, "up grid", geo.d() / UP_WARPS)?;
        let prep = k.prepare_hc_ahead_up_mix_bf16_4(LaunchConfig1D::new(grid, UP_THREADS, 0))?;
        k.hc_ahead_up_mix_bf16_4(
            stream,
            &prep,
            up.buf(),
            &s.dpart,
            &s.ipart,
            &s.xn,
            rank,
            hidden,
            mu,
            inject,
            a.fault,
            &mut s.lo,
            &mut s.wgt,
            a.mixed,
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Gpu;
    use crate::overlap::tests::{behind_a_slow_launch, bits};
    use std::cell::RefCell;

    /// Word `i` of the noise below.
    fn noise(i: usize) -> u32 {
        let h = (i as u32).wrapping_mul(0x9e37_79b9) ^ (i as u32 >> 7);
        h.wrapping_mul(0x85eb_ca6b)
    }

    /// `n` values of both signs, under 2^-9 in magnitude.
    fn small(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| (noise(i) >> 8) as f32 * 2.0f32.powi(-32) - 2.0f32.powi(-9))
            .collect()
    }

    /// `n` words of two BF16 values of both signs, 2^-11 to 2^-9 in magnitude.
    fn bf16_words(n: usize) -> Vec<u32> {
        (0..n)
            .map(|i| 0x3a00_3a00 | (noise(i) & 0x80ff_80ff))
            .collect()
    }

    /// An up of a rank it has no arm for raises the mix's fault, and one of a rank it has raises none. Mutant: the last arm
    /// of `hc_ahead_up_mix_bf16_4` left empty.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_rank_without_an_arm_raises_the_fault() {
        let gpu = Gpu::new().expect("card");
        let stream = gpu.stream();
        let k = AheadKernels::load(gpu.context())
            .expect("the kernels")
            .module;
        let (hidden, m) = (2048usize, 2usize);
        let w = bf16_words(STREAMS * RANK * hidden / 2);
        let w = DeviceBuffer::from_host(stream, &w).expect("the words");
        let floats = |n: usize| DeviceBuffer::<f32>::zeroed(stream, n).expect("a buffer of floats");
        let x = floats(m * STREAMS * hidden);
        let (mut lo, mut wgt) = (floats(m * RANK), floats(m * STREAMS));
        let mut mixed = floats(m * hidden);
        for (rank, want) in [(RANK, None), (192, Some(SITE as u32)), (RANK_256, None)] {
            let cfg = LaunchConfig1D::new((hidden / UP_WARPS) as u32, UP_THREADS, 0);
            let prep = k.prepare_hc_ahead_up_mix_bf16_4(cfg).expect("the up");
            let (r, h, mu, sink) = (rank as u32, hidden as u32, m as u32, gpu.unlabelled_sink());
            let (lo, wgt, mixed) = (&mut lo, &mut wgt, &mut mixed);
            k.hc_ahead_up_mix_bf16_4(
                stream, &prep, &w, &x, &x, &x, r, h, mu, 0, sink, lo, wgt, mixed,
            )
            .expect("its launch");
            stream.synchronize().expect("its end");
            let got = gpu.take_fault().expect("the fault word").map(|f| f.code);
            assert_eq!(got, want, "rank {rank}");
        }
    }

    /// Each launch of the mix behind a slow launch whose values are what it reads of the launches before it
    /// ([`behind_a_slow_launch`]): the norm's row and combine weights, the down's streams, the up's sums, inject partials
    /// and streams, with the inject, over both trips of the down's walk. Mutants: the wait moved behind the reads of
    /// `wgt` and `y` in [`norm_held`], behind [`down_rows`] in the down, behind the walk of the columns in
    /// [`down_inject_held`], behind the reads of the sums in [`up_ahead`].
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_each_launch_waits_for_the_launch_before_it() {
        let gpu = Gpu::new().expect("card");
        let stream = gpu.stream();
        let k = AheadKernels::load(gpu.context())
            .expect("the kernels")
            .module;
        let sink = gpu.unlabelled_sink();
        let floats = |n: usize| {
            RefCell::new(DeviceBuffer::<f32>::zeroed(stream, n).expect("a buffer of floats"))
        };
        let all = |of: &[&RefCell<DeviceBuffer<f32>>]| -> Vec<u32> {
            of.iter().flat_map(|b| bits(stream, &b.borrow())).collect()
        };

        let (hidden, m) = (2048usize, 8usize);
        let start = small(m * STREAMS * hidden);
        let gamma = DeviceBuffer::from_host(stream, &start[..STREAMS * hidden]).expect("the gains");
        for (before, combine, init) in [("an init", 0, 1), ("a combine", 1, 0)] {
            let (res, xn) = (floats(start.len()), floats(start.len()));
            let again = || {
                let to = &mut *res.borrow_mut();
                to.copy_from_host(stream, &start).expect("the streams");
            };
            again();
            behind_a_slow_launch(
                &gpu,
                &format!("hc_ahead_norm_4 after {before}"),
                &|s, x| {
                    let cfg = LaunchConfig1D::new((STREAMS * m) as u32, NORM_THREADS as u32, 0);
                    let prep = k.prepare_hc_ahead_norm_4(cfg)?;
                    let (res, xn) = (&mut *res.borrow_mut(), &mut *xn.borrow_mut());
                    let (h, mu) = (hidden as u32, m as u32);
                    k.hc_ahead_norm_4(
                        s, &prep, x, x, &gamma, h, 1e-6, mu, combine, init, sink, res, xn,
                    )?;
                    Ok(())
                },
                &|| {
                    let v = all(&[&res, &xn]);
                    // A combine adds to the streams it reads: every run starts from the same ones.
                    again();
                    v
                },
            );
        }

        // The slow launch hands on 32,768 values: four columns of streams of 2,048, or eight of 1,024.
        for (hidden, m) in [(2048usize, 4usize), (1024, 8)] {
            let (r, h, mu) = (RANK as u32, hidden as u32, m as u32);
            let w = bf16_words(STREAMS * RANK * hidden / 2);
            let w = DeviceBuffer::from_host(stream, &w).expect("the words");
            let inj = small(STREAMS * STREAMS * hidden);
            let inj = DeviceBuffer::from_host(stream, &inj).expect("the inject's rows");
            let (sums, part) = (floats(m * STREAMS * RANK), floats(m * 16));
            behind_a_slow_launch(
                &gpu,
                &format!("hc_ahead_down_bf16_4 hidden={hidden} m={m}"),
                &|s, x| {
                    let grid = (RANK / TILE_ROWS * STREAMS + DOWN_INJ_BLOCKS) as u32;
                    let cfg = LaunchConfig1D::new(grid, TILE_THREADS as u32, 0);
                    let prep = k.prepare_hc_ahead_down_bf16_4(cfg)?;
                    let (sums, part) = (&mut *sums.borrow_mut(), &mut *part.borrow_mut());
                    k.hc_ahead_down_bf16_4(
                        s, &prep, &w, &inj, &w, x, r, h, mu, 1, sink, sums, part,
                    )?;
                    Ok(())
                },
                &|| all(&[&sums, &part]),
            );
            let (lo, wgt, mixed) = (floats(m * RANK), floats(m * STREAMS), floats(m * hidden));
            behind_a_slow_launch(
                &gpu,
                &format!("hc_ahead_up_mix_bf16_4 hidden={hidden} m={m}"),
                &|s, x| {
                    let cfg = LaunchConfig1D::new((hidden / UP_WARPS) as u32, UP_THREADS, 0);
                    let prep = k.prepare_hc_ahead_up_mix_bf16_4(cfg)?;
                    let (lo, wgt) = (&mut *lo.borrow_mut(), &mut *wgt.borrow_mut());
                    let mixed = &mut *mixed.borrow_mut();
                    k.hc_ahead_up_mix_bf16_4(
                        s, &prep, &w, x, x, x, r, h, mu, 1, sink, lo, wgt, mixed,
                    )?;
                    Ok(())
                },
                &|| all(&[&lo, &wgt, &mixed]),
            );
        }
    }
}
