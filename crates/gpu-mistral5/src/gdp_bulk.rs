//! The Gated DeltaProduct recurrence of a long call ([`crate::gdp`]'s rule, bit for bit): two
//! launches where `gdp_delta` is one.
//!
//! `gdp_delta` runs a head on one block of 512 threads and reads each key, value and query from
//! global memory at the step that uses it, so a token waits for four loads in series: 1.4 us a
//! token measured on an RTX 5090 at 384 tokens, against ~0.3 us of instructions [derived: 190 a
//! lane, four warps a scheduler]. Here a block stages the next [`BATCH`] tokens' rows in shared
//! memory with `cp.async` while it computes these ones, and a head's 64 value columns, which meet
//! only in the output norm, are two blocks of 32. The norm is the second launch, over all tokens at
//! once.
//!
//! The operations of a value column and of the norm are `gdp_delta`'s in its order (the same
//! `lane_dot`, `column_sum`, `decay_row` and `update_row`; the norm's sum over the same tree), so
//! `state`, `o` and `y` hold the same bits. `GdpKernels::enqueue_delta` runs a call here from
//! [`MIN_TOKENS`] tokens on when it keeps no row states and its layer has [`STEPS`] updates a
//! token; `gate_mistral5_gdp` holds a call of 300 tokens to its splits below and above that count.

use crate::gdp::{GDP_V, Row};
use bloomery_gpu::cores::global_addr;
use bloomery_gpu::fault::{FaultSink, FaultSite};
use bloomery_gpu::linear::delta::{
    KEYS_PER_LANE, LANES_PER_COLUMN, column_sum, decay_row, key_of, lane_dot, lane_keys, update_row,
};
use bloomery_gpu::linear::{DECAY_HEAD, HEAD, silu};
use cuda_device::async_copy::{
    cp_async_ca_4, cp_async_cg_16, cp_async_commit_group, cp_async_wait_group,
};
use cuda_device::float::mul_rn_f32;
use cuda_device::vector::F32x4;
use cuda_device::{
    DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, thread, warp,
};
use cuda_host::cuda_module;

/// The least tokens a call runs here at.
pub const MIN_TOKENS: usize = 32;
/// Updates a token the kernel is compiled for: Mistral 5 Nano's and Flash's.
pub const STEPS: usize = 3;
/// Threads of a recurrence block.
pub(crate) const THREADS: u32 = 256;
/// Value columns of a block: four a warp, half a head's.
pub(crate) const COLS: usize = 32;
const _: () = assert!(COLS == THREADS as usize / LANES_PER_COLUMN && 2 * COLS == GDP_V);
/// Tokens of a staged batch; a block holds two.
const BATCH: usize = 8;
/// A staged token's words: the [`STEPS`] keys, the query, the block's columns of the values and of
/// `z`, then the betas and the decay.
const QUERY_AT: usize = STEPS * HEAD;
const VALUE_AT: usize = QUERY_AT + HEAD;
const Z_AT: usize = VALUE_AT + STEPS * COLS;
const BETA_AT: usize = Z_AT + COLS;
const DECAY_AT: usize = BETA_AT + STEPS;
const TOKEN: usize = (DECAY_AT + 1).next_multiple_of(4);
/// A token's 16-byte copies, then its 4-byte ones.
const QUADS: usize = BETA_AT / 4;
const COPIES: usize = QUADS + STEPS + 1;
/// (Token, head) pairs of a norm block: two a warp.
pub(crate) const NORM_PAIRS: usize = 16;

/// The launch's inputs.
#[derive(Clone, Copy)]
struct Inputs<'a> {
    qkv: &'a [f32],
    beta: &'a [f32],
    decay: &'a [f32],
    x: &'a [f32],
    pitch: usize,
}

/// This thread's copies of the `count` tokens from `t0` into the batch at `to`, one `cp.async`
/// group: copy `i` of the batch is token `i / COPIES`'s copy `i % COPIES`.
///
/// # Safety
/// `gdp_delta_bulk`'s launch contract; `t0 + count <= m`, `count <= BATCH`; no thread reads `to`
/// before this group completes and the block meets a barrier.
#[inline(always)]
unsafe fn stage(
    to: *mut f32,
    tid: usize,
    (r, h, half): (Row, usize, usize),
    i: Inputs<'_>,
    (t0, count): (usize, usize),
) {
    for n in 0..(BATCH * COPIES).div_ceil(THREADS as usize) {
        thread::__unroll_config::<0>();
        let at = tid + THREADS as usize * n;
        let (tok, c) = (at / COPIES, at % COPIES);
        if tok >= count {
            continue;
        }
        let t = t0 + tok;
        // SAFETY: a staged token inside the batch.
        let dst = unsafe { to.add(tok * TOKEN) };
        if c < QUADS {
            let word = 4 * c;
            // SAFETY: each source lies in token t's rows (the contract's lengths): a key or the
            // query of head h, the block's columns of a value, or of z; 16-byte aligned (the
            // launcher checks the bases, and every offset is a multiple of four floats). Words
            // `word ..` of the staged token are this thread's.
            unsafe {
                let src = if word < QUERY_AT {
                    let ch = r.key(h, word / HEAD) + word % HEAD;
                    i.qkv.as_ptr().add(t * r.ch + ch)
                } else if word < VALUE_AT {
                    i.qkv.as_ptr().add(t * r.ch + h * HEAD + (word - QUERY_AT))
                } else if word < Z_AT {
                    let v = word - VALUE_AT;
                    let ch = r.value(h, v / COLS) + half * COLS + v % COLS;
                    i.qkv.as_ptr().add(t * r.ch + ch)
                } else {
                    let z = r.ch + h * GDP_V + half * COLS + (word - Z_AT);
                    i.x.as_ptr().add(t * i.pitch + z)
                };
                cp_async_cg_16(dst.add(word).cast::<u32>(), src.cast::<u32>());
            }
        } else {
            let g = c - QUADS;
            // SAFETY: beta (t, h, g) or decay (t, h), inside their contract lengths.
            unsafe {
                let src = if g < STEPS {
                    i.beta.as_ptr().add((t * r.heads + h) * STEPS + g)
                } else {
                    i.decay.as_ptr().add(t * r.heads + h)
                };
                cp_async_ca_4(dst.add(BETA_AT + g).cast::<u32>(), src.cast::<u32>());
            }
        }
    }
    // SAFETY: commits this thread's copies above as one group.
    unsafe { cp_async_commit_group() };
}

/// Lane `j`'s sixteen of the [`HEAD`] staged values at `p` ([`lane_keys`]' order).
///
/// # Safety
/// `p` addresses a published staged vector, 16-byte aligned; `j < LANES_PER_COLUMN`.
#[inline(always)]
unsafe fn staged_keys(p: *const f32, j: usize) -> [f32; KEYS_PER_LANE] {
    let mut v = [0.0f32; KEYS_PER_LANE];
    for q in 0usize..4 {
        thread::__unroll_config::<0>();
        // SAFETY: values 32 q + 4 j .. + 4 of the vector (this fn's contract).
        let w = unsafe { (*p.add(32 * q + 4 * j).cast::<F32x4>()).0 };
        v[4 * q] = w[0];
        v[4 * q + 1] = w[1];
        v[4 * q + 2] = w[2];
        v[4 * q + 3] = w[3];
    }
    v
}

#[cuda_module]
pub(crate) mod kernels {
    use super::*;

    /// The recurrence of `m` tokens over half a head: block `2h + half` holds value columns `half *
    /// 32 ..` of head `h`. `o` is the delta rule's output, `y` the gated value `o * silu(z)`, which
    /// [`gdp_norm_bulk`] norms in place.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[allow(
        clippy::needless_range_loop,
        reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
    )]
    #[kernel]
    #[launch_bounds(256, 2)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            m >= 1,
            heads >= 1,
            pitch >= heads * 772,
            qkv.len() >= m * heads * 704,
            beta.len() >= m * heads * 3,
            decay.len() >= m * heads,
            x.len() >= (m - 1) * pitch + heads * 772,
            lane.len() >= lane_at + 1,
            lanes >= 1,
            o.len() >= m * heads * 64,
            y.len() >= m * heads * 64,
            state.len() >= lanes * heads * 8192
        )
    )]
    pub fn gdp_delta_bulk(
        qkv: &[f32],
        beta: &[f32],
        decay: &[f32],
        x: &[f32],
        lane: &[u32],
        lane_at: u32,
        lanes: u32,
        pitch: u32,
        heads: u32,
        m: u32,
        fault: FaultSink,
        mut o: DisjointSlice<f32>,
        mut y: DisjointSlice<f32>,
        mut state: DisjointSlice<f32>,
    ) {
        static mut ROWS: SharedArray<f32, { 2 * BATCH * TOKEN }, 16> = SharedArray::UNINIT;
        // SAFETY: this block's shared batches, accessed without a reference.
        let sh = unsafe { SharedArray::as_raw_mut_ptr(&raw mut ROWS) };
        let r = Row::new(heads, STEPS as u32);
        let m = m as usize;
        let block = thread::blockIdx_x() as usize;
        let (h, half) = (block / 2, block % 2);
        if h >= r.heads {
            return; // block-uniform
        }
        let tid = thread::threadIdx_x() as usize;
        let l = tid % 32;
        let j = l % LANES_PER_COLUMN;
        let c = tid / 32 * 4 + l / LANES_PER_COLUMN;
        let col = half * COLS + c;
        // SAFETY: lane_at < lane.len() by the contract.
        let word = unsafe { *lane.get_unchecked(lane_at as usize) };
        if word >= lanes && tid == 0 {
            fault.raise(FaultSite::DeltaLane);
        }
        let s_at = (((word % lanes) as usize * r.heads + h) * GDP_V + col) * HEAD;
        let out = state.as_mut_ptr();
        // SAFETY: the column (h, col) of the lane inside state, 16-byte aligned (the launcher
        // checks the base); read before this thread writes the same sixteen keys back below, and
        // no other thread touches them.
        let mut s =
            unsafe { lane_keys::<false>(global_addr(out.cast_const()) + 4 * s_at as u64, j) };
        let i = Inputs {
            qkv,
            beta,
            decay,
            x,
            pitch: pitch as usize,
        };
        let mut raised = (false, false);
        let mut t0 = 0usize;
        let mut at = 0usize;
        // SAFETY: the first batch's tokens; read after the first barrier below.
        unsafe { stage(sh, tid, (r, h, half), i, (0, m.min(BATCH))) };
        while t0 < m {
            // SAFETY: completes this thread's copies of this batch.
            unsafe { cp_async_wait_group(0) };
            // Publishes this batch and ends the reads of the last one, whose words the next
            // copies fill.
            thread::sync_threads();
            let next = t0 + BATCH;
            if next < m {
                // SAFETY: the other batch's words: read by no thread until the next barrier.
                unsafe {
                    stage(
                        sh.add((at ^ 1) * BATCH * TOKEN),
                        tid,
                        (r, h, half),
                        i,
                        (next, (m - next).min(BATCH)),
                    );
                }
            }
            let mut tok = 0usize;
            while tok < (m - t0).min(BATCH) {
                // SAFETY: token tok of the published batch; every offset below is inside its
                // TOKEN words.
                let row = unsafe { sh.add((at * BATCH + tok) * TOKEN).cast_const() };
                // SAFETY: as above.
                let dh = unsafe { *row.add(DECAY_AT) };
                s = decay_row::<DECAY_HEAD>(s, [0.0f32; KEYS_PER_LANE], dh);
                for st in 0..STEPS {
                    thread::__unroll_config::<0>();
                    // SAFETY: as above.
                    let (k, vt, bt) = unsafe {
                        (
                            staged_keys(row.add(st * HEAD), j),
                            *row.add(VALUE_AT + st * COLS + c),
                            *row.add(BETA_AT + st),
                        )
                    };
                    let u = mul_rn_f32(vt - column_sum(lane_dot(s, k)), bt);
                    s = update_row(s, k, u);
                }
                // SAFETY: as above.
                let (q, zt) = unsafe { (staged_keys(row.add(QUERY_AT), j), *row.add(Z_AT + c)) };
                let ov = column_sum(lane_dot(s, q));
                if !ov.is_finite() && !raised.0 {
                    fault.raise(FaultSite::LinearDelta);
                    raised.0 = true;
                }
                if !zt.is_finite() && !raised.1 {
                    fault.raise(FaultSite::LinearGate);
                    raised.1 = true;
                }
                if j == 0 {
                    let cell = ((t0 + tok) * r.heads + h) * GDP_V + col;
                    // SAFETY: (token, h, col) inside o's and y's m·heads·64 values; one lane a
                    // (token, column).
                    unsafe {
                        *o.get_unchecked_mut(cell) = ov;
                        *y.get_unchecked_mut(cell) = mul_rn_f32(ov, silu(zt));
                    }
                }
                tok += 1;
            }
            at ^= 1;
            t0 = next;
        }
        for i in 0..KEYS_PER_LANE {
            thread::__unroll_config::<0>();
            // SAFETY: the sixteen keys this lane read above, its own.
            unsafe { *out.add(s_at + key_of(j, i)) = s[i] };
        }
    }

    /// `y = rms_norm_64(y) * gain` in place for the (token, head) pair of each half warp: lane `l`
    /// of its sixteen holds columns `4l .. 4l + 4`, the four one `gdp_delta` warp sums, and the
    /// sixteen sums meet over `gdp_delta`'s tree.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (m >= 1, heads >= 1, gain.len() >= heads * 64, y.len() >= m * heads * 64)
    )]
    pub fn gdp_norm_bulk(
        gain: &[f32],
        eps: f32,
        heads: u32,
        m: u32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
    ) {
        let tid = thread::threadIdx_x() as usize;
        let l = tid % 16;
        let pair = thread::blockIdx_x() as usize * NORM_PAIRS + tid / 16;
        let live = pair < m as usize * heads as usize;
        let at = pair * GDP_V + 4 * l;
        let mut g = [0.0f32; 4];
        if live {
            // SAFETY: columns 4 l .. 4 l + 4 of the pair, inside y, 16-byte aligned (the launcher
            // checks the base); this lane alone writes them, below.
            g = unsafe { (*y.as_mut_ptr().add(at).cast_const().cast::<F32x4>()).0 };
        }
        let mut sum = (mul_rn_f32(g[0], g[0]) + mul_rn_f32(g[1], g[1]))
            + (mul_rn_f32(g[2], g[2]) + mul_rn_f32(g[3], g[3]));
        sum += warp::shuffle_xor_f32(sum, 8);
        sum += warp::shuffle_xor_f32(sum, 4);
        sum += warp::shuffle_xor_f32(sum, 2);
        sum += warp::shuffle_xor_f32(sum, 1);
        if !live {
            return;
        }
        let mean = sum / GDP_V as f32;
        let mut fin = mean.is_finite();
        let scale = if fin {
            1.0 / (mean + eps).sqrt()
        } else {
            f32::NAN
        };
        let h = pair % heads as usize;
        #[allow(
            clippy::needless_range_loop,
            reason = "the lane's four columns, counted for the unroll"
        )]
        for c in 0usize..4 {
            thread::__unroll_config::<0>();
            // SAFETY: gain (h, 4 l + c) inside heads·64 values.
            let gw = unsafe { *gain.get_unchecked(h * GDP_V + 4 * l + c) };
            fin &= gw.is_finite();
            g[c] = mul_rn_f32(mul_rn_f32(g[c], scale), gw);
        }
        // SAFETY: the four values read above.
        unsafe { *y.as_mut_ptr().add(at).cast::<F32x4>() = F32x4(g) };
        if !fin {
            fault.raise(FaultSite::LinearGate);
        }
    }
}
