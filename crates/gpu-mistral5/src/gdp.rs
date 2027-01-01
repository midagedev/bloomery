//! The card kernels of a Gated DeltaProduct layer (Mistral 5's `M` sublayer), two launches a
//! call of `m` tokens, a decode step and a prompt pass alike: the conv and prep
//! (`gdp_conv_prep`), then the delta rule with its gated group norm (`gdp_delta`). The
//! projections around them are the tree's dense gemv/GEMM: one joined in-projection whose row
//! holds every input the two launches read ([`GdpShape::row_width`]), and `W_o` after.
//!
//! The rule, per token and head `h` (`steps` Householder updates a token, every query and key
//! [`HEAD`] wide, every value [`GDP_V`] wide; the authority is the host reference
//! `model::arch::mistral5::gdp`, which `gate_mistral5_gdp` holds these kernels to):
//!
//! ```text
//! [q̃; k̃; ṽ] = SiLU(conv4(x))                 depthwise causal conv over the last CONV_TAPS inputs
//! q          = l2(q̃_h) / √HEAD                l2(x) = x / √(Σx² + 1e-6), FLA's l2norm
//! k_j        = l2(k̃_{h,j})                    j = 0 .. steps
//! β_j        = sigmoid(b_{h,j})               decay = exp(max(ssm_a·softplus(a + dt_bias), floor))
//! S          = decay · S                      once a token, before the first update
//! S          = S + k_j·(β_j·(v_j − Sᵀk_j))ᵀ   for j = 0 .. steps, in order
//! o          = Sᵀ q                           after the last update
//! y          = rms_norm_64(o ⊙ silu(z_h)) ⊙ w the gate first, then the norm of the head's 64
//! ```
//!
//! What it shares with the Gated DeltaNet kernels ([`bloomery_gpu::linear::conv`], [`bloomery_gpu::linear::delta`]): the conv
//! ring and its indexing ([`ring_input`], [`RING_ROWS`] slots), the delta step's column geometry and arithmetic (a value column's [`HEAD`] keys
//! over [`LANES_PER_COLUMN`] lanes: [`lane_keys`], [`lane_dot`], [`column_sum`], [`decay_row`],
//! [`update_row`]), the lane word, and every exponential, softplus and sigmoid ([`expf_ik`],
//! [`softplus`], [`sigmoid`], [`silu`]). What it does not share, and why a kernel of its own:
//! values 64 wide against keys 128 wide, `steps` keys and values a head where the GDN has one
//! (and so `heads·steps` β and `heads` decays a token), FLA's `+ 1e-6` norm rule where the GDN
//! has ggml's `max(·, eps)`, and Mamba-2's gate order (the norm sees `o ⊙ silu(z)`).
//!
//! Layouts, all f32 and token-major:
//! - the in-projection row (`x`, `pitch` values a token, `pitch >=` [`GdpShape::row_width`]):
//!   the conv channels (`C` = [`GdpShape::channels`]: the `heads` queries, then the `heads·steps`
//!   keys head-major then step, then the `heads·steps` values in the same order), then `z`
//!   (`heads·64`), then the β logits (`heads·steps`, head-major), then the decay logits
//!   (`heads`); the weights are joined in that row order at load;
//! - the conv weights `[C][CONV_TAPS]`, tap 0 the oldest input;
//! - the conv's output `qkv` `[m][C]` in the projection's channel order (queries L2-normed and
//!   scaled by [`Q_SCALE`], keys L2-normed, values as the conv left them); β `[m][heads·steps]`;
//!   decay `[m][heads]`, the factor `exp(g)`;
//! - the conv ring `[RING_ROWS][C]`, the input of position `p` in slot `p mod RING_ROWS`;
//! - the recurrent state `[lanes][heads][64 v][HEAD k]`: value column `v` of head `h` is the HEAD
//!   keys at `((l·heads + h)·64 + v)·HEAD`, contiguous (the reference's `[H, Dv, Dk]`);
//! - the delta output `o` and the gated norm's `y` `[m][heads·64]`.
//!
//! `gdp_conv_prep`: one warp per (unit, 128-channel chunk), a unit a token ([`unit_tokens`]). In a
//! call of at most [`RING_ROWS`]` − `[`CONV_ROWS`] tokens a unit writes its own token's ring slot,
//! which no token of the call reads: the slots read are the `CONV_ROWS` positions before the call,
//! the slots written the call's own, together at most `RING_ROWS` positions in a row. A longer call
//! writes slots its first tokens read, so there unit 0 takes tokens `0 .. CONV_ROWS`, every token
//! that reads the ring, and afterwards writes the ring, and units 1 and 2 are idle. Lane `l` owns
//! channels `l + 32·i`
//! (`i = 0..4`) of its chunk. A query chunk's lanes `j < steps` also compute the head's β of
//! step `j` and lane `steps` its decay. Numeric contract:
//! - conv: `acc = x₀·w₀` rounded, then `acc = fma(xⱼ, wⱼ, acc)` for taps 1, 2, 3, oldest first;
//!   [`silu`] of `acc`;
//! - L2 norm of a query or key: each value squared in f32, a lane's four squares summed in f64,
//!   the 32 lanes by the xor butterfly in f64, the sum rounded to f32; `scale = 1 / √(sum +
//!   1e-6)` in f32, then `value·scale`, and for a query that times [`Q_SCALE`];
//! - β = [`sigmoid`]`(b)`; decay = [`expf_ik`]`(g)`, `g = `[`softplus`]`(a + dt)·ssm_a` rounded,
//!   raised to `floor` when below it (`floor` −∞ for a layer with no floor). `ssm_a = −e^A_log`
//!   is resolved at load.
//!
//! `gdp_delta`: one block of `8·64` threads a head, a warp four value columns, a column's keys
//! over [`LANES_PER_COLUMN`] lanes as `gdn_delta`; the token loop holds the column's state in
//! registers, read once and written once, in place. Per token: each key decayed once (`S'ᵢ =
//! decay·Sᵢ`, rounded), then for each step `u = (v − S'ᵀk)·β` and `Sᵢ = fma(kᵢ, u, S'ᵢ)` (the GDN
//! step's operations: the dot is a lane's four fma chains, then the column's butterfly), then `o
//! = Sᵀq`. The gate: `g = o·`[`silu`]`(z)` rounded; a warp sums its four columns' `g²` (f32,
//! xor 8 then 16) into shared memory, and every [`NORM_ROWS`] tokens (and at the call's end) the
//! block finishes those tokens' norms: warp `w` sums the sixteen warp sums of token `w` by the xor
//! butterfly, `mean = sum / 64` and `scale = 1 / √(mean + eps)` in f32, `y = (g·scale)·gain`, each
//! product rounded. The norm is off the recurrence's critical path: the state of the next token
//! never waits on it, and the block meets at a barrier once every sixteen tokens, not once a token.
//!
//! The lane word (`lane[lane_at]`, a device word of the body's parameter image) picks the state's
//! lane as in `gdn_delta`, so one captured graph serves every step; a word at or past `lanes`
//! raises [`FaultSite::DeltaLane`] and the call reads lane `word mod lanes`. The launcher builds
//! one lane, as `DeltaKernels::enqueue_delta`.
//!
//! Row states (a draft's verify): with `keep >= 1` the call also stores the state after each of
//! its first `keep` tokens (`keep < m`) into `rows` (`[keep][heads][64 v][HEAD k]`, one lane's
//! layout), the registers the loop carries, so row `t` is bit for bit the state a call of the
//! first `t + 1` tokens leaves. A verify that keeps `k < m` tokens takes row `k - 1` back into the
//! lane (`Mixers::rollback`); the last token's state is the lane itself. `keep` 0 (every step and
//! prompt pass) stores nothing.
//!
//! No silent failure: the conv raises [`FaultSite::LinearConv`] for a non-finite input, a conv sum,
//! a norm sum, β or decay that is not finite, or a position other than `pos[0] + t`, and writes the
//! value there non-finite; the delta raises [`FaultSite::LinearDelta`] for a non-finite `o` (a
//! non-finite input reaches it, and so does a state that stops being finite: `Sᵢ·qᵢ`), and the norm
//! [`FaultSite::LinearGate`] for a non-finite `z`, gain or mean, its head written non-finite.

use crate::gdp_bulk;
use bloomery_gpu::GpuError;
use bloomery_gpu::check_alignment;
use bloomery_gpu::cores::global_addr;
use bloomery_gpu::fault::{FaultSink, FaultSite, quad_finite};
use bloomery_gpu::launch_u32;
use bloomery_gpu::linear::delta::{
    KEYS_PER_LANE, LANES_PER_COLUMN, column_sum, decay_row, key_of, lane_dot, lane_keys, update_row,
};
use bloomery_gpu::linear::{
    CONV_ROWS, CONV_TAPS, DECAY_HEAD, HEAD, Q_SCALE, RING_ROWS, expf_ik, ring_input, sigmoid, silu,
    softplus,
};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::float::{fma_rn_f32, mul_rn_f32};
use cuda_device::vector::U32x4;
use cuda_device::{
    DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, thread, warp,
};
use cuda_host::cuda_module;
use std::sync::Arc;

pub use chain::linear::{GDP_V, GdpShape};

/// FLA's `l2norm` epsilon: `x / √(Σx² + L2_EPS)`.
pub const L2_EPS: f32 = 1e-6;

/// Tokens whose gated norms `gdp_delta` finishes at one barrier pair.
pub const NORM_ROWS: usize = 16;

/// Warps of a `gdp_delta` block: four value columns each, the head's [`GDP_V`].
const DELTA_WARPS: usize = GDP_V / 4;

/// Threads of a `gdp_delta` block.
pub const DELTA_THREADS: u32 = (32 * DELTA_WARPS) as u32;

/// Threads of a `gdp_conv_prep` block: four warps.
pub const CONV_THREADS: u32 = 128;

const _: () = assert!(
    HEAD == 128
        && GDP_V == 64
        && CONV_TAPS == 4
        && RING_ROWS == 11
        && KEYS_PER_LANE == 16
        && LANES_PER_COLUMN == 8
        && DELTA_WARPS == 16
        && NORM_ROWS == DELTA_WARPS
);

/// Where the inputs of token `t` lie in the in-projection row and in the conv's output, from the
/// launch's widths.
#[derive(Clone, Copy)]
pub(crate) struct Row {
    pub(crate) heads: usize,
    steps: usize,
    /// Conv channels `C`.
    pub(crate) ch: usize,
}

impl Row {
    #[inline(always)]
    pub(crate) fn new(heads: u32, steps: u32) -> Row {
        let (heads, steps) = (heads as usize, steps as usize);
        Row {
            heads,
            steps,
            ch: heads * (HEAD + steps * (HEAD + GDP_V)),
        }
    }

    /// The first key channel of head `h`, step `j`.
    #[inline(always)]
    pub(crate) fn key(self, h: usize, j: usize) -> usize {
        (self.heads + h * self.steps + j) * HEAD
    }

    /// The first value channel of head `h`, step `j`.
    #[inline(always)]
    pub(crate) fn value(self, h: usize, j: usize) -> usize {
        self.heads * HEAD * (1 + self.steps) + (h * self.steps + j) * GDP_V
    }

    /// 128-channel chunks of the conv: queries, keys, then values two to a chunk.
    #[inline(always)]
    fn chunks(self) -> usize {
        self.ch / HEAD
    }
}

/// The units of a call of `m` tokens a conv chunk: a unit a token, which [`unit_tokens`] gives its
/// tokens.
#[inline(always)]
fn units(m: usize) -> usize {
    m
}

/// What unit `u` of a call of `m > u` tokens takes: the tokens it convolves and the tokens whose
/// inputs it then writes into the ring, `(from, to)` each (module doc).
#[inline(always)]
fn unit_tokens(u: usize, m: usize) -> ((usize, usize), (usize, usize)) {
    if m <= RING_ROWS - CONV_ROWS {
        ((u, u + 1), (u, u + 1))
    } else if u == 0 {
        ((0, CONV_ROWS), (m.saturating_sub(RING_ROWS), m))
    } else if u < CONV_ROWS {
        ((0, 0), (0, 0))
    } else {
        ((u, u + 1), (0, 0))
    }
}

/// One token of conv chunk `hc` on this lane (module doc): the conv and SiLU of its four
/// channels, the norm of a query or key chunk, `qkv` written; on a query chunk the head's β and
/// decay by lanes `0 ..= steps`. Whether every value stayed finite.
///
/// # Safety
///
/// `gdp_conv_prep`'s launch contract; `t < m`, `hc < r.chunks()`, `lane < 32`, all 32 lanes of
/// the warp together; the ring is read only when `t < CONV_ROWS`, at slots no other warp writes in
/// this launch ([`unit_tokens`]).
#[allow(
    clippy::too_many_arguments,
    reason = "one token's coordinates and the warp's inputs and outputs, forwarded from the entry"
)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
#[inline(always)]
unsafe fn conv_token(
    r: Row,
    (t, p, contiguous): (usize, usize, bool),
    (hc, lane): (usize, usize),
    (x, pitch, w): (&[f32], usize, &[f32]),
    (dt_bias, ssm_a, floor): (&[f32], &[f32], f32),
    ring: *const f32,
    (y, beta, decay): (*mut f32, *mut f32, *mut f32),
) -> bool {
    let mut vals = [0.0f32; 4];
    let mut sumsq = 0.0f64;
    let mut ok = contiguous;
    for i in 0usize..4 {
        cuda_device::thread::__unroll_config::<0>();
        let c = hc * HEAD + lane + 32 * i;
        // Tap j reads the predecessor at distance d = CONV_ROWS − j.
        let mut xs = [0.0f32; 4];
        for j in 0..CONV_TAPS {
            cuda_device::thread::__unroll_config::<0>();
            let d = CONV_ROWS - j;
            // SAFETY: c < C <= pitch; for d <= t the row t − d < m, inside x ((m − 1)·pitch +
            // row_width values by the contract); else the slot (p − d) mod RING_ROWS (p >= d) is
            // a row of the ring (RING_ROWS·C values).
            xs[j] = unsafe {
                if d <= t {
                    *x.get_unchecked((t - d) * pitch + c)
                } else {
                    ring_input(ring, RING_ROWS, p, d, r.ch, c)
                }
            };
        }
        // SAFETY: c < C, so 4c + 3 < 4·C <= w.len() by the contract.
        let wv = unsafe {
            [
                *w.get_unchecked(4 * c),
                *w.get_unchecked(4 * c + 1),
                *w.get_unchecked(4 * c + 2),
                *w.get_unchecked(4 * c + 3),
            ]
        };
        let mut acc = mul_rn_f32(xs[0], wv[0]);
        acc = fma_rn_f32(xs[1], wv[1], acc);
        acc = fma_rn_f32(xs[2], wv[2], acc);
        acc = fma_rn_f32(xs[3], wv[3], acc);
        ok &= quad_finite(xs) & acc.is_finite();
        let s = silu(acc);
        vals[i] = s;
        sumsq += f64::from(mul_rn_f32(s, s));
    }
    let normed = hc < r.heads * (1 + r.steps);
    if normed {
        let mut acc = sumsq;
        acc += warp::shuffle_xor_f64(acc, 16);
        acc += warp::shuffle_xor_f64(acc, 8);
        acc += warp::shuffle_xor_f64(acc, 4);
        acc += warp::shuffle_xor_f64(acc, 2);
        acc += warp::shuffle_xor_f64(acc, 1);
        let sum = acc as f32;
        let fin = sum.is_finite();
        ok &= fin;
        let scale = if fin {
            1.0 / (sum + L2_EPS).sqrt()
        } else {
            f32::NAN
        };
        for i in 0usize..4 {
            cuda_device::thread::__unroll_config::<0>();
            vals[i] = mul_rn_f32(vals[i], scale);
            if hc < r.heads {
                vals[i] = mul_rn_f32(vals[i], Q_SCALE);
            }
        }
    }
    for i in 0usize..4 {
        cuda_device::thread::__unroll_config::<0>();
        let v = if contiguous { vals[i] } else { f32::NAN };
        // SAFETY: t < m and the channel < C, inside y (m·C values by the contract); one lane per
        // channel.
        unsafe { *y.add(t * r.ch + hc * HEAD + lane + 32 * i) = v };
    }
    if hc < r.heads && lane <= r.steps {
        let h = hc;
        let gates = r.ch + r.heads * GDP_V;
        if lane < r.steps {
            // SAFETY: the β logit of (h, lane) lies inside row t's row_width values; the output
            // (t, h, lane) inside beta (m·heads·steps values); one lane per (token, head, step).
            unsafe {
                let b = *x.get_unchecked(t * pitch + gates + h * r.steps + lane);
                let bt = sigmoid(b);
                let fin = b.is_finite() & bt.is_finite();
                ok &= fin;
                *beta.add((t * r.heads + h) * r.steps + lane) = if fin { bt } else { f32::NAN };
            }
        } else {
            // SAFETY: the decay logit of head h lies inside row t's row_width values, h < heads
            // inside dt_bias and ssm_a, (t, h) inside decay (m·heads values); one lane per
            // (token, head).
            unsafe {
                let a = *x.get_unchecked(t * pitch + gates + r.heads * r.steps + h);
                let (dt, sa) = (*dt_bias.get_unchecked(h), *ssm_a.get_unchecked(h));
                let mut g = mul_rn_f32(softplus(a + dt), sa);
                // A compare, not a max: a NaN `g` stays NaN.
                if g < floor {
                    g = floor;
                }
                let dc = expf_ik(g);
                let fin = quad_finite([a, dt, sa, g]) & dc.is_finite();
                ok &= fin;
                *decay.add(t * r.heads + h) = if fin { dc } else { f32::NAN };
            }
        }
    }
    ok
}

/// Warp `wi` of `gdp_conv_prep`: unit `wi / chunks` ([`unit_tokens`]) and chunk `wi % chunks` over
/// the unit's tokens, then the chunk's ring channels of the tokens it stores. A warp past
/// `units(m)·chunks` writes nothing.
///
/// # Safety
///
/// `gdp_conv_prep`'s launch contract, with the outputs and `ring` addressing the values it names;
/// `pos` holds positions in a row; this warp alone touches its `(token, chunk)` outputs and writes
/// its chunk of the slots [`unit_tokens`] gives its unit, which no other warp reads.
#[allow(
    clippy::too_many_arguments,
    reason = "the kernel entry's arguments, forwarded flat"
)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
#[inline(always)]
unsafe fn conv_warp(
    wi: usize,
    r: Row,
    (x, pitch, w): (&[f32], usize, &[f32]),
    gates: (&[f32], &[f32], f32),
    pos: &[u32],
    m: usize,
    fault: FaultSink,
    out: (*mut f32, *mut f32, *mut f32),
    ring: *mut f32,
) {
    let chunks = r.chunks();
    if wi >= units(m) * chunks {
        return; // warp-uniform
    }
    let lane = thread::threadIdx_x() as usize % 32;
    let u = wi / chunks;
    let hc = wi - u * chunks;
    let ((t0, t1), (s0, s1)) = unit_tokens(u, m);
    // SAFETY: pos holds m >= 1 words by the contract.
    let p0 = u64::from(unsafe { *pos.get_unchecked(0) });
    let mut ok = true;
    let mut t = t0;
    while t < t1 {
        // SAFETY: t < m <= pos.len().
        let p = unsafe { *pos.get_unchecked(t) };
        // SAFETY: t < m, hc < chunks, lane < 32; the contract's lengths; the ring is read only when
        // t < CONV_ROWS, at slots no other warp writes: none of the call's in a call of a unit a
        // token, else those this warp writes below, after these reads.
        ok &= unsafe {
            conv_token(
                r,
                (t, p as usize, u64::from(p) == p0 + t as u64),
                (hc, lane),
                (x, pitch, w),
                gates,
                ring,
                out,
            )
        };
        t += 1;
    }
    let mut t = s0;
    while t < s1 {
        // SAFETY: t < s1 <= m <= pos.len().
        let slot = unsafe { *pos.get_unchecked(t) } as usize % RING_ROWS;
        for i in 0usize..4 {
            cuda_device::thread::__unroll_config::<0>();
            let c = hc * HEAD + lane + 32 * i;
            // SAFETY: slot < RING_ROWS and c < C: inside the ring (RING_ROWS·C values) and row t
            // of x; channel c of the slot is this lane's alone, and no other warp reads it.
            unsafe { *ring.add(slot * r.ch + c) = *x.get_unchecked(t * pitch + c) };
        }
        t += 1;
    }
    if !ok {
        fault.raise(FaultSite::LinearConv);
    }
}

/// The token loop of head `blockIdx.x` (module doc).
///
/// # Safety
///
/// `gdp_delta`'s launch contract: the slices hold the lengths it names, `o`, `y`, `state` and
/// `rows` address the values it names and no other launch touches them; `lane` holds word
/// `lane_at`; `lanes >= 1`; `keep < m`; the block is [`DELTA_THREADS`] threads, and `part`, `gated` the block's shared
/// arrays of `NORM_ROWS·DELTA_WARPS` and `NORM_ROWS·GDP_V` f32s.
#[allow(
    clippy::too_many_arguments,
    reason = "the kernel entry's arguments, forwarded flat"
)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
#[inline(always)]
unsafe fn delta_head(
    r: Row,
    (qkv, beta, decay): (&[f32], &[f32], &[f32]),
    (x, pitch, gain, eps): (&[f32], usize, &[f32], f32),
    (lane_word, lane_at, lanes): (&[u32], u32, u32),
    (m, keep): (usize, usize),
    fault: FaultSink,
    (o, y, state, rows): (*mut f32, *mut f32, *mut f32, *mut f32),
    (part, gated): (*mut f32, *mut f32),
) {
    let tid = thread::threadIdx_x() as usize;
    let lane = tid % 32;
    let wp = tid / 32;
    let j = lane % LANES_PER_COLUMN;
    let h = thread::blockIdx_x() as usize;
    if h >= r.heads {
        return; // block-uniform
    }
    let col = wp * 4 + lane / LANES_PER_COLUMN;
    let out_w = r.heads * GDP_V;
    let z_at = r.ch + h * GDP_V + col;
    // SAFETY: lane_at < lane_word.len() by the contract.
    let word = unsafe { *lane_word.get_unchecked(lane_at as usize) };
    if word >= lanes && tid == 0 {
        fault.raise(FaultSite::DeltaLane);
    }
    let s_at = (((word % lanes) as usize * r.heads + h) * GDP_V + col) * HEAD;
    let (qkv_g, state_g) = (global_addr(qkv.as_ptr()), global_addr(state.cast_const()));
    // SAFETY: s_at + HEAD <= lanes·heads·64·HEAD, the column inside state, 16-byte aligned (the
    // launcher checks the base; the offset is a multiple of four floats). Read before this thread
    // writes the same sixteen keys back after the loop; no other thread touches them.
    let mut s = unsafe { lane_keys::<false>(state_g + 4 * s_at as u64, j) };
    let mut raised = (false, false);
    let mut t = 0usize;
    while t < m {
        let row = t * r.ch;
        // SAFETY: t·heads + h < m·heads <= decay.len().
        let dh = unsafe { *decay.get_unchecked(t * r.heads + h) };
        s = decay_row::<DECAY_HEAD>(s, [0.0f32; KEYS_PER_LANE], dh);
        let mut st = 0usize;
        while st < r.steps {
            // SAFETY: the key row (h, st) and the value (h, st, col) of token t lie inside qkv's
            // m·C values (16-byte aligned, a multiple of four floats from the base, written by no
            // launch while this one runs); (t, h, st) inside beta's m·heads·steps.
            let (k, vt, bt) = unsafe {
                (
                    lane_keys::<true>(qkv_g + 4 * (row + r.key(h, st)) as u64, j),
                    *qkv.get_unchecked(row + r.value(h, st) + col),
                    *beta.get_unchecked((t * r.heads + h) * r.steps + st),
                )
            };
            let u = mul_rn_f32(vt - column_sum(lane_dot(s, k)), bt);
            s = update_row(s, k, u);
            st += 1;
        }
        if t < keep {
            let r_at = ((t * r.heads + h) * GDP_V + col) * HEAD;
            for i in 0..KEYS_PER_LANE {
                cuda_device::thread::__unroll_config::<0>();
                // SAFETY: t < keep and (h, col) inside one lane's heads·64·HEAD values, so the
                // key lies inside rows' keep·heads·64·HEAD (the contract); written by this lane
                // alone, read by no launch while this one runs.
                unsafe { *rows.add(r_at + key_of(j, i)) = s[i] };
            }
        }
        // SAFETY: head h's query of token t, inside qkv as the keys above.
        let q = unsafe { lane_keys::<true>(qkv_g + 4 * (row + h * HEAD) as u64, j) };
        let ov = column_sum(lane_dot(s, q));
        if !ov.is_finite() && !raised.0 {
            fault.raise(FaultSite::LinearDelta);
            raised.0 = true;
        }
        if j == 0 {
            // SAFETY: (t, h, col) inside o's m·heads·64 values; one lane per (token, column).
            unsafe { *o.add(t * out_w + h * GDP_V + col) = ov };
        }
        // SAFETY: z of (t, h, col) lies inside row t's row_width values of x.
        let zt = unsafe { *x.get_unchecked(t * pitch + z_at) };
        let g = mul_rn_f32(ov, silu(zt));
        if !zt.is_finite() && !raised.1 {
            fault.raise(FaultSite::LinearGate);
            raised.1 = true;
        }
        let mut sq = mul_rn_f32(g, g);
        sq += warp::shuffle_xor_f32(sq, 8);
        sq += warp::shuffle_xor_f32(sq, 16);
        let i = t % NORM_ROWS;
        // SAFETY: i < NORM_ROWS, wp < DELTA_WARPS and col < 64: inside the block's shared arrays;
        // one lane per (row, warp) and per (row, column).
        unsafe {
            if lane == 0 {
                *part.add(i * DELTA_WARPS + wp) = sq;
            }
            if j == 0 {
                *gated.add(i * GDP_V + col) = g;
            }
        }
        if i == NORM_ROWS - 1 || t + 1 == m {
            // Block-uniform: every thread runs the same t and m.
            thread::sync_threads();
            if wp <= i {
                let tt = t - i + wp;
                let mut sum = if lane < DELTA_WARPS {
                    // SAFETY: wp <= i < NORM_ROWS and lane < 16: the warp sums of row wp,
                    // written before the barrier.
                    unsafe { *part.add(wp * DELTA_WARPS + lane) }
                } else {
                    0.0
                };
                sum += warp::shuffle_xor_f32(sum, 16);
                sum += warp::shuffle_xor_f32(sum, 8);
                sum += warp::shuffle_xor_f32(sum, 4);
                sum += warp::shuffle_xor_f32(sum, 2);
                sum += warp::shuffle_xor_f32(sum, 1);
                let mean = sum / GDP_V as f32;
                let scale = if mean.is_finite() {
                    1.0 / (mean + eps).sqrt()
                } else {
                    f32::NAN
                };
                let mut fin = mean.is_finite();
                for c in 0usize..2 {
                    cuda_device::thread::__unroll_config::<0>();
                    let cc = lane + 32 * c;
                    // SAFETY: row wp's gated value of column cc < 64, written before the
                    // barrier; h·64 + cc < heads·64 <= gain.len(); (tt, h, cc) inside y's
                    // m·heads·64 values, one lane per (token, column).
                    unsafe {
                        let gw = *gain.get_unchecked(h * GDP_V + cc);
                        fin &= gw.is_finite();
                        let v = mul_rn_f32(mul_rn_f32(*gated.add(wp * GDP_V + cc), scale), gw);
                        *y.add(tt * out_w + h * GDP_V + cc) = v;
                    }
                }
                if !fin && !raised.1 {
                    fault.raise(FaultSite::LinearGate);
                    raised.1 = true;
                }
            }
            // The next rows overwrite the shared arrays only after every warp read them.
            thread::sync_threads();
        }
        t += 1;
    }
    for i in 0..KEYS_PER_LANE {
        cuda_device::thread::__unroll_config::<0>();
        // SAFETY: the sixteen keys this lane read from `state` above, inside it by the contract;
        // each read and written by this one lane.
        unsafe { *state.add(s_at + key_of(j, i)) = s[i] };
    }
}

#[cuda_module]
mod gdp_kernels {
    use super::*;

    /// The conv and prep of `m` tokens (module doc). Warp `w = 4·block + warp` is unit `w / K`
    /// ([`unit_tokens`]) and 128-channel chunk `w % K`, `K = C / 128`: chunks below `heads` are queries,
    /// below `heads·(1 + steps)` keys, the rest values two to a chunk.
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
            m >= 1,
            heads >= 1,
            steps >= 1,
            steps <= 31,
            pitch >= heads * (128 + steps * 192) + heads * (64 + steps + 1),
            x.len() >= (m - 1) * pitch + heads * (128 + steps * 192) + heads * (64 + steps + 1),
            w.len() >= 4 * heads * (128 + steps * 192),
            dt_bias.len() >= heads,
            ssm_a.len() >= heads,
            pos.len() >= m,
            qkv.len() >= m * heads * (128 + steps * 192),
            beta.len() >= m * heads * steps,
            decay.len() >= m * heads,
            ring.len() >= 11 * heads * (128 + steps * 192)
        )
    )]
    pub fn gdp_conv_prep(
        x: &[f32],
        w: &[f32],
        dt_bias: &[f32],
        ssm_a: &[f32],
        pos: &[u32],
        floor: f32,
        pitch: u32,
        heads: u32,
        steps: u32,
        m: u32,
        fault: FaultSink,
        mut qkv: DisjointSlice<f32>,
        mut beta: DisjointSlice<f32>,
        mut decay: DisjointSlice<f32>,
        mut ring: DisjointSlice<f32>,
    ) {
        let wi = thread::blockIdx_x() as usize * 4 + thread::threadIdx_x() as usize / 32;
        let out = (qkv.as_mut_ptr(), beta.as_mut_ptr(), decay.as_mut_ptr());
        // SAFETY: the launch contract's lengths and block, forwarded; each warp writes its own
        // (token, chunk) outputs and its chunk of its unit's ring slots, which no other warp reads
        // (`unit_tokens`).
        unsafe {
            conv_warp(
                wi,
                Row::new(heads, steps),
                (x, pitch as usize, w),
                (dt_bias, ssm_a, floor),
                pos,
                m as usize,
                fault,
                out,
                ring.as_mut_ptr(),
            );
        }
    }

    /// The delta rule and gated norm of `m` tokens (module doc), on lane `lane[lane_at] mod
    /// lanes` of `state`, in place. Block `b` is head `b`.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(512)]
    #[launch_contract(
        domain = 1,
        block = (512, 1, 1),
        requires = (
            m >= 1,
            heads >= 1,
            steps >= 1,
            qkv.len() >= m * heads * (128 + steps * 192),
            beta.len() >= m * heads * steps,
            decay.len() >= m * heads,
            pitch >= heads * (128 + steps * 192) + heads * 64,
            x.len() >= (m - 1) * pitch + heads * (128 + steps * 192) + heads * 64,
            gain.len() >= heads * 64,
            lane.len() >= lane_at + 1,
            lanes >= 1,
            keep < m,
            o.len() >= m * heads * 64,
            y.len() >= m * heads * 64,
            state.len() >= lanes * heads * 8192,
            rows.len() >= keep * heads * 8192
        )
    )]
    pub fn gdp_delta(
        qkv: &[f32],
        beta: &[f32],
        decay: &[f32],
        x: &[f32],
        gain: &[f32],
        lane: &[u32],
        lane_at: u32,
        lanes: u32,
        eps: f32,
        pitch: u32,
        heads: u32,
        steps: u32,
        m: u32,
        keep: u32,
        fault: FaultSink,
        mut o: DisjointSlice<f32>,
        mut y: DisjointSlice<f32>,
        mut state: DisjointSlice<f32>,
        mut rows: DisjointSlice<f32>,
    ) {
        static mut PART: SharedArray<f32, { NORM_ROWS * DELTA_WARPS }> = SharedArray::UNINIT;
        static mut GATED: SharedArray<f32, { NORM_ROWS * GDP_V }> = SharedArray::UNINIT;
        // SAFETY: PART and GATED are this block's own shared allocations.
        let shared = unsafe {
            (
                SharedArray::as_raw_mut_ptr(&raw mut PART),
                SharedArray::as_raw_mut_ptr(&raw mut GATED),
            )
        };
        // SAFETY: the launch contract holds the lengths the body names, `lanes >= 1` and
        // `keep < m`; `o`, `y`, `state` and `rows` are this launch's own outputs, `state` read and
        // written in place by the thread that owns each key; the launcher checks the block width,
        // the grid and the vector bases.
        unsafe {
            delta_head(
                Row::new(heads, steps),
                (qkv, beta, decay),
                (x, pitch as usize, gain, eps),
                (lane, lane_at, lanes),
                (m as usize, keep as usize),
                fault,
                (
                    o.as_mut_ptr(),
                    y.as_mut_ptr(),
                    state.as_mut_ptr(),
                    rows.as_mut_ptr(),
                ),
                shared,
            );
        }
    }
}

/// [`GdpKernels::enqueue_conv_prep`]'s arguments: `m` rows of the joined in-projection `x`
/// (`pitch` values a token, module doc), the conv weights `[C][4]`, `dt_bias` and `ssm_a`
/// (`[heads]`, `ssm_a = −e^A_log`), the decay floor (`None`: no floor), the tokens' positions
/// (each the one before it plus one), and the outputs: the conv's `qkv` (`[m][C]`), β (`[m][heads·steps]`), decay (`[m][heads]`)
/// and the ring (`[RING_ROWS][C]`), read and written in place.
pub struct GdpConvArgs<'a> {
    pub shape: GdpShape,
    pub m: usize,
    pub x: &'a DeviceBuffer<f32>,
    pub pitch: usize,
    pub conv_w: &'a DeviceBuffer<f32>,
    pub dt_bias: &'a DeviceBuffer<f32>,
    pub ssm_a: &'a DeviceBuffer<f32>,
    pub floor: Option<f32>,
    pub pos: &'a DeviceBuffer<u32>,
    pub fault: FaultSink,
    pub qkv: &'a mut DeviceBuffer<f32>,
    pub beta: &'a mut DeviceBuffer<f32>,
    pub decay: &'a mut DeviceBuffer<f32>,
    pub ring: &'a mut DeviceBuffer<f32>,
}

/// [`GdpKernels::enqueue_delta`]'s arguments: the conv's outputs (`qkv`, β, decay, as
/// [`GdpConvArgs`] leaves them), the in-projection rows `x` again for `z`, the norm's gain
/// (`[heads·64]`) and epsilon, the lane word `lane[lane_at]`, and the outputs `o` (the delta
/// rule's, `[m][heads·64]`), `y` (the gated norm's, `W_o`'s input), the state
/// (`[lanes][heads][64][HEAD]`), whose lane the call reads and overwrites, and the row states of
/// the first `keep` tokens (`[keep][heads][64][HEAD]`, module doc; `keep` 0 writes none of
/// `rows`, which may then be any buffer).
pub struct GdpDeltaArgs<'a> {
    pub shape: GdpShape,
    pub m: usize,
    pub qkv: &'a DeviceBuffer<f32>,
    pub beta: &'a DeviceBuffer<f32>,
    pub decay: &'a DeviceBuffer<f32>,
    pub x: &'a DeviceBuffer<f32>,
    pub pitch: usize,
    pub gain: &'a DeviceBuffer<f32>,
    pub eps: f32,
    pub lane: &'a DeviceBuffer<u32>,
    pub lane_at: usize,
    pub lanes: usize,
    pub fault: FaultSink,
    pub o: &'a mut DeviceBuffer<f32>,
    pub y: &'a mut DeviceBuffer<f32>,
    pub state: &'a mut DeviceBuffer<f32>,
    pub keep: usize,
    pub rows: &'a mut DeviceBuffer<f32>,
}

/// The loaded module. Owns no stream: each enqueue takes the engine stream.
pub struct GdpKernels {
    module: gdp_kernels::LoadedModule,
    /// A long call's recurrence ([`crate::gdp_bulk`]).
    bulk: gdp_bulk::kernels::LoadedModule,
}

/// Refuse by name a buffer shorter than the call reads or writes.
fn check_lens(what: &'static str, lens: &[(&'static str, usize, usize)]) -> Result<(), GpuError> {
    match lens.iter().find(|(_, got, need)| got < need) {
        Some((name, got, need)) => Err(GpuError::shape(
            what,
            format!("{name}.len() {got} < {need}"),
        )),
        None => Ok(()),
    }
}

/// The widths both launches check: the shape, `m >= 1` and `pitch` at least a row.
fn check_call(what: &'static str, shape: GdpShape, m: usize, pitch: usize) -> Result<(), GpuError> {
    shape.check(what)?;
    if m == 0 {
        return Err(GpuError::shape(what, "need m >= 1, got m=0".to_owned()));
    }
    if pitch < shape.row_width() {
        return Err(GpuError::shape(
            what,
            format!(
                "pitch {pitch} < the in-projection row of {} values",
                shape.row_width()
            ),
        ));
    }
    Ok(())
}

impl GdpKernels {
    /// Load this file's device bundle into `ctx`. Load-time only.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<GdpKernels, GpuError> {
        // SAFETY: this package owns the embedded device bundle produced for the module above;
        // the launcher checks its launch contract.
        let module = unsafe { bloomery_gpu::shared_module!(gdp_kernels, ctx)? };
        use gdp_bulk::kernels as bulk_kernels;
        // SAFETY: as above, for `gdp_bulk`'s module.
        let bulk = unsafe { bloomery_gpu::shared_module!(bulk_kernels, ctx)? };
        Ok(GdpKernels { module, bulk })
    }

    /// Enqueue the conv and prep of `args.m` tokens: `⌈units(m)·C/128 / 4⌉` blocks of 128
    /// threads. Asynchronous, allocation-free, capturable.
    pub fn enqueue_conv_prep(
        &self,
        stream: &CudaStream,
        args: GdpConvArgs<'_>,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "GdpKernels::enqueue_conv_prep";
        let GdpConvArgs {
            shape,
            m,
            x,
            pitch,
            conv_w,
            dt_bias,
            ssm_a,
            floor,
            pos,
            fault,
            qkv,
            beta,
            decay,
            ring,
        } = args;
        check_call(WHAT, shape, m, pitch)?;
        let floor = match floor {
            None => f32::NEG_INFINITY,
            Some(f) if f.is_finite() && f <= 0.0 => f,
            Some(f) => {
                return Err(GpuError::shape(
                    WHAT,
                    format!("decay floor {f} is not a finite number at or below zero"),
                ));
            }
        };
        let ch = shape.channels();
        check_lens(
            WHAT,
            &[
                ("x", x.len(), (m - 1) * pitch + shape.row_width()),
                ("conv_w", conv_w.len(), CONV_TAPS * ch),
                ("dt_bias", dt_bias.len(), shape.heads),
                ("ssm_a", ssm_a.len(), shape.heads),
                ("pos", pos.len(), m),
                ("qkv", qkv.len(), m * ch),
                ("beta", beta.len(), m * shape.betas()),
                ("decay", decay.len(), m * shape.heads),
                ("ring", ring.len(), shape.ring_len()),
            ],
        )?;
        let grid = launch_u32(WHAT, "grid", (units(m) * ch / HEAD).div_ceil(4))?;
        let cfg = LaunchConfig1D::new(grid, CONV_THREADS, 0);
        let prep = self.module.prepare_gdp_conv_prep(cfg)?;
        self.module.gdp_conv_prep(
            stream,
            &prep,
            x,
            conv_w,
            dt_bias,
            ssm_a,
            pos,
            floor,
            launch_u32(WHAT, "pitch", pitch)?,
            launch_u32(WHAT, "heads", shape.heads)?,
            launch_u32(WHAT, "steps", shape.steps)?,
            launch_u32(WHAT, "m", m)?,
            fault,
            qkv,
            beta,
            decay,
            ring,
        )?;
        Ok(())
    }

    /// Enqueue the delta rule and gated norm of `args.m` tokens: `heads` blocks of
    /// [`DELTA_THREADS`] threads, the state read and written in place, the first `keep` tokens'
    /// states stored into `rows`; a call of [`gdp_bulk::MIN_TOKENS`] tokens or more that keeps none
    /// runs [`gdp_bulk`]'s two launches, to the same bits. Refuses `lanes` other than 1 and `keep >= m` (but `keep` 0) by
    /// name. Asynchronous, allocation-free, capturable.
    pub fn enqueue_delta(
        &self,
        stream: &CudaStream,
        args: GdpDeltaArgs<'_>,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "GdpKernels::enqueue_delta";
        let GdpDeltaArgs {
            shape,
            m,
            qkv,
            beta,
            decay,
            x,
            pitch,
            gain,
            eps,
            lane,
            lane_at,
            lanes,
            fault,
            o,
            y,
            state,
            keep,
            rows,
        } = args;
        check_call(WHAT, shape, m, pitch)?;
        if keep >= m {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "keep={keep} row states of a call of m={m} tokens: the last token's state is \
                     the lane itself, so keep < m"
                ),
            ));
        }
        if lanes != 1 {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "lanes={lanes}: only one state lane is built; a verify keeps its rows' \
                     states in `rows` (`keep`) instead"
                ),
            ));
        }
        if !(eps.is_finite() && eps > 0.0) {
            return Err(GpuError::shape(
                WHAT,
                format!("norm eps {eps} is not a positive finite number"),
            ));
        }
        let out = shape.out_width();
        check_lens(
            WHAT,
            &[
                ("qkv", qkv.len(), m * shape.channels()),
                ("beta", beta.len(), m * shape.betas()),
                ("decay", decay.len(), m * shape.heads),
                ("x", x.len(), (m - 1) * pitch + shape.row_width()),
                ("gain", gain.len(), out),
                ("lane", lane.len(), lane_at + 1),
                ("o", o.len(), m * out),
                ("y", y.len(), m * out),
                ("state", state.len(), lanes * shape.state_len()),
                ("rows", rows.len(), keep * shape.state_len()),
            ],
        )?;
        check_alignment::<U32x4, _>(WHAT, "qkv", qkv)?;
        check_alignment::<U32x4, _>(WHAT, "state", state)?;
        if m >= gdp_bulk::MIN_TOKENS
            && keep == 0
            && shape.steps == gdp_bulk::STEPS
            && pitch.is_multiple_of(4)
        {
            check_alignment::<U32x4, _>(WHAT, "x", x)?;
            check_alignment::<U32x4, _>(WHAT, "y", y)?;
            let (heads, m) = (
                launch_u32(WHAT, "heads", shape.heads)?,
                launch_u32(WHAT, "m", m)?,
            );
            let cfg = LaunchConfig1D::new(2 * heads, gdp_bulk::THREADS, 0);
            let prep = self.bulk.prepare_gdp_delta_bulk(cfg)?;
            self.bulk.gdp_delta_bulk(
                stream,
                &prep,
                qkv,
                beta,
                decay,
                x,
                lane,
                launch_u32(WHAT, "lane_at", lane_at)?,
                launch_u32(WHAT, "lanes", lanes)?,
                launch_u32(WHAT, "pitch", pitch)?,
                heads,
                m,
                fault,
                o,
                y,
                state,
            )?;
            let pairs = m as usize * shape.heads;
            let cfg = LaunchConfig1D::new(
                launch_u32(WHAT, "norm grid", pairs.div_ceil(gdp_bulk::NORM_PAIRS))?,
                gdp_bulk::THREADS,
                0,
            );
            let prep = self.bulk.prepare_gdp_norm_bulk(cfg)?;
            self.bulk
                .gdp_norm_bulk(stream, &prep, gain, eps, heads, m, fault, y)?;
            return Ok(());
        }
        let cfg = LaunchConfig1D::new(launch_u32(WHAT, "heads", shape.heads)?, DELTA_THREADS, 0);
        let prep = self.module.prepare_gdp_delta(cfg)?;
        self.module.gdp_delta(
            stream,
            &prep,
            qkv,
            beta,
            decay,
            x,
            gain,
            lane,
            launch_u32(WHAT, "lane_at", lane_at)?,
            launch_u32(WHAT, "lanes", lanes)?,
            eps,
            launch_u32(WHAT, "pitch", pitch)?,
            launch_u32(WHAT, "heads", shape.heads)?,
            launch_u32(WHAT, "steps", shape.steps)?,
            launch_u32(WHAT, "m", m)?,
            launch_u32(WHAT, "keep", keep)?,
            fault,
            o,
            y,
            state,
            rows,
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{CONV_ROWS, RING_ROWS, unit_tokens, units};

    /// At every call length the units convolve each token once, write the slots of the call's last
    /// [`RING_ROWS`] tokens once each, name no token past the call, and read no slot another unit
    /// writes: the entry orders nothing between its warps.
    ///
    /// Mutants: a unit a token at one more token than the ring leaves room for; the units of a call
    /// counted as `max(m, 3) - 2`.
    #[test]
    fn a_calls_units_take_each_token_once_and_share_no_ring_slot() {
        for m in 1..=3 * RING_ROWS {
            let (mut conv, mut stored) = (vec![0u32; m], vec![0u32; m]);
            let (mut read, mut written) = (Vec::new(), Vec::new());
            for u in 0..units(m) {
                let ((t0, t1), (s0, s1)) = unit_tokens(u, m);
                assert!(
                    t1 <= m && s1 <= m,
                    "m {m}: unit {u} names a token past the call"
                );
                (t0..t1).for_each(|t| conv[t] += 1);
                (s0..s1).for_each(|t| stored[t] += 1);
                // Token t reads the three positions before it: those before the call from the ring.
                read.extend(
                    (t0..t1.min(CONV_ROWS))
                        .flat_map(|t| (t + 1..=CONV_ROWS).map(move |d| (u, RING_ROWS + t - d))),
                );
                written.extend((s0..s1).map(|t| (u, RING_ROWS + t)));
            }
            assert!(
                conv.iter().all(|&n| n == 1),
                "m {m}: tokens convolved {conv:?}"
            );
            let kept = m.saturating_sub(RING_ROWS);
            for (t, &n) in stored.iter().enumerate() {
                assert_eq!(n, u32::from(t >= kept), "m {m}: token {t}'s ring slot");
            }
            for (a, r) in &read {
                for (b, w) in &written {
                    assert!(
                        a == b || r % RING_ROWS != w % RING_ROWS,
                        "m {m}: unit {a} reads a slot unit {b} writes"
                    );
                }
            }
        }
    }
}
