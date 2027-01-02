//! The recurrent delta step of a linear-attention layer over `m` tokens,
//! one launch per call: decode is `m = 1`, a prompt runs its tokens through
//! the same loop with the state held in registers, read once and written
//! once, in place. A GDN prompt can take the prompt form instead, three
//! launches over chunks of 16 tokens with a carry beside the state (the
//! last paragraphs).
//!
//! The state has `lanes` lanes (a load parameter); the lane a call reads is
//! the device word `lane[lane_at]` (the body's parameter image), never a
//! launch argument, so one captured graph serves every step. With one lane
//! the call writes the state after its last token back into the lane it
//! read. A word at or past `lanes` raises [`FaultSite::DeltaLane`] and the
//! call reads and writes lane `word mod lanes`. `gdn_delta` and `kda_delta`
//! take one lane; the launcher refuses more by name.
//!
//! `gdn_delta_lanes` is `gdn_delta` over `lanes` lanes with a stamp a lane —
//! the position the lane's state stands at, the count of tokens it has
//! absorbed. It reads lane `c = word mod lanes`; block 0's thread 0 raises
//! [`FaultSite::DeltaStamp`] when `stamp[c]` is not the call's first
//! position `pos[0]`, so a lane never written (its stamp [`NEVER`]) or one a
//! commit did not leave there is never read as a state. In place mode it
//! writes the state after its last token back into lane `c`, stamped
//! `pos[0] + m`; in row mode (a verify, `m <= lanes`) it writes the state
//! after token `j` into lane `(c + j) mod lanes`, stamped `pos[0] + j + 1`,
//! so a host that keeps `k` of the rows moves the word to `(c + k − 1) mod
//! lanes` and copies nothing. Each token's `o` and each state are the bits
//! `gdn_delta` writes: the loop is its loop, the stores placed per row.
//!
//! A GDN verify can instead use [`DeltaKernels::enqueue_delta_recovery`],
//! in row mode `gdn_delta_verify` ([`super::delta_verify`]).
//! Row mode leaves the committed state and stamps untouched and records each
//! row's key, rounded update scalar and head decay in the store's record, a
//! buffer beside the state ([`recovery_record_len`]). An accepted prefix is
//! replayed from the committed state using the same rounded decay and fused
//! update, without recomputing its dot products or outputs. Its last row's
//! lane receives the only full state store and its stamp; with one lane that
//! is the committed lane itself. A discarded verify leaves its committed
//! state intact. Both calls first fold the same prompt carry.
//! [`DeltaKernels::enqueue_delta_seqs`] runs the step of several sequences in
//! one launch, each over its own rows, lane word and state (`crate::seq_rows`):
//! `gdn_delta_lanes_seqs`
//! in place over each sequence's stamped lane after its carry, and
//! `gdn_delta_recovery_seqs` a verify recorded into each sequence's record
//! after its carry.
//!
//! `kda_delta_lanes` is `kda_delta` over stamped lanes by the same rule, with
//! one more launch value, the row base `row`: the call's first token is row
//! `row` of a verify whose rows before it an earlier launch of the same verify
//! ran, one launch a row. It reads the lane the row before it wrote — lane
//! [`read_lane`]`(c, row)`, `c` itself for row 0 — checks that lane's stamp
//! against `pos[0]`, and in row mode writes the state after token `j` into
//! lane [`row_lane`]`(c, row + j)`: the lanes a one-launch verify of the same
//! rows writes, so the commit rule is the one above. A verify of one token a
//! row writes row 0 in place and row `r` into lane `c + r`; the one-token step
//! and a prompt batch are row 0 in place. In place mode takes row 0 only, and
//! row mode `row + m <= lanes`; the launcher refuses anything else by name.
//!
//! Geometry: a warp owns four value columns of one head, eight lanes per
//! column; lane `j` of a column holds its [`KEYS_PER_LANE`] keys
//! `32·r + 4·j + c` (`r, c = 0..4`, in `(r, c)` order). Four warps per block,
//! eight blocks per head, `8·n_v` blocks. There is no shared memory and no
//! barrier: a column's two dot products are a lane's own sums, then a
//! butterfly over its eight lanes.
//!
//! Two entries share each body: `gdn_delta` and `gdn_delta_lanes`, one decay
//! per value head (Gated DeltaNet), and `kda_delta` and `kda_delta_lanes`,
//! one per (value head, key channel) (Kimi Delta Attention), read
//! `[m][n_v][HEAD]` by the lane's own sixteen keys.
//!
//! Numeric contract (the host rules [`delta_host`] and [`kda_delta_host`]
//! are this list), per token and column:
//! - `S'ᵢ = decayᵢ·Sᵢ`, each rounded (`decayᵢ` the head's one decay, or key
//!   `i`'s);
//! - a dot `Σᵢ Aᵢ·Bᵢ` (first `S'ᵀk`, then `Sᵀq`): lane `j` forms four
//!   partials `p_c = A(0,c)·B(0,c)` rounded, then `p_c = fma(A(r,c), B(r,c),
//!   p_c)` for `r = 1, 2, 3`, and its sum `(p₀ + p₁) + (p₂ + p₃)`; the eight
//!   lane sums by the xor butterfly (4, 2, 1);
//! - `u = (v − S'ᵀk)·β`, each rounded;
//! - `Sᵢ = fma(kᵢ, u, S'ᵢ)`;
//! - `o = Sᵀq` with the conv's `q` (already scaled by `1/√HEAD`).
//!
//! No silent failure: the kernel checks one value per token and column, `o`.
//! A non-finite input reaches it (a NaN or infinite k, v, β or decay makes
//! `u` or `S'` non-finite, and a non-finite q makes the dot so), and so does
//! any state element that stops being finite: `Sᵢ·qᵢ` is infinite or NaN
//! whatever `qᵢ` is (`∞·0` is NaN). A non-finite `o` raises
//! [`FaultSite::LinearDelta`] once per lane and is written as it is.
//!
//! The prompt form ([`DeltaKernels::enqueue_delta_prompt`]) runs an
//! in-place call as the chunked delta rule over chunks of
//! [`CHUNK_ROWS`](super::CHUNK_ROWS) tokens, its products on BF16 tensor
//! cores with f32 accumulation. In a chunk that starts from the state `S`,
//! with `Dₜ` the product of the chunk's decays up to row `t` and `A[t][j] =
//! βₜ·(Dₜ/Dⱼ)·kₜ·kⱼ` for `j < t`:
//! - the solved rows `u = (I + A)⁻¹·r`, `rₜ = βₜ·(vₜ − Dₜ·Sᵀkₜ)`;
//! - `oₜ = Dₜ·Sᵀqₜ + Σ_{j ≤ t} (Dₜ/Dⱼ)·(qₜ·kⱼ)·uⱼ`;
//! - the state after it `D·S + Σⱼ (D/Dⱼ)·kⱼ·uⱼᵀ`, `D` the last row's.
//!
//! `gdn_chunk_prepare`, one block a (chunk, value head), all chunks at once,
//! writes a record of `work` from the chunk's own rows: the inverse (by
//! forward substitution in f32), the causal product
//! `(Dₜ/Dⱼ)·qₜ·kⱼ` (`j ≤ t`) and the decays. `gdn_delta_prepared`, two blocks
//! a value head of 64 columns each, walks the chunks in order with its
//! columns' state in f32 registers, read once and written once, under
//! `gdn_delta_lanes`'s lane and stamp rules. Each F32 operand is three BF16
//! parts, its high part and the BF16 of each remainder in turn
//! ([`chunk_plane`]), so the parts hold all of its 24 bits. A product takes
//! the six terms down to `2⁻¹⁶` of it ([`SPLIT_TERMS`]), the smallest first
//! (`Sᵀk` and `Sᵀq` the same within each eight keys). The chunk's
//! `Dₜ·Sᵀqₜ` and `D·S` join the products' smaller terms in one f32 rounding
//! and seed the high parts' term ([`split_mma`]), so a sum the one-token
//! rule keeps finite stays finite while the terms cancel against them, and
//! only the high term's sum aligns to the seed. The sum order differs from
//! `gdn_delta_lanes`: `gate_linear`'s `prompt` clause holds `o` and the
//! state within a band of [`delta_host`]. A non-finite `o`
//! or state value raises [`FaultSite::LinearDelta`] once per thread; a
//! non-finite `v` reaches its column of `o` from its chunk's first row on
//! (the tensor cores' `0·∞`) and that column of the state.
//!
//! The second launch has a twin, `gdn_delta_staged` ([`super::delta_staged`]):
//! the same walk over the same records, half its warps staging the chunk
//! ahead and the state's products in 8-bit digits. [`PROMPT_WALK`] picks one;
//! both are held to the same clauses.
//!
//! Carry. A token's bits do not depend on the calls a prompt is cut into: a
//! prompt's chunks start at the multiples of
//! [`CHUNK_ROWS`](super::CHUNK_ROWS) from the position its rows began at,
//! and row `t` of a chunk reads only the state
//! the chunk starts from and the chunk's rows up to `t` (the masked terms
//! and the padding are exact zeros, and every product keeps its shape). A
//! call that ends inside a chunk leaves the state the chunk starts from in
//! the lane, stamped at the call's end, and the chunk's rows in the store's
//! carry ([`LinearShape::carry_len`]); a call that keeps its last chunk
//! (`keep`) leaves it so when the call's last row completes it, so a point
//! one row short of the call's end is the lane and the carry less that row
//! (`runtime::prompt::CallEnd::Close`). The carry is [`CARRY_HEAD`] words (the rows'
//! count and the position after them), then up to [`CARRY_ROWS`] rows of
//! the conv's key and value heads, then their β and decays. A call from
//! that position takes the carried rows first. The prompt form runs them
//! through the chunk again, writing the outputs of its own rows only, and
//! completes the chunk; its third launch, `gdn_carry_keep`, then writes the
//! carry the call leaves. `gdn_delta_lanes` (a step, a pass, a verify's row
//! 0) runs them through its loop first, writing no output for them. A
//! carry that stands at another position holds no rows for the call, so a
//! call after any other writer of the lane starts a chunk of its own. The
//! carry moves with the lane wherever a state is copied.

use super::delta_staged::{STAGED_BLOCK, staged_kernels};
use super::delta_verify::{DeltaVerifyArgs, DeltaVerifyKernels};
use super::{
    BLOCK, CARRY_HEAD, CARRY_ROWS, CHUNK_ROWS as CHUNK, DECAY_HEAD, DECAY_KEY, HEAD, KHeadMap,
    LinearShape,
};
use crate::GpuError;
use crate::cores::global_addr;
use crate::fault::{FaultSink, FaultSite, quad_finite};
use crate::launch_u32;
use crate::seq_rows::{SEQ_WORDS, SeqRows};
use crate::tensor::check_alignment;
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::convert::cvt_bf16x2_f32 as chunk_pair;
use cuda_device::float::{fma_rn_f32, mul_rn_f32};
use cuda_device::vector::U32x4;
use cuda_device::{
    DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, ptx_asm, thread, warp,
};
use cuda_host::cuda_module;
use std::ops::Range;
use std::sync::Arc;

/// Lanes that share one value column.
pub const LANES_PER_COLUMN: usize = 8;

/// Keys each lane holds: `HEAD / LANES_PER_COLUMN`.
pub const KEYS_PER_LANE: usize = HEAD / LANES_PER_COLUMN;

/// Value columns per block: four warps of four columns.
pub(super) const COLUMNS_PER_BLOCK: usize = 16;

const _: () =
    assert!(HEAD == 128 && KEYS_PER_LANE == 16 && BLOCK as usize == 32 * COLUMNS_PER_BLOCK / 4);

/// Key index of lane `j`'s value `4·r + c` of a column: `32·r + 4·j + c`.
#[inline(always)]
#[must_use]
pub fn key_of(j: usize, i: usize) -> usize {
    32 * (i / 4) + 4 * j + (i % 4)
}

/// One lane's sum of `Σ a[i]·b[i]` over its sixteen values (module doc).
#[inline(always)]
pub fn lane_dot(a: [f32; KEYS_PER_LANE], b: [f32; KEYS_PER_LANE]) -> f32 {
    let mut p = [
        mul_rn_f32(a[0], b[0]),
        mul_rn_f32(a[1], b[1]),
        mul_rn_f32(a[2], b[2]),
        mul_rn_f32(a[3], b[3]),
    ];
    for i in 4..KEYS_PER_LANE {
        cuda_device::thread::__unroll_config::<0>();
        p[i % 4] = fma_rn_f32(a[i], b[i], p[i % 4]);
    }
    (p[0] + p[1]) + (p[2] + p[3])
}

/// Four f32 at global address `g` in one 128-bit load: the load width the
/// lane's four consecutive keys allow, where four scalar reads cost four
/// instructions. `NC` takes the read-only data path, for memory no thread
/// writes while the kernel runs; the state, which the kernel writes back in
/// place, takes the coherent one.
///
/// # Safety
///
/// `g` is 16-byte aligned and addresses four f32 of global memory; with
/// `NC`, memory no thread writes while the kernel runs.
#[inline(always)]
pub(super) unsafe fn ld4<const NC: bool>(g: u64) -> [f32; 4] {
    let (a, b, c, d): (f32, f32, f32, f32);
    // SAFETY: the caller's contract.
    unsafe {
        if NC {
            ptx_asm!(
                "ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];",
                out("=f") a,
                out("=f") b,
                out("=f") c,
                out("=f") d,
                in("l") g,
            );
        } else {
            ptx_asm!(
                "ld.global.v4.f32 {%0, %1, %2, %3}, [%4];",
                out("=f") a,
                out("=f") b,
                out("=f") c,
                out("=f") d,
                in("l") g,
            );
        }
    }
    [a, b, c, d]
}

/// One f32 at global address `g`, through the read-only data path.
///
/// # Safety
///
/// `g` is 4-byte aligned and addresses an f32 of global memory no thread
/// writes while the kernel runs.
#[inline(always)]
pub(super) unsafe fn ld1(g: u64) -> f32 {
    let v: f32;
    // SAFETY: the caller's contract.
    unsafe {
        ptx_asm!("ld.global.nc.f32 %0, [%1];", out("=f") v, in("l") g);
    }
    v
}

/// Lane `j`'s sixteen keys of the `HEAD`-value vector at global address
/// `g`: four 128-bit loads at `32·r + 4·j`, through [`ld4::<NC>`].
///
/// # Safety
///
/// `g` is 16-byte aligned and addresses `HEAD` f32 of global memory, with
/// `NC` memory no thread writes while the kernel runs; `j <
/// LANES_PER_COLUMN`.
#[inline(always)]
pub unsafe fn lane_keys<const NC: bool>(g: u64, j: usize) -> [f32; KEYS_PER_LANE] {
    let mut v = [0.0f32; KEYS_PER_LANE];
    for r in 0usize..4 {
        cuda_device::thread::__unroll_config::<0>();
        // SAFETY: 32·r + 4·j + 3 < HEAD and a multiple of four floats from
        // an aligned base, by the fn's contract.
        let w = unsafe { ld4::<NC>(g + 4 * (32 * r + 4 * j) as u64) };
        v[4 * r] = w[0];
        v[4 * r + 1] = w[1];
        v[4 * r + 2] = w[2];
        v[4 * r + 3] = w[3];
    }
    v
}

/// The eight lanes of a column summed by the xor butterfly; every lane of
/// the column ends with the same bits.
#[inline(always)]
pub fn column_sum(x: f32) -> f32 {
    let mut s = x;
    s += warp::shuffle_xor_f32(s, 4);
    s += warp::shuffle_xor_f32(s, 2);
    s += warp::shuffle_xor_f32(s, 1);
    s
}

/// One token's update of a lane's sixteen keys (module doc, the first four
/// items): each key decayed (by `dh`, the head's decay, for
/// `DECAY_HEAD`, else by its own `dk`), then `u = (v − S'ᵀk)·β` and `S =
/// fma(k, u, S')`.
#[inline(always)]
pub(super) fn rule_row<const DECAY: u32>(
    s: [f32; KEYS_PER_LANE],
    k: [f32; KEYS_PER_LANE],
    dk: [f32; KEYS_PER_LANE],
    dh: f32,
    (v, b): (f32, f32),
) -> [f32; KEYS_PER_LANE] {
    rule_update::<DECAY>(s, k, dk, dh, (v, b)).0
}

#[inline(always)]
pub(super) fn rule_update<const DECAY: u32>(
    s: [f32; KEYS_PER_LANE],
    k: [f32; KEYS_PER_LANE],
    dk: [f32; KEYS_PER_LANE],
    dh: f32,
    (v, b): (f32, f32),
) -> ([f32; KEYS_PER_LANE], f32) {
    let s = decay_row::<DECAY>(s, dk, dh);
    let u = mul_rn_f32(v - column_sum(lane_dot(s, k)), b);
    (update_row(s, k, u), u)
}

#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
pub fn decay_row<const DECAY: u32>(
    mut s: [f32; KEYS_PER_LANE],
    dk: [f32; KEYS_PER_LANE],
    dh: f32,
) -> [f32; KEYS_PER_LANE] {
    for i in 0..KEYS_PER_LANE {
        cuda_device::thread::__unroll_config::<0>();
        s[i] = mul_rn_f32(s[i], if DECAY == DECAY_HEAD { dh } else { dk[i] });
    }
    s
}

#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
pub fn update_row(
    mut s: [f32; KEYS_PER_LANE],
    k: [f32; KEYS_PER_LANE],
    u: f32,
) -> [f32; KEYS_PER_LANE] {
    for i in 0..KEYS_PER_LANE {
        cuda_device::thread::__unroll_config::<0>();
        s[i] = fma_rn_f32(k[i], u, s[i]);
    }
    s
}

/// The loop of block `b`, for either decay granularity (`DECAY` is
/// [`DECAY_HEAD`], `gdn_delta`, or [`DECAY_KEY`], `kda_delta`).
///
/// # Safety
///
/// The slices hold the lengths `gdn_delta`'s launch contract names, with
/// `decay` `m·n_v` long for [`DECAY_HEAD`] and `m·n_v·HEAD` for
/// [`DECAY_KEY`]; `o` and `state` address `m·n_v·HEAD` and
/// `lanes·n_v·HEAD·HEAD` writable f32s that no other launch touches; `lane`
/// holds word `lane_at`; `lanes >= 1`; `n_k >= 1` divides `n_v`; the block is
/// 128 threads and the grid `8·n_v` blocks.
#[allow(
    clippy::too_many_arguments,
    reason = "the kernel entry's arguments, forwarded flat"
)]
#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
unsafe fn delta_body<const DECAY: u32>(
    b: usize,
    qkv: &[f32],
    beta: &[f32],
    decay: &[f32],
    lane_word: &[u32],
    lane_at: u32,
    lanes: u32,
    n_k: u32,
    n_v: u32,
    grouped: u32,
    m: u32,
    fault: FaultSink,
    o: *mut f32,
    state: *mut f32,
) {
    let tid = thread::threadIdx_x() as usize;
    let lane = tid % 32;
    let j = lane % LANES_PER_COLUMN;
    let blocks_per_head = HEAD / COLUMNS_PER_BLOCK;
    let h = b / blocks_per_head;
    let (n_k, n_v, m) = (n_k as usize, n_v as usize, m as usize);
    if h >= n_v {
        return; // block-uniform
    }
    let col = (b % blocks_per_head) * COLUMNS_PER_BLOCK + (tid / 32) * 4 + lane / LANES_PER_COLUMN;
    let kh = if grouped != 0 {
        h / (n_v / n_k)
    } else {
        h % n_k
    };
    let ch = (2 * n_k + n_v) * HEAD;
    let q_at = kh * HEAD;
    let k_at = (n_k + kh) * HEAD;
    let v_at = 2 * n_k * HEAD + h * HEAD + col;
    // SAFETY: lane_at < lane_word.len() by the contract.
    let word = unsafe { *lane_word.get_unchecked(lane_at as usize) };
    if word >= lanes && tid == 0 {
        fault.raise(FaultSite::DeltaLane);
    }
    let s_at = (((word % lanes) as usize * n_v + h) * HEAD + col) * HEAD;

    // SAFETY: the rows read below are inside qkv (m·ch values, which no
    // launch writes while this one runs) and state (lanes·n_v·HEAD·HEAD, as
    // `word % lanes < lanes`) by the contract, 16-byte aligned (device
    // allocations are, and every offset is a multiple of four floats). The
    // state is read before this thread writes the same sixteen keys back
    // after the loop, and no other thread touches them, so the coherent
    // load reads what the previous launch wrote.
    let (qkv_g, state_g) = (global_addr(qkv.as_ptr()), global_addr(state.cast_const()));
    // SAFETY: s_at + HEAD <= lanes·n_v·HEAD·HEAD, the column inside state.
    let mut s = unsafe { lane_keys::<false>(state_g + 4 * s_at as u64, j) };
    let mut raised = false;
    let mut t = 0usize;
    while t < m {
        let row = t * ch;
        // SAFETY: row + k_at + HEAD <= t·ch + 2·n_k·HEAD <= m·ch and row +
        // q_at + HEAD <= row + n_k·HEAD: whole heads inside qkv.
        let (k, q) = unsafe {
            (
                lane_keys::<true>(qkv_g + 4 * (row + k_at) as u64, j),
                lane_keys::<true>(qkv_g + 4 * (row + q_at) as u64, j),
            )
        };
        let dk = if DECAY == DECAY_HEAD {
            [0.0f32; KEYS_PER_LANE]
        } else {
            // SAFETY: the per-key decay row (t·n_v + h)·HEAD .. + HEAD is
            // inside decay's m·n_v·HEAD values for DECAY_KEY, a multiple of
            // four floats from an aligned base, and no launch writes it
            // while this one runs.
            unsafe {
                lane_keys::<true>(
                    global_addr(decay.as_ptr()) + 4 * ((t * n_v + h) * HEAD) as u64,
                    j,
                )
            }
        };
        // SAFETY: row + v_at < row + ch <= m·ch; t·n_v + h < m·n_v <= the
        // lengths of beta and (per head) decay.
        let (vt, bt, dh) = unsafe {
            (
                *qkv.get_unchecked(row + v_at),
                *beta.get_unchecked(t * n_v + h),
                if DECAY == DECAY_HEAD {
                    *decay.get_unchecked(t * n_v + h)
                } else {
                    0.0
                },
            )
        };
        s = rule_row::<DECAY>(s, k, dk, dh, (vt, bt));
        let y = column_sum(lane_dot(s, q));
        if !y.is_finite() && !raised {
            fault.raise(FaultSite::LinearDelta);
            raised = true;
        }
        if j == 0 {
            // SAFETY: (t·n_v + h)·HEAD + col < m·n_v·HEAD, inside `o` by the
            // fn's contract; one lane per (token, column).
            unsafe { *o.add((t * n_v + h) * HEAD + col) = y };
        }
        t += 1;
    }
    for i in 0..KEYS_PER_LANE {
        cuda_device::thread::__unroll_config::<0>();
        // SAFETY: the sixteen keys this lane read from `state` above, inside
        // it by the fn's contract; each read and written by this one lane.
        unsafe { *state.add(s_at + key_of(j, i)) = s[i] };
    }
}

/// u32 words of one (chunk, value head) record `gdn_chunk_prepare` writes
/// and `gdn_delta_prepared` reads: the f32 bits of the inverse, then of the
/// causal product, each row-major with sixteen words a row; then the
/// cumulative decays
/// `Dₜ`, the β values and the factors `D/Dₜ` (`D` the chunk's last row's),
/// sixteen f32 bits each.
pub(super) const CHUNK_WORDS: usize = 4 * CHUNK * CHUNK / 2 + 3 * CHUNK;

/// Value columns of one `gdn_delta_prepared` block: four warps of two
/// eight-column tiles.
pub(super) const PREPARED_COLUMNS: usize = 64;

/// Row stride, in BF16 pairs, of a packed tile of [`HEAD`]-wide rows; the
/// four spare words keep a warp's fragment loads off one bank.
const PSTRIDE: usize = HEAD / 2 + 4;

/// Words of a packed Q or K tile of one chunk.
const PTILE: usize = CHUNK * PSTRIDE;

/// Word of carried row `t`'s key heads in a carry of `kv = (n_k + n_v)·HEAD`
/// words a row (module doc, "Carry"): its value heads follow them.
#[inline(always)]
pub(super) const fn carry_row(t: usize, kv: usize) -> usize {
    CARRY_HEAD + t * kv
}

/// Word of carried row `t`'s β of value head `h` in a carry of `kv` words a
/// row over `nv` value heads; its decay lies [`CARRY_ROWS`]` · nv` words on.
#[inline(always)]
pub(super) const fn carry_beta(t: usize, h: usize, kv: usize, nv: usize) -> usize {
    carry_row(CARRY_ROWS, kv) + t * nv + h
}

/// The rows a call from position `p0` takes from a carry whose header holds
/// `n` rows standing at position `at` (module doc, "Carry"): `n` when the
/// carry stands at `p0`, else zero. A count past [`CARRY_ROWS`] is invalid.
#[inline(always)]
pub(super) const fn held_rows(n: usize, at: u32, p0: u32) -> Option<usize> {
    if n > CARRY_ROWS {
        None
    } else {
        Some(if at == p0 { n } else { 0 })
    }
}

/// [`held_rows`] of `carry`'s header.
///
/// # Safety
///
/// `carry` holds its [`CARRY_HEAD`] words.
#[inline(always)]
unsafe fn carried_rows(carry: &[f32], p0: u32) -> Option<usize> {
    // SAFETY: word 0 of the header, by the contract.
    let n = unsafe { carry.get_unchecked(0) }.to_bits() as usize;
    // SAFETY: word 1 of the header, by the contract.
    let at = unsafe { carry.get_unchecked(1) }.to_bits();
    held_rows(n, at, p0)
}

/// A call's rows as the prompt form reads them (module doc, "Carry"), as
/// global addresses: row `r` below `lead` is carried row `r` of `old` (a
/// carry's layout, `kv` words a row: the key heads, then the value heads),
/// any other row `r − lead` of `qkv` (`ch` words a row: the query, key and
/// value heads).
#[derive(Clone, Copy)]
pub(super) struct CallRows {
    pub(super) qkv: u64,
    pub(super) old: u64,
    pub(super) lead: usize,
    pub(super) ch: usize,
    pub(super) kv: usize,
    pub(super) nk: usize,
}

impl CallRows {
    /// The first key of row `r`, carried or current.
    #[inline(always)]
    fn kv_row(self, r: usize) -> u64 {
        if r < self.lead {
            self.old + 4 * carry_row(r, self.kv) as u64
        } else {
            self.qkv + 4 * ((r - self.lead) * self.ch + self.nk * HEAD) as u64
        }
    }

    /// Key head `kh` of row `r`.
    #[inline(always)]
    pub(super) fn key(self, r: usize, kh: usize) -> u64 {
        self.kv_row(r) + 4 * (kh * HEAD) as u64
    }

    /// Value word `at` (`h·HEAD` plus a column) of row `r`.
    #[inline(always)]
    pub(super) fn value(self, r: usize, at: usize) -> u64 {
        self.kv_row(r) + 4 * (self.nk * HEAD + at) as u64
    }

    /// Query head `kh` of row `r >= lead`: a carried row keeps no query, its
    /// output written by the call that carried it.
    #[inline(always)]
    pub(super) fn query(self, r: usize, kh: usize) -> u64 {
        self.qkv + 4 * ((r - self.lead) * self.ch + kh * HEAD) as u64
    }
}

/// A warp's 16 × 8 product `A·Bᵀ + c` over [`HEAD`] columns: `a` sixteen packed
/// rows, `b` eight, each `HEAD / 2` pairs at stride [`PSTRIDE`]. `c` and the
/// result are the MMA's accumulator fragment: lane `l` holds rows `l / 4` and
/// `l / 4 + 8`, columns `2·(l % 4)` and the next.
///
/// # Safety
///
/// `a` and `b` address initialized shared words of those shapes, and every
/// lane of the warp executes the call.
#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
unsafe fn chunk_mma(a: *const u32, b: *const u32, mut c: [f32; 4]) -> [f32; 4] {
    let lane = thread::threadIdx_x() as usize % 32;
    let r = lane / 4;
    let k = lane % 4;
    let mut base = 0;
    while base < HEAD / 2 {
        let mut af = [0; 4];
        for i in 0..4 {
            let at = (r + (i % 2) * 8) * PSTRIDE + base + k + (i / 2) * 4;
            // SAFETY: rows r and r + 8 of A's sixteen, pair k or k + 4 of
            // this step's eight.
            af[i] = unsafe { *a.add(at) };
        }
        let mut bf = [0; 2];
        for i in 0..2 {
            let at = r * PSTRIDE + base + k + i * 4;
            // SAFETY: row r of B's eight, pair k or k + 4 of this step's.
            bf[i] = unsafe { *b.add(at) };
        }
        // SAFETY: every lane runs this step with its documented fragments.
        c = unsafe { cuda_device::wmma::mma_m16n8k16_f32_bf16(c, af, bf) };
        base += 8;
    }
    c
}

/// BF16 parts of an F32 operand in the prompt form's products (module doc).
pub(super) const PLANES: usize = 3;

/// The products' terms `(A's part, B's part)` of three-part operands, the
/// smallest first: the four of order `2⁻¹⁶`, the two cross terms, then the
/// high parts. The three terms below `2⁻¹⁶` are left out.
pub(super) const SPLIT_TERMS: [(usize, usize); 6] =
    [(1, 1), (2, 0), (0, 2), (1, 0), (0, 1), (0, 0)];

/// Part `plane` of two F32 operands as a BF16 pair: part 0 rounds them to
/// BF16, each later part the remainder the parts before it leave (each
/// remainder is exact in f32).
#[inline(always)]
pub(super) fn chunk_plane(mut a: f32, mut b: f32, plane: usize) -> u32 {
    let mut pair = chunk_pair(a, b);
    for _ in 0usize..plane {
        cuda_device::thread::__unroll_config::<0>();
        a -= f32::from_bits(pair << 16);
        b -= f32::from_bits(pair & 0xffff_0000);
        pair = chunk_pair(a, b);
    }
    pair
}

/// [`SPLIT_TERMS`]' products of three-part operands, `a` and `b` each part's
/// tile.
///
/// # Safety
///
/// Each pointer addresses initialized shared memory: A is sixteen rows of
/// HEAD BF16 values, B eight columns of HEAD values, at stride PSTRIDE pairs.
/// Every warp lane executes the call.
#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
unsafe fn chunk_product(a: [*const u32; PLANES], b: [*const u32; PLANES]) -> [f32; 4] {
    let mut c = [0.0; 4];
    for i in 0usize..SPLIT_TERMS.len() {
        cuda_device::thread::__unroll_config::<0>();
        let (pa, pb) = SPLIT_TERMS[i];
        // SAFETY: part pa of A and part pb of B are initialized sixteen-row and eight-column
        // tiles of HEAD BF16 values at the contract's stride; every lane executes the call.
        c = unsafe { chunk_mma(a[pa], b[pb], c) };
    }
    c
}

/// The A fragment of a warp's 16 × 16 step from two accumulator tiles of
/// eight columns each, `lo` then `hi`, as part `plane` of their BF16 pairs
/// ([`chunk_plane`]): an MMA's accumulator and the next MMA's A operand
/// share rows `l / 4` and `l / 4 + 8` and columns `2·(l % 4)` and the next.
#[inline(always)]
fn frag_a(lo: [f32; 4], hi: [f32; 4], plane: usize) -> [u32; 4] {
    [
        chunk_plane(lo[0], lo[1], plane),
        chunk_plane(lo[2], lo[3], plane),
        chunk_plane(hi[0], hi[1], plane),
        chunk_plane(hi[2], hi[3], plane),
    ]
}

/// [`frag_a`]'s three parts.
#[inline(always)]
pub(super) fn frag_parts(lo: [f32; 4], hi: [f32; 4]) -> [[u32; 4]; PLANES] {
    [frag_a(lo, hi, 0), frag_a(lo, hi, 1), frag_a(lo, hi, 2)]
}

/// A warp's 16 × 8 step `A·B + c` over 16 values: `a` a [`frag_a`]
/// fragment, `b` this lane's B row (column `l / 4`), its pairs `l % 4` and
/// `l % 4 + 4` at `b` and `b + 4`.
///
/// # Safety
///
/// `b` and `b + 4` address initialized shared words, and every lane of the
/// warp executes the call.
#[inline(always)]
unsafe fn frag_mma(a: [u32; 4], b: *const u32, c: [f32; 4]) -> [f32; 4] {
    // SAFETY: the caller's two words of this lane's B row.
    let bf = unsafe { [*b, *b.add(4)] };
    // SAFETY: every lane runs this step with its documented fragments.
    unsafe { cuda_device::wmma::mma_m16n8k16_f32_bf16(c, a, bf) }
}

/// [`frag_mma`]'s [`SPLIT_TERMS`] over three-part operands onto `c`, `a`
/// [`frag_parts`] and `b` each part's row: the terms below the high parts'
/// from a zero accumulator, then `c` in one f32 rounding, then the high
/// parts' term, so only that term's sum aligns to `c`.
///
/// # Safety
///
/// As [`frag_mma`]'s, for each of `b`'s rows.
#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
unsafe fn split_mma(a: [[u32; 4]; PLANES], b: [*const u32; PLANES], c: [f32; 4]) -> [f32; 4] {
    let mut low = [0.0; 4];
    for i in 0usize..SPLIT_TERMS.len() - 1 {
        cuda_device::thread::__unroll_config::<0>();
        let (pa, pb) = SPLIT_TERMS[i];
        // SAFETY: the caller's row of part pb.
        low = unsafe { frag_mma(a[pa], b[pb], low) };
    }
    for i in 0usize..4 {
        cuda_device::thread::__unroll_config::<0>();
        low[i] += c[i];
    }
    let (pa, pb) = SPLIT_TERMS[SPLIT_TERMS.len() - 1];
    // SAFETY: the caller's row of part pb.
    unsafe { frag_mma(a[pa], b[pb], low) }
}

/// One thread's eight 4-key pieces of a chunk's query rows (the first four)
/// and key rows of key head `kh`, the chunk's rows `start ..` of `rows`, all
/// loads issued before any is used; rows at or past `count`, and a carried
/// row's query, read as zero.
///
/// # Safety
///
/// Rows `start .. start + count` of `rows` lie inside its buffers, 16-byte
/// aligned, and no thread writes them while the kernel runs; the block is
/// 128 threads.
#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
unsafe fn chunk_qk_regs(
    rows: CallRows,
    (start, count): (usize, usize),
    kh: usize,
) -> [[f32; 4]; 8] {
    let tid = thread::threadIdx_x() as usize;
    let mut v = [[0.0f32; 4]; 8];
    for i in 0usize..8 {
        cuda_device::thread::__unroll_config::<0>();
        let r = start + tid / 32 + 4 * (i % 4);
        if r < start + count && (i >= 4 || r >= rows.lead) {
            let head = if i < 4 {
                rows.query(r, kh)
            } else {
                rows.key(r, kh)
            };
            // SAFETY: four keys of a whole head of row r, at a multiple of
            // four floats from an aligned base, by the contract.
            v[i] = unsafe { ld4::<true>(head + 16 * (tid % 32) as u64) };
        }
    }
    v
}

/// Store part `plane` of [`chunk_qk_regs`]'s pieces as BF16 pairs
/// ([`chunk_plane`]): the Q tile at `packed`, the K tile [`PTILE`] words on.
///
/// # Safety
///
/// `packed` addresses two tiles of shared memory the block owns that no
/// thread reads until the next barrier.
#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
unsafe fn chunk_qk_store(packed: *mut u32, v: [[f32; 4]; 8], plane: usize) {
    let tid = thread::threadIdx_x() as usize;
    for i in 0usize..8 {
        cuda_device::thread::__unroll_config::<0>();
        let t = tid / 32 + 4 * (i % 4);
        let at = if i < 4 { 0 } else { PTILE } + t * PSTRIDE + 2 * (tid % 32);
        let p0 = chunk_plane(v[i][0], v[i][1], plane);
        let p1 = chunk_plane(v[i][2], v[i][3], plane);
        // SAFETY: tid < 128 gives t < CHUNK and 2*(tid%32) < PSTRIDE; this thread owns this pair
        // inside the two tiles.
        unsafe { *packed.add(at) = p0 };
        // SAFETY: tid < 128 gives t < CHUNK and 2*(tid%32)+1 < PSTRIDE; this thread owns this pair
        // inside the two tiles.
        unsafe { *packed.add(at + 1) = p1 };
    }
}

/// Transpose the complete K tile at `src` into pairs of consecutive time
/// rows at `dst`: word `8·key + t / 2` holds rows `t` and `t + 1` of a key.
///
/// # Safety
///
/// `packed` holds a complete PTILE-word K tile at `src`. `dst .. dst +
/// HEAD * 8` is writable shared memory disjoint from it, and no thread
/// reads the destination until the next block barrier.
#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
unsafe fn chunk_keys_by_time(packed: *mut u32, src: usize, dst: usize) {
    let tid = thread::threadIdx_x() as usize;
    for i in 0usize..4 {
        cuda_device::thread::__unroll_config::<0>();
        let f = tid + 128 * i;
        let (kp, p) = (f % 64, f / 64);
        // SAFETY: f < 512 gives kp < 64 < PSTRIDE and p < 8, so row 2p < CHUNK: key pair kp of
        // that row of the complete K tile at src.
        let w0 = unsafe { *packed.add(src + 2 * p * PSTRIDE + kp) };
        // SAFETY: p < 8 gives row 2p + 1 < CHUNK and kp < 64 < PSTRIDE: key pair kp of that row of
        // the complete K tile at src.
        let w1 = unsafe { *packed.add(src + (2 * p + 1) * PSTRIDE + kp) };
        // SAFETY: kp < 64 and p < 8 bound this word of key 2kp within dst .. dst + HEAD*8, disjoint
        // from K; this thread alone writes it.
        unsafe { *packed.add(dst + 2 * kp * 8 + p) = (w0 & 0xffff) | (w1 << 16) };
        // SAFETY: kp < 64 and p < 8 bound this word of key 2kp + 1 within dst .. dst + HEAD*8,
        // disjoint from K; this thread alone writes it.
        unsafe { *packed.add(dst + (2 * kp + 1) * 8 + p) = (w0 >> 16) | (w1 & 0xffff_0000) };
    }
}

/// One thread's global reads of chunk `chunk`'s `count` rows for
/// `gdn_delta_prepared` (value head `h` of `nv`, key head `kh`, the
/// block's columns from `col0`): [`chunk_qk_regs`]'s pieces, two four-column
/// pieces of the value tile (rows past `count` zero), and the record's
/// inverse and causal cells `2·tid` and `2·tid + 1` (one BF16 pair word
/// `tid` of each), then, below `3·CHUNK`, word `tid` of the decays, β and
/// final factors.
///
/// # Safety
///
/// Rows `start .. start + count` of `rows` lie inside its buffers, 16-byte
/// aligned, the chunk's record lies inside `work`, and no thread writes
/// either while the kernel runs; the block is 128 threads.
#[inline(always)]
unsafe fn prepared_reads(
    rows: CallRows,
    work: &[u32],
    (chunk, count): (usize, usize),
    (h, kh, col0, nv): (usize, usize, usize, usize),
) -> ([[f32; 4]; 8], [[f32; 4]; 2], [u32; 5]) {
    let tid = thread::threadIdx_x() as usize;
    let start = chunk * CHUNK;
    // SAFETY: the caller's rows.
    let qk = unsafe { chunk_qk_regs(rows, (start, count), kh) };
    let value = |f: usize| {
        if f / 16 < count {
            let at = rows.value(start + f / 16, h * HEAD + col0 + 4 * (f % 16));
            // SAFETY: four of the block's columns of the row, at a
            // multiple of four floats from an aligned base.
            unsafe { ld4::<true>(at) }
        } else {
            [0.0f32; 4]
        }
    };
    let vr = [value(tid), value(tid + 128)];
    let rec = (chunk * nv + h) * CHUNK_WORDS;
    let meta = if tid < 3 * CHUNK {
        work[rec + 512 + tid]
    } else {
        0
    };
    let words = [
        work[rec + 2 * tid],
        work[rec + 2 * tid + 1],
        work[rec + 256 + 2 * tid],
        work[rec + 256 + 2 * tid + 1],
        meta,
    ];
    (qk, vr, words)
}

/// Shared words of `gdn_delta_prepared`: each part's Q and K tiles, each
/// part's keys by time, each part's inverse and causal pairs, and the
/// record's decays, β and final factors.
const PREPARED_WORDS: usize = PLANES * (2 * PTILE + HEAD * 8 + 2 * 128) + 3 * CHUNK;

/// Row stride of `gdn_delta_prepared`'s value tile: the four spare floats
/// keep a warp's fragment reads off one bank.
const USTRIDE: usize = PREPARED_COLUMNS + 4;

/// Shared f32s of `gdn_delta_prepared`: the values, `[CHUNK][USTRIDE]`.
const PREPARED_FLOATS: usize = CHUNK * USTRIDE;

/// Words of `work` the prompt form takes for a call of `m` rows at `shape`
/// ([`DeltaKernels::enqueue_delta_prompt`]): the records of the most chunks
/// a call of `m` rows after a carry spans, then the lead word.
#[must_use]
pub fn prompt_work_len(shape: LinearShape, m: usize) -> usize {
    (m + CARRY_ROWS).div_ceil(CHUNK) * shape.n_v * CHUNK_WORDS + 1
}

/// F32s of a store's verify record ([`DeltaKernels::enqueue_delta_recovery`])
/// for up to `rows` rows at `shape`: per (row, value head) the key, the
/// update scalars and the head decay, `3·HEAD` aligned words, the layout
/// `runtime::stores::delta_record_words` owns.
///
/// # Panics
///
/// A record past `usize`, by name.
#[must_use]
pub fn recovery_record_len(shape: LinearShape, rows: usize) -> usize {
    runtime::stores::delta_record_words(shape.n_v, HEAD, rows)
        .expect("recovery_record_len: a record past usize")
}

/// Refuse by name a `qkv`, `state` or `carry` the kernels' 128-bit loads
/// ([`ld4`]) cannot read: each base must be 16-byte aligned. A window into a
/// larger buffer can start anywhere a whole f32 does.
fn check_vector_bases(
    what: &'static str,
    qkv: &DeviceBuffer<f32>,
    state: &DeviceBuffer<f32>,
    carry: Option<&DeviceBuffer<f32>>,
) -> Result<(), GpuError> {
    check_alignment::<U32x4, _>(what, "qkv", qkv)?;
    check_alignment::<U32x4, _>(what, "state", state)?;
    carry.map_or(Ok(()), |c| check_alignment::<U32x4, _>(what, "carry", c))
}

/// Refuse by name what `gdn_delta_lanes` and the prompt form cannot launch
/// with `carry` ([`DeltaKernels::enqueue_delta_lanes`]'s list).
pub(super) fn check_gdn_lanes(
    what: &'static str,
    args: &DeltaLanesArgs<'_>,
    carry: Option<&DeviceBuffer<f32>>,
    recovery: bool,
) -> Result<(), GpuError> {
    let DeltaLanesArgs {
        delta: d,
        each,
        pos,
        stamp,
    } = args;
    d.shape.check(what)?;
    let (m, lanes) = (d.m, d.lanes);
    if m == 0 || lanes == 0 || (*each && !recovery && m > lanes) {
        return Err(GpuError::shape(
            what,
            format!(
                "m={m} over {lanes} lanes{}: a call takes one token or more and a lane or \
                 more, and row mode without a verify record at most a token a lane",
                if *each { " in row mode" } else { "" }
            ),
        ));
    }
    let nv = d.shape.n_v;
    let overflow = || GpuError::shape(what, "GDN launch size overflows usize");
    let channels = d
        .shape
        .n_k
        .checked_mul(2)
        .and_then(|n| n.checked_add(nv))
        .and_then(|n| n.checked_mul(HEAD))
        .ok_or_else(overflow)?;
    let qkv = m.checked_mul(channels).ok_or_else(overflow)?;
    let heads = m.checked_mul(nv).ok_or_else(overflow)?;
    let output = heads.checked_mul(HEAD).ok_or_else(overflow)?;
    let state = lanes
        .checked_mul(nv)
        .and_then(|n| n.checked_mul(HEAD * HEAD))
        .ok_or_else(overflow)?;
    let lane = d.lane_at.checked_add(1).ok_or_else(overflow)?;
    let lens = [
        ("qkv", d.qkv.len(), qkv),
        ("beta", d.beta.len(), heads),
        ("decay", d.decay.len(), heads),
        ("lane", d.lane.len(), lane),
        ("pos", pos.len(), 1),
        ("o", d.o.len(), output),
        ("state", d.state.len(), state),
        ("stamp", stamp.len(), lanes),
    ];
    let carried = carry.map(|c| ("carry", c.len(), d.shape.carry_len()));
    if let Some((name, got, need)) = lens
        .into_iter()
        .chain(carried)
        .find(|(_, got, need)| got < need)
    {
        return Err(GpuError::shape(
            what,
            format!("{name}.len() {got} < {need}"),
        ));
    }
    check_vector_bases(what, d.qkv, d.state, carry)
}

#[cuda_module]
mod delta_kernels {
    use super::*;

    /// The delta step of `m` tokens with one decay per value head (module
    /// doc), on lane `lane[lane_at] mod lanes` of `state`, in place. Block
    /// `b` is head `b / 8`, columns `16·(b % 8) ..`.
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
            qkv.len() >= m * (2 * n_k + n_v) * 128,
            beta.len() >= m * n_v,
            decay.len() >= m * n_v,
            lane.len() >= lane_at + 1,
            lanes >= 1,
            o.len() >= m * n_v * 128,
            state.len() >= lanes * n_v * 16384
        )
    )]
    pub fn gdn_delta(
        qkv: &[f32],
        beta: &[f32],
        decay: &[f32],
        lane: &[u32],
        lane_at: u32,
        lanes: u32,
        n_k: u32,
        n_v: u32,
        grouped: u32,
        m: u32,
        fault: FaultSink,
        mut o: DisjointSlice<f32>,
        mut state: DisjointSlice<f32>,
    ) {
        let o = o.as_mut_ptr();
        let state = state.as_mut_ptr();
        // SAFETY: the launch contract holds the lengths the body names for
        // DECAY_HEAD, the lane word and `lanes >= 1`; `o` and `state` are
        // this launch's own outputs, `state` read and written in place by
        // the thread that owns each key (the body's doc); the launcher
        // checks n_k divides n_v, the block width and the grid.
        unsafe {
            delta_body::<DECAY_HEAD>(
                thread::blockIdx_x() as usize,
                qkv,
                beta,
                decay,
                lane,
                lane_at,
                lanes,
                n_k,
                n_v,
                grouped,
                m,
                fault,
                o,
                state,
            );
        }
    }

    /// The delta step of `m` tokens with one decay per (value head, key
    /// channel), `decay` `[m][n_v][HEAD]` (module doc); otherwise
    /// [`gdn_delta`].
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
            qkv.len() >= m * (2 * n_k + n_v) * 128,
            beta.len() >= m * n_v,
            decay.len() >= m * n_v * 128,
            lane.len() >= lane_at + 1,
            lanes >= 1,
            o.len() >= m * n_v * 128,
            state.len() >= lanes * n_v * 16384
        )
    )]
    pub fn kda_delta(
        qkv: &[f32],
        beta: &[f32],
        decay: &[f32],
        lane: &[u32],
        lane_at: u32,
        lanes: u32,
        n_k: u32,
        n_v: u32,
        grouped: u32,
        m: u32,
        fault: FaultSink,
        mut o: DisjointSlice<f32>,
        mut state: DisjointSlice<f32>,
    ) {
        let o = o.as_mut_ptr();
        let state = state.as_mut_ptr();
        // SAFETY: as gdn_delta's, with the contract's m·n_v·HEAD decay
        // values the body reads for DECAY_KEY.
        unsafe {
            delta_body::<DECAY_KEY>(
                thread::blockIdx_x() as usize,
                qkv,
                beta,
                decay,
                lane,
                lane_at,
                lanes,
                n_k,
                n_v,
                grouped,
                m,
                fault,
                o,
                state,
            );
        }
    }

    /// [`gdn_delta`] over `lanes` lanes with their stamps (module doc): lane
    /// `lane[lane_at] mod lanes` read, checked against `pos[0]`, and written
    /// in place (`each == 0`) or token `j` into lane `(c + j) mod lanes`
    /// (`each != 0`, `m <= lanes`); with `carried`, the rows `carry` holds
    /// for `pos[0]` first (module doc, "Carry"), else `carry` is never read.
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
            qkv.len() >= m * (2 * n_k + n_v) * 128,
            beta.len() >= m * n_v,
            decay.len() >= m * n_v,
            lane.len() >= lane_at + 1,
            lanes >= 1,
            pos.len() >= 1,
            o.len() >= m * n_v * 128,
            state.len() >= lanes * n_v * 16384,
            stamp.len() >= lanes,
            carry.len() >= 4
        )
    )]
    pub fn gdn_delta_lanes(
        qkv: &[f32],
        beta: &[f32],
        decay: &[f32],
        lane: &[u32],
        lane_at: u32,
        lanes: u32,
        n_k: u32,
        n_v: u32,
        grouped: u32,
        m: u32,
        each: u32,
        pos: &[u32],
        carry: &[f32],
        carried: u32,
        fault: FaultSink,
        mut o: DisjointSlice<f32>,
        mut state: DisjointSlice<f32>,
        mut stamp: DisjointSlice<u32>,
    ) {
        let o = o.as_mut_ptr();
        let state = state.as_mut_ptr();
        let stamp = stamp.as_mut_ptr();
        // SAFETY: the launch contract holds the lengths the body names, the
        // lane word, `lanes >= 1`, `pos[0]` and `lanes` stamps; `o`, `state`
        // and `stamp` are this launch's own outputs, the state read and
        // written by the thread that owns each key and the stamps by block
        // 0's thread 0 alone (the body's doc); the launcher checks n_k
        // divides n_v, `m <= lanes` in row mode, a carried launch's whole
        // carry, the block width and the grid.
        unsafe {
            delta_lanes_body::<DECAY_HEAD, false>(
                qkv,
                beta,
                decay,
                lane,
                lane_at,
                lanes,
                n_k,
                n_v,
                grouped,
                (m, each, 0),
                thread::blockIdx_x() as usize,
                pos,
                (carry, carried),
                fault,
                o,
                state,
                stamp,
                core::ptr::null_mut(),
            );
        }
    }

    /// The replay of a verify's accepted prefix from its compact records
    /// (`gdn_delta_verify` writes them, `crate::linear::delta_verify`).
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
            lane.len() >= lane_at + 1,
            lanes >= 1,
            state.len() >= lanes * n_v * 16384,
            stamp.len() >= lanes,
            carry.len() >= 4,
            record.len() >= m * n_v * 384
        )
    )]
    pub fn gdn_delta_recovery(
        lane: &[u32],
        lane_at: u32,
        lanes: u32,
        n_k: u32,
        n_v: u32,
        grouped: u32,
        m: u32,
        carry: &[f32],
        carried: u32,
        fault: FaultSink,
        mut state: DisjointSlice<f32>,
        mut stamp: DisjointSlice<u32>,
        mut record: DisjointSlice<f32>,
    ) {
        let state = state.as_mut_ptr();
        let stamp = stamp.as_mut_ptr();
        let record = record.as_mut_ptr();
        // SAFETY: the launch contract bounds every input and output, the
        // record's `m` rows included; the record is a buffer of its own, so
        // no state write reaches it, and block zero's thread zero alone reads
        // and writes the stamps. The replay reads no qkv, beta, decay or pos
        // and writes no o, so empty slices and a null o stand for them.
        unsafe {
            delta_lanes_body::<DECAY_HEAD, true>(
                &[],
                &[],
                &[],
                lane,
                lane_at,
                lanes,
                n_k,
                n_v,
                grouped,
                (m, 0, 0),
                thread::blockIdx_x() as usize,
                &[],
                (carry, carried),
                fault,
                core::ptr::null_mut(),
                state,
                stamp,
                record,
            );
        }
    }

    /// [`gdn_delta_recovery`]'s replay of `n_stores` stores in one launch
    /// ([`DeltaKernels::enqueue_delta_recovery_layers`]): blocks
    /// `s·per .. (s + 1)·per`, `per = 8·n_v`, are store `s`'s launch, block
    /// `b - s·per` of it, on the state, stamps, carry, record and fault layer
    /// of row `s` of `table` ([`RecoveryTable`]). A replay reads no `qkv`, `beta` or
    /// `decay` and writes no `o`, so the stores share none of them.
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
            lane.len() >= lane_at + 1,
            lanes >= 1,
            table.len() >= 5 * n_stores
        )
    )]
    pub fn gdn_delta_recovery_layers(
        lane: &[u32],
        lane_at: u32,
        lanes: u32,
        n_k: u32,
        n_v: u32,
        grouped: u32,
        m: u32,
        table: &[u64],
        n_stores: u32,
        carry_len: u32,
        fault: FaultSink,
    ) {
        let per = n_v as usize * (HEAD / COLUMNS_PER_BLOCK);
        let b = thread::blockIdx_x() as usize;
        let s = b / per;
        if s >= n_stores as usize {
            return; // block-uniform
        }
        // SAFETY: s < n_stores, so row s's RECOVERY_ROW words are inside the
        // table by the launch contract.
        let row = unsafe { table.get_unchecked(RECOVERY_ROW * s..RECOVERY_ROW * (s + 1)) };
        let &[state, stamp, carry, layer, record] = row else {
            return; // a row is RECOVERY_ROW words
        };
        let carried = u32::from(carry != 0);
        let carry = if carried != 0 {
            // SAFETY: RecoveryTable::new checked that a nonzero carry address
            // starts carry_len f32s, 16-byte aligned, that no state or stamp
            // of the table overlaps; its caller keeps them live and unwritten
            // by any launch while a replay runs (its Safety section).
            unsafe { core::slice::from_raw_parts(carry as usize as *const f32, carry_len as usize) }
        } else {
            &[]
        };
        // SAFETY: RecoveryTable::new checked the layer below LAYER_HEAD.
        let store_fault = unsafe { fault.at_layer(layer as u32) };
        // SAFETY: RecoveryTable::new checked row s's state (`lanes` lanes of
        // the shape, 16-byte aligned), stamps (`lanes` words) and record (its
        // rows, 16-byte aligned), and that their byte ranges overlap no other
        // state, stamp, record or carry of the table; its caller keeps them
        // live and touched by no other launch while a replay runs (its Safety
        // section). So each block's state keys and its store's stamps have
        // this launch's one writer as in `gdn_delta_recovery`, and the
        // launcher holds `m` to the table's record rows. The replay reads no
        // qkv, beta or decay and writes no o, so empty slices and a null o
        // stand for them.
        unsafe {
            delta_lanes_body::<DECAY_HEAD, true>(
                &[],
                &[],
                &[],
                lane,
                lane_at,
                lanes,
                n_k,
                n_v,
                grouped,
                (m, 0, 0),
                b - s * per,
                &[],
                (carry, carried),
                store_fault,
                core::ptr::null_mut(),
                state as usize as *mut f32,
                stamp as usize as *mut u32,
                record as usize as *mut f32,
            );
        }
    }

    /// `gdn_delta_verify`'s rule (module doc, "Recovery") for several sequences'
    /// rows in one launch ([`lanes_seqs_block`]): each sequence's words are
    /// the lane word, the carry (0 for none), the state, the stamps and the
    /// record, in that order.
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
            qkv.len() >= rows * (2 * n_k + n_v) * 128,
            beta.len() >= rows * n_v,
            decay.len() >= rows * n_v,
            lanes >= 1,
            pos.len() >= rows,
            o.len() >= rows * n_v * 128
        )
    )]
    pub fn gdn_delta_recovery_seqs(
        qkv: &[f32],
        beta: &[f32],
        decay: &[f32],
        lanes: u32,
        n_k: u32,
        n_v: u32,
        grouped: u32,
        rows: u32,
        pos: &[u32],
        carry_len: u32,
        fault: FaultSink,
        mut o: DisjointSlice<f32>,
        #[grid_constant] seqs: &SeqRows,
    ) {
        // rows only bounds the lengths in the launch contract.
        let _ = rows;
        // SAFETY: the launch contract holds the lengths over every row, and
        // the launcher wrote each sequence's five words (a verify's record
        // among them) as `lanes_seqs_block` names them.
        unsafe {
            lanes_seqs_block::<true>(
                (qkv, beta, decay, pos),
                (lanes, n_k, n_v, grouped, carry_len),
                fault,
                o.as_mut_ptr(),
                seqs,
            );
        }
    }

    /// [`gdn_delta_lanes`]' step in place (`each == 0`) of several sequences'
    /// rows in one launch ([`lanes_seqs_block`]): each sequence's words are
    /// the lane word, the carry (0 for none), the state and the stamps, in
    /// that order; its fifth word is never read.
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
            qkv.len() >= rows * (2 * n_k + n_v) * 128,
            beta.len() >= rows * n_v,
            decay.len() >= rows * n_v,
            lanes >= 1,
            pos.len() >= rows,
            o.len() >= rows * n_v * 128
        )
    )]
    pub fn gdn_delta_lanes_seqs(
        qkv: &[f32],
        beta: &[f32],
        decay: &[f32],
        lanes: u32,
        n_k: u32,
        n_v: u32,
        grouped: u32,
        rows: u32,
        pos: &[u32],
        carry_len: u32,
        fault: FaultSink,
        mut o: DisjointSlice<f32>,
        #[grid_constant] seqs: &SeqRows,
    ) {
        // rows only bounds the lengths in the launch contract.
        let _ = rows;
        // SAFETY: the launch contract holds the lengths over every row, and
        // the launcher wrote each sequence's first four words as
        // `lanes_seqs_block` names them; in place it reads no record.
        unsafe {
            lanes_seqs_block::<false>(
                (qkv, beta, decay, pos),
                (lanes, n_k, n_v, grouped, carry_len),
                fault,
                o.as_mut_ptr(),
                seqs,
            );
        }
    }

    /// The prompt form's first launch (module doc): block `b` reads chunk
    /// `b / n_v` of the call's rows (module doc, "Carry": the rows `carry`
    /// holds for `pos[0]`, then the call's `m`) for value head `b % n_v` and
    /// writes its [`CHUNK_WORDS`]-word record, record `b` of `work`, from
    /// those rows alone; a block past the call's chunks returns. Block 0's
    /// thread 0 writes the count of carried rows into the word past the
    /// `chunks · n_v` records, the lead word the next two launches read.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[allow(
        clippy::needless_range_loop,
        reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
    )]
    #[kernel]
    #[launch_bounds(128, 3)]
    #[launch_contract(
        domain = 1,
        block = (128, 1, 1),
        requires = (
            qkv.len() >= m * (2 * n_k + n_v) * 128,
            beta.len() >= m * n_v,
            decay.len() >= m * n_v,
            carry.len() >= 4 + 16 * ((n_k + n_v) * 128 + 2 * n_v),
            pos.len() >= 1,
            work.len() >= chunks * n_v * 560 + 1,
            chunks * 16 >= m + 16
        )
    )]
    pub fn gdn_chunk_prepare(
        qkv: &[f32],
        beta: &[f32],
        decay: &[f32],
        carry: &[f32],
        pos: &[u32],
        n_k: u32,
        n_v: u32,
        grouped: u32,
        m: u32,
        chunks: u32,
        fault: FaultSink,
        mut work: DisjointSlice<u32>,
    ) {
        // The f32 scratch: the key products (then the strictly lower matrix)
        // and the inverse, rows of 20; the query products and
        // the factors `G[t][j] = Dₜ/Dⱼ`, rows of 16; then D, β and the decays.
        const KK: usize = 0;
        const QK: usize = KK + CHUNK * 20;
        const INV: usize = QK + CHUNK * CHUNK;
        const G: usize = INV + CHUNK * 20;
        const D: usize = G + CHUNK * CHUNK;
        const B: usize = D + CHUNK;
        const DR: usize = B + CHUNK;
        static mut PACKED: SharedArray<u32, { PLANES * 2 * PTILE }> = SharedArray::UNINIT;
        static mut SCRATCH: SharedArray<f32, { DR + CHUNK }> = SharedArray::UNINIT;
        let tid = thread::threadIdx_x() as usize;
        let warp = tid / 32;
        let lane = tid % 32;
        let r = lane / 4;
        let c = lane % 4 * 2;
        let block = thread::blockIdx_x() as usize;
        let (nk, nv, m) = (n_k as usize, n_v as usize, m as usize);
        // SAFETY: the carry's header and pos[0], by the contract.
        let lead = match unsafe { carried_rows(carry, *pos.get_unchecked(0)) } {
            Some(n) => n,
            None => {
                // Fault the count and complete the records for the queued
                // walk.
                fault.raise(FaultSite::LinearDelta);
                0
            }
        };
        let all = lead + m;
        if block >= nv * all.div_ceil(CHUNK) {
            return;
        }
        let h = block % nv;
        let start = block / nv * CHUNK;
        let count = (all - start).min(CHUNK);
        let kh = if grouped != 0 { h / (nv / nk) } else { h % nk };
        let kv = (nk + nv) * HEAD;
        let rows = CallRows {
            qkv: global_addr(qkv.as_ptr()),
            old: global_addr(carry.as_ptr()),
            lead,
            ch: (2 * nk + nv) * HEAD,
            kv,
            nk,
        };
        let work = work.as_mut_ptr();
        if block == 0 && tid == 0 {
            // SAFETY: the lead word, inside work by the contract; this
            // thread alone writes it.
            unsafe { *work.add(chunks as usize * nv * CHUNK_WORDS) = lead as u32 };
        }
        // SAFETY: PACKED is this block's own shared allocation.
        let packed = unsafe { SharedArray::as_raw_mut_ptr(&raw mut PACKED) };
        // SAFETY: SCRATCH is this block's own shared allocation.
        let sm = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SCRATCH) };
        // SAFETY: the chunk's rows of the carry and qkv, by the contract.
        let qk = unsafe { chunk_qk_regs(rows, (start, count), kh) };
        for plane in 0usize..PLANES {
            cuda_device::thread::__unroll_config::<0>();
            // SAFETY: part plane's Q and K tiles, 2*PTILE words of PACKED's PLANES*2*PTILE from
            // 2*PTILE*plane, read by no thread before the following barrier.
            unsafe { chunk_qk_store(packed.add(2 * PTILE * plane), qk, plane) };
        }
        if tid < CHUNK {
            let r = start + tid;
            let (d, b) = if tid >= count {
                (1.0, 0.0)
            } else if r < lead {
                let at = carry_beta(r, h, kv, nv);
                // SAFETY: carried row r's β and decay of head h, inside
                // the carry by the contract.
                unsafe {
                    (
                        *carry.get_unchecked(at + CARRY_ROWS * nv),
                        *carry.get_unchecked(at),
                    )
                }
            } else {
                (decay[(r - lead) * nv + h], beta[(r - lead) * nv + h])
            };
            // SAFETY: row tid of the decays; one writer a row.
            unsafe { *sm.add(DR + tid) = d };
            // SAFETY: row tid of β; one writer a row.
            unsafe { *sm.add(B + tid) = b };
        }
        thread::sync_threads();
        if tid < CHUNK {
            let mut product = 1.0;
            let mut between = 1.0;
            for t in 0..CHUNK {
                // SAFETY: row t of the decays, complete past the barrier.
                let d = unsafe { *sm.add(DR + t) };
                product *= d;
                if tid == 0 {
                    // SAFETY: thread 0 alone writes D.
                    unsafe { *sm.add(D + t) = product };
                }
                if t > tid {
                    between *= d;
                }
                // SAFETY: thread tid alone writes column tid of G.
                unsafe { *sm.add(G + t * CHUNK + tid) = between };
            }
        }
        thread::sync_threads();
        let a = if warp < 2 { PTILE } else { 0 };
        let half = warp % 2 * 8;
        let part = |at: usize| {
            let at = packed.cast_const().wrapping_add(at);
            [at, at.wrapping_add(2 * PTILE), at.wrapping_add(4 * PTILE)]
        };
        // SAFETY: each part's complete Q and K tiles.
        let dots = unsafe { chunk_product(part(a), part(PTILE + half * PSTRIDE)) };
        for i in 0..4 {
            let row = r + i / 2 * 8;
            let col = half + c + i % 2;
            let (dst, stride) = if warp < 2 { (KK, 20) } else { (QK, CHUNK) };
            // SAFETY: two warps a product, each its own half of the tile.
            unsafe { *sm.add(dst + row * stride + col) = dots[i] };
        }
        thread::sync_threads();
        // The strictly lower L[t][j] = −βₜ·G[t][j]·kₜ·kⱼ (j < t) over the key
        // products.
        let mut at = tid;
        while at < CHUNK * CHUNK {
            let t = at / CHUNK;
            let j = at % CHUNK;
            // SAFETY: the complete key products.
            let dot = unsafe { *sm.add(KK + t * 20 + j) };
            // SAFETY: the complete decay factors.
            let g = unsafe { *sm.add(G + at) };
            // SAFETY: row t of β.
            let b = unsafe { *sm.add(B + t) };
            let lower = if j < t { -b * g * dot } else { 0.0 };
            // SAFETY: each thread replaces the cells it read.
            unsafe { *sm.add(KK + t * 20 + j) = lower };
            at += 128;
        }
        let t = tid / 8;
        let j = tid % 8 * 2;
        // SAFETY: t < CHUNK and j < CHUNK bound this QK cell; the preceding barrier published the
        // query products.
        let p0 = unsafe { *sm.add(QK + t * CHUNK + j) };
        // SAFETY: t < CHUNK and j+1 < CHUNK bound this QK cell; the preceding barrier published
        // the query products.
        let p1 = unsafe { *sm.add(QK + t * CHUNK + j + 1) };
        // SAFETY: t < CHUNK and j < CHUNK bound this G cell; the preceding barrier published the
        // decay factors.
        let g0 = unsafe { *sm.add(G + t * CHUNK + j) };
        // SAFETY: t < CHUNK and j+1 < CHUNK bound this G cell; the preceding barrier published the
        // decay factors.
        let g1 = unsafe { *sm.add(G + t * CHUNK + j + 1) };
        let p = [
            if j <= t { p0 * g0 } else { 0.0 },
            if j < t { p1 * g1 } else { 0.0 },
        ];
        thread::sync_threads();
        // (I − L)⁻¹ by forward substitution in f32, column tid by thread tid.
        if tid < CHUNK {
            let mut x = [0.0f32; CHUNK];
            for i in 0..CHUNK {
                cuda_device::thread::__unroll_config::<0>();
                let mut acc = if i == tid { 1.0 } else { 0.0 };
                for q in 0..CHUNK {
                    cuda_device::thread::__unroll_config::<0>();
                    if q < i {
                        // SAFETY: the complete strictly lower matrix.
                        let l = unsafe { *sm.add(KK + i * 20 + q) };
                        acc = fma_rn_f32(l, x[q], acc);
                    }
                }
                x[i] = acc;
                // SAFETY: thread tid alone writes column tid of the inverse.
                unsafe { *sm.add(INV + i * 20 + tid) = acc };
            }
        }
        thread::sync_threads();
        // SAFETY: t < CHUNK and j < CHUNK bound this INV cell at stride 20; the preceding barrier
        // published the inverse.
        let i0 = unsafe { *sm.add(INV + t * 20 + j) };
        // SAFETY: t < CHUNK and j+1 < CHUNK bound this INV cell at stride 20; the preceding
        // barrier published the inverse.
        let i1 = unsafe { *sm.add(INV + t * 20 + j + 1) };
        let base = block * CHUNK_WORDS;
        let cells = [i0, i1, p[0], p[1]];
        for i in 0usize..4 {
            cuda_device::thread::__unroll_config::<0>();
            let at = base + i / 2 * 256 + 2 * tid + i % 2;
            // SAFETY: block < chunks·nv owns this record of work and i/2·256 + 2·tid + 1 < 512 <
            // CHUNK_WORDS; thread tid alone writes the inverse's and the causal product's cells
            // (row t, columns j and j + 1).
            unsafe { *work.add(at) = cells[i].to_bits() };
        }
        if tid < CHUNK {
            // SAFETY: tid < CHUNK bounds this D row; the preceding barriers published D.
            let d = unsafe { *sm.add(D + tid) };
            // SAFETY: tid < CHUNK bounds this β row; the preceding barriers published β.
            let b = unsafe { *sm.add(B + tid) };
            // SAFETY: 1 <= count <= CHUNK and tid < CHUNK bound this G cell of row count − 1; the
            // preceding barriers published G.
            let end = unsafe { *sm.add(G + (count - 1) * CHUNK + tid) };
            // SAFETY: block owns this record and 512+tid < CHUNK_WORDS; thread tid alone writes
            // this decay word.
            unsafe { *work.add(base + 512 + tid) = d.to_bits() };
            // SAFETY: block owns this record and 528+tid < CHUNK_WORDS; thread tid alone writes
            // this beta word.
            unsafe { *work.add(base + 528 + tid) = b.to_bits() };
            // SAFETY: block owns this record and 544+tid < CHUNK_WORDS; thread tid alone writes
            // this factor word.
            unsafe { *work.add(base + 544 + tid) = end.to_bits() };
        }
    }

    /// The prompt form's second launch (module doc): block `b` walks value
    /// head `b / 2`'s 64 columns `64·(b % 2) ..` through the call's chunks
    /// (module doc, "Carry"), the records `gdn_chunk_prepare` wrote into
    /// `work` for the same rows, in order, warp `w` the sixteen columns
    /// `16·w ..`, their state transposed in registers from the first chunk
    /// to the last (each product's accumulator is the next one's A operand,
    /// so past a chunk's staging barriers a warp reads only shared tiles),
    /// a last chunk the call leaves incomplete, or keeps, left out of it. The next
    /// chunk's global reads are issued after the chunk's state projections.
    /// The lane and stamp rules are `gdn_delta_lanes`'s in place mode (block
    /// 0's thread 0 alone touches the stamps).
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[allow(
        clippy::needless_range_loop,
        reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
    )]
    #[kernel]
    #[launch_bounds(128, 2)]
    #[launch_contract(
        domain = 1,
        block = (128, 1, 1),
        requires = (
            qkv.len() >= m * (2 * n_k + n_v) * 128,
            carry.len() >= 4 + 16 * ((n_k + n_v) * 128 + 2 * n_v),
            work.len() >= chunks * n_v * 560 + 1,
            chunks * 16 >= m + 16,
            lane.len() >= lane_at + 1,
            lanes >= 1,
            pos.len() >= 1,
            o.len() >= m * n_v * 128,
            state.len() >= lanes * n_v * 16384,
            stamp.len() >= lanes
        )
    )]
    pub fn gdn_delta_prepared(
        qkv: &[f32],
        carry: &[f32],
        work: &[u32],
        lane: &[u32],
        lane_at: u32,
        lanes: u32,
        n_k: u32,
        n_v: u32,
        grouped: u32,
        m: u32,
        chunks: u32,
        keep: u32,
        pos: &[u32],
        fault: FaultSink,
        mut o: DisjointSlice<f32>,
        mut state: DisjointSlice<f32>,
        mut stamp: DisjointSlice<u32>,
    ) {
        static mut PACKED: SharedArray<u32, PREPARED_WORDS> = SharedArray::UNINIT;
        static mut SCRATCH: SharedArray<f32, PREPARED_FLOATS> = SharedArray::UNINIT;
        // Offsets into PACKED, in the order PREPARED_WORDS counts them.
        // Part p's Q and K tiles lie at 2·PTILE·p, its keys by time at KT +
        // HEAD·8·p, its inverse and causal pairs at IP + 256·p.
        const COLS: usize = PREPARED_COLUMNS;
        const KT: usize = PLANES * 2 * PTILE;
        const IP: usize = KT + PLANES * HEAD * 8;
        const D: usize = IP + PLANES * 256;
        const B: usize = D + CHUNK;
        const END: usize = B + CHUNK;
        // SAFETY: PACKED is this block's own shared allocation.
        let packed = unsafe { SharedArray::as_raw_mut_ptr(&raw mut PACKED) };
        // SAFETY: SCRATCH is this block's own shared allocation.
        let values = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SCRATCH) };
        let o = o.as_mut_ptr();
        let state = state.as_mut_ptr();
        let stamp = stamp.as_mut_ptr();
        let tid = thread::threadIdx_x() as usize;
        let lane_id = tid % 32;
        let (g, q) = (lane_id / 4, lane_id % 4);
        let wc = tid / 32 * 16;
        let block = thread::blockIdx_x() as usize;
        let h = block / 2;
        let col0 = block % 2 * COLS;
        let (nk, nv, m) = (n_k as usize, n_v as usize, m as usize);
        let kh = if grouped != 0 { h / (nv / nk) } else { h % nk };
        // SAFETY: the lead word, inside work by the contract.
        let lead = unsafe { *work.get_unchecked(chunks as usize * nv * CHUNK_WORDS) } as usize;
        let all = lead + m;
        let rows = CallRows {
            qkv: global_addr(qkv.as_ptr()),
            old: global_addr(carry.as_ptr()),
            lead,
            ch: (2 * nk + nv) * HEAD,
            kv: (nk + nv) * HEAD,
            nk,
        };
        let word = lane[lane_at as usize];
        let slot = (word % lanes) as usize;
        if block == 0 && tid == 0 {
            if word >= lanes {
                fault.raise(FaultSite::DeltaLane);
            }
            // SAFETY: slot < lanes, inside the stamps; block 0's thread 0 is
            // their only reader and writer in the launch.
            let at = unsafe { *stamp.add(slot) };
            if at != pos[0] {
                fault.raise(FaultSite::DeltaStamp);
            }
            // SAFETY: slot < lanes bounds this stamp; block 0's thread 0 alone writes it after
            // reading its old value.
            unsafe { *stamp.add(slot) = pos[0].wrapping_add(m as u32) };
        }
        // The warp's sixteen columns' state, transposed: tile `kt` holds the
        // MMA accumulator fragment of columns `wc ..` by keys `8·kt ..`, so a
        // pair of tiles is a product's A fragment as it stands (`frag_a`).
        let s_base = slot * nv * HEAD * HEAD + (h * HEAD + col0 + wc) * HEAD;
        let mut st = [[0.0f32; 4]; 16];
        for kt in 0usize..16 {
            cuda_device::thread::__unroll_config::<0>();
            for i in 0usize..4 {
                cuda_device::thread::__unroll_config::<0>();
                let (col, key) = (g + i / 2 * 8, kt * 8 + 2 * q + i % 2);
                // SAFETY: the grid gives each (key, column) of lane slot one
                // thread, which reads it here and writes it after the walk.
                st[kt][i] = unsafe { *state.add(s_base + col * HEAD + key) };
            }
        }
        let mut raised = false;
        // The first chunk's global reads; each later chunk's are issued
        // inside the chunk before it.
        // SAFETY: the chunk's rows of the carry, qkv and work, by the contract.
        let mut next =
            unsafe { prepared_reads(rows, work, (0, all.min(CHUNK)), (h, kh, col0, nv)) };
        for chunk in 0..all.div_ceil(CHUNK) {
            let start = chunk * CHUNK;
            let count = (all - start).min(CHUNK);
            let (qk, vr, words) = next;
            // Past this barrier no warp reads the previous chunk's tiles.
            thread::sync_threads();
            for plane in 0usize..PLANES {
                cuda_device::thread::__unroll_config::<0>();
                // SAFETY: part plane's Q and K tiles at 2*PTILE*plane, read
                // by no thread before the following barrier.
                unsafe { chunk_qk_store(packed.add(2 * PTILE * plane), qk, plane) };
                let cell = |i: usize| f32::from_bits(words[i]);
                let inv = chunk_plane(cell(0), cell(1), plane);
                let causal = chunk_plane(cell(2), cell(3), plane);
                // SAFETY: IP + 256·plane + tid < D; thread tid owns pair word
                // tid of part plane's inverse plane, read only after the
                // following barrier.
                unsafe { *packed.add(IP + 256 * plane + tid) = inv };
                // SAFETY: IP + 256·plane + 128 + tid < D; thread tid owns pair
                // word tid of part plane's causal plane, read only after the
                // following barrier.
                unsafe { *packed.add(IP + 256 * plane + 128 + tid) = causal };
            }
            if tid < 3 * CHUNK {
                // SAFETY: D + tid < PREPARED_WORDS for tid < 48; thread tid
                // owns this word, read only after the following barrier.
                unsafe { *packed.add(D + tid) = words[4] };
            }
            for i in 0usize..2 {
                cuda_device::thread::__unroll_config::<0>();
                let f = tid + 128 * i;
                for e in 0usize..4 {
                    cuda_device::thread::__unroll_config::<0>();
                    // SAFETY: row f / 16 of the value tile; each thread owns four cells.
                    unsafe { *values.add(f / 16 * USTRIDE + 4 * (f % 16) + e) = vr[i][e] };
                }
            }
            thread::sync_threads();
            for plane in 0usize..PLANES {
                cuda_device::thread::__unroll_config::<0>();
                // SAFETY: part plane's complete K tile; its keys by time at
                // KT + HEAD*8*plane lie past every tile, read by no thread
                // before the next barrier.
                unsafe {
                    chunk_keys_by_time(packed, 2 * PTILE * plane + PTILE, KT + HEAD * 8 * plane)
                };
            }
            thread::sync_threads();
            // From here a warp reads the chunk's tiles and writes only its
            // own registers and its own sixteen columns of `o`.
            // Sᵀk and Sᵀq over the keys in order, each eight keys' SPLIT_TERMS
            // terms of the state's parts by the keys' and queries' (one key
            // block's parts live at a time); tile `tt` holds rows `8·tt ..`.
            let mut kp = [[0.0f32; 4]; 2];
            let mut qp = [[0.0f32; 4]; 2];
            for kb in 0usize..8 {
                cuda_device::thread::__unroll_config::<0>();
                let parts = frag_parts(st[2 * kb], st[2 * kb + 1]);
                for term in 0usize..SPLIT_TERMS.len() {
                    cuda_device::thread::__unroll_config::<0>();
                    let (ps, pk) = SPLIT_TERMS[term];
                    for tt in 0usize..2 {
                        cuda_device::thread::__unroll_config::<0>();
                        let row = 2 * PTILE * pk + (8 * tt + g) * PSTRIDE + 8 * kb + q;
                        // SAFETY: row 8·tt + g of part pk's complete K tile.
                        kp[tt] = unsafe { frag_mma(parts[ps], packed.add(PTILE + row), kp[tt]) };
                        // SAFETY: the same row of part pk's complete Q tile.
                        qp[tt] = unsafe { frag_mma(parts[ps], packed.add(row), qp[tt]) };
                    }
                }
            }
            // The next chunk's global reads, issued once the projections'
            // fragments are dead, so they stay out of the walk's register
            // peak and their latency hides behind the rest of the chunk.
            if start + CHUNK < all {
                let n = (all - start - CHUNK).min(CHUNK);
                // SAFETY: the next chunk's rows, by the contract.
                next = unsafe { prepared_reads(rows, work, (chunk + 1, n), (h, kh, col0, nv)) };
            }
            // rᵀ: βₜ·(vₜ − Dₜ·Sᵀkₜ), cell (column, time) of the fragments.
            let mut rt = [[0.0f32; 4]; 2];
            for tt in 0usize..2 {
                cuda_device::thread::__unroll_config::<0>();
                for i in 0usize..4 {
                    cuda_device::thread::__unroll_config::<0>();
                    let (col, t) = (wc + g + i / 2 * 8, 8 * tt + 2 * q + i % 2);
                    // SAFETY: rows t of β and D, complete past the barrier.
                    let (b, d) = unsafe {
                        (
                            f32::from_bits(*packed.add(B + t)),
                            f32::from_bits(*packed.add(D + t)),
                        )
                    };
                    // SAFETY: row t of the warp's own value column.
                    let v = unsafe { *values.add(t * USTRIDE + col) };
                    rt[tt][i] = b * (v - d * kp[tt][i]);
                }
            }
            // Row 8·tt + g of each part's plane at `at` (the inverse at 0,
            // the causal product at 128).
            let planes = |at: usize, tt: usize| {
                let row = packed
                    .cast_const()
                    .wrapping_add(IP + at + (8 * tt + g) * 8 + q);
                [row, row.wrapping_add(256), row.wrapping_add(512)]
            };
            // uᵀ = rᵀ·(I + A)⁻ᵀ.
            let r_split = frag_parts(rt[0], rt[1]);
            let mut ut = [[0.0f32; 4]; 2];
            for tt in 0usize..2 {
                cuda_device::thread::__unroll_config::<0>();
                // SAFETY: row 8·tt + g of the complete inverse planes.
                ut[tt] = unsafe { split_mma(r_split, planes(0, tt), [0.0; 4]) };
            }
            let u_split = frag_parts(ut[0], ut[1]);
            // oᵀ = Dₜ·Sᵀqₜ + uᵀ·Pᵀ, P the causal product.
            for tt in 0usize..2 {
                cuda_device::thread::__unroll_config::<0>();
                let mut acc = [0.0f32; 4];
                for i in 0usize..4 {
                    cuda_device::thread::__unroll_config::<0>();
                    let t = 8 * tt + 2 * q + i % 2;
                    // SAFETY: row t of D, complete past the barrier.
                    acc[i] = unsafe { f32::from_bits(*packed.add(D + t)) } * qp[tt][i];
                }
                // SAFETY: row 8·tt + g of the complete causal product planes.
                let y = unsafe { split_mma(u_split, planes(128, tt), acc) };
                for i in 0usize..4 {
                    cuda_device::thread::__unroll_config::<0>();
                    let (col, t) = (wc + g + i / 2 * 8, 8 * tt + 2 * q + i % 2);
                    // A carried row's output is the carrying call's.
                    if t < count && start + t >= lead {
                        if !y[i].is_finite() && !raised {
                            fault.raise(FaultSite::LinearDelta);
                            raised = true;
                        }
                        let row = start + t - lead;
                        // SAFETY: row < m, a column of head h: inside o, one
                        // lane a cell.
                        unsafe { *o.add((row * nv + h) * HEAD + col0 + col) = y[i] };
                    }
                }
            }
            // A chunk the call leaves incomplete stays out of the state: the
            // carry holds its rows for the call that completes it. So does
            // the last chunk of a call that keeps it.
            if count < CHUNK || keep != 0 && start + CHUNK == all {
                continue;
            }
            // The state after the chunk: D·Sᵀ + (u ⊙ D/Dₜ)ᵀ·K.
            for tt in 0usize..2 {
                cuda_device::thread::__unroll_config::<0>();
                for i in 0usize..4 {
                    cuda_device::thread::__unroll_config::<0>();
                    let t = 8 * tt + 2 * q + i % 2;
                    // SAFETY: row t of the final factors, complete past the barrier.
                    ut[tt][i] *= unsafe { f32::from_bits(*packed.add(END + t)) };
                }
            }
            let e_split = frag_parts(ut[0], ut[1]);
            // SAFETY: the chunk's last row of D.
            let d = unsafe { f32::from_bits(*packed.add(D + CHUNK - 1)) };
            for kt in 0usize..16 {
                cuda_device::thread::__unroll_config::<0>();
                let row = packed.cast_const().wrapping_add(KT + (8 * kt + g) * 8 + q);
                let keys = [
                    row,
                    row.wrapping_add(HEAD * 8),
                    row.wrapping_add(2 * HEAD * 8),
                ];
                for i in 0usize..4 {
                    cuda_device::thread::__unroll_config::<0>();
                    st[kt][i] *= d;
                }
                // SAFETY: keys 8·kt + g of each part's complete keys by time.
                st[kt] = unsafe { split_mma(e_split, keys, st[kt]) };
                if !quad_finite(st[kt]) && !raised {
                    fault.raise(FaultSite::LinearDelta);
                    raised = true;
                }
            }
        }
        for kt in 0usize..16 {
            cuda_device::thread::__unroll_config::<0>();
            for i in 0usize..4 {
                cuda_device::thread::__unroll_config::<0>();
                let (col, key) = (g + i / 2 * 8, kt * 8 + 2 * q + i % 2);
                // SAFETY: the cell this thread read before the walk.
                unsafe { *state.add(s_base + col * HEAD + key) = st[kt][i] };
            }
        }
    }

    /// The prompt form's last launch (module doc, "Carry"): the rows of the
    /// last chunk of the call's rows into `carry` when the call leaves it
    /// incomplete or keeps it (`keep`). Slot `s` holds the chunk's row `s`; a slot below the
    /// carried rows the chunk starts with keeps its row, a slot past the
    /// chunk's rows is zero. Block `b < n_k + n_v` writes head `b` of the
    /// rows (the key heads, then the value heads), block `n_k + n_v` their β
    /// and decays and, on thread 0, the header: the count and `pos[0] + m`.
    /// It reads the lead word `gdn_chunk_prepare` wrote, never the carry, so
    /// no block reads what another writes.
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
            qkv.len() >= m * (2 * n_k + n_v) * 128,
            beta.len() >= m * n_v,
            decay.len() >= m * n_v,
            work.len() >= chunks * n_v * 560 + 1,
            chunks * 16 >= m + 16,
            pos.len() >= 1,
            carry.len() >= 4 + 16 * ((n_k + n_v) * 128 + 2 * n_v)
        )
    )]
    pub fn gdn_carry_keep(
        qkv: &[f32],
        beta: &[f32],
        decay: &[f32],
        work: &[u32],
        pos: &[u32],
        n_k: u32,
        n_v: u32,
        m: u32,
        chunks: u32,
        keep: u32,
        mut carry: DisjointSlice<f32>,
    ) {
        let tid = thread::threadIdx_x() as usize;
        let b = thread::blockIdx_x() as usize;
        let (nk, nv, m) = (n_k as usize, n_v as usize, m as usize);
        let (ch, kv) = ((2 * nk + nv) * HEAD, (nk + nv) * HEAD);
        // SAFETY: the lead word, inside work by the contract.
        let lead = unsafe { *work.get_unchecked(chunks as usize * nv * CHUNK_WORDS) } as usize;
        let all = lead + m;
        // The last chunk starts at call row `last`; it holds `held` rows when
        // incomplete or kept, and slots below `from` the rows the call
        // carried in.
        let last = (all - 1) / CHUNK * CHUNK;
        let held = if all - last < CHUNK || keep != 0 {
            all - last
        } else {
            0
        };
        let from = lead.saturating_sub(last);
        let carry = carry.as_mut_ptr();
        if b < nk + nv {
            for s in 0..CARRY_ROWS {
                if s >= from || s >= held {
                    let v = if s < held {
                        // SAFETY: word tid of head b of qkv row last + s −
                        // lead < m: the key heads (nk + b < 2·nk), then the
                        // value heads past them.
                        unsafe {
                            *qkv.get_unchecked((last + s - lead) * ch + (nk + b) * HEAD + tid)
                        }
                    } else {
                        0.0
                    };
                    // SAFETY: slot s < CARRY_ROWS, head b: inside the carry,
                    // this thread's word alone.
                    unsafe { *carry.add(carry_row(s, kv) + b * HEAD + tid) = v };
                }
            }
        } else if b == nk + nv {
            let mut f = tid;
            while f < CARRY_ROWS * nv {
                let (s, h) = (f / nv, f % nv);
                if s >= from || s >= held {
                    let (bt, dt) = if s < held {
                        let at = (last + s - lead) * nv + h;
                        (beta[at], decay[at])
                    } else {
                        (0.0, 0.0)
                    };
                    let at = carry_beta(s, h, kv, nv);
                    // SAFETY: slot s's β of head h, inside the carry; this
                    // thread's alone.
                    unsafe { *carry.add(at) = bt };
                    // SAFETY: slot s < CARRY_ROWS and h < nv put this decay word CARRY_ROWS·nv
                    // past the β word, inside the carry; this thread's alone.
                    unsafe { *carry.add(at + CARRY_ROWS * nv) = dt };
                }
                f += 128;
            }
            if tid == 0 {
                // SAFETY: word 0 is inside CARRY_HEAD; thread 0 of block nk+nv alone writes this
                // header word.
                unsafe { *carry = f32::from_bits(held as u32) };
                // SAFETY: word 1 is inside CARRY_HEAD; thread 0 of block nk+nv alone writes this
                // header word.
                unsafe { *carry.add(1) = f32::from_bits(pos[0].wrapping_add(m as u32)) };
            }
        }
    }

    /// [`kda_delta`] over `lanes` lanes with their stamps, from row `row` of
    /// a verify (module doc): lane [`read_lane`]`(c, row)` read, checked
    /// against `pos[0]`, and written in place (`each == 0`, `row == 0`) or
    /// token `j` into lane [`row_lane`]`(c, row + j)` (`each != 0`, `row + m
    /// <= lanes`), `c = lane[lane_at] mod lanes`.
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
            qkv.len() >= m * (2 * n_k + n_v) * 128,
            beta.len() >= m * n_v,
            decay.len() >= m * n_v * 128,
            lane.len() >= lane_at + 1,
            lanes >= 1,
            pos.len() >= 1,
            o.len() >= m * n_v * 128,
            state.len() >= lanes * n_v * 16384,
            stamp.len() >= lanes
        )
    )]
    pub fn kda_delta_lanes(
        qkv: &[f32],
        beta: &[f32],
        decay: &[f32],
        lane: &[u32],
        lane_at: u32,
        lanes: u32,
        n_k: u32,
        n_v: u32,
        grouped: u32,
        m: u32,
        each: u32,
        row: u32,
        pos: &[u32],
        fault: FaultSink,
        mut o: DisjointSlice<f32>,
        mut state: DisjointSlice<f32>,
        mut stamp: DisjointSlice<u32>,
    ) {
        let o = o.as_mut_ptr();
        let state = state.as_mut_ptr();
        let stamp = stamp.as_mut_ptr();
        // SAFETY: the launch contract holds the lengths the body names, the
        // lane word, `lanes >= 1`, `pos[0]`, `lanes` stamps and the m·n_v·HEAD
        // decay values the body reads for DECAY_KEY; `o`, `state` and `stamp`
        // are this launch's own outputs, the state read and written by the
        // thread that owns each key and the stamps by block 0's thread 0 alone
        // (the body's doc); the launcher checks n_k divides n_v, `row <
        // lanes`, row 0 in place mode and `row + m <= lanes` in row mode.
        unsafe {
            delta_lanes_body::<DECAY_KEY, false>(
                qkv,
                beta,
                decay,
                lane,
                lane_at,
                lanes,
                n_k,
                n_v,
                grouped,
                (m, each, row),
                thread::blockIdx_x() as usize,
                pos,
                (qkv, 0),
                fault,
                o,
                state,
                stamp,
                core::ptr::null_mut(),
            );
        }
    }
}

/// The kernels' `grouped` argument for `map`: 1 for grouped value heads, 0 for tiled ones.
pub(super) fn grouped_arg(map: KHeadMap) -> u32 {
    u32::from(map == KHeadMap::Grouped)
}

/// [`DeltaKernels::enqueue_delta`]'s and [`DeltaKernels::enqueue_kda_delta`]'s
/// arguments: `m` tokens of the conv's output `qkv` (`[m][C]`), β
/// (`[m][n_v]`) and decay (`[m][n_v]`, or `[m][n_v][HEAD]` per key), the lane word
/// `lane[lane_at]` (a word of the body's parameter image), the output `o`
/// (`[m][n_v][HEAD]`), and the state (`[lanes][n_v][HEAD][HEAD]`,
/// value-major), whose lane the call reads and overwrites with the state
/// after its last token.
pub struct DeltaArgs<'a> {
    pub qkv: &'a DeviceBuffer<f32>,
    pub beta: &'a DeviceBuffer<f32>,
    pub decay: &'a DeviceBuffer<f32>,
    pub lane: &'a DeviceBuffer<u32>,
    pub lane_at: usize,
    /// Lanes of `state`: 1 for [`DeltaKernels::enqueue_delta`] and
    /// [`DeltaKernels::enqueue_kda_delta`], any for the stamped entries.
    pub lanes: usize,
    pub shape: LinearShape,
    pub m: usize,
    pub fault: FaultSink,
    pub o: &'a mut DeviceBuffer<f32>,
    pub state: &'a mut DeviceBuffer<f32>,
}

/// One sequence of [`DeltaKernels::enqueue_delta_seqs`]: its rows of the
/// launch, its lane word (`lane[0]`), its state, and its stamped store's buffers.
pub(crate) struct DeltaSeq<'a> {
    pub(crate) rows: Range<usize>,
    pub(crate) lane: &'a DeviceBuffer<u32>,
    pub(crate) state: &'a mut DeviceBuffer<f32>,
    pub(crate) stamped: DeltaStamped<'a>,
}

/// A stamped sequence's own buffers: its carry (`None` on a store whose
/// prompt does not run the chunked rule), its stamps, and a verify's record
/// (`None`: the step in place, `gdn_delta_lanes`').
pub(crate) struct DeltaStamped<'a> {
    pub(crate) carry: Option<&'a DeviceBuffer<f32>>,
    pub(crate) stamp: &'a mut DeviceBuffer<u32>,
    pub(crate) record: Option<&'a mut DeviceBuffer<f32>>,
}

/// The entry a sequence of [`DeltaKernels::enqueue_delta_seqs`] runs.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SeqLaunch {
    /// `gdn_delta_lanes_seqs`: a stamped lane's step in place.
    InPlace,
    /// `gdn_delta_recovery_seqs`: a verify recorded into its record.
    Verify,
}

impl SeqLaunch {
    fn of(q: &DeltaSeq<'_>) -> SeqLaunch {
        match q.stamped.record {
            None => SeqLaunch::InPlace,
            Some(_) => SeqLaunch::Verify,
        }
    }
}

/// [`DeltaKernels::enqueue_delta_seqs`]'s arguments: the rows of every
/// sequence of `qkv`, `beta`, `decay`, `pos` and `o` as [`DeltaArgs`] and
/// [`DeltaLanesArgs`] name them, the lanes every sequence's state holds, and
/// each sequence's own in `seqs`.
pub(crate) struct DeltaSeqsArgs<'a, 's> {
    pub(crate) qkv: &'a DeviceBuffer<f32>,
    pub(crate) beta: &'a DeviceBuffer<f32>,
    pub(crate) decay: &'a DeviceBuffer<f32>,
    pub(crate) pos: &'a DeviceBuffer<u32>,
    pub(crate) lanes: usize,
    pub(crate) shape: LinearShape,
    pub(crate) fault: FaultSink,
    pub(crate) o: &'a mut DeviceBuffer<f32>,
    pub(crate) seqs: &'s [DeltaSeq<'a>],
}

/// The walk of the prompt form's second launch: two kernels of one rule,
/// each held to `gate_linear`'s `prompt` clauses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromptWalk {
    /// `gdn_delta_prepared`: every product in BF16 parts.
    Parts,
    /// `gdn_delta_staged` ([`super::delta_staged`]): half the warps stage the
    /// chunk ahead, and the state's products run in 8-bit digits.
    Staged,
}

/// The walk [`DeltaKernels::enqueue_delta_prompt`] takes. A lane and a carry
/// either walk leaves are the other's to go on from; their low bits differ.
pub const PROMPT_WALK: PromptWalk = PromptWalk::Parts;

/// The loaded module. Owns no stream: each enqueue takes the engine stream.
pub struct DeltaKernels {
    module: delta_kernels::LoadedModule,
    staged: staged_kernels::LoadedModule,
    verify: DeltaVerifyKernels,
}

impl DeltaKernels {
    /// Load this file's device bundle into `ctx`. Load-time only.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<DeltaKernels, GpuError> {
        // SAFETY: this package owns the embedded device bundle produced for
        // the module above; the launcher checks its launch contract.
        let module = unsafe { crate::shared_module!(delta_kernels, ctx)? };
        // SAFETY: as above, for `delta_staged`'s module.
        let staged = unsafe { crate::shared_module!(staged_kernels, ctx)? };
        let verify = DeltaVerifyKernels::load(ctx)?;
        Ok(DeltaKernels {
            module,
            staged,
            verify,
        })
    }

    /// Enqueue the delta step of `args.m` tokens with one decay per value
    /// head (`decay` `[m][n_v]`): `8·n_v` blocks of 128 threads, the state
    /// read and written in place. Refuses `lanes` other than 1 by name.
    /// Asynchronous, allocation-free, capturable.
    pub fn enqueue_delta(&self, stream: &CudaStream, args: DeltaArgs<'_>) -> Result<(), GpuError> {
        self.enqueue::<DECAY_HEAD>(stream, args, "enqueue_delta")
    }

    /// [`enqueue_delta`](Self::enqueue_delta) with one decay per (value
    /// head, key channel): `decay` `[m][n_v][HEAD]`, refused by name when
    /// shorter.
    pub fn enqueue_kda_delta(
        &self,
        stream: &CudaStream,
        args: DeltaArgs<'_>,
    ) -> Result<(), GpuError> {
        self.enqueue::<DECAY_KEY>(stream, args, "enqueue_kda_delta")
    }

    fn enqueue<const DECAY: u32>(
        &self,
        stream: &CudaStream,
        args: DeltaArgs<'_>,
        what: &'static str,
    ) -> Result<(), GpuError> {
        let DeltaArgs {
            qkv,
            beta,
            decay,
            lane,
            lane_at,
            lanes,
            shape,
            m,
            fault,
            o,
            state,
        } = args;
        shape.check(what)?;
        if m == 0 {
            return Err(GpuError::shape(what, "need m >= 1, got m=0".to_owned()));
        }
        if lanes != 1 {
            return Err(GpuError::shape(
                what,
                format!(
                    "lanes={lanes}: only one state lane is built; more lanes need the \
                     per-token lane store (token j into lane (c + j) mod lanes), which is not"
                ),
            ));
        }
        let nv = shape.n_v;
        let decay_len = if DECAY == DECAY_HEAD {
            m * nv
        } else {
            m * nv * HEAD
        };
        let lens = [
            ("qkv", qkv.len(), m * shape.channels()),
            ("beta", beta.len(), m * nv),
            ("decay", decay.len(), decay_len),
            ("lane", lane.len(), lane_at + 1),
            ("o", o.len(), m * nv * HEAD),
            ("state", state.len(), lanes * shape.state_len()),
        ];
        if let Some((name, got, need)) = lens.iter().find(|(_, got, need)| got < need) {
            return Err(GpuError::shape(
                what,
                format!("{name}.len() {got} < {need}"),
            ));
        }
        check_vector_bases(what, qkv, state, None)?;
        let grid = launch_u32(what, "grid", nv * (HEAD / COLUMNS_PER_BLOCK))?;
        let n_k = launch_u32(what, "n_k", shape.n_k)?;
        let n_v = launch_u32(what, "n_v", nv)?;
        let m = launch_u32(what, "m", m)?;
        let lane_at = launch_u32(what, "lane_at", lane_at)?;
        let lanes = launch_u32(what, "lanes", lanes)?;
        let cfg = LaunchConfig1D::new(grid, BLOCK, 0);
        let map = grouped_arg(shape.map);
        if DECAY == DECAY_HEAD {
            let prep = self.module.prepare_gdn_delta(cfg)?;
            self.module.gdn_delta(
                stream, &prep, qkv, beta, decay, lane, lane_at, lanes, n_k, n_v, map, m, fault, o,
                state,
            )?;
        } else {
            let prep = self.module.prepare_kda_delta(cfg)?;
            self.module.kda_delta(
                stream, &prep, qkv, beta, decay, lane, lane_at, lanes, n_k, n_v, map, m, fault, o,
                state,
            )?;
        }
        Ok(())
    }
}

/// The host twin of [`lane_dot`] and [`column_sum`] over one column's
/// `HEAD` values `a`, `b` (key order): the eight lanes' sums, then the
/// butterfly.
#[must_use]
pub fn column_dot_host(a: &[f32], b: &[f32]) -> f32 {
    let lanes: Vec<f32> = (0..LANES_PER_COLUMN)
        .map(|j| {
            let at = |i: usize| key_of(j, i);
            let mut p: [f32; 4] = std::array::from_fn(|c| a[at(c)] * b[at(c)]);
            for r in 1..4 {
                for (c, pc) in p.iter_mut().enumerate() {
                    *pc = a[at(4 * r + c)].mul_add(b[at(4 * r + c)], *pc);
                }
            }
            (p[0] + p[1]) + (p[2] + p[3])
        })
        .collect();
    super::butterfly_f32(&lanes)
}

/// What [`delta_host`] computes: `o` (`[m][n_v][HEAD]`) and the whole state
/// buffer after the call (`[lanes][n_v][HEAD][HEAD]`).
pub struct DeltaOut {
    pub o: Vec<f32>,
    pub state: Vec<f32>,
}

/// The host rule of [`DeltaKernels::enqueue_delta`]: the module doc's
/// numeric contract, op for op, one thread per value head, on lane `lane
/// mod lanes` of `state` (`lanes` lanes), in place; `decay` `[m][n_v]`.
///
/// # Panics
///
/// When a slice is shorter than [`DeltaArgs`]'s lengths for `shape`, `m`
/// and `lanes`, or `lanes` is not 1 (the launcher's refusal).
#[allow(
    clippy::too_many_arguments,
    reason = "the host twin of one launch: its inputs, each named as the launch names them"
)]
#[must_use]
pub fn delta_host(
    qkv: &[f32],
    beta: &[f32],
    decay: &[f32],
    state: &[f32],
    lanes: usize,
    lane: u32,
    shape: LinearShape,
    m: usize,
) -> DeltaOut {
    delta_rule_host::<DECAY_HEAD>(qkv, beta, decay, state, lanes, lane, shape, m)
}

/// The host rule of the rows `carry` holds for position `p0` (module doc,
/// "Carry") taken into `lane`, one lane of `shape`'s state: what
/// `gdn_delta_lanes` from `p0` does to its lane before its first token,
/// [`delta_host`] over the carried rows; `lane` itself when the carry holds
/// none for `p0`.
///
/// # Panics
///
/// When `carry` is shorter than `shape`'s carry, its count exceeds
/// [`CARRY_ROWS`], or `lane` is shorter than a lane.
#[must_use]
pub fn carry_fold_host(carry: &[f32], lane: &[f32], p0: u32, shape: LinearShape) -> Vec<f32> {
    let Some(held) = held_rows(carry[0].to_bits() as usize, carry[1].to_bits(), p0) else {
        panic!("carry_fold_host: carry count exceeds CARRY_ROWS")
    };
    if held == 0 {
        return lane.to_vec();
    }
    let (n_k, n_v) = (shape.n_k, shape.n_v);
    let kv = (n_k + n_v) * HEAD;
    let mut qkv = Vec::with_capacity(held * shape.channels());
    let (mut beta, mut decay) = (Vec::new(), Vec::new());
    for t in 0..held {
        // A carried row keeps no query: its output is not this rule's.
        qkv.extend(std::iter::repeat_n(0.0, n_k * HEAD));
        qkv.extend_from_slice(&carry[carry_row(t, kv)..carry_row(t + 1, kv)]);
        let b = carry_beta(t, 0, kv, n_v);
        beta.extend_from_slice(&carry[b..b + n_v]);
        let d = b + CARRY_ROWS * n_v;
        decay.extend_from_slice(&carry[d..d + n_v]);
    }
    delta_host(&qkv, &beta, &decay, lane, 1, 0, shape, held).state
}

/// The host rule of [`DeltaKernels::enqueue_kda_delta`]: [`delta_host`]
/// with `decay` `[m][n_v][HEAD]`, key `i`'s decay scaling state key `i`.
///
/// # Panics
///
/// As [`delta_host`], `decay` shorter than `m·n_v·HEAD` included.
#[allow(
    clippy::too_many_arguments,
    reason = "the host twin of one launch: its inputs, each named as the launch names them"
)]
#[must_use]
pub fn kda_delta_host(
    qkv: &[f32],
    beta: &[f32],
    decay: &[f32],
    state: &[f32],
    lanes: usize,
    lane: u32,
    shape: LinearShape,
    m: usize,
) -> DeltaOut {
    delta_rule_host::<DECAY_KEY>(qkv, beta, decay, state, lanes, lane, shape, m)
}

#[allow(
    clippy::too_many_arguments,
    reason = "the host twin of one launch: its inputs, each named as the launch names them"
)]
fn delta_rule_host<const DECAY: u32>(
    qkv: &[f32],
    beta: &[f32],
    decay: &[f32],
    state: &[f32],
    lanes: usize,
    lane: u32,
    shape: LinearShape,
    m: usize,
) -> DeltaOut {
    assert!(
        lanes == 1,
        "delta_host: lanes={lanes}, only one state lane is built"
    );
    let (n_k, n_v) = (shape.n_k, shape.n_v);
    let ch = shape.channels();
    let mut o = vec![0.0f32; m * n_v * HEAD];
    let mut state = state[..lanes * shape.state_len()].to_vec();
    let at = (lane as usize % lanes) * shape.state_len();
    std::thread::scope(|sc| {
        let mut o_heads: Vec<Vec<f32>> = Vec::with_capacity(n_v);
        let handles: Vec<_> = state[at..at + shape.state_len()]
            .chunks_mut(HEAD * HEAD)
            .enumerate()
            .map(|(h, sh)| {
                sc.spawn(move || {
                    let kh = shape.map.k_head(h, n_k, n_v);
                    let mut oh = vec![0.0f32; m * HEAD];
                    for (col, s) in sh.chunks_mut(HEAD).enumerate() {
                        for t in 0..m {
                            let row = &qkv[t * ch..(t + 1) * ch];
                            let q = &row[kh * HEAD..(kh + 1) * HEAD];
                            let k = &row[(n_k + kh) * HEAD..(n_k + kh + 1) * HEAD];
                            let v = row[2 * n_k * HEAD + h * HEAD + col];
                            let bt = beta[t * n_v + h];
                            if DECAY == DECAY_HEAD {
                                let dc = decay[t * n_v + h];
                                for si in s.iter_mut() {
                                    *si *= dc;
                                }
                            } else {
                                let dk = &decay[(t * n_v + h) * HEAD..(t * n_v + h + 1) * HEAD];
                                for (si, &di) in s.iter_mut().zip(dk) {
                                    *si *= di;
                                }
                            }
                            let u = (v - column_dot_host(s, k)) * bt;
                            for (si, &ki) in s.iter_mut().zip(k) {
                                *si = ki.mul_add(u, *si);
                            }
                            oh[t * HEAD + col] = column_dot_host(s, q);
                        }
                    }
                    oh
                })
            })
            .collect();
        for hd in handles {
            o_heads.push(hd.join().expect("a delta_host head thread panicked"));
        }
        for (h, oh) in o_heads.iter().enumerate() {
            for t in 0..m {
                o[(t * n_v + h) * HEAD..(t * n_v + h + 1) * HEAD]
                    .copy_from_slice(&oh[t * HEAD..(t + 1) * HEAD]);
            }
        }
    });
    DeltaOut { o, state }
}

/// The stamp of a lane no call has written: no position a call starts at,
/// so reading the lane raises [`FaultSite::DeltaStamp`].
pub const NEVER: u32 = u32::MAX;

/// The lane row `j` of a verify writes when the verify's lanes start from
/// the committed lane `c`: `(c + j) mod lanes`. A host that keeps the first
/// `k` rows moves the lane word to `row_lane(c, k − 1)`.
#[must_use]
pub const fn row_lane(c: u32, j: u32, lanes: u32) -> u32 {
    (c + j) % lanes
}

/// The lane word after a verify from the committed lane `c` keeps its first
/// `k` rows (`k >= 1`): the lane row `k − 1` wrote, `row_lane(c, k − 1)`.
/// A kept count of 0 has no lane (the verify's row 0 always stays), and is
/// refused by name.
///
/// # Panics
///
/// On `k == 0`, by name (in a const context, a compile error).
#[must_use]
pub const fn kept_lane(c: u32, k: u32, lanes: u32) -> u32 {
    assert!(k >= 1, "kept_lane: a verify keeps at least its first row");
    row_lane(c, k - 1, lanes)
}

/// The lane row `row` of a verify reads when the verify's lanes start from
/// the committed lane `c`: the lane the row before it wrote, `c` itself for
/// row 0.
#[must_use]
pub const fn read_lane(c: u32, row: u32, lanes: u32) -> u32 {
    if row == 0 { c } else { (c + row - 1) % lanes }
}

/// One row's inputs to a [`delta_lanes_body`] thread's rule: its keys and
/// queries, its per-key decays (`DECAY_KEY`, else zeros), and the row's
/// value, β and head decay (`DECAY_HEAD`, else zero).
#[derive(Clone, Copy)]
pub(super) struct LaneRow {
    pub(super) k: [f32; KEYS_PER_LANE],
    pub(super) q: [f32; KEYS_PER_LANE],
    pub(super) dk: [f32; KEYS_PER_LANE],
    pub(super) vt: f32,
    pub(super) bt: f32,
    pub(super) dh: f32,
}

impl LaneRow {
    /// The row a replay, which reads its record instead, never uses.
    const ZERO: Self = Self {
        k: [0.0; KEYS_PER_LANE],
        q: [0.0; KEYS_PER_LANE],
        dk: [0.0; KEYS_PER_LANE],
        vt: 0.0,
        bt: 0.0,
        dh: 0.0,
    };
}

/// Where a [`delta_lanes_body`] thread reads a call's rows: `qkv` rows of
/// `ch` words (its key head at `k_at`, query head at `q_at`, value column
/// at `v_at`), `beta` and `decay` rows of `n_v` heads, for value head `h`
/// and lane `j` of its column.
#[derive(Clone, Copy)]
struct LaneRows<'a> {
    qkv: &'a [f32],
    beta: &'a [f32],
    decay: &'a [f32],
    ch: usize,
    k_at: usize,
    q_at: usize,
    v_at: usize,
    n_v: usize,
    h: usize,
    j: usize,
}

/// Where a [`delta_lanes_body`] thread's rows come from.
pub(super) trait RowSource: Copy {
    /// Row 0 is plain loads, issued before the state's; else it holds a
    /// barrier, and the state's loads go first.
    const EARLY: bool;

    /// Row `t`'s [`LaneRow`] for `DECAY`.
    ///
    /// # Safety
    ///
    /// `t < m` of a call whose inputs hold [`delta_lanes_body`]'s lengths; no
    /// launch writes them while this one runs. Every thread of the block
    /// calls it once a row.
    unsafe fn row<const DECAY: u32>(self, t: usize) -> LaneRow;
}

impl RowSource for LaneRows<'_> {
    const EARLY: bool = true;

    #[inline(always)]
    unsafe fn row<const DECAY: u32>(self, t: usize) -> LaneRow {
        let Self {
            qkv,
            beta,
            decay,
            ch,
            k_at,
            q_at,
            v_at,
            n_v,
            h,
            j,
        } = self;
        let row_at = t * ch;
        let qkv_g = global_addr(qkv.as_ptr());
        // SAFETY: this aligned key head lies inside qkv's row t < m.
        let k = unsafe { lane_keys::<true>(qkv_g + 4 * (row_at + k_at) as u64, j) };
        // SAFETY: this aligned query head lies inside qkv's row t < m.
        let q = unsafe { lane_keys::<true>(qkv_g + 4 * (row_at + q_at) as u64, j) };
        let dk = if DECAY == DECAY_HEAD {
            [0.0f32; KEYS_PER_LANE]
        } else {
            // SAFETY: the per-key decay row (t·n_v + h)·HEAD .. + HEAD is
            // inside decay's m·n_v·HEAD values for DECAY_KEY, a multiple of
            // four floats from an aligned base.
            unsafe {
                lane_keys::<true>(
                    global_addr(decay.as_ptr()) + 4 * ((t * n_v + h) * HEAD) as u64,
                    j,
                )
            }
        };
        // SAFETY: row_at + v_at < m * ch, inside qkv.
        let vt = unsafe { *qkv.get_unchecked(row_at + v_at) };
        // SAFETY: t * n_v + h < m * n_v, inside beta.
        let bt = unsafe { *beta.get_unchecked(t * n_v + h) };
        let dh = if DECAY == DECAY_HEAD {
            // SAFETY: t * n_v + h < m * n_v, inside per-head decay.
            unsafe { *decay.get_unchecked(t * n_v + h) }
        } else {
            0.0
        };
        LaneRow {
            k,
            q,
            dk,
            vt,
            bt,
            dh,
        }
    }
}

/// The loop of one block of `gdn_delta_lanes` and `kda_delta_lanes` (module
/// doc): [`delta_body`]'s loop for `DECAY` over lane [`read_lane`]`(c, row)`,
/// `c = lane[lane_at] mod lanes`, as the call's block `b` (head `b / 8`),
/// with the stamp check and writes and the carry's count check on block 0's
/// thread 0 (the stamp read before the rows, checked and written after
/// them) and the state stored per row (`each != 0`) or once after the last
/// token. For `DECAY_HEAD` with `carried`, the rows `carry` holds for
/// `pos[0]` come first, their outputs not written (module doc, "Carry").
///
/// # Safety
///
/// [`delta_body`]'s contract for `DECAY`, and `pos` holds a word unless
/// `RECOVERY && each == 0`. `stamp` addresses `lanes` writable u32s no
/// other launch touches, `row == 0` when `each == 0` or `carried != 0`,
/// `row + m <= lanes` when `each != 0` and not `RECOVERY`, and with
/// `carried` `carry` is a whole carry of the shape no launch writes while
/// this one runs. With `RECOVERY`, `record` addresses `m` record rows
/// ([`recovery_record_len`]), 16-byte aligned, that no other launch touches
/// and no state overlaps; otherwise it is never read.
#[allow(
    clippy::too_many_arguments,
    reason = "the kernel entry's arguments, forwarded flat"
)]
#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
unsafe fn delta_lanes_body<const DECAY: u32, const RECOVERY: bool>(
    qkv: &[f32],
    beta: &[f32],
    decay: &[f32],
    lane_word: &[u32],
    lane_at: u32,
    lanes: u32,
    n_k: u32,
    n_v: u32,
    grouped: u32,
    (m, each, row): (u32, u32, u32),
    b: usize,
    pos: &[u32],
    (carry, carried): (&[f32], u32),
    fault: FaultSink,
    o: *mut f32,
    state: *mut f32,
    stamp: *mut u32,
    record: *mut f32,
) {
    let (nk, nv) = (n_k as usize, n_v as usize);
    let blocks_per_head = HEAD / COLUMNS_PER_BLOCK;
    let tid = thread::threadIdx_x() as usize;
    let (h, lane) = (b / blocks_per_head, tid % 32);
    let col = (b % blocks_per_head) * COLUMNS_PER_BLOCK + (tid / 32) * 4 + lane / LANES_PER_COLUMN;
    let kh = if grouped != 0 { h / (nv / nk) } else { h % nk };
    let rows = LaneRows {
        qkv,
        beta,
        decay,
        ch: (2 * nk + nv) * HEAD,
        k_at: (nk + kh) * HEAD,
        q_at: kh * HEAD,
        v_at: 2 * nk * HEAD + h * HEAD + col,
        n_v: nv,
        h,
        j: lane % LANES_PER_COLUMN,
    };
    // SAFETY: this fn's contract, `rows` over the call's slices; a block past
    // the heads reads none of them (the body returns first).
    unsafe {
        delta_lanes_over::<DECAY, RECOVERY, _>(
            rows,
            lane_word,
            lane_at,
            lanes,
            n_k,
            n_v,
            grouped,
            (m, each, row),
            b,
            pos,
            (carry, carried),
            fault,
            o,
            state,
            stamp,
            record,
        );
    }
}

/// [`delta_lanes_body`] over the rows `rows` gives.
///
/// # Safety
///
/// [`delta_lanes_body`]'s contract, `rows` in place of its `qkv`, `beta` and
/// `decay`: a source of the call's `m` rows for this thread.
#[allow(
    clippy::too_many_arguments,
    reason = "the kernel entry's arguments, forwarded flat"
)]
#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
pub(super) unsafe fn delta_lanes_over<const DECAY: u32, const RECOVERY: bool, S: RowSource>(
    rows: S,
    lane_word: &[u32],
    lane_at: u32,
    lanes: u32,
    n_k: u32,
    n_v: u32,
    grouped: u32,
    (m, each, row): (u32, u32, u32),
    b: usize,
    pos: &[u32],
    (carry, carried): (&[f32], u32),
    fault: FaultSink,
    o: *mut f32,
    state: *mut f32,
    stamp: *mut u32,
    record: *mut f32,
) {
    let tid = thread::threadIdx_x() as usize;
    let lane = tid % 32;
    let j = lane % LANES_PER_COLUMN;
    let blocks_per_head = HEAD / COLUMNS_PER_BLOCK;
    let h = b / blocks_per_head;
    let (n_k, n_v, m) = (n_k as usize, n_v as usize, m as usize);
    // SAFETY: lane_at < lane_word.len(), checked by the launcher.
    let word = unsafe { *lane_word.get_unchecked(lane_at as usize) };
    if word >= lanes && tid == 0 {
        fault.raise(FaultSite::DeltaLane);
    }
    let c = word % lanes;
    let target = if RECOVERY && each == 0 {
        row_lane(c, m as u32 - 1, lanes)
    } else {
        c
    };
    let lane_len = n_v * HEAD * HEAD;
    let p0 = if RECOVERY && each == 0 {
        // SAFETY: the first record's unused decay words hold its position
        // and row count, inside the record's first row, written once before
        // replay on this stream.
        let p = unsafe { *record.add(2 * HEAD + 1).cast::<u32>() };
        // SAFETY: m >= 1 and n_v >= 1 put 2*HEAD + 2 inside the record;
        // its recording launch finishes before replay reads this count.
        let rows = unsafe { *record.add(2 * HEAD + 2).cast::<u32>() };
        if rows == 0 || m > rows as usize {
            if tid == 0 {
                fault.raise(FaultSite::DeltaStamp);
            }
            return;
        }
        p
    } else {
        // SAFETY: pos holds at least one word, checked by the launcher.
        unsafe { *pos.get_unchecked(0) }
    };
    if RECOVERY && each != 0 && b == 0 && tid == 0 {
        // SAFETY: the first record's position and count words, outside its
        // key, update and head decay words and inside its first row; only
        // this thread writes them.
        unsafe {
            *record.add(2 * HEAD + 1).cast::<u32>() = p0;
            *record.add(2 * HEAD + 2).cast::<u32>() = m as u32;
        }
    }
    let rin = if row == 0 { c } else { (c + row - 1) % lanes };
    let books = b == 0 && tid == 0;
    // The stamp is read here and checked and written after the rows, so its
    // load stays off the block's path to the state.
    let stamped = if books {
        // SAFETY: rin < lanes, inside the stamps; only this thread reads
        // or writes stamps, and it reads the input before writing.
        unsafe { *stamp.add(rin as usize) }
    } else {
        p0
    };
    if h >= n_v {
        return; // block-uniform
    }
    let col = (b % blocks_per_head) * COLUMNS_PER_BLOCK + (tid / 32) * 4 + lane / LANES_PER_COLUMN;
    let kh = if grouped != 0 {
        h / (n_v / n_k)
    } else {
        h % n_k
    };
    let col_at = (b * COLUMNS_PER_BLOCK + tid / LANES_PER_COLUMN) * HEAD;
    let s_at = rin as usize * lane_len + col_at;
    // Row 0's loads depend on neither the lane word nor the carry's header,
    // so they issue before the state's load and the carry's loop.
    let first = if !S::EARLY || (RECOVERY && each == 0) {
        LaneRow::ZERO
    } else {
        // SAFETY: m >= 1 (the launcher refuses m = 0), so row 0 is the call's.
        unsafe { rows.row::<DECAY>(0) }
    };

    // SAFETY: as in `delta_body`: the column inside lane rin of the state
    // (`rin < lanes`), 16-byte aligned; the state is read before this
    // thread writes its keys of any lane, and no other thread touches them.
    let state_g = global_addr(state.cast_const());
    let record_g = global_addr(record.cast_const());
    // SAFETY: s_at + HEAD <= lanes·n_v·HEAD·HEAD, the column inside state.
    let mut s = unsafe { lane_keys::<false>(state_g + 4 * s_at as u64, j) };
    if DECAY == DECAY_HEAD && carried != 0 {
        let kv = (n_k + n_v) * HEAD;
        let carry_g = global_addr(carry.as_ptr());
        // SAFETY: the carry's header, by the contract.
        let held = unsafe { carried_rows(carry, p0) };
        if books && held.is_none() {
            fault.raise(FaultSite::LinearDelta);
        }
        let held = held.unwrap_or(0);
        let mut t = 0usize;
        while t < held {
            let at = carry_row(t, kv);
            // SAFETY: row t < CARRY_ROWS of the carry: this lane's sixteen
            // keys of key head kh, 16-byte aligned.
            let k = unsafe { lane_keys::<true>(carry_g + 4 * (at + kh * HEAD) as u64, j) };
            let b_at = carry_beta(t, h, kv, n_v);
            // SAFETY: this row's value column is inside the carry.
            let vt = unsafe { *carry.get_unchecked(at + n_k * HEAD + h * HEAD + col) };
            // SAFETY: b_at addresses this head's beta inside the carry.
            let bt = unsafe { *carry.get_unchecked(b_at) };
            // SAFETY: this head's decay lies after the carry's beta plane.
            let dh = unsafe { *carry.get_unchecked(b_at + CARRY_ROWS * n_v) };
            s = rule_row::<DECAY_HEAD>(s, k, [0.0; KEYS_PER_LANE], dh, (vt, bt));
            t += 1;
        }
    }
    let mut raised = false;
    let mut t = 0usize;
    while t < m {
        let rec = (t * n_v + h) * 3 * HEAD;
        if RECOVERY && each == 0 {
            // SAFETY: the aligned key head is inside the record's row t < m;
            // the recording launch finished before this launch.
            let k = unsafe { lane_keys::<false>(record_g + 4 * rec as u64, j) };
            // SAFETY: col < HEAD, inside this record's update vector.
            let u = unsafe { *record.add(rec + HEAD + col) };
            // SAFETY: the head decay is the first word of the record's tail.
            let dh = unsafe { *record.add(rec + 2 * HEAD) };
            s = update_row(decay_row::<DECAY_HEAD>(s, [0.0; KEYS_PER_LANE], dh), k, u);
            t += 1;
            continue;
        }
        let LaneRow {
            k,
            q,
            dk,
            vt,
            bt,
            dh,
        } = if S::EARLY && t == 0 {
            first
        } else {
            // SAFETY: t < m, a row of the call.
            unsafe { rows.row::<DECAY>(t) }
        };
        let (next, u) = rule_update::<DECAY>(s, k, dk, dh, (vt, bt));
        s = next;
        let y = column_sum(lane_dot(s, q));
        if !y.is_finite() && !raised {
            fault.raise(FaultSite::LinearDelta);
            raised = true;
        }
        if j == 0 {
            // SAFETY: (t·n_v + h)·HEAD + col < m·n_v·HEAD, inside `o`; one
            // lane per (token, column).
            unsafe { *o.add((t * n_v + h) * HEAD + col) = y };
        }
        if RECOVERY {
            if col == 0 {
                for i in 0..KEYS_PER_LANE {
                    cuda_device::thread::__unroll_config::<0>();
                    // SAFETY: column zero's lanes own the aligned record's
                    // keys of row t < m, each written once.
                    unsafe { *record.add(rec + key_of(j, i)) = k[i] };
                }
                if j == 0 {
                    // SAFETY: one thread writes the record's head decay.
                    unsafe { *record.add(rec + 2 * HEAD) = dh };
                }
            }
            if j == 0 {
                // SAFETY: each value column writes its own update scalar.
                unsafe { *record.add(rec + HEAD + col) = u };
            }
        } else if each != 0 {
            let at = ((c as usize + row as usize + t) % lanes as usize) * lane_len + col_at;
            for i in 0..KEYS_PER_LANE {
                cuda_device::thread::__unroll_config::<0>();
                // SAFETY: lane (c + row + t) mod lanes < lanes, so this
                // lane's sixteen keys of the column are inside state; this
                // thread is their only writer.
                unsafe { *state.add(at + key_of(j, i)) = s[i] };
            }
        }
        t += 1;
    }
    if books {
        if stamped != p0 {
            fault.raise(FaultSite::DeltaStamp);
        }
        if !RECOVERY || each == 0 {
            if each != 0 {
                let mut t = 0u32;
                while (t as usize) < m {
                    let at = (c + row + t) % lanes;
                    // SAFETY: at < lanes, and this thread owns the stamps.
                    unsafe { *stamp.add(at as usize) = p0.wrapping_add(t + 1) };
                    t += 1;
                }
            } else {
                // SAFETY: target < lanes, and this thread owns the stamps.
                unsafe { *stamp.add(target as usize) = p0.wrapping_add(m as u32) };
            }
        }
    }
    if each == 0 {
        let out_at = target as usize * lane_len + col_at;
        for i in 0..KEYS_PER_LANE {
            cuda_device::thread::__unroll_config::<0>();
            // SAFETY: target < lanes; this thread owns these keys of its
            // column, and the record is a buffer of its own.
            unsafe { *state.add(out_at + key_of(j, i)) = s[i] };
        }
    }
}

/// One block of a stamped GDN launch over several sequences' rows
/// (`crate::seq_rows`): blocks `s·per .. (s + 1)·per`, `per = 8·n_v`, are
/// sequence `s`'s launch, block `b − s·per` of it, over its rows `lead ..
/// lead + m_s` of `qkv`, `beta`, `decay`, `pos` and `o` and its own words:
/// the lane word, the carry (0 for none), the state, the stamps and the
/// record. With `RECOVERY` its rows are a verify recorded into its record
/// after its carry, `gdn_delta_verify`'s rule; else its step in
/// place after its carry (`gdn_delta_lanes`' `each == 0`), and the record
/// word is never read. A block past the table's sequences returns.
///
/// # Safety
///
/// `qkv`, `beta`, `decay`, `pos` and `o` hold the rows the table tiles, as
/// the calling entry's launch contract names them, `qkv` 16-byte aligned at
/// a row (the launcher checked its base, and a row is a multiple of 4 f32).
/// The launcher put at each sequence's words its own lane word (one u32), a
/// whole carry of `carry_len` f32s, 16-byte aligned (or 0), its state
/// (`lanes` lanes, 16-byte aligned), its stamps (`lanes` words) and, with
/// `RECOVERY`, its record (its rows, 16-byte aligned), each borrowed by this
/// launch alone, and no launch writes a carry while this one reads it.
#[inline(always)]
unsafe fn lanes_seqs_block<const RECOVERY: bool>(
    (qkv, beta, decay, pos): (&[f32], &[f32], &[f32], &[u32]),
    (lanes, n_k, n_v, grouped, carry_len): (u32, u32, u32, u32, u32),
    fault: FaultSink,
    o: *mut f32,
    seqs: &SeqRows,
) {
    let per = n_v as usize * (HEAD / COLUMNS_PER_BLOCK);
    let b = thread::blockIdx_x() as usize;
    let s = b / per;
    if s >= seqs.len() {
        return; // block-uniform
    }
    // SAFETY: s < the table's sequences, and its words are the five this
    // fn names.
    let ((lead, m), lane, carry, state, stamp, record) = unsafe {
        (
            seqs.span(s),
            seqs.word(s, 0),
            seqs.word(s, 1),
            seqs.word(s, 2),
            seqs.word(s, 3),
            seqs.word(s, 4),
        )
    };
    let carried = u32::from(carry != 0);
    let carry = if carried != 0 {
        // SAFETY: the launcher put a whole carry of the shape, 16-byte
        // aligned, at a nonzero word; no launch writes it while this one
        // reads.
        unsafe { core::slice::from_raw_parts(carry as usize as *const f32, carry_len as usize) }
    } else {
        &[]
    };
    let (ch, nv) = ((2 * n_k + n_v) as usize * HEAD, n_v as usize);
    // SAFETY: the sequence's rows lead .. lead + m lie inside the launch's
    // rows (the table tiles them), so each window holds the m rows the
    // one-sequence entry's contract names. The sequence's lane word, state,
    // stamps and (with RECOVERY) record are its own, borrowed by this launch
    // alone (this fn's contract); so this block is that entry's block
    // `b − s·per` over them. In place the body never reads the record.
    unsafe {
        delta_lanes_body::<DECAY_HEAD, RECOVERY>(
            qkv.get_unchecked(lead * ch..),
            beta.get_unchecked(lead * nv..),
            decay.get_unchecked(lead * nv..),
            core::slice::from_raw_parts(lane as usize as *const u32, 1),
            0,
            lanes,
            n_k,
            n_v,
            grouped,
            (m as u32, u32::from(RECOVERY), 0),
            b - s * per,
            pos.get_unchecked(lead..),
            (carry, carried),
            fault,
            o.add(lead * nv * HEAD),
            state as usize as *mut f32,
            stamp as usize as *mut u32,
            record as usize as *mut f32,
        );
    }
}

/// Words of a [`RecoveryTable`] row: the store's state, stamp and carry
/// device addresses (0 for a store with no carry), its fault layer and its
/// record's address.
const RECOVERY_ROW: usize = runtime::stores::DELTA_REPLAY_WORDS;

/// One store a [`RecoveryTable`] names: the buffers of its
/// [`DeltaKernels::enqueue_delta_recovery`] call and the layer its faults
/// carry.
pub struct RecoveryStore<'a> {
    pub layer: usize,
    pub state: &'a DeviceBuffer<f32>,
    pub stamp: &'a DeviceBuffer<u32>,
    pub carry: Option<&'a DeviceBuffer<f32>>,
    pub record: &'a DeviceBuffer<f32>,
}

/// The stores one [`DeltaKernels::enqueue_delta_recovery_layers`] launch
/// replays, a row of [`RECOVERY_ROW`] words each, uploaded once.
pub struct RecoveryTable {
    words: DeviceBuffer<u64>,
    writes: Vec<(u64, u64)>,
    stores: usize,
    lanes: usize,
    rows: usize,
    shape: LinearShape,
}

impl RecoveryTable {
    /// The table of `stores`, each of `lanes` lanes of `shape` with a record
    /// of `rows` rows ([`recovery_record_len`]). Refused by name: no store,
    /// no lane or no record row, a state, stamp, record or carry shorter than
    /// a replay reads, a state, record or carry not 16-byte aligned, a state,
    /// stamp or record whose bytes a replay touches overlap another state's,
    /// stamp's, record's or carry's (its own store's included), and a layer
    /// a fault word cannot carry ([`crate::LAYER_HEAD`] or past it). Buffer
    /// handles may be non-owning windows; distinct base addresses alone do
    /// not prove that their memory ranges are disjoint, so the check is on
    /// byte ranges. Load-time only.
    ///
    /// # Safety
    ///
    /// The table holds the buffers' addresses, not borrows: every buffer
    /// stays allocated at its address while any launch or captured graph
    /// using the table can run. No other launch reads or writes a store's
    /// state or stamps while a replay runs, and no launch writes its carry
    /// or record while a replay runs.
    pub unsafe fn new(
        stream: &CudaStream,
        shape: LinearShape,
        (lanes, rows): (usize, usize),
        stores: &[RecoveryStore<'_>],
    ) -> Result<RecoveryTable, GpuError> {
        const WHAT: &str = "RecoveryTable::new";
        shape.check(WHAT)?;
        let refuse = |detail: String| Err(GpuError::shape(WHAT, detail));
        if stores.is_empty() || lanes == 0 || rows == 0 {
            return refuse(format!(
                "{} stores of {lanes} lanes and {rows} record rows: need a store, a lane and a row",
                stores.len()
            ));
        }
        let record = runtime::stores::delta_record_words(shape.n_v, HEAD, rows)
            .ok_or_else(|| GpuError::shape(WHAT, "record size overflows usize"))?;
        let state = lanes
            .checked_mul(shape.state_len())
            .ok_or_else(|| GpuError::shape(WHAT, "state size overflows usize"))?;
        let mut words = Vec::with_capacity(RECOVERY_ROW * stores.len());
        // Byte ranges a replay touches: (store, name, start, end, written).
        let mut spans: Vec<(usize, &str, u64, u64, bool)> = Vec::with_capacity(4 * stores.len());
        for (i, st) in stores.iter().enumerate() {
            let lens = [
                ("state", st.state.len(), state),
                ("stamp", st.stamp.len(), lanes),
                ("record", st.record.len(), record),
            ];
            let carried = st.carry.map(|c| ("carry", c.len(), shape.carry_len()));
            if let Some((name, got, need)) = lens
                .into_iter()
                .chain(carried)
                .find(|(_, got, need)| got < need)
            {
                return refuse(format!("store {i}: {name}.len() {got} < {need}"));
            }
            check_alignment::<U32x4, _>(WHAT, "state", st.state)?;
            check_alignment::<U32x4, _>(WHAT, "record", st.record)?;
            if let Some(c) = st.carry {
                check_alignment::<U32x4, _>(WHAT, "carry", c)?;
            }
            if st.layer >= crate::LAYER_HEAD as usize {
                return refuse(format!(
                    "store {i}: layer {} at or past the head's fault layer {}",
                    st.layer,
                    crate::LAYER_HEAD
                ));
            }
            // Each count is at most its buffer's len (checked above), so each
            // range lies inside its buffer and cannot wrap.
            let at = |p: u64, n: usize| (p, p + 4 * n as u64);
            let mine = [
                ("state", at(st.state.cu_deviceptr(), state), true),
                ("stamp", at(st.stamp.cu_deviceptr(), lanes), true),
                ("record", at(st.record.cu_deviceptr(), record), false),
            ]
            .into_iter()
            .chain(
                st.carry
                    .map(|c| ("carry", at(c.cu_deviceptr(), shape.carry_len()), false)),
            );
            for (name, (start, end), written) in mine {
                if let Some(&(j, other, ..)) = spans
                    .iter()
                    .find(|&&(_, _, s, e, w)| (written || w) && start < e && s < end)
                {
                    return refuse(format!(
                        "store {i}: its {name} overlaps store {j}'s {other}"
                    ));
                }
                spans.push((i, name, start, end, written));
            }
            words.extend([
                st.state.cu_deviceptr(),
                st.stamp.cu_deviceptr(),
                st.carry.map_or(0, DeviceBuffer::cu_deviceptr),
                st.layer as u64,
                st.record.cu_deviceptr(),
            ]);
        }
        Ok(RecoveryTable {
            words: DeviceBuffer::from_host(stream, &words)?,
            writes: spans
                .into_iter()
                .filter_map(|(_, _, start, end, written)| written.then_some((start, end)))
                .collect(),
            stores: stores.len(),
            lanes,
            rows,
            shape,
        })
    }

    /// Device bytes: [`RECOVERY_ROW`] u64 words a store.
    pub(crate) fn bytes(&self) -> usize {
        self.words.num_bytes()
    }
}

/// [`DeltaKernels::enqueue_delta_lanes`]'s arguments: [`DeltaArgs`] over
/// `lanes` lanes (one decay per value head), the row mode, the call's
/// positions (`pos[0]` its first) and the store's `lanes` stamps.
pub struct DeltaLanesArgs<'a> {
    pub delta: DeltaArgs<'a>,
    /// Row mode: the state after token `j` into lane `(c + j) mod lanes`;
    /// else the last token's back into lane `c`.
    pub each: bool,
    pub pos: &'a DeviceBuffer<u32>,
    pub stamp: &'a mut DeviceBuffer<u32>,
}

/// [`DeltaKernels::enqueue_kda_delta_lanes`]'s arguments: [`DeltaLanesArgs`]
/// with the decay per key (`[m][n_v][HEAD]`), and the verify row the call's
/// first token is.
pub struct KdaLanesArgs<'a> {
    pub lanes: DeltaLanesArgs<'a>,
    /// Row 0 for the one-token step and a prompt batch (in place), the
    /// verify's row for a launch of one of its rows.
    pub row: usize,
}

impl DeltaKernels {
    /// Enqueue the in-place call `args` in the prompt form (module doc):
    /// `gdn_chunk_prepare` over `⌈(m + 16) / 16⌉·n_v` blocks writing their
    /// records and the lead word into `work`, [`PROMPT_WALK`]'s kernel over
    /// `2·n_v` blocks, which takes the rows `carry` holds for `pos[0]` first,
    /// then `gdn_carry_keep` over `n_k + n_v + 1` blocks, which leaves in
    /// `carry` the rows of a chunk the call does not complete, or of its
    /// last chunk when `keep` (module doc, "Carry"). Refused by name: what `enqueue_delta_lanes` refuses, row
    /// mode, a carry shorter than the shape's and a `work` shorter than
    /// [`prompt_work_len`]. Asynchronous, allocation-free.
    pub fn enqueue_delta_prompt(
        &self,
        stream: &CudaStream,
        args: DeltaLanesArgs<'_>,
        carry: &mut DeviceBuffer<f32>,
        work: &mut DeviceBuffer<u32>,
        keep: bool,
    ) -> Result<(), GpuError> {
        self.enqueue_delta_prompt_by(PROMPT_WALK, stream, args, (carry, work), keep)
    }

    /// [`enqueue_delta_prompt`](Self::enqueue_delta_prompt) by the walk
    /// `walk`, over `(carry, work)`.
    pub fn enqueue_delta_prompt_by(
        &self,
        walk: PromptWalk,
        stream: &CudaStream,
        args: DeltaLanesArgs<'_>,
        (carry, work): (&mut DeviceBuffer<f32>, &mut DeviceBuffer<u32>),
        keep: bool,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "enqueue_delta_prompt";
        if args.each {
            return Err(GpuError::shape(
                WHAT,
                "row mode: the prompt form runs a call in place",
            ));
        }
        check_gdn_lanes(WHAT, &args, Some(&*carry), false)?;
        let DeltaLanesArgs {
            delta:
                DeltaArgs {
                    qkv,
                    beta,
                    decay,
                    lane,
                    lane_at,
                    lanes,
                    shape,
                    m,
                    fault,
                    o,
                    state,
                },
            each: _,
            pos,
            stamp,
        } = args;
        let need = prompt_work_len(shape, m);
        if work.len() < need {
            return Err(GpuError::shape(
                WHAT,
                format!("work.len() {} < {need}", work.len()),
            ));
        }
        let chunks = (m + CARRY_ROWS).div_ceil(CHUNK);
        let nk = launch_u32(WHAT, "n_k", shape.n_k)?;
        let nv = launch_u32(WHAT, "n_v", shape.n_v)?;
        let map = grouped_arg(shape.map);
        let rows = launch_u32(WHAT, "m", m)?;
        let count = launch_u32(WHAT, "chunks", chunks)?;
        let grid = launch_u32(WHAT, "prepare grid", chunks * shape.n_v)?;
        let prep = self
            .module
            .prepare_gdn_chunk_prepare(LaunchConfig1D::new(grid, BLOCK, 0))?;
        self.module.gdn_chunk_prepare(
            stream, &prep, qkv, beta, decay, carry, pos, nk, nv, map, rows, count, fault, work,
        )?;
        let grid = launch_u32(WHAT, "walk grid", shape.n_v * (HEAD / PREPARED_COLUMNS))?;
        let lane_at = launch_u32(WHAT, "lane_at", lane_at)?;
        let lanes = launch_u32(WHAT, "lanes", lanes)?;
        let keep = u32::from(keep);
        match walk {
            PromptWalk::Parts => {
                let cfg = LaunchConfig1D::new(grid, BLOCK, 0);
                let prep = self.module.prepare_gdn_delta_prepared(cfg)?;
                self.module.gdn_delta_prepared(
                    stream, &prep, qkv, carry, work, lane, lane_at, lanes, nk, nv, map, rows,
                    count, keep, pos, fault, o, state, stamp,
                )?;
            }
            PromptWalk::Staged => {
                let cfg = LaunchConfig1D::new(grid, STAGED_BLOCK, 0);
                let prep = self.staged.prepare_gdn_delta_staged(cfg)?;
                self.staged.gdn_delta_staged(
                    stream, &prep, qkv, carry, work, lane, lane_at, lanes, nk, nv, map, rows,
                    count, keep, pos, fault, o, state, stamp,
                )?;
            }
        }
        let grid = launch_u32(WHAT, "carry grid", shape.n_k + shape.n_v + 1)?;
        let prep = self
            .module
            .prepare_gdn_carry_keep(LaunchConfig1D::new(grid, BLOCK, 0))?;
        self.module.gdn_carry_keep(
            stream, &prep, qkv, beta, decay, work, pos, nk, nv, rows, count, keep, carry,
        )?;
        Ok(())
    }

    /// Enqueue `gdn_delta_lanes` (module doc): `8·n_v` blocks of 128
    /// threads, taking first the rows `carry` holds for `pos[0]` (module
    /// doc, "Carry"; `None` on a store whose prompt does not run the chunked
    /// rule). Refused by name: no lane, row mode over more tokens than
    /// lanes, a slice shorter than the launch reads. Asynchronous,
    /// allocation-free, capturable.
    pub fn enqueue_delta_lanes(
        &self,
        stream: &CudaStream,
        args: DeltaLanesArgs<'_>,
        carry: Option<&DeviceBuffer<f32>>,
    ) -> Result<(), GpuError> {
        self.enqueue_lanes(stream, args, carry, None)
    }

    /// Record a verify (`each`) into `record` without changing its committed
    /// lane, or replay its first `m` records into the last kept row's lane
    /// (`!each`). The record holds aligned key, update and decay planes per
    /// (row, value head) ([`recovery_record_len`]), apart from the state, so
    /// no block's state store can overwrite another block's unread records.
    /// The caller moves the lane word to the last kept row after replay.
    /// Replay reads the recorded position, not another slot's current
    /// parameter word; both calls take the same carry. Allocation-free and
    /// capturable; refuses a record shorter than `m` rows or not 16-byte
    /// aligned, and what `enqueue_delta_lanes` refuses, except that a verify
    /// here may run more rows than the state has lanes.
    pub fn enqueue_delta_recovery(
        &self,
        stream: &CudaStream,
        args: DeltaLanesArgs<'_>,
        carry: Option<&DeviceBuffer<f32>>,
        record: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "enqueue_delta_recovery";
        let need = runtime::stores::delta_record_words(args.delta.shape.n_v, HEAD, args.delta.m)
            .ok_or_else(|| GpuError::shape(WHAT, "record size overflows usize"))?;
        if record.len() < need {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "record.len() {} < {need}: a record of {} rows",
                    record.len(),
                    args.delta.m
                ),
            ));
        }
        check_alignment::<U32x4, _>(WHAT, "record", record)?;
        self.enqueue_lanes(stream, args, carry, Some(record))
    }

    /// The replay of [`DeltaKernels::enqueue_delta_recovery`] (`each ==
    /// false`) for every store of `table` in one launch: store `s` takes the
    /// launch's blocks `8·n_v·s ..` and leaves its state, stamps and faults
    /// as its own replay call would, the lane word `lane[lane_at]` and `m`
    /// kept rows shared by all. Refused by name: `m` of 0 or past the
    /// table's record rows, a lane word shorter than read or overlapping any
    /// replay state or stamp. Asynchronous,
    /// allocation-free, capturable.
    pub fn enqueue_delta_recovery_layers(
        &self,
        stream: &CudaStream,
        (lane, lane_at): (&DeviceBuffer<u32>, usize),
        m: usize,
        table: &RecoveryTable,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "enqueue_delta_recovery_layers";
        let RecoveryTable {
            words,
            writes,
            stores,
            lanes,
            rows,
            shape,
        } = table;
        if m == 0 || m > *rows {
            return Err(GpuError::shape(
                WHAT,
                format!("{m} rows over records of {rows}: need rows in 1..={rows}"),
            ));
        }
        if lane.len() <= lane_at {
            return Err(GpuError::shape(
                WHAT,
                format!("lane.len() {} with lane_at {lane_at}", lane.len()),
            ));
        }
        let at = lane.cu_deviceptr() + 4 * lane_at as u64;
        if writes.iter().any(|&(start, end)| start <= at && at < end) {
            return Err(GpuError::shape(
                WHAT,
                "lane word overlaps replay state or stamps",
            ));
        }
        let per = shape.n_v * (HEAD / COLUMNS_PER_BLOCK);
        let blocks = stores
            .checked_mul(per)
            .ok_or_else(|| GpuError::shape(WHAT, "grid overflows usize"))?;
        let cfg = LaunchConfig1D::new(launch_u32(WHAT, "grid", blocks)?, BLOCK, 0);
        let prep = self.module.prepare_gdn_delta_recovery_layers(cfg)?;
        self.module.gdn_delta_recovery_layers(
            stream,
            &prep,
            lane,
            launch_u32(WHAT, "lane_at", lane_at)?,
            launch_u32(WHAT, "lanes", *lanes)?,
            launch_u32(WHAT, "n_k", shape.n_k)?,
            launch_u32(WHAT, "n_v", shape.n_v)?,
            grouped_arg(shape.map),
            launch_u32(WHAT, "m", m)?,
            words,
            launch_u32(WHAT, "stores", *stores)?,
            launch_u32(WHAT, "carry_len", shape.carry_len())?,
            fault,
        )?;
        Ok(())
    }

    /// Enqueue the delta step of every sequence of `args` in one launch
    /// (`crate::seq_rows`), each sequence's rows over its own lane word and
    /// state, bit for bit the launch of its rows alone, `8·n_v` blocks a
    /// sequence: [`DeltaKernels::enqueue_delta_recovery`]'s verify (row mode)
    /// when every sequence brings its stamps and record, each recorded into
    /// its own after its carry; [`DeltaKernels::enqueue_delta_lanes`]' step
    /// in place when every sequence brings its stamps and no record, each
    /// over its stamped lane after its carry.
    /// Refused by name: what that launch refuses over each sequence's rows,
    /// sequences of two kinds, and rows that do not tile the launch from row
    /// 0 ([`SeqRows::new`]). Asynchronous and capturable; builds its sequence
    /// table on the host.
    pub(crate) fn enqueue_delta_seqs(
        &self,
        stream: &CudaStream,
        args: DeltaSeqsArgs<'_, '_>,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "enqueue_delta_seqs";
        let DeltaSeqsArgs {
            qkv,
            beta,
            decay,
            pos,
            lanes,
            shape,
            fault,
            o,
            seqs,
        } = args;
        shape.check(WHAT)?;
        let nv = shape.n_v;
        let overflow = || GpuError::shape(WHAT, "GDN launch size overflows usize");
        let launch = seqs.first().map_or(SeqLaunch::InPlace, SeqLaunch::of);
        if seqs.iter().any(|q| SeqLaunch::of(q) != launch) {
            return Err(GpuError::shape(
                WHAT,
                "sequences that each verify or each step a stamped lane in place",
            ));
        }
        let state_len = lanes
            .checked_mul(shape.state_len())
            .filter(|_| lanes > 0)
            .ok_or_else(|| GpuError::shape(WHAT, format!("{lanes} lanes: need 1 or more")))?;
        let mut words = Vec::with_capacity(seqs.len());
        for (s, q) in seqs.iter().enumerate() {
            let record =
                runtime::stores::delta_record_words(nv, HEAD, q.rows.len()).ok_or_else(overflow)?;
            let lens = [
                ("lane", q.lane.len(), 1),
                ("state", q.state.len(), state_len),
            ];
            let st = &q.stamped;
            let carry = st.carry;
            let stamp = ("stamp", st.stamp.len(), lanes);
            let kept = st.record.as_ref().map(|r| ("record", r.len(), record));
            if let Some((name, got, need)) = lens
                .into_iter()
                .chain(carry.map(|c| ("carry", c.len(), shape.carry_len())))
                .chain([stamp])
                .chain(kept)
                .find(|(_, got, need)| got < need)
            {
                return Err(GpuError::shape(
                    WHAT,
                    format!("sequence {s}'s {name}.len() {got} < {need}"),
                ));
            }
            check_vector_bases(WHAT, qkv, q.state, carry)?;
            let mut word = [0; SEQ_WORDS];
            word[0] = q.lane.cu_deviceptr();
            if let Some(r) = &st.record {
                check_alignment::<U32x4, _>(WHAT, "record", &**r)?;
                word[4] = r.cu_deviceptr();
            }
            word[1] = carry.map_or(0, DeviceBuffer::cu_deviceptr);
            word[2] = q.state.cu_deviceptr();
            word[3] = st.stamp.cu_deviceptr();
            words.push((q.rows.clone(), word));
        }
        let table = SeqRows::new(WHAT, &words)?;
        let m = table.rows();
        let heads = m.checked_mul(nv).ok_or_else(overflow)?;
        let lens = [
            ("qkv", qkv.len(), m * shape.channels()),
            ("beta", beta.len(), heads),
            ("decay", decay.len(), heads),
            ("pos", pos.len(), m),
            ("o", o.len(), heads * HEAD),
        ];
        crate::short(WHAT, &lens)?;
        let per = nv * (HEAD / COLUMNS_PER_BLOCK);
        let grid = launch_u32(WHAT, "grid", per * table.len())?;
        let cfg = LaunchConfig1D::new(grid, BLOCK, 0);
        let k = &self.module;
        let (n_k, n_v, rows) = (
            launch_u32(WHAT, "n_k", shape.n_k)?,
            launch_u32(WHAT, "n_v", nv)?,
            launch_u32(WHAT, "rows", m)?,
        );
        // SAFETY: each sequence's words are its own lane word, state, carry
        // and stamps, and a verify's record, of the
        // lengths and alignment checked above; the state, stamps and record
        // are borrowed mutably while this enqueue runs, so no other sequence's
        // words name them, and a graph that captures the launch replays it
        // over the same buffers, which the caller keeps alive and in place
        // while the graph lives, as for any buffer it captured.
        unsafe {
            match launch {
                SeqLaunch::Verify => k.gdn_delta_recovery_seqs(
                    stream,
                    &k.prepare_gdn_delta_recovery_seqs(cfg)?,
                    qkv,
                    beta,
                    decay,
                    launch_u32(WHAT, "lanes", lanes)?,
                    n_k,
                    n_v,
                    grouped_arg(shape.map),
                    rows,
                    pos,
                    launch_u32(WHAT, "carry_len", shape.carry_len())?,
                    fault,
                    o,
                    table,
                )?,
                SeqLaunch::InPlace => k.gdn_delta_lanes_seqs(
                    stream,
                    &k.prepare_gdn_delta_lanes_seqs(cfg)?,
                    qkv,
                    beta,
                    decay,
                    launch_u32(WHAT, "lanes", lanes)?,
                    n_k,
                    n_v,
                    grouped_arg(shape.map),
                    rows,
                    pos,
                    launch_u32(WHAT, "carry_len", shape.carry_len())?,
                    fault,
                    o,
                    table,
                )?,
            }
        }
        Ok(())
    }

    fn enqueue_lanes(
        &self,
        stream: &CudaStream,
        args: DeltaLanesArgs<'_>,
        carry: Option<&DeviceBuffer<f32>>,
        record: Option<&mut DeviceBuffer<f32>>,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "enqueue_delta_lanes";
        check_gdn_lanes(WHAT, &args, carry, record.is_some())?;
        let DeltaLanesArgs {
            delta:
                DeltaArgs {
                    qkv,
                    beta,
                    decay,
                    lane,
                    lane_at,
                    lanes,
                    shape,
                    m,
                    fault,
                    o,
                    state,
                },
            each,
            pos,
            stamp,
        } = args;
        let nv = shape.n_v;
        let grid = launch_u32(WHAT, "grid", nv * (HEAD / COLUMNS_PER_BLOCK))?;
        let cfg = LaunchConfig1D::new(grid, BLOCK, 0);
        if let Some(record) = record {
            if each {
                let a = DeltaVerifyArgs {
                    qkv,
                    beta,
                    decay,
                    state,
                    stamp,
                    lane,
                    lane_at,
                    lanes,
                    n_k: shape.n_k,
                    n_v: nv,
                    grouped: grouped_arg(shape.map),
                    m,
                    pos,
                    carry,
                    fault,
                    o,
                    record,
                };
                return self.verify.enqueue(stream, a);
            }
            let prep = self.module.prepare_gdn_delta_recovery(cfg)?;
            self.module.gdn_delta_recovery(
                stream,
                &prep,
                lane,
                launch_u32(WHAT, "lane_at", lane_at)?,
                launch_u32(WHAT, "lanes", lanes)?,
                launch_u32(WHAT, "n_k", shape.n_k)?,
                launch_u32(WHAT, "n_v", nv)?,
                grouped_arg(shape.map),
                launch_u32(WHAT, "m", m)?,
                carry.unwrap_or(qkv),
                u32::from(carry.is_some()),
                fault,
                state,
                stamp,
                record,
            )?;
        } else {
            let prep = self.module.prepare_gdn_delta_lanes(cfg)?;
            self.module.gdn_delta_lanes(
                stream,
                &prep,
                qkv,
                beta,
                decay,
                lane,
                launch_u32(WHAT, "lane_at", lane_at)?,
                launch_u32(WHAT, "lanes", lanes)?,
                launch_u32(WHAT, "n_k", shape.n_k)?,
                launch_u32(WHAT, "n_v", nv)?,
                grouped_arg(shape.map),
                launch_u32(WHAT, "m", m)?,
                u32::from(each),
                pos,
                carry.unwrap_or(qkv),
                u32::from(carry.is_some()),
                fault,
                o,
                state,
                stamp,
            )?;
        }
        Ok(())
    }

    /// Enqueue `kda_delta_lanes` (module doc): `8·n_v` blocks of 128
    /// threads. Refused by name: no token or no lane, a row base at or past
    /// the lanes, in place mode past row 0, row mode past the lanes (`row +
    /// m > lanes`), a slice shorter than the launch reads. Asynchronous,
    /// allocation-free, capturable.
    pub fn enqueue_kda_delta_lanes(
        &self,
        stream: &CudaStream,
        args: KdaLanesArgs<'_>,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "enqueue_kda_delta_lanes";
        let KdaLanesArgs {
            lanes:
                DeltaLanesArgs {
                    delta:
                        DeltaArgs {
                            qkv,
                            beta,
                            decay,
                            lane,
                            lane_at,
                            lanes,
                            shape,
                            m,
                            fault,
                            o,
                            state,
                        },
                    each,
                    pos,
                    stamp,
                },
            row,
        } = args;
        shape.check(WHAT)?;
        if let Some(why) = lanes_refusal(m, lanes, each, row) {
            return Err(GpuError::shape(WHAT, why));
        }
        let nv = shape.n_v;
        let lens = [
            ("qkv", qkv.len(), m * shape.channels()),
            ("beta", beta.len(), m * nv),
            ("decay", decay.len(), m * nv * HEAD),
            ("lane", lane.len(), lane_at + 1),
            ("pos", pos.len(), 1),
            ("o", o.len(), m * nv * HEAD),
            ("state", state.len(), lanes * shape.state_len()),
            ("stamp", stamp.len(), lanes),
        ];
        if let Some((name, got, need)) = lens.iter().find(|(_, got, need)| got < need) {
            return Err(GpuError::shape(
                WHAT,
                format!("{name}.len() {got} < {need}"),
            ));
        }
        let grid = launch_u32(WHAT, "grid", nv * (HEAD / COLUMNS_PER_BLOCK))?;
        let cfg = LaunchConfig1D::new(grid, BLOCK, 0);
        let prep = self.module.prepare_kda_delta_lanes(cfg)?;
        self.module.kda_delta_lanes(
            stream,
            &prep,
            qkv,
            beta,
            decay,
            lane,
            launch_u32(WHAT, "lane_at", lane_at)?,
            launch_u32(WHAT, "lanes", lanes)?,
            launch_u32(WHAT, "n_k", shape.n_k)?,
            launch_u32(WHAT, "n_v", nv)?,
            grouped_arg(shape.map),
            launch_u32(WHAT, "m", m)?,
            u32::from(each),
            launch_u32(WHAT, "row", row)?,
            pos,
            fault,
            o,
            state,
            stamp,
        )?;
        Ok(())
    }
}

/// Why a stamped call of `m` tokens over `lanes` lanes from verify row `row`,
/// in row mode when `each`, is refused ([`DeltaKernels::enqueue_kda_delta_lanes`]'s
/// rule); `None` for a call the kernel takes.
#[must_use]
pub fn lanes_refusal(m: usize, lanes: usize, each: bool, row: usize) -> Option<String> {
    if m == 0 || lanes == 0 {
        return Some(format!(
            "m={m} over {lanes} lanes: a call takes one token or more and a lane or more"
        ));
    }
    if row >= lanes {
        return Some(format!(
            "row {row} over {lanes} lanes: a verify's rows each write a lane of their own"
        ));
    }
    if !each && row != 0 {
        return Some(format!(
            "row {row} in place: only row 0 writes back into the lane it read"
        ));
    }
    if each && row + m > lanes {
        return Some(format!(
            "rows {row}..{} over {lanes} lanes in row mode: at most a token a lane",
            row + m
        ));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::{delta_host, kda_delta_host, kept_lane, lanes_refusal, read_lane, row_lane};
    use crate::linear::{HEAD, KHeadMap, LinearShape};

    #[test]
    #[should_panic(expected = "carry_fold_host: carry count exceeds CARRY_ROWS")]
    fn a_carry_count_past_the_chunk_is_refused() {
        let shape = LinearShape {
            n_k: 1,
            n_v: 1,
            map: KHeadMap::Tiled,
        };
        let mut carry = vec![0.0; shape.carry_len()];
        carry[0] = f32::from_bits((super::CARRY_ROWS + 1) as u32);
        drop(super::carry_fold_host(
            &carry,
            &vec![0.0; shape.state_len()],
            0,
            shape,
        ));
    }

    /// Knuth's MMIX LCG, the high 24 bits as a float in `[lo, hi)`.
    fn fill(seed: &mut u64, n: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                *seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                lo + (hi - lo) * ((*seed >> 40) as f32 / (1u64 << 24) as f32)
            })
            .collect()
    }

    /// The per-key rule with every key of a head given the head's decay is
    /// the per-head rule, bit for bit: the body is one rule at two
    /// granularities.
    #[test]
    fn per_key_decay_equal_per_head_is_the_head_rule() {
        let shape = LinearShape {
            n_k: 2,
            n_v: 4,
            map: KHeadMap::Tiled,
        };
        let m = 5;
        let mut r = 0x6b64_6131;
        let qkv = fill(&mut r, m * shape.channels(), -1.0, 1.0);
        let beta = fill(&mut r, m * shape.n_v, 0.0, 1.0);
        let decay = fill(&mut r, m * shape.n_v, 0.5, 1.0);
        let state = fill(&mut r, shape.state_len(), -0.1, 0.1);
        let per_key: Vec<f32> = decay
            .iter()
            .flat_map(|&d| std::iter::repeat_n(d, HEAD))
            .collect();
        let h = delta_host(&qkv, &beta, &decay, &state, 1, 0, shape, m);
        let k = kda_delta_host(&qkv, &beta, &per_key, &state, 1, 0, shape, m);
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&h.o), bits(&k.o));
        assert_eq!(bits(&h.state), bits(&k.state));
    }

    /// A per-key decay moves only its own key of the state: a key whose
    /// decay differs from the head's changes state values of that key alone.
    #[test]
    fn a_key_decay_scales_its_own_key() {
        let shape = LinearShape {
            n_k: 1,
            n_v: 1,
            map: KHeadMap::Tiled,
        };
        let mut r = 0x6b64_6132;
        let qkv = fill(&mut r, shape.channels(), -1.0, 1.0);
        let state = fill(&mut r, shape.state_len(), -0.1, 0.1);
        // β = 0: the step is S = decay·S, the key's own column scaling.
        let beta = vec![0.0f32];
        let flat = vec![0.75f32; HEAD];
        let mut moved = flat.clone();
        moved[37] = 0.25;
        let a = kda_delta_host(&qkv, &beta, &flat, &state, 1, 0, shape, 1);
        let b = kda_delta_host(&qkv, &beta, &moved, &state, 1, 0, shape, 1);
        for (i, (x, y)) in a.state.iter().zip(&b.state).enumerate() {
            let key = i % HEAD;
            assert_eq!(x.to_bits() == y.to_bits(), key != 37, "state value {i}");
        }
    }

    /// A verify launched one row at a time reads and writes the lanes a
    /// one-launch verify of its rows does: row 0 reads the committed lane
    /// `c`, row `r` the lane row `r − 1` wrote, and row `r` writes lane `c +
    /// r`; every row's lane is its own, none is the lane row 0 read unless it
    /// is row 0's, and keeping `k` rows leaves the word at the lane row `k −
    /// 1` wrote.
    #[test]
    fn a_row_reads_the_lane_the_row_before_wrote() {
        for lanes in 1..=4u32 {
            for c in 0..lanes {
                let wrote: Vec<u32> = (0..lanes).map(|r| row_lane(c, r, lanes)).collect();
                let mut sorted = wrote.clone();
                sorted.sort_unstable();
                assert_eq!(
                    sorted,
                    (0..lanes).collect::<Vec<_>>(),
                    "lanes {lanes} c {c}"
                );
                assert_eq!(read_lane(c, 0, lanes), c);
                for r in 1..lanes {
                    assert_eq!(read_lane(c, r, lanes), wrote[r as usize - 1], "row {r}");
                }
            }
        }
        // Two lanes, committed lane 1: row 0 in place on 1, row 1 reads 1
        // and writes 0; keeping both moves the word to 0.
        assert_eq!((read_lane(1, 1, 2), row_lane(1, 1, 2)), (1, 0));
    }

    /// Keeping `k` of a verify's rows leaves the word at the lane row `k − 1`
    /// wrote, for every committed lane and every kept count, at the lane
    /// counts of the bodies that verify (1 for a store that cannot, 4 for
    /// Qwen3.8's, 8 for Qwen3.6's): `k = 1` is the committed lane's row 0 in
    /// place, `k = lanes` the lane before the committed one, and the word
    /// stays below `lanes`.
    #[test]
    fn keeping_k_rows_leaves_the_word_at_the_last_kept_rows_lane() {
        for lanes in [1u32, 4, 8] {
            for c in 0..lanes {
                assert_eq!(kept_lane(c, 1, lanes), c, "lanes {lanes} c {c}");
                for k in 1..=lanes {
                    let w = kept_lane(c, k, lanes);
                    assert_eq!(w, row_lane(c, k - 1, lanes), "lanes {lanes} c {c} k {k}");
                    assert_eq!(w, (c + k - 1) % lanes);
                    assert!(w < lanes);
                }
                assert_eq!(kept_lane(c, lanes, lanes), (c + lanes - 1) % lanes);
            }
        }
        // Eight lanes, committed lane 5, all eight kept: row 7 wrote lane 4.
        assert_eq!(kept_lane(5, 8, 8), 4);
        // Four lanes, committed lane 3, two kept: row 1 wrote lane 0.
        assert_eq!(kept_lane(3, 2, 4), 0);
    }

    /// The launcher's refusals: no token or lane, a row past the lanes, a
    /// later row in place, row mode past the lanes; the step (row 0 in
    /// place, any m) and each row of a two-row verify (row mode, m = 1) are
    /// taken, and on a state of one lane the step alone.
    #[test]
    fn the_lanes_launch_takes_the_step_and_each_verify_row() {
        assert!(lanes_refusal(1, 1, false, 0).is_none());
        assert!(lanes_refusal(512, 1, false, 0).is_none());
        assert!(lanes_refusal(1, 2, false, 0).is_none());
        assert!(lanes_refusal(512, 2, false, 0).is_none());
        assert!(lanes_refusal(1, 2, true, 0).is_none());
        assert!(lanes_refusal(1, 2, true, 1).is_none());
        assert!(lanes_refusal(2, 2, true, 0).is_none());
        for (m, lanes, each, row, says) in [
            (0, 2, false, 0, "one token or more"),
            (1, 0, false, 0, "a lane or more"),
            (1, 2, true, 2, "row 2 over 2 lanes"),
            (1, 2, false, 1, "only row 0"),
            (2, 2, true, 1, "rows 1..3 over 2 lanes"),
            (1, 1, true, 1, "row 1 over 1 lanes"),
            (2, 1, true, 0, "rows 0..2 over 1 lanes"),
        ] {
            let why = lanes_refusal(m, lanes, each, row).expect("refused");
            assert!(why.contains(says), "{m} {lanes} {each} {row}: {why}");
        }
    }
}
