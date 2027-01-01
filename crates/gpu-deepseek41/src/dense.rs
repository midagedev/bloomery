//! The dense projections of the V4.1 step — attention, the shared expert,
//! `engram_wkv` — in the format the file carries them in. The kernel of a
//! projection follows from its resident weight's format ([`Dense::of`]),
//! resolved when the step is enqueued (at capture, once per graph); a step
//! never branches on it.
//!
//! - Q8_0: `q8f32`'s gemv, f32 activations.
//! - Q3_K, Q4_K and Q6_K: `bloomery_gpu`'s gemvs against the q8_1 form of
//!   the activation (`Gpu::enqueue_gemv_q3k`, `Gpu::enqueue_gemv_q4k`,
//!   `Gpu::enqueue_gemv_q6k`), the rule every K-quant site of the card runs —
//!   `cores::q3k_row_dot`, `cores::q4k_row_dot`, ik's CUDA `mmvq` shape. The
//!   caller quantizes the activation once for every projection that reads
//!   it; a Q3_K row may have an odd super-block count, a Q6_K row's count is
//!   even (`Gpu::enqueue_gemv_q6k` refuses another by name).
//! - Q5_K: [`DenseKernels`]'s f32-activation gemv, the Q5_K dense site
//!   (the shared down projection, q_b, wo_b): each weight dequantized as
//!   `gguf::quant::dequant_row` does it, then one fused multiply-add.
//! - BF16: `q8f32`'s `bf16_gemv` over the file's words and the f32 input
//!   (each value widened as it is read, so exact), the compressor's and the
//!   indexer's projections.
//! - MXFP8: `q8f32`'s E4M3 gemv over the card's two planes, the dense site's
//!   own entry, at any K of whole 32-value blocks (a tensor-parallel rank's
//!   part of the shared down among them).
//!
//! Two shapes of their own, where the file's format is a K-quant:
//! - `attn_output_a`'s block diagonal ([`DenseKernels::enqueue_q3k_heads`]):
//!   group `g`'s rows dot column `g` of a q8_1 activation of `groups`
//!   columns — each row bit for bit what `q3k_gemv` computes for it on that
//!   column alone; a Q5_K file's ([`DenseKernels::enqueue_q5k_heads`]) dots
//!   its group's window of the f32 heads, each row bit for bit what the Q5_K
//!   gemv computes for it on that window alone, and over a pass's tokens
//!   ([`DenseKernels::enqueue_q5k_heads_groups`]) eight of them to a decoded
//!   weight;
//! - the shared expert's gate·up·SwiGLU
//!   ([`DenseKernels::enqueue_shexp_gate_up_q3k`]): both Q3_K dots against the
//!   one q8_1 column, then `experts::swiglu_clamp` — the routed experts'
//!   `ds41_expert_gate_up` on one expert of its own.
//!
//! Numeric contract of the Q5_K gemv: one warp per row; lane `L` walks the
//! row's super-blocks in order, and in each its eight values `64j + L` and
//! `64j + 32 + L` for `j` ascending, the pair in that order; a value is
//! `fma(q, d·sc, −(dmin·m))` with the two products rounded first
//! (`dequant_q5_k`'s op order), and `acc = fma(value, x, acc)` from 0. The
//! 32 lane sums then go through `warp::reduce_sum_f32`.
//!
//! m columns (the k-token pass): every kernel here has an m-column twin
//! (`_mcol`, m in 1..=8) whose column c is its one-column launch on column c
//! alone, bit for bit — the weights decoded once per row step for all m
//! columns, each column folded in the one-column order (`cores::q3k_row_dot`'s
//! contract; the Q5_K accumulators one per column in the order above). The
//! launchers send m = 1 to the one-column kernel. Output layouts: the plain
//! projections `y[r·m + c]` (the K-quant gemvs' layout, [`DenseKernels::enqueue_m`]);
//! the block diagonal and the shared expert token-major, `y[c·rows + r]`, the
//! m columns the next projection quantizes.

use bloomery_gpu::cores::{q3k_row_dot, q3k_row_dot_cols};
use bloomery_gpu::gemm::GemmWeight;
use bloomery_gpu::q8f32::{E4m3GemvArgs, E4m3Weight, GemvOut};
use bloomery_gpu::site::{self, SiteTy};
use bloomery_gpu::weights::{DevWeight, Weights};
use bloomery_gpu::{
    ColGroups, DeviceTensor, Gpu, GpuError, Q8Act, col_group, col_group_count, col_group_of,
    col_sums, launch_u32, store_cols,
};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::convert::{cvt_f32_f16x2_hi, cvt_f32_f16x2_lo};
use cuda_device::float::{fma_rn_f32, mul_rn_f32};
use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread, warp};
use cuda_host::cuda_module;
use std::sync::Arc;

use bloomery_gpu::fault::FaultSink;
use bloomery_gpu::kquant::act::{self, ACT_SWIGLU_CLAMP};

const WHAT: &str = "deepseek41 dense";

/// Threads per block of every kernel here: eight warps, a warp per row.
const BLOCK: u32 = 256;

/// Bytes, and u32 words, of one Q5_K super-block of 256 values: `d` and
/// `dmin` (f16), 12 scale bytes, 32 high-bit bytes, 128 low-nibble bytes.
pub(crate) const Q5K_BYTES: usize = 176;
pub(crate) const Q5K_WORDS: usize = Q5K_BYTES / 4;

/// Byte `i` of the words from `base`.
///
/// # Safety
///
/// `base + i / 4 < w.len()`.
#[inline(always)]
unsafe fn byte(w: &[u32], base: usize, i: usize) -> u32 {
    // SAFETY: the covering word is inside `w` by this function's contract.
    (unsafe { *w.get_unchecked(base + i / 4) } >> (8 * (i % 4))) & 0xff
}

/// `get_scale_min_k4(j, scales)` of the super-block whose scale bytes start
/// at word `sc` (byte 4 of the super-block): the 6-bit scale and min of
/// sub-block `j` (0..8).
///
/// # Safety
///
/// `sc + 3 <= w.len()`.
#[inline(always)]
unsafe fn scale_min(w: &[u32], sc: usize, j: usize) -> (u32, u32) {
    // SAFETY: every byte index below is under 12, inside the three words
    // from `sc` by this function's contract.
    unsafe {
        if j < 4 {
            (byte(w, sc, j) & 63, byte(w, sc, j + 4) & 63)
        } else {
            (
                (byte(w, sc, j + 4) & 0x0f) | ((byte(w, sc, j - 4) >> 6) << 4),
                (byte(w, sc, j + 4) >> 4) | ((byte(w, sc, j) >> 6) << 4),
            )
        }
    }
}

/// Lane `lane`'s two values of sub-block pair `j` (0..4) of the Q5_K
/// super-block at word `base` — values `64j + lane` and `64j + 32 + lane`,
/// dequantized in the module's op order from the super-block scales `d`,
/// `dmin` and the lane's high-bit byte `qh`.
///
/// # Safety
///
/// `base + 44 <= w.len()`, `lane < 32`, `j < 4`.
#[inline(always)]
unsafe fn q5k_values(
    w: &[u32],
    base: usize,
    j: usize,
    lane: usize,
    d: f32,
    dmin: f32,
    qh: u32,
) -> (f32, f32) {
    // SAFETY: the scale words base+1 .. base+4 and the low-nibble byte 32j +
    // lane of the 128 from word base + 12 are inside the super-block.
    let ((sc1, m1), (sc2, m2), ql) = unsafe {
        (
            scale_min(w, base + 1, 2 * j),
            scale_min(w, base + 1, 2 * j + 1),
            byte(w, base + 12, 32 * j + lane),
        )
    };
    let d1 = mul_rn_f32(d, sc1 as f32);
    let n1 = mul_rn_f32(dmin, m1 as f32);
    let d2 = mul_rn_f32(d, sc2 as f32);
    let n2 = mul_rn_f32(dmin, m2 as f32);
    let q1 = (ql & 0x0f) + 16 * ((qh >> (2 * j)) & 1);
    let q2 = (ql >> 4) + 16 * ((qh >> (2 * j + 1)) & 1);
    (
        fma_rn_f32(q1 as f32, d1, -n1),
        fma_rn_f32(q2 as f32, d2, -n2),
    )
}

/// Lane `lane`'s partial sum of Q5_K row `row` (`n_sb` super-blocks, word
/// aligned: 176 bytes each) against the f32 column `x`, in the module's
/// contract order.
///
/// # Safety
///
/// `w.len() >= (row + 1) · 44 · n_sb`, `x.len() >= 256 · n_sb`, `lane < 32`.
#[inline(always)]
pub(crate) unsafe fn q5k_lane_partial(
    w: &[u32],
    x: &[f32],
    n_sb: usize,
    row: usize,
    lane: usize,
) -> f32 {
    let mut acc = 0.0f32;
    let mut sb = 0usize;
    while sb < n_sb {
        let base = (row * n_sb + sb) * Q5K_WORDS;
        // SAFETY: base + 44 <= w.len() for sb < n_sb by this function's
        // contract; every word read below is one of those 44.
        let (dm, qh) = unsafe { (*w.get_unchecked(base), byte(w, base + 4, lane)) };
        let (d, dmin) = (cvt_f32_f16x2_lo(dm), cvt_f32_f16x2_hi(dm));
        let mut j = 0usize;
        while j < 4 {
            // SAFETY: the super-block is inside `w` (above), lane < 32, j < 4.
            let (v1, v2) = unsafe { q5k_values(w, base, j, lane, d, dmin, qh) };
            let at = 256 * sb + 64 * j + lane;
            // SAFETY: at + 32 < 256 · n_sb <= x.len() by this function's
            // contract.
            let (x1, x2) = unsafe { (*x.get_unchecked(at), *x.get_unchecked(at + 32)) };
            acc = fma_rn_f32(v1, x1, acc);
            acc = fma_rn_f32(v2, x2, acc);
            j += 1;
        }
        sb += 1;
    }
    acc
}

/// One column's step of the m-column Q5_K walk: `acc` folds the pair `v1`,
/// `v2` against that column's values `at` and `at + 32`, the order
/// [`q5k_lane_partial`] folds them in.
///
/// # Safety
///
/// `at + 32 < x.len()`.
#[inline(always)]
unsafe fn q5k_col_step(acc: f32, v1: f32, v2: f32, x: &[f32], at: usize) -> f32 {
    // SAFETY: both indices are inside `x` by this function's contract.
    let (x1, x2) = unsafe { (*x.get_unchecked(at), *x.get_unchecked(at + 32)) };
    fma_rn_f32(v2, x2, fma_rn_f32(v1, x1, acc))
}

/// Lane `lane`'s partial sums of Q5_K row `row` against `m` f32 columns of
/// `256 · n_sb` values (column c at `x[c·k ..]`, `k` the columns' stride):
/// each value decoded once and folded into every column's accumulator in
/// [`q5k_lane_partial`]'s order, so column c is that function on column c
/// alone. Columns past `m` stay 0.0.
///
/// # Safety
///
/// `w.len() >= (row + 1) · 44 · n_sb`, `x.len() >= (m − 1) · k + 256 · n_sb`,
/// `m` in 1..=8 and block-uniform, `lane < 32`.
#[inline(always)]
unsafe fn q5k_lane_partials(
    w: &[u32],
    (x, k): (&[f32], usize),
    n_sb: usize,
    row: usize,
    m: usize,
    lane: usize,
) -> [f32; 8] {
    let [
        mut a0,
        mut a1,
        mut a2,
        mut a3,
        mut a4,
        mut a5,
        mut a6,
        mut a7,
    ] = [0.0f32; 8];
    let mut sb = 0usize;
    while sb < n_sb {
        let base = (row * n_sb + sb) * Q5K_WORDS;
        // SAFETY: base + 44 <= w.len() for sb < n_sb by this function's
        // contract; every word read below is one of those 44.
        let (dm, qh) = unsafe { (*w.get_unchecked(base), byte(w, base + 4, lane)) };
        let (d, dmin) = (cvt_f32_f16x2_lo(dm), cvt_f32_f16x2_hi(dm));
        let mut j = 0usize;
        while j < 4 {
            // SAFETY: the super-block is inside `w` (above), lane < 32, j < 4.
            let (v1, v2) = unsafe { q5k_values(w, base, j, lane, d, dmin, qh) };
            let at = 256 * sb + 64 * j + lane;
            // SAFETY: every column c < m reads c·k + at + 32 < c·k + 256·n_sb
            // <= x.len() by this function's contract; the guards are
            // block-uniform, so no warp diverges on them.
            unsafe {
                a0 = q5k_col_step(a0, v1, v2, x, at);
                if m > 1 {
                    a1 = q5k_col_step(a1, v1, v2, x, k + at);
                }
                if m > 2 {
                    a2 = q5k_col_step(a2, v1, v2, x, 2 * k + at);
                }
                if m > 3 {
                    a3 = q5k_col_step(a3, v1, v2, x, 3 * k + at);
                }
                if m > 4 {
                    a4 = q5k_col_step(a4, v1, v2, x, 4 * k + at);
                }
                if m > 5 {
                    a5 = q5k_col_step(a5, v1, v2, x, 5 * k + at);
                }
                if m > 6 {
                    a6 = q5k_col_step(a6, v1, v2, x, 6 * k + at);
                }
                if m > 7 {
                    a7 = q5k_col_step(a7, v1, v2, x, 7 * k + at);
                }
            }
            j += 1;
        }
        sb += 1;
    }
    [a0, a1, a2, a3, a4, a5, a6, a7]
}

#[cuda_module]
mod dense_kernels {
    use super::*;

    /// `y[r] = W[r] · x` for a Q5_K weight of `n_rows` rows of `n_sb`
    /// super-blocks and one f32 column `x`: a warp per row, eight rows per
    /// block, the module's contract order.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            w.len() >= n_rows * 44 * n_sb,
            x.len() >= 256 * n_sb,
            y.len() >= n_rows
        )
    )]
    pub fn ds41_q5k_gemv_f32(
        w: &[u32],
        x: &[f32],
        n_rows: u32,
        n_sb: u32,
        mut y: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get() % 256;
        let row = (thread::index_1d().get() / 256) * 8 + t / 32;
        if row >= n_rows as usize {
            return;
        }
        let lane = warp::lane_id() as usize;
        // SAFETY: row < n_rows puts the row's words inside w, and x holds
        // 256·n_sb values, by the launch contract; lane < 32.
        let f = unsafe { q5k_lane_partial(w, x, n_sb as usize, row, lane) };
        let s = warp::reduce_sum_f32(f);
        if lane == 0 {
            // SAFETY: row < n_rows <= y.len(); lane 0 of the row's warp is
            // its only writer.
            unsafe { *y.get_unchecked_mut(row) = s };
        }
    }

    /// `ds41_q5k_gemv_f32` over `m_cols` (1..=8) f32 columns of `256·n_sb`
    /// values, `x[c·k ..]`: `y[r·m + c]`, column c bit for bit the
    /// one-column launch on that column.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            w.len() >= n_rows * 44 * n_sb,
            x.len() >= m_cols * 256 * n_sb,
            y.len() >= n_rows * m_cols,
            m_cols >= 1,
            m_cols <= 8
        )
    )]
    pub fn ds41_q5k_gemv_f32_mcol(
        w: &[u32],
        x: &[f32],
        n_rows: u32,
        n_sb: u32,
        m_cols: u32,
        mut y: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get() % 256;
        let row = (thread::index_1d().get() / 256) * 8 + t / 32;
        if row >= n_rows as usize {
            return;
        }
        let lane = warp::lane_id() as usize;
        let (m, n_sb) = (m_cols as usize, n_sb as usize);
        // SAFETY: row < n_rows puts the row's words inside w, x holds m
        // columns of 256·n_sb values and 1 <= m <= 8, by the launch
        // contract; lane < 32.
        let f = unsafe { q5k_lane_partials(w, (x, 256 * n_sb), n_sb, row, m, lane) };
        let s = col_sums(f, m);
        if lane == 0 {
            // SAFETY: slots row·m + c for c < m are inside y (y.len() >=
            // n_rows·m) and belong to this row's warp alone.
            unsafe { store_cols(&mut y, row * m, 1, m, s) };
        }
    }

    /// The block diagonal of a Q5_K weight at one f32 input: row `r` of
    /// `n_rows` belongs to group `r / rows_per_head` and dots that group's
    /// window of `x` (`n_sb` super-blocks from `group · x_head_stride`), the
    /// module's contract order — each row bit for bit
    /// `ds41_q5k_gemv_f32`'s on that window alone.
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
            w.len() >= n_rows * 44 * n_sb,
            groups * rows_per_head >= n_rows,
            groups >= 1,
            x.len() + x_head_stride >= groups * x_head_stride + 256 * n_sb,
            y.len() >= n_rows
        )
    )]
    pub fn ds41_q5k_gemv_heads(
        w: &[u32],
        x: &[f32],
        n_rows: u32,
        n_sb: u32,
        rows_per_head: u32,
        groups: u32,
        x_head_stride: u32,
        mut y: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get() % 256;
        let row = (thread::index_1d().get() / 256) * 8 + t / 32;
        let group = row / rows_per_head as usize;
        // The second test is the contract's, warp-uniform like the first.
        if row >= n_rows as usize || group >= groups as usize {
            return;
        }
        let lane = warp::lane_id() as usize;
        let at = group * x_head_stride as usize;
        // SAFETY: the window from `at` holds 256·n_sb values (group < groups
        // and the contract's x.len()); row < n_rows puts the row's words
        // inside w; lane < 32.
        let f = unsafe { q5k_lane_partial(w, x.get_unchecked(at..), n_sb as usize, row, lane) };
        let s = warp::reduce_sum_f32(f);
        if lane == 0 {
            // SAFETY: row < n_rows <= y.len(); lane 0 of the row's warp is
            // its only writer.
            unsafe { *y.get_unchecked_mut(row) = s };
        }
    }

    /// [`ds41_q5k_gemv_heads`] over the token groups of a [`ColGroups`] in one
    /// grid: block `b` runs token group `b % n_groups` ([`col_group_count`]) on
    /// the eight rows from `8 · (b / n_groups)` — row `r` of head group `h = r
    /// / rows_per_head` against the window at `(t0 + c)·x_col_stride +
    /// h·x_head_stride` of `x` for each of the group's `m` tokens from `t0`,
    /// a weight decoded once for the `m` — into the token-major `y[(t0 +
    /// c)·n_rows + r]`: token t bit for bit the one-token launch on its row of
    /// heads.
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
            w.len() >= n_rows * 44 * n_sb,
            groups * rows_per_head >= n_rows,
            groups >= 1,
            x.len() + x_col_stride + x_head_stride
                >= tokens * x_col_stride + groups * x_head_stride + 256 * n_sb,
            y.len() >= tokens * n_rows,
            lead >= 1,
            lead <= 8,
            lead <= tokens
        )
    )]
    pub fn ds41_q5k_gemv_heads_groups(
        w: &[u32],
        x: &[f32],
        n_rows: u32,
        n_sb: u32,
        rows_per_head: u32,
        groups: u32,
        x_head_stride: u32,
        x_col_stride: u32,
        lead: u32,
        tokens: u32,
        mut y: DisjointSlice<f32>,
    ) {
        let (lead, tokens) = (lead as usize, tokens as usize);
        let n_groups = col_group_count(lead, tokens);
        let b = thread::blockIdx_x() as usize;
        let t = thread::threadIdx_x() as usize;
        let row = (b / n_groups) * 8 + t / 32;
        let (t0, m) = col_group(b % n_groups, lead, tokens);
        let h = row / rows_per_head as usize;
        // The first and the last are block-uniform or a row's warp's own; the
        // second is the contract's.
        if row >= n_rows as usize || h >= groups as usize || m == 0 {
            return;
        }
        let lane = warp::lane_id() as usize;
        let stride = x_col_stride as usize;
        let at = t0 * stride + h * x_head_stride as usize;
        // SAFETY: the last of the m windows ends at (t0 + m − 1)·stride +
        // h·x_head_stride + 256·n_sb <= x.len() (t0 + m <= tokens, h < groups
        // and the contract's x.len()); row < n_rows puts the row's words
        // inside w; 1 <= m <= 8 and one value a block; lane < 32.
        let f = unsafe {
            let x = x.get_unchecked(at..);
            q5k_lane_partials(w, (x, stride), n_sb as usize, row, m, lane)
        };
        let s = col_sums(f, m);
        if lane == 0 {
            // SAFETY: slots (t0 + c)·n_rows + row for c < m are inside y
            // (y.len() >= tokens·n_rows, t0 + m <= tokens) and belong to this
            // row's warp alone.
            unsafe { store_cols(&mut y, t0 * n_rows as usize + row, n_rows as usize, m, s) };
        }
    }

    /// The block diagonal of a Q3_K weight: row `r` of `n_rows` belongs to
    /// group `r / rows_per_head` and dots that column of the q8_1 activation
    /// (`groups` columns of `n_sb` super-blocks), `cores::q3k_row_dot` at
    /// one column; `y[r]` from lane 0.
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
            4 * w.len() >= n_rows * 110 * n_sb,
            q.len() >= groups * 64 * iters,
            d8.len() >= groups * 2 * n_sb,
            groups * rows_per_head >= n_rows,
            y.len() >= n_rows
        )
    )]
    pub fn ds41_q3k_gemv_heads(
        w: &[u32],
        q: &[u64],
        d8: &[f32],
        n_rows: u32,
        rows_per_head: u32,
        groups: u32,
        n_sb: u32,
        iters: u32,
        mut y: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get() % 256;
        let row = (thread::index_1d().get() / 256) * 8 + t / 32;
        let col = row / rows_per_head as usize;
        // The second test is the contract's, warp-uniform like the first.
        if row >= n_rows as usize || col >= groups as usize {
            return;
        }
        let lane = warp::lane_id() as usize;
        // q3k_row_dot's contract: the row inside w, and column col (< groups,
        // as row < n_rows <= groups·rows_per_head) inside q and d8, all by the
        // launch contract; every lane of the warp calls it.
        let f = q3k_row_dot(w, q, d8, n_sb as usize, iters, row, col, 1, lane);
        let s = warp::reduce_sum_f32(f[0]);
        if lane == 0 {
            // SAFETY: row < n_rows <= y.len(); lane 0 of the row's warp is
            // its only writer.
            unsafe { *y.get_unchecked_mut(row) = s };
        }
    }

    /// `ds41_q3k_gemv_heads` for `m_cols` (1..=8) tokens: the activation
    /// holds `m_cols · groups` q8_1 columns, token t's group g at column
    /// `t·groups + g`, and row r of group g dots its group's column of every
    /// token (`cores::q3k_row_dot_cols`, stride `groups`). Token-major
    /// output, `y[t·n_rows + r]`; token t bit for bit the one-token launch
    /// on that token's `groups` columns.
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
            4 * w.len() >= n_rows * 110 * n_sb,
            q.len() >= m_cols * groups * 64 * iters,
            d8.len() >= m_cols * groups * 2 * n_sb,
            groups * rows_per_head >= n_rows,
            y.len() >= m_cols * n_rows,
            m_cols >= 1,
            m_cols <= 8
        )
    )]
    pub fn ds41_q3k_gemv_heads_mcol(
        w: &[u32],
        q: &[u64],
        d8: &[f32],
        n_rows: u32,
        rows_per_head: u32,
        groups: u32,
        m_cols: u32,
        n_sb: u32,
        iters: u32,
        mut y: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get() % 256;
        let row = (thread::index_1d().get() / 256) * 8 + t / 32;
        let g = row / rows_per_head as usize;
        // The second test is the contract's, warp-uniform like the first.
        if row >= n_rows as usize || g >= groups as usize {
            return;
        }
        let lane = warp::lane_id() as usize;
        let m = m_cols as usize;
        // q3k_row_dot_cols's contract: the row inside w, and column g +
        // (m-1)·groups (< m·groups) inside q and d8, all by the launch
        // contract; every lane of the warp calls it.
        let f = q3k_row_dot_cols(
            w,
            q,
            d8,
            n_sb as usize,
            iters,
            row,
            g,
            groups as usize,
            m,
            lane,
        );
        let s = col_sums(f, m);
        if lane == 0 {
            // SAFETY: slots t·n_rows + row for t < m are inside y (y.len()
            // >= m·n_rows) and belong to this row's warp alone.
            unsafe { store_cols(&mut y, row, n_rows as usize, m, s) };
        }
    }

    /// [`ds41_q3k_gemv_heads_mcol`] over the token groups of a
    /// [`ColGroups`] in one grid: block `b` runs token group `b % n_groups`
    /// ([`col_group_count`]) on the eight rows from `8 · (b / n_groups)` —
    /// row `r` of head group `h = r / rows_per_head` against columns
    /// `(col0 + t0 + c)·groups + h` of the group's `m` tokens from `t0`, the
    /// core `ds41_q3k_gemv_heads_mcol` runs (its one-column body at m = 1,
    /// `ds41_q3k_gemv_heads`'s) — into the token-major `y[(t0 + c)·n_rows +
    /// r]`: token t bit for bit the one-token launch on its `groups` columns,
    /// the groups' outputs end to end.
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
            4 * w.len() >= n_rows * 110 * n_sb,
            q.len() >= col0 * groups * 64 * iters + tokens * groups * 64 * iters,
            d8.len() >= col0 * groups * 2 * n_sb + tokens * groups * 2 * n_sb,
            groups * rows_per_head >= n_rows,
            y.len() >= tokens * n_rows,
            lead >= 1,
            lead <= 8,
            lead <= tokens
        )
    )]
    pub fn ds41_q3k_gemv_heads_groups(
        w: &[u32],
        q: &[u64],
        d8: &[f32],
        n_rows: u32,
        rows_per_head: u32,
        groups: u32,
        col0: u32,
        lead: u32,
        tokens: u32,
        n_sb: u32,
        iters: u32,
        mut y: DisjointSlice<f32>,
    ) {
        let (lead, tokens) = (lead as usize, tokens as usize);
        let n_groups = col_group_count(lead, tokens);
        let b = thread::blockIdx_x() as usize;
        let t = thread::threadIdx_x() as usize;
        let row = (b / n_groups) * 8 + t / 32;
        let (t0, m) = col_group(b % n_groups, lead, tokens);
        let h = row / rows_per_head as usize;
        // Block-uniform tests; the second is the contract's.
        if row >= n_rows as usize || h >= groups as usize || m == 0 {
            return;
        }
        let lane = warp::lane_id() as usize;
        let groups = groups as usize;
        // q3k_row_dot_cols's contract: the row inside w, and column (col0 +
        // t0 + m − 1)·groups + h < (col0 + tokens)·groups inside q and d8, by
        // the launch contract; every lane of the warp calls it.
        let f = q3k_row_dot_cols(
            w,
            q,
            d8,
            n_sb as usize,
            iters,
            row,
            (col0 as usize + t0) * groups + h,
            groups,
            m,
            lane,
        );
        let s = col_sums(f, m);
        if lane == 0 {
            // SAFETY: slots (t0 + c)·n_rows + row for c < m are inside y
            // (y.len() >= tokens·n_rows, t0 + m <= tokens) and belong to this
            // row's warp alone.
            unsafe { store_cols(&mut y, t0 * n_rows as usize + row, n_rows as usize, m, s) };
        }
    }

    /// The token-major copy of rows `r0 .. r0 + rows` of a grouped launch's
    /// output over `tokens` tokens ([`ColGroups`]: group `g`'s `total_rows ×
    /// m` row-major block at `total_rows · c0`): `dst[t·rows + r] =
    /// src[total_rows·c0 + (r0 + r)·m + (t − c0)]`, token `t` in group `g` —
    /// each group's block what `bloomery_gpu::token_major` copies of
    /// its own launch. One thread per value.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            src.len() >= total_rows * tokens,
            dst.len() >= rows * tokens,
            total_rows >= r0 + rows,
            lead >= 1,
            lead <= 8,
            lead <= tokens
        )
    )]
    pub fn ds41_groups_to_tokens(
        src: &[f32],
        total_rows: u32,
        r0: u32,
        rows: u32,
        lead: u32,
        tokens: u32,
        mut dst: DisjointSlice<f32>,
    ) {
        let i = thread::index_1d().get();
        let (rows, lead, tokens) = (rows as usize, lead as usize, tokens as usize);
        if i >= rows * tokens {
            return;
        }
        let (t, r) = (i / rows, i % rows);
        let (c0, m) = col_group(col_group_of(t, lead), lead, tokens);
        let at = total_rows as usize * c0 + (r0 as usize + r) * m + (t - c0);
        // SAFETY: t < tokens puts t in a group with c0 <= t < c0 + m, so at <
        // total_rows·(c0 + m) <= total_rows·tokens <= src.len() (r0 + r <
        // total_rows); i < rows·tokens <= dst.len(), and thread i is dst[i]'s
        // only writer.
        unsafe {
            *dst.get_unchecked_mut(i) = *src.get_unchecked(at);
        }
    }

    /// The shared expert's gate·up·SwiGLU for one token, Q3_K weights: row
    /// `r` (a warp per row) dots gate row `r` and up row `r` against the one
    /// q8_1 column, reduces each with the warp tree and stores
    /// the checked SwiGLU into `h[r]` from lane 0, raising `F32Product` and
    /// writing NaN if either sum is not finite.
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
    pub fn ds41_shexp_gate_up_q3k(
        wg: &[u32],
        wu: &[u32],
        q: &[u64],
        d8: &[f32],
        n_rows: u32,
        n_sb: u32,
        iters: u32,
        limit: f32,
        fault: FaultSink,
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
        let g = warp::reduce_sum_f32(fg[0]);
        let u = warp::reduce_sum_f32(fu[0]);
        if lane == 0 {
            let v = act::apply_checked(ACT_SWIGLU_CLAMP, limit, g, u, fault);
            // SAFETY: row < n_rows <= h.len(); lane 0 of the row's warp is
            // its only writer.
            unsafe { *h.get_unchecked_mut(row) = v };
        }
    }

    /// `ds41_shexp_gate_up_q3k` for `m_cols` (1..=8) tokens: both Q3_K dots
    /// against each of the m q8_1 columns, token-major output
    /// `h[t·n_rows + r]`; token t bit for bit the one-token launch on its
    /// column.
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
            q.len() >= m_cols * 64 * iters,
            d8.len() >= m_cols * 2 * n_sb,
            h.len() >= m_cols * n_rows,
            m_cols >= 1,
            m_cols <= 8
        )
    )]
    pub fn ds41_shexp_gate_up_q3k_mcol(
        wg: &[u32],
        wu: &[u32],
        q: &[u64],
        d8: &[f32],
        n_rows: u32,
        m_cols: u32,
        n_sb: u32,
        iters: u32,
        limit: f32,
        fault: FaultSink,
        mut h: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get() % 256;
        let row = (thread::index_1d().get() / 256) * 8 + t / 32;
        if row >= n_rows as usize {
            return;
        }
        let lane = warp::lane_id() as usize;
        let m = m_cols as usize;
        let fg = q3k_row_dot(wg, q, d8, n_sb as usize, iters, row, 0, m, lane);
        let fu = q3k_row_dot(wu, q, d8, n_sb as usize, iters, row, 0, m, lane);
        let g = col_sums(fg, m);
        let u = col_sums(fu, m);
        if lane == 0 {
            let v = [
                act::apply_checked(ACT_SWIGLU_CLAMP, limit, g[0], u[0], fault),
                act::apply_checked(ACT_SWIGLU_CLAMP, limit, g[1], u[1], fault),
                act::apply_checked(ACT_SWIGLU_CLAMP, limit, g[2], u[2], fault),
                act::apply_checked(ACT_SWIGLU_CLAMP, limit, g[3], u[3], fault),
                act::apply_checked(ACT_SWIGLU_CLAMP, limit, g[4], u[4], fault),
                act::apply_checked(ACT_SWIGLU_CLAMP, limit, g[5], u[5], fault),
                act::apply_checked(ACT_SWIGLU_CLAMP, limit, g[6], u[6], fault),
                act::apply_checked(ACT_SWIGLU_CLAMP, limit, g[7], u[7], fault),
            ];
            // SAFETY: slots t·n_rows + row for t < m are inside h (h.len()
            // >= m·n_rows) and belong to this row's warp alone.
            unsafe { store_cols(&mut h, row, n_rows as usize, m, v) };
        }
    }
}

/// A dense projection's resident weight, by its file format.
#[derive(Clone, Copy)]
pub enum Dense<'w> {
    Q8_0 {
        qs: &'w DeviceTensor<u32>,
        d: &'w DeviceTensor<u16>,
    },
    Q3K(&'w DeviceTensor<u32>),
    Q4K(&'w DeviceTensor<u32>),
    Q5K(&'w DeviceTensor<u32>),
    Q6K(&'w DeviceTensor<u32>),
    /// BF16 as the file stores it, two values to a word.
    Bf16(&'w DeviceTensor<u32>),
    /// MXFP8 in the card's two planes, the common E4M3 gemv's
    /// (`site::gemv`'s MXFP8 entry), at any K of whole 32-value blocks.
    Mxfp8(E4m3Weight<'w>),
}

impl<'w> Dense<'w> {
    /// `name`'s resident weight, refused by name unless it projects `k`
    /// values onto `rows` rows at a site type this module runs (the type of
    /// its resident form, `site::resident_site`).
    pub fn of(w: &'w Weights, name: &str, k: usize, rows: usize) -> Result<Dense<'w>, GpuError> {
        const TYS: [SiteTy; 7] = [
            SiteTy::Q8_0,
            SiteTy::Q3K,
            SiteTy::Q4K,
            SiteTy::Q5K,
            SiteTy::Q6K,
            SiteTy::Bf16,
            SiteTy::Mxfp8,
        ];
        let ty = site::resident_site(w, WHAT, name, (rows, k), &TYS)?;
        match (ty, w.resident(WHAT, name)?) {
            (SiteTy::Q8_0, DevWeight::Q8_0 { qs, d, .. }) => Ok(Dense::Q8_0 { qs, d }),
            (SiteTy::Q3K, DevWeight::KQuant { w: t, .. }) => Ok(Dense::Q3K(t)),
            (SiteTy::Q4K, DevWeight::KQuant { w: t, .. }) => Ok(Dense::Q4K(t)),
            (SiteTy::Q5K, DevWeight::KQuant { w: t, .. }) => Ok(Dense::Q5K(t)),
            (SiteTy::Q6K, DevWeight::KQuant { w: t, .. }) => Ok(Dense::Q6K(t)),
            (SiteTy::Bf16, DevWeight::Bf16 { w: t, .. }) => Ok(Dense::Bf16(t)),
            (SiteTy::Mxfp8, DevWeight::Mxfp8 { .. }) => Ok(Dense::Mxfp8(w.e4m3(WHAT, name)?)),
            _ => Err(GpuError::tensor(
                WHAT,
                name,
                "in the planes of its site type",
            )),
        }
    }

    /// The projection as the grouped GEMM decodes it: a K-quant row stream
    /// and its type; `None` for the formats that are none.
    #[must_use]
    pub fn grouped(&self) -> Option<(GemmWeight, &'w DeviceTensor<u32>)> {
        match *self {
            Dense::Q3K(w) => Some((GemmWeight::Q3K, w)),
            Dense::Q4K(w) => Some((GemmWeight::Q4K, w)),
            Dense::Q5K(w) => Some((GemmWeight::Q5K, w)),
            Dense::Q6K(w) => Some((GemmWeight::Q6K, w)),
            Dense::Q8_0 { .. } | Dense::Bf16(_) | Dense::Mxfp8(_) => None,
        }
    }

    /// Whether the projection reads its input in q8_1.
    #[must_use]
    pub fn reads_q8_1(&self) -> bool {
        matches!(self, Dense::Q3K(_) | Dense::Q4K(_) | Dense::Q6K(_))
    }
}

/// The loaded module. Owns no context and no stream — every enqueue takes
/// the engine stream, so the launches order with the rest of the step and
/// are capturable.
pub struct DenseKernels {
    module: dense_kernels::LoadedModule,
}

impl DenseKernels {
    /// Load this file's device bundle into `ctx`. Load-time only.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<DenseKernels, GpuError> {
        // SAFETY: this package owns the embedded device bundle produced for
        // the module above; every launcher checks its launch contract.
        let module = unsafe { bloomery_gpu::shared_module!(dense_kernels, ctx)? };
        Ok(DenseKernels { module })
    }

    /// Enqueue `y = W · x` for one token: `x` its f32 input, `act` that
    /// input's q8_1 form when `d` reads one ([`Dense::reads_q8_1`]; the
    /// caller quantized it), `y` one f32 per row. Asynchronous,
    /// allocation-free, capturable.
    pub fn enqueue(
        &self,
        gpu: &Gpu,
        d: Dense<'_>,
        x: &DeviceBuffer<f32>,
        act: Option<&Q8Act>,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        self.enqueue_m(gpu, d, x, act, 1, y)
    }

    /// Enqueue `y = W · x` for `m` (1..=8) tokens: `x` their f32 inputs, `m`
    /// columns of the projection's K values, `act` those inputs' q8_1 form
    /// (`m` columns) when `d` reads one, `y` row-major, `y[r·m + c]`.
    /// Column c is the one-token enqueue on token c bit for bit, whatever
    /// the format. Asynchronous, allocation-free, capturable.
    pub fn enqueue_m(
        &self,
        gpu: &Gpu,
        d: Dense<'_>,
        x: &DeviceBuffer<f32>,
        act: Option<&Q8Act>,
        m: usize,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let stream = gpu.stream();
        let act = || match act {
            Some(a) if a.m() == m => Ok(a),
            Some(a) => Err(GpuError::Shape {
                what: WHAT,
                detail: format!("a q8_1 input of {} columns for {m} tokens", a.m()),
            }),
            None => Err(GpuError::Shape {
                what: WHAT,
                detail: "a K-quant projection without its input's q8_1 form".to_string(),
            }),
        };
        match d {
            Dense::Q8_0 { qs, d } => gpu.q8f32().enqueue_q8_0_gemv(stream, qs, d, x, m, y),
            Dense::Q3K(w) => gpu.enqueue_gemv_q3k(w, act()?, y),
            Dense::Q4K(w) => gpu.enqueue_gemv_q4k(w, act()?, y),
            Dense::Q5K(w) => self.enqueue_q5k(stream, w, x, m, y),
            Dense::Q6K(w) => gpu.enqueue_gemv_q6k(w, act()?, y),
            Dense::Bf16(w) => gpu.q8f32().enqueue_bf16_gemv(stream, w, x, m, y),
            Dense::Mxfp8(w) => gpu.q8f32().enqueue_e4m3_gemv(
                stream,
                E4m3GemvArgs {
                    w,
                    x,
                    m,
                    out: GemvOut::RowMajor,
                    y,
                },
            ),
        }
    }

    /// Enqueue the Q5_K f32-activation gemv of `w` (rows of whole
    /// super-blocks, word aligned) over the `m` columns of `x`, `y[r·m + c]`:
    /// the one-column kernel at `m` 1, its m-column twin otherwise.
    fn enqueue_q5k(
        &self,
        stream: &CudaStream,
        w: &DeviceTensor<u32>,
        x: &DeviceBuffer<f32>,
        m: usize,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "DenseKernels::enqueue_q5k";
        let n_rows = w.rows();
        if w.cols() == 0 || !w.cols().is_multiple_of(Q5K_WORDS) {
            return Err(GpuError::Shape {
                what,
                detail: format!(
                    "Q5_K rows of {} words: not whole super-blocks of {Q5K_WORDS}",
                    w.cols()
                ),
            });
        }
        let n_sb = w.cols() / Q5K_WORDS;
        if !(1..=8).contains(&m) || x.len() < m * 256 * n_sb || y.len() < n_rows * m {
            return Err(GpuError::Shape {
                what,
                detail: format!(
                    "m {m} (1..=8), x.len() {} < {} or y.len() {} < {}",
                    x.len(),
                    m * 256 * n_sb,
                    y.len(),
                    n_rows * m
                ),
            });
        }
        let grid = launch_u32(what, "grid", n_rows.div_ceil(8))?;
        let n_rows = launch_u32(what, "n_rows", n_rows)?;
        let n_sb = launch_u32(what, "n_sb", n_sb)?;
        let cfg = LaunchConfig1D::new(grid, BLOCK, 0);
        if m == 1 {
            let prep = self.module.prepare_ds41_q5k_gemv_f32(cfg)?;
            self.module
                .ds41_q5k_gemv_f32(stream, &prep, w.buf(), x, n_rows, n_sb, y)?;
        } else {
            let m = launch_u32(what, "m", m)?;
            let prep = self.module.prepare_ds41_q5k_gemv_f32_mcol(cfg)?;
            self.module
                .ds41_q5k_gemv_f32_mcol(stream, &prep, w.buf(), x, n_rows, n_sb, m, y)?;
        }
        Ok(())
    }

    /// Enqueue the block diagonal of Q5_K weight `w` (rows of whole
    /// super-blocks, word aligned) at one f32 input: row `r` against the
    /// weight's `k` values of `x` from `(r / rows_per_head) · x_head_stride`,
    /// the `w.rows() / rows_per_head` groups covering every row. `y` takes one
    /// f32 per row; each is [`DenseKernels::enqueue`]'s of the Q5_K weight on
    /// that window, bit for bit. Asynchronous, allocation-free, capturable.
    pub fn enqueue_q5k_heads(
        &self,
        stream: &CudaStream,
        w: &DeviceTensor<u32>,
        x: &DeviceBuffer<f32>,
        (rows_per_head, x_head_stride): (usize, usize),
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "DenseKernels::enqueue_q5k_heads";
        let n_rows = w.rows();
        if w.cols() == 0 || !w.cols().is_multiple_of(Q5K_WORDS) {
            return Err(GpuError::Shape {
                what,
                detail: format!(
                    "Q5_K rows of {} words: not whole super-blocks of {Q5K_WORDS}",
                    w.cols()
                ),
            });
        }
        let n_sb = w.cols() / Q5K_WORDS;
        if rows_per_head == 0 || n_rows == 0 || !n_rows.is_multiple_of(rows_per_head) {
            return Err(GpuError::Shape {
                what,
                detail: format!("{n_rows} rows are not whole groups of {rows_per_head}"),
            });
        }
        let groups = n_rows / rows_per_head;
        let need_x = (groups - 1) * x_head_stride + 256 * n_sb;
        if x.len() < need_x || y.len() < n_rows {
            return Err(GpuError::Shape {
                what,
                detail: format!(
                    "{groups} groups of {rows_per_head} rows at stride {x_head_stride}: x.len() {} \
                     < {need_x} or y.len() {} < {n_rows}",
                    x.len(),
                    y.len()
                ),
            });
        }
        let grid = launch_u32(what, "grid", n_rows.div_ceil(8))?;
        let n_rows = launch_u32(what, "n_rows", n_rows)?;
        let n_sb = launch_u32(what, "n_sb", n_sb)?;
        let rows_per_head = launch_u32(what, "rows_per_head", rows_per_head)?;
        let groups = launch_u32(what, "groups", groups)?;
        let x_head_stride = launch_u32(what, "x_head_stride", x_head_stride)?;
        let prep = self
            .module
            .prepare_ds41_q5k_gemv_heads(LaunchConfig1D::new(grid, BLOCK, 0))?;
        self.module.ds41_q5k_gemv_heads(
            stream,
            &prep,
            w.buf(),
            x,
            n_rows,
            n_sb,
            rows_per_head,
            groups,
            x_head_stride,
            y,
        )?;
        Ok(())
    }

    /// Enqueue the block diagonal of Q5_K weight `a.w` over a prompt pass's
    /// token groups in one launch ([`Q5kHeadsGroupsArgs`]): token t is
    /// [`DenseKernels::enqueue_q5k_heads`] on its row of `a.x`, bit for bit,
    /// token-major into `a.y` from the groups' first token. Asynchronous,
    /// allocation-free, capturable.
    pub fn enqueue_q5k_heads_groups(
        &self,
        stream: &CudaStream,
        a: Q5kHeadsGroupsArgs<'_>,
    ) -> Result<(), GpuError> {
        let what = "DenseKernels::enqueue_q5k_heads_groups";
        let refuse = |detail: String| Err(GpuError::Shape { what, detail });
        let (n_rows, words, per) = (a.w.rows(), a.w.cols(), a.rows_per_head);
        if words == 0 || !words.is_multiple_of(Q5K_WORDS) {
            return refuse(format!(
                "Q5_K rows of {words} words: not whole super-blocks of {Q5K_WORDS}"
            ));
        }
        if per == 0 || n_rows == 0 || !n_rows.is_multiple_of(per) {
            return refuse(format!("{n_rows} rows are not whole groups of {per}"));
        }
        let (n_sb, groups) = (words / Q5K_WORDS, n_rows / per);
        let (col0, lead, tokens) = (a.tokens.col0(), a.tokens.lead(), a.tokens.cols());
        if col0 != 0 {
            return refuse(format!("the first token is row {col0} of x, not its first"));
        }
        let need_x = (tokens - 1) * a.x_col_stride + (groups - 1) * a.x_head_stride + 256 * n_sb;
        if a.x.len() < need_x || a.y.len() < tokens * n_rows {
            return refuse(format!(
                "{tokens} tokens at stride {} of {groups} groups of {per} rows at stride {}: \
                 x.len() {} < {need_x} or y.len() {} < {}",
                a.x_col_stride,
                a.x_head_stride,
                a.x.len(),
                a.y.len(),
                tokens * n_rows
            ));
        }
        let grid = launch_u32(what, "grid", a.tokens.count() * n_rows.div_ceil(8))?;
        let n_rows = launch_u32(what, "n_rows", n_rows)?;
        let n_sb = launch_u32(what, "n_sb", n_sb)?;
        let per = launch_u32(what, "rows_per_head", per)?;
        let groups = launch_u32(what, "groups", groups)?;
        let x_head_stride = launch_u32(what, "x_head_stride", a.x_head_stride)?;
        let x_col_stride = launch_u32(what, "x_col_stride", a.x_col_stride)?;
        let lead = launch_u32(what, "lead", lead)?;
        let tokens = launch_u32(what, "tokens", tokens)?;
        let prep = self
            .module
            .prepare_ds41_q5k_gemv_heads_groups(LaunchConfig1D::new(grid, BLOCK, 0))?;
        self.module.ds41_q5k_gemv_heads_groups(
            stream,
            &prep,
            a.w.buf(),
            a.x,
            n_rows,
            n_sb,
            per,
            groups,
            x_head_stride,
            x_col_stride,
            lead,
            tokens,
            a.y,
        )?;
        Ok(())
    }

    /// Enqueue the block diagonal of Q3_K weight `w` (`w.rows()` rows of
    /// `act.n_sb()` super-blocks): row `r` against column `r /
    /// rows_per_head` of `act`, which holds one column per group, the groups
    /// covering every row. `y` takes one f32 per row. Asynchronous,
    /// allocation-free, capturable.
    pub fn enqueue_q3k_heads(
        &self,
        stream: &CudaStream,
        w: &DeviceTensor<u32>,
        act: &Q8Act,
        rows_per_head: usize,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "DenseKernels::enqueue_q3k_heads";
        let (n_rows, groups, n_sb) = (w.rows(), act.m(), act.n_sb());
        if rows_per_head == 0 || n_rows != groups * rows_per_head {
            return Err(GpuError::Shape {
                what,
                detail: format!(
                    "{n_rows} rows are not {groups} groups of {rows_per_head}: one q8_1 column \
                     per group"
                ),
            });
        }
        kquant_rows(what, w, 110, n_sb)?;
        if y.len() < n_rows {
            return Err(GpuError::Shape {
                what,
                detail: format!("y.len() {} < {n_rows}", y.len()),
            });
        }
        let grid = launch_u32(what, "grid", n_rows.div_ceil(8))?;
        let n_rows = launch_u32(what, "n_rows", n_rows)?;
        let rows_per_head = launch_u32(what, "rows_per_head", rows_per_head)?;
        let groups = launch_u32(what, "groups", groups)?;
        let n_sb = launch_u32(what, "n_sb", n_sb)?;
        let prep = self
            .module
            .prepare_ds41_q3k_gemv_heads(LaunchConfig1D::new(grid, BLOCK, 0))?;
        self.module.ds41_q3k_gemv_heads(
            stream,
            &prep,
            w.buf(),
            act.q3(),
            act.d8(),
            n_rows,
            rows_per_head,
            groups,
            n_sb,
            n_sb.div_ceil(2),
            y,
        )?;
        Ok(())
    }

    /// Enqueue the block diagonal of Q3_K weight `a.w` for `a.m` (1..=8)
    /// tokens ([`Q3kHeadsMcolArgs`]): row `r` of group `g = r /
    /// rows_per_head` against column `t·groups + g` of the activation for
    /// every token t, token-major into `a.y`. Token t is
    /// [`DenseKernels::enqueue_q3k_heads`] on that token's `groups` columns,
    /// bit for bit; one token is that kernel. Asynchronous, allocation-free,
    /// capturable.
    pub fn enqueue_q3k_heads_mcol(
        &self,
        stream: &CudaStream,
        a: Q3kHeadsMcolArgs<'_>,
    ) -> Result<(), GpuError> {
        let what = "DenseKernels::enqueue_q3k_heads_mcol";
        let (n_rows, groups, n_sb, m) = (a.w.rows(), a.groups, a.n_sb, a.m);
        if a.rows_per_head == 0 || n_rows != groups * a.rows_per_head || !(1..=8).contains(&m) {
            return Err(GpuError::Shape {
                what,
                detail: format!(
                    "{n_rows} rows are not {groups} groups of {}, or m {m} is not in 1..=8",
                    a.rows_per_head
                ),
            });
        }
        kquant_rows(what, a.w, 110, n_sb)?;
        let cols = m * groups;
        if a.q3.len() < cols * 64 * n_sb.div_ceil(2)
            || a.d8.len() < cols * 2 * n_sb
            || a.y.len() < m * n_rows
        {
            return Err(GpuError::Shape {
                what,
                detail: format!(
                    "{cols} q8_1 columns of {n_sb} super-blocks want {} code and {} scale \
                     slots, got {} and {}; y wants {}, got {}",
                    cols * 64 * n_sb.div_ceil(2),
                    cols * 2 * n_sb,
                    a.q3.len(),
                    a.d8.len(),
                    m * n_rows,
                    a.y.len()
                ),
            });
        }
        let grid = launch_u32(what, "grid", n_rows.div_ceil(8))?;
        let n_rows = launch_u32(what, "n_rows", n_rows)?;
        let rows_per_head = launch_u32(what, "rows_per_head", a.rows_per_head)?;
        let groups = launch_u32(what, "groups", groups)?;
        let n_sb = launch_u32(what, "n_sb", n_sb)?;
        let cfg = LaunchConfig1D::new(grid, BLOCK, 0);
        if m == 1 {
            let prep = self.module.prepare_ds41_q3k_gemv_heads(cfg)?;
            self.module.ds41_q3k_gemv_heads(
                stream,
                &prep,
                a.w.buf(),
                a.q3,
                a.d8,
                n_rows,
                rows_per_head,
                groups,
                n_sb,
                n_sb.div_ceil(2),
                a.y,
            )?;
        } else {
            let m = launch_u32(what, "m", m)?;
            let prep = self.module.prepare_ds41_q3k_gemv_heads_mcol(cfg)?;
            self.module.ds41_q3k_gemv_heads_mcol(
                stream,
                &prep,
                a.w.buf(),
                a.q3,
                a.d8,
                n_rows,
                rows_per_head,
                groups,
                m,
                n_sb,
                n_sb.div_ceil(2),
                a.y,
            )?;
        }
        Ok(())
    }

    /// Enqueue the block diagonal of Q3_K weight `a.w` over a prompt pass's
    /// token groups in one launch ([`Q3kHeadsGroupsArgs`]): each group's
    /// tokens [`DenseKernels::enqueue_q3k_heads_mcol`] on that group's
    /// columns alone, bit for bit, token-major into `a.y` from the groups'
    /// first token. Asynchronous, allocation-free, capturable.
    pub fn enqueue_q3k_heads_groups(
        &self,
        stream: &CudaStream,
        a: Q3kHeadsGroupsArgs<'_>,
    ) -> Result<(), GpuError> {
        let what = "DenseKernels::enqueue_q3k_heads_groups";
        let (n_rows, groups, n_sb) = (a.w.rows(), a.groups, a.act.n_sb());
        let (col0, lead, tokens) = (a.tokens.col0(), a.tokens.lead(), a.tokens.cols());
        if a.rows_per_head == 0 || n_rows != groups * a.rows_per_head {
            return Err(GpuError::Shape {
                what,
                detail: format!(
                    "{n_rows} rows are not {groups} groups of {}",
                    a.rows_per_head
                ),
            });
        }
        kquant_rows(what, a.w, 110, n_sb)?;
        if (col0 + tokens) * groups > a.act.m() || a.y.len() < tokens * n_rows {
            return Err(GpuError::Shape {
                what,
                detail: format!(
                    "tokens {col0}..{} of {groups} columns each in an activation of {}; y wants \
                     {}, got {}",
                    col0 + tokens,
                    a.act.m(),
                    tokens * n_rows,
                    a.y.len()
                ),
            });
        }
        let grid = launch_u32(what, "grid", a.tokens.count() * n_rows.div_ceil(8))?;
        let n_rows = launch_u32(what, "n_rows", n_rows)?;
        let rows_per_head = launch_u32(what, "rows_per_head", a.rows_per_head)?;
        let groups = launch_u32(what, "groups", groups)?;
        let col0 = launch_u32(what, "col0", col0)?;
        let lead = launch_u32(what, "lead", lead)?;
        let tokens = launch_u32(what, "tokens", tokens)?;
        let n_sb = launch_u32(what, "n_sb", n_sb)?;
        let prep = self
            .module
            .prepare_ds41_q3k_gemv_heads_groups(LaunchConfig1D::new(grid, BLOCK, 0))?;
        self.module.ds41_q3k_gemv_heads_groups(
            stream,
            &prep,
            a.w.buf(),
            a.act.q3(),
            a.act.d8(),
            n_rows,
            rows_per_head,
            groups,
            col0,
            lead,
            tokens,
            n_sb,
            n_sb.div_ceil(2),
            a.y,
        )?;
        Ok(())
    }

    /// Enqueue the token-major copy of `part`'s rows of a grouped launch's
    /// output `src` over the tokens of `groups` (laid out as
    /// `Gpu::enqueue_gemv_q3k_groups` lays it) into `dst`, `part.rows`
    /// values a token: each group's tokens what the transpose of its own
    /// launch's output copies. Refused before the launch when the rows pass
    /// the output's or a buffer is short. Asynchronous, allocation-free.
    pub fn enqueue_groups_to_tokens(
        &self,
        stream: &CudaStream,
        src: &DeviceBuffer<f32>,
        part: RowsPart,
        groups: ColGroups,
        dst: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "DenseKernels::enqueue_groups_to_tokens";
        let RowsPart {
            total_rows,
            r0,
            rows,
        } = part;
        let tokens = groups.cols();
        if rows == 0
            || r0 + rows > total_rows
            || src.len() < total_rows * tokens
            || dst.len() < rows * tokens
        {
            return Err(GpuError::Shape {
                what,
                detail: format!(
                    "rows {r0}..{} of {total_rows} over {tokens} tokens from {} values into {}",
                    r0 + rows,
                    src.len(),
                    dst.len()
                ),
            });
        }
        let grid = launch_u32(what, "grid", (rows * tokens).div_ceil(BLOCK as usize))?;
        let total_rows = launch_u32(what, "total_rows", total_rows)?;
        let r0 = launch_u32(what, "r0", r0)?;
        let rows = launch_u32(what, "rows", rows)?;
        let lead = launch_u32(what, "lead", groups.lead())?;
        let tokens = launch_u32(what, "tokens", tokens)?;
        let prep = self
            .module
            .prepare_ds41_groups_to_tokens(LaunchConfig1D::new(grid, BLOCK, 0))?;
        self.module
            .ds41_groups_to_tokens(stream, &prep, src, total_rows, r0, rows, lead, tokens, dst)?;
        Ok(())
    }

    /// Enqueue the shared expert's gate·up·SwiGLU for `act.m()` (1..=8)
    /// tokens from Q3_K `gate` and `up` (the same rows of `act.n_sb()`
    /// super-blocks) and the tokens' q8_1 columns `act`; `h` takes one f32
    /// per row and token, token-major (`h[t·rows + r]`). At one token this
    /// is the one-token kernel; at more, its m-column twin, token t bit for
    /// bit the one-token launch on its column. Asynchronous,
    /// allocation-free, capturable.
    #[allow(
        clippy::too_many_arguments,
        reason = "the shared gate-up launch inputs and its fault sink (rust-quality R8)"
    )]
    pub fn enqueue_shexp_gate_up_q3k(
        &self,
        stream: &CudaStream,
        gate: &DeviceTensor<u32>,
        up: &DeviceTensor<u32>,
        act: &Q8Act,
        limit: f32,
        fault: FaultSink,
        h: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "DenseKernels::enqueue_shexp_gate_up_q3k";
        let (n_rows, n_sb, m) = (gate.rows(), act.n_sb(), act.m());
        if up.rows() != n_rows || h.len() < m * n_rows {
            return Err(GpuError::Shape {
                what,
                detail: format!(
                    "gate and up of one height and h of m of it: m {m}, gate {n_rows} rows, \
                     up {}, h.len() {}",
                    up.rows(),
                    h.len()
                ),
            });
        }
        kquant_rows(what, gate, 110, n_sb)?;
        kquant_rows(what, up, 110, n_sb)?;
        let grid = launch_u32(what, "grid", n_rows.div_ceil(8))?;
        let n_rows = launch_u32(what, "n_rows", n_rows)?;
        let n_sb = launch_u32(what, "n_sb", n_sb)?;
        let cfg = LaunchConfig1D::new(grid, BLOCK, 0);
        if m == 1 {
            let prep = self.module.prepare_ds41_shexp_gate_up_q3k(cfg)?;
            self.module.ds41_shexp_gate_up_q3k(
                stream,
                &prep,
                gate.buf(),
                up.buf(),
                act.q3(),
                act.d8(),
                n_rows,
                n_sb,
                n_sb.div_ceil(2),
                limit,
                fault,
                h,
            )?;
        } else {
            let m = launch_u32(what, "m", m)?;
            let prep = self.module.prepare_ds41_shexp_gate_up_q3k_mcol(cfg)?;
            self.module.ds41_shexp_gate_up_q3k_mcol(
                stream,
                &prep,
                gate.buf(),
                up.buf(),
                act.q3(),
                act.d8(),
                n_rows,
                m,
                n_sb,
                n_sb.div_ceil(2),
                limit,
                fault,
                h,
            )?;
        }
        Ok(())
    }
}

/// Arguments of [`DenseKernels::enqueue_q3k_heads_mcol`].
pub struct Q3kHeadsMcolArgs<'a> {
    /// The Q3_K block-diagonal weight, `groups · rows_per_head` rows.
    pub w: &'a DeviceTensor<u32>,
    /// The activation's codes, `m · groups` q8_1 columns of `n_sb`
    /// super-blocks in [`Q8Act::q3`]'s per-column layout, token t's group g
    /// at column `t·groups + g`. The quantizer is column-local, so these are
    /// the bytes of the m one-token activations laid end to end.
    pub q3: &'a DeviceBuffer<u64>,
    /// The activation's block scales, in [`Q8Act::d8`]'s per-column layout.
    pub d8: &'a DeviceBuffer<f32>,
    pub n_sb: usize,
    pub groups: usize,
    pub rows_per_head: usize,
    /// Tokens, 1..=8.
    pub m: usize,
    /// `m · rows` outputs, token-major.
    pub y: &'a mut DeviceBuffer<f32>,
}

/// Arguments of [`DenseKernels::enqueue_q3k_heads_groups`].
pub struct Q3kHeadsGroupsArgs<'a> {
    /// The Q3_K block-diagonal weight, `groups · rows_per_head` rows.
    pub w: &'a DeviceTensor<u32>,
    /// The heads in q8_1, `groups` columns a token — token t's group g at
    /// column `t·groups + g`, [`Q3kHeadsMcolArgs::q3`]'s layout.
    pub act: &'a Q8Act,
    pub groups: usize,
    pub rows_per_head: usize,
    /// The tokens, counted in the activation's tokens, and their groups.
    pub tokens: ColGroups,
    /// `tokens.cols() · rows` outputs, token-major from the groups' first
    /// token.
    pub y: &'a mut DeviceBuffer<f32>,
}

/// Arguments of [`DenseKernels::enqueue_q5k_heads_groups`].
pub struct Q5kHeadsGroupsArgs<'a> {
    /// The Q5_K block-diagonal weight, whole groups of `rows_per_head` rows.
    pub w: &'a DeviceTensor<u32>,
    /// The heads in f32: group `g`'s window of token `t` from `t ·
    /// x_col_stride + g · x_head_stride`.
    pub x: &'a DeviceBuffer<f32>,
    pub rows_per_head: usize,
    pub x_head_stride: usize,
    pub x_col_stride: usize,
    /// The tokens, the first of them the first of `x`, and their groups.
    pub tokens: ColGroups,
    /// `tokens.cols() · rows` outputs, token-major.
    pub y: &'a mut DeviceBuffer<f32>,
}

/// Rows `r0 .. r0 + rows` of a projection of `total_rows` rows: a part of a
/// joined launch's output.
#[derive(Clone, Copy, Debug)]
pub struct RowsPart {
    pub total_rows: usize,
    pub r0: usize,
    pub rows: usize,
}

/// Refuse a K-quant tensor whose rows are not `n_sb` super-blocks of
/// `sb_bytes`: its flat word stream is the upload's (`CardFormat::KQuant`,
/// zero-padded at its end to whole words per row).
fn kquant_rows(
    what: &'static str,
    w: &DeviceTensor<u32>,
    sb_bytes: usize,
    n_sb: usize,
) -> Result<(), GpuError> {
    let rows = w.rows();
    let words = (rows * sb_bytes * n_sb).div_ceil(4).div_ceil(rows.max(1));
    if rows == 0 || n_sb == 0 || w.cols() != words {
        return Err(GpuError::Shape {
            what,
            detail: format!(
                "{rows} rows of {} words: not rows of {n_sb} super-blocks of {sb_bytes} bytes \
                 ({words} words a row)",
                w.cols()
            ),
        });
    }
    Ok(())
}

/// Deterministic test data for the hardware tests of this crate's Q5_K and
/// BF16 sites.
#[cfg(test)]
pub(crate) mod testdata {
    use super::Q5K_WORDS;

    /// `n` values in [-1, 1) from a linear congruential stream seeded `seed`.
    pub(crate) fn f32s(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    /// `rows` Q5_K rows of `n_sb` super-blocks as words: random scale, high
    /// and low bits under finite f16 `d` and `dmin`.
    pub(crate) fn q5k_words(rows: usize, n_sb: usize, seed: u64) -> Vec<u32> {
        let mut s = seed.wrapping_mul(2862933555777941757).wrapping_add(3);
        let mut next = move || {
            s = s.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
            (s >> 33) as u32
        };
        let d_bits = [0x3000u16, 0x3400, 0x2c00, 0x3800];
        let mut words = Vec::with_capacity(rows * n_sb * Q5K_WORDS);
        for b in 0..rows * n_sb {
            let dm = u32::from(d_bits[b % 4]) | (u32::from(d_bits[(b / 4) % 4] >> 1) << 16);
            words.push(dm);
            words.extend((1..Q5K_WORDS).map(|_| next()));
        }
        words
    }
}

#[cfg(test)]
mod tests {
    use super::testdata::{f32s, q5k_words};
    use super::*;

    /// Bits of the host copy of `y`.
    fn bits(y: &DeviceBuffer<f32>, stream: &CudaStream) -> Vec<u32> {
        y.to_host_vec(stream)
            .expect("rows")
            .iter()
            .map(|v| v.to_bits())
            .collect()
    }

    #[test]
    #[ignore = "needs a CUDA card"]
    fn hw_q5k_heads_row_is_the_gemv_on_its_window() {
        const GROUPS: usize = 3;
        const ROWS_PER_HEAD: usize = 16;
        const N_SB: usize = 2;
        // A stride that is not the window: a group read at the wrong stride
        // reads another group's values.
        const STRIDE: usize = 600;
        let gpu = Gpu::new().expect("card");
        let stream = gpu.stream();
        let dense = DenseKernels::load(gpu.context()).expect("dense");
        let words = q5k_words(GROUPS * ROWS_PER_HEAD, N_SB, 1);
        let cols = N_SB * Q5K_WORDS;
        let w = DeviceTensor::upload(stream, &words, GROUPS * ROWS_PER_HEAD, cols).expect("w");
        let x = f32s((GROUPS - 1) * STRIDE + 256 * N_SB, 2);
        let xd = DeviceBuffer::from_host(stream, &x).expect("x");
        let mut y = DeviceBuffer::zeroed(stream, GROUPS * ROWS_PER_HEAD).expect("y");
        dense
            .enqueue_q5k_heads(stream, &w, &xd, (ROWS_PER_HEAD, STRIDE), &mut y)
            .expect("heads");
        let got = bits(&y, stream);
        for g in 0..GROUPS {
            let rows = ROWS_PER_HEAD * cols;
            let wg = DeviceTensor::upload(
                stream,
                &words[g * rows..(g + 1) * rows],
                ROWS_PER_HEAD,
                cols,
            )
            .expect("group rows");
            let xg = DeviceBuffer::from_host(stream, &x[g * STRIDE..g * STRIDE + 256 * N_SB])
                .expect("window");
            let mut yg = DeviceBuffer::zeroed(stream, ROWS_PER_HEAD).expect("yg");
            dense
                .enqueue_q5k(stream, &wg, &xg, 1, &mut yg)
                .expect("gemv");
            assert_eq!(
                got[g * ROWS_PER_HEAD..(g + 1) * ROWS_PER_HEAD],
                bits(&yg, stream)[..],
                "group {g}"
            );
        }
    }

    /// Every token of a grouped launch is its one-token launch bit for bit, at
    /// a short first group, whole groups and a short last one, and both are the
    /// rows' dot in f64 within the f32 sums' own rounding.
    #[test]
    #[ignore = "needs a CUDA card"]
    fn hw_q5k_heads_groups_are_the_one_token_launches() {
        const GROUPS: usize = 3;
        const ROWS_PER_HEAD: usize = 12;
        const N_SB: usize = 2;
        const K: usize = 256 * N_SB;
        // Strides that are not the windows': a group or a token read at another
        // stride reads other values.
        const HEAD: usize = 600;
        const TOKEN: usize = GROUPS * HEAD + 40;
        let rows = GROUPS * ROWS_PER_HEAD;
        let gpu = Gpu::new().expect("card");
        let stream = gpu.stream();
        let dense = DenseKernels::load(gpu.context()).expect("dense");
        let words = q5k_words(rows, N_SB, 7);
        let w = DeviceTensor::upload(stream, &words, rows, N_SB * Q5K_WORDS).expect("w");
        let bytes: Vec<u8> = words.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut host = vec![0.0f32; rows * K];
        for (src, dst) in bytes.chunks(N_SB * Q5K_BYTES).zip(host.chunks_mut(K)) {
            gguf::quant::dequant_row(gguf::GgmlType::Q5_K, src, dst).expect("Q5_K row");
        }
        for (lead, tokens) in [(1, 1), (3, 3), (8, 8), (3, 21), (8, 13), (1, 17)] {
            let x = f32s((tokens - 1) * TOKEN + (GROUPS - 1) * HEAD + K, 8);
            let xd = DeviceBuffer::from_host(stream, &x).expect("x");
            let mut y = DeviceBuffer::zeroed(stream, tokens * rows).expect("y");
            dense
                .enqueue_q5k_heads_groups(
                    stream,
                    Q5kHeadsGroupsArgs {
                        w: &w,
                        x: &xd,
                        rows_per_head: ROWS_PER_HEAD,
                        x_head_stride: HEAD,
                        x_col_stride: TOKEN,
                        tokens: ColGroups::new(0, lead, tokens).expect("groups"),
                        y: &mut y,
                    },
                )
                .expect("groups launch");
            let got = bits(&y, stream);
            for t in 0..tokens {
                let xt = &x[t * TOKEN..][..(GROUPS - 1) * HEAD + K];
                let xt_d = DeviceBuffer::from_host(stream, xt).expect("token");
                let mut one = DeviceBuffer::zeroed(stream, rows).expect("one");
                dense
                    .enqueue_q5k_heads(stream, &w, &xt_d, (ROWS_PER_HEAD, HEAD), &mut one)
                    .expect("one token");
                let want = bits(&one, stream);
                assert_eq!(
                    got[t * rows..][..rows],
                    want[..],
                    "lead {lead} of {tokens}, token {t}: not its one-token launch"
                );
                for (r, &b) in want.iter().enumerate() {
                    let window = &xt[(r / ROWS_PER_HEAD) * HEAD..][..K];
                    let (dot, size) = host[r * K..][..K].iter().zip(window).fold(
                        (0.0f64, 0.0f64),
                        |(dot, size), (&q, &v)| {
                            let p = f64::from(q) * f64::from(v);
                            (dot + p, size + p.abs())
                        },
                    );
                    // A lane folds K/32 products and the tree five sums.
                    let bound = (K / 32 + 5) as f64 * f64::from(f32::EPSILON) * size;
                    let off = (f64::from(f32::from_bits(b)) - dot).abs();
                    assert!(
                        off <= bound,
                        "lead {lead} of {tokens}, token {t}, row {r}: {off:.3e} off the f64 dot, \
                         at most {bound:.3e}"
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "needs a CUDA card"]
    fn hw_bf16_dense_is_the_f32_gemv_of_the_widened_rows() {
        const ROWS: usize = 24;
        const K: usize = 96;
        // Tokens a call carries: the arm passes the column count through.
        const M: usize = 3;
        let gpu = Gpu::new().expect("card");
        let stream = gpu.stream();
        let dense = DenseKernels::load(gpu.context()).expect("dense");
        let vals = f32s(ROWS * K, 3);
        // BF16 words, two values a word, low half first; the widened rows are
        // the BF16 values exactly.
        let half = |v: f32| (v.to_bits() >> 16) as u16;
        let words: Vec<u32> = vals
            .chunks(2)
            .map(|p| u32::from(half(p[0])) | (u32::from(half(p[1])) << 16))
            .collect();
        let widened: Vec<f32> = vals
            .iter()
            .map(|&v| f32::from_bits(u32::from(half(v)) << 16))
            .collect();
        let wb = DeviceTensor::upload(stream, &words, ROWS, K / 2).expect("bf16");
        let wf = DeviceTensor::upload(stream, &widened, ROWS, K).expect("f32");
        let xd = DeviceBuffer::from_host(stream, &f32s(M * K, 4)).expect("x");
        let mut y = DeviceBuffer::zeroed(stream, M * ROWS).expect("y");
        dense
            .enqueue_m(&gpu, Dense::Bf16(&wb), &xd, None, M, &mut y)
            .expect("bf16 dense");
        let mut want = DeviceBuffer::zeroed(stream, M * ROWS).expect("want");
        gpu.q8f32()
            .enqueue_f32_gemv(stream, &wf, &xd, M, &mut want)
            .expect("f32 gemv");
        assert_eq!(bits(&y, stream), bits(&want, stream));
    }

    /// An MXFP8 projection of 576 values a row (a four-rank part of the
    /// shared down of 2,304: four whole scale words and half of a fifth) runs
    /// the E4M3 gemv: at three tokens, `y[r·m + c]` is bit for bit the q8f32
    /// byte-order rule over the file decode of row `r` and column `c`. As a
    /// grouped wo_a of three groups of eight rows (`enqueue_mxfp8_gemv_heads`,
    /// attn's MXFP8 arm), row `r` is that rule on window `r / 8` of the input.
    /// Mutant: the window offset dropped reads window 0 for every group.
    #[test]
    #[ignore = "needs a CUDA card"]
    fn hw_mxfp8_dense_is_the_byte_rule_at_a_k_tail() {
        use bloomery_gpu::q8f32::{E4m3Scales, e4m3_planes};
        use gguf::quant::{GgmlType, dequant_row};
        use runtime::hc_gated::card::q8_dot;
        const ROWS: usize = 24;
        const K: usize = 576;
        const M: usize = 3;
        let gpu = Gpu::new().expect("card");
        let stream = gpu.stream();
        let dense = DenseKernels::load(gpu.context()).expect("dense");
        // Scale bytes on 112..=136 and value bytes off E4M3's NaN (0x7F, 0xFF).
        let bytes: Vec<u8> = f32s(ROWS * K / 32 * 33, 5)
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let b = ((v + 1.0) * 127.5) as u8;
                if i % 33 == 0 {
                    112 + b % 25
                } else if b & 0x7F == 0x7F {
                    b & 0xFE
                } else {
                    b
                }
            })
            .collect();
        let (qs, e) = e4m3_planes(E4m3Scales::Mxfp8, &bytes, ROWS, K).expect("planes");
        let qs = DeviceTensor::upload(stream, &qs, ROWS, K / 4).expect("qs");
        let e = DeviceTensor::upload(stream, &e, ROWS, K.div_ceil(128)).expect("e");
        let w = E4m3Weight {
            qs: &qs,
            e: &e,
            scales: E4m3Scales::Mxfp8,
        };
        let x = f32s(M * K, 6);
        let xd = DeviceBuffer::from_host(stream, &x).expect("x");
        let mut y = DeviceBuffer::zeroed(stream, M * ROWS).expect("y");
        dense
            .enqueue_m(&gpu, Dense::Mxfp8(w), &xd, None, M, &mut y)
            .expect("mxfp8 dense");
        let got = bits(&y, stream);
        let row_bytes = K / 32 * 33;
        for r in 0..ROWS {
            let mut wr = vec![0f32; K];
            dequant_row(
                GgmlType::MXFP8,
                &bytes[r * row_bytes..][..row_bytes],
                &mut wr,
            )
            .expect("the file decode");
            for c in 0..M {
                let want = q8_dot(&wr, &x[c * K..][..K]).to_bits();
                assert_eq!(got[r * M + c], want, "row {r} column {c}");
            }
        }
        let mut heads = DeviceBuffer::zeroed(stream, ROWS).expect("heads");
        gpu.q8f32()
            .enqueue_mxfp8_gemv_heads(stream, w, &xd, (ROWS / M, K), &mut heads)
            .expect("mxfp8 heads");
        let heads = bits(&heads, stream);
        for (r, &h) in heads.iter().enumerate() {
            let mut wr = vec![0f32; K];
            dequant_row(
                GgmlType::MXFP8,
                &bytes[r * row_bytes..][..row_bytes],
                &mut wr,
            )
            .expect("the file decode");
            let g = r / (ROWS / M);
            assert_eq!(
                h,
                q8_dot(&wr, &x[g * K..][..K]).to_bits(),
                "row {r} group {g}"
            );
        }
    }

    /// The Q6_K block that decodes to Q3_K block `b`'s values: the same f16
    /// `d`, each sub-block scale `sc - 32` as a signed byte, each value's code
    /// `q + 28 + 4·h` (Q3_K's `q - 4·!h` plus 32), at Q6_K's lane of value
    /// `128·n + 32·j + l` (ggml's two layouts).
    fn q3k_to_q6k(b: &[u8]) -> [u8; 210] {
        let mut o = [0u8; 210];
        for n in 0..2 {
            for l in 0..32 {
                let (q, h) = (b[32 + 32 * n + l], (b[l] >> (4 * n)) & 15);
                let code = |j: usize| ((q >> (2 * j)) & 3) + 28 + 4 * ((h >> j) & 1);
                o[64 * n + l] = (code(0) & 15) | ((code(2) & 15) << 4);
                o[64 * n + 32 + l] = (code(1) & 15) | ((code(3) & 15) << 4);
                o[128 + 32 * n + l] = (0..4).fold(0, |a, j| a | (((code(j) >> 4) & 3) << (2 * j)));
            }
        }
        let s12 = &b[96..108];
        for j in 0..16 {
            let low = if j < 8 { s12[j] & 15 } else { s12[j - 8] >> 4 };
            let high = (s12[8 + (j & 3)] >> (2 * (j >> 2))) & 3;
            o[192 + j] = (low | (high << 4)).wrapping_sub(32);
        }
        o[208..].copy_from_slice(&b[108..110]);
        o
    }

    /// A Q6_K projection is the Q3_K one on the same values: the engram kv a
    /// llama.cpp file stores as Q6_K, exactly transcoded from Q3_K rows of 24
    /// super-blocks, gives at one token and at five (`y[r·m + c]`) the Q3_K
    /// projection's outputs to the f32 rounding of their partial sums, both
    /// against one q8_1 activation. Mutant: the Q6_K dense arm reading the
    /// q8_1 form another K-quant's gemv reads.
    #[test]
    #[ignore = "needs a CUDA card"]
    fn hw_q6k_dense_is_the_q3k_dense_of_its_transcode() {
        const ROWS: usize = 40;
        const N_SB: usize = 24;
        const K: usize = 256 * N_SB;
        let gpu = Gpu::new().expect("card");
        let stream = gpu.stream();
        let dense = DenseKernels::load(gpu.context()).expect("dense");
        let d_bits = [0x2c00u16, 0x3000, 0x2800, 0x3400];
        let noise = f32s(ROWS * N_SB * 108, 7);
        let mut q3 = Vec::with_capacity(ROWS * N_SB * 110);
        let mut q6 = Vec::with_capacity(ROWS * N_SB * 210);
        for (b, block) in noise.chunks(108).enumerate() {
            let mut blk: Vec<u8> = block.iter().map(|v| ((v + 1.0) * 127.5) as u8).collect();
            blk.extend(d_bits[b % 4].to_le_bytes());
            q6.extend(q3k_to_q6k(&blk));
            q3.extend(blk);
        }
        let words = |b: &[u8]| -> Vec<u32> {
            b.chunks(4)
                .map(|c| u32::from_le_bytes(c.try_into().expect("whole words")))
                .collect()
        };
        let w3 = DeviceTensor::upload(stream, &words(&q3), ROWS, N_SB * 110 / 4).expect("q3k");
        let w6 = DeviceTensor::upload(stream, &words(&q6), ROWS, N_SB * 210 / 4).expect("q6k");
        for m in [1, 5] {
            let xd = DeviceBuffer::from_host(stream, &f32s(m * K, 8)).expect("x");
            let mut act = Q8Act::with_k(stream, m, K).expect("act");
            gpu.enqueue_quantize_q8_1(&xd, &mut act).expect("q8_1");
            let mut y3 = DeviceBuffer::zeroed(stream, ROWS * m).expect("y3");
            let mut y6 = DeviceBuffer::zeroed(stream, ROWS * m).expect("y6");
            dense
                .enqueue_m(&gpu, Dense::Q3K(&w3), &xd, Some(&act), m, &mut y3)
                .expect("q3k dense");
            dense
                .enqueue_m(&gpu, Dense::Q6K(&w6), &xd, Some(&act), m, &mut y6)
                .expect("q6k dense");
            let (a, b) = (
                y3.to_host_vec(stream).expect("y3"),
                y6.to_host_vec(stream).expect("y6"),
            );
            let scale = a.iter().fold(0f32, |s, v| s.max(v.abs()));
            for (i, (x, y)) in a.iter().zip(&b).enumerate() {
                assert!(
                    (x - y).abs() <= 1e-5 * scale,
                    "m {m} row {} column {}: Q3_K {x}, Q6_K {y} (largest |y| {scale})",
                    i / m,
                    i % m
                );
            }
        }
    }
}
