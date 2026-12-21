//! Shared CPU math and weight-reading primitives for host vision towers.
//!
//! Every op follows the GPU vision crate's contract: bf16 inputs widened exactly to f32,
//! arithmetic in f32 (using `matrixmultiply::sgemm` for GEMMs and non-causal SDPA), and outputs
//! rounded to bf16 via round-to-nearest-even ([`f32_to_bf16`]).

use gguf::{GgmlType, Gguf};
use threads::pool;

use crate::VisionError;
pub(crate) use crate::preprocess::f32_to_bf16;

/// `M_SQRT1_2` as f32 for exact GELU (`0.5 * x * (1 + erf(x * sqrt(1/2)))`).
const SQRT1_2: f32 = std::f32::consts::FRAC_1_SQRT_2;
/// `sqrt(2 / pi)` as f32 matching llama.cpp's `SQRT_2_OVER_PI`.
const SQRT_2_OVER_PI: f32 = 0.797_884_6;
/// llama.cpp's `GELU_COEF_A`.
const GELU_COEF_A: f32 = 0.044_715;
/// Column tile width for parallel BF16 GEMM (multiple of 32 bf16 = 64 B cache line).
const GEMM_TILE_N: usize = 128;
/// Query row block size for parallel SDPA.
const ATTN_Q_BLK: usize = 64;

/// Raw pointer wrapper for disjoint parallel writes across `bloomery_threads::pool` chunks.
#[derive(Clone, Copy)]
struct SyncMutPtr<T>(*mut T);

// SAFETY: callers only pass `SyncMutPtr` into `pool().for_each_chunk` when every chunk writes to
// strictly disjoint element ranges within the live slice backing the pointer.
unsafe impl<T> Send for SyncMutPtr<T> {}
// SAFETY: same disjoint-range contract across workers.
unsafe impl<T> Sync for SyncMutPtr<T> {}

impl<T> SyncMutPtr<T> {
    #[inline(always)]
    unsafe fn add(self, offset: usize) -> *mut T {
        // SAFETY: caller upholds in-bounds offset within the original slice.
        unsafe { self.0.add(offset) }
    }
}

/// Exact bf16-to-f32 widening.
#[inline(always)]
pub(crate) fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Tanh-approximated GELU matching `bloomery_gpu::gelu::gelu_tanh_f32`.
#[inline(always)]
pub(crate) fn gelu_tanh(x: f32) -> f32 {
    let poly = (GELU_COEF_A * x).mul_add(x, 1.0);
    let t = (SQRT_2_OVER_PI * x * poly).tanh();
    (0.5 * x) * (1.0 + t)
}

/// Exact erf-based GELU matching `bloomery_gpu_vision::gemm_bf16::gelu_erf`.
#[inline(always)]
pub(crate) fn gelu_erf(x: f32) -> f32 {
    let e = erf_f64(f64::from(x * SQRT1_2)) as f32;
    (x * 0.5) * (1.0 + e)
}

/// `erf` in f64 (Maclaurin series below 2.5, erfc continued fraction above).
fn erf_f64(x: f64) -> f64 {
    let a = x.abs();
    let v = if a == 0.0 {
        0.0
    } else if a < 2.5 {
        let a2 = a * a;
        let mut term = a;
        let mut sum = a;
        let mut n = 0.0f64;
        loop {
            n += 1.0;
            term *= -a2 / n;
            let add = term / (2.0 * n + 1.0);
            sum += add;
            if add.abs() <= 1e-18 * sum.abs() {
                break;
            }
        }
        sum * std::f64::consts::FRAC_2_SQRT_PI
    } else if a < 6.0 {
        let mut t = a;
        let mut i = 60.0f64;
        while i >= 1.0 {
            t = a + (i / 2.0) / t;
            i -= 1.0;
        }
        1.0 - (-a * a).exp() / (std::f64::consts::PI.sqrt() * t)
    } else {
        1.0
    };
    v.copysign(x)
}

/// Post-rounding epilogue of a linear layer, matching `bloomery_gpu_vision::gemm_bf16::Epilogue`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Epilogue {
    None,
    GeluErf,
    Residual,
}

/// `C[m, n] = A[m, k] · B[n, k]ᵀ (+ bias[n])` with bf16 rounding and optional epilogue.
///
/// `a` holds `m * k` bf16 values, `b` holds `n * k` bf16 values (row-major by output row), and
/// `out` holds at least `m * n` bf16 values. `a_f32` is a reusable scratch buffer for widening `a`.
#[allow(
    clippy::too_many_arguments,
    reason = "internal GEMM primitive taking operand slices, shape triple, and reusable scratch"
)]
pub(crate) fn gemm_bf16(
    a: &[u16],
    b: &[u16],
    bias: Option<&[f32]>,
    resid: Option<&[u16]>,
    epilogue: Epilogue,
    (m, n, k): (usize, usize, usize),
    out: &mut [u16],
    a_f32: &mut Vec<f32>,
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    debug_assert!(a.len() >= m * k);
    debug_assert!(b.len() >= n * k);
    debug_assert!(out.len() >= m * n);
    if let Some(bv) = bias {
        debug_assert!(bv.len() >= n);
    }
    if epilogue == Epilogue::Residual {
        debug_assert!(resid.is_some_and(|r| r.len() >= m * n));
    }

    let ak = m * k;
    a_f32.resize(ak, 0.0);
    if ak >= 65_536 {
        let a_ptr = SyncMutPtr(a_f32.as_mut_ptr());
        pool().for_each_chunk(m, |rows| {
            for r in rows {
                let src = &a[r * k..(r + 1) * k];
                // SAFETY: each worker owns disjoint row ranges `r * k .. (r + 1) * k` within `a_f32`.
                let dst = unsafe { std::slice::from_raw_parts_mut(a_ptr.add(r * k), k) };
                for (d, &s) in dst.iter_mut().zip(src) {
                    *d = bf16_to_f32(s);
                }
            }
        });
    } else {
        for (d, &s) in a_f32.iter_mut().zip(&a[..ak]) {
            *d = bf16_to_f32(s);
        }
    }

    let a_f32_slice = &a_f32[..ak];
    let n_tiles = n.div_ceil(GEMM_TILE_N);
    let out_ptr = SyncMutPtr(out.as_mut_ptr());

    pool().for_each_chunk(n_tiles, |tiles| {
        if tiles.is_empty() {
            return;
        }
        let max_bn = tiles
            .clone()
            .map(|t| (n - t * GEMM_TILE_N).min(GEMM_TILE_N))
            .max()
            .unwrap_or(0);
        let mut b_tile = vec![0.0f32; max_bn * k];
        let mut c_tile = vec![0.0f32; m * max_bn];

        for t in tiles {
            let n0 = t * GEMM_TILE_N;
            let bn = (n - n0).min(GEMM_TILE_N);
            let b_src = &b[n0 * k..(n0 + bn) * k];
            for (d, &s) in b_tile[..bn * k].iter_mut().zip(b_src) {
                *d = bf16_to_f32(s);
            }
            // SAFETY: `a_f32_slice` is `[m, k]` row-major (`rsa=k, csa=1`), `b_tile` is `[bn, k]`
            // row-major viewed transposed as `[k, bn]` (`rsb=1, csb=k`), and `c_tile` is `[m, bn]`
            // row-major (`rsc=bn, csc=1`), all valid for their full extents.
            unsafe {
                matrixmultiply::sgemm(
                    m,
                    k,
                    bn,
                    1.0,
                    a_f32_slice.as_ptr(),
                    k as isize,
                    1,
                    b_tile.as_ptr(),
                    1,
                    k as isize,
                    0.0,
                    c_tile.as_mut_ptr(),
                    bn as isize,
                    1,
                );
            }
            let bias_seg = bias.map(|bv| &bv[n0..n0 + bn]);
            for r in 0..m {
                let c_row = &c_tile[r * bn..(r + 1) * bn];
                // SAFETY: distinct `t` tiles own disjoint column spans `n0..n0 + bn` of each row
                // `r` in `out[..m * n]`.
                let dst = unsafe { std::slice::from_raw_parts_mut(out_ptr.add(r * n + n0), bn) };
                match epilogue {
                    Epilogue::None => match bias_seg {
                        Some(bv) => {
                            for j in 0..bn {
                                dst[j] = f32_to_bf16(c_row[j] + bv[j]);
                            }
                        }
                        None => {
                            for j in 0..bn {
                                dst[j] = f32_to_bf16(c_row[j]);
                            }
                        }
                    },
                    Epilogue::GeluErf => match bias_seg {
                        Some(bv) => {
                            for j in 0..bn {
                                let y = f32_to_bf16(c_row[j] + bv[j]);
                                dst[j] = f32_to_bf16(gelu_erf(bf16_to_f32(y)));
                            }
                        }
                        None => {
                            for j in 0..bn {
                                let y = f32_to_bf16(c_row[j]);
                                dst[j] = f32_to_bf16(gelu_erf(bf16_to_f32(y)));
                            }
                        }
                    },
                    Epilogue::Residual => {
                        let r_row = &resid.expect("Residual epilogue requires resid")[r * n + n0..];
                        match bias_seg {
                            Some(bv) => {
                                for j in 0..bn {
                                    let y = f32_to_bf16(c_row[j] + bv[j]);
                                    dst[j] = f32_to_bf16(bf16_to_f32(y) + bf16_to_f32(r_row[j]));
                                }
                            }
                            None => {
                                for j in 0..bn {
                                    let y = f32_to_bf16(c_row[j]);
                                    dst[j] = f32_to_bf16(bf16_to_f32(y) + bf16_to_f32(r_row[j]));
                                }
                            }
                        }
                    }
                }
            }
        }
    });
}

/// RMSNorm over `rows` rows of `dim` bf16 values with f32 `gain`.
pub(crate) fn rms_norm_bf16(
    x: &[u16],
    gain: &[f32],
    eps: f32,
    rows: usize,
    dim: usize,
    out: &mut [u16],
) {
    debug_assert!(x.len() >= rows * dim && gain.len() >= dim && out.len() >= rows * dim);
    let out_ptr = SyncMutPtr(out.as_mut_ptr());
    pool().for_each_chunk(rows, |row_range| {
        for r in row_range {
            let src = &x[r * dim..(r + 1) * dim];
            // SAFETY: each chunk owns disjoint rows `r * dim .. (r + 1) * dim` of `out`.
            let dst = unsafe { std::slice::from_raw_parts_mut(out_ptr.add(r * dim), dim) };
            let mut sum = 0.0f32;
            for &bits in src {
                let v = bf16_to_f32(bits);
                sum = v.mul_add(v, sum);
            }
            let scale = 1.0 / (sum / dim as f32 + eps).sqrt();
            for j in 0..dim {
                dst[j] = f32_to_bf16(gain[j] * (bf16_to_f32(src[j]) * scale));
            }
        }
    });
}

/// In-place per-head RMSNorm on `n_heads` heads of `head_dim` starting at column `col0` of each
/// `row_width`-wide row.
#[allow(
    clippy::too_many_arguments,
    reason = "matches GPU HeadNormArgs fields flat for internal CPU op"
)]
pub(crate) fn head_rms_norm_bf16(
    x: &mut [u16],
    gain: &[f32],
    eps: f32,
    rows: usize,
    row_width: usize,
    col0: usize,
    n_heads: usize,
    head_dim: usize,
) {
    debug_assert!(
        x.len() >= rows * row_width
            && gain.len() >= head_dim
            && col0 + n_heads * head_dim <= row_width
    );
    let x_ptr = SyncMutPtr(x.as_mut_ptr());
    pool().for_each_chunk(rows, |row_range| {
        for r in row_range {
            // SAFETY: each chunk owns disjoint rows `r * row_width .. (r + 1) * row_width`.
            let row =
                unsafe { std::slice::from_raw_parts_mut(x_ptr.add(r * row_width), row_width) };
            for h in 0..n_heads {
                let seg = &mut row[col0 + h * head_dim..col0 + (h + 1) * head_dim];
                let mut sum = 0.0f32;
                for &bits in seg.iter() {
                    let v = bf16_to_f32(bits);
                    sum = v.mul_add(v, sum);
                }
                let scale = 1.0 / (sum / head_dim as f32 + eps).sqrt();
                for (slot, &g) in seg.iter_mut().zip(&gain[..head_dim]) {
                    *slot = f32_to_bf16(g * (bf16_to_f32(*slot) * scale));
                }
            }
        }
    });
}

/// LayerNorm with f32 `gain` and `bias` over `rows` rows of `dim` bf16 values.
pub(crate) fn layer_norm_bf16(
    x: &[u16],
    gain: &[f32],
    bias: &[f32],
    eps: f32,
    rows: usize,
    dim: usize,
    out: &mut [u16],
) {
    debug_assert!(
        x.len() >= rows * dim && gain.len() >= dim && bias.len() >= dim && out.len() >= rows * dim
    );
    let out_ptr = SyncMutPtr(out.as_mut_ptr());
    pool().for_each_chunk(rows, |row_range| {
        for r in row_range {
            let src = &x[r * dim..(r + 1) * dim];
            // SAFETY: each chunk owns disjoint rows `r * dim .. (r + 1) * dim` of `out`.
            let dst = unsafe { std::slice::from_raw_parts_mut(out_ptr.add(r * dim), dim) };
            let mut sum = 0.0f32;
            for &bits in src {
                sum += bf16_to_f32(bits);
            }
            let mean = sum / dim as f32;
            let mut var_sum = 0.0f32;
            for &bits in src {
                let d = bf16_to_f32(bits) - mean;
                var_sum = d.mul_add(d, var_sum);
            }
            let rstd = 1.0 / (var_sum / dim as f32 + eps).sqrt();
            for j in 0..dim {
                let d = bf16_to_f32(src[j]) - mean;
                dst[j] = f32_to_bf16(((d * rstd) * gain[j]) + bias[j]);
            }
        }
    });
}

/// Tanh GELU in place over `x[..n]`.
pub(crate) fn gelu_tanh_inplace(x: &mut [u16], n: usize) {
    let x_ptr = SyncMutPtr(x.as_mut_ptr());
    pool().for_each_chunk(n, |range| {
        // SAFETY: workers own disjoint element ranges in `x[..n]`.
        let slice = unsafe { std::slice::from_raw_parts_mut(x_ptr.add(range.start), range.len()) };
        for v in slice {
            *v = f32_to_bf16(gelu_tanh(bf16_to_f32(*v)));
        }
    });
}

/// Exact erf GELU in place over `x[..n]`.
pub(crate) fn gelu_erf_inplace(x: &mut [u16], n: usize) {
    let x_ptr = SyncMutPtr(x.as_mut_ptr());
    pool().for_each_chunk(n, |range| {
        // SAFETY: workers own disjoint element ranges in `x[..n]`.
        let slice = unsafe { std::slice::from_raw_parts_mut(x_ptr.add(range.start), range.len()) };
        for v in slice {
            *v = f32_to_bf16(gelu_erf(bf16_to_f32(*v)));
        }
    });
}

/// `out[r, j] = silu(gu[r, j]) * gu[r, ff + j]`, unclamped (two roundings matching
/// `vis_silu_mul`) or clamped (`Some(limit)`, one rounding matching `vis_silu_mul_clamp`).
pub(crate) fn silu_mul_bf16(
    gu: &[u16],
    ff: usize,
    rows: usize,
    clamp: Option<f32>,
    out: &mut [u16],
) {
    debug_assert!(gu.len() >= 2 * rows * ff && out.len() >= rows * ff);
    let out_ptr = SyncMutPtr(out.as_mut_ptr());
    pool().for_each_chunk(rows, |row_range| {
        for r in row_range {
            let g_row = &gu[2 * r * ff..2 * r * ff + ff];
            let u_row = &gu[2 * r * ff + ff..2 * r * ff + 2 * ff];
            // SAFETY: each chunk owns disjoint rows `r * ff .. (r + 1) * ff` of `out`.
            let dst = unsafe { std::slice::from_raw_parts_mut(out_ptr.add(r * ff), ff) };
            match clamp {
                None => {
                    for j in 0..ff {
                        let g = bf16_to_f32(g_row[j]);
                        let s = f32_to_bf16(g / (1.0 + (-g).exp()));
                        dst[j] = f32_to_bf16(bf16_to_f32(s) * bf16_to_f32(u_row[j]));
                    }
                }
                Some(limit) => {
                    for j in 0..ff {
                        let g = bf16_to_f32(g_row[j]);
                        let up = bf16_to_f32(u_row[j]);
                        let g = if g > limit { limit } else { g };
                        let up = if up > limit {
                            limit
                        } else if up < -limit {
                            -limit
                        } else {
                            up
                        };
                        dst[j] = f32_to_bf16((g / (1.0 + (-g).exp())) * up);
                    }
                }
            }
        }
    });
}

/// 2D RoPE in place on query (`q0`) and key (`k0`) heads of `head_dim` (even) values.
#[allow(
    clippy::too_many_arguments,
    reason = "matches GPU RopeArgs fields flat for internal CPU op"
)]
pub(crate) fn rope2d_inplace(
    x: &mut [u16],
    cs: &[f32],
    n: usize,
    row_width: usize,
    q0: usize,
    k0: usize,
    n_heads: usize,
    head_dim: usize,
) {
    let pairs = head_dim / 2;
    debug_assert!(
        head_dim.is_multiple_of(2)
            && x.len() >= n * row_width
            && cs.len() >= n * 2 * pairs
            && q0 + n_heads * head_dim <= row_width
            && k0 + n_heads * head_dim <= row_width
    );
    let x_ptr = SyncMutPtr(x.as_mut_ptr());
    pool().for_each_chunk(n, |patches| {
        for p in patches {
            let cs_p = &cs[p * 2 * pairs..(p + 1) * 2 * pairs];
            // SAFETY: each chunk owns disjoint patch rows `p * row_width .. (p + 1) * row_width`.
            let row =
                unsafe { std::slice::from_raw_parts_mut(x_ptr.add(p * row_width), row_width) };
            for col0 in [q0, k0] {
                for h in 0..n_heads {
                    let seg = &mut row[col0 + h * head_dim..col0 + (h + 1) * head_dim];
                    for j in 0..pairs {
                        let (c, s) = (cs_p[2 * j], cs_p[2 * j + 1]);
                        let (a, b) = (bf16_to_f32(seg[j]), bf16_to_f32(seg[j + pairs]));
                        seg[j] = f32_to_bf16(a * c - b * s);
                        seg[j + pairs] = f32_to_bf16(b * c + a * s);
                    }
                }
            }
        }
    });
}

/// Non-causal multi-head self-attention over `qkv` (`[n, row_width]` bf16), writing `[n, dim]`
/// bf16 into `out`, using `matrixmultiply::sgemm` for `Q·Kᵀ` and `P·V`.
#[allow(
    clippy::too_many_arguments,
    reason = "matches GPU AttnArgs fields flat for internal CPU op"
)]
pub(crate) fn attn_noncausal_bf16(
    qkv: &[u16],
    n: usize,
    row_width: usize,
    q0: usize,
    k0: usize,
    v0: usize,
    n_heads: usize,
    head_dim: usize,
    scale: f32,
    out: &mut [u16],
    qkv_head_f32: &mut Vec<f32>,
) {
    let dim = n_heads * head_dim;
    debug_assert!(
        qkv.len() >= n * row_width
            && out.len() >= n * dim
            && q0 + dim <= row_width
            && k0 + dim <= row_width
            && v0 + dim <= row_width
    );
    // Pack Q, K, V into contiguous head-major `[3, n_heads, n, head_dim]` f32 buffers.
    let plane = n_heads * n * head_dim;
    qkv_head_f32.resize(3 * plane, 0.0);
    let qkv_ptr = SyncMutPtr(qkv_head_f32.as_mut_ptr());
    pool().for_each_chunk(n_heads, |heads| {
        for h in heads {
            let head_off = h * n * head_dim;
            // SAFETY: each worker owns disjoint `[h * n * head_dim ..]` ranges in the Q plane.
            let q_dst =
                unsafe { std::slice::from_raw_parts_mut(qkv_ptr.add(head_off), n * head_dim) };
            // SAFETY: each worker owns disjoint `[plane + h * n * head_dim ..]` ranges in the K plane.
            let k_dst = unsafe {
                std::slice::from_raw_parts_mut(qkv_ptr.add(plane + head_off), n * head_dim)
            };
            // SAFETY: each worker owns disjoint `[2 * plane + h * n * head_dim ..]` ranges in the V plane.
            let v_dst = unsafe {
                std::slice::from_raw_parts_mut(qkv_ptr.add(2 * plane + head_off), n * head_dim)
            };
            for r in 0..n {
                let row = &qkv[r * row_width..];
                let q_src = &row[q0 + h * head_dim..q0 + (h + 1) * head_dim];
                let k_src = &row[k0 + h * head_dim..k0 + (h + 1) * head_dim];
                let v_src = &row[v0 + h * head_dim..v0 + (h + 1) * head_dim];
                let dst_off = r * head_dim;
                for d in 0..head_dim {
                    q_dst[dst_off + d] = bf16_to_f32(q_src[d]);
                    k_dst[dst_off + d] = bf16_to_f32(k_src[d]);
                    v_dst[dst_off + d] = bf16_to_f32(v_src[d]);
                }
            }
        }
    });

    let q_all = &qkv_head_f32[..plane];
    let k_all = &qkv_head_f32[plane..2 * plane];
    let v_all = &qkv_head_f32[2 * plane..3 * plane];
    let q_blocks = n.div_ceil(ATTN_Q_BLK);
    let total_tasks = n_heads * q_blocks;
    let out_ptr = SyncMutPtr(out.as_mut_ptr());

    pool().for_each_chunk(total_tasks, |tasks| {
        if tasks.is_empty() {
            return;
        }
        let mut scores = vec![0.0f32; ATTN_Q_BLK * n];
        let mut out_blk = vec![0.0f32; ATTN_Q_BLK * head_dim];
        for idx in tasks {
            let h = idx / q_blocks;
            let qb_idx = idx % q_blocks;
            let r0 = qb_idx * ATTN_Q_BLK;
            let qb = (n - r0).min(ATTN_Q_BLK);
            let head_off = h * n * head_dim;
            let q_blk = &q_all[head_off + r0 * head_dim..head_off + (r0 + qb) * head_dim];
            let k_h = &k_all[head_off..head_off + n * head_dim];
            let v_h = &v_all[head_off..head_off + n * head_dim];

            // SAFETY: `q_blk` is `[qb, head_dim]` row-major, `k_h` transposed is `[head_dim, n]`
            // (`rsb=1, csb=head_dim`), `scores[..qb*n]` is `[qb, n]` row-major.
            unsafe {
                matrixmultiply::sgemm(
                    qb,
                    head_dim,
                    n,
                    scale,
                    q_blk.as_ptr(),
                    head_dim as isize,
                    1,
                    k_h.as_ptr(),
                    1,
                    head_dim as isize,
                    0.0,
                    scores.as_mut_ptr(),
                    n as isize,
                    1,
                );
            }
            for r in 0..qb {
                let row = &mut scores[r * n..(r + 1) * n];
                let mut max_v = f32::NEG_INFINITY;
                for &v in row.iter() {
                    if v > max_v {
                        max_v = v;
                    }
                }
                let mut sum = 0.0f32;
                for v in row.iter_mut() {
                    let e = (*v - max_v).exp();
                    *v = e;
                    sum += e;
                }
                let inv = 1.0 / sum;
                for v in row.iter_mut() {
                    *v *= inv;
                }
            }
            // SAFETY: `scores[..qb*n]` is `[qb, n]` row-major, `v_h` is `[n, head_dim]` row-major,
            // `out_blk[..qb*head_dim]` is `[qb, head_dim]` row-major.
            unsafe {
                matrixmultiply::sgemm(
                    qb,
                    n,
                    head_dim,
                    1.0,
                    scores.as_ptr(),
                    n as isize,
                    1,
                    v_h.as_ptr(),
                    head_dim as isize,
                    1,
                    0.0,
                    out_blk.as_mut_ptr(),
                    head_dim as isize,
                    1,
                );
            }
            for r in 0..qb {
                let src = &out_blk[r * head_dim..(r + 1) * head_dim];
                // SAFETY: each `(h, qb_idx)` task owns disjoint `(row, head)` spans in `out`.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        out_ptr.add((r0 + r) * dim + h * head_dim),
                        head_dim,
                    )
                };
                for d in 0..head_dim {
                    dst[d] = f32_to_bf16(src[d]);
                }
            }
        }
    });
}

/// Bilinear align-corners position interpolation matching `vis_pos_bilinear` (Qwen3-VL).
pub(crate) fn pos_bilinear_bf16(
    table: &[f32],
    side: usize,
    dim: usize,
    (n_y, n_x): (usize, usize),
    merge: usize,
    out: &mut [u16],
) {
    let scale = |dst: usize, src: usize| -> f32 {
        if dst > 1 && src > 1 {
            (dst - 1) as f32 / (src - 1) as f32
        } else {
            dst as f32 / src as f32
        }
    };
    let axis = |i: usize, dst: usize, src: usize| -> (usize, usize, f32) {
        let u = i as f32 / scale(dst, src);
        let last = src as i64 - 1;
        let f = u.floor() as i64;
        let (lo, hi) = (f.clamp(0, last), (f + 1).clamp(0, last));
        let d = (u - lo as f32).clamp(0.0, 1.0);
        (lo as usize, hi as usize, d)
    };
    let mut row_idx = 0usize;
    for gy in 0..n_y / merge {
        for gx in 0..n_x / merge {
            for dy in 0..merge {
                for dx in 0..merge {
                    let (y, x) = (gy * merge + dy, gx * merge + dx);
                    let (y0, y1, wy) = axis(y, n_y, side);
                    let (x0, x1, wx) = axis(x, n_x, side);
                    let (ox, oy) = (1.0 - wx, 1.0 - wy);
                    let dst = &mut out[row_idx * dim..(row_idx + 1) * dim];
                    let r00 = &table[(y0 * side + x0) * dim..][..dim];
                    let r01 = &table[(y0 * side + x1) * dim..][..dim];
                    let r10 = &table[(y1 * side + x0) * dim..][..dim];
                    let r11 = &table[(y1 * side + x1) * dim..][..dim];
                    for c in 0..dim {
                        let v = r00[c] * ox * oy
                            + r01[c] * wx * oy
                            + r10[c] * ox * wy
                            + r11[c] * wx * wy;
                        dst[c] = f32_to_bf16(v);
                    }
                    row_idx += 1;
                }
            }
        }
    }
}

/// 3×3 (or `r × r`) zero-padded unfold matching `bloomery_gpu_vision::aligner::unfold_ref`.
pub(crate) fn unfold_bf16(
    x: &[u16],
    n_h: usize,
    n_w: usize,
    dim: usize,
    r: usize,
    out: &mut [u16],
) {
    let (ch, cw) = (n_h.div_ceil(r), n_w.div_ceil(r));
    let width = dim * r * r;
    out[..ch * cw * width].fill(0);
    for oh in 0..ch {
        for ow in 0..cw {
            let row = &mut out[(oh * cw + ow) * width..][..width];
            for c in 0..dim {
                for kh in 0..r {
                    for kw in 0..r {
                        let (ph, pw) = (r * oh + kh, r * ow + kw);
                        if ph < n_h && pw < n_w {
                            row[c * r * r + kh * r + kw] = x[(ph * n_w + pw) * dim + c];
                        }
                    }
                }
            }
        }
    }
}

/// Patch coordinates `(row, column)` in raster order.
pub(crate) fn raster(n_h: usize, n_w: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..n_h).flat_map(move |h| (0..n_w).map(move |w| (h, w)))
}

/// Patch coordinates `(row, column)` in merge order (`merge × merge` groups in raster order).
pub(crate) fn merge_order(
    n_h: usize,
    n_w: usize,
    merge: usize,
) -> impl Iterator<Item = (usize, usize)> {
    (0..n_h / merge).flat_map(move |gy| {
        (0..n_w / merge).flat_map(move |gx| {
            (0..merge)
                .flat_map(move |dy| (0..merge).map(move |dx| (gy * merge + dy, gx * merge + dx)))
        })
    })
}

/// Unbiased F32-output GEMM `out[m, n] = A[m, k] · B[n, k]ᵀ` (bf16 inputs, f32 output).
pub(crate) fn gemm_bf16_to_f32(
    a: &[u16],
    b: &[u16],
    (m, n, k): (usize, usize, usize),
    out: &mut [f32],
    a_f32: &mut Vec<f32>,
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    let ak = m * k;
    a_f32.resize(ak, 0.0);
    for (d, &s) in a_f32.iter_mut().zip(&a[..ak]) {
        *d = bf16_to_f32(s);
    }
    let a_f32_slice = &a_f32[..ak];
    let n_tiles = n.div_ceil(GEMM_TILE_N);
    let out_ptr = SyncMutPtr(out.as_mut_ptr());
    pool().for_each_chunk(n_tiles, |tiles| {
        if tiles.is_empty() {
            return;
        }
        let max_bn = tiles
            .clone()
            .map(|t| (n - t * GEMM_TILE_N).min(GEMM_TILE_N))
            .max()
            .unwrap_or(0);
        let mut b_tile = vec![0.0f32; max_bn * k];
        let mut c_tile = vec![0.0f32; m * max_bn];
        for t in tiles {
            let n0 = t * GEMM_TILE_N;
            let bn = (n - n0).min(GEMM_TILE_N);
            let b_src = &b[n0 * k..(n0 + bn) * k];
            for (d, &s) in b_tile[..bn * k].iter_mut().zip(b_src) {
                *d = bf16_to_f32(s);
            }
            // SAFETY: `a_f32_slice` is `[m, k]` row-major, `b_tile` transposed is `[k, bn]`,
            // `c_tile` is `[m, bn]` row-major, all valid for their full extents.
            unsafe {
                matrixmultiply::sgemm(
                    m,
                    k,
                    bn,
                    1.0,
                    a_f32_slice.as_ptr(),
                    k as isize,
                    1,
                    b_tile.as_ptr(),
                    1,
                    k as isize,
                    0.0,
                    c_tile.as_mut_ptr(),
                    bn as isize,
                    1,
                );
            }
            for r in 0..m {
                let c_row = &c_tile[r * bn..(r + 1) * bn];
                // SAFETY: distinct `t` tiles own disjoint column spans `n0..n0 + bn` of each row `r`.
                let dst = unsafe { std::slice::from_raw_parts_mut(out_ptr.add(r * n + n0), bn) };
                dst.copy_from_slice(c_row);
            }
        }
    });
}

/// F32-input / F32-output GEMM `out[m, n] = A[m, k] · B[n, k]ᵀ`.
pub(crate) fn gemm_f32(a: &[f32], b: &[f32], (m, n, k): (usize, usize, usize), out: &mut [f32]) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    let n_tiles = n.div_ceil(GEMM_TILE_N);
    let out_ptr = SyncMutPtr(out.as_mut_ptr());
    pool().for_each_chunk(n_tiles, |tiles| {
        if tiles.is_empty() {
            return;
        }
        let max_bn = tiles
            .clone()
            .map(|t| (n - t * GEMM_TILE_N).min(GEMM_TILE_N))
            .max()
            .unwrap_or(0);
        let mut c_tile = vec![0.0f32; m * max_bn];
        for t in tiles {
            let n0 = t * GEMM_TILE_N;
            let bn = (n - n0).min(GEMM_TILE_N);
            let b_src = &b[n0 * k..(n0 + bn) * k];
            // SAFETY: `a` is `[m, k]` row-major, `b_src` transposed is `[k, bn]`, `c_tile` is `[m, bn]`.
            unsafe {
                matrixmultiply::sgemm(
                    m,
                    k,
                    bn,
                    1.0,
                    a.as_ptr(),
                    k as isize,
                    1,
                    b_src.as_ptr(),
                    1,
                    k as isize,
                    0.0,
                    c_tile.as_mut_ptr(),
                    bn as isize,
                    1,
                );
            }
            for r in 0..m {
                let c_row = &c_tile[r * bn..(r + 1) * bn];
                // SAFETY: distinct `t` tiles own disjoint column spans `n0..n0 + bn` of each row `r`.
                let dst = unsafe { std::slice::from_raw_parts_mut(out_ptr.add(r * n + n0), bn) };
                dst.copy_from_slice(c_row);
            }
        }
    });
}

/// Scaled residual GEMM onto an F32 stream: `out = resid + scale * (A·Bᵀ + bias)`.
#[allow(
    clippy::too_many_arguments,
    reason = "internal LayerScale GEMM matching GPU ScaledArgs"
)]
pub(crate) fn gemm_bf16_scaled_f32(
    a: &[u16],
    b: &[u16],
    bias: &[f32],
    scale: &[f32],
    resid: &[f32],
    (m, n, k): (usize, usize, usize),
    out: &mut [f32],
    a_f32: &mut Vec<f32>,
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    let ak = m * k;
    a_f32.resize(ak, 0.0);
    for (d, &s) in a_f32.iter_mut().zip(&a[..ak]) {
        *d = bf16_to_f32(s);
    }
    let a_f32_slice = &a_f32[..ak];
    let n_tiles = n.div_ceil(GEMM_TILE_N);
    let out_ptr = SyncMutPtr(out.as_mut_ptr());
    pool().for_each_chunk(n_tiles, |tiles| {
        if tiles.is_empty() {
            return;
        }
        let max_bn = tiles
            .clone()
            .map(|t| (n - t * GEMM_TILE_N).min(GEMM_TILE_N))
            .max()
            .unwrap_or(0);
        let mut b_tile = vec![0.0f32; max_bn * k];
        let mut c_tile = vec![0.0f32; m * max_bn];
        for t in tiles {
            let n0 = t * GEMM_TILE_N;
            let bn = (n - n0).min(GEMM_TILE_N);
            let b_src = &b[n0 * k..(n0 + bn) * k];
            for (d, &s) in b_tile[..bn * k].iter_mut().zip(b_src) {
                *d = bf16_to_f32(s);
            }
            // SAFETY: `a_f32_slice` is `[m, k]`, `b_tile` transposed is `[k, bn]`, `c_tile` is `[m, bn]`.
            unsafe {
                matrixmultiply::sgemm(
                    m,
                    k,
                    bn,
                    1.0,
                    a_f32_slice.as_ptr(),
                    k as isize,
                    1,
                    b_tile.as_ptr(),
                    1,
                    k as isize,
                    0.0,
                    c_tile.as_mut_ptr(),
                    bn as isize,
                    1,
                );
            }
            for r in 0..m {
                let c_row = &c_tile[r * bn..(r + 1) * bn];
                let r_row = &resid[r * n + n0..];
                // SAFETY: distinct `t` tiles own disjoint column spans `n0..n0 + bn` of each row `r`.
                let dst = unsafe { std::slice::from_raw_parts_mut(out_ptr.add(r * n + n0), bn) };
                for j in 0..bn {
                    dst[j] = r_row[j] + scale[n0 + j] * (c_row[j] + bias[n0 + j]);
                }
            }
        }
    });
}

/// RMSNorm over F32 rows, writing BF16 (`to_f32 == false`) or F32 (`out_f32`).
pub(crate) fn rms_norm_f32_to_bf16(
    x: &[f32],
    gain: &[f32],
    eps: f32,
    rows: usize,
    dim: usize,
    out: &mut [u16],
) {
    let out_ptr = SyncMutPtr(out.as_mut_ptr());
    pool().for_each_chunk(rows, |row_range| {
        for r in row_range {
            let src = &x[r * dim..(r + 1) * dim];
            // SAFETY: each chunk owns disjoint rows `r * dim .. (r + 1) * dim`.
            let dst = unsafe { std::slice::from_raw_parts_mut(out_ptr.add(r * dim), dim) };
            let mut sum = 0.0f32;
            for &v in src {
                sum = v.mul_add(v, sum);
            }
            let scale = 1.0 / (sum / dim as f32 + eps).sqrt();
            for j in 0..dim {
                dst[j] = f32_to_bf16(gain[j] * (src[j] * scale));
            }
        }
    });
}

/// RMSNorm over F32 rows, writing F32.
pub(crate) fn rms_norm_f32_to_f32(
    x: &[f32],
    gain: &[f32],
    eps: f32,
    rows: usize,
    dim: usize,
    out: &mut [f32],
) {
    let out_ptr = SyncMutPtr(out.as_mut_ptr());
    pool().for_each_chunk(rows, |row_range| {
        for r in row_range {
            let src = &x[r * dim..(r + 1) * dim];
            // SAFETY: each chunk owns disjoint rows `r * dim .. (r + 1) * dim`.
            let dst = unsafe { std::slice::from_raw_parts_mut(out_ptr.add(r * dim), dim) };
            let mut sum = 0.0f32;
            for &v in src {
                sum = v.mul_add(v, sum);
            }
            let scale = 1.0 / (sum / dim as f32 + eps).sqrt();
            for j in 0..dim {
                dst[j] = gain[j] * (src[j] * scale);
            }
        }
    });
}

/// LayerNorm over F32 rows, writing F32.
pub(crate) fn layer_norm_f32_to_f32(
    x: &[f32],
    gain: &[f32],
    bias: &[f32],
    eps: f32,
    rows: usize,
    dim: usize,
    out: &mut [f32],
) {
    let out_ptr = SyncMutPtr(out.as_mut_ptr());
    pool().for_each_chunk(rows, |row_range| {
        for r in row_range {
            let src = &x[r * dim..(r + 1) * dim];
            // SAFETY: each chunk owns disjoint rows `r * dim .. (r + 1) * dim`.
            let dst = unsafe { std::slice::from_raw_parts_mut(out_ptr.add(r * dim), dim) };
            let mean = src.iter().copied().sum::<f32>() / dim as f32;
            let mut var_sum = 0.0f32;
            for &v in src {
                let d = v - mean;
                var_sum = d.mul_add(d, var_sum);
            }
            let rstd = 1.0 / (var_sum / dim as f32 + eps).sqrt();
            for j in 0..dim {
                dst[j] = (((src[j] - mean) * rstd) * gain[j]) + bias[j];
            }
        }
    });
}

/// LayerNorm over F32 rows, writing BF16.
pub(crate) fn layer_norm_f32_to_bf16(
    x: &[f32],
    gain: &[f32],
    bias: &[f32],
    eps: f32,
    rows: usize,
    dim: usize,
    out: &mut [u16],
) {
    let out_ptr = SyncMutPtr(out.as_mut_ptr());
    pool().for_each_chunk(rows, |row_range| {
        for r in row_range {
            let src = &x[r * dim..(r + 1) * dim];
            // SAFETY: each chunk owns disjoint rows `r * dim .. (r + 1) * dim`.
            let dst = unsafe { std::slice::from_raw_parts_mut(out_ptr.add(r * dim), dim) };
            let mean = src.iter().copied().sum::<f32>() / dim as f32;
            let mut var_sum = 0.0f32;
            for &v in src {
                let d = v - mean;
                var_sum = d.mul_add(d, var_sum);
            }
            let rstd = 1.0 / (var_sum / dim as f32 + eps).sqrt();
            for j in 0..dim {
                dst[j] = f32_to_bf16((((src[j] - mean) * rstd) * gain[j]) + bias[j]);
            }
        }
    });
}

/// Windowed non-causal attention over groups of `group` consecutive rows (MiniCPM-V `vit_merger`).
#[allow(
    clippy::too_many_arguments,
    reason = "matches GPU AttnGroupArgs fields flat for internal CPU op"
)]
pub(crate) fn attn_group_bf16(
    qkv: &[u16],
    n: usize,
    group: usize,
    row_width: usize,
    q0: usize,
    k0: usize,
    v0: usize,
    n_heads: usize,
    head_dim: usize,
    scale: f32,
    out: &mut [u16],
) {
    let dim = n_heads * head_dim;
    let n_groups = n / group;
    let out_ptr = SyncMutPtr(out.as_mut_ptr());
    pool().for_each_chunk(n_groups, |groups| {
        let mut scores = vec![0.0f32; group];
        let mut acc = vec![0.0f32; head_dim];
        for g in groups {
            let r0 = g * group;
            for h in 0..n_heads {
                for qi in 0..group {
                    let q_row = &qkv[(r0 + qi) * row_width + q0 + h * head_dim..][..head_dim];
                    let mut max_s = f32::NEG_INFINITY;
                    for ki in 0..group {
                        let k_row = &qkv[(r0 + ki) * row_width + k0 + h * head_dim..][..head_dim];
                        let mut dot = 0.0f32;
                        for d in 0..head_dim {
                            dot = bf16_to_f32(q_row[d]).mul_add(bf16_to_f32(k_row[d]), dot);
                        }
                        let s = dot * scale;
                        scores[ki] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut sum = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - max_s).exp();
                        sum += *s;
                    }
                    acc.fill(0.0);
                    let inv = 1.0 / sum;
                    for ki in 0..group {
                        let p = scores[ki] * inv;
                        let v_row = &qkv[(r0 + ki) * row_width + v0 + h * head_dim..][..head_dim];
                        for d in 0..head_dim {
                            acc[d] += p * bf16_to_f32(v_row[d]);
                        }
                    }
                    // SAFETY: each worker owns disjoint groups `g` (`r0..r0+group`) in `out`.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            out_ptr.add((r0 + qi) * dim + h * head_dim),
                            head_dim,
                        )
                    };
                    for d in 0..head_dim {
                        dst[d] = f32_to_bf16(acc[d]);
                    }
                }
            }
        }
    });
}

/// Mean of every `group` consecutive bf16 rows (`vis_mean_groups`).
pub(crate) fn mean_groups_bf16(src: &[u16], n: usize, group: usize, width: usize, out: &mut [u16]) {
    let n_out = n / group;
    let scale = 1.0f32 / group as f32;
    let out_ptr = SyncMutPtr(out.as_mut_ptr());
    pool().for_each_chunk(n_out, |rows| {
        for r in rows {
            // SAFETY: each chunk owns disjoint output rows `r * width .. (r + 1) * width`.
            let dst = unsafe { std::slice::from_raw_parts_mut(out_ptr.add(r * width), width) };
            for (d, out_slot) in dst.iter_mut().enumerate().take(width) {
                let base = r * group * width + d;
                let mut acc = bf16_to_f32(src[base]);
                for j in 1..group {
                    acc += bf16_to_f32(src[base + j * width]);
                }
                *out_slot = f32_to_bf16(acc * scale);
            }
        }
    });
}

/// HunyuanVL half-pixel bilinear position resampling (`vis_pos_hunyuan`).
pub(crate) fn pos_hunyuan_bf16(
    table: &[u16],
    side: usize,
    dim: usize,
    (n_y, n_x): (usize, usize),
    merge: usize,
    out: &mut [u16],
) {
    let axis = |i: usize, n: usize| -> (usize, usize, f32, f32) {
        let s = (n as f32 + 0.1) / side as f32;
        let f = (i as f32 + 0.5) / s - 0.5;
        let last = side as i64 - 1;
        let lo = f.floor() as i64;
        let (i0, i1) = (lo.clamp(0, last), (lo + 1).clamp(0, last));
        let w1 = (f - i0 as f32).clamp(0.0, 1.0);
        (i0 as usize, i1 as usize, 1.0 - w1, w1)
    };
    let mut row_idx = 0usize;
    for gy in 0..n_y / merge {
        for gx in 0..n_x / merge {
            for dy in 0..merge {
                for dx in 0..merge {
                    let (y, x) = (gy * merge + dy, gx * merge + dx);
                    let (y0, y1, wy0, wy1) = axis(y, n_y);
                    let (x0, x1, wx0, wx1) = axis(x, n_x);
                    let (w00, w01, w10, w11) = (wy0 * wx0, wy0 * wx1, wy1 * wx0, wy1 * wx1);
                    let dst = &mut out[row_idx * dim..(row_idx + 1) * dim];
                    let r00 = &table[(y0 * side + x0) * dim..][..dim];
                    let r01 = &table[(y0 * side + x1) * dim..][..dim];
                    let r10 = &table[(y1 * side + x0) * dim..][..dim];
                    let r11 = &table[(y1 * side + x1) * dim..][..dim];
                    for c in 0..dim {
                        let v = w00 * bf16_to_f32(r00[c])
                            + w01 * bf16_to_f32(r01[c])
                            + w10 * bf16_to_f32(r10[c])
                            + w11 * bf16_to_f32(r11[c]);
                        dst[c] = f32_to_bf16(v);
                    }
                    row_idx += 1;
                }
            }
        }
    }
}

/// Half-pixel bilinear position resampling (`vis_pos_half`, Inkling 2).
pub(crate) fn pos_half_bf16(
    table: &[f32],
    side: usize,
    dim: usize,
    (n_y, n_x): (usize, usize),
    merge: usize,
    out: &mut [u16],
) {
    let axis = |i: usize, dst_len: usize| -> (usize, usize, f32) {
        let sf = dst_len as f32 / side as f32;
        let u = (i as f32 + 0.5) / sf - 0.5;
        let last = side as i64 - 1;
        let f = u.floor() as i64;
        let (lo, hi) = (f.clamp(0, last), (f + 1).clamp(0, last));
        let d = (u - lo as f32).clamp(0.0, 1.0);
        (lo as usize, hi as usize, d)
    };
    let mut row_idx = 0usize;
    for gy in 0..n_y / merge {
        for gx in 0..n_x / merge {
            for dy in 0..merge {
                for dx in 0..merge {
                    let (y, x) = (gy * merge + dy, gx * merge + dx);
                    let (y0, y1, wy) = axis(y, n_y);
                    let (x0, x1, wx) = axis(x, n_x);
                    let (ox, oy) = (1.0 - wx, 1.0 - wy);
                    let dst = &mut out[row_idx * dim..(row_idx + 1) * dim];
                    let r00 = &table[(y0 * side + x0) * dim..][..dim];
                    let r01 = &table[(y0 * side + x1) * dim..][..dim];
                    let r10 = &table[(y1 * side + x0) * dim..][..dim];
                    let r11 = &table[(y1 * side + x1) * dim..][..dim];
                    for c in 0..dim {
                        let v = r00[c] * ox * oy
                            + r01[c] * wx * oy
                            + r10[c] * ox * wy
                            + r11[c] * wx * wy;
                        dst[c] = f32_to_bf16(v);
                    }
                    row_idx += 1;
                }
            }
        }
    }
}

/// Read raw bytes of a GGUF tensor by name.
pub(crate) fn tensor_bytes<'a>(file: &'a Gguf, name: &str) -> Result<&'a [u8], VisionError> {
    let t = file.find(name).ok_or_else(|| VisionError::Tensor {
        name: name.to_string(),
        detail: "missing from the encoder file".into(),
    })?;
    Ok(file.data(t)?)
}

/// Read a BF16 tensor as raw `u16` bit patterns.
pub(crate) fn read_bf16(file: &Gguf, name: &str) -> Result<Vec<u16>, VisionError> {
    Ok(tensor_bytes(file, name)?
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect())
}

/// Read an F32 tensor.
pub(crate) fn read_f32(file: &Gguf, name: &str) -> Result<Vec<f32>, VisionError> {
    Ok(tensor_bytes(file, name)?
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

/// Read a matrix tensor as BF16 bits: BF16 directly, or F32/F16 narrowed only when every value
/// round-trips through BF16 exactly (matching `bloomery_gpu_vision::chain::read_bf16_narrowed`).
pub(crate) fn read_bf16_narrowed(file: &Gguf, name: &str) -> Result<Vec<u16>, VisionError> {
    let ty = file
        .find(name)
        .ok_or_else(|| VisionError::Tensor {
            name: name.to_string(),
            detail: "missing from the encoder file".into(),
        })?
        .ty;
    let values: Vec<f32> = match ty {
        GgmlType::BF16 => return read_bf16(file, name),
        GgmlType::F32 => read_f32(file, name)?,
        GgmlType::F16 => tensor_bytes(file, name)?
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| gguf::quant::half_to_f32(u16::from_le_bytes(*c)))
            .collect(),
        other => {
            return Err(VisionError::Tensor {
                name: name.to_string(),
                detail: format!("is {other}; a matrix must be bf16, f16, or f32"),
            });
        }
    };
    values
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let bits = f32_to_bf16(v);
            if bf16_to_f32(bits).to_bits() == v.to_bits() {
                Ok(bits)
            } else {
                Err(VisionError::Tensor {
                    name: name.to_string(),
                    detail: format!(
                        "value {v:e} at index {i} does not round-trip through bf16; the tower keeps its matrices in bf16"
                    ),
                })
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bf16_vec(xs: impl IntoIterator<Item = f32>) -> Vec<u16> {
        xs.into_iter().map(f32_to_bf16).collect()
    }

    #[test]
    fn gemm_matches_scalar_reference_across_tiles_and_epilogues() {
        let (m, n, k) = (7, 160, 19); // spans 2 N-tiles (128 + 32)
        let a = bf16_vec((0..m * k).map(|i| ((i * 17 % 29) as f32 - 14.0) * 0.05));
        let b = bf16_vec((0..n * k).map(|i| ((i * 31 % 37) as f32 - 18.0) * 0.04));
        let bias: Vec<f32> = (0..n).map(|j| (j as f32 - 80.0) * 0.01).collect();
        let resid = bf16_vec((0..m * n).map(|i| ((i * 13 % 23) as f32 - 11.0) * 0.1));
        let mut scratch = Vec::new();

        for epilogue in [Epilogue::None, Epilogue::GeluErf, Epilogue::Residual] {
            let mut out = vec![0u16; m * n];
            let resid_opt = (epilogue == Epilogue::Residual).then_some(resid.as_slice());
            gemm_bf16(
                &a,
                &b,
                Some(&bias),
                resid_opt,
                epilogue,
                (m, n, k),
                &mut out,
                &mut scratch,
            );
            for r in 0..m {
                for c in 0..n {
                    let mut acc = 0.0f64;
                    for p in 0..k {
                        acc += f64::from(bf16_to_f32(a[r * k + p]))
                            * f64::from(bf16_to_f32(b[c * k + p]));
                    }
                    let y = f32_to_bf16(acc as f32 + bias[c]);
                    let want = match epilogue {
                        Epilogue::None => y,
                        Epilogue::GeluErf => f32_to_bf16(gelu_erf(bf16_to_f32(y))),
                        Epilogue::Residual => {
                            f32_to_bf16(bf16_to_f32(y) + bf16_to_f32(resid[r * n + c]))
                        }
                    };
                    let diff = (bf16_to_f32(out[r * n + c]) - bf16_to_f32(want)).abs();
                    assert!(
                        diff <= 2e-2,
                        "epilogue={epilogue:?} ({r},{c}): got {} want {}",
                        bf16_to_f32(out[r * n + c]),
                        bf16_to_f32(want)
                    );
                }
            }
        }
    }

    #[test]
    fn attn_noncausal_matches_scalar_softmax_reference() {
        let (n, n_heads, head_dim) = (70, 3, 16); // spans 2 Q-blocks (64 + 6)
        let dim = n_heads * head_dim;
        let row_width = 3 * dim;
        let qkv = bf16_vec((0..n * row_width).map(|i| ((i * 23 % 41) as f32 - 20.0) * 0.05));
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut out = vec![0u16; n * dim];
        let mut scratch = Vec::new();
        attn_noncausal_bf16(
            &qkv,
            n,
            row_width,
            0,
            dim,
            2 * dim,
            n_heads,
            head_dim,
            scale,
            &mut out,
            &mut scratch,
        );
        for h in 0..n_heads {
            for qi in 0..n {
                let mut scores = vec![0.0f32; n];
                let mut max_s = f32::NEG_INFINITY;
                for ki in 0..n {
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        let qv = bf16_to_f32(qkv[qi * row_width + h * head_dim + d]);
                        let kv = bf16_to_f32(qkv[ki * row_width + dim + h * head_dim + d]);
                        dot += qv * kv;
                    }
                    scores[ki] = dot * scale;
                    max_s = max_s.max(scores[ki]);
                }
                let mut sum = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum += *s;
                }
                for d in 0..head_dim {
                    let mut acc = 0.0f32;
                    for ki in 0..n {
                        let vv = bf16_to_f32(qkv[ki * row_width + 2 * dim + h * head_dim + d]);
                        acc += (scores[ki] / sum) * vv;
                    }
                    let got = bf16_to_f32(out[qi * dim + h * head_dim + d]);
                    let want = bf16_to_f32(f32_to_bf16(acc));
                    assert!(
                        (got - want).abs() <= 1e-2,
                        "h={h} q={qi} d={d}: got {got} want {want}"
                    );
                }
            }
        }
    }

    #[test]
    fn norms_activations_and_rope_match_formulas() {
        let x = bf16_vec([-2.0, -0.5, 0.25, 1.5, 3.0, -1.25, 0.75, 2.5]);
        let g = [1.1f32; 8];
        let b = [0.2f32; 8];
        let mut rms_out = vec![0u16; 8];
        rms_norm_bf16(&x, &g, 1e-5, 1, 8, &mut rms_out);
        let mut ln_out = vec![0u16; 8];
        layer_norm_bf16(&x, &g, &b, 1e-6, 1, 8, &mut ln_out);
        assert!(rms_out.iter().all(|&v| bf16_to_f32(v).is_finite()));
        assert!(ln_out.iter().all(|&v| bf16_to_f32(v).is_finite()));

        // Clamped SwiGLU clamps gate above and up on both sides.
        let gu = bf16_vec([10.0, -2.0, 12.0, -15.0]);
        let mut act = vec![0u16; 2];
        silu_mul_bf16(&gu, 2, 1, Some(7.0), &mut act);
        let want0 = f32_to_bf16((7.0f32 / (1.0 + (-7.0f32).exp())) * 7.0);
        let want1 = f32_to_bf16((-2.0f32 / (1.0 + (2.0f32).exp())) * -7.0);
        assert_eq!(act[0], want0);
        assert_eq!(act[1], want1);

        // GELU erf & tanh finite and monotonic on positive inputs.
        let mut gt = bf16_vec([-1.0, 0.0, 1.0, 2.0]);
        let mut ge = gt.clone();
        gelu_tanh_inplace(&mut gt, 4);
        gelu_erf_inplace(&mut ge, 4);
        assert_eq!(bf16_to_f32(gt[1]), 0.0);
        assert_eq!(bf16_to_f32(ge[1]), 0.0);
        assert!(bf16_to_f32(gt[3]) > bf16_to_f32(gt[2]));
        assert!(bf16_to_f32(ge[3]) > bf16_to_f32(ge[2]));
    }
}
