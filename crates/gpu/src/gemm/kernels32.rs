//! The one device module of the 32-value-block family: the Q8_0, IQ4_NL,
//! Q5_1, packed Q5_0 and NVFP4-plane GEMMs, their activations' quantizers,
//! the remapped route and the wide F32, MXFP8 and FP8_B128 products — every `#[kernel]` entry of
//! the family,
//! so one bundle load serves them all. It is a module of its own, beside
//! `kernels.rs`, so no entry of the K-quant family's module changes with it.
//! Each GEMM entry is one expansion of `gemm32.rs`'s block; the quantizer,
//! route and F32 bodies live with their owners (`act32.rs`, `remap.rs`,
//! `f32tile.rs`) or are written out here.

use super::act32::quant32_group;
use super::f32tile::{
    Bf16Cols, Bf16Rows, ByteRows, F16Out, F32Cols, F32Rows, STAGE_FLOATS, STAGES, bf16_cols_body,
    bf16_mma_body, bf16_mma_norm_gate_body, f32_tile_body,
};
use super::gemm32::{
    B32_ROW, B32_STAGE_W, D32_ROW, D32_STAGE_W, GEMM32_GROUP, GEMM32_THREADS_U32,
    IQ4_NL_BLOCK_BYTES, MXFP4_BLOCK_BYTES, NV_CODE_W, NV_STAGE_W, NV_STAGES, Q2_0_BLOCK_BYTES,
    Q5_1_BLOCK_WORDS, Q8_0_BLOCK_BYTES, RASTER_BYTES, W32_ROW, W32_STAGE_W, iq4_nl_file_block,
    mma_m16n8k16_s32_s8_zero, mxfp4_file_block, nv_half, nv_scale, q2_0_file_half, q8_0_file_block,
    raster_group, raster32,
};
use super::grouped::{GEMM_BM, GEMM_NT, GEMM_THREADS, VOTE_WORDS};
use super::remap::{
    Mapped, block_chunk, block_counts, block_scan, column_starts, column_sum, count_walk,
    expert_tiles, fill_walk, shared_starts,
};
use super::route::{
    GEMM_MAX_EXPERTS, ROUTE_HIST, ROUTE_THREADS, ROUTE_WARPS, even_tile, one_expert_listed,
    scan_parts, scan_word, tile_parts,
};
use super::{GEMM_BN, GEMM_SLOT_CAP};
use crate::GpuError;
use crate::fault::{FaultSink, FaultSite};
use crate::mxfp6::Mxfp6Bytes;
use crate::q8f32::{Fp8B128Bytes, Mxfp8Bytes};
use cuda_core::{CudaContext, LaunchConfig1D};
use cuda_device::{
    DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, thread, warp,
};
use cuda_host::cuda_module;
use std::sync::Arc;

// `swiglu_act_quant32`'s contract spells the largest gate·up rule code as a
// literal.
const _: () = assert!(crate::kquant::act::ACT_MAX == 4);

#[cuda_module]
mod gemm32_kernels {
    use super::*;
    use crate::elem::silu_mul;
    use crate::flash::half_bits_to_f32;
    use crate::kquant::act::apply;
    use crate::q5::{Load, ReluSqr};
    use crate::q5_1_sel::q5_1_codes;
    use crate::relu2_clamp::{CLAMP_SCALE, clamped_relu2};
    use cuda_device::async_copy::{
        cp_async_ca_4, cp_async_cg_16, cp_async_commit_group, cp_async_wait_group,
    };
    use cuda_device::shared::cvta_generic_to_shared_u32;
    use cuda_device::vector::U32x4;
    use cuda_device::wmma::{ldmatrix_x4_shared_u32, mma_m16n8k32_s32_s8};

    /// Quantize `n_cols` f32 columns of `32 · blocks` values each into a
    /// `GemmAct32` (`act32.rs`): one warp per column and group of
    /// four 32-value blocks (eight warps per 256-thread block), lane ℓ taking values `128·g + 4ℓ .. + 3`
    /// ([`quant32_group`]). A block holding a non-finite value is refused
    /// (NaN scale, zero codes and sum) and raises [`FaultSite::QuantColumn`].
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
            x.len() >= n_cols * 32 * blocks,
            2 * steps >= blocks,
            q.len() >= n_cols * 16 * steps,
            d.len() >= n_cols * 2 * steps,
            s.len() >= n_cols * 2 * steps
        )
    )]
    pub fn quantize_gemm32(
        x: &[f32],
        n_cols: u32,
        blocks: u32,
        groups: u32,
        steps: u32,
        mut q: DisjointSlice<u32>,
        mut d: DisjointSlice<f32>,
        mut s: DisjointSlice<i32>,
        fault: FaultSink,
    ) {
        let grp = thread::index_1d().get() / 32;
        let groups = groups as usize;
        if grp >= n_cols as usize * groups {
            return; // warp-uniform: one warp per block
        }
        let col = grp / groups;
        let g = grp - col * groups;
        let lane = warp::lane_id() as usize;
        let blocks = blocks as usize;
        let b = (4 * g + (lane >> 3)).min(blocks - 1);
        let base = col * 32 * blocks + 32 * b + 4 * (lane & 7);
        // SAFETY: b < blocks, so base + 3 < (col + 1)·32·blocks <= x.len()
        // by the launch contract.
        let v = unsafe {
            [
                *x.get_unchecked(base),
                *x.get_unchecked(base + 1),
                *x.get_unchecked(base + 2),
                *x.get_unchecked(base + 3),
            ]
        };
        // SAFETY: the warp enters with one (col, g), col < n_cols and g <
        // groups = ceil(blocks / 4); the planes' bounds are the launch
        // contract's.
        let refused = unsafe {
            quant32_group(
                v,
                col,
                g,
                blocks,
                steps as usize,
                lane,
                &mut q,
                &mut d,
                &mut s,
            )
        };
        if refused && lane & 7 == 0 {
            fault.raise(FaultSite::QuantColumn);
        }
    }

    /// [`quantize_gemm32`] over `max(v, 0)²` of each value
    /// ([`crate::q5::ReluSqr`]): the up GEMM's slot columns quantized into
    /// the input of a relu² expert's down GEMM in one launch, the values
    /// `elem::relu_sqr` stores and the bytes `quantize_gemm32` writes from
    /// them. A non-finite value is not the rule's input: it refuses its block
    /// as `quantize_gemm32` refuses it and raises [`FaultSite::QuantColumn`].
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
            x.len() >= n_cols * 32 * blocks,
            2 * steps >= blocks,
            q.len() >= n_cols * 16 * steps,
            d.len() >= n_cols * 2 * steps,
            s.len() >= n_cols * 2 * steps
        )
    )]
    pub fn relu_sqr_quant32(
        x: &[f32],
        n_cols: u32,
        blocks: u32,
        groups: u32,
        steps: u32,
        mut q: DisjointSlice<u32>,
        mut d: DisjointSlice<f32>,
        mut s: DisjointSlice<i32>,
        fault: FaultSink,
    ) {
        let grp = thread::index_1d().get() / 32;
        let groups = groups as usize;
        if grp >= n_cols as usize * groups {
            return; // warp-uniform: one warp per block
        }
        let col = grp / groups;
        let g = grp - col * groups;
        let lane = warp::lane_id() as usize;
        let blocks = blocks as usize;
        let b = (4 * g + (lane >> 3)).min(blocks - 1);
        let base = col * 32 * blocks + 32 * b + 4 * (lane & 7);
        // SAFETY: b < blocks, so base + 3 < (col + 1)·32·blocks <= x.len()
        // by the launch contract.
        let v = unsafe {
            [
                ReluSqr::value(*x.get_unchecked(base)),
                ReluSqr::value(*x.get_unchecked(base + 1)),
                ReluSqr::value(*x.get_unchecked(base + 2)),
                ReluSqr::value(*x.get_unchecked(base + 3)),
            ]
        };
        // SAFETY: the warp enters with one (col, g), col < n_cols and g <
        // groups = ceil(blocks / 4); the planes' bounds are the launch
        // contract's.
        let refused = unsafe {
            quant32_group(
                v,
                col,
                g,
                blocks,
                steps as usize,
                lane,
                &mut q,
                &mut d,
                &mut s,
            )
        };
        if refused && lane & 7 == 0 {
            fault.raise(FaultSite::QuantColumn);
        }
    }

    /// [`relu_sqr_quant32`] over the clamped square `relu(s · tanh(v / s))²`
    /// at [`CLAMP_SCALE`] (`relu2_clamp::clamped_relu2`, the value the relu²
    /// `_sel` leg's clamped quantizer loads), over the slots a route left the
    /// card as [`swiglu_quant32_sel`] takes them: the up GEMM's card slot
    /// columns quantized into the input of a clamped relu² expert's down GEMM
    /// in one launch. A column whose place `sel[col]` is `HOST` is the host's —
    /// nothing of it is read, written or refused; one in `[n_card, HOST)`
    /// raises [`FaultSite::ExpertId`] without a store. A non-finite value
    /// passes the clamp as it is, refuses its block as [`quantize_gemm32`]
    /// refuses it and raises [`FaultSite::QuantColumn`].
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
            x.len() >= n_cols * 32 * blocks,
            sel.len() >= n_cols,
            2 * steps >= blocks,
            q.len() >= n_cols * 16 * steps,
            d.len() >= n_cols * 2 * steps,
            s.len() >= n_cols * 2 * steps
        )
    )]
    pub fn relu2_clamp_quant32_sel(
        x: &[f32],
        sel: &[u32],
        n_card: u32,
        n_cols: u32,
        blocks: u32,
        groups: u32,
        steps: u32,
        mut q: DisjointSlice<u32>,
        mut d: DisjointSlice<f32>,
        mut s: DisjointSlice<i32>,
        fault: FaultSink,
    ) {
        let grp = thread::index_1d().get() / 32;
        let groups = groups as usize;
        if grp >= n_cols as usize * groups {
            return; // warp-uniform: one warp per block
        }
        let col = grp / groups;
        let g = grp - col * groups;
        // SAFETY: col < n_cols <= sel.len() by the launch contract; the
        // column is warp-uniform, so the branch is too.
        let place = unsafe { *sel.get_unchecked(col) };
        if place == crate::hybrid::HOST {
            return;
        }
        if place >= n_card {
            if warp::lane_id() == 0 {
                fault.raise(FaultSite::ExpertId);
            }
            return;
        }
        let lane = warp::lane_id() as usize;
        let blocks = blocks as usize;
        let b = (4 * g + (lane >> 3)).min(blocks - 1);
        let base = col * 32 * blocks + 32 * b + 4 * (lane & 7);
        // SAFETY: b < blocks, so base + 3 < (col + 1)·32·blocks <= x.len()
        // by the launch contract.
        let v = unsafe {
            [
                clamped_relu2(*x.get_unchecked(base), CLAMP_SCALE),
                clamped_relu2(*x.get_unchecked(base + 1), CLAMP_SCALE),
                clamped_relu2(*x.get_unchecked(base + 2), CLAMP_SCALE),
                clamped_relu2(*x.get_unchecked(base + 3), CLAMP_SCALE),
            ]
        };
        // SAFETY: the warp enters with one (col, g), col < n_cols and g <
        // groups = ceil(blocks / 4); the planes' bounds are the launch
        // contract's.
        let refused = unsafe {
            quant32_group(
                v,
                col,
                g,
                blocks,
                steps as usize,
                lane,
                &mut q,
                &mut d,
                &mut s,
            )
        };
        if refused && lane & 7 == 0 {
            fault.raise(FaultSite::QuantColumn);
        }
    }

    /// SwiGLU of `n_cols` slot columns quantized into a `GemmAct32` in one
    /// launch: [`quantize_gemm32`]'s geometry over `elem::silu_mul(g, u)` of
    /// each value — the values `elem::swiglu` stores and the bytes
    /// `quantize_gemm32` writes from them, since both run the same bodies.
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
            g.len() >= n_cols * 32 * blocks,
            u.len() >= n_cols * 32 * blocks,
            2 * steps >= blocks,
            q.len() >= n_cols * 16 * steps,
            d.len() >= n_cols * 2 * steps,
            s.len() >= n_cols * 2 * steps
        )
    )]
    pub fn swiglu_quant32(
        g: &[f32],
        u: &[f32],
        n_cols: u32,
        blocks: u32,
        groups: u32,
        steps: u32,
        mut q: DisjointSlice<u32>,
        mut d: DisjointSlice<f32>,
        mut s: DisjointSlice<i32>,
        fault: FaultSink,
    ) {
        let grp = thread::index_1d().get() / 32;
        let groups = groups as usize;
        if grp >= n_cols as usize * groups {
            return; // warp-uniform: one warp per block
        }
        let col = grp / groups;
        let gi = grp - col * groups;
        let lane = warp::lane_id() as usize;
        let blocks = blocks as usize;
        let b = (4 * gi + (lane >> 3)).min(blocks - 1);
        let base = col * 32 * blocks + 32 * b + 4 * (lane & 7);
        // SAFETY: b < blocks, so base + 3 < (col + 1)·32·blocks, inside g and
        // u by the launch contract.
        let v = unsafe {
            [
                silu_mul(*g.get_unchecked(base), *u.get_unchecked(base)),
                silu_mul(*g.get_unchecked(base + 1), *u.get_unchecked(base + 1)),
                silu_mul(*g.get_unchecked(base + 2), *u.get_unchecked(base + 2)),
                silu_mul(*g.get_unchecked(base + 3), *u.get_unchecked(base + 3)),
            ]
        };
        // SAFETY: the warp enters with one (col, gi), col < n_cols and gi <
        // groups = ceil(blocks / 4); the planes' bounds are the launch
        // contract's.
        let refused = unsafe {
            quant32_group(
                v,
                col,
                gi,
                blocks,
                steps as usize,
                lane,
                &mut q,
                &mut d,
                &mut s,
            )
        };
        if refused && lane & 7 == 0 {
            fault.raise(FaultSite::QuantColumn);
        }
    }

    /// [`swiglu_quant32`] over the slots a route left the card: a column
    /// whose place `sel[col]` is `HOST` is the host's — nothing of it is
    /// read, written or refused, so a stale column a reset left raises
    /// nothing; one whose place is below `n_card` is quantized as
    /// `swiglu_quant32` quantizes it; one in `[n_card, HOST)` is no expert
    /// either side serves and raises [`FaultSite::ExpertId`] without a
    /// store.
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
            g.len() >= n_cols * 32 * blocks,
            u.len() >= n_cols * 32 * blocks,
            sel.len() >= n_cols,
            2 * steps >= blocks,
            q.len() >= n_cols * 16 * steps,
            d.len() >= n_cols * 2 * steps,
            s.len() >= n_cols * 2 * steps
        )
    )]
    pub fn swiglu_quant32_sel(
        g: &[f32],
        u: &[f32],
        sel: &[u32],
        n_card: u32,
        n_cols: u32,
        blocks: u32,
        groups: u32,
        steps: u32,
        mut q: DisjointSlice<u32>,
        mut d: DisjointSlice<f32>,
        mut s: DisjointSlice<i32>,
        fault: FaultSink,
    ) {
        let grp = thread::index_1d().get() / 32;
        let groups = groups as usize;
        if grp >= n_cols as usize * groups {
            return; // warp-uniform: one warp per block
        }
        let col = grp / groups;
        let gi = grp - col * groups;
        // SAFETY: col < n_cols <= sel.len() by the launch contract; the
        // column is warp-uniform, so the branch is too.
        let place = unsafe { *sel.get_unchecked(col) };
        if place == crate::hybrid::HOST {
            return;
        }
        if place >= n_card {
            if warp::lane_id() == 0 {
                fault.raise(FaultSite::ExpertId);
            }
            return;
        }
        let lane = warp::lane_id() as usize;
        let blocks = blocks as usize;
        let b = (4 * gi + (lane >> 3)).min(blocks - 1);
        let base = col * 32 * blocks + 32 * b + 4 * (lane & 7);
        // SAFETY: b < blocks, so base + 3 < (col + 1)·32·blocks, inside g and
        // u by the launch contract.
        let v = unsafe {
            [
                silu_mul(*g.get_unchecked(base), *u.get_unchecked(base)),
                silu_mul(*g.get_unchecked(base + 1), *u.get_unchecked(base + 1)),
                silu_mul(*g.get_unchecked(base + 2), *u.get_unchecked(base + 2)),
                silu_mul(*g.get_unchecked(base + 3), *u.get_unchecked(base + 3)),
            ]
        };
        // SAFETY: the warp enters with one (col, gi), col < n_cols and gi <
        // groups = ceil(blocks / 4); the planes' bounds are the launch
        // contract's.
        let refused = unsafe {
            quant32_group(
                v,
                col,
                gi,
                blocks,
                steps as usize,
                lane,
                &mut q,
                &mut d,
                &mut s,
            )
        };
        if refused && lane & 7 == 0 {
            fault.raise(FaultSite::QuantColumn);
        }
    }

    /// The 32-value GEMM for a Q8_0 stack in the q8f32 planes (`gemm32.rs`):
    /// `qs` is `n_experts · rows` rows of `8 · blocks` words, `wd` their
    /// `blocks` f16 scale bits each; the activations are a `GemmAct32` of
    /// `act_cols` columns (`s` is not read); the route table (`cols`,
    /// `tiles`, `n_tiles`) was built for `n_slots` slots of this stack, and
    /// slot `s` reads column `s / slot_div`. Block `b` is tile `b /
    /// row_tiles`, row slab `b % row_tiles`; it writes `y[s · rows + r]` for
    /// its tile's slots and its slab's rows, and the blocks of tile 0 write
    /// NaN over their slab's rows of every slot the route refused.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256, 2)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            qs.len() >= n_experts * rows * 8 * blocks,
            wd.len() >= n_experts * rows * blocks,
            2 * steps >= blocks,
            q.len() >= act_cols * 16 * steps,
            d.len() >= act_cols * 2 * steps,
            cols.len() >= n_slots,
            tiles.len() >= 2 * max_tiles,
            n_tiles.len() >= 2,
            y.len() >= n_slots * rows
        )
    )]
    pub fn gemm_q8_0p(
        qs: &[u32],
        wd: &[u16],
        q: &[u32],
        d: &[f32],
        s: &[i32],
        cols: &[u32],
        tiles: &[u32],
        n_tiles: &[u32],
        n_experts: u32,
        rows: u32,
        blocks: u32,
        steps: u32,
        act_cols: u32,
        n_slots: u32,
        max_tiles: u32,
        slot_div: u32,
        row_tiles: u32,
        mut y: DisjointSlice<f32>,
    ) {
        gemm32_block!(
            wt: plane(qs, wd),
            mins: false,
            epi: plain,
            params: (q, d, s, cols, tiles, n_tiles, n_experts, rows, blocks, steps, act_cols,
                n_slots, max_tiles, slot_div, row_tiles, y),
        );
    }

    /// [`gemm_q8_0p`] storing each output as its BF16 bits, the F32 output
    /// rounded to nearest even (`ProductCell`), a refused slot's as a NaN:
    /// the same walk, so each cell is the F32 entry's rounded.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256, 2)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            qs.len() >= n_experts * rows * 8 * blocks,
            wd.len() >= n_experts * rows * blocks,
            2 * steps >= blocks,
            q.len() >= act_cols * 16 * steps,
            d.len() >= act_cols * 2 * steps,
            cols.len() >= n_slots,
            tiles.len() >= 2 * max_tiles,
            n_tiles.len() >= 2,
            y.len() >= n_slots * rows
        )
    )]
    pub fn gemm_q8_0p_bf16(
        qs: &[u32],
        wd: &[u16],
        q: &[u32],
        d: &[f32],
        s: &[i32],
        cols: &[u32],
        tiles: &[u32],
        n_tiles: &[u32],
        n_experts: u32,
        rows: u32,
        blocks: u32,
        steps: u32,
        act_cols: u32,
        n_slots: u32,
        max_tiles: u32,
        slot_div: u32,
        row_tiles: u32,
        mut y: DisjointSlice<u16>,
    ) {
        gemm32_block!(
            wt: plane(qs, wd),
            mins: false,
            epi: plain,
            params: (q, d, s, cols, tiles, n_tiles, n_experts, rows, blocks, steps, act_cols,
                n_slots, max_tiles, slot_div, row_tiles, y),
        );
    }

    /// [`gemm_q8_0p`] over a one-expert table cut into `max_tiles` equal tiles
    /// (`even_tile`) instead of the table's own of 64 columns, for a matrix of
    /// few rows (`narrow_tiles`): the same operands, outputs and bits.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256, 2)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            qs.len() >= n_experts * rows * 8 * blocks,
            wd.len() >= n_experts * rows * blocks,
            2 * steps >= blocks,
            q.len() >= act_cols * 16 * steps,
            d.len() >= act_cols * 2 * steps,
            cols.len() >= n_slots,
            32 * tiles.len() >= n_slots,
            n_experts == 1,
            n_slots <= 64 * max_tiles,
            n_tiles.len() >= 2,
            y.len() >= n_slots * rows
        )
    )]
    pub fn gemm_q8_0p_even(
        qs: &[u32],
        wd: &[u16],
        q: &[u32],
        d: &[f32],
        s: &[i32],
        cols: &[u32],
        tiles: &[u32],
        n_tiles: &[u32],
        n_experts: u32,
        rows: u32,
        blocks: u32,
        steps: u32,
        act_cols: u32,
        n_slots: u32,
        max_tiles: u32,
        slot_div: u32,
        row_tiles: u32,
        mut y: DisjointSlice<f32>,
    ) {
        gemm32_block!(
            wt: plane(qs, wd),
            mins: false,
            epi: plain,
            tile: even,
            params: (q, d, s, cols, tiles, n_tiles, n_experts, rows, blocks, steps, act_cols,
                n_slots, max_tiles, slot_div, row_tiles, y),
        );
    }

    /// [`gemm_q8_0p_even`] storing each output as its BF16 bits, the F32 output
    /// rounded to nearest even (`ProductCell`), a refused slot's as a NaN.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256, 2)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            qs.len() >= n_experts * rows * 8 * blocks,
            wd.len() >= n_experts * rows * blocks,
            2 * steps >= blocks,
            q.len() >= act_cols * 16 * steps,
            d.len() >= act_cols * 2 * steps,
            cols.len() >= n_slots,
            32 * tiles.len() >= n_slots,
            n_experts == 1,
            n_slots <= 64 * max_tiles,
            n_tiles.len() >= 2,
            y.len() >= n_slots * rows
        )
    )]
    pub fn gemm_q8_0p_even_bf16(
        qs: &[u32],
        wd: &[u16],
        q: &[u32],
        d: &[f32],
        s: &[i32],
        cols: &[u32],
        tiles: &[u32],
        n_tiles: &[u32],
        n_experts: u32,
        rows: u32,
        blocks: u32,
        steps: u32,
        act_cols: u32,
        n_slots: u32,
        max_tiles: u32,
        slot_div: u32,
        row_tiles: u32,
        mut y: DisjointSlice<u16>,
    ) {
        gemm32_block!(
            wt: plane(qs, wd),
            mins: false,
            epi: plain,
            tile: even,
            params: (q, d, s, cols, tiles, n_tiles, n_experts, rows, blocks, steps, act_cols,
                n_slots, max_tiles, slot_div, row_tiles, y),
        );
    }

    /// [`gemm_q8_0p`] for a launch of a wave or more
    /// (`Gemm32Kernels::q8_0p_slab`): the same operands, outputs and bits,
    /// each step reading a slab row's codes in one request and the pair's
    /// scales eight blocks at a time; block `b` is the `(tile, row slab)`
    /// [`raster32`] gives it, in groups of `GEMM32_GROUP` tiles for an
    /// expert of `RASTER_BYTES` or more, else tile by tile.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256, 2)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            qs.len() >= n_experts * rows * 8 * blocks,
            wd.len() >= n_experts * rows * blocks,
            2 * steps >= blocks,
            q.len() >= act_cols * 16 * steps,
            d.len() >= act_cols * 2 * steps,
            cols.len() >= n_slots,
            tiles.len() >= 2 * max_tiles,
            n_tiles.len() >= 2,
            y.len() >= n_slots * rows
        )
    )]
    pub fn gemm_q8_0p_slab(
        qs: &[u32],
        wd: &[u16],
        q: &[u32],
        d: &[f32],
        s: &[i32],
        cols: &[u32],
        tiles: &[u32],
        n_tiles: &[u32],
        n_experts: u32,
        rows: u32,
        blocks: u32,
        steps: u32,
        act_cols: u32,
        n_slots: u32,
        max_tiles: u32,
        slot_div: u32,
        row_tiles: u32,
        mut y: DisjointSlice<f32>,
    ) {
        gemm32_block!(
            wt: slab(qs, wd),
            mins: false,
            epi: plain,
            params: (q, d, s, cols, tiles, n_tiles, n_experts, rows, blocks, steps, act_cols,
                n_slots, max_tiles, slot_div, row_tiles, y),
        );
    }

    /// [`gemm_q8_0p_slab`] storing each output as its BF16 bits, the F32 output
    /// rounded to nearest even (`ProductCell`), a refused slot's as a NaN:
    /// the same walk, so each cell is the F32 entry's rounded.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256, 2)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            qs.len() >= n_experts * rows * 8 * blocks,
            wd.len() >= n_experts * rows * blocks,
            2 * steps >= blocks,
            q.len() >= act_cols * 16 * steps,
            d.len() >= act_cols * 2 * steps,
            cols.len() >= n_slots,
            tiles.len() >= 2 * max_tiles,
            n_tiles.len() >= 2,
            y.len() >= n_slots * rows
        )
    )]
    pub fn gemm_q8_0p_slab_bf16(
        qs: &[u32],
        wd: &[u16],
        q: &[u32],
        d: &[f32],
        s: &[i32],
        cols: &[u32],
        tiles: &[u32],
        n_tiles: &[u32],
        n_experts: u32,
        rows: u32,
        blocks: u32,
        steps: u32,
        act_cols: u32,
        n_slots: u32,
        max_tiles: u32,
        slot_div: u32,
        row_tiles: u32,
        mut y: DisjointSlice<u16>,
    ) {
        gemm32_block!(
            wt: slab(qs, wd),
            mins: false,
            epi: plain,
            params: (q, d, s, cols, tiles, n_tiles, n_experts, rows, blocks, steps, act_cols,
                n_slots, max_tiles, slot_div, row_tiles, y),
        );
    }

    /// [`gemm_q8_0p_slab`] of a handle that takes large stacks in groups of tiles
    /// (`Gemm32Kernels::load_in_groups`): the same operands, outputs and bits, its group as many tiles as the
    /// activations' share of the L2 holds ([`raster_group`]) and its full tiles' steps one straight stretch.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256, 2)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            qs.len() >= n_experts * rows * 8 * blocks,
            wd.len() >= n_experts * rows * blocks,
            2 * steps >= blocks,
            q.len() >= act_cols * 16 * steps,
            d.len() >= act_cols * 2 * steps,
            cols.len() >= n_slots,
            tiles.len() >= 2 * max_tiles,
            n_tiles.len() >= 2,
            y.len() >= n_slots * rows
        )
    )]
    pub fn gemm_q8_0p_slab_raster(
        qs: &[u32],
        wd: &[u16],
        q: &[u32],
        d: &[f32],
        s: &[i32],
        cols: &[u32],
        tiles: &[u32],
        n_tiles: &[u32],
        n_experts: u32,
        rows: u32,
        blocks: u32,
        steps: u32,
        act_cols: u32,
        n_slots: u32,
        max_tiles: u32,
        slot_div: u32,
        row_tiles: u32,
        mut y: DisjointSlice<f32>,
    ) {
        gemm32_block!(
            wt: slab(qs, wd),
            mins: false,
            epi: straight,
            params: (q, d, s, cols, tiles, n_tiles, n_experts, rows, blocks, steps, act_cols,
                n_slots, max_tiles, slot_div, row_tiles, y),
        );
    }

    /// [`gemm_q8_0p_slab_raster`] storing each output as its f16 bits, the F32 output
    /// rounded to nearest even (`F16Cell`), a refused slot's as a NaN:
    /// the same walk, so each cell is the F32 entry's rounded.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256, 2)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            qs.len() >= n_experts * rows * 8 * blocks,
            wd.len() >= n_experts * rows * blocks,
            2 * steps >= blocks,
            q.len() >= act_cols * 16 * steps,
            d.len() >= act_cols * 2 * steps,
            cols.len() >= n_slots,
            tiles.len() >= 2 * max_tiles,
            n_tiles.len() >= 2,
            y.len() >= n_slots * rows
        )
    )]
    pub fn gemm_q8_0p_slab_f16(
        qs: &[u32],
        wd: &[u16],
        q: &[u32],
        d: &[f32],
        s: &[i32],
        cols: &[u32],
        tiles: &[u32],
        n_tiles: &[u32],
        n_experts: u32,
        rows: u32,
        blocks: u32,
        steps: u32,
        act_cols: u32,
        n_slots: u32,
        max_tiles: u32,
        slot_div: u32,
        row_tiles: u32,
        y: DisjointSlice<u16>,
    ) {
        let mut y = F16Out(y);
        gemm32_block!(
            wt: slab(qs, wd),
            mins: false,
            epi: straight,
            params: (q, d, s, cols, tiles, n_tiles, n_experts, rows, blocks, steps, act_cols,
                n_slots, max_tiles, slot_div, row_tiles, y),
        );
    }

    /// [`gemm_q8_0p`] for the file's `block_q8_0` stream: `w` is `n_experts
    /// · rows · blocks` blocks of 34 bytes, back to back, as u32 words.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256, 2)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            4 * w.len() >= n_experts * rows * 34 * blocks,
            2 * steps >= blocks,
            q.len() >= act_cols * 16 * steps,
            d.len() >= act_cols * 2 * steps,
            cols.len() >= n_slots,
            tiles.len() >= 2 * max_tiles,
            n_tiles.len() >= 2,
            y.len() >= n_slots * rows
        )
    )]
    pub fn gemm_q8_0f(
        w: &[u32],
        q: &[u32],
        d: &[f32],
        s: &[i32],
        cols: &[u32],
        tiles: &[u32],
        n_tiles: &[u32],
        n_experts: u32,
        rows: u32,
        blocks: u32,
        steps: u32,
        act_cols: u32,
        n_slots: u32,
        max_tiles: u32,
        slot_div: u32,
        row_tiles: u32,
        mut y: DisjointSlice<f32>,
    ) {
        gemm32_block!(
            wt: q8f(w),
            mins: false,
            epi: plain,
            params: (q, d, s, cols, tiles, n_tiles, n_experts, rows, blocks, steps, act_cols,
                n_slots, max_tiles, slot_div, row_tiles, y),
        );
    }

    /// [`gemm_q8_0f`] storing each output as its BF16 bits, the F32 output
    /// rounded to nearest even (`ProductCell`), a refused slot's as a NaN:
    /// the same walk, so each cell is the F32 entry's rounded.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256, 2)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            4 * w.len() >= n_experts * rows * 34 * blocks,
            2 * steps >= blocks,
            q.len() >= act_cols * 16 * steps,
            d.len() >= act_cols * 2 * steps,
            cols.len() >= n_slots,
            tiles.len() >= 2 * max_tiles,
            n_tiles.len() >= 2,
            y.len() >= n_slots * rows
        )
    )]
    pub fn gemm_q8_0f_bf16(
        w: &[u32],
        q: &[u32],
        d: &[f32],
        s: &[i32],
        cols: &[u32],
        tiles: &[u32],
        n_tiles: &[u32],
        n_experts: u32,
        rows: u32,
        blocks: u32,
        steps: u32,
        act_cols: u32,
        n_slots: u32,
        max_tiles: u32,
        slot_div: u32,
        row_tiles: u32,
        mut y: DisjointSlice<u16>,
    ) {
        gemm32_block!(
            wt: q8f(w),
            mins: false,
            epi: plain,
            params: (q, d, s, cols, tiles, n_tiles, n_experts, rows, blocks, steps, act_cols,
                n_slots, max_tiles, slot_div, row_tiles, y),
        );
    }

    /// [`gemm_q8_0p`] for the file's `block_q5_1` stream: `w` is `n_experts
    /// · rows · blocks` blocks of six words; the min term reads `s`.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256, 2)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            w.len() >= n_experts * rows * 6 * blocks,
            2 * steps >= blocks,
            q.len() >= act_cols * 16 * steps,
            d.len() >= act_cols * 2 * steps,
            s.len() >= act_cols * 2 * steps,
            cols.len() >= n_slots,
            tiles.len() >= 2 * max_tiles,
            n_tiles.len() >= 2,
            y.len() >= n_slots * rows
        )
    )]
    pub fn gemm_q5_1(
        w: &[u32],
        q: &[u32],
        d: &[f32],
        s: &[i32],
        cols: &[u32],
        tiles: &[u32],
        n_tiles: &[u32],
        n_experts: u32,
        rows: u32,
        blocks: u32,
        steps: u32,
        act_cols: u32,
        n_slots: u32,
        max_tiles: u32,
        slot_div: u32,
        row_tiles: u32,
        mut y: DisjointSlice<f32>,
    ) {
        gemm32_block!(
            wt: q51(w),
            mins: true,
            epi: plain,
            params: (q, d, s, cols, tiles, n_tiles, n_experts, rows, blocks, steps, act_cols,
                n_slots, max_tiles, slot_div, row_tiles, y),
        );
    }

    /// [`gemm_q5_1`] storing each output as its BF16 bits, the F32 output
    /// rounded to nearest even (`ProductCell`), a refused slot's as a NaN:
    /// the same walk, so each cell is the F32 entry's rounded.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256, 2)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            w.len() >= n_experts * rows * 6 * blocks,
            2 * steps >= blocks,
            q.len() >= act_cols * 16 * steps,
            d.len() >= act_cols * 2 * steps,
            s.len() >= act_cols * 2 * steps,
            cols.len() >= n_slots,
            tiles.len() >= 2 * max_tiles,
            n_tiles.len() >= 2,
            y.len() >= n_slots * rows
        )
    )]
    pub fn gemm_q5_1_bf16(
        w: &[u32],
        q: &[u32],
        d: &[f32],
        s: &[i32],
        cols: &[u32],
        tiles: &[u32],
        n_tiles: &[u32],
        n_experts: u32,
        rows: u32,
        blocks: u32,
        steps: u32,
        act_cols: u32,
        n_slots: u32,
        max_tiles: u32,
        slot_div: u32,
        row_tiles: u32,
        mut y: DisjointSlice<u16>,
    ) {
        gemm32_block!(
            wt: q51(w),
            mins: true,
            epi: plain,
            params: (q, d, s, cols, tiles, n_tiles, n_experts, rows, blocks, steps, act_cols,
                n_slots, max_tiles, slot_div, row_tiles, y),
        );
    }

    /// [`gemm_q8_0p`] for the resident packed Q5_0 (`q5.rs`, `pack_q5_0`):
    /// `w` is `n_experts · rows` rows `5 · blocks + s_words` words apart (the
    /// launcher passes `s_words = ⌈blocks/2⌉`, `q5::q5_0_row_words`) — block
    /// `b`'s `qs` words at `i · blocks + b` (`i < 4`), its `qh` at `4 · blocks
    /// + b`, its f16 `d` half `b & 1` of word `5 · blocks + b/2`, read by the
    /// gemv's reader `q5::q5_0_block`. Each block stages as the codes `q − 16`,
    /// signed, so there is no min term (`s` is not read).
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256, 2)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            2 * s_words >= blocks,
            w.len() >= n_experts * rows * (5 * blocks + s_words),
            2 * steps >= blocks,
            q.len() >= act_cols * 16 * steps,
            d.len() >= act_cols * 2 * steps,
            cols.len() >= n_slots,
            tiles.len() >= 2 * max_tiles,
            n_tiles.len() >= 2,
            y.len() >= n_slots * rows
        )
    )]
    pub fn gemm_q5_0p(
        w: &[u32],
        s_words: u32,
        q: &[u32],
        d: &[f32],
        s: &[i32],
        cols: &[u32],
        tiles: &[u32],
        n_tiles: &[u32],
        n_experts: u32,
        rows: u32,
        blocks: u32,
        steps: u32,
        act_cols: u32,
        n_slots: u32,
        max_tiles: u32,
        slot_div: u32,
        row_tiles: u32,
        mut y: DisjointSlice<f32>,
    ) {
        gemm32_block!(
            wt: q50p(w, s_words),
            mins: false,
            epi: plain,
            params: (q, d, s, cols, tiles, n_tiles, n_experts, rows, blocks, steps, act_cols,
                n_slots, max_tiles, slot_div, row_tiles, y),
        );
    }

    /// [`gemm_q5_0p`] storing each output as its BF16 bits, the F32 output
    /// rounded to nearest even (`ProductCell`), a refused slot's as a NaN:
    /// the same walk, so each cell is the F32 entry's rounded.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256, 2)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            2 * s_words >= blocks,
            w.len() >= n_experts * rows * (5 * blocks + s_words),
            2 * steps >= blocks,
            q.len() >= act_cols * 16 * steps,
            d.len() >= act_cols * 2 * steps,
            cols.len() >= n_slots,
            tiles.len() >= 2 * max_tiles,
            n_tiles.len() >= 2,
            y.len() >= n_slots * rows
        )
    )]
    pub fn gemm_q5_0p_bf16(
        w: &[u32],
        s_words: u32,
        q: &[u32],
        d: &[f32],
        s: &[i32],
        cols: &[u32],
        tiles: &[u32],
        n_tiles: &[u32],
        n_experts: u32,
        rows: u32,
        blocks: u32,
        steps: u32,
        act_cols: u32,
        n_slots: u32,
        max_tiles: u32,
        slot_div: u32,
        row_tiles: u32,
        mut y: DisjointSlice<u16>,
    ) {
        gemm32_block!(
            wt: q50p(w, s_words),
            mins: false,
            epi: plain,
            params: (q, d, s, cols, tiles, n_tiles, n_experts, rows, blocks, steps, act_cols,
                n_slots, max_tiles, slot_div, row_tiles, y),
        );
    }

    /// [`gemm_q8_0p`] for the file's `block_iq4_nl` stream: `w` is
    /// `n_experts · rows · blocks` blocks of 18 bytes, back to back, as u32
    /// words; each staged row's eight code words are the block's nibbles
    /// decoded through `iq.rs`'s `kvalues_iq4nl` register table and its `d`
    /// the block's f16 scale. No min term (`s` is not read).
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256, 2)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            4 * w.len() >= n_experts * rows * 18 * blocks,
            2 * steps >= blocks,
            q.len() >= act_cols * 16 * steps,
            d.len() >= act_cols * 2 * steps,
            cols.len() >= n_slots,
            tiles.len() >= 2 * max_tiles,
            n_tiles.len() >= 2,
            y.len() >= n_slots * rows
        )
    )]
    pub fn gemm_iq4nl(
        w: &[u32],
        q: &[u32],
        d: &[f32],
        s: &[i32],
        cols: &[u32],
        tiles: &[u32],
        n_tiles: &[u32],
        n_experts: u32,
        rows: u32,
        blocks: u32,
        steps: u32,
        act_cols: u32,
        n_slots: u32,
        max_tiles: u32,
        slot_div: u32,
        row_tiles: u32,
        mut y: DisjointSlice<f32>,
    ) {
        gemm32_block!(
            wt: iq4nl(w),
            mins: false,
            epi: plain,
            params: (q, d, s, cols, tiles, n_tiles, n_experts, rows, blocks, steps, act_cols,
                n_slots, max_tiles, slot_div, row_tiles, y),
        );
    }

    /// [`gemm_q8_0p`] for the file's `block_mxfp4` stream: `w` is
    /// `n_experts · rows · blocks` blocks of 17 bytes, back to back, as u32
    /// words; each staged row's eight code words are the block's nibbles
    /// decoded through `mxfp4.rs`'s doubled E2M1 register table and its `d`
    /// the block's E8M0 scale by ggml's half rule. No min term (`s` is not
    /// read).
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256, 2)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            4 * w.len() >= n_experts * rows * 17 * blocks,
            2 * steps >= blocks,
            q.len() >= act_cols * 16 * steps,
            d.len() >= act_cols * 2 * steps,
            cols.len() >= n_slots,
            tiles.len() >= 2 * max_tiles,
            n_tiles.len() >= 2,
            y.len() >= n_slots * rows
        )
    )]
    pub fn gemm_mxfp4(
        w: &[u32],
        q: &[u32],
        d: &[f32],
        s: &[i32],
        cols: &[u32],
        tiles: &[u32],
        n_tiles: &[u32],
        n_experts: u32,
        rows: u32,
        blocks: u32,
        steps: u32,
        act_cols: u32,
        n_slots: u32,
        max_tiles: u32,
        slot_div: u32,
        row_tiles: u32,
        mut y: DisjointSlice<f32>,
    ) {
        gemm32_block!(
            wt: mxfp4(w),
            mins: false,
            epi: plain,
            params: (q, d, s, cols, tiles, n_tiles, n_experts, rows, blocks, steps, act_cols,
                n_slots, max_tiles, slot_div, row_tiles, y),
        );
    }

    /// [`gemm_q8_0p`] for the file's `block_q2_0` stream: `w` is `n_experts ·
    /// rows · blocks / 2` blocks of 18 bytes (64 values each, `blocks` even),
    /// back to back, as u32 words; each staged row's eight code words are the
    /// 32-value half's code bytes spread to the signed values `code − 1`, and
    /// its `d` the block's f16 scale. No min term (`s` is not read).
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256, 2)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            4 * w.len() >= n_experts * rows * 9 * blocks,
            2 * steps >= blocks,
            q.len() >= act_cols * 16 * steps,
            d.len() >= act_cols * 2 * steps,
            cols.len() >= n_slots,
            tiles.len() >= 2 * max_tiles,
            n_tiles.len() >= 2,
            y.len() >= n_slots * rows
        )
    )]
    pub fn gemm_q2_0(
        w: &[u32],
        q: &[u32],
        d: &[f32],
        s: &[i32],
        cols: &[u32],
        tiles: &[u32],
        n_tiles: &[u32],
        n_experts: u32,
        rows: u32,
        blocks: u32,
        steps: u32,
        act_cols: u32,
        n_slots: u32,
        max_tiles: u32,
        slot_div: u32,
        row_tiles: u32,
        mut y: DisjointSlice<f32>,
    ) {
        gemm32_block!(
            wt: q20(w),
            mins: false,
            epi: plain,
            params: (q, d, s, cols, tiles, n_tiles, n_experts, rows, blocks, steps, act_cols,
                n_slots, max_tiles, slot_div, row_tiles, y),
        );
    }

    /// [`gemm_q2_0`] storing each output as its BF16 bits, the F32 output
    /// rounded to nearest even (`ProductCell`), a refused slot's as a NaN:
    /// the same walk, so each cell is the F32 entry's rounded.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256, 2)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            4 * w.len() >= n_experts * rows * 9 * blocks,
            2 * steps >= blocks,
            q.len() >= act_cols * 16 * steps,
            d.len() >= act_cols * 2 * steps,
            cols.len() >= n_slots,
            tiles.len() >= 2 * max_tiles,
            n_tiles.len() >= 2,
            y.len() >= n_slots * rows
        )
    )]
    pub fn gemm_q2_0_bf16(
        w: &[u32],
        q: &[u32],
        d: &[f32],
        s: &[i32],
        cols: &[u32],
        tiles: &[u32],
        n_tiles: &[u32],
        n_experts: u32,
        rows: u32,
        blocks: u32,
        steps: u32,
        act_cols: u32,
        n_slots: u32,
        max_tiles: u32,
        slot_div: u32,
        row_tiles: u32,
        mut y: DisjointSlice<u16>,
    ) {
        gemm32_block!(
            wt: q20(w),
            mins: false,
            epi: plain,
            params: (q, d, s, cols, tiles, n_tiles, n_experts, rows, blocks, steps, act_cols,
                n_slots, max_tiles, slot_div, row_tiles, y),
        );
    }

    /// [`gemm_iq4nl`] storing each output as its BF16 bits, the F32 output
    /// rounded to nearest even (`ProductCell`), a refused slot's as a NaN:
    /// the same walk, so each cell is the F32 entry's rounded.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256, 2)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            4 * w.len() >= n_experts * rows * 18 * blocks,
            2 * steps >= blocks,
            q.len() >= act_cols * 16 * steps,
            d.len() >= act_cols * 2 * steps,
            cols.len() >= n_slots,
            tiles.len() >= 2 * max_tiles,
            n_tiles.len() >= 2,
            y.len() >= n_slots * rows
        )
    )]
    pub fn gemm_iq4nl_bf16(
        w: &[u32],
        q: &[u32],
        d: &[f32],
        s: &[i32],
        cols: &[u32],
        tiles: &[u32],
        n_tiles: &[u32],
        n_experts: u32,
        rows: u32,
        blocks: u32,
        steps: u32,
        act_cols: u32,
        n_slots: u32,
        max_tiles: u32,
        slot_div: u32,
        row_tiles: u32,
        mut y: DisjointSlice<u16>,
    ) {
        gemm32_block!(
            wt: iq4nl(w),
            mins: false,
            epi: plain,
            params: (q, d, s, cols, tiles, n_tiles, n_experts, rows, blocks, steps, act_cols,
                n_slots, max_tiles, slot_div, row_tiles, y),
        );
    }

    /// [`gemm_q8_0p`] for the resident NVFP4 planes (`mxfp4.rs`, `repack`):
    /// `qs` is `n_experts · rows` rows of `4 · blocks` words (one 16-byte
    /// vector a 32-value unit), `e` their `blocks / 2` scale words — one a
    /// 64-value block, its four UE4M3 bytes, every one the repack checked —
    /// and `scales` the experts' F32 tensor scales, one an expert. A step's
    /// code vectors and scale words are copied raw, two steps ahead, and
    /// each warp decodes its rows' nibbles through the E2M1 table and their
    /// sub-block scales to f32 as it reads them (`gemm32.rs`, `nv_copy`,
    /// `nv_frags`); the store multiplies by the tile's expert's scale. No
    /// min term (`s` is not read), `qs` is 16-byte aligned (the host checks
    /// it), and K is a multiple of 64 (the host refuses it otherwise, so a
    /// unit's stream index carries its half of the block).
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256, 2)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            qs.len() >= n_experts * rows * 4 * blocks,
            2 * e.len() >= n_experts * rows * blocks,
            scales.len() >= n_experts,
            2 * steps >= blocks,
            q.len() >= act_cols * 16 * steps,
            d.len() >= act_cols * 2 * steps,
            cols.len() >= n_slots,
            tiles.len() >= 2 * max_tiles,
            n_tiles.len() >= 2,
            y.len() >= n_slots * rows
        )
    )]
    pub fn gemm_nvfp4p(
        qs: &[u32],
        e: &[u32],
        scales: &[f32],
        q: &[u32],
        d: &[f32],
        s: &[i32],
        cols: &[u32],
        tiles: &[u32],
        n_tiles: &[u32],
        n_experts: u32,
        rows: u32,
        blocks: u32,
        steps: u32,
        act_cols: u32,
        n_slots: u32,
        max_tiles: u32,
        slot_div: u32,
        row_tiles: u32,
        mut y: DisjointSlice<f32>,
    ) {
        gemm32_block!(
            wt: nvfp4p(qs, e, scales),
            mins: false,
            epi: nvfp4p,
            params: (q, d, s, cols, tiles, n_tiles, n_experts, rows, blocks, steps, act_cols,
                n_slots, max_tiles, slot_div, row_tiles, y),
        );
    }

    /// [`gemm_nvfp4p`] storing each output as its BF16 bits, the F32 output
    /// rounded to nearest even (`ProductCell`), a refused slot's as a NaN:
    /// the same walk, so each cell is the F32 entry's rounded.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256, 2)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            qs.len() >= n_experts * rows * 4 * blocks,
            2 * e.len() >= n_experts * rows * blocks,
            scales.len() >= n_experts,
            2 * steps >= blocks,
            q.len() >= act_cols * 16 * steps,
            d.len() >= act_cols * 2 * steps,
            cols.len() >= n_slots,
            tiles.len() >= 2 * max_tiles,
            n_tiles.len() >= 2,
            y.len() >= n_slots * rows
        )
    )]
    pub fn gemm_nvfp4p_bf16(
        qs: &[u32],
        e: &[u32],
        scales: &[f32],
        q: &[u32],
        d: &[f32],
        s: &[i32],
        cols: &[u32],
        tiles: &[u32],
        n_tiles: &[u32],
        n_experts: u32,
        rows: u32,
        blocks: u32,
        steps: u32,
        act_cols: u32,
        n_slots: u32,
        max_tiles: u32,
        slot_div: u32,
        row_tiles: u32,
        mut y: DisjointSlice<u16>,
    ) {
        gemm32_block!(
            wt: nvfp4p(qs, e, scales),
            mins: false,
            epi: nvfp4p,
            params: (q, d, s, cols, tiles, n_tiles, n_experts, rows, blocks, steps, act_cols,
                n_slots, max_tiles, slot_div, row_tiles, y),
        );
    }

    /// [`gemm_nvfp4p`] as the up GEMM of a SwiGLU pair, its products never
    /// stored: the SwiGLU epilogue (`swiglu32.rs`) over the gate GEMM's rows
    /// `gate` (slot-major `n_slots · rows` f32) into the down GEMM's
    /// activations `oq`, `od`, `os` (a `GemmAct32` of K = `rows`, `oblocks`
    /// blocks and `osteps` steps a column, column = slot), each slot's column
    /// the bytes and faults [`swiglu_quant32_sel`] gives it from the stored
    /// `u` with `sel` and `n_card`. Every slot's place is checked before the
    /// table's walk: a place in `[n_card, HOST)` raises `ExpertId` even if the
    /// route omits it. A refused slot on a card place gets the quantizer's
    /// refused blocks (its `u` is NaN); a host slot is not touched.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256, 2)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            qs.len() >= n_experts * rows * 4 * blocks,
            2 * e.len() >= n_experts * rows * blocks,
            scales.len() >= n_experts,
            2 * steps >= blocks,
            q.len() >= act_cols * 16 * steps,
            d.len() >= act_cols * 2 * steps,
            cols.len() >= n_slots,
            tiles.len() >= 2 * max_tiles,
            n_tiles.len() >= 2,
            gate.len() >= n_slots * rows,
            sel.len() >= n_slots,
            oblocks >= 1,
            rows == 32 * oblocks,
            2 * osteps >= oblocks,
            oq.len() >= n_slots * 16 * osteps,
            od.len() >= n_slots * 2 * osteps,
            os.len() >= n_slots * 2 * osteps
        )
    )]
    pub fn gemm_nvfp4p_swiglu(
        qs: &[u32],
        e: &[u32],
        scales: &[f32],
        q: &[u32],
        d: &[f32],
        s: &[i32],
        cols: &[u32],
        tiles: &[u32],
        n_tiles: &[u32],
        n_experts: u32,
        rows: u32,
        blocks: u32,
        steps: u32,
        act_cols: u32,
        n_slots: u32,
        max_tiles: u32,
        slot_div: u32,
        row_tiles: u32,
        gate: &[f32],
        sel: &[u32],
        n_card: u32,
        oblocks: u32,
        osteps: u32,
        mut oq: DisjointSlice<u32>,
        mut od: DisjointSlice<f32>,
        mut os: DisjointSlice<i32>,
        fault: FaultSink,
    ) {
        swiglu32!(@places [gate, oblocks, osteps, oq, od, os, fault; card(sel, n_card)], n_slots);
        gemm32_block!(
            wt: nvfp4p(qs, e, scales),
            mins: false,
            epi: nvfp4p,
            params: (q, d, s, cols, tiles, n_tiles, n_experts, rows, blocks, steps, act_cols,
                n_slots, max_tiles, slot_div, row_tiles,
                [swiglu(gate, oblocks, osteps, oq, od, os, fault; card(sel, n_card))]),
        );
    }

    /// [`gemm_q8_0p`] as the up GEMM of a dense SwiGLU pair, its products
    /// never stored: the SwiGLU epilogue (`swiglu32.rs`) over the gate GEMM's
    /// rows `gate` into the down GEMM's activations `oq`, `od`, `os` as
    /// [`gemm_nvfp4p_swiglu`] writes them, for every slot the route lists or
    /// refuses: each column the bytes and faults [`swiglu_quant32`] gives it
    /// from the stored `u`.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256, 2)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            qs.len() >= n_experts * rows * 8 * blocks,
            wd.len() >= n_experts * rows * blocks,
            2 * steps >= blocks,
            q.len() >= act_cols * 16 * steps,
            d.len() >= act_cols * 2 * steps,
            cols.len() >= n_slots,
            tiles.len() >= 2 * max_tiles,
            n_tiles.len() >= 2,
            gate.len() >= n_slots * rows,
            oblocks >= 1,
            rows == 32 * oblocks,
            2 * osteps >= oblocks,
            oq.len() >= n_slots * 16 * osteps,
            od.len() >= n_slots * 2 * osteps,
            os.len() >= n_slots * 2 * osteps
        )
    )]
    pub fn gemm_q8_0p_swiglu_all(
        qs: &[u32],
        wd: &[u16],
        q: &[u32],
        d: &[f32],
        s: &[i32],
        cols: &[u32],
        tiles: &[u32],
        n_tiles: &[u32],
        n_experts: u32,
        rows: u32,
        blocks: u32,
        steps: u32,
        act_cols: u32,
        n_slots: u32,
        max_tiles: u32,
        slot_div: u32,
        row_tiles: u32,
        gate: &[f32],
        oblocks: u32,
        osteps: u32,
        mut oq: DisjointSlice<u32>,
        mut od: DisjointSlice<f32>,
        mut os: DisjointSlice<i32>,
        fault: FaultSink,
    ) {
        gemm32_block!(
            wt: plane(qs, wd),
            mins: false,
            epi: plain,
            params: (q, d, s, cols, tiles, n_tiles, n_experts, rows, blocks, steps, act_cols,
                n_slots, max_tiles, slot_div, row_tiles,
                [swiglu(gate, oblocks, osteps, oq, od, os, fault; all)]),
        );
    }

    /// [`gemm_q8_0p_swiglu_all`] on [`gemm_q8_0p_slab`]'s walk, for a launch of a
    /// wave or more (`Gemm32Kernels::q8_0p_slab`): the same bytes and faults.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256, 2)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            qs.len() >= n_experts * rows * 8 * blocks,
            wd.len() >= n_experts * rows * blocks,
            2 * steps >= blocks,
            q.len() >= act_cols * 16 * steps,
            d.len() >= act_cols * 2 * steps,
            cols.len() >= n_slots,
            tiles.len() >= 2 * max_tiles,
            n_tiles.len() >= 2,
            gate.len() >= n_slots * rows,
            oblocks >= 1,
            rows == 32 * oblocks,
            2 * osteps >= oblocks,
            oq.len() >= n_slots * 16 * osteps,
            od.len() >= n_slots * 2 * osteps,
            os.len() >= n_slots * 2 * osteps
        )
    )]
    pub fn gemm_q8_0p_slab_swiglu_all(
        qs: &[u32],
        wd: &[u16],
        q: &[u32],
        d: &[f32],
        s: &[i32],
        cols: &[u32],
        tiles: &[u32],
        n_tiles: &[u32],
        n_experts: u32,
        rows: u32,
        blocks: u32,
        steps: u32,
        act_cols: u32,
        n_slots: u32,
        max_tiles: u32,
        slot_div: u32,
        row_tiles: u32,
        gate: &[f32],
        oblocks: u32,
        osteps: u32,
        mut oq: DisjointSlice<u32>,
        mut od: DisjointSlice<f32>,
        mut os: DisjointSlice<i32>,
        fault: FaultSink,
    ) {
        gemm32_block!(
            wt: slab(qs, wd),
            mins: false,
            epi: plain,
            params: (q, d, s, cols, tiles, n_tiles, n_experts, rows, blocks, steps, act_cols,
                n_slots, max_tiles, slot_div, row_tiles,
                [swiglu(gate, oblocks, osteps, oq, od, os, fault; all)]),
        );
    }

    /// `gemm_route`'s table (`kernels.rs`) over ids mapped through `map`
    /// (`remap.rs`, `remap_id`): a slot whose id maps to `HOST` is neither
    /// counted, listed nor refused; an id at or past `n_map` or a map value
    /// at or past `n_experts` that is not `HOST` raises
    /// [`FaultSite::ExpertId`] and is listed as refused, at the end of
    /// `cols`, `n_tiles[1]` their count. The walk is `gemm_route`'s — one
    /// block, the stable counting sort over chunks — with the id read through
    /// the map; so the listed slots and the tiles are the ones `gemm_route`
    /// builds from the mapped ids with the host slots taken out, and
    /// `cols[listed .. n_slots − refused]` is left unwritten.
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
            ids.len() >= n_slots,
            map.len() >= n_map,
            cols.len() >= n_slots,
            tiles.len() >= 2 * max_tiles,
            n_tiles.len() >= 2
        )
    )]
    pub fn gemm_route_remap(
        ids: &[u32],
        map: &[u32],
        n_slots: u32,
        n_map: u32,
        n_experts: u32,
        max_tiles: u32,
        mut cols: DisjointSlice<u32>,
        mut tiles: DisjointSlice<u32>,
        mut n_tiles: DisjointSlice<u32>,
        fault: FaultSink,
    ) {
        static mut HIST: SharedArray<u32, ROUTE_HIST> = SharedArray::UNINIT;
        static mut WT: SharedArray<u32, 32> = SharedArray::UNINIT;
        // Per chunk: its refused slots' count, then their first index.
        static mut BAD: SharedArray<u32, ROUTE_WARPS> = SharedArray::UNINIT;

        let tid = thread::threadIdx_x() as usize;
        let lane = warp::lane_id() as usize;
        let wid = tid / 32;
        let s_n = (n_slots as usize).min(GEMM_SLOT_CAP);
        let e_n = (n_experts as usize).clamp(1, GEMM_MAX_EXPERTS);
        let chunks = (ROUTE_HIST / e_n).min(ROUTE_WARPS);
        // Each chunk a whole number of passes; the last ones may be short or
        // empty.
        let per = s_n.div_ceil(chunks).div_ceil(32) * 32;
        let lo = wid * per;
        let hi = (lo + per).min(s_n);
        let src = Mapped {
            ids,
            map,
            n_map,
            n_experts,
            e_n,
        };
        // SAFETY: each `static mut` is this block's own shared allocation,
        // reached raw; every index below is inside its array and every
        // cross-thread read follows a block or warp barrier.
        let (hist, wt, bad_at) = unsafe {
            (
                SharedArray::as_raw_mut_ptr(&raw mut HIST),
                SharedArray::as_raw_mut_ptr(&raw mut WT),
                SharedArray::as_raw_mut_ptr(&raw mut BAD),
            )
        };
        // Warp `wid`'s counts, one per expert: row `wid` of the `chunks`
        // rows of `e_n` words; only warps below `chunks` use it.
        // SAFETY: wid.min(chunks − 1) < chunks and chunks · e_n <=
        // ROUTE_HIST, so the row lies inside HIST.
        let row = unsafe { hist.add(wid.min(chunks - 1) * e_n) };

        let mut i = tid;
        while i < chunks * e_n {
            // SAFETY: i < chunks · e_n <= ROUTE_HIST.
            unsafe { *hist.add(i) = 0 };
            i += ROUTE_THREADS;
        }
        thread::sync_threads();

        if wid < chunks {
            // SAFETY: hi <= n_slots <= ids.len(), n_map <= map.len(), and the
            // row of e_n words is this warp's alone.
            let refused = unsafe { count_walk(src, (lo, hi), row, Some(fault)) };
            if lane == 0 {
                // SAFETY: wid < chunks <= ROUTE_WARPS; one lane per chunk.
                unsafe { *bad_at.add(wid) = refused };
            }
        }
        thread::sync_threads();

        if tid == 0 {
            // The refused slots' first index per chunk: the end of `cols`,
            // chunk after chunk, so they follow every listed slot and the
            // host slots' unwritten gap; and their count for the GEMMs.
            let mut total = 0u32;
            let mut w = 0usize;
            while w < chunks {
                // SAFETY: w < chunks <= ROUTE_WARPS, each written above and
                // published by the barrier; thread 0 alone touches them now.
                total += unsafe { *bad_at.add(w) };
                w += 1;
            }
            // SAFETY: as the sum's, until the next barrier.
            unsafe { shared_starts(bad_at, (chunks, 1), s_n as u32 - total) };
            // SAFETY: n_tiles.len() >= 2; one thread writes it.
            unsafe { *n_tiles.get_unchecked_mut(1) = total };
        }

        // Expert `tid`'s count, and each chunk's count of it replaced by the
        // chunks before it: the chunk's first index within the expert.
        let c = if tid < e_n {
            // SAFETY: column tid < e_n of HIST's chunks rows is this thread's
            // alone until the barriers of the scan below.
            unsafe { shared_starts(hist.add(tid), (chunks, e_n), 0) }
        } else {
            0
        };

        // Exclusive scan over experts of a count and its tiles ([`scan_word`]):
        // the count part is the expert's first index into `cols`, the tile part
        // its first tile. No sum of either part reaches the end of its bits
        // (GEMM_SLOT_CAP, and gemm_max_tiles's bound), so no carry crosses.
        let v = scan_word(c, c.div_ceil(GEMM_BN as u32));
        // SAFETY: every thread of the block is here, and WT is the scan's.
        let excl = unsafe { block_scan(v, wt) };
        let (off, toff) = scan_parts(excl);
        if tid == ROUTE_THREADS - 1 {
            // SAFETY: n_tiles.len() >= 2; one thread writes it.
            unsafe { *n_tiles.get_unchecked_mut(0) = scan_parts(excl + v).1 };
        }
        if tid < e_n {
            // SAFETY: tiles.len() >= 2 · max_tiles, and expert tid is this
            // thread's.
            unsafe { expert_tiles(tid as u32, (c, off, toff), max_tiles, &mut tiles, fault) };
            // Each chunk's first index into `cols` for expert tid.
            let mut w = 0usize;
            while w < chunks {
                // SAFETY: w < chunks and tid < e_n, so w · e_n + tid <
                // chunks · e_n <= ROUTE_HIST, inside HIST; column tid is still
                // this thread's alone until the barrier below.
                unsafe { *hist.add(w * e_n + tid) += off };
                w += 1;
            }
        }
        thread::sync_threads();

        if wid < chunks {
            // SAFETY: wid < chunks <= ROUTE_WARPS, published by the barriers
            // since thread 0 wrote it; the row holds the chunk's first indices,
            // below n_slots <= cols.len() with their counts.
            unsafe { fill_walk(src, (lo, hi), row, *bad_at.add(wid), &mut cols) };
        }
    }

    /// The counts of a fill over blocks (`remap.rs`): block `b < blocks` takes
    /// slots `4096 b ..` of `n_slots` and writes row `b` of `counts`, a word an
    /// expert of the `n_experts` and then its refused slots, as
    /// [`gemm_route_remap`]'s count walk has them over its chunks. The slots
    /// refused are raised here.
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
            ids.len() >= n_slots,
            map.len() >= n_map,
            n_experts >= 1,
            n_experts <= 1023,
            4096 * blocks >= n_slots,
            counts.len() >= blocks * (n_experts + 1)
        )
    )]
    pub fn gemm_route_count(
        ids: &[u32],
        map: &[u32],
        n_slots: u32,
        n_map: u32,
        n_experts: u32,
        blocks: u32,
        mut counts: DisjointSlice<u32>,
        fault: FaultSink,
    ) {
        static mut HIST: SharedArray<u32, ROUTE_HIST> = SharedArray::UNINIT;
        static mut BAD: SharedArray<u32, ROUTE_WARPS> = SharedArray::UNINIT;

        let b = thread::blockIdx_x() as usize;
        if b >= blocks as usize {
            return; // block-uniform
        }
        let tid = thread::threadIdx_x() as usize;
        let e_n = n_experts as usize;
        let src = Mapped {
            ids,
            map,
            n_map,
            n_experts,
            e_n,
        };
        // SAFETY: each `static mut` is this block's own shared allocation,
        // handed to the walk alone.
        let (hist, bad_at) = unsafe {
            (
                SharedArray::as_raw_mut_ptr(&raw mut HIST),
                SharedArray::as_raw_mut_ptr(&raw mut BAD),
            )
        };
        // SAFETY: every thread of the block is here, the two arrays are the
        // walk's, and the launch contract is its contract on ids and map.
        let chunks = unsafe { block_counts(src, (b, n_slots), (hist, bad_at), Some(fault)) };
        if tid <= e_n {
            let (at, pitch) = if tid < e_n {
                // SAFETY: column tid of HIST's rows of e_n words.
                (unsafe { hist.add(tid) }, e_n)
            } else {
                (bad_at, 1)
            };
            // SAFETY: the column's `chunks` words, which no thread writes
            // after the barrier that ends the walk.
            let c = unsafe { shared_starts(at, (chunks, pitch), 0) };
            // SAFETY: b < blocks and tid <= n_experts: inside the blocks ·
            // (n_experts + 1) words, and the word is this thread's alone.
            unsafe { *counts.get_unchecked_mut(b * (e_n + 1) + tid) = c };
        }
    }

    /// The table of a fill over blocks from its counts ([`gemm_route_count`]),
    /// in one block: thread `e` sums expert `e`'s column, the scan over experts
    /// gives its first index and first tile as [`gemm_route_remap`]'s does, and
    /// the thread writes its tiles and turns its column into each block's first
    /// index into the slot list. The refused slots' column goes the same way
    /// from the end of the list, and `n_tiles` takes the two counts.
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
            n_experts >= 1,
            n_experts <= 1023,
            counts.len() >= blocks * (n_experts + 1),
            tiles.len() >= 2 * max_tiles,
            n_tiles.len() >= 2
        )
    )]
    pub fn gemm_route_scan(
        n_slots: u32,
        n_experts: u32,
        blocks: u32,
        max_tiles: u32,
        mut counts: DisjointSlice<u32>,
        mut tiles: DisjointSlice<u32>,
        mut n_tiles: DisjointSlice<u32>,
        fault: FaultSink,
    ) {
        static mut WT: SharedArray<u32, 32> = SharedArray::UNINIT;

        let tid = thread::threadIdx_x() as usize;
        let e_n = n_experts as usize;
        let shape = (blocks as usize, e_n + 1);
        let counts = counts.as_mut_ptr();
        let c = if tid <= e_n {
            // SAFETY: column tid of the blocks · (n_experts + 1) words, which
            // this thread alone touches.
            unsafe { column_sum(counts, shape, tid) }
        } else {
            0
        };
        // The scan's word as in [`gemm_route_remap`]; the refused slots take no
        // part in it.
        let v = if tid < e_n {
            scan_word(c, c.div_ceil(GEMM_BN as u32))
        } else {
            0
        };
        // SAFETY: every thread of the block is here, and WT is the scan's.
        let excl = unsafe { block_scan(v, SharedArray::as_raw_mut_ptr(&raw mut WT)) };
        let (off, toff) = scan_parts(excl);
        if tid == ROUTE_THREADS - 1 {
            // SAFETY: n_tiles.len() >= 2; one thread writes it.
            unsafe { *n_tiles.get_unchecked_mut(0) = scan_parts(excl + v).1 };
        }
        if tid < e_n {
            // SAFETY: tiles.len() >= 2 · max_tiles, and expert tid is this
            // thread's.
            unsafe { expert_tiles(tid as u32, (c, off, toff), max_tiles, &mut tiles, fault) };
        }
        if tid == e_n {
            // SAFETY: n_tiles.len() >= 2; one thread writes it.
            unsafe { *n_tiles.get_unchecked_mut(1) = c };
        }
        if tid <= e_n {
            let first = if tid < e_n { off } else { n_slots - c };
            // SAFETY: as the sum's.
            unsafe { column_starts(counts, shape, tid, first) };
        }
    }

    /// The slot list of a fill over blocks: block `b` counts its slots again,
    /// starts each of its chunks at the block's first indices in `counts`
    /// ([`gemm_route_scan`]) plus the chunks before it, and fills as
    /// [`gemm_route_remap`] does.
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
            ids.len() >= n_slots,
            map.len() >= n_map,
            n_experts >= 1,
            n_experts <= 1023,
            4096 * blocks >= n_slots,
            counts.len() >= blocks * (n_experts + 1),
            cols.len() >= n_slots
        )
    )]
    pub fn gemm_route_fill(
        ids: &[u32],
        map: &[u32],
        n_slots: u32,
        n_map: u32,
        n_experts: u32,
        blocks: u32,
        counts: &[u32],
        mut cols: DisjointSlice<u32>,
    ) {
        static mut HIST: SharedArray<u32, ROUTE_HIST> = SharedArray::UNINIT;
        static mut BAD: SharedArray<u32, ROUTE_WARPS> = SharedArray::UNINIT;

        let b = thread::blockIdx_x() as usize;
        if b >= blocks as usize {
            return; // block-uniform
        }
        let tid = thread::threadIdx_x() as usize;
        let wid = tid / 32;
        let e_n = n_experts as usize;
        let src = Mapped {
            ids,
            map,
            n_map,
            n_experts,
            e_n,
        };
        // SAFETY: each `static mut` is this block's own shared allocation,
        // reached raw; every index below is inside its array and every
        // cross-thread read follows a block or warp barrier.
        let (hist, bad_at) = unsafe {
            (
                SharedArray::as_raw_mut_ptr(&raw mut HIST),
                SharedArray::as_raw_mut_ptr(&raw mut BAD),
            )
        };
        // SAFETY: as in `gemm_route_count`; the slots refused were raised there.
        let chunks = unsafe { block_counts(src, (b, n_slots), (hist, bad_at), None) };
        if tid <= e_n {
            // SAFETY: b < blocks and tid <= n_experts: inside the blocks ·
            // (n_experts + 1) words.
            let first = unsafe { *counts.get_unchecked(b * (e_n + 1) + tid) };
            let (at, pitch) = if tid < e_n {
                // SAFETY: column tid of HIST's rows of e_n words.
                (unsafe { hist.add(tid) }, e_n)
            } else {
                (bad_at, 1)
            };
            // SAFETY: the column's `chunks` words are this thread's alone
            // until the barrier below.
            unsafe { shared_starts(at, (chunks, pitch), first) };
        }
        thread::sync_threads();
        if wid < chunks {
            let span = block_chunk((b, n_slots), chunks, wid);
            // SAFETY: wid < chunks, so the row and BAD's word are the warp's,
            // published by the barrier: the chunk's first indices, below
            // n_slots <= cols.len() with their counts.
            unsafe { fill_walk(src, span, hist.add(wid * e_n), *bad_at.add(wid), &mut cols) };
        }
    }

    /// The remapped route's ids of slots that carry a place in a stack of
    /// `n_experts` experts, not an expert id (`remap.rs`'s `place_map`), one
    /// thread a slot of `n_slots`: a place as it is, `HOST` as `n_experts` —
    /// the one id past the stack, which the map sends to the host. A place in
    /// `[n_experts, HOST)` stays itself, past the map, so the route refuses
    /// it and raises [`FaultSite::ExpertId`].
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (sel.len() >= n_slots, ids.len() >= n_slots)
    )]
    pub fn gemm_place_ids(sel: &[u32], n_slots: u32, n_experts: u32, mut ids: DisjointSlice<u32>) {
        let s = thread::index_1d().get();
        if s < n_slots as usize {
            // SAFETY: s < n_slots <= sel.len() by the launch contract.
            let p = unsafe { *sel.get_unchecked(s) };
            // SAFETY: s < n_slots <= ids.len() by the launch contract; thread
            // s is ids[s]'s only writer.
            unsafe {
                *ids.get_unchecked_mut(s) = if p == crate::hybrid::HOST {
                    n_experts
                } else {
                    p
                };
            }
        }
    }

    /// The wide F32 product (`f32tile.rs`, [`f32_tile_body`]): `w` an F32
    /// weight of `rows` rows of `k` values, `x` `n` columns of `k`; writes
    /// `y[c · rows + r]`, each value bit for bit `q8f32::f32_gemv`'s for its
    /// row and column. `k` a positive multiple of 64 and `w`, `x` 16-byte
    /// aligned (host-checked).
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            rows >= 1,
            n >= 1,
            w.len() >= rows * k,
            x.len() >= n * k,
            y.len() >= rows * n
        )
    )]
    pub fn f32_tile_gemm(
        w: &[f32],
        x: &[f32],
        rows: u32,
        k: u32,
        n: u32,
        mut y: DisjointSlice<f32>,
    ) {
        static mut STAGE: SharedArray<f32, { STAGES * STAGE_FLOATS }, 16> = SharedArray::UNINIT;
        // SAFETY: STAGE is this block's own shared allocation of STAGES ·
        // STAGE_FLOATS values, 16-byte aligned; the raw form reaches the
        // `static mut` without a reference.
        let sh = unsafe { SharedArray::as_raw_mut_ptr(&raw mut STAGE) };
        // SAFETY: every thread of the 256-wide block calls it converged; the
        // host sized the grid, checked k and the alignments; the lengths are
        // the launch contract's.
        unsafe { f32_tile_body(F32Rows(w), x, rows, k, n, &mut y, sh) };
    }

    /// `f32_tile_gemm` over an MXFP8 weight's two planes (`f32tile.rs`,
    /// [`ByteRows`] under `Mxfp8Bytes`): its values decoded as they are staged, so each output
    /// is bit for bit `q8f32::f32_gemv`'s over the dequantized rows. `k` a
    /// positive multiple of 128 and `x` 16-byte aligned (host-checked).
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            rows >= 1,
            n >= 1,
            4 * qs.len() >= rows * k,
            128 * e.len() >= rows * k,
            x.len() >= n * k,
            y.len() >= rows * n
        )
    )]
    pub fn mxfp8_tile_gemm(
        qs: &[u32],
        e: &[u32],
        x: &[f32],
        rows: u32,
        k: u32,
        n: u32,
        mut y: DisjointSlice<f32>,
    ) {
        static mut STAGE: SharedArray<f32, { STAGES * STAGE_FLOATS }, 16> = SharedArray::UNINIT;
        // SAFETY: STAGE is this block's own shared allocation of STAGES ·
        // STAGE_FLOATS values, 16-byte aligned; the raw form reaches the
        // `static mut` without a reference.
        let sh = unsafe { SharedArray::as_raw_mut_ptr(&raw mut STAGE) };
        // SAFETY: every thread of the 256-wide block calls it converged; the
        // host sized the grid, checked k and x's alignment; the planes hold
        // rows · k values by the launch contract (4 a qs word, 128 an e
        // word), the other lengths are the contract's.
        unsafe {
            f32_tile_body(
                ByteRows::<Mxfp8Bytes>::new(qs, e),
                x,
                rows,
                k,
                n,
                &mut y,
                sh,
            )
        };
    }

    /// `mxfp8_tile_gemm` over an MXFP6 weight's planes ([`ByteRows`] under
    /// `Mxfp6Bytes`), the same bits over the same values. `k` a positive
    /// multiple of 512 and `x` 16-byte aligned (host-checked).
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            rows >= 1,
            n >= 1,
            16 * qs.len() >= 3 * rows * k,
            128 * e.len() >= rows * k,
            x.len() >= n * k,
            y.len() >= rows * n
        )
    )]
    pub fn mxfp6_tile_gemm(
        qs: &[u32],
        e: &[u32],
        x: &[f32],
        rows: u32,
        k: u32,
        n: u32,
        mut y: DisjointSlice<f32>,
    ) {
        static mut STAGE: SharedArray<f32, { STAGES * STAGE_FLOATS }, 16> = SharedArray::UNINIT;
        // SAFETY: STAGE is this block's own shared allocation of STAGES ·
        // STAGE_FLOATS values, 16-byte aligned; the raw form reaches the
        // `static mut` without a reference.
        let sh = unsafe { SharedArray::as_raw_mut_ptr(&raw mut STAGE) };
        // SAFETY: every thread of the 256-wide block calls it converged; the
        // host sized the grid, checked k and x's alignment; the planes hold
        // rows · k values by the launch contract, the other lengths are the
        // contract's.
        unsafe {
            f32_tile_body(
                ByteRows::<Mxfp6Bytes>::new(qs, e),
                x,
                rows,
                k,
                n,
                &mut y,
                sh,
            )
        };
    }

    /// `mxfp8_tile_gemm` over an FP8_B128 weight's two planes ([`ByteRows`]
    /// under `Fp8B128Bytes`): each output bit for bit `q8f32::f32_gemv`'s
    /// over the dequantized rows. `k` a positive multiple of 128 and `x`
    /// 16-byte aligned (host-checked).
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            rows >= 1,
            n >= 1,
            4 * qs.len() >= rows * k,
            128 * e.len() >= rows * k,
            x.len() >= n * k,
            y.len() >= rows * n
        )
    )]
    pub fn fp8_b128_tile_gemm(
        qs: &[u32],
        e: &[u32],
        x: &[f32],
        rows: u32,
        k: u32,
        n: u32,
        mut y: DisjointSlice<f32>,
    ) {
        static mut STAGE: SharedArray<f32, { STAGES * STAGE_FLOATS }, 16> = SharedArray::UNINIT;
        // SAFETY: STAGE is this block's own shared allocation of STAGES ·
        // STAGE_FLOATS values, 16-byte aligned; the raw form reaches the
        // `static mut` without a reference.
        let sh = unsafe { SharedArray::as_raw_mut_ptr(&raw mut STAGE) };
        // SAFETY: every thread of the 256-wide block calls it converged; the
        // host sized the grid, checked k and x's alignment; the planes hold
        // rows · k values by the launch contract (4 a qs word, 128 an e
        // word), the other lengths are the contract's.
        unsafe {
            f32_tile_body(
                ByteRows::<Fp8B128Bytes>::new(qs, e),
                x,
                rows,
                k,
                n,
                &mut y,
                sh,
            )
        };
    }

    /// The BF16 form of `n` f32 columns of `k` values (`act32.rs`'s
    /// `enqueue_bf16_cols`): their rounded words and refusal words.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (n >= 1, x.len() >= n * k, 2 * words.len() >= n * k, refused.len() >= n)
    )]
    pub fn bf16_cols(
        x: &[f32],
        k: u32,
        n: u32,
        mut words: DisjointSlice<u32>,
        mut refused: DisjointSlice<u32>,
    ) {
        // SAFETY: the checked launch supplies aligned columns and the spans in
        // the contract.
        unsafe { bf16_cols_body(x, k, n, &mut words, &mut refused) };
    }

    /// `q8f32`'s `bf16_mma_gemm` over activations already rounded to BF16
    /// (`xb` and `refused`, [`bf16_cols`]), with the f32 columns `x` the
    /// replay reads: the same bits.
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
            n >= 1,
            2 * w.len() >= rows * k,
            x.len() >= n * k,
            2 * xb.len() >= n * k,
            refused.len() >= n,
            y.len() >= rows * n
        )
    )]
    pub fn bf16_mma_cols_gemm(
        w: &[u32],
        x: &[f32],
        xb: &[u32],
        refused: &[u32],
        rows: u32,
        k: u32,
        n: u32,
        mut y: DisjointSlice<f32>,
    ) {
        static mut STAGE: SharedArray<f32, { STAGES * STAGE_FLOATS }, 16> = SharedArray::UNINIT;
        // SAFETY: this block's aligned shared allocation, accessed without a reference.
        let sh = unsafe { SharedArray::as_raw_mut_ptr(&raw mut STAGE) };
        let cols = Bf16Cols {
            words: xb,
            refused,
            exact: x,
        };
        // SAFETY: the checked launch supplies 256 converged threads, the grid,
        // aligned weight and activation words and the spans in the contract.
        unsafe { bf16_mma_body(Bf16Rows(w), cols, rows, k, n, &mut y, sh) };
    }

    /// [`bf16_mma_cols_gemm`]'s products as BF16, each value its F32 one
    /// rounded to nearest even (`f32tile.rs`'s `ProductCell`).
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
            n >= 1,
            2 * w.len() >= rows * k,
            x.len() >= n * k,
            2 * xb.len() >= n * k,
            refused.len() >= n,
            y.len() >= rows * n
        )
    )]
    pub fn bf16_mma_cols_gemm_bf16(
        w: &[u32],
        x: &[f32],
        xb: &[u32],
        refused: &[u32],
        rows: u32,
        k: u32,
        n: u32,
        mut y: DisjointSlice<u16>,
    ) {
        static mut STAGE: SharedArray<f32, { STAGES * STAGE_FLOATS }, 16> = SharedArray::UNINIT;
        // SAFETY: this block's aligned shared allocation, accessed without a reference.
        let sh = unsafe { SharedArray::as_raw_mut_ptr(&raw mut STAGE) };
        let cols = Bf16Cols {
            words: xb,
            refused,
            exact: x,
        };
        // SAFETY: 256 converged threads, aligned weight/activation words,
        // and the checked grid and spans required by bf16_mma_body.
        unsafe { bf16_mma_body(Bf16Rows(w), cols, rows, k, n, &mut y, sh) };
    }

    /// BF16 prompt gate projection with a shared gated norm at its store.
    #[allow(clippy::too_many_arguments, reason = "flat kernel ABI")]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            rows >= 128,
            n >= 1,
            2 * w.len() >= rows * k,
            x.len() >= n * k,
            2 * xb.len() >= n * k,
            refused.len() >= n,
            o.len() >= rows * n,
            gain.len() >= 128,
            z.len() >= rows * n,
            y.len() >= rows * n
        )
    )]
    pub fn bf16_mma_norm_gate(
        w: &[u32],
        x: &[f32],
        xb: &[u32],
        refused: &[u32],
        rows: u32,
        k: u32,
        n: u32,
        o: &[f32],
        gain: &[f32],
        eps: f32,
        act: u32,
        fault: FaultSink,
        mut z: DisjointSlice<f32>,
        mut y: DisjointSlice<f32>,
    ) {
        static mut STAGE: SharedArray<f32, { STAGES * STAGE_FLOATS }, 16> = SharedArray::UNINIT;
        // SAFETY: this block's aligned shared allocation, without a reference.
        let sh = unsafe { SharedArray::as_raw_mut_ptr(&raw mut STAGE) };
        let cols = Bf16Cols {
            words: xb,
            refused,
            exact: x,
        };
        let w = Bf16Rows(w);
        // SAFETY: the checked launch gives 256 converged threads and the BF16 MMA
        // grid, rows a multiple of HEAD, k a multiple of 64, 16-byte-aligned w and
        // xb, the contract's spans of w, x, xb, refused, o, gain, z and y, and sh
        // this block's aligned STAGES·STAGE_FLOATS floats.
        unsafe {
            bf16_mma_norm_gate_body(
                w,
                cols,
                rows,
                k,
                n,
                o,
                gain,
                (eps, act),
                fault,
                &mut z,
                &mut y,
                (),
                sh,
            )
        };
    }

    /// Dense prompt product with BF16 operands and F32 accumulation.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            rows >= 1,
            n >= 1,
            4 * qs.len() >= rows * k,
            128 * e.len() >= rows * k,
            x.len() >= n * k,
            y.len() >= rows * n
        )
    )]
    pub fn mxfp8_mma_gemm(
        qs: &[u32],
        e: &[u32],
        x: &[f32],
        rows: u32,
        k: u32,
        n: u32,
        mut y: DisjointSlice<f32>,
    ) {
        static mut STAGE: SharedArray<f32, { STAGES * STAGE_FLOATS }, 16> = SharedArray::UNINIT;
        // SAFETY: this block's aligned shared allocation, accessed without a reference.
        let sh = unsafe { SharedArray::as_raw_mut_ptr(&raw mut STAGE) };
        // SAFETY: the checked launch supplies 256 converged threads, the grid,
        // aligned activations and the weight and output spans in the contract.
        unsafe {
            bf16_mma_body(
                ByteRows::<Mxfp8Bytes>::new(qs, e),
                F32Cols(x),
                rows,
                k,
                n,
                &mut y,
                sh,
            )
        };
    }

    /// `mxfp8_mma_gemm` over an MXFP6 weight's planes, the same bits over the
    /// same values. `k` a positive multiple of 512 (host-checked).
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            rows >= 1,
            n >= 1,
            16 * qs.len() >= 3 * rows * k,
            128 * e.len() >= rows * k,
            x.len() >= n * k,
            y.len() >= rows * n
        )
    )]
    pub fn mxfp6_mma_gemm(
        qs: &[u32],
        e: &[u32],
        x: &[f32],
        rows: u32,
        k: u32,
        n: u32,
        mut y: DisjointSlice<f32>,
    ) {
        static mut STAGE: SharedArray<f32, { STAGES * STAGE_FLOATS }, 16> = SharedArray::UNINIT;
        // SAFETY: this block's aligned shared allocation, accessed without a reference.
        let sh = unsafe { SharedArray::as_raw_mut_ptr(&raw mut STAGE) };
        // SAFETY: the checked launch supplies 256 converged threads, the grid,
        // aligned activations and the weight and output spans in the contract.
        unsafe {
            bf16_mma_body(
                ByteRows::<Mxfp6Bytes>::new(qs, e),
                F32Cols(x),
                rows,
                k,
                n,
                &mut y,
                sh,
            )
        };
    }

    /// Dense prompt product with BF16 operands and F32 accumulation.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            rows >= 1,
            n >= 1,
            4 * qs.len() >= rows * k,
            128 * e.len() >= rows * k,
            x.len() >= n * k,
            y.len() >= rows * n
        )
    )]
    pub fn fp8_b128_mma_gemm(
        qs: &[u32],
        e: &[u32],
        x: &[f32],
        rows: u32,
        k: u32,
        n: u32,
        mut y: DisjointSlice<f32>,
    ) {
        static mut STAGE: SharedArray<f32, { STAGES * STAGE_FLOATS }, 16> = SharedArray::UNINIT;
        // SAFETY: this block's aligned shared allocation, accessed without a reference.
        let sh = unsafe { SharedArray::as_raw_mut_ptr(&raw mut STAGE) };
        // SAFETY: the checked launch supplies 256 converged threads, the grid,
        // aligned activations and the weight and output spans in the contract.
        unsafe {
            bf16_mma_body(
                ByteRows::<Fp8B128Bytes>::new(qs, e),
                F32Cols(x),
                rows,
                k,
                n,
                &mut y,
                sh,
            )
        };
    }

    /// [`swiglu_quant32`] under a gate·up rule of the K-quant family
    /// (`kquant::act`): each value is `apply(act, limit, g, u)` — ik's
    /// clamped SwiGLU at `limit` (`ACT_SWIGLU_CLAMP`), the OAI SwiGLU at
    /// `limit` (`ACT_SWIGLU_OAI`), SiTU at beta `limit` (`ACT_SITU`), the
    /// gate-first clamped SwiGLU at `limit` (`ACT_SWIGLU_GCLAMP`) or
    /// `elem::silu_mul` (`ACT_SILU_MUL`, then `swiglu_quant32`'s bytes) —
    /// quantized by the same body; the contract admits those five codes
    /// alone. A non-finite `g` or `u` refuses its
    /// block and raises [`FaultSite::QuantColumn`] under any rule: a clamp
    /// would carry it to a finite value the quantizer's test cannot see.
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
            act <= 4,
            g.len() >= n_cols * 32 * blocks,
            u.len() >= n_cols * 32 * blocks,
            2 * steps >= blocks,
            q.len() >= n_cols * 16 * steps,
            d.len() >= n_cols * 2 * steps,
            s.len() >= n_cols * 2 * steps
        )
    )]
    pub fn swiglu_act_quant32(
        g: &[f32],
        u: &[f32],
        act: u32,
        limit: f32,
        n_cols: u32,
        blocks: u32,
        groups: u32,
        steps: u32,
        mut q: DisjointSlice<u32>,
        mut d: DisjointSlice<f32>,
        mut s: DisjointSlice<i32>,
        fault: FaultSink,
    ) {
        let grp = thread::index_1d().get() / 32;
        let groups = groups as usize;
        if grp >= n_cols as usize * groups {
            return; // warp-uniform: one warp per block
        }
        let col = grp / groups;
        let gi = grp - col * groups;
        let lane = warp::lane_id() as usize;
        let blocks = blocks as usize;
        let b = (4 * gi + (lane >> 3)).min(blocks - 1);
        let base = col * 32 * blocks + 32 * b + 4 * (lane & 7);
        // SAFETY: b < blocks, so base + 3 < (col + 1)·32·blocks, inside g and
        // u by the launch contract.
        let (gv, uv) = unsafe {
            (
                [
                    *g.get_unchecked(base),
                    *g.get_unchecked(base + 1),
                    *g.get_unchecked(base + 2),
                    *g.get_unchecked(base + 3),
                ],
                [
                    *u.get_unchecked(base),
                    *u.get_unchecked(base + 1),
                    *u.get_unchecked(base + 2),
                    *u.get_unchecked(base + 3),
                ],
            )
        };
        let v = if crate::fault::quad_finite(gv) & crate::fault::quad_finite(uv) {
            [
                apply(act, limit, gv[0], uv[0]),
                apply(act, limit, gv[1], uv[1]),
                apply(act, limit, gv[2], uv[2]),
                apply(act, limit, gv[3], uv[3]),
            ]
        } else {
            [f32::NAN; 4]
        };
        // SAFETY: the warp enters with one (col, gi), col < n_cols and gi <
        // groups = ceil(blocks / 4); the planes' bounds are the launch
        // contract's.
        let refused = unsafe {
            quant32_group(
                v,
                col,
                gi,
                blocks,
                steps as usize,
                lane,
                &mut q,
                &mut d,
                &mut s,
            )
        };
        if refused && lane & 7 == 0 {
            fault.raise(FaultSite::QuantColumn);
        }
    }
}

/// The loaded 32-value family and its enqueue API, each launcher beside its
/// owner's device code (`act32.rs`, `gemm32.rs`, `remap.rs`, `f32tile.rs`).
/// Owns no context and no stream — every enqueue takes the engine stream, so
/// launches order with the rest of the step and are capturable.
pub struct Gemm32Kernels {
    #[cfg(bloomery_nvfp4_mma)]
    pub(super) native: super::nvfp4mma::Kernels,
    pub(super) module: gemm32_kernels::LoadedModule,
    /// The MXFP8 arm's module (`mxfp8gemm.rs`).
    pub(super) mx8: super::mxfp8gemm::Mxfp8GemmKernels,
    /// One wave of `gemm_q8_0p_slab` on the card ([`q8_0p_wave`]).
    pub(super) q8_0p_wave: u32,
    /// The card's SMs.
    pub(super) sms: usize,
    /// A wide Q8_0 stack goes in groups of tiles ([`Gemm32Kernels::load_in_groups`]).
    pub(super) groups: bool,
}

impl Gemm32Kernels {
    /// Load this file's device bundle into `ctx`. Load-time only.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Gemm32Kernels, GpuError> {
        // SAFETY: this package owns the embedded device bundle produced for
        // the module above; every launcher checks its launch contract.
        let module = unsafe { crate::shared_module!(gemm32_kernels, ctx)? };
        let q8_0p_wave = q8_0p_wave(ctx, &module)?;
        Ok(Gemm32Kernels {
            module,
            mx8: super::mxfp8gemm::Mxfp8GemmKernels::load(ctx)?,
            q8_0p_wave,
            sms: ctx.multiprocessor_count()? as usize,
            groups: false,
            #[cfg(bloomery_nvfp4_mma)]
            native: super::nvfp4mma::Kernels::load(ctx)?,
        })
    }

    /// [`Gemm32Kernels::load`] for a caller whose products are of matrices larger than the L2, in the order
    /// of [`GemmKernels::load_in_groups`]: the Q8_0 planes' slab entry with groups by the activations' bytes,
    /// `gemm_q8_0p_slab_raster`, on an integrated device; the common entries on any other. The same bits.
    ///
    /// [`GemmKernels::load_in_groups`]: super::GemmKernels::load_in_groups
    pub fn load_in_groups(ctx: &Arc<CudaContext>) -> Result<Gemm32Kernels, GpuError> {
        Ok(Gemm32Kernels::load(ctx)?.in_groups(crate::reads_once(ctx)?))
    }

    /// The handle with [`Gemm32Kernels::load_in_groups`]'s order named, whatever the device: a gate's or a
    /// bench's.
    #[must_use]
    pub fn in_groups(self, groups: bool) -> Gemm32Kernels {
        Gemm32Kernels { groups, ..self }
    }
}

/// One wave of `gemm_q8_0p_slab` on `ctx`'s card: its SMs times the blocks
/// of the entry one SM holds at a launch's 256 threads, both read from the
/// card. Load-time only.
fn q8_0p_wave(ctx: &CudaContext, module: &gemm32_kernels::LoadedModule) -> Result<u32, GpuError> {
    let cfg = LaunchConfig1D::new(1, GEMM32_THREADS_U32, 0);
    let per_sm = module
        .prepare_gemm_q8_0p_slab(cfg)?
        .function()
        .max_active_blocks_per_multiprocessor(GEMM32_THREADS_U32, 0)?;
    ctx.multiprocessor_count()?
        .checked_mul(per_sm)
        .ok_or_else(|| {
            GpuError::shape(
                "Gemm32Kernels::load",
                "one wave of gemm_q8_0p_slab overflows u32",
            )
        })
}
