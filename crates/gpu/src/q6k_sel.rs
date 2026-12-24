//! Q6_K gemv over expert slots selected on the device: the MoE down
//! projection of a Q6_K expert stack in the decode shape, all `n_slots`
//! routed experts in one launch — the per-slot-column shape of
//! `q4k_gemv_sel`: slot `s` dots the rows of expert `sel[s]` with
//! activation column `s` — and the gate·up of Q6_K stacks (`q6k_gate_up_sel`),
//! the same row walk twice and the activation rule, slot `s` against column
//! `s / slots_per_col`.
//!
//! The per-row body is `q6k_gemv`'s column-0 path verbatim — the same
//! byte-window loads with the 16-bit funnel for a super-block at 2 mod 4,
//! the same dp4a chain, the same `f0 += a · (d8 · d · sc)` accumulation and
//! the same warp reduction — with weight row `r` of expert `sel[slot]` and
//! the activation column `slot`. So slot `s` is bit-identical to `q6k_gemv`
//! run over expert `sel[s]`'s rows against a one-column activation
//! quantized from input column `s`; `gate_qwen3moe_down` pins that. Rows
//! are addressed by byte offset in the stack's word stream, so any
//! super-block count serves, odd ones included (a 768-value row is 630
//! bytes and every other row starts at 2 mod 4).
//!
//! `q6k_gemv_sel_cols` and `q6k_gate_up_sel_cols` serve a run of tokens whose
//! slots can name one expert ([`crate::kquant::cols`]) over this module's walk
//! (`Q6kWalk`): each distinct expert's rows read once a run, each slot's row
//! its slot-local entry's bit for bit.

use crate::cores::{funnel16, half_to_f32, l2_prefetch, q6k_chain, q6k_dequant, q6k_sub_scale};
use crate::fault::{FaultSink, FaultSite, LAYER_NONE};
use crate::hybrid::HOST;
use crate::kquant::act;
use crate::kquant::cols::{
    DOWN_WARP_ROWS, RowWalk, Run, down_cols_body, down_cols_grid, gate_up_cols_body,
};
use crate::kquant::sel::{
    ARENA_PARTS, ARENA_SKIP, GateUpAct, PART_DOWN, SelDownAt, arena_part, down_at_dims,
    gate_up_stream_dims,
};
use crate::tensor::{DeviceTensor, Q8Act};
use crate::{GpuError, launch_u32};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread, warp};
use cuda_host::cuda_module;
use std::sync::Arc;

/// One warp's Q6_K row dot for the stack and arena entries.
/// Expansion keeps the stack entry's instruction order without a second row walk.
///
/// `w` holds the row from byte `row_at` through the word after its last scales
/// window. Column `slot` holds `128 * iters` words in `q` and `2 * n_sb` scales
/// in `d8`, `iters = ceil(n_sb / 2)`, and all 32 lanes call the expansion.
macro_rules! q6k_sel_row_dot {
    ($w:ident, $row_at:expr, $q:ident, $d8:ident, $n_sb:ident, $iters:ident, $slot:ident, $lane:ident) => {{
        let q_col = 128 * $iters as usize;
        let d8_col = 2 * $n_sb;
        let q0c = q_col * $slot;
        let d0c = d8_col * $slot;

        let w16 = $lane & 15;
        let half = $lane >> 4;
        let qlok = 16 * (w16 & 3);
        let qhok = 16 * (w16 & 1);
        let nib_sh = ((w16 >> 2) & 1) as u32 * 4;
        let hib_sh = 2 * ((w16 >> 1) as u32 & 3);

        let mut f0 = 0.0f32;
        let mut it: u32 = 0;
        while it < $iters {
            let sbp = ((it << 1) | half as u32) as usize;
            if sbp < $n_sb {
                let base = ($row_at) + sbp * 210;
                let par = (base >> 1) & 1;

                let lk = (base + 64 * (w16 >> 3) + qlok) >> 2;
                // SAFETY: the window lies in the row's bytes, which `w` holds
                // by the caller's contract; the floored word index of a window
                // stays inside the row's words, as in q6k_gemv.
                let (l0, l1, l2, l3, l4) = unsafe {
                    (
                        crate::cores::ldcs($w, lk),
                        crate::cores::ldcs($w, lk + 1),
                        crate::cores::ldcs($w, lk + 2),
                        crate::cores::ldcs($w, lk + 3),
                        crate::cores::ldcs($w, lk + 4),
                    )
                };
                let ql0 = if par == 0 { l0 } else { funnel16(l0, l1) };
                let ql1 = if par == 0 { l1 } else { funnel16(l1, l2) };
                let ql2 = if par == 0 { l2 } else { funnel16(l2, l3) };
                let ql3 = if par == 0 { l3 } else { funnel16(l3, l4) };

                let hk = (base + 128 + 32 * (w16 >> 3) + qhok) >> 2;
                // SAFETY: the same row bounds as the ql window.
                let (h0, h1, h2, h3, h4) = unsafe {
                    (
                        crate::cores::ldcs($w, hk),
                        crate::cores::ldcs($w, hk + 1),
                        crate::cores::ldcs($w, hk + 2),
                        crate::cores::ldcs($w, hk + 3),
                        crate::cores::ldcs($w, hk + 4),
                    )
                };
                let qh0 = if par == 0 { h0 } else { funnel16(h0, h1) };
                let qh1 = if par == 0 { h1 } else { funnel16(h1, h2) };
                let qh2 = if par == 0 { h2 } else { funnel16(h2, h3) };
                let qh3 = if par == 0 { h3 } else { funnel16(h3, h4) };

                let ak = (base + 192) >> 2;
                // SAFETY: ak + 4 is at most the word after the row's last
                // super-block's scales window, which `w` holds by the caller's
                // contract.
                let (a0, a1, a2, a3, a4) = unsafe {
                    (
                        crate::cores::ldcs($w, ak),
                        crate::cores::ldcs($w, ak + 1),
                        crate::cores::ldcs($w, ak + 2),
                        crate::cores::ldcs($w, ak + 3),
                        crate::cores::ldcs($w, ak + 4),
                    )
                };
                let (sw0, sw1, sw2, sw3, d_bits) = if par == 0 {
                    (a0, a1, a2, a3, (a4 & 0xffff) as u16)
                } else {
                    (
                        funnel16(a0, a1),
                        funnel16(a1, a2),
                        funnel16(a2, a3),
                        funnel16(a3, a4),
                        (a4 >> 16) as u16,
                    )
                };
                let sc = q6k_sub_scale(&[sw0, sw1, sw2, sw3], w16);
                let drow = half_to_f32(d_bits);
                let vi = [
                    q6k_dequant(ql0, qh0, nib_sh, hib_sh),
                    q6k_dequant(ql1, qh1, nib_sh, hib_sh),
                    q6k_dequant(ql2, qh2, nib_sh, hib_sh),
                    q6k_dequant(ql3, qh3, nib_sh, hib_sh),
                ];
                let qb = q0c + 128 * it as usize + $lane;
                let d8b = d0c + 2 * sbp + (w16 >> 3);
                // SAFETY: qb + 99 < q0c + q_col — this lane's four q8 words
                // are inside column `slot`'s q_col words, slot < n_slots; d8b
                // < d0c + d8_col by the sbp guard.
                let (q0, q1, q2, q3, e0) = unsafe {
                    (
                        *$q.get_unchecked(qb),
                        *$q.get_unchecked(qb + 32),
                        *$q.get_unchecked(qb + 64),
                        *$q.get_unchecked(qb + 96),
                        *$d8.get_unchecked(d8b),
                    )
                };
                let a = q6k_chain(&vi, &[q0, q1, q2, q3]);
                f0 += (a as f32) * (e0 * drow * sc as f32);
            }
            it += 1;
        }
        warp::reduce_sum_f32(f0)
    }};
}

/// The q6 and d8 planes of a `Q8Act` of `n_sb` super-blocks a column under this
/// module's walk, `iters = ceil(n_sb / 2)`.
struct Q6kWalk<'a> {
    q: &'a [u32],
    d8: &'a [f32],
    n_sb: usize,
    iters: u32,
}

impl RowWalk for Q6kWalk<'_> {
    #[inline(always)]
    fn row_bytes(&self) -> usize {
        210 * self.n_sb
    }

    #[inline(always)]
    unsafe fn dot(&self, w: &[u32], row: usize, col: usize, lane: usize) -> f32 {
        let (q, d8, n_sb, iters) = (self.q, self.d8, self.n_sb, self.iters);
        // SAFETY: the row lies inside `w` and column `col` inside the planes
        // by this fn's contract, iters is the struct's, and all 32 lanes are
        // here.
        q6k_sel_row_dot!(w, row * 210 * n_sb, q, d8, n_sb, iters, col, lane)
    }
}

#[cuda_module]
mod q6k_sel_kernels {
    use super::*;

    /// Q6_K gemv over expert slots selected on the device: one warp per
    /// output row, eight rows per 256-thread block; thread row `n = slot ·
    /// rows_per_expert + r` stores `y[n]` from weight row `sel[slot] ·
    /// rows_per_expert + r` (`210 · n_sb` bytes at byte `row · 210 · n_sb` of
    /// the stack) against q8_1 column `slot` in the q6 permutation. An id
    /// `>= n_experts` returns the slot's warps before their first weight
    /// load (warp-uniform), leaving that slot of `y` untouched; one that is
    /// not [`HOST`] (a slot the host tier serves, skipped by contract)
    /// raises [`FaultSite::ExpertId`] on `fault` first.
    ///
    /// The stack, prefetched stack and arena entries expand [`q6k_sel_row_dot`]
    /// for the same row walk.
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
            4 * w.len() >= n_experts * rows_per_expert * 210 * n_sb,
            q.len() >= n_slots * 128 * iters,
            d8.len() >= n_slots * 2 * n_sb,
            sel.len() >= n_slots,
            y.len() >= n_slots * rows_per_expert
        )
    )]
    pub fn q6k_gemv_sel(
        w: &[u32],
        q: &[u32],
        d8: &[f32],
        sel: &[u32],
        n_experts: u32,
        rows_per_expert: u32,
        n_slots: u32,
        n_sb: u32,
        iters: u32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get() % 256;
        let row = (thread::index_1d().get() / 256) * 8 + t / 32;
        if row >= n_slots as usize * rows_per_expert as usize {
            return;
        }
        let slot = row / rows_per_expert as usize;
        // SAFETY: slot < n_slots <= sel.len() by the launch contract; the
        // load is warp-uniform (all 32 lanes share `row`, hence `slot`).
        let id = unsafe { *sel.get_unchecked(slot) };
        let lane = warp::lane_id() as usize;
        if id >= n_experts {
            if id != HOST && lane == 0 {
                fault.raise(FaultSite::ExpertId);
            }
            return;
        }
        let row_abs = id as usize * rows_per_expert as usize + row % rows_per_expert as usize;
        let n_sb = n_sb as usize;
        let row_bytes = 210 * n_sb;
        // SAFETY: row_abs bounds the weight row and slot bounds q and d8
        // by the launch contract; the returns above are warp-uniform.
        let s0 = q6k_sel_row_dot!(w, row_abs * row_bytes, q, d8, n_sb, iters, slot, lane);
        if lane == 0 {
            // SAFETY: row < n_slots·rows_per_expert <= y.len() by the launch
            // contract; only lane 0 of the warp writes y[row].
            unsafe {
                *y.get_unchecked_mut(row) = s0;
            }
        }
    }

    /// `q6k_gemv_sel` with the warp's row asked of L2 first ([`l2_prefetch`]):
    /// the entry an integrated device launches. Its row walk is
    /// [`q6k_sel_row_dot`], `q6k_gemv_sel`'s body.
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
            4 * w.len() >= n_experts * rows_per_expert * 210 * n_sb,
            q.len() >= n_slots * 128 * iters,
            d8.len() >= n_slots * 2 * n_sb,
            sel.len() >= n_slots,
            y.len() >= n_slots * rows_per_expert
        )
    )]
    pub fn q6k_gemv_sel_prefetch(
        w: &[u32],
        q: &[u32],
        d8: &[f32],
        sel: &[u32],
        n_experts: u32,
        rows_per_expert: u32,
        n_slots: u32,
        n_sb: u32,
        iters: u32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get() % 256;
        let row = (thread::index_1d().get() / 256) * 8 + t / 32;
        if row >= n_slots as usize * rows_per_expert as usize {
            return;
        }
        let slot = row / rows_per_expert as usize;
        // SAFETY: slot < n_slots <= sel.len() by the launch contract; the
        // load is warp-uniform (all 32 lanes share `row`, hence `slot`).
        let id = unsafe { *sel.get_unchecked(slot) };
        let lane = warp::lane_id() as usize;
        if id >= n_experts {
            if id != HOST && lane == 0 {
                fault.raise(FaultSite::ExpertId);
            }
            return;
        }
        let row_abs = id as usize * rows_per_expert as usize + row % rows_per_expert as usize;
        let n_sb = n_sb as usize;
        let row_bytes = 210 * n_sb;
        l2_prefetch(w, row_abs * row_bytes, row_bytes, lane);
        // SAFETY: row_abs < n_experts·rows_per_expert, so the launch
        // contract's 4·w.len() covers the row's 210·n_sb bytes and the
        // stack's final word; slot < n_slots bounds q and d8 by the same
        // contract; the host passes iters = ceil(n_sb/2); the returns above
        // are warp-uniform, so all 32 lanes are here.
        let s0 = q6k_sel_row_dot!(w, row_abs * row_bytes, q, d8, n_sb, iters, slot, lane);
        if lane == 0 {
            // SAFETY: row < n_slots·rows_per_expert <= y.len() by the launch
            // contract; only lane 0 of the warp writes y[row].
            unsafe {
                *y.get_unchecked_mut(row) = s0;
            }
        }
    }

    /// Q6_K gate·up over expert slots selected on the device: one warp per
    /// output row, eight rows per 256-thread block; thread row `n = slot ·
    /// rows_per_expert + r` stores `h[n]`, the activation rule `act` over the
    /// dots of weight row `sel[slot] · rows_per_expert + r` of the gate and of
    /// the up stack (`210 · n_sb` bytes at byte `row · 210 · n_sb` of each)
    /// against q8_1 column `slot / slots_per_col` in the q6 permutation. Each
    /// dot is [`q6k_sel_row_dot`], `q6k_gemv_sel`'s row walk, so the sums are
    /// the down launch's of the same column bit for bit. An id `>= n_experts`
    /// returns the slot's warps before their first weight load (warp-uniform);
    /// one that is not [`HOST`] (a slot the host tier serves, skipped by
    /// contract) raises [`FaultSite::ExpertId`] on `fault` first and writes NaN
    /// into its rows, as the common leg's other gate·up entries. `m_cols` only
    /// bounds the activation in the launch contract.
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
            4 * wg.len() >= n_experts * rows_per_expert * 210 * n_sb,
            4 * wu.len() >= n_experts * rows_per_expert * 210 * n_sb,
            slots_per_col >= 1,
            n_slots <= m_cols * slots_per_col,
            q.len() >= m_cols * 128 * iters,
            d8.len() >= m_cols * 2 * n_sb,
            sel.len() >= n_slots,
            h.len() >= n_slots * rows_per_expert
        )
    )]
    pub fn q6k_gate_up_sel(
        wg: &[u32],
        wu: &[u32],
        q: &[u32],
        d8: &[f32],
        sel: &[u32],
        n_experts: u32,
        rows_per_expert: u32,
        n_slots: u32,
        m_cols: u32,
        slots_per_col: u32,
        n_sb: u32,
        iters: u32,
        act: u32,
        limit: f32,
        fault: FaultSink,
        mut h: DisjointSlice<f32>,
    ) {
        let _ = m_cols;
        let t = thread::index_1d().get() % 256;
        let row = (thread::index_1d().get() / 256) * 8 + t / 32;
        if row >= n_slots as usize * rows_per_expert as usize {
            return;
        }
        let slot = row / rows_per_expert as usize;
        // SAFETY: slot < n_slots <= sel.len() by the launch contract; the
        // load is warp-uniform (all 32 lanes share `row`, hence `slot`).
        let id = unsafe { *sel.get_unchecked(slot) };
        let lane = warp::lane_id() as usize;
        if id >= n_experts {
            if id != HOST && lane == 0 {
                fault.raise(FaultSite::ExpertId);
                // SAFETY: row < n_slots·rows_per_expert <= h.len() by the
                // launch contract; only lane 0 of the warp writes h[row].
                unsafe { *h.get_unchecked_mut(row) = f32::NAN };
            }
            return;
        }
        let row_abs = id as usize * rows_per_expert as usize + row % rows_per_expert as usize;
        let col = slot / slots_per_col as usize;
        let n_sb = n_sb as usize;
        let row_at = row_abs * 210 * n_sb;
        // SAFETY: row_abs bounds both stacks' row by the launch contract and
        // col < m_cols bounds q and d8 (slot < n_slots <= m_cols ·
        // slots_per_col); the host passes iters = ceil(n_sb/2); the returns
        // above are warp-uniform, so all 32 lanes are here.
        let g = q6k_sel_row_dot!(wg, row_at, q, d8, n_sb, iters, col, lane);
        let u = q6k_sel_row_dot!(wu, row_at, q, d8, n_sb, iters, col, lane);
        if lane == 0 {
            // SAFETY: row < n_slots·rows_per_expert <= h.len() by the launch
            // contract; only lane 0 of the warp writes h[row].
            unsafe {
                *h.get_unchecked_mut(row) = act::apply_checked(act, limit, g, u, fault);
            }
        }
    }

    /// [`q6k_gemv_sel`] over a run whose slots can name one expert (module
    /// doc, [`down_cols_body`]): a warp takes `warp_rows` rows of a slot, and
    /// returns when an earlier slot names the slot's expert. `ahead` asks L2
    /// for the warp's rows first ([`l2_prefetch`]).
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
            4 * w.len() >= n_experts * rows_per_expert * 210 * n_sb,
            q.len() >= n_slots * 128 * iters,
            d8.len() >= n_slots * 2 * n_sb,
            sel.len() >= n_slots,
            y.len() >= n_slots * rows_per_expert,
            warp_rows >= 1,
            rows_per_expert == slot_warps * warp_rows
        )
    )]
    pub fn q6k_gemv_sel_cols(
        w: &[u32],
        q: &[u32],
        d8: &[f32],
        sel: &[u32],
        n_experts: u32,
        rows_per_expert: u32,
        n_slots: u32,
        n_sb: u32,
        iters: u32,
        slot_warps: u32,
        warp_rows: u32,
        ahead: u32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get() % 256;
        let at = (thread::index_1d().get() / 256) * 8 + t / 32;
        let walk = Q6kWalk {
            q,
            d8,
            n_sb: n_sb as usize,
            iters,
        };
        let run = Run {
            sel,
            n_experts,
            rows_per_expert,
            n_slots,
            ahead: ahead != 0,
            fault,
        };
        // SAFETY: the launch contract is the body's; the host passes iters =
        // ceil(n_sb/2).
        unsafe { down_cols_body(&walk, w, &run, (at, slot_warps, warp_rows), &mut y) };
    }

    /// [`q6k_gate_up_sel`] over a run whose slots can name one expert (module
    /// doc): as [`q6k_gemv_sel_cols`], slot `s` against column `s /
    /// slots_per_col` of both stacks. An id past the stack writes NaN to its
    /// slot's rows.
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
            4 * wg.len() >= n_experts * rows_per_expert * 210 * n_sb,
            4 * wu.len() >= n_experts * rows_per_expert * 210 * n_sb,
            slots_per_col >= 1,
            n_slots <= m_cols * slots_per_col,
            q.len() >= m_cols * 128 * iters,
            d8.len() >= m_cols * 2 * n_sb,
            sel.len() >= n_slots,
            h.len() >= n_slots * rows_per_expert
        )
    )]
    pub fn q6k_gate_up_sel_cols(
        wg: &[u32],
        wu: &[u32],
        q: &[u32],
        d8: &[f32],
        sel: &[u32],
        n_experts: u32,
        rows_per_expert: u32,
        n_slots: u32,
        m_cols: u32,
        slots_per_col: u32,
        n_sb: u32,
        iters: u32,
        act: u32,
        limit: f32,
        ahead: u32,
        fault: FaultSink,
        mut h: DisjointSlice<f32>,
    ) {
        let _ = m_cols;
        let t = thread::index_1d().get() % 256;
        let row = (thread::index_1d().get() / 256) * 8 + t / 32;
        if row >= n_slots as usize * rows_per_expert as usize {
            return;
        }
        let walk = Q6kWalk {
            q,
            d8,
            n_sb: n_sb as usize,
            iters,
        };
        let run = Run {
            sel,
            n_experts,
            rows_per_expert,
            n_slots,
            ahead: ahead != 0,
            fault,
        };
        // SAFETY: the launch contract is the body's; the host passes iters =
        // ceil(n_sb/2) and one of Act::code's codes; the return above is
        // warp-uniform and keeps row in range.
        unsafe {
            gate_up_cols_body(
                &walk,
                (wg, wu),
                &run,
                slots_per_col,
                (act, limit),
                row,
                &mut h,
            );
        }
    }

    /// The Q6_K down arena entry: [`q6k_gemv_sel`] with slot `slot`'s
    /// expert read from its down part in `arena` (word
    /// `offs[slot · ARENA_PARTS + PART_DOWN]`, the expert's rows as its file
    /// holds them) instead of from the stack by id; row `r` of the part is
    /// the expert's row `r`, so the same bytes give the same bits. The part
    /// starts on a word, so a super-block's byte parity is the stack's. A
    /// slot marked [`ARENA_SKIP`] is left alone; a part that does not lie
    /// inside the arena raises [`FaultSite::ExpertId`] on `fault` before any
    /// weight load and leaves the slot of `y` untouched. Its row walk is
    /// [`q6k_sel_row_dot`], as `q6k_gemv_sel_prefetch`'s.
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
            offs.len() >= n_slots * 3,
            q.len() >= n_slots * 128 * iters,
            d8.len() >= n_slots * 2 * n_sb,
            y.len() >= n_slots * rows_per_expert
        )
    )]
    pub fn q6k_gemv_sel_at(
        arena: &[u32],
        offs: &[u64],
        q: &[u32],
        d8: &[f32],
        rows_per_expert: u32,
        n_slots: u32,
        n_sb: u32,
        iters: u32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get() % 256;
        let row = (thread::index_1d().get() / 256) * 8 + t / 32;
        if row >= n_slots as usize * rows_per_expert as usize {
            return;
        }
        let slot = row / rows_per_expert as usize;
        // SAFETY: slot < n_slots, so the index is inside offs by the launch
        // contract (3 = ARENA_PARTS); the load is warp-uniform (all 32 lanes
        // share `row`, hence `slot`).
        let off = unsafe { *offs.get_unchecked(slot * ARENA_PARTS + PART_DOWN) };
        let lane = warp::lane_id() as usize;
        if off == ARENA_SKIP {
            return;
        }
        let n_sb = n_sb as usize;
        let row_bytes = 210 * n_sb;
        let Some(w) = arena_part(
            arena,
            off,
            (rows_per_expert as usize * row_bytes).div_ceil(4),
        ) else {
            if lane == 0 {
                fault.raise(FaultSite::ExpertId);
            }
            return;
        };
        let row_abs = row % rows_per_expert as usize;
        // SAFETY: row_abs < rows_per_expert, so `arena_part`'s words (every
        // row's 210·n_sb bytes, rounded up to a word) hold the row; slot <
        // n_slots bounds q and d8 by the launch contract; the host passes
        // iters = ceil(n_sb/2); the returns above are warp-uniform, so all
        // 32 lanes are here.
        let s0 = q6k_sel_row_dot!(w, row_abs * row_bytes, q, d8, n_sb, iters, slot, lane);
        if lane == 0 {
            // SAFETY: row < n_slots·rows_per_expert <= y.len() by the launch
            // contract; only lane 0 of the warp writes y[row].
            unsafe {
                *y.get_unchecked_mut(row) = s0;
            }
        }
    }
}

/// The loaded Q6_K expert-select module. Owns no stream: each enqueue takes
/// the engine stream.
pub struct Q6kSelKernels {
    module: q6k_sel_kernels::LoadedModule,
    /// The fault word of the `Gpu` that owns the context.
    fault: Arc<DeviceBuffer<u32>>,
    /// [`crate::row_prefetch`] of the context's device.
    row_prefetch: bool,
}

impl Q6kSelKernels {
    /// Load this file's device bundle into `ctx`, raising into `word`, the
    /// fault word of the `Gpu` that owns `ctx` ([`crate::Gpu::fault_word`]);
    /// a word of another context is refused. Load-time only.
    pub fn load(
        ctx: &Arc<CudaContext>,
        word: &Arc<DeviceBuffer<u32>>,
    ) -> Result<Q6kSelKernels, GpuError> {
        let fault = crate::module_fault_word(ctx, word, "Q6kSelKernels::load")?;
        // SAFETY: this package owns the embedded device bundle produced for
        // the module above; the launcher checks its launch contract.
        let module = unsafe { crate::shared_module!(q6k_sel_kernels, ctx)? };
        Ok(Q6kSelKernels {
            module,
            fault,
            row_prefetch: crate::row_prefetch(ctx)?,
        })
    }

    /// Enqueue the device-indirect MoE down projection for a Q6_K expert
    /// stack: slot `s` writes `y[s·rows_per_expert ..][..rows_per_expert]`
    /// as expert `sel[s]`'s rows against `act` column `s`. `w` is the whole
    /// stack as its byte stream in u32 words (`w.rows()` rows, a positive
    /// multiple of `rows_per_expert`, row `r` at byte `r · 210 · n_sb`, the
    /// tail zero-padded); `act` holds at least `n_slots` columns: column `s`
    /// is read for `s < n_slots`, so a cap-sized activation serves a smaller
    /// batch. An id
    /// `>= n_experts` leaves its slot of `y` untouched, and one that is not
    /// [`HOST`] raises [`FaultSite::ExpertId`] on the owning `Gpu`'s fault
    /// word as an unlabelled launch ([`LAYER_NONE`]: the launcher knows no
    /// layer). Asynchronous, allocation-free, capturable.
    #[allow(
        clippy::too_many_arguments,
        reason = "host launcher, the shape of enqueue_gemv_q4k_sel"
    )]
    pub fn enqueue_gemv_q6k_sel(
        &self,
        stream: &CudaStream,
        w: &DeviceTensor<u32>,
        act: &Q8Act,
        sel: &DeviceBuffer<u32>,
        n_slots: usize,
        rows_per_expert: usize,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        self.enqueue_down(stream, (w, act, sel), n_slots, rows_per_expert, false, y)
    }

    /// [`Self::enqueue_gemv_q6k_sel`] over a run whose slots can name one
    /// expert (`q6k_gemv_sel_cols`, module doc): the same rows bit for bit,
    /// each distinct expert's weights read once, with the same refusals.
    #[allow(
        clippy::too_many_arguments,
        reason = "host launcher, the shape of enqueue_gemv_q4k_sel"
    )]
    pub fn enqueue_gemv_q6k_sel_cols(
        &self,
        stream: &CudaStream,
        w: &DeviceTensor<u32>,
        act: &Q8Act,
        sel: &DeviceBuffer<u32>,
        n_slots: usize,
        rows_per_expert: usize,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        self.enqueue_down(stream, (w, act, sel), n_slots, rows_per_expert, true, y)
    }

    /// The down launch over `(w, act, sel)`, slot-local or, under `cols`, each
    /// distinct expert once a run.
    fn enqueue_down(
        &self,
        stream: &CudaStream,
        (w, act, sel): (&DeviceTensor<u32>, &Q8Act, &DeviceBuffer<u32>),
        n_slots: usize,
        rows_per_expert: usize,
        cols: bool,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = if cols {
            "enqueue_gemv_q6k_sel_cols"
        } else {
            "enqueue_gemv_q6k_sel"
        };
        let n_sb = act.n_sb();
        if act.m() < n_slots {
            return Err(GpuError::shape(
                what,
                format!(
                    "an activation column per slot: act.m() = {} must be at least n_slots = {n_slots}",
                    act.m()
                ),
            ));
        }
        if rows_per_expert == 0 || !w.rows().is_multiple_of(rows_per_expert) {
            return Err(GpuError::shape(
                what,
                format!(
                    "w.rows() {} must be a positive multiple of rows_per_expert {rows_per_expert}",
                    w.rows()
                ),
            ));
        }
        // The widest reach is the scales window of the last row's last
        // super-block: its fifth word holds the super-block's `d`, the
        // stream's last bytes, so the stream's own words suffice.
        let need = (w.rows() * 210 * n_sb).div_ceil(4);
        if w.buf().len() < need {
            return Err(GpuError::shape(
                what,
                format!(
                    "{} rows of 210*{n_sb} bytes need {need} words, got {}",
                    w.rows(),
                    w.buf().len()
                ),
            ));
        }
        if n_slots == 0 || sel.len() < n_slots {
            return Err(GpuError::shape(
                what,
                format!(
                    "need n_slots >= 1 and sel.len() >= n_slots, got n_slots {n_slots} \
                     sel.len() {}",
                    sel.len()
                ),
            ));
        }
        if y.len() < n_slots * rows_per_expert {
            return Err(GpuError::shape(
                what,
                format!(
                    "y.len() {} < n_slots*rows_per_expert = {}",
                    y.len(),
                    n_slots * rows_per_expert
                ),
            ));
        }
        let (grid, slot_warps) = if cols {
            down_cols_grid(what, n_slots, rows_per_expert)?
        } else {
            let grid = (n_slots * rows_per_expert).div_ceil(8);
            (launch_u32(what, "grid", grid)?, 0)
        };
        let n_experts = launch_u32(what, "n_experts", w.rows() / rows_per_expert)?;
        let rows_per_expert = launch_u32(what, "rows_per_expert", rows_per_expert)?;
        let n_slots = launch_u32(what, "n_slots", n_slots)?;
        let n_sb = launch_u32(what, "n_sb", n_sb)?;
        if cols {
            let prep = self
                .module
                .prepare_q6k_gemv_sel_cols(LaunchConfig1D::new(grid, 256, 0))?;
            self.module.q6k_gemv_sel_cols(
                stream,
                &prep,
                w.buf(),
                &act.q6,
                &act.d8,
                sel,
                n_experts,
                rows_per_expert,
                n_slots,
                n_sb,
                n_sb.div_ceil(2),
                slot_warps,
                DOWN_WARP_ROWS,
                u32::from(self.row_prefetch),
                crate::sink_over(&self.fault, LAYER_NONE),
                y,
            )?;
        } else if self.row_prefetch {
            let prep = self
                .module
                .prepare_q6k_gemv_sel_prefetch(LaunchConfig1D::new(grid, 256, 0))?;
            self.module.q6k_gemv_sel_prefetch(
                stream,
                &prep,
                w.buf(),
                &act.q6,
                &act.d8,
                sel,
                n_experts,
                rows_per_expert,
                n_slots,
                n_sb,
                n_sb.div_ceil(2),
                crate::sink_over(&self.fault, LAYER_NONE),
                y,
            )?;
        } else {
            let prep = self
                .module
                .prepare_q6k_gemv_sel(LaunchConfig1D::new(grid, 256, 0))?;
            self.module.q6k_gemv_sel(
                stream,
                &prep,
                w.buf(),
                &act.q6,
                &act.d8,
                sel,
                n_experts,
                rows_per_expert,
                n_slots,
                n_sb,
                n_sb.div_ceil(2),
                crate::sink_over(&self.fault, LAYER_NONE),
                y,
            )?;
        }
        Ok(())
    }

    /// Enqueue the device-indirect MoE gate·up for Q6_K expert stacks
    /// (`q6k_gate_up_sel`): slot `s` writes `h[s·rows_per_expert ..][..
    /// rows_per_expert]`, `a.rule` over expert `sel[s]`'s rows of the gate and
    /// up stacks against `a.act` column `s / slots_per_col`. The stacks are
    /// the byte streams [`Self::enqueue_gemv_q6k_sel`] reads, both of one
    /// shape; `a.act` holds at least `ceil(n_slots / slots_per_col)` columns.
    /// An id `>= n_experts` writes nothing, and one that is not [`HOST`] raises
    /// [`FaultSite::ExpertId`] on `fault` and writes NaN into its rows.
    /// Asynchronous, allocation-free, capturable.
    pub fn enqueue_gate_up(
        &self,
        stream: &CudaStream,
        a: &GateUpAct<'_>,
        fault: FaultSink,
        h: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        self.launch_gate_up(stream, a, false, fault, h)
    }

    /// [`Self::enqueue_gate_up`] over a run whose slots can name one expert
    /// (`q6k_gate_up_sel_cols`, module doc): the same rows bit for bit, each
    /// distinct expert's weights read once, with the same refusals.
    pub fn enqueue_gate_up_cols(
        &self,
        stream: &CudaStream,
        a: &GateUpAct<'_>,
        fault: FaultSink,
        h: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        self.launch_gate_up(stream, a, true, fault, h)
    }

    /// The gate·up launch of `a`, slot-local or, under `cols`, each distinct
    /// expert once a run.
    fn launch_gate_up(
        &self,
        stream: &CudaStream,
        a: &GateUpAct<'_>,
        cols: bool,
        fault: FaultSink,
        h: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = if cols {
            "enqueue_gate_up_q6k_cols"
        } else {
            "enqueue_gate_up_q6k"
        };
        let d = gate_up_stream_dims(what, 210, a, h.len())?;
        let iters = launch_u32(what, "iters", a.act.n_sb().div_ceil(2))?;
        let cfg = LaunchConfig1D::new(d.grid, 256, 0);
        let (wg, wu, q, d8) = (a.wg.buf(), a.wu.buf(), &a.act.q6, &a.act.d8);
        if cols {
            let prep = self.module.prepare_q6k_gate_up_sel_cols(cfg)?;
            self.module.q6k_gate_up_sel_cols(
                stream,
                &prep,
                wg,
                wu,
                q,
                d8,
                a.sel,
                d.n_experts,
                d.rows_per_expert,
                d.n_slots,
                d.m_cols,
                d.slots_per_col,
                d.n_sb,
                iters,
                d.act,
                d.limit,
                u32::from(self.row_prefetch),
                fault,
                h,
            )?;
        } else {
            let prep = self.module.prepare_q6k_gate_up_sel(cfg)?;
            self.module.q6k_gate_up_sel(
                stream,
                &prep,
                wg,
                wu,
                q,
                d8,
                a.sel,
                d.n_experts,
                d.rows_per_expert,
                d.n_slots,
                d.m_cols,
                d.slots_per_col,
                d.n_sb,
                iters,
                d.act,
                d.limit,
                fault,
                h,
            )?;
        }
        Ok(())
    }

    /// Enqueue the Q6_K down arena entry (`q6k_gemv_sel_at`): as
    /// [`Self::enqueue_gemv_q6k_sel`], slot `s`'s expert the down part at its
    /// offset in `a.arena` (`kquant::sel`'s table; a slot marked
    /// [`ARENA_SKIP`] is left alone and a part past the arena raises
    /// [`FaultSite::ExpertId`] on `fault`). Asynchronous, allocation-free,
    /// capturable.
    pub fn enqueue_gemv_q6k_sel_at(
        &self,
        stream: &CudaStream,
        a: &SelDownAt<'_>,
        fault: FaultSink,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let d = down_at_dims("enqueue_gemv_q6k_sel_at", a, y.len())?;
        let prep = self
            .module
            .prepare_q6k_gemv_sel_at(LaunchConfig1D::new(d.grid, 256, 0))?;
        self.module.q6k_gemv_sel_at(
            stream,
            &prep,
            a.arena,
            a.offs,
            &a.act.q6,
            &a.act.d8,
            d.rows_per_expert,
            d.n_slots,
            d.n_sb,
            d.n_sb.div_ceil(2),
            fault,
            y,
        )?;
        Ok(())
    }
}
