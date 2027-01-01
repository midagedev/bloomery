//! Qwen3.8's own element kernels, the ones no other body launches: the Q8_0,
//! BF16 and NVFP4 embedding rows, the attention output under its sigmoid gate in f32,
//! and the shared expert's gated sum, alone or with the card's routed slots'
//! sum.
//!
//! - [`q38_kernels::embed_rows_q8_0`] — one thread per value: row `ids[t]`
//!   of the Q8_0 table in the q8f32 planes (`crate::weights::q8_0_planes`),
//!   each value `f32(code) · f32(d)` as ggml's `dequantize_row_q8_0` makes it
//!   (one product of an 8-bit and an 11-bit significand: exact), and row
//!   `t`'s position `pos0[0] + first + t` and live key count one more.
//! - [`q38_kernels::embed_rows_bf16`] — the same over a BF16 table in its
//!   words (`DevWeight::Bf16`), each value widened to f32 (exact).
//! - [`q38_kernels::embed_rows_nvfp4`] — the same over an NVFP4 table in its
//!   planes (`DevWeight::Nvfp4`): each value the code's doubled E2M1 value times its
//!   sub-block's `ue4m3(d) / 2` (exact: a 4-bit significand times a 4-bit one) times the
//!   tensor's F32 scale, one rounding, the bits of the host's `scale · dequant_row`.
//!   [`Q38Kernels::enqueue_embed_lookup`] picks between these three and the
//!   K-quant and Q5_0 rows' lookups (`crate::elem`) by the resident table's form.
//! - [`q38_kernels::gqa_out_gate_f32`] — one thread per value: `attn ·
//!   σ(gate)`, the gate at `[q | gate]`'s head stride, `σ` the Qwen3.6 gated
//!   quantizer's (`route_core::sigmoid`); the output projection reads the f32
//!   product (its weights are Q8_0 with f32 activations).
//! - [`q38_kernels::q38_shared_add`] — one thread per value: `hsum + sh · w`,
//!   the shared expert's output times its gate weight (the router's last slot)
//!   rounded, then added to the host tier's routed sum and rounded — ggml's
//!   MUL then ADD, each an explicit round-to-nearest intrinsic so the device
//!   build does not contract them into one fused multiply-add.
//! - [`q38_kernels::q38_card_shared_add`] — `q38_shared_add` with the card
//!   sum: `(hsum + acc) + sh · w`, the host's sum, then the card's, then the
//!   shared expert's rounded product, each step rounded.
//! - [`q38_kernels::q38_card_tier_shared_add`] — the join of a layer an
//!   expert tier holds experts of, after the wait: the sum of
//!   `crate::card_slots`' `ds41_ffn_card_acc_10` over
//!   the slots on the card or on the tier, in slot order, each slot's down
//!   output read from the card's rows or, for a tier slot, from the tier's
//!   rows through the mapping, then `q38_card_shared_add`'s combine of it —
//!   with the union of both cards' experts on one card the two launches
//!   read the same values in the same order, so the two agree bit for bit.
//! - [`q38_kernels::q38_card_tier_acc`] — that join's sum alone, into the
//!   card sum `q38_card_shared_add` combines: a ubatch's tier layer, whose
//!   host sums are uploaded only after the tier's rows are joined; a tier
//!   slot's row is read at its rank (`q38_tier_rank`). `_bf16` reads the
//!   card's BF16 down rows and each tier row rounded to BF16 as the card's
//!   store rounds its own (`card_slots::DownStore`), so the join is the
//!   union's one-card sum over BF16 rows.
//! - [`q38_kernels::q38_tier_ids`] — one thread per slot, on the tier card:
//!   a tier place as the remapped route's expert id, [`HOST`] as the one id
//!   past the tier's experts, which the route's map sends to the host.
//! - [`q38_kernels::q38_tier_rank`] — one block, on either card: each tier
//!   slot's rank among a block's tier slots in slot order, the row its down
//!   output takes packed; the same places give the same ranks on both cards.
//! - [`q38_kernels::q38_tier_rows_pack`] — one thread per value, on the tier
//!   card: a run's tier slots' down rows into the block's down outputs at
//!   their ranks, packed, which the batch service copies to the set's rows
//!   alone (`crate::host::tier::BlockRows::Packed`), so only the tier's rows
//!   cross the bus, by the copy engine.
//!
//! The card sum (`crate::card_slots`' `ds41_ffn_card_acc_10`, the weights at a
//! pitch of [`W_PITCH`]) runs in the layer's host-leg shadow and the combine
//! after the wait in `q38_shared_add`'s place, so the card leg adds no launch
//! after the wait; on a tier layer the tier's rows land only with the wait, so
//! the sum moves into the combine and the leg still adds none. A layer without
//! card experts keeps `q38_shared_add`: `hsum + 0.0` would turn a `-0.0` sum
//! into `+0.0`.
//!
//! No silent failure: an embedding id past the table raises
//! [`FaultSite::TokenId`] and writes a NaN row; a card slot's
//! place that is neither a card expert nor [`HOST`] raises
//! [`FaultSite::ExpertId`] and writes its token's card sum NaN (the sum in
//! `crate::card_slots` and the tier joins here); an
//! input or a result of the two f32 products, or of the combine with the card
//! sum, that is not finite raises [`FaultSite::F32Product`] (a card slot's
//! non-finite down or weight reaches it through the sum); a tier slot's place
//! that is neither a tier expert nor [`HOST`], on a slot the card does not
//! hold, raises [`FaultSite::ExpertId`] as a card slot's does. Every value is
//! written as computed.

use crate::card_slots::{DownRows, TierRowsRne, join_value};
use crate::elem::EmbedRowsArgs;
use crate::fault::{FaultSink, FaultSite};
use crate::flash::half_bits_to_f32;
use crate::hybrid::HOST;
use crate::q8f32::{Bf16Words, Nvfp4Values, RowValues};
use crate::route_core::sigmoid;
use crate::tensor::DeviceTensor;
use crate::weights::{DevWeight, Weights};
use crate::{Gpu, GpuError, launch_u32, short};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::float::{add_rn_f32, mul_rn_f32};
use cuda_device::{
    DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, thread, warp,
};
use cuda_host::cuda_module;
use model::placement::kernels;
use std::sync::Arc;

/// Values of an attention head: the gate kernel's head, whose `[q | gate]`
/// rows are twice as wide.
pub const HEAD: usize = 256;
/// Threads per block of every kernel here but [`q38_kernels::q38_tier_rank`].
const THREADS: u32 = 256;
/// Warps of [`q38_kernels::q38_tier_rank`]'s one block, whose launch contract
/// spells its 1,024 threads as a literal.
const RANK_WARPS: usize = 32;
const _: () = assert!(RANK_WARPS * 32 == 1024);
const _: () = assert!(HEAD == 256);
/// Routed slots a token: the 10-slot card sum's slot count (Qwen3.8), and the
/// 8-slot variant's (Qwen4). Each kernel's launch contract spells its count as
/// a literal.
pub const SLOTS: usize = 10;
pub const SLOTS_8: usize = 8;
/// Router weights a token for [`SLOTS`]: the routed slots, then the shared expert's gate.
pub const W_PITCH: usize = SLOTS + 1;
/// Slot counts the tier-join kernels serve.
pub const SLOT_COUNTS: &[usize] = &[SLOTS_8, SLOTS];
const _: () = assert!(SLOTS == 10 && SLOTS_8 == 8 && W_PITCH == 11);

/// An NVFP4 table's planes and its tensor's scale.
#[derive(Clone, Copy)]
struct Nvfp4Table<'a> {
    values: Nvfp4Values<'a>,
    scale: f32,
}

impl RowValues for Nvfp4Table<'_> {
    #[inline(always)]
    unsafe fn at(self, i: usize) -> f32 {
        // SAFETY: i is a value of the table, so its code word and scale word lie within the
        // planes.
        unsafe { self.values.at(i) * self.scale }
    }
}

/// A Q8_0 table's contiguous value and scale planes.
#[derive(Clone, Copy)]
struct Q8Table<'a> {
    qs: &'a [u32],
    d: &'a [u16],
}

impl RowValues for Q8Table<'_> {
    #[inline(always)]
    unsafe fn at(self, i: usize) -> f32 {
        // SAFETY: i is a value of the table, so its word lies within qs.
        let word = unsafe { *self.qs.get_unchecked(i / 4) };
        // SAFETY: i is a value of the table, so its scale lies within d.
        let bits = unsafe { *self.d.get_unchecked(i / 32) };
        let code = (word >> (8 * (i % 4))) as u8 as i8;
        code as f32 * half_bits_to_f32(bits)
    }
}

/// Thread `i`'s share of an embedding lookup (module doc): it writes
/// row `i`'s position and live key count when `i` is a row, and value
/// `i % width` of row `i / width` from row `ids[i / width]` of `table`; an id
/// past the table's `n_rows` rows raises [`FaultSite::TokenId`] once a row,
/// reads nothing and writes NaN.
///
/// # Safety
///
/// `pos0` holds a word, `pos` and `n_keys` hold `ids.len()` and `y`
/// `ids.len() · width`; `table` has `n_rows` rows of `width` values.
#[inline(always)]
unsafe fn embed_rows_body<T: RowValues>(
    i: usize,
    table: T,
    (n_rows, width): (u32, usize),
    (ids, pos0, first): (&[u32], &[u32], u32),
    fault: FaultSink,
    (y, pos, n_keys): (
        &mut DisjointSlice<f32>,
        &mut DisjointSlice<u32>,
        &mut DisjointSlice<u32>,
    ),
) {
    if i < ids.len() {
        // SAFETY: pos0 holds a word by this fn's contract.
        let p = unsafe { *pos0.get_unchecked(0) } as usize + first as usize + i;
        // SAFETY: i < ids.len() <= pos.len(), n_keys.len() by this fn's
        // contract; thread i owns entry i of both.
        unsafe {
            *pos.get_unchecked_mut(i) = position_word(p);
            *n_keys.get_unchecked_mut(i) = position_word(p + 1);
        }
    }
    if i >= ids.len() * width {
        return;
    }
    let t = i / width;
    let v = i % width;
    // SAFETY: t < ids.len() by the guard.
    let id = unsafe { *ids.get_unchecked(t) };
    let val = if id < n_rows {
        // SAFETY: id < n_rows is a row of the table, v < width.
        unsafe { table.at(id as usize * width + v) }
    } else {
        if v == 0 {
            fault.raise(FaultSite::TokenId);
        }
        f32::NAN
    };
    // SAFETY: i < ids.len()·width <= y.len() by this fn's contract.
    unsafe {
        *y.get_unchecked_mut(i) = val;
    }
}

/// `v` as a position or live key count word: `v` while it fits a u32, else
/// `u32::MAX` — a value past every cache, which the rope and the flash
/// refuse, where a wrapped one would name a plausible row.
#[inline(always)]
fn position_word(v: usize) -> u32 {
    if v > u32::MAX as usize {
        u32::MAX
    } else {
        v as u32
    }
}

/// The tier-join combine entries' value `i` (the thread's), into `y[i]`:
/// sum over the card's `S` slots and the tier's, then `(hsum + acc) + sh · w`.
///
/// # Safety
///
/// `down` and `trows` hold `S·n·m` values, `w` `(S + 1)·m`, `sel` and `tsel`
/// `S·m`, and `hsum`, `sh` and `y` `n·m`.
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
)]
#[inline(always)]
unsafe fn card_tier_shared_add_at<const S: usize>(
    i: usize,
    (down, trows): (&[f32], &[f32]),
    (w, sel, tsel): (&[f32], &[u32], &[u32]),
    (hsum, sh): (&[f32], &[f32]),
    (n, m, n_card, n_tier): (u32, u32, u32, u32),
    fault: FaultSink,
    y: &mut DisjointSlice<f32>,
) {
    let w_pitch = S + 1;
    let (n, m) = (n as usize, m as usize);
    if i >= n * m {
        return;
    }
    let (t, d) = (i / n, i % n);
    let mut a = 0.0f32;
    for j in 0..S {
        cuda_device::thread::__unroll_config::<0>();
        let s = t * S + j;
        // SAFETY: t < m and j < S put s below S·m <= sel.len() and tsel.len()
        // by this fn's contract.
        let (place, tplace) = unsafe { (*sel.get_unchecked(s), *tsel.get_unchecked(s)) };
        // SAFETY: t < m and j < S put (S + 1)t + j below (S + 1)m <= w.len() by
        // this fn's contract.
        let ws = unsafe { *w.get_unchecked(t * w_pitch + j) };
        if place < n_card {
            // SAFETY: s·n + d < S·n·m <= down.len() by this fn's contract.
            let ds = unsafe { *down.get_unchecked(s * n + d) };
            a = ds.mul_add(ws, a);
        } else if place != HOST {
            if d == 0 {
                fault.raise(FaultSite::ExpertId);
            }
            a = f32::NAN;
        } else if tplace < n_tier {
            // SAFETY: s·n + d < S·n·m <= trows.len() by this fn's contract.
            let ds = unsafe { *trows.get_unchecked(s * n + d) };
            a = ds.mul_add(ws, a);
        } else if tplace != HOST {
            if d == 0 {
                fault.raise(FaultSite::ExpertId);
            }
            a = f32::NAN;
        }
    }
    // SAFETY: i < n·m bounds hsum and sh; t < m puts (S + 1)t + S below
    // (S + 1)m <= w.len(); by this fn's contract.
    let (h, s, wt) = unsafe {
        (
            *hsum.get_unchecked(i),
            *sh.get_unchecked(i),
            *w.get_unchecked(t * w_pitch + S),
        )
    };
    let out = join_value(h, a, s, wt, fault);
    // SAFETY: i < n·m <= y.len() by this fn's contract; thread i is
    // y[i]'s only writer.
    unsafe {
        *y.get_unchecked_mut(i) = out;
    }
}

/// The tier join entries' value `i` (the thread's), into `acc[i]`:
/// [`q38_kernels::q38_card_tier_acc`]'s sum over the card's rows `down` and
/// the tier's `trows`, each read as its form reads it.
///
/// # Safety
///
/// `down` and `trows` hold `S·n·m` values, `w` `(S + 1)·m`, `sel`, `tsel` and
/// `trank` `S·m`, and `acc` `n·m`.
#[inline(always)]
unsafe fn card_tier_acc_at<const S: usize>(
    i: usize,
    (down, trows): (impl RowValues, impl RowValues),
    (w, sel, tsel, trank): (&[f32], &[u32], &[u32], &[u32]),
    (n, m, n_card, n_tier): (u32, u32, u32, u32),
    fault: FaultSink,
    acc: &mut DisjointSlice<f32>,
) {
    let w_pitch = S + 1;
    let (n, m) = (n as usize, m as usize);
    if i >= n * m {
        return;
    }
    let (t, d) = (i / n, i % n);
    let mut a = 0.0f32;
    for j in 0..S {
        cuda_device::thread::__unroll_config::<0>();
        let s = t * S + j;
        // SAFETY: t < m and j < S put s below S·m <= sel.len() and
        // tsel.len() by this fn's contract.
        let (place, tplace) = unsafe { (*sel.get_unchecked(s), *tsel.get_unchecked(s)) };
        // SAFETY: t < m and j < S put (S + 1)t + j below (S + 1)m <= w.len() by
        // this fn's contract.
        let ws = unsafe { *w.get_unchecked(t * w_pitch + j) };
        if place < n_card {
            // SAFETY: s·n + d < S·n·m, down's values by this fn's contract.
            let ds = unsafe { down.at(s * n + d) };
            a = ds.mul_add(ws, a);
        } else if place != HOST {
            if d == 0 {
                fault.raise(FaultSite::ExpertId);
            }
            a = f32::NAN;
        } else if tplace < n_tier {
            // SAFETY: s < S·m <= trank.len() by this fn's contract.
            let r = unsafe { *trank.get_unchecked(s) } as usize;
            if r < S * m {
                // SAFETY: r < S·m puts r·n + d below S·n·m, trows' values by
                // this fn's contract.
                let ds = unsafe { trows.at(r * n + d) };
                a = ds.mul_add(ws, a);
            } else {
                if d == 0 {
                    fault.raise(FaultSite::ExpertId);
                }
                a = f32::NAN;
            }
        } else if tplace != HOST {
            if d == 0 {
                fault.raise(FaultSite::ExpertId);
            }
            a = f32::NAN;
        }
    }
    // SAFETY: i < n·m <= acc.len() by this fn's contract; thread i is
    // acc[i]'s only writer.
    unsafe {
        *acc.get_unchecked_mut(i) = a;
    }
}

#[cuda_module]
mod q38_kernels {
    use super::*;

    /// Dequantize `ids.len()` rows of the Q8_0 table (`qs` `8·k32` words and
    /// `d` `k32` f16 scales a row, `32·k32` values) into `y`, token-major,
    /// one thread per value, and give each row its position and live key
    /// count (module doc). An id past the table's `n_rows` rows raises
    /// [`FaultSite::TokenId`], reads no table word and writes a NaN row; the
    /// positions do not depend on the ids.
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
            qs.len() >= 8 * k32 * n_rows,
            d.len() >= k32 * n_rows,
            y.len() >= 32 * k32 * ids.len(),
            pos0.len() >= 1,
            pos.len() >= ids.len(),
            n_keys.len() >= ids.len()
        )
    )]
    pub fn embed_rows_q8_0(
        qs: &[u32],
        d: &[u16],
        ids: &[u32],
        pos0: &[u32],
        first: u32,
        n_rows: u32,
        k32: u32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
        mut pos: DisjointSlice<u32>,
        mut n_keys: DisjointSlice<u32>,
    ) {
        let k32 = k32 as usize;
        // SAFETY: by the launch contract pos0 holds a word, pos and n_keys
        // `ids.len()`, y `32·k32·ids.len()`, and the planes `n_rows` rows of
        // `8·k32` words and `k32` scales.
        unsafe {
            embed_rows_body(
                thread::index_1d().get(),
                Q8Table { qs, d },
                (n_rows, 32 * k32),
                (ids, pos0, first),
                fault,
                (&mut y, &mut pos, &mut n_keys),
            );
        }
    }

    /// [`embed_rows_q8_0`] over a BF16 table in its words: `w` `k2` words
    /// (`2·k2` values) a row, each value widened to f32.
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
            w.len() >= k2 * n_rows,
            y.len() >= 2 * k2 * ids.len(),
            pos0.len() >= 1,
            pos.len() >= ids.len(),
            n_keys.len() >= ids.len()
        )
    )]
    pub fn embed_rows_bf16(
        w: &[u32],
        ids: &[u32],
        pos0: &[u32],
        first: u32,
        n_rows: u32,
        k2: u32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
        mut pos: DisjointSlice<u32>,
        mut n_keys: DisjointSlice<u32>,
    ) {
        let k2 = k2 as usize;
        // SAFETY: by the launch contract pos0 holds a word, pos and n_keys
        // `ids.len()`, y `2·k2·ids.len()`, and w `n_rows` rows of `k2` words.
        unsafe {
            embed_rows_body(
                thread::index_1d().get(),
                Bf16Words(w),
                (n_rows, 2 * k2),
                (ids, pos0, first),
                fault,
                (&mut y, &mut pos, &mut n_keys),
            );
        }
    }

    /// [`embed_rows_q8_0`] over an NVFP4 table in its planes: `qs` `8·k64` code words and
    /// `e` `k64` scale words a row (`64·k64` values), each value the code's doubled E2M1 value
    /// times its sub-block's `ue4m3(d) / 2`, then times `scale`.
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
            qs.len() >= 8 * k64 * n_rows,
            e.len() >= k64 * n_rows,
            y.len() >= 64 * k64 * ids.len(),
            pos0.len() >= 1,
            pos.len() >= ids.len(),
            n_keys.len() >= ids.len()
        )
    )]
    pub fn embed_rows_nvfp4(
        qs: &[u32],
        e: &[u32],
        ids: &[u32],
        pos0: &[u32],
        first: u32,
        n_rows: u32,
        k64: u32,
        scale: f32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
        mut pos: DisjointSlice<u32>,
        mut n_keys: DisjointSlice<u32>,
    ) {
        let k64 = k64 as usize;
        // SAFETY: by the launch contract pos0 holds a word, pos and n_keys
        // `ids.len()`, y `64·k64·ids.len()`, and the planes `n_rows` rows of `8·k64` code
        // words and `k64` scale words.
        unsafe {
            embed_rows_body(
                thread::index_1d().get(),
                Nvfp4Table {
                    values: Nvfp4Values { qs, e },
                    scale,
                },
                (n_rows, 64 * k64),
                (ids, pos0, first),
                fault,
                (&mut y, &mut pos, &mut n_keys),
            );
        }
    }

    /// `y = attn · σ(gate)` over `m` tokens of `n_head` heads of [`HEAD`]
    /// values: value `v` of head `h` of token `t` at `(t·n_head + h)·HEAD +
    /// v`, its gate at `(t·n_head + h)·2·HEAD + HEAD + v` of the query
    /// projection's `[q | gate]` rows. A non-finite input or product raises
    /// [`FaultSite::F32Product`].
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            attn.len() >= 256 * n_head * m,
            qg.len() >= 512 * n_head * m,
            y.len() >= 256 * n_head * m
        )
    )]
    pub fn gqa_out_gate_f32(
        attn: &[f32],
        qg: &[f32],
        n_head: u32,
        m: u32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
    ) {
        let i = thread::index_1d().get();
        if i >= HEAD * n_head as usize * m as usize {
            return;
        }
        let (hv, v) = (i / HEAD, i % HEAD);
        // SAFETY: i < HEAD·n_head·m <= attn.len(), and hv < n_head·m puts
        // hv·2·HEAD + HEAD + v below 2·HEAD·n_head·m <= qg.len(), by the
        // launch contract.
        let (a, g) = unsafe {
            (
                *attn.get_unchecked(i),
                *qg.get_unchecked(hv * 2 * HEAD + HEAD + v),
            )
        };
        let out = a * sigmoid(g);
        if !(a.is_finite() & g.is_finite() & out.is_finite()) {
            fault.raise(FaultSite::F32Product);
        }
        // SAFETY: i < HEAD·n_head·m <= y.len() by the launch contract.
        unsafe {
            *y.get_unchecked_mut(i) = out;
        }
    }

    /// `y = hsum + sh · w[t·slots + slot]` over `m` tokens of `n` values,
    /// token `t`'s weight the router's slot `slot`: the product rounded, then
    /// the sum rounded (module doc). A non-finite input or result raises
    /// [`FaultSite::F32Product`].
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
            slots >= slot + 1,
            hsum.len() >= n * m,
            sh.len() >= n * m,
            w.len() >= slots * m,
            y.len() >= n * m
        )
    )]
    pub fn q38_shared_add(
        hsum: &[f32],
        sh: &[f32],
        w: &[f32],
        slot: u32,
        slots: u32,
        n: u32,
        m: u32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
    ) {
        let i = thread::index_1d().get();
        if i >= n as usize * m as usize {
            return;
        }
        let t = i / n as usize;
        // SAFETY: i < n·m bounds hsum and sh; t < m and slot < slots put
        // t·slots + slot below slots·m <= w.len(); by the launch contract.
        let (h, s, wt) = unsafe {
            (
                *hsum.get_unchecked(i),
                *sh.get_unchecked(i),
                *w.get_unchecked(t * slots as usize + slot as usize),
            )
        };
        let out = add_rn_f32(h, mul_rn_f32(s, wt));
        if !(h.is_finite() & s.is_finite() & wt.is_finite() & out.is_finite()) {
            fault.raise(FaultSite::F32Product);
        }
        // SAFETY: i < n·m <= y.len() by the launch contract.
        unsafe {
            *y.get_unchecked_mut(i) = out;
        }
    }

    /// `y = (hsum + acc) + sh · w[t·slots + slot]` over `m` tokens of `n`
    /// values: the host tier's routed sum, then the card's
    /// (`ds41_ffn_card_acc_10`), then the shared expert's output times its gate
    /// weight, the product and each sum rounded — this order is the gate. A
    /// non-finite input or result raises [`FaultSite::F32Product`].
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
            slots >= slot + 1,
            hsum.len() >= n * m,
            acc.len() >= n * m,
            sh.len() >= n * m,
            w.len() >= slots * m,
            y.len() >= n * m
        )
    )]
    pub fn q38_card_shared_add(
        hsum: &[f32],
        acc: &[f32],
        sh: &[f32],
        w: &[f32],
        slot: u32,
        slots: u32,
        n: u32,
        m: u32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
    ) {
        let i = thread::index_1d().get();
        if i >= n as usize * m as usize {
            return;
        }
        let t = i / n as usize;
        // SAFETY: i < n·m bounds hsum, acc and sh; t < m and slot < slots put
        // t·slots + slot below slots·m <= w.len(); by the launch contract.
        let (h, a, s, wt) = unsafe {
            (
                *hsum.get_unchecked(i),
                *acc.get_unchecked(i),
                *sh.get_unchecked(i),
                *w.get_unchecked(t * slots as usize + slot as usize),
            )
        };
        let out = join_value(h, a, s, wt, fault);
        // SAFETY: i < n·m <= y.len() by the launch contract.
        unsafe {
            *y.get_unchecked_mut(i) = out;
        }
    }

    /// The join of a tier layer over `m` tokens of `n` values, one thread a
    /// value: `ds41_ffn_card_acc_10`'s sum from zero over the slots on the card —
    /// place `sel[10t + j]` below `n_card`, its row `down`'s — or, on a slot
    /// the card does not hold ([`HOST`] there), on the tier — tier place
    /// `tsel[10t + j]` below `n_tier`, its row `trows`' (slot-major as
    /// `down`) — in ascending `j < 10`, this order the gate; then
    /// [`q38_card_shared_add`]'s `(hsum + acc) + sh · w[11t + 10]`. A slot
    /// [`HOST`] in both places is the host's and raises nothing; a place in
    /// `[n_card, HOST)`, or a tier place in `[n_tier, HOST)` on a host slot of
    /// the card, raises [`FaultSite::ExpertId`] and its token's values are
    /// NaN; a non-finite input or result of the combine raises
    /// [`FaultSite::F32Product`].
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
            down.len() >= 10 * n * m,
            trows.len() >= 10 * n * m,
            w.len() >= 11 * m,
            sel.len() >= 10 * m,
            tsel.len() >= 10 * m,
            hsum.len() >= n * m,
            sh.len() >= n * m,
            y.len() >= n * m
        )
    )]
    pub fn q38_card_tier_shared_add(
        down: &[f32],
        trows: &[f32],
        w: &[f32],
        sel: &[u32],
        tsel: &[u32],
        hsum: &[f32],
        sh: &[f32],
        n: u32,
        m: u32,
        n_card: u32,
        n_tier: u32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
    ) {
        let i = thread::index_1d().get();
        // SAFETY: the launch contract's lengths match card_tier_shared_add_at::<SLOTS>.
        unsafe {
            card_tier_shared_add_at::<SLOTS>(
                i,
                (down, trows),
                (w, sel, tsel),
                (hsum, sh),
                (n, m, n_card, n_tier),
                fault,
                &mut y,
            );
        }
    }

    /// [`q38_card_tier_shared_add`] for an 8-slot router (`SLOTS_8` routed
    /// slots, 9 weights per token with the shared gate last).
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
            down.len() >= 8 * n * m,
            trows.len() >= 8 * n * m,
            w.len() >= 9 * m,
            sel.len() >= 8 * m,
            tsel.len() >= 8 * m,
            hsum.len() >= n * m,
            sh.len() >= n * m,
            y.len() >= n * m
        )
    )]
    pub fn q38_card_tier_shared_add_8(
        down: &[f32],
        trows: &[f32],
        w: &[f32],
        sel: &[u32],
        tsel: &[u32],
        hsum: &[f32],
        sh: &[f32],
        n: u32,
        m: u32,
        n_card: u32,
        n_tier: u32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
    ) {
        let i = thread::index_1d().get();
        // SAFETY: the launch contract's lengths match card_tier_shared_add_at::<SLOTS_8>.
        unsafe {
            card_tier_shared_add_at::<SLOTS_8>(
                i,
                (down, trows),
                (w, sel, tsel),
                (hsum, sh),
                (n, m, n_card, n_tier),
                fault,
                &mut y,
            );
        }
    }

    /// [`q38_card_tier_shared_add`]'s sum alone over `m` tokens of `n`
    /// values, one thread a value, into `acc`: from zero over the slots on
    /// the card — place `sel[10t + j]` below `n_card`, its row `down`'s — or,
    /// on a slot the card does not hold ([`HOST`] there), on the tier — tier
    /// place `tsel[10t + j]` below `n_tier`, its row `trows`' at the slot's
    /// rank `trank[10t + j]` ([`q38_tier_rank`]: the tier's rows come packed)
    /// — in ascending `j < 10`, each by a fused multiply-add of the router's
    /// weight, this order the gate. A ubatch's join, after which
    /// [`q38_card_shared_add`] combines it as it combines `ds41_ffn_card_acc_10`'s
    /// sum. A slot [`HOST`] in both places is the host's; a place in
    /// `[n_card, HOST)`, a tier place in `[n_tier, HOST)` on a host slot of
    /// the card, or a tier slot's rank at or past `10m`, raises
    /// [`FaultSite::ExpertId`] and its token's sum is NaN.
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
            down.len() >= 10 * n * m,
            trows.len() >= 10 * n * m,
            w.len() >= 11 * m,
            sel.len() >= 10 * m,
            tsel.len() >= 10 * m,
            trank.len() >= 10 * m,
            acc.len() >= n * m
        )
    )]
    pub fn q38_card_tier_acc(
        down: &[f32],
        trows: &[f32],
        w: &[f32],
        sel: &[u32],
        tsel: &[u32],
        trank: &[u32],
        n: u32,
        m: u32,
        n_card: u32,
        n_tier: u32,
        fault: FaultSink,
        mut acc: DisjointSlice<f32>,
    ) {
        let i = thread::index_1d().get();
        // SAFETY: the launch contract's lengths, read as the body's.
        unsafe {
            card_tier_acc_at::<SLOTS>(
                i,
                (down, trows),
                (w, sel, tsel, trank),
                (n, m, n_card, n_tier),
                fault,
                &mut acc,
            )
        }
    }

    /// [`q38_card_tier_acc`] for an 8-slot router (`SLOTS_8` routed slots, 9
    /// weights per token).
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
            down.len() >= 8 * n * m,
            trows.len() >= 8 * n * m,
            w.len() >= 9 * m,
            sel.len() >= 8 * m,
            tsel.len() >= 8 * m,
            trank.len() >= 8 * m,
            acc.len() >= n * m
        )
    )]
    pub fn q38_card_tier_acc_8(
        down: &[f32],
        trows: &[f32],
        w: &[f32],
        sel: &[u32],
        tsel: &[u32],
        trank: &[u32],
        n: u32,
        m: u32,
        n_card: u32,
        n_tier: u32,
        fault: FaultSink,
        mut acc: DisjointSlice<f32>,
    ) {
        let i = thread::index_1d().get();
        // SAFETY: the launch contract's lengths, read as the body's.
        unsafe {
            card_tier_acc_at::<SLOTS_8>(
                i,
                (down, trows),
                (w, sel, tsel, trank),
                (n, m, n_card, n_tier),
                fault,
                &mut acc,
            )
        }
    }

    /// [`q38_card_tier_acc`] over the card's BF16 down rows (each cell
    /// widened exactly to F32) and the tier's F32 rows each rounded to
    /// nearest even first, as the card's BF16 store rounds its own
    /// (`card_slots::DownStore::Bf16`): the same sum and faults.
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
            down.len() >= 10 * n * m,
            trows.len() >= 10 * n * m,
            w.len() >= 11 * m,
            sel.len() >= 10 * m,
            tsel.len() >= 10 * m,
            trank.len() >= 10 * m,
            acc.len() >= n * m
        )
    )]
    pub fn q38_card_tier_acc_bf16(
        down: &[u16],
        trows: &[f32],
        w: &[f32],
        sel: &[u32],
        tsel: &[u32],
        trank: &[u32],
        n: u32,
        m: u32,
        n_card: u32,
        n_tier: u32,
        fault: FaultSink,
        mut acc: DisjointSlice<f32>,
    ) {
        let i = thread::index_1d().get();
        // SAFETY: the launch contract's lengths, read as the body's.
        unsafe {
            card_tier_acc_at::<SLOTS>(
                i,
                (down, TierRowsRne(trows)),
                (w, sel, tsel, trank),
                (n, m, n_card, n_tier),
                fault,
                &mut acc,
            )
        }
    }

    /// [`q38_card_tier_acc_bf16`] for an 8-slot router (`SLOTS_8` routed
    /// slots, 9 weights per token).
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
            down.len() >= 8 * n * m,
            trows.len() >= 8 * n * m,
            w.len() >= 9 * m,
            sel.len() >= 8 * m,
            tsel.len() >= 8 * m,
            trank.len() >= 8 * m,
            acc.len() >= n * m
        )
    )]
    pub fn q38_card_tier_acc_bf16_8(
        down: &[u16],
        trows: &[f32],
        w: &[f32],
        sel: &[u32],
        tsel: &[u32],
        trank: &[u32],
        n: u32,
        m: u32,
        n_card: u32,
        n_tier: u32,
        fault: FaultSink,
        mut acc: DisjointSlice<f32>,
    ) {
        let i = thread::index_1d().get();
        // SAFETY: the launch contract's lengths, read as the body's.
        unsafe {
            card_tier_acc_at::<SLOTS_8>(
                i,
                (down, TierRowsRne(trows)),
                (w, sel, tsel, trank),
                (n, m, n_card, n_tier),
                fault,
                &mut acc,
            )
        }
    }

    /// The expert ids of a tier's remapped route from its places, one thread
    /// a slot of `slots`: a tier place `sel[i]` as it is, [`HOST`] as
    /// `n_tier` — the one id past the tier's experts, which the route's map
    /// (`0 .. n_tier`, then [`HOST`]) sends to the host. A place in
    /// `[n_tier, HOST)` stays itself, past the map, so the route raises
    /// [`FaultSite::ExpertId`] for it and its slot's outputs are NaN.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (sel.len() >= slots, ids.len() >= slots)
    )]
    pub fn q38_tier_ids(sel: &[u32], slots: u32, n_tier: u32, mut ids: DisjointSlice<u32>) {
        let i = thread::index_1d().get();
        if i >= slots as usize {
            return;
        }
        // SAFETY: i < slots <= sel.len() by the launch contract.
        let p = unsafe { *sel.get_unchecked(i) };
        // SAFETY: i < slots <= ids.len() by the launch contract; thread i is
        // ids[i]'s only writer.
        unsafe {
            *ids.get_unchecked_mut(i) = if p == HOST { n_tier } else { p };
        }
    }

    /// Each tier slot's rank among the first `slots` places — the count of
    /// the slots before it whose place `sel[i]` is below `n_tier` — into
    /// `rank`, and [`HOST`] for every other slot: one block of
    /// [`RANK_WARPS`] warps, each warp a run of the slots in order, counted,
    /// then the warps' counts summed in warp order, then ranked; integer
    /// sums, so the same places give the same ranks on any card. A block
    /// past the first does nothing.
    #[kernel]
    #[launch_bounds(1024)]
    #[launch_contract(
        domain = 1,
        block = (1024, 1, 1),
        requires = (sel.len() >= slots, rank.len() >= slots)
    )]
    pub fn q38_tier_rank(sel: &[u32], slots: u32, n_tier: u32, mut rank: DisjointSlice<u32>) {
        static mut WTOT: SharedArray<u32, RANK_WARPS> = SharedArray::UNINIT;
        if thread::blockIdx_x() != 0 {
            return; // block-uniform
        }
        let slots = slots as usize;
        let tid = thread::threadIdx_x() as usize;
        let lane = warp::lane_id();
        let wid = tid / 32;
        // SAFETY: a block-shared static; the raw form reaches it without a
        // reference, and every access below is bounded and barrier-ordered.
        let wtot = unsafe { SharedArray::as_raw_mut_ptr(&raw mut WTOT) };
        let chunk = slots.div_ceil(32 * RANK_WARPS) * 32;
        let c0 = (wid * chunk).min(slots);
        let c1 = (c0 + chunk).min(slots);
        let l = lane as usize;
        let mut tot = 0u32;
        let mut base = c0;
        while base < c1 {
            let i = base + l;
            // SAFETY: i < c1 <= slots <= sel.len() by the launch contract.
            let mine = i < c1 && unsafe { *sel.get_unchecked(i) } < n_tier;
            tot += warp::ballot(mine).count_ones();
            base += 32;
        }
        if lane == 0 {
            // SAFETY: wid < RANK_WARPS bounds the slot; lane 0 of warp wid is
            // its only writer, before the barrier.
            unsafe { *wtot.add(wid) = tot };
        }
        thread::sync_threads();
        let mut off = 0u32;
        for w in 0..RANK_WARPS {
            thread::__unroll_config::<0>();
            if w < wid {
                // SAFETY: w < RANK_WARPS; published by the barrier above.
                off += unsafe { *wtot.add(w) };
            }
        }
        let lt = warp::lanemask_lt();
        let mut base = c0;
        while base < c1 {
            let i = base + l;
            // SAFETY: i < c1 <= slots <= sel.len() by the launch contract.
            let mine = i < c1 && unsafe { *sel.get_unchecked(i) } < n_tier;
            let mask = warp::ballot(mine);
            if i < c1 {
                let r = if mine {
                    off + (mask & lt).count_ones()
                } else {
                    HOST
                };
                // SAFETY: i < c1 <= slots <= rank.len() by the launch
                // contract; the lane at slot i is rank[i]'s only writer.
                unsafe { *rank.get_unchecked_mut(i) = r };
            }
            off += mask.count_ones();
            base += 32;
        }
    }

    /// Collapse 4 hyper-connection F32 streams (`[m][4][hidden]`) into their
    /// per-token mean (`[m][hidden]`), matching llama.cpp's `hc_stream_mean`
    /// for DFlash2 layer taps.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (res.len() >= 4 * m * hidden, out.len() >= m * hidden)
    )]
    pub fn q38_hc_stream_mean_f32(res: &[f32], hidden: u32, m: u32, mut out: DisjointSlice<f32>) {
        let i = thread::index_1d().get();
        let h = hidden as usize;
        let total = m as usize * h;
        if i >= total {
            return;
        }
        let t = i / h;
        let c = i % h;
        let base = t * 4 * h + c;
        // SAFETY: base + 3 * h < 4 * m * h <= res.len(); i < total <= out.len().
        unsafe {
            let s0 = *res.get_unchecked(base);
            let s1 = *res.get_unchecked(base + h);
            let s2 = *res.get_unchecked(base + 2 * h);
            let s3 = *res.get_unchecked(base + 3 * h);
            *out.get_unchecked_mut(i) = (((s0 + s1) + s2) + s3) * 0.25f32;
        }
    }

    /// [`q38_hc_stream_mean_f32`] over BF16 residual streams (`[m][4][hidden]`
    /// stored as raw `u16` bits) into F32 `[m][hidden]`.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (res.len() >= 4 * m * hidden, out.len() >= m * hidden)
    )]
    pub fn q38_hc_stream_mean_bf16(res: &[u16], hidden: u32, m: u32, mut out: DisjointSlice<f32>) {
        let i = thread::index_1d().get();
        let h = hidden as usize;
        let total = m as usize * h;
        if i >= total {
            return;
        }
        let t = i / h;
        let c = i % h;
        let base = t * 4 * h + c;
        // SAFETY: base + 3 * h < 4 * m * h <= res.len(); i < total <= out.len().
        unsafe {
            let s0 = f32::from_bits(u32::from(*res.get_unchecked(base)) << 16);
            let s1 = f32::from_bits(u32::from(*res.get_unchecked(base + h)) << 16);
            let s2 = f32::from_bits(u32::from(*res.get_unchecked(base + 2 * h)) << 16);
            let s3 = f32::from_bits(u32::from(*res.get_unchecked(base + 3 * h)) << 16);
            *out.get_unchecked_mut(i) = (((s0 + s1) + s2) + s3) * 0.25f32;
        }
    }

    /// A run of a tier block's rows packed into the block's down outputs,
    /// one thread a value of the run's `slots` slots of `n`: slot `s`'s row
    /// of `down` (the run's, slot-major) into row `rank[s]` of `rows` when its
    /// tier place `sel[s]` is below `n_tier`; no other value is written. A
    /// tier slot's rank at or past `rows_cap` raises [`FaultSite::ExpertId`]
    /// and writes nothing.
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
            down.len() >= n * slots,
            sel.len() >= slots,
            rank.len() >= slots,
            rows.len() >= n * rows_cap
        )
    )]
    pub fn q38_tier_rows_pack(
        down: &[f32],
        sel: &[u32],
        rank: &[u32],
        n: u32,
        slots: u32,
        n_tier: u32,
        rows_cap: u32,
        fault: FaultSink,
        mut rows: DisjointSlice<f32>,
    ) {
        let (n, slots) = (n as usize, slots as usize);
        let i = thread::index_1d().get();
        if i >= n * slots {
            return;
        }
        let (s, d) = (i / n, i % n);
        // SAFETY: s < slots <= sel.len() and rank.len() by the launch
        // contract.
        let (p, r) = unsafe { (*sel.get_unchecked(s), *rank.get_unchecked(s) as usize) };
        if p >= n_tier {
            return;
        }
        if r >= rows_cap as usize {
            if d == 0 {
                fault.raise(FaultSite::ExpertId);
            }
            return;
        }
        // SAFETY: i < n·slots <= down.len(), and r < rows_cap puts r·n + d
        // below n·rows_cap <= rows.len(), by the launch contract; a rank names
        // one tier slot, so thread i is rows[r·n + d]'s only writer.
        unsafe {
            *rows.get_unchecked_mut(r * n + d) = *down.get_unchecked(i);
        }
    }
}

/// The embedding table as [`Q38Kernels::enqueue_embed_rows`] reads it.
pub use crate::hc_gated::HcMatrix as EmbedRows;

/// [`Q38Kernels::enqueue_embed_rows`]'s arguments: the table, one unit's
/// ids, the word holding the first position of the input the ids are a
/// window of and the window's offset in it, and the three outputs — the
/// rows, each row's position and its live key count.
pub struct EmbedArgs<'a> {
    pub table: EmbedRows<'a>,
    pub ids: &'a DeviceBuffer<u32>,
    pub pos0: &'a DeviceBuffer<u32>,
    pub first: usize,
    pub fault: FaultSink,
    pub y: &'a mut DeviceBuffer<f32>,
    pub pos: &'a mut DeviceBuffer<u32>,
    pub n_keys: &'a mut DeviceBuffer<u32>,
}

/// An NVFP4 embedding table as [`Q38Kernels::enqueue_embed_rows_nvfp4`] reads it: the code
/// and scale planes of `DevWeight::Nvfp4` and the tensor's scale.
#[derive(Clone, Copy)]
pub struct Nvfp4Rows<'a> {
    pub qs: &'a DeviceTensor<u32>,
    pub e: &'a DeviceTensor<u32>,
    pub scale: f32,
}

impl<'a> Nvfp4Rows<'a> {
    /// The resident NVFP4 matrix `dw`; `None` for another format.
    #[must_use]
    pub fn of_weight(dw: &'a DevWeight) -> Option<Self> {
        match dw {
            DevWeight::Nvfp4 { qs, e, scale, .. } => Some(Nvfp4Rows {
                qs,
                e,
                scale: *scale,
            }),
            _ => None,
        }
    }

    /// Its rows and row width, or what is wrong with its planes.
    pub(crate) fn shape(&self) -> Result<(usize, usize), String> {
        let (qs, e) = (self.qs, self.e);
        if qs.rows() == e.rows() && qs.cols() == 8 * e.cols() && e.cols() > 0 {
            Ok((e.rows(), 64 * e.cols()))
        } else {
            Err(format!(
                "NVFP4 planes qs {}x{} and e {}x{}: equal rows, 8 code words a scale word",
                qs.rows(),
                qs.cols(),
                e.rows(),
                e.cols()
            ))
        }
    }
}

/// [`Q38Kernels::enqueue_embed_rows_nvfp4`]'s arguments: [`EmbedArgs`]' over an NVFP4 table.
pub struct EmbedNvfp4Args<'a> {
    pub table: Nvfp4Rows<'a>,
    pub ids: &'a DeviceBuffer<u32>,
    pub pos0: &'a DeviceBuffer<u32>,
    pub first: usize,
    pub fault: FaultSink,
    pub y: &'a mut DeviceBuffer<f32>,
    pub pos: &'a mut DeviceBuffer<u32>,
    pub n_keys: &'a mut DeviceBuffer<u32>,
}

/// [`Q38Kernels::enqueue_embed_lookup`]'s arguments: [`EmbedArgs`]' but the
/// table, which the resident weight's own form picks, and the fault sink, the
/// engine's unlabelled one; `width` is the values a row of the outputs holds.
pub struct EmbedIo<'a> {
    pub ids: &'a DeviceBuffer<u32>,
    pub pos0: &'a DeviceBuffer<u32>,
    pub first: usize,
    pub width: usize,
    pub y: &'a mut DeviceBuffer<f32>,
    pub pos: &'a mut DeviceBuffer<u32>,
    pub n_keys: &'a mut DeviceBuffer<u32>,
}

/// [`Q38Kernels::enqueue_shared_add`]'s arguments: the host tier's routed
/// sums and the shared expert's outputs (`[m][n]` each), the router's
/// weights (`slots` a token) and the shared expert's slot among them, and
/// the output.
pub struct SharedAddArgs<'a> {
    pub hsum: &'a DeviceBuffer<f32>,
    pub sh: &'a DeviceBuffer<f32>,
    pub w: &'a DeviceBuffer<f32>,
    pub slot: usize,
    pub slots: usize,
    pub n: usize,
    pub m: usize,
    pub fault: FaultSink,
    pub y: &'a mut DeviceBuffer<f32>,
}

/// [`Q38Kernels::enqueue_card_shared_add`]'s arguments: [`SharedAddArgs`]'s
/// and the card slots' sum `acc` (`[m][n]`, `CardSlotKernels::enqueue_card_acc`
/// at ten slots).
pub struct CardSharedAddArgs<'a> {
    pub hsum: &'a DeviceBuffer<f32>,
    pub acc: &'a DeviceBuffer<f32>,
    pub sh: &'a DeviceBuffer<f32>,
    pub w: &'a DeviceBuffer<f32>,
    pub slot: usize,
    pub slots: usize,
    pub n: usize,
    pub m: usize,
    pub fault: FaultSink,
    pub y: &'a mut DeviceBuffer<f32>,
}

/// [`Q38Kernels::enqueue_card_tier_shared_add_slots`]'s arguments: `m`
/// tokens' routed slots — the card's down outputs and the tier's rows,
/// slot-major (`n` values a slot), the router's weights (`slots + 1` a token,
/// the shared expert's gate last), the card places (below `n_card`, else
/// [`HOST`]) and the tier places (below `n_tier`, else [`HOST`]) — the host
/// tier's routed sums and the shared expert's outputs (`[m][n]` each), the
/// sink and the output.
pub struct CardTierSharedAddArgs<'a> {
    pub down: &'a DeviceBuffer<f32>,
    pub trows: &'a DeviceBuffer<f32>,
    pub w: &'a DeviceBuffer<f32>,
    pub sel: &'a DeviceBuffer<u32>,
    pub tsel: &'a DeviceBuffer<u32>,
    pub hsum: &'a DeviceBuffer<f32>,
    pub sh: &'a DeviceBuffer<f32>,
    pub n: usize,
    pub m: usize,
    pub n_card: usize,
    pub n_tier: usize,
    pub fault: FaultSink,
    pub y: &'a mut DeviceBuffer<f32>,
}

/// [`Q38Kernels::enqueue_card_tier_acc`]'s arguments: [`CardTierSharedAddArgs`]'s
/// slots — the card's down outputs and the tier's rows, slot-major, the
/// router's weights, the card and the tier places — over `m` tokens of `n`
/// values, the sink and the sum. The card's rows in the load's form
/// (`card_slots::DownStore`): over BF16 rows the tier's are read rounded.
pub struct CardTierAccArgs<'a> {
    pub down: DownRows<'a>,
    pub trows: &'a DeviceBuffer<f32>,
    pub w: &'a DeviceBuffer<f32>,
    pub sel: &'a DeviceBuffer<u32>,
    pub tsel: &'a DeviceBuffer<u32>,
    pub trank: &'a DeviceBuffer<u32>,
    pub n: usize,
    pub m: usize,
    pub n_card: usize,
    pub n_tier: usize,
    pub fault: FaultSink,
    pub acc: &'a mut DeviceBuffer<f32>,
}

/// [`Q38Kernels::enqueue_tier_rows_pack`]'s arguments: a run's down outputs
/// (slot-major), tier places and ranks over `slots` slots of `n` values, the
/// tier's expert count, and the block's down outputs the run packs into, of
/// `rows_cap` rows.
pub struct TierRowsPackArgs<'a> {
    pub down: &'a DeviceBuffer<f32>,
    pub sel: &'a DeviceBuffer<u32>,
    pub rank: &'a DeviceBuffer<u32>,
    pub n: usize,
    pub slots: usize,
    pub n_tier: usize,
    pub rows_cap: usize,
    pub fault: FaultSink,
    pub rows: &'a mut DeviceBuffer<f32>,
}

/// [`Q38Kernels::enqueue_out_gate`]'s arguments: the attention output and
/// the `[q | gate]` rows it is gated by, `m` tokens of `n_head` heads, and
/// the output.
pub struct OutGateArgs<'a> {
    pub attn: &'a DeviceBuffer<f32>,
    pub qg: &'a DeviceBuffer<f32>,
    pub n_head: usize,
    pub m: usize,
    pub fault: FaultSink,
    pub y: &'a mut DeviceBuffer<f32>,
}

/// A launch of `n` threads in blocks of [`THREADS`].
fn grid(what: &'static str, n: usize) -> Result<LaunchConfig1D, GpuError> {
    let blocks = launch_u32(what, "grid", n.div_ceil(THREADS as usize))?;
    Ok(LaunchConfig1D::new(blocks, THREADS, 0))
}

/// The checks and the launch geometry every embedding lookup shares: a table of `n_rows` rows
/// of `width` values, the unit's ids, the position word and the three outputs sized to them.
/// Returns the launch (one thread a value), `first` and `n_rows` as launch words.
#[allow(
    clippy::type_complexity,
    reason = "the lookup's five buffers, named where they are read"
)]
fn embed_geometry(
    what: &'static str,
    (n_rows, width): (usize, usize),
    (ids, pos0, pos, n_keys, y): (
        &DeviceBuffer<u32>,
        &DeviceBuffer<u32>,
        &DeviceBuffer<u32>,
        &DeviceBuffer<u32>,
        &DeviceBuffer<f32>,
    ),
    first: usize,
) -> Result<(LaunchConfig1D, u32, u32), GpuError> {
    if n_rows == 0 || width == 0 {
        return Err(GpuError::shape(
            what,
            format!("embedding table {n_rows}x{width}: no rows or no values"),
        ));
    }
    let n = ids.len();
    if n == 0 {
        return Err(GpuError::shape(what, "empty ids"));
    }
    short(
        what,
        &[
            ("y", y.len(), width * n),
            ("pos0", pos0.len(), 1),
            ("pos", pos.len(), n),
            ("n_keys", n_keys.len(), n),
        ],
    )?;
    Ok((
        grid(what, width * n)?,
        launch_u32(what, "first", first)?,
        launch_u32(what, "rows", n_rows)?,
    ))
}

/// The loaded module. Owns no stream: each enqueue takes the engine stream.
pub struct Q38Kernels {
    module: q38_kernels::LoadedModule,
}

impl Q38Kernels {
    /// Load this file's device bundle into `ctx`. Load-time only.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Q38Kernels, GpuError> {
        // SAFETY: this package owns the embedded device bundle produced for
        // the module above; the launchers check its launch contracts.
        let module = unsafe { crate::shared_module!(q38_kernels, ctx)? };
        Ok(Q38Kernels { module })
    }

    /// Enqueue the embedding lookup of one unit of rows ([`EmbedArgs`],
    /// module doc): a Q8_0 table of `k = 32 · d.cols()` values a row,
    /// `qs.cols()` its `8 · d.cols()` words, or a BF16 table of `2 · w.cols()`
    /// values a row. The rows are `gguf::quant::dequant_row`'s bits.
    /// One launch. Asynchronous, allocation-free, capturable.
    pub fn enqueue_embed_rows(
        &self,
        stream: &CudaStream,
        a: EmbedArgs<'_>,
    ) -> Result<(), GpuError> {
        let what = "q38::enqueue_embed_rows";
        let (n_rows, width) = a.table.shape().map_err(|e| GpuError::shape(what, e))?;
        let (cfg, first, n_rows) = embed_geometry(
            what,
            (n_rows, width),
            (a.ids, a.pos0, &*a.pos, &*a.n_keys, &*a.y),
            a.first,
        )?;
        match a.table {
            EmbedRows::Q8_0 { qs, d } => {
                let k32 = launch_u32(what, "k32", d.cols())?;
                let prep = self.module.prepare_embed_rows_q8_0(cfg)?;
                self.module.embed_rows_q8_0(
                    stream,
                    &prep,
                    qs.buf(),
                    d.buf(),
                    a.ids,
                    a.pos0,
                    first,
                    n_rows,
                    k32,
                    a.fault,
                    a.y,
                    a.pos,
                    a.n_keys,
                )?;
            }
            EmbedRows::Bf16(w) => {
                let k2 = launch_u32(what, "k2", w.cols())?;
                let prep = self.module.prepare_embed_rows_bf16(cfg)?;
                self.module.embed_rows_bf16(
                    stream,
                    &prep,
                    w.buf(),
                    a.ids,
                    a.pos0,
                    first,
                    n_rows,
                    k2,
                    a.fault,
                    a.y,
                    a.pos,
                    a.n_keys,
                )?;
            }
        }
        Ok(())
    }

    /// [`Q38Kernels::enqueue_embed_rows`] over an NVFP4 table ([`EmbedNvfp4Args`]): `k = 64 ·
    /// e.cols()` values a row, `qs.cols()` its `8 · e.cols()` words. Each row is `scale ·
    /// gguf::quant::dequant_row`'s bits (module doc). One launch. Asynchronous,
    /// allocation-free, capturable.
    pub fn enqueue_embed_rows_nvfp4(
        &self,
        stream: &CudaStream,
        a: EmbedNvfp4Args<'_>,
    ) -> Result<(), GpuError> {
        let what = "q38::enqueue_embed_rows_nvfp4";
        let (n_rows, width) = a.table.shape().map_err(|e| GpuError::shape(what, e))?;
        if !a.table.scale.is_finite() {
            return Err(GpuError::shape(
                what,
                format!("the tensor scale must be finite, got {}", a.table.scale),
            ));
        }
        let (cfg, first, n_rows) = embed_geometry(
            what,
            (n_rows, width),
            (a.ids, a.pos0, &*a.pos, &*a.n_keys, &*a.y),
            a.first,
        )?;
        let k64 = launch_u32(what, "k64", width / 64)?;
        let prep = self.module.prepare_embed_rows_nvfp4(cfg)?;
        self.module.embed_rows_nvfp4(
            stream,
            &prep,
            a.table.qs.buf(),
            a.table.e.buf(),
            a.ids,
            a.pos0,
            first,
            n_rows,
            k64,
            a.table.scale,
            a.fault,
            a.y,
            a.pos,
            a.n_keys,
        )?;
        Ok(())
    }

    /// [`Q38Kernels::enqueue_embed_rows`] for the resident table `name` of
    /// `w`, by its form: Q8_0 planes, NVFP4 planes and BF16 words run this module's
    /// lookups, a K-quant word plane of the table's rows
    /// ([`kernels::embed`]: Q3_K, Q4_K, Q5_K, Q6_K, IQ1_M, IQ2_S, IQ3_S and IQ4_XS)
    /// [`ElemKernels::enqueue_embed_rows_kquant`](crate::elem::ElemKernels::enqueue_embed_rows_kquant)
    /// and Q5_0 packed rows
    /// [`ElemKernels::enqueue_embed_rows_q5_0`](crate::elem::ElemKernels::enqueue_embed_rows_q5_0),
    /// each an id past the table a [`FaultSite::TokenId`] and a NaN row. A
    /// table of another form, or whose rows are not `io.width` values wide, is
    /// refused by name as `what`'s. One launch. Asynchronous,
    /// allocation-free, capturable.
    pub fn enqueue_embed_lookup(
        &self,
        gpu: &Gpu,
        what: &'static str,
        (w, name): (&Weights, &str),
        io: EmbedIo<'_>,
    ) -> Result<(), GpuError> {
        let EmbedIo {
            ids,
            pos0,
            first,
            width,
            y,
            pos,
            n_keys,
        } = io;
        let wide = |got: usize| {
            GpuError::shape(
                what,
                format!("{name} rows are {got} values wide; the unit's rows hold {width}"),
            )
        };
        let stream = gpu.stream();
        let table = match w.resident(what, name)? {
            DevWeight::KQuant { ty, w: words, k } if kernels::embed(*ty).is_some() => {
                if *k != width {
                    return Err(wide(*k));
                }
                return gpu.elem().enqueue_embed_rows_kquant(
                    stream,
                    *ty,
                    EmbedRowsArgs {
                        w: words,
                        ids,
                        pos0,
                        first,
                        y,
                        pos,
                        n_keys,
                    },
                );
            }
            DevWeight::Q5_0 { w: packed, k } => {
                if *k != width {
                    return Err(wide(*k));
                }
                return gpu.elem().enqueue_embed_rows_q5_0(
                    stream,
                    EmbedRowsArgs {
                        w: packed,
                        ids,
                        pos0,
                        first,
                        y,
                        pos,
                        n_keys,
                    },
                    *k,
                );
            }
            dw @ DevWeight::Nvfp4 { .. } => {
                let table = Nvfp4Rows::of_weight(dw)
                    .ok_or_else(|| GpuError::tensor(what, name, "NVFP4 code and scale planes"))?;
                let got = table.shape().map_err(|e| GpuError::shape(what, e))?.1;
                if got != width {
                    return Err(wide(got));
                }
                return self.enqueue_embed_rows_nvfp4(
                    stream,
                    EmbedNvfp4Args {
                        table,
                        ids,
                        pos0,
                        first,
                        fault: gpu.unlabelled_sink(),
                        y,
                        pos,
                        n_keys,
                    },
                );
            }
            dw => EmbedRows::of_weight(dw).ok_or_else(|| {
                GpuError::tensor(
                    what,
                    name,
                    "Q3_K..Q6_K rows, Q5_0 packed rows, Q8_0 planes, NVFP4 planes or BF16 words",
                )
            })?,
        };
        let got = table.shape().map_err(|e| GpuError::shape(what, e))?.1;
        if got != width {
            return Err(wide(got));
        }
        self.enqueue_embed_rows(
            stream,
            EmbedArgs {
                table,
                ids,
                pos0,
                first,
                fault: gpu.unlabelled_sink(),
                y,
                pos,
                n_keys,
            },
        )
    }

    /// Enqueue `y = attn · σ(gate)` over `m` tokens of `n_head` heads of
    /// [`HEAD`] ([`OutGateArgs`], module doc): `attn` and `y`
    /// `m·n_head·HEAD`, `qg` the `[q | gate]` rows, `m·n_head·2·HEAD`. One
    /// launch. Asynchronous, allocation-free, capturable.
    pub fn enqueue_out_gate(
        &self,
        stream: &CudaStream,
        a: OutGateArgs<'_>,
    ) -> Result<(), GpuError> {
        let OutGateArgs {
            attn,
            qg,
            n_head,
            m,
            fault,
            y,
        } = a;
        let what = "q38::enqueue_out_gate";
        let n = HEAD * n_head * m;
        if n == 0 {
            return Err(GpuError::shape(what, "no head or no token"));
        }
        short(
            what,
            &[
                ("attn", attn.len(), n),
                ("qg", qg.len(), 2 * n),
                ("y", y.len(), n),
            ],
        )?;
        let cfg = grid(what, n)?;
        let prep = self.module.prepare_gqa_out_gate_f32(cfg)?;
        self.module.gqa_out_gate_f32(
            stream,
            &prep,
            attn,
            qg,
            launch_u32(what, "n_head", n_head)?,
            launch_u32(what, "m", m)?,
            fault,
            y,
        )?;
        Ok(())
    }

    /// Enqueue the shared expert's gated sum ([`SharedAddArgs`], module
    /// doc). One launch. Asynchronous, allocation-free, capturable.
    pub fn enqueue_shared_add(
        &self,
        stream: &CudaStream,
        a: SharedAddArgs<'_>,
    ) -> Result<(), GpuError> {
        let what = "q38::enqueue_shared_add";
        let nm = a.n * a.m;
        if nm == 0 || a.slot >= a.slots {
            return Err(GpuError::shape(
                what,
                format!(
                    "{} values of {} tokens, slot {} of {}",
                    a.n, a.m, a.slot, a.slots
                ),
            ));
        }
        short(
            what,
            &[
                ("hsum", a.hsum.len(), nm),
                ("sh", a.sh.len(), nm),
                ("w", a.w.len(), a.slots * a.m),
                ("y", a.y.len(), nm),
            ],
        )?;
        let cfg = grid(what, nm)?;
        let prep = self.module.prepare_q38_shared_add(cfg)?;
        self.module.q38_shared_add(
            stream,
            &prep,
            a.hsum,
            a.sh,
            a.w,
            launch_u32(what, "slot", a.slot)?,
            launch_u32(what, "slots", a.slots)?,
            launch_u32(what, "n", a.n)?,
            launch_u32(what, "m", a.m)?,
            a.fault,
            a.y,
        )?;
        Ok(())
    }

    /// Enqueue the combine with the card sum ([`CardSharedAddArgs`], module
    /// doc): the host's sum, then the card's, then the shared expert's gated
    /// output. One launch. Asynchronous, allocation-free, capturable.
    pub fn enqueue_card_shared_add(
        &self,
        stream: &CudaStream,
        a: CardSharedAddArgs<'_>,
    ) -> Result<(), GpuError> {
        let what = "q38::enqueue_card_shared_add";
        let nm = a.n * a.m;
        if nm == 0 || a.slot >= a.slots {
            return Err(GpuError::shape(
                what,
                format!(
                    "{} values of {} tokens, slot {} of {}",
                    a.n, a.m, a.slot, a.slots
                ),
            ));
        }
        short(
            what,
            &[
                ("hsum", a.hsum.len(), nm),
                ("acc", a.acc.len(), nm),
                ("sh", a.sh.len(), nm),
                ("w", a.w.len(), a.slots * a.m),
                ("y", a.y.len(), nm),
            ],
        )?;
        let cfg = grid(what, nm)?;
        let prep = self.module.prepare_q38_card_shared_add(cfg)?;
        self.module.q38_card_shared_add(
            stream,
            &prep,
            a.hsum,
            a.acc,
            a.sh,
            a.w,
            launch_u32(what, "slot", a.slot)?,
            launch_u32(what, "slots", a.slots)?,
            launch_u32(what, "n", a.n)?,
            launch_u32(what, "m", a.m)?,
            a.fault,
            a.y,
        )?;
        Ok(())
    }

    /// Enqueue the join of a tier layer ([`CardTierSharedAddArgs`], module
    /// doc): the card's and the tier's slots' sum in slot order, then the
    /// combine with the host's sum and the shared expert's gated output.
    /// The router's `slots` a token are `SLOTS_8` or `SLOTS`, its weights'
    /// pitch `slots + 1`: `down` and `trows` `slots·n·m` values, `w`
    /// `(slots + 1)·m`, `sel` and `tsel` `slots·m`, `hsum`, `sh` and `y`
    /// `n·m`. A layer with no card or no tier expert is refused by name: the
    /// card alone joins by [`Q38Kernels::enqueue_card_shared_add`]. One
    /// launch. Asynchronous, allocation-free, capturable.
    pub fn enqueue_card_tier_shared_add_slots(
        &self,
        stream: &CudaStream,
        slots: usize,
        a: CardTierSharedAddArgs<'_>,
    ) -> Result<(), GpuError> {
        let what = "q38::enqueue_card_tier_shared_add_slots";
        let nm = a.n * a.m;
        if nm == 0 || a.n_card == 0 || a.n_tier == 0 {
            return Err(GpuError::shape(
                what,
                format!(
                    "{} values of {} tokens over a card of {} experts and a tier of {}: at least \
                     one of each",
                    a.n, a.m, a.n_card, a.n_tier
                ),
            ));
        }
        let w_pitch = slots + 1;
        short(
            what,
            &[
                ("down", a.down.len(), slots * nm),
                ("trows", a.trows.len(), slots * nm),
                ("w", a.w.len(), w_pitch * a.m),
                ("sel", a.sel.len(), slots * a.m),
                ("tsel", a.tsel.len(), slots * a.m),
                ("hsum", a.hsum.len(), nm),
                ("sh", a.sh.len(), nm),
                ("y", a.y.len(), nm),
            ],
        )?;
        let cfg = grid(what, nm)?;
        macro_rules! launch {
            ($prepare:ident, $entry:ident) => {{
                let prep = self.module.$prepare(cfg)?;
                self.module.$entry(
                    stream,
                    &prep,
                    a.down,
                    a.trows,
                    a.w,
                    a.sel,
                    a.tsel,
                    a.hsum,
                    a.sh,
                    launch_u32(what, "n", a.n)?,
                    launch_u32(what, "m", a.m)?,
                    launch_u32(what, "n_card", a.n_card)?,
                    launch_u32(what, "n_tier", a.n_tier)?,
                    a.fault,
                    a.y,
                )?;
            }};
        }
        match slots {
            SLOTS => launch!(prepare_q38_card_tier_shared_add, q38_card_tier_shared_add),
            SLOTS_8 => launch!(
                prepare_q38_card_tier_shared_add_8,
                q38_card_tier_shared_add_8
            ),
            _ => {
                return Err(GpuError::shape(
                    what,
                    format!("slots = {slots}: supported counts are {SLOT_COUNTS:?}"),
                ));
            }
        }
        Ok(())
    }

    /// Enqueue a ubatch tier layer's join sum ([`CardTierAccArgs`],
    /// `q38_card_tier_acc`): the card's and the tier's slots in slot order
    /// into `acc`, which [`Q38Kernels::enqueue_card_shared_add`] then
    /// combines; over BF16 card rows `q38_card_tier_acc_bf16`, the tier's
    /// rows rounded. `down` and `trows` `SLOTS·n·m` values, `w` `W_PITCH·m`,
    /// `sel`, `tsel` and `trank` `SLOTS·m`, `acc` `n·m`. A layer with no card or no
    /// tier expert is refused by name. One launch. Asynchronous,
    /// allocation-free, capturable.
    pub fn enqueue_card_tier_acc(
        &self,
        stream: &CudaStream,
        a: CardTierAccArgs<'_>,
    ) -> Result<(), GpuError> {
        self.enqueue_card_tier_acc_slots(stream, SLOTS, a)
    }

    /// [`Q38Kernels::enqueue_card_tier_acc`] for a router of `slots` routed
    /// slots (`SLOTS_8` or `SLOTS`, weights pitch `slots + 1`).
    pub fn enqueue_card_tier_acc_slots(
        &self,
        stream: &CudaStream,
        slots: usize,
        a: CardTierAccArgs<'_>,
    ) -> Result<(), GpuError> {
        let what = "q38::enqueue_card_tier_acc";
        let nm = a.n * a.m;
        if nm == 0 || a.n_card == 0 || a.n_tier == 0 {
            return Err(GpuError::shape(
                what,
                format!(
                    "{} values of {} tokens over a card of {} experts and a tier of {}: at least \
                     one of each",
                    a.n, a.m, a.n_card, a.n_tier
                ),
            ));
        }
        let w_pitch = slots + 1;
        short(
            what,
            &[
                ("down", a.down.cells(), slots * nm),
                ("trows", a.trows.len(), slots * nm),
                ("w", a.w.len(), w_pitch * a.m),
                ("sel", a.sel.len(), slots * a.m),
                ("tsel", a.tsel.len(), slots * a.m),
                ("trank", a.trank.len(), slots * a.m),
                ("acc", a.acc.len(), nm),
            ],
        )?;
        let cfg = grid(what, nm)?;
        macro_rules! launch {
            ($prepare:ident, $entry:ident, $down:expr) => {{
                let prep = self.module.$prepare(cfg)?;
                self.module.$entry(
                    stream,
                    &prep,
                    $down,
                    a.trows,
                    a.w,
                    a.sel,
                    a.tsel,
                    a.trank,
                    launch_u32(what, "n", a.n)?,
                    launch_u32(what, "m", a.m)?,
                    launch_u32(what, "n_card", a.n_card)?,
                    launch_u32(what, "n_tier", a.n_tier)?,
                    a.fault,
                    a.acc,
                )?;
            }};
        }
        match (slots, a.down) {
            (SLOTS, DownRows::F32(d)) => launch!(prepare_q38_card_tier_acc, q38_card_tier_acc, d),
            (SLOTS, DownRows::Bf16(d)) => {
                launch!(prepare_q38_card_tier_acc_bf16, q38_card_tier_acc_bf16, d)
            }
            (SLOTS_8, DownRows::F32(d)) => {
                launch!(prepare_q38_card_tier_acc_8, q38_card_tier_acc_8, d)
            }
            (SLOTS_8, DownRows::Bf16(d)) => launch!(
                prepare_q38_card_tier_acc_bf16_8,
                q38_card_tier_acc_bf16_8,
                d
            ),
            _ => {
                return Err(GpuError::shape(
                    what,
                    format!("slots = {slots}: supported counts are {SLOT_COUNTS:?}"),
                ));
            }
        }
        Ok(())
    }

    /// Enqueue a tier route's expert ids from its first `slots` places
    /// (`q38_tier_ids`): a tier place as it is, [`HOST`] as `n_tier`. A
    /// tier of no expert, no slot, and buffers short of `slots` are refused
    /// by name. One launch. Asynchronous, allocation-free, capturable.
    pub fn enqueue_tier_ids(
        &self,
        stream: &CudaStream,
        sel: &DeviceBuffer<u32>,
        (slots, n_tier): (usize, usize),
        ids: &mut DeviceBuffer<u32>,
    ) -> Result<(), GpuError> {
        let what = "q38::enqueue_tier_ids";
        if slots == 0 || n_tier == 0 {
            return Err(GpuError::shape(
                what,
                format!("{slots} slots over a tier of {n_tier} experts: at least one of each"),
            ));
        }
        short(
            what,
            &[("sel", sel.len(), slots), ("ids", ids.len(), slots)],
        )?;
        let cfg = grid(what, slots)?;
        let prep = self.module.prepare_q38_tier_ids(cfg)?;
        self.module.q38_tier_ids(
            stream,
            &prep,
            sel,
            launch_u32(what, "slots", slots)?,
            launch_u32(what, "n_tier", n_tier)?,
            ids,
        )?;
        Ok(())
    }

    /// Enqueue the ranks of the first `slots` places' tier slots
    /// (`q38_tier_rank`): a tier slot's rank among them, [`HOST`] for every
    /// other slot. A tier of no expert, no slot, and buffers short of `slots`
    /// are refused by name. One launch of one block. Asynchronous,
    /// allocation-free, capturable.
    pub fn enqueue_tier_rank(
        &self,
        stream: &CudaStream,
        sel: &DeviceBuffer<u32>,
        (slots, n_tier): (usize, usize),
        rank: &mut DeviceBuffer<u32>,
    ) -> Result<(), GpuError> {
        let what = "q38::enqueue_tier_rank";
        if slots == 0 || n_tier == 0 {
            return Err(GpuError::shape(
                what,
                format!("{slots} slots over a tier of {n_tier} experts: at least one of each"),
            ));
        }
        short(
            what,
            &[("sel", sel.len(), slots), ("rank", rank.len(), slots)],
        )?;
        let threads = launch_u32(what, "threads", 32 * RANK_WARPS)?;
        let prep = self
            .module
            .prepare_q38_tier_rank(LaunchConfig1D::new(1, threads, 0))?;
        self.module.q38_tier_rank(
            stream,
            &prep,
            sel,
            launch_u32(what, "slots", slots)?,
            launch_u32(what, "n_tier", n_tier)?,
            rank,
        )?;
        Ok(())
    }

    /// Enqueue a run's tier slots' rows packed into the block's down outputs
    /// at their ranks ([`TierRowsPackArgs`], `q38_tier_rows_pack`): `down`
    /// `n·slots` values, `sel` and `rank` `slots`, `rows` `n·rows_cap`. A
    /// tier of no expert, no value, and buffers short of them are refused by
    /// name. One launch. Asynchronous, allocation-free, capturable.
    pub fn enqueue_tier_rows_pack(
        &self,
        stream: &CudaStream,
        a: TierRowsPackArgs<'_>,
    ) -> Result<(), GpuError> {
        let what = "q38::enqueue_tier_rows_pack";
        let ns = a.n * a.slots;
        if ns == 0 || a.n_tier == 0 || a.rows_cap == 0 {
            return Err(GpuError::shape(
                what,
                format!(
                    "{} slots of {} values over a tier of {} experts into {} rows: at least one \
                     of each",
                    a.slots, a.n, a.n_tier, a.rows_cap
                ),
            ));
        }
        short(
            what,
            &[
                ("down", a.down.len(), ns),
                ("sel", a.sel.len(), a.slots),
                ("rank", a.rank.len(), a.slots),
                ("rows", a.rows.len(), a.n * a.rows_cap),
            ],
        )?;
        let cfg = grid(what, ns)?;
        let prep = self.module.prepare_q38_tier_rows_pack(cfg)?;
        self.module.q38_tier_rows_pack(
            stream,
            &prep,
            a.down,
            a.sel,
            a.rank,
            launch_u32(what, "n", a.n)?,
            launch_u32(what, "slots", a.slots)?,
            launch_u32(what, "n_tier", a.n_tier)?,
            launch_u32(what, "rows_cap", a.rows_cap)?,
            a.fault,
            a.rows,
        )?;
        Ok(())
    }

    /// Collapse 4 F32 hyper-connection streams `[m][4][hidden]` into their
    /// per-token mean `[m][hidden]` (`q38_hc_stream_mean_f32`).
    pub fn enqueue_hc_stream_mean_f32(
        &self,
        stream: &CudaStream,
        res: &DeviceBuffer<f32>,
        (hidden, m): (usize, usize),
        out: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "q38::enqueue_hc_stream_mean_f32";
        let total = hidden * m;
        if total == 0 {
            return Err(GpuError::shape(what, "empty hidden or m"));
        }
        short(
            what,
            &[("res", res.len(), 4 * total), ("out", out.len(), total)],
        )?;
        let cfg = grid(what, total)?;
        let prep = self.module.prepare_q38_hc_stream_mean_f32(cfg)?;
        self.module.q38_hc_stream_mean_f32(
            stream,
            &prep,
            res,
            launch_u32(what, "hidden", hidden)?,
            launch_u32(what, "m", m)?,
            out,
        )?;
        Ok(())
    }

    /// Collapse 4 BF16 hyper-connection streams `[m][4][hidden]` into their
    /// per-token F32 mean `[m][hidden]` (`q38_hc_stream_mean_bf16`).
    pub fn enqueue_hc_stream_mean_bf16(
        &self,
        stream: &CudaStream,
        res: &DeviceBuffer<u16>,
        (hidden, m): (usize, usize),
        out: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "q38::enqueue_hc_stream_mean_bf16";
        let total = hidden * m;
        if total == 0 {
            return Err(GpuError::shape(what, "empty hidden or m"));
        }
        short(
            what,
            &[("res", res.len(), 4 * total), ("out", out.len(), total)],
        )?;
        let cfg = grid(what, total)?;
        let prep = self.module.prepare_q38_hc_stream_mean_bf16(cfg)?;
        self.module.q38_hc_stream_mean_bf16(
            stream,
            &prep,
            res,
            launch_u32(what, "hidden", hidden)?,
            launch_u32(what, "m", m)?,
            out,
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fault::FaultSite;
    use crate::test_gguf::{
        NV_BLOCK_BYTES, NV_BLOCK_VALUES, Rng, f32_tensor, nvfp4_host_rows, nvfp4_random,
        nvfp4_tensors, write_file,
    };
    use gguf::Split;

    /// Rows of the table of the embedding test and their width: four blocks a row.
    const ROWS: usize = 16;
    const K: usize = 4 * NV_BLOCK_VALUES;
    /// The tensor scale of Muse Glimmer's embedding.
    const SCALE: f32 = 0.001_069_568_4;

    /// A table of `ROWS` NVFP4 rows whose bytes run every code byte (`0..=255`) and every defined
    /// scale byte (`0..=0x7E`): code byte `n` of the table is `167·n mod 256` (167 is odd, so each run
    /// of 256 bytes holds every value once) and scale byte `n` is `n mod 127`.
    fn every_byte() -> Vec<u8> {
        let (mut codes, mut scales) = (0usize, 0usize);
        let mut out = Vec::with_capacity(ROWS * K / NV_BLOCK_VALUES * NV_BLOCK_BYTES);
        for _ in 0..ROWS * K / NV_BLOCK_VALUES {
            for _ in 0..4 {
                out.push((scales % 127) as u8);
                scales += 1;
            }
            for _ in 0..32 {
                out.push((codes.wrapping_mul(167) % 256) as u8);
                codes += 1;
            }
        }
        out
    }

    /// The embedding rows of an NVFP4 table are the host's `scale · dequant_row` bit for bit, at
    /// every code byte and every defined scale byte, with the position and live key count of each
    /// row; an id past the table raises `TokenId` and writes a NaN row and no other row. Mutant:
    /// the tensor scale left out of the value.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_embed_rows_nvfp4_are_the_hosts_rows_bit_for_bit() {
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let mut random = Rng(0x9e37_79b9_7f4a_7c15);
        for (tag, bytes) in [
            ("embed-nvfp4-every", every_byte()),
            ("embed-nvfp4-random", nvfp4_random(ROWS, K, &mut random)),
        ] {
            let mut tensors = nvfp4_tensors("token_embd", (ROWS, K), bytes.clone(), SCALE).to_vec();
            tensors.push(f32_tensor("unrelated.weight", &[1.0]));
            let path = write_file(tag, &tensors);
            let dir = path.parent().expect("the file's directory").to_path_buf();
            let split = Split::open(&path).expect("the file opens");
            let w = Weights::load_where(gpu.stream(), &split, |n| n.starts_with("token_embd"))
                .expect("resident");
            let want = nvfp4_host_rows(&bytes, ROWS, K, SCALE);
            let kernels = Q38Kernels::load(gpu.context()).expect("the kernels");
            let stream = gpu.stream();

            // Every row, in reverse order, then an id past the table.
            let mut ids: Vec<u32> = (0..ROWS as u32).rev().collect();
            ids.push(ROWS as u32);
            let n = ids.len();
            let ids_dev = DeviceBuffer::from_host(stream, &ids).expect("ids");
            let pos0 = DeviceBuffer::from_host(stream, &[40u32]).expect("pos0");
            let mut y = DeviceBuffer::<f32>::zeroed(stream, n * K).expect("y");
            let mut pos = DeviceBuffer::<u32>::zeroed(stream, n).expect("pos");
            let mut n_keys = DeviceBuffer::<u32>::zeroed(stream, n).expect("n_keys");
            gpu.take_fault().expect("a clean fault word");
            kernels
                .enqueue_embed_lookup(
                    &gpu,
                    "hw_embed_rows_nvfp4",
                    (&w, "token_embd.weight"),
                    EmbedIo {
                        ids: &ids_dev,
                        pos0: &pos0,
                        first: 3,
                        width: K,
                        y: &mut y,
                        pos: &mut pos,
                        n_keys: &mut n_keys,
                    },
                )
                .expect("the lookup");
            stream.synchronize().expect("synchronized");
            let (y, pos, n_keys) = (
                y.to_host_vec(stream).expect("y"),
                pos.to_host_vec(stream).expect("pos"),
                n_keys.to_host_vec(stream).expect("n_keys"),
            );
            for (t, &id) in ids.iter().enumerate().take(ROWS) {
                let row = &y[t * K..(t + 1) * K];
                let host = &want[id as usize * K..(id as usize + 1) * K];
                let differing = row
                    .iter()
                    .zip(host)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                assert_eq!(differing, 0, "{tag}: row {id}: values off the host's bits");
            }
            assert!(
                y[ROWS * K..].iter().all(|v| v.is_nan()),
                "{tag}: the row of an id past the table is NaN"
            );
            for t in 0..n {
                assert_eq!(
                    (pos[t], n_keys[t]),
                    (43 + t as u32, 44 + t as u32),
                    "{tag}: row {t}"
                );
            }
            let fault = gpu
                .take_fault()
                .expect("a readable fault")
                .expect("a fault");
            assert_eq!(
                (fault.code, fault.sites),
                (FaultSite::TokenId as u32, 1 << FaultSite::TokenId as u32),
                "{tag}"
            );
            drop(w);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// The embedding a load leaves on the host is the card's table bit for bit to the lookup, in
    /// each of its forms (one plane of blocks, two planes, two planes and a scale): the card takes
    /// no byte of it, its planes read back as the card's, and a weight that lies there is not
    /// moved out of the set. Mutant: the ring copies nothing into the host's page, whose rows are
    /// then zeros.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_table_read_on_the_host_is_the_cards_bit_for_bit() {
        use ::model::placement::{
            Device, ModelTensor, ModelTensors, Role, Row, SlabPlace, whole_on_card,
        };
        const NAME: &str = "token_embd.weight";
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let stream = gpu.stream();
        let kernels = Q38Kernels::load(gpu.context()).expect("the kernels");
        let mut rng = Rng(0x2545_f491_4f6c_dd1d);
        let one = |ty: gguf::GgmlType, k: usize, rng: &mut Rng| {
            let bytes = (k as u64 / ty.blck_size().expect("a block"))
                * ty.type_size().expect("a size")
                * ROWS as u64;
            let bytes: Vec<u8> = (0..bytes).map(|_| (rng.next() >> 56) as u8).collect();
            vec![(NAME.to_string(), vec![k as u64, ROWS as u64], ty, bytes)]
        };
        let nvfp4 = nvfp4_random(ROWS, K, &mut rng);
        // IQ3_S rows are whole words from two super-blocks of 110 bytes.
        for (tag, k, tensors) in [
            (
                "table-iq3s",
                2 * K,
                one(gguf::GgmlType::IQ3_S, 2 * K, &mut rng),
            ),
            ("table-q8", K, one(gguf::GgmlType::Q8_0, K, &mut rng)),
            (
                "table-nvfp4",
                K,
                nvfp4_tensors("token_embd", (ROWS, K), nvfp4, SCALE).to_vec(),
            ),
        ] {
            let path = write_file(tag, &tensors);
            let dir = path.parent().expect("the file's directory").to_path_buf();
            let split = Split::open(&path).expect("the file opens");
            let (_, info) = split.find(NAME).expect("the table");
            let model = ModelTensors {
                tensors: vec![ModelTensor {
                    name: NAME.to_string(),
                    shard: 0,
                    layer: None,
                    role: Role::TokenEmbedding,
                    ty: info.ty,
                    dims: info.dims.clone(),
                    file_bytes: info.nbytes,
                    gathered_rows: Some(1),
                }],
                layers: 1,
                experts: 1,
                experts_used: 1,
                bf16_words: |_| false,
                dense_slab: Some(|_| SlabPlace::Yields),
            };
            let mut row = whole_on_card(0, &model.tensors[0], 0, &model).expect("a row");
            let load = |row: &Row| {
                Weights::load_rows(stream, &split, &model, std::slice::from_ref(row), 0)
                    .expect("the load")
            };
            let on_card = load(&row);
            row.segments[0].device = Device::Host;
            let mut on_host = load(&row);
            assert!(on_card.resident_bytes() > 0, "{tag}");
            assert_eq!(on_host.resident_bytes(), 0, "{tag}: no byte on the card");

            let ids: Vec<u32> = (0..ROWS as u32).rev().collect();
            let ids_dev = DeviceBuffer::from_host(stream, &ids).expect("ids");
            let pos0 = DeviceBuffer::from_host(stream, &[0u32]).expect("pos0");
            let rows = |w: &Weights| {
                let mut y = DeviceBuffer::<f32>::zeroed(stream, ROWS * k).expect("y");
                let mut pos = DeviceBuffer::<u32>::zeroed(stream, ROWS).expect("pos");
                let mut n_keys = DeviceBuffer::<u32>::zeroed(stream, ROWS).expect("n_keys");
                let io = EmbedIo {
                    ids: &ids_dev,
                    pos0: &pos0,
                    first: 0,
                    width: k,
                    y: &mut y,
                    pos: &mut pos,
                    n_keys: &mut n_keys,
                };
                kernels
                    .enqueue_embed_lookup(&gpu, "hw_table", (w, NAME), io)
                    .expect("the lookup");
                let y = y.to_host_vec(stream).expect("y");
                y.into_iter().map(f32::to_bits).collect::<Vec<_>>()
            };
            let (card, host) = (rows(&on_card), rows(&on_host));
            assert!(card.iter().any(|&b| b << 1 != 0), "{tag}: rows of values");
            assert!(card == host, "{tag}: the rows of the host's table differ");

            let plane = |w: &Weights| match w.get(NAME) {
                Some(DevWeight::KQuant { w: p, .. }) => w.to_host(stream, p.buf()),
                Some(DevWeight::Q8_0 { qs, .. } | DevWeight::Nvfp4 { qs, .. }) => {
                    w.to_host(stream, qs.buf())
                }
                _ => panic!("{tag}: a resident table"),
            };
            assert_eq!(
                plane(&on_host).expect("the host's plane"),
                plane(&on_card).expect("the card's plane"),
                "{tag}"
            );
            let taken =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| on_host.take(NAME)));
            assert!(taken.is_err(), "{tag}: a view is not taken out of its set");
            drop((on_card, on_host));
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// A planes table that is no NVFP4 weight, or whose width is not the unit's, is refused by
    /// name before any launch.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_embed_rows_nvfp4_refuse_a_width_the_unit_does_not_hold() {
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let mut rng = Rng(7);
        let bytes = nvfp4_random(ROWS, K, &mut rng);
        let path = write_file(
            "embed-nvfp4-width",
            &nvfp4_tensors("token_embd", (ROWS, K), bytes, SCALE),
        );
        let dir = path.parent().expect("the file's directory").to_path_buf();
        let split = Split::open(&path).expect("the file opens");
        let w = Weights::load_where(gpu.stream(), &split, |_| true).expect("resident");
        let stream = gpu.stream();
        let ids = DeviceBuffer::from_host(stream, &[0u32]).expect("ids");
        let pos0 = DeviceBuffer::from_host(stream, &[0u32]).expect("pos0");
        let mut y = DeviceBuffer::<f32>::zeroed(stream, 2 * K).expect("y");
        let mut pos = DeviceBuffer::<u32>::zeroed(stream, 1).expect("pos");
        let mut n_keys = DeviceBuffer::<u32>::zeroed(stream, 1).expect("n_keys");
        let kernels = Q38Kernels::load(gpu.context()).expect("the kernels");
        let e = kernels
            .enqueue_embed_lookup(
                &gpu,
                "hw_embed_width",
                (&w, "token_embd.weight"),
                EmbedIo {
                    ids: &ids,
                    pos0: &pos0,
                    first: 0,
                    width: 2 * K,
                    y: &mut y,
                    pos: &mut pos,
                    n_keys: &mut n_keys,
                },
            )
            .expect_err("a table of another width");
        let text = e.to_string();
        assert!(
            text.contains("token_embd.weight rows are 256 values wide")
                && text.contains("the unit's rows hold 512"),
            "{text}"
        );
        drop(w);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
