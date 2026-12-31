//! The routed down of a card layer without a host leg, the token's slots summed
//! and the shared expert's gated output added, in one launch: Q5_K
//! (`q5k_down_join`) and Q6_K (`q6k_down_join`) rows of two super-blocks (512
//! values), each output the bits of `q5k_gemv_sel` or `q6k_gemv_sel` followed
//! by [`crate::card_slots`]' join. A down of raw i-quant or Q2_K blocks runs the same block
//! ([`join_block`]) over its own rows: `raw_down_join.rs`.
//!
//! Why one launch: the down, then the sum over its rows, wait for one another,
//! and a launch that waits costs its boundary and one trip to memory whatever
//! its bytes. Here a block holds a token's four rows, a warp a slot: the slots'
//! values meet in the block's shared memory, so nothing waits on a count in
//! memory.
//!
//! Why four rows a warp: a 512-value row is one iteration of either walk, so a
//! warp that takes one row asks memory for 352 or 420 bytes, waits, and ends;
//! and Walk A's iteration spans four super-blocks, so half the lanes of a
//! Q5_K row's warp hold nothing. A warp here asks for four rows of one expert
//! at once and for the slot's activation once, before it computes anything.
//!
//! Rows: warp `j` of block `b` takes slot `8t + j` and weight rows `4r .. 4r + 4`
//! of its expert, `b = t · n / 4 + r`. Q6_K: every lane holds its sixteenth of a
//! super-block of all four rows, as in the one-row walk. Q5_K: lanes 0..16 hold
//! rows 0 and 2, lanes 16..32 rows 1 and 3, lane `l & 15` what lane `l & 15` of
//! the one-row walk holds; the sixteen lanes that walk leaves at 0.0 are the
//! first butterfly step here left out, whose sum is the value unchanged (a
//! partial starts at +0.0, so it is never −0.0).

use super::q5k::Q5k;
use super::walk::SbDecode;
use crate::card_slots::join_value;
use crate::cores::{
    funnel16, half_to_f32, ldcs, q4k_acc, q4k_sub_value, q6k_chain, q6k_dequant, q6k_sub_scale,
    wait_for_last,
};
use crate::fault::{FaultSink, FaultSite};
use crate::hybrid::HOST;
use crate::iq_sel::stack_experts;
use crate::raw_down_join::{RawDownJoinKernels, raw_type, unread};
use crate::tensor::{DeviceTensor, Q8Act};
use crate::{GpuError, launch_u32};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::dotprod::dp4a_s32;
use cuda_device::{
    DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, thread, warp,
};
use cuda_host::cuda_module;
use gguf::quant::GgmlType;
use std::sync::Arc;

/// Super-blocks of a row.
pub(crate) const N_SB: usize = 2;
/// Rows a warp takes.
pub(crate) const ROWS: usize = 4;
/// Bytes of a Q6_K row, words of a Q5_K one.
const Q6K_ROW: usize = 210 * N_SB;
const Q5K_ROW: usize = Q5k::WORDS * N_SB;

/// Slots of a token the join sums: a warp each.
pub(crate) const SLOTS: usize = 8;

/// The slots' columns as the quantizer launch wrote them: `q` the Walk A plane
/// (`W` 8) or the Q6_K one (`W` 4), `s8` read at `W` 8 alone.
#[derive(Clone, Copy)]
struct Columns<'a> {
    q: &'a [u32],
    s8: &'a [i32],
    d8: &'a [f32],
}

impl Columns<'_> {
    /// Slot `slot`'s codes for the lane whose values start at `16 · g` (Q6_K,
    /// `W` 4, `g` the lane) or `32 · g` (Q5_K, `W` 8, `g < 16`), `W` words of
    /// four, the sum of those codes and their 128-value block's scale.
    ///
    /// # Safety
    /// `slot` is below the slots the columns hold and the values are inside a
    /// 512-value row.
    #[inline(always)]
    #[allow(
        clippy::needless_range_loop,
        reason = "a range `for` is the loop the unroller recognizes"
    )]
    unsafe fn lane<const W: usize>(self, slot: usize, g: usize) -> ([u32; W], i32, f32) {
        let mut q = [0u32; W];
        for i in 0..W {
            thread::__unroll_config::<0>();
            // SAFETY: a slot's column is 32·W words, g < 32.
            q[i] = unsafe { *self.q.get_unchecked(32 * (W * slot + i) + g) };
        }
        // SAFETY: a slot's column is 16 sums and 4 scales; g·4W < 512.
        unsafe {
            let b = if W == 8 {
                *self.s8.get_unchecked(16 * slot + g)
            } else {
                0
            };
            (q, b, *self.d8.get_unchecked(4 * slot + g * 4 * W / 128))
        }
    }
}

/// The [`ROWS`] Q5_K rows from weight row `row_w`: `row_dot_1col`'s sum of
/// each, whole on lanes 0..16. The lower half of the warp walks rows 0 and 2,
/// the upper rows 1 and 3.
///
/// # Safety
/// The four rows are inside `w`, and `slot` as [`Columns::lane`]'s.
#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
unsafe fn q5k_rows(
    w: &[u32],
    row_w: usize,
    act: Columns<'_>,
    slot: usize,
    lane: usize,
) -> [f32; ROWS] {
    let (half, l) = (lane >> 4, lane & 15);
    let (s, grp) = (l & 7, l >> 3);
    let mut vi = [[0u32; 8]; 2];
    let mut cda = [0.0f32; 2];
    let mut cdb = [0.0f32; 2];
    for t in 0..2 {
        thread::__unroll_config::<0>();
        let at = (row_w + 2 * t + half) * Q5K_ROW + Q5k::WORDS * grp;
        // SAFETY: the row is one of the four, grp < 2 and s < 8.
        (vi[t], cda[t], cdb[t]) = unsafe { Q5k::decode(w, at, s) };
    }
    // SAFETY: this fn's contract; l < 16.
    let (qv, b, e) = unsafe { act.lane::<8>(slot, l) };
    let mut out = [0.0f32; ROWS];
    for t in 0..2 {
        thread::__unroll_config::<0>();
        let mut a = 0i32;
        for i in 0..8 {
            thread::__unroll_config::<0>();
            a = dp4a_s32(vi[t][i], qv[i], a);
        }
        let mut f = q4k_acc(0.0, q4k_sub_value(a, b, cda[t], cdb[t]), e, false);
        f = f + warp::shuffle_xor_f32(f, 8);
        f = f + warp::shuffle_xor_f32(f, 4);
        f = f + warp::shuffle_xor_f32(f, 2);
        f = f + warp::shuffle_xor_f32(f, 1);
        out[2 * t] = f;
        out[2 * t + 1] = warp::shuffle_xor_f32(f, 16);
    }
    out
}

/// The [`ROWS`] Q6_K rows from weight row `row_w`: `q6k_gemv_sel`'s sum of
/// each, whole on every lane.
///
/// # Safety
/// The four rows are inside `w`, and `slot` as [`Columns::lane`]'s.
#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
unsafe fn q6k_rows(
    w: &[u32],
    row_w: usize,
    act: Columns<'_>,
    slot: usize,
    lane: usize,
) -> [f32; ROWS] {
    let (sbp, w16) = (lane >> 4, lane & 15);
    let nib_sh = ((w16 >> 2) & 1) as u32 * 4;
    let hib_sh = 2 * ((w16 >> 1) as u32 & 3);
    // The rows' windows of five words: low nibbles, high bits, scales. A
    // 420-byte row starts on a word, and super-block 1 at 2 mod 4.
    let mut lw = [[0u32; 5]; ROWS];
    let mut hw = [[0u32; 5]; ROWS];
    let mut aw = [[0u32; 5]; ROWS];
    for t in 0..ROWS {
        thread::__unroll_config::<0>();
        let base = (row_w + t) * Q6K_ROW + sbp * 210;
        let lk = (base + 64 * (w16 >> 3) + 16 * (w16 & 3)) >> 2;
        let hk = (base + 128 + 32 * (w16 >> 3) + 16 * (w16 & 1)) >> 2;
        let ak = (base + 192) >> 2;
        for i in 0..5 {
            thread::__unroll_config::<0>();
            // SAFETY: the windows of `q6k_gemv_sel`'s row walk, inside the
            // row's words: its last scales word holds the row's last bytes.
            unsafe {
                lw[t][i] = ldcs(w, lk + i);
                hw[t][i] = ldcs(w, hk + i);
                aw[t][i] = ldcs(w, ak + i);
            }
        }
    }
    // SAFETY: this fn's contract; lane < 32.
    let (qv, _, e0) = unsafe { act.lane::<4>(slot, lane) };
    let odd = sbp == 1;
    let mut out = [0.0f32; ROWS];
    for t in 0..ROWS {
        thread::__unroll_config::<0>();
        let (l, h, a) = (lw[t], hw[t], aw[t]);
        let mut vi = [0u32; 4];
        let mut sw = [0u32; 4];
        for i in 0..4 {
            thread::__unroll_config::<0>();
            let ql = if odd { funnel16(l[i], l[i + 1]) } else { l[i] };
            let qh = if odd { funnel16(h[i], h[i + 1]) } else { h[i] };
            sw[i] = if odd { funnel16(a[i], a[i + 1]) } else { a[i] };
            vi[i] = q6k_dequant(ql, qh, nib_sh, hib_sh);
        }
        let d_bits = if odd { a[4] >> 16 } else { a[4] & 0xffff } as u16;
        let sc = q6k_sub_scale(&sw, w16);
        let dot = q6k_chain(&vi, &qv);
        let mut f0 = 0.0f32;
        f0 += (dot as f32) * (e0 * half_to_f32(d_bits) * sc as f32);
        out[t] = warp::reduce_sum_f32(f0);
    }
    out
}

/// Block `b`'s [`ROWS`] rows of [`SLOTS`] slots, a warp a slot: the slots'
/// partial sums reduced into `ws`, `[ROWS][SLOTS]`, then each row's block
/// output by one thread: [`crate::card_slots`]' join over the same rows bit
/// for bit, a place's fault included.
///
/// A warp asks for its rows (`ask`) before it reads the slot's columns (`dot`).
/// An `EARLY` entry waits between the two for the launches before it
/// ([`crate::overlap`]), so it may be set up while they run: it has read its
/// places by then, and none of those launches may be their writer. What they do
/// write, the slots' columns and `sh`, it hands to
/// [`still_written`](crate::cores::still_written) first.
///
/// # Safety
/// The lengths of the entries' launch contracts, `sel` a row of `sel_pitch >=
/// SLOTS` places a token; `ask(row_w, lane)` reads weights alone and
/// `dot(asked, slot, row_w, lane)` is the lane's sums of the four rows from
/// weight row `row_w`, each complete on lane 0; all threads of the block call
/// together and `ws` is the block's own.
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
pub(crate) unsafe fn join_block<A, const EARLY: bool>(
    (w, (sel, sel_pitch), sh): (&[f32], (&[u32], usize), &[f32]),
    (n, m, n_card): (u32, u32, u32),
    (w_pitch, gate, base): (u32, u32, f32),
    fault: FaultSink,
    ws: *mut f32,
    y: &mut DisjointSlice<f32>,
    ask: impl Fn(usize, usize) -> A,
    dot: impl Fn(A, usize, usize, usize) -> [f32; ROWS],
) {
    let (n, w_pitch) = (n as usize, w_pitch as usize);
    let tid = thread::threadIdx_x() as usize;
    let (lane, j) = (tid % 32, tid / 32);
    let b = thread::blockIdx_x() as usize;
    let (t, r0) = (b / (n / ROWS), b % (n / ROWS) * ROWS);
    if t >= m as usize {
        return;
    }
    let slot = SLOTS * t + j;
    // SAFETY: t < m and j < SLOTS <= sel_pitch: below sel_pitch·m <= sel.len().
    let place = unsafe { *sel.get_unchecked(sel_pitch * t + j) };
    if place < n_card {
        let row_w = place as usize * n + r0;
        let asked = ask(row_w, lane);
        if EARLY {
            wait_for_last();
        }
        let f = dot(asked, slot, row_w, lane);
        if lane == 0 {
            for r in 0..ROWS {
                thread::__unroll_config::<0>();
                // SAFETY: this warp's own cells.
                unsafe { ws.add(SLOTS * r + j).write(f[r]) };
            }
        }
    } else {
        if EARLY {
            wait_for_last();
        }
        if place != HOST && lane == 0 {
            fault.raise(FaultSite::ExpertId);
        }
    }
    thread::sync_threads();
    if tid < ROWS {
        let mut acc = 0.0f32;
        for i in 0..SLOTS {
            thread::__unroll_config::<0>();
            // SAFETY: sel_pitch·t + i < sel_pitch·m <= sel.len(), t·w_pitch + i
            // < w_pitch·m <= w.len(), and the cell of a place below n_card was
            // written before the barrier.
            unsafe {
                let place = *sel.get_unchecked(sel_pitch * t + i);
                if place < n_card {
                    acc = ws
                        .add(SLOTS * tid + i)
                        .read()
                        .mul_add(*w.get_unchecked(t * w_pitch + i), acc);
                } else if place != HOST {
                    acc = f32::NAN;
                }
            }
        }
        let i = t * n + r0 + tid;
        // SAFETY: i < n·m <= sh.len() and y.len(), this thread its one writer;
        // gate < w_pitch keeps the gate inside the token's weights.
        unsafe {
            let g = if (gate as usize) < w_pitch {
                *w.get_unchecked(t * w_pitch + gate as usize)
            } else {
                1.0
            };
            *y.get_unchecked_mut(i) = join_value(base, acc, *sh.get_unchecked(i), g, fault);
        }
    }
}

#[cuda_module]
mod down_join_kernels {
    use super::*;

    /// The Q5_K down of a token's quantized slots, summed over the slots and
    /// joined ([`join_block`]).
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
            w_pitch >= 8,
            w.len() >= n_card * n * 88,
            q.len() >= 8 * m * 256,
            s8.len() >= 8 * m * 16,
            d8.len() >= 8 * m * 4,
            weights.len() >= w_pitch * m,
            sel.len() >= 8 * m,
            sh.len() >= n * m,
            y.len() >= n * m
        )
    )]
    pub fn q5k_down_join(
        w: &[u32],
        q: &[u32],
        s8: &[i32],
        d8: &[f32],
        weights: &[f32],
        sel: &[u32],
        sh: &[f32],
        n: u32,
        m: u32,
        n_card: u32,
        w_pitch: u32,
        gate: u32,
        base: f32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
    ) {
        static mut WS: SharedArray<f32, { ROWS * SLOTS }> = SharedArray::UNINIT;
        let act = Columns { q, s8, d8 };
        // SAFETY: the launch contract's lengths; a place below n_card names an
        // expert's n rows, n a multiple of ROWS; WS is this block's.
        unsafe {
            join_block::<_, false>(
                (weights, (sel, SLOTS), sh),
                (n, m, n_card),
                (w_pitch, gate, base),
                fault,
                SharedArray::as_raw_mut_ptr(&raw mut WS),
                &mut y,
                #[inline(always)]
                |_, _| (),
                #[inline(always)]
                |(), slot, row_w, lane| q5k_rows(w, row_w, act, slot, lane),
            )
        }
    }

    /// The Q6_K down of a token's quantized slots, summed over the slots and
    /// joined ([`join_block`]).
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
            w_pitch >= 8,
            w.len() >= n_card * n * 105,
            q.len() >= 8 * m * 128,
            d8.len() >= 8 * m * 4,
            weights.len() >= w_pitch * m,
            sel.len() >= 8 * m,
            sh.len() >= n * m,
            y.len() >= n * m
        )
    )]
    pub fn q6k_down_join(
        w: &[u32],
        q: &[u32],
        d8: &[f32],
        weights: &[f32],
        sel: &[u32],
        sh: &[f32],
        n: u32,
        m: u32,
        n_card: u32,
        w_pitch: u32,
        gate: u32,
        base: f32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
    ) {
        static mut WS: SharedArray<f32, { ROWS * SLOTS }> = SharedArray::UNINIT;
        let act = Columns { q, s8: &[], d8 };
        // SAFETY: the launch contract's lengths; a place below n_card names an
        // expert's n rows, n a multiple of ROWS; WS is this block's.
        unsafe {
            join_block::<_, false>(
                (weights, (sel, SLOTS), sh),
                (n, m, n_card),
                (w_pitch, gate, base),
                fault,
                SharedArray::as_raw_mut_ptr(&raw mut WS),
                &mut y,
                #[inline(always)]
                |_, _| (),
                #[inline(always)]
                |(), slot, row_w, lane| q6k_rows(w, row_w, act, slot, lane),
            )
        }
    }
}

/// The down stack a join reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DownJoinTy {
    Q5k,
    Q6k,
    /// Raw blocks of a type `raw_down_join.rs` has an entry for.
    Raw(GgmlType),
}

/// The loaded module. Owns no stream: each enqueue takes the engine stream.
pub struct DownJoinKernels {
    module: down_join_kernels::LoadedModule,
    raw: RawDownJoinKernels,
}

/// The scalars of a join launch as its entry takes them, checked by [`DownJoinKernels::enqueue`].
#[derive(Clone, Copy)]
pub(crate) struct JoinScalars {
    pub(crate) n: u32,
    pub(crate) m: u32,
    pub(crate) n_card: u32,
    pub(crate) w_pitch: u32,
    pub(crate) gate: u32,
    pub(crate) base: f32,
    pub(crate) sel_pitch: u32,
}

impl DownJoinKernels {
    /// Load this file's device bundle into `ctx`. Load-time only.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<DownJoinKernels, GpuError> {
        // SAFETY: this package owns the embedded device bundle produced for
        // the module above; the launcher checks its launch contract.
        let module = unsafe { crate::shared_module!(down_join_kernels, ctx)? };
        Ok(DownJoinKernels {
            module,
            raw: RawDownJoinKernels::load(ctx)?,
        })
    }

    /// Enqueue the down of `a.m` tokens of eight slots with their weighted sum
    /// and the shared expert's gated output, into `y`: the block output
    /// `CardSlotKernels::enqueue_card_join` makes of the rows the format's
    /// `_gemv_sel` leaves, bit for bit. `act` holds the slots' quantized rows.
    /// Refused by name: another slot count, rows that are no whole expert of a
    /// multiple of four rows, a stack or a buffer short of them, places at a
    /// pitch past the slots for Q5_K and Q6_K. One launch. A raw type's is set
    /// up while the launches before it run ([`crate::overlap`]) and reads
    /// `a.sel` before their end: an earlier launch than those writes it.
    /// Asynchronous, allocation-free, capturable.
    pub fn enqueue(
        &self,
        stream: &CudaStream,
        (ty, w): (DownJoinTy, &DeviceTensor<u32>),
        act: &Q8Act,
        a: &DownJoin<'_>,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "kquant::down_join";
        let (n, m, nm) = (a.n, a.m, a.n * a.m);
        let row_bytes = match ty {
            DownJoinTy::Q5k => 4 * Q5K_ROW,
            DownJoinTy::Q6k => Q6K_ROW,
            DownJoinTy::Raw(ty) => {
                let (name, bb) = raw_type(ty).ok_or_else(|| unread(ty))?;
                stack_experts(WHAT, name, bb, w, N_SB, n)?;
                bb * N_SB
            }
        };
        let whole = n > 0 && n.is_multiple_of(ROWS) && w.rows() >= a.n_card * n;
        let held = act.n_sb() == N_SB && act.m() >= SLOTS * m;
        let gate = a.gate.unwrap_or(a.w_pitch);
        if m == 0
            || !whole
            || 4 * w.buf().len() < a.n_card * n * row_bytes
            || !held
            || a.w_pitch < SLOTS
            || a.gate.is_some_and(|g| g < SLOTS || g >= a.w_pitch)
            || a.weights.len() < a.w_pitch * m
            || a.sel_pitch < SLOTS
            || (a.sel_pitch > SLOTS && !matches!(ty, DownJoinTy::Raw(_)))
            || a.sel.len() < a.sel_pitch * m
            || a.sh.len() < nm
            || y.len() < nm
        {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{ty:?}: {m} tokens of {n} values over {} experts of {} rows: weights {} at \
                     pitch {} (gate {gate}), places {} at pitch {}, shared {}, output {}, \
                     activation held {held}",
                    a.n_card,
                    w.rows(),
                    a.weights.len(),
                    a.w_pitch,
                    a.sel.len(),
                    a.sel_pitch,
                    a.sh.len(),
                    y.len()
                ),
            ));
        }
        let cfg = LaunchConfig1D::new(launch_u32(WHAT, "grid", nm / ROWS)?, 256, 0);
        let (n, m, n_card, w_pitch, gate) = (
            launch_u32(WHAT, "n", n)?,
            launch_u32(WHAT, "m", m)?,
            launch_u32(WHAT, "n_card", a.n_card)?,
            launch_u32(WHAT, "w_pitch", a.w_pitch)?,
            launch_u32(WHAT, "gate", gate)?,
        );
        let base = if a.gate.is_some() { 0.0 } else { -0.0 };
        let (k, s) = (&self.module, stream);
        let (ws, sel, sh, f) = (a.weights, a.sel, a.sh, a.fault);
        match ty {
            DownJoinTy::Raw(ty) => {
                let s = JoinScalars {
                    n,
                    m,
                    n_card,
                    w_pitch,
                    gate,
                    base,
                    sel_pitch: launch_u32(WHAT, "sel_pitch", a.sel_pitch)?,
                };
                self.raw.launch(stream, (ty, w), act, (a, s, cfg), y)?;
            }
            DownJoinTy::Q5k => k.q5k_down_join(
                s,
                &k.prepare_q5k_down_join(cfg)?,
                w.buf(),
                &act.q4,
                &act.s8,
                &act.d8,
                ws,
                sel,
                sh,
                n,
                m,
                n_card,
                w_pitch,
                gate,
                base,
                f,
                y,
            )?,
            DownJoinTy::Q6k => k.q6k_down_join(
                s,
                &k.prepare_q6k_down_join(cfg)?,
                w.buf(),
                &act.q6,
                &act.d8,
                ws,
                sel,
                sh,
                n,
                m,
                n_card,
                w_pitch,
                gate,
                base,
                f,
                y,
            )?,
        }
        Ok(())
    }
}

/// What [`DownJoinKernels::enqueue`] sums: `m` tokens of `n` values,
/// eight slots each, a slot's expert the place `sel` names below `n_card`,
/// rows of `sel_pitch` places a token, the slots' first; `weights` rows of
/// `w_pitch`, the slots' first and the shared expert's at `gate` (`None`:
/// ungated).
pub struct DownJoin<'a> {
    pub weights: &'a DeviceBuffer<f32>,
    pub sel: &'a DeviceBuffer<u32>,
    pub sel_pitch: usize,
    pub sh: &'a DeviceBuffer<f32>,
    pub n: usize,
    pub m: usize,
    pub n_card: usize,
    pub w_pitch: usize,
    pub gate: Option<usize>,
    pub fault: FaultSink,
}
