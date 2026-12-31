//! The routed gate·up of a card layer over raw i-quant blocks that leaves its activation in q8_1, in one launch:
//! the planes [`crate::raw_down_join`]'s down reads, holding the bits of the type's `_gate_up_sel` entry (`iq_sel.rs`)
//! followed by [`crate::q4k_sel`]'s quantizer.
//!
//! Why one launch: the quantizer reads 12,288 floats and still costs its boundary, and the down behind it cannot be set
//! up while the gate·up runs, since the launch before it is the quantizer. Why it reads the router's ids and no places
//! behind them: on a layer whose every expert `e` is the card's row `e` the two are the same numbers.
//!
//! The block: a slot's 128 rows of one 128-value q8_1 block, eight a warp, so the block's largest magnitude is known where
//! its values are and nothing goes through DRAM as floats. A row is two strides of four super-blocks, so a warp reads
//! its token's column once and keeps it in registers over its rows. It asks for a row pair's blocks one pair ahead: the
//! DRAM trip of a pair passes under the arithmetic of the one before it.
//!
//! The entries are not early ones: which rows they read is what the router before them writes. They let the launch
//! behind them start ([`crate::overlap`]).
//!
//! The fused block (gate and up into a quantized activation, sixteen warps of eight rows) and the read ahead follow the
//! design of Strata's expert kernels for the same model (MIT); the code and the layout are this crate's.

use crate::cores::{next_may_start, q4_slot, q8_quad};
use crate::fault::{FaultSink, FaultSite};
use crate::hybrid::HOST;
use crate::iq::{ActCols, IQ2XXS_TAB_WORDS, Iq2XxsTab};
use crate::iq_sel::{Iq1M, Iq1S, Iq2S, Iq2Xs, Iq2Xxs, Iq3S, Iq3Xxs, Iq4Xs, RawSb, stack_experts};
use crate::kquant::act::{self, Act};
use crate::kquant::down_join::SLOTS;
use crate::tensor::Q8Act;
use crate::{DeviceTensor, GpuError, launch_u32};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{
    DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, thread, warp,
};
use cuda_host::cuda_module;
use gguf::quant::GgmlType;
use std::sync::Arc;

/// Values of the normed rows, and rows of an expert's gate and up: the widths the block is written for.
pub(crate) const K: usize = 2048;
pub(crate) const FF: usize = 512;
/// Super-blocks of a row, and of a slot's activation.
const K_SB: usize = K / 256;
const FF_SB: usize = FF / 256;
/// Values of a q8_1 block, and the blocks of a slot.
const PART: usize = 128;
const PARTS: usize = FF / PART;
/// Threads of a block, and the rows each of its warps takes.
const THREADS: usize = 512;
const ROWS: usize = PART * 32 / THREADS;

/// The words of a lane's two sub-blocks of a gate row and an up row: `((gate, up), (gate, up))`, the row's first four
/// super-blocks' before the last four's.
type Pair<D> = (
    (<D as RawSb>::Raw, <D as RawSb>::Raw),
    (<D as RawSb>::Raw, <D as RawSb>::Raw),
);

/// The lane's [`Pair`] of the row whose lane's first super-block starts at byte `x` of both stacks.
///
/// The caller keeps the row's [`K_SB`] super-blocks of `D::BB` bytes inside both, `x` the start of one of its first four
/// and `ib < 8` (rust-quality R28: a crate-internal fn over unchecked reads under a caller-kept boundary).
#[inline(always)]
fn ask<D: RawSb>((wg, wu): (&[u32], &[u32]), x: usize, ib: usize) -> Pair<D> {
    let far = x + 4 * D::BB;
    (
        (D::load(wg, x, ib), D::load(wu, x, ib)),
        (D::load(wg, far, ib), D::load(wu, far, ib)),
    )
}

/// Block `block`'s part of an entry: part `block % 4` of slot `block / 4` into column `block / 4` of `(q, d8)`. A slot
/// whose id is not an expert of the stacks is left as it is, and raises its fault but for [`HOST`].
///
/// # Safety
/// `wg` and `wu` hold `n_experts` experts of [`FF`] rows of [`K_SB`] super-blocks of `D::BB` bytes; `xq` and `xd` `m`
/// columns of [`K`] values as [`Q8Act`] lays them, `ids` `m` rows of `ids_pitch >= SLOTS` ids, `q` and `d8` `SLOTS · m` columns of
/// [`FF`] values; every thread of the [`THREADS`]-thread block calls it with the block's index, `hs` is the block's own
/// array of [`PART`] floats, and `tab` is `D`'s table, filled.
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
)]
unsafe fn part_block<D: RawSb>(
    (wg, wu): (&[u32], &[u32]),
    (xq, xd): (&[u32], &[f32]),
    (ids, ids_pitch): (&[u32], usize),
    (m, n_experts): (usize, u32),
    (rule, limit): (u32, f32),
    fault: FaultSink,
    hs: *mut f32,
    block: usize,
    tab: D::Tab,
    (q, d8): (&mut DisjointSlice<u32>, &mut DisjointSlice<f32>),
) {
    let tid = thread::threadIdx_x() as usize;
    let (lane, group) = (tid % 32, tid / 32);
    let (slot, part) = (block / PARTS, block % PARTS);
    let (t, j) = (slot / SLOTS, slot % SLOTS);
    if t >= m {
        return;
    }
    // SAFETY: t < m and j < SLOTS <= ids_pitch: below ids_pitch · m <= ids.len(). One id a block: the returns are the
    // whole block's.
    let id = unsafe { *ids.get_unchecked(t * ids_pitch + j) };
    if id >= n_experts {
        if id != HOST && tid == 0 {
            fault.raise(FaultSite::ExpertId);
        }
        return;
    }
    let act = ActCols {
        q: xq,
        d8: xd,
        q0: 0,
        q_col: K / 4,
        d0: 0,
        d_col: K / PART,
    };
    let ib = lane & 7;
    let row = (id as usize * FF + part * PART + ROWS * group) * K_SB * D::BB;
    let at = row + (lane >> 3) * D::BB;
    // SAFETY: column t < m and sub-blocks lane, lane + 32 < 8 · K_SB of it.
    let (near, far) = unsafe { (act.col(t, lane), act.col(t, lane + 32)) };
    let mut ahead = ask::<D>((wg, wu), at, ib);
    let mut r = 0;
    while r < ROWS {
        let ((g0, u0), (g1, u1)) = ahead;
        let x = at + r * K_SB * D::BB;
        // The next pair is asked for before this one is waited for.
        if r + 1 < ROWS {
            ahead = ask::<D>((wg, wu), x + K_SB * D::BB, ib);
        }
        let far_x = x + 4 * D::BB;
        let term = |f: f32, raw: D::Raw, x: usize, (xw, dx): (&[u32; 8], f32)| {
            let (w, fac, d) = D::decode(raw, x, ib, tab);
            D::fold(f, (&w, fac, d), (xw, dx))
        };
        let g = term(0.0, g0, x, (&near.0, near.1));
        let g = term(g, g1, far_x, (&far.0, far.1));
        let u = term(0.0, u0, x, (&near.0, near.1));
        let u = term(u, u1, far_x, (&far.0, far.1));
        let (g, u) = (warp::reduce_sum_f32(g), warp::reduce_sum_f32(u));
        if lane == 0 {
            let h = act::apply_checked(rule, limit, g, u, fault);
            // SAFETY: ROWS · group + r < PART, this warp's own cell.
            unsafe { hs.add(ROWS * group + r).write(h) };
        }
        r += 1;
    }
    thread::sync_threads();
    if group != 0 {
        return;
    }
    // `q8_1_quant_vals`' block over the values just made: warp 0 alone, four values a lane.
    // SAFETY: 4 · lane + 3 < PART; every cell was written before the barrier.
    let v = unsafe {
        [
            hs.add(4 * lane).read(),
            hs.add(4 * lane + 1).read(),
            hs.add(4 * lane + 2).read(),
            hs.add(4 * lane + 3).read(),
        ]
    };
    let refused = warp::ballot(!crate::fault::quad_finite(v)) != 0;
    let amax = warp::reduce_max_f32(v[0].abs().max(v[1].abs()).max(v[2].abs()).max(v[3].abs()));
    let d = if amax > 0.0 { amax / 127.0 } else { 1.0 };
    let (word, _) = q8_quad(v, d);
    let (word, d) = if refused { (0, f32::NAN) } else { (word, d) };
    let place = q4_slot((32 * part + lane) as u32) as usize;
    // SAFETY: slot < SLOTS · m, whose column holds 256 words, q4_slot a permutation of its first 128 words onto places of the
    // same column, one lane a place.
    unsafe { *q.get_unchecked_mut(256 * slot + place) = word };
    if lane == 0 {
        // SAFETY: slot < SLOTS · m columns of PARTS scales, one lane a block.
        unsafe { *d8.get_unchecked_mut(PARTS * slot + part) = d };
        if refused {
            fault.raise(FaultSite::QuantColumn);
        }
    }
}

/// The module and its launcher: a line a raw type, `bb` its super-block bytes as the literal the launch contract needs,
/// `tab` the entry that fills IQ2_XXS's table.
macro_rules! raw_gate_up_q8_module {
    (
        plain { $( $D:ident $ggml:ident bb $bb:tt $entry:ident $prep:ident; )* }
        tab { $( $TD:ident $tggml:ident bb $tbb:tt $tentry:ident $tprep:ident; )* }
    ) => {
        $( const _: () = assert!(<$D as RawSb>::BB == $bb); )*
        $( const _: () = assert!(<$TD as RawSb>::BB == $tbb); )*

        #[allow(
            dead_code,
            reason = "#[cuda_module] derives an `_unchecked` launcher per entry that no caller uses"
        )]
        #[cuda_module]
        mod raw_gate_up_q8 {
            use super::*;

            $(
                /// The type's gate·up of a token's eight slots into q8_1 columns (module doc).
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
                        4 * wg.len() >= n_experts * 4096 * $bb,
                        4 * wu.len() >= n_experts * 4096 * $bb,
                        xq.len() >= m * 512,
                        xd.len() >= m * 16,
                        ids_pitch >= 8,
                        ids.len() >= ids_pitch * m,
                        q.len() >= 8 * m * 256,
                        d8.len() >= 8 * m * 4
                    )
                )]
                pub fn $entry(
                    wg: &[u32],
                    wu: &[u32],
                    xq: &[u32],
                    xd: &[f32],
                    ids: &[u32],
                    ids_pitch: u32,
                    m: u32,
                    n_experts: u32,
                    rule: u32,
                    limit: f32,
                    fault: FaultSink,
                    mut q: DisjointSlice<u32>,
                    mut d8: DisjointSlice<f32>,
                ) {
                    static mut HS: SharedArray<f32, PART> = SharedArray::UNINIT;
                    next_may_start();
                    // SAFETY: the launch contract's lengths, FF · K_SB = 4096 super-blocks an expert; HS is this
                    // block's.
                    unsafe {
                        part_block::<$D>(
                            (wg, wu),
                            (xq, xd),
                            (ids, ids_pitch as usize),
                            (m as usize, n_experts),
                            (rule, limit),
                            fault,
                            SharedArray::as_raw_mut_ptr(&raw mut HS),
                            thread::blockIdx_x() as usize,
                            (),
                            (&mut q, &mut d8),
                        )
                    }
                }
            )*

            $(
                /// The type's gate·up of a token's eight slots into q8_1 columns (module doc).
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
                        4 * wg.len() >= n_experts * 4096 * $tbb,
                        4 * wu.len() >= n_experts * 4096 * $tbb,
                        xq.len() >= m * 512,
                        xd.len() >= m * 16,
                        ids_pitch >= 8,
                        ids.len() >= ids_pitch * m,
                        q.len() >= 8 * m * 256,
                        d8.len() >= 8 * m * 4
                    )
                )]
                pub fn $tentry(
                    wg: &[u32],
                    wu: &[u32],
                    xq: &[u32],
                    xd: &[f32],
                    ids: &[u32],
                    ids_pitch: u32,
                    m: u32,
                    n_experts: u32,
                    rule: u32,
                    limit: f32,
                    fault: FaultSink,
                    mut q: DisjointSlice<u32>,
                    mut d8: DisjointSlice<f32>,
                ) {
                    static mut HS: SharedArray<f32, PART> = SharedArray::UNINIT;
                    static mut TAB: SharedArray<u32, IQ2XXS_TAB_WORDS> = SharedArray::UNINIT;
                    next_may_start();
                    // SAFETY: TAB is this block's alone; every thread of the 512-thread block calls it here, before any
                    // return.
                    let tab = unsafe { Iq2XxsTab::fill_wide(SharedArray::as_raw_mut_ptr(&raw mut TAB)) };
                    // SAFETY: the launch contract's lengths, FF · K_SB = 4096 super-blocks an expert; HS is this
                    // block's.
                    unsafe {
                        part_block::<$TD>(
                            (wg, wu),
                            (xq, xd),
                            (ids, ids_pitch as usize),
                            (m as usize, n_experts),
                            (rule, limit),
                            fault,
                            SharedArray::as_raw_mut_ptr(&raw mut HS),
                            thread::blockIdx_x() as usize,
                            tab,
                            (&mut q, &mut d8),
                        )
                    }
                }
            )*
        }

        /// The types an entry reads, in the table's order, each with its name and the bytes of a super-block.
        pub(crate) const TYPES: &[(GgmlType, &str, usize)] = &[
            $( (GgmlType::$ggml, stringify!($ggml), $bb), )*
            $( (GgmlType::$tggml, stringify!($tggml), $tbb), )*
        ];

        impl RawGateUpQ8Kernels {
            /// The launch of `a.ty`'s entry over what [`RawGateUpQ8Kernels::enqueue`] checked.
            fn launch(
                &self,
                stream: &CudaStream,
                a: &RawGateUpQ8<'_>,
                (s, cfg): (Scalars, LaunchConfig1D),
                fault: FaultSink,
                y: &mut Q8Act,
            ) -> Result<(), GpuError> {
                let k = &self.module;
                match a.ty {
                    $(
                        GgmlType::$ggml => {
                            let prep = k.$prep(cfg)?;
                            k.$entry(
                                stream, &prep, a.wg.buf(), a.wu.buf(), &a.act.q4, &a.act.d8, a.ids, s.ids_pitch, s.m,
                                s.n_experts, s.rule, s.limit, fault, &mut y.q4, &mut y.d8,
                            )?;
                        }
                    )*
                    $(
                        GgmlType::$tggml => {
                            let prep = k.$tprep(cfg)?;
                            k.$tentry(
                                stream, &prep, a.wg.buf(), a.wu.buf(), &a.act.q4, &a.act.d8, a.ids, s.ids_pitch, s.m,
                                s.n_experts, s.rule, s.limit, fault, &mut y.q4, &mut y.d8,
                            )?;
                        }
                    )*
                    ty => return Err(unread(ty)),
                }
                Ok(())
            }
        }
    };
}

/// What [`RawGateUpQ8Kernels::enqueue`] runs: `m` tokens of eight slots, slot `j` of token `t` the expert `ids[t ·
/// ids_pitch + j]` of the gate stack `wg` and the up stack `wu`, both of `ty`, against column `t` of `act`, under `rule`.
pub(crate) struct RawGateUpQ8<'a> {
    pub(crate) ty: GgmlType,
    pub(crate) wg: &'a DeviceTensor<u32>,
    pub(crate) wu: &'a DeviceTensor<u32>,
    pub(crate) act: &'a Q8Act,
    pub(crate) ids: &'a DeviceBuffer<u32>,
    pub(crate) ids_pitch: usize,
    pub(crate) m: usize,
    pub(crate) rule: Act,
}

/// The scalars of a launch as its entry takes them.
#[derive(Clone, Copy)]
struct Scalars {
    ids_pitch: u32,
    m: u32,
    n_experts: u32,
    rule: u32,
    limit: f32,
}

/// The entries' launchers.
pub(crate) struct RawGateUpQ8Kernels {
    module: raw_gate_up_q8::LoadedModule,
}

impl RawGateUpQ8Kernels {
    /// Load the module into `ctx`. Load-time only.
    pub(crate) fn load(ctx: &Arc<CudaContext>) -> Result<RawGateUpQ8Kernels, GpuError> {
        // SAFETY: this package owns raw_gate_up_q8's embedded bundle; its launchers check their launch contracts.
        let module = unsafe { crate::shared_module!(raw_gate_up_q8, ctx)? };
        Ok(RawGateUpQ8Kernels { module })
    }

    /// Whether an entry reads stacks of `ty`.
    #[must_use]
    pub(crate) fn reads(ty: GgmlType) -> bool {
        TYPES.iter().any(|(t, ..)| *t == ty)
    }

    /// Enqueue the gate·up of `a`, its activation in q8_1, into `y`: column `8t + j` is slot `j` of token `t`'s [`FF`]
    /// values. Only the two planes a raw joined down reads (`q4` and `d8`) are written; the others keep what they held.
    /// Refused by name: another type or width, two stacks of different sizes, a buffer short of the run. One launch.
    /// Asynchronous, allocation-free, capturable.
    pub(crate) fn enqueue(
        &self,
        stream: &CudaStream,
        a: &RawGateUpQ8<'_>,
        fault: FaultSink,
        y: &mut Q8Act,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "raw_gate_up_q8";
        let Some(&(_, name, bb)) = TYPES.iter().find(|(t, ..)| *t == a.ty) else {
            return Err(unread(a.ty));
        };
        let n = stack_experts(WHAT, name, bb, a.wg, K_SB, FF)?;
        let up = stack_experts(WHAT, name, bb, a.wu, K_SB, FF)?;
        if n != up
            || a.m == 0
            || (a.act.n_sb(), y.n_sb()) != (K_SB, FF_SB)
            || a.act.m() < a.m
            || y.m() < SLOTS * a.m
            || a.ids_pitch < SLOTS
            || a.ids.len() < a.ids_pitch * a.m
        {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{} tokens over {n} gate and {up} up experts: {} ids at pitch {}, {} columns of {} super-blocks in \
                     and {} of {} out",
                    a.m,
                    a.ids.len(),
                    a.ids_pitch,
                    a.act.m(),
                    a.act.n_sb(),
                    y.m(),
                    y.n_sb()
                ),
            ));
        }
        let (rule, limit) = a.rule.code(WHAT)?;
        let s = Scalars {
            ids_pitch: launch_u32(WHAT, "ids_pitch", a.ids_pitch)?,
            m: launch_u32(WHAT, "m", a.m)?,
            n_experts: launch_u32(WHAT, "n_experts", n)?,
            rule,
            limit,
        };
        let grid = launch_u32(WHAT, "grid", a.m * SLOTS * PARTS)?;
        let cfg = LaunchConfig1D::new(grid, THREADS as u32, 0);
        self.launch(stream, a, (s, cfg), fault, y)
    }
}

/// The refusal of a type no entry reads.
fn unread(ty: GgmlType) -> GpuError {
    GpuError::shape(
        "raw_gate_up_q8",
        format!("no gate·up into q8_1 reads raw blocks of {ty}"),
    )
}

raw_gate_up_q8_module! {
    plain {
        Iq1S IQ1_S bb 50 iq1_s_gate_up_q8 prepare_iq1_s_gate_up_q8;
        Iq1M IQ1_M bb 56 iq1_m_gate_up_q8 prepare_iq1_m_gate_up_q8;
        Iq2Xs IQ2_XS bb 74 iq2_xs_gate_up_q8 prepare_iq2_xs_gate_up_q8;
        Iq2S IQ2_S bb 82 iq2_s_gate_up_q8 prepare_iq2_s_gate_up_q8;
        Iq3Xxs IQ3_XXS bb 98 iq3_xxs_gate_up_q8 prepare_iq3_xxs_gate_up_q8;
        Iq3S IQ3_S bb 110 iq3_s_gate_up_q8 prepare_iq3_s_gate_up_q8;
        Iq4Xs IQ4_XS bb 136 iq4_xs_gate_up_q8 prepare_iq4_xs_gate_up_q8;
    }
    tab {
        Iq2Xxs IQ2_XXS bb 66 iq2_xxs_gate_up_q8 prepare_iq2_xxs_gate_up_q8;
    }
}
