//! [`crate::kquant::down_join`]'s launch for a down of raw i-quant or Q2_K blocks: the routed down
//! of a card layer without a host leg, a token's eight slots summed and the shared expert's gated
//! output added, over rows of two super-blocks (512 values). Each output is the bits of the type's
//! `_gemv_sel` entry (`iq_sel.rs`) followed by [`crate::card_slots`]' join.
//!
//! The block is `down_join`'s ([`join_block`]): a token's four rows, a warp a slot. A row of two
//! super-blocks is sixteen sub-blocks, so a lane holds one sub-block of two rows: lanes 0..16 rows
//! 0 and 2, lanes 16..32 rows 1 and 3, lane `l & 15` what lane `l & 15` of the one-row walk holds.
//! The slot's activation is read once for its four rows.
//!
//! The entries are early ones ([`crate::overlap`]): a warp asks for its rows' blocks, then waits for
//! the launches before it, the gate·up and the shared expert's down, and reads what they wrote. The
//! places it needs for the first are the router's, or of a launch behind it, which end before the
//! gate·up starts: it reads the same places and waits for nothing itself, so its edge is an ordinary
//! one, and without such a launch among the joined ones the join starts after all of them.
//!
//! One entry a type whose down reads 128-value q8_1 columns, declared in one table
//! ([`raw_down_join_module`]); IQ2_XXS's fills the block's shared table ([`Iq2XxsTab`]) first.

use crate::cores::{next_may_start, still_written};
use crate::fault::FaultSink;
use crate::iq::{ActCols, IQ2XXS_TAB_WORDS, Iq2XxsTab};
use crate::iq_sel::{Iq1M, Iq1S, Iq2S, Iq2Xs, Iq2Xxs, Iq3S, Iq3Xxs, Iq4Xs, Q2k, RawSb};
use crate::kquant::down_join::{DownJoin, JoinScalars, N_SB, ROWS, SLOTS, join_block};
use crate::tensor::Q8Act;
use crate::{DeviceTensor, GpuError};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, warp};
use cuda_host::cuda_module;
use gguf::quant::GgmlType;
use std::sync::Arc;

/// The sum of `f` over the lane's half of the warp: the down `_sel` entry's butterfly for a row of
/// sixteen lanes.
#[inline(always)]
fn half_warp_sum(mut f: f32) -> f32 {
    f += warp::shuffle_xor_f32(f, 8);
    f += warp::shuffle_xor_f32(f, 4);
    f += warp::shuffle_xor_f32(f, 2);
    f + warp::shuffle_xor_f32(f, 1)
}

/// The byte of the lane's super-block in row pair `pair` of the rows from weight row `row_w`: lanes
/// 0..16 the pair's first row, lanes 16..32 its second.
#[inline(always)]
fn block_at<D: RawSb>(row_w: usize, pair: usize, lane: usize) -> usize {
    ((row_w + 2 * pair + (lane >> 4)) * N_SB + ((lane & 15) >> 3)) * D::BB
}

/// The lane's words of the [`ROWS`] rows of raw format `D` from weight row `row_w`, a sub-block of
/// two of them, asked for before anything a launch writes is read.
///
/// The caller keeps the four rows of [`N_SB`] super-blocks of `D::BB` bytes inside `w` and `lane <
/// 32` (rust-quality R28: a crate-internal fn over unchecked reads under a caller-kept boundary).
#[inline(always)]
fn raw_ask<D: RawSb>(w: &[u32], row_w: usize, lane: usize) -> (D::Raw, D::Raw) {
    (
        D::load(w, block_at::<D>(row_w, 0, lane), lane & 7),
        D::load(w, block_at::<D>(row_w, 1, lane), lane & 7),
    )
}

/// The [`ROWS`] rows of raw format `D` from weight row `row_w`, whose words [`raw_ask`] gave, against
/// slot `slot`'s column: the `_sel` entry's sum of each, whole on lanes 0..16.
///
/// # Safety
/// `asked` is [`raw_ask`]'s for the same row and lane; `q` and `d8` hold `slot`'s 256 words and 4
/// scales; `lane < 32`, all 32 lanes of the warp call together, and `tab` is `D`'s table, filled.
#[inline(always)]
unsafe fn raw_rows<D: RawSb>(
    asked: (D::Raw, D::Raw),
    row_w: usize,
    (q, d8): (&[u32], &[f32]),
    slot: usize,
    lane: usize,
    tab: D::Tab,
) -> [f32; ROWS] {
    let b = lane & 15;
    let act = ActCols {
        q,
        d8,
        q0: 0,
        q_col: 256,
        d0: 0,
        d_col: 2 * N_SB,
    };
    // SAFETY: b < 8 · N_SB, and the slot's column is inside the planes by this fn's contract.
    let (xw, dx) = unsafe { act.col(slot, b) };
    let (w0, fac0, d0) = D::decode(asked.0, block_at::<D>(row_w, 0, lane), b & 7, tab);
    let (w1, fac1, d1) = D::decode(asked.1, block_at::<D>(row_w, 1, lane), b & 7, tab);
    let r0 = half_warp_sum(D::fold(0.0, (&w0, fac0, d0), (&xw, dx)));
    let r2 = half_warp_sum(D::fold(0.0, (&w1, fac1, d1), (&xw, dx)));
    [
        r0,
        warp::shuffle_xor_f32(r0, 16),
        r2,
        warp::shuffle_xor_f32(r2, 16),
    ]
}

/// The module and its launcher: a line a raw type, `bb` its super-block bytes as the literal the
/// launch contract needs, `tab` the entry that fills IQ2_XXS's table.
macro_rules! raw_down_join_module {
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
        mod raw_down_join {
            use super::*;

            $(
                /// The type's down of a token's quantized slots, summed over the slots and joined
                /// (module doc).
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
                        sel_pitch >= 8,
                        4 * w.len() >= n_card * n * $bb * 2,
                        q.len() >= 8 * m * 256,
                        d8.len() >= 8 * m * 4,
                        weights.len() >= w_pitch * m,
                        sel.len() >= sel_pitch * m,
                        sh.len() >= n * m,
                        y.len() >= n * m
                    )
                )]
                pub fn $entry(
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
                    sel_pitch: u32,
                    fault: FaultSink,
                    mut y: DisjointSlice<f32>,
                ) {
                    static mut WS: SharedArray<f32, { ROWS * SLOTS }> = SharedArray::UNINIT;
                    next_may_start();
                    // The launches this one joins write the slots' columns and the shared rows.
                    still_written(q);
                    still_written(d8);
                    still_written(sh);
                    // SAFETY: the launch contract's lengths; a place below n_card names an expert's
                    // n rows, n a multiple of ROWS; WS is this block's.
                    unsafe {
                        join_block::<_, true>(
                            (weights, (sel, sel_pitch as usize), sh),
                            (n, m, n_card),
                            (w_pitch, gate, base),
                            fault,
                            SharedArray::as_raw_mut_ptr(&raw mut WS),
                            &mut y,
                            #[inline(always)]
                            |row_w, lane| raw_ask::<$D>(w, row_w, lane),
                            #[inline(always)]
                            |asked, slot, row_w, lane| {
                                raw_rows::<$D>(asked, row_w, (q, d8), slot, lane, ())
                            },
                        )
                    }
                }
            )*

            $(
                /// The type's down of a token's quantized slots, summed over the slots and joined
                /// (module doc).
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
                        sel_pitch >= 8,
                        4 * w.len() >= n_card * n * $tbb * 2,
                        q.len() >= 8 * m * 256,
                        d8.len() >= 8 * m * 4,
                        weights.len() >= w_pitch * m,
                        sel.len() >= sel_pitch * m,
                        sh.len() >= n * m,
                        y.len() >= n * m
                    )
                )]
                pub fn $tentry(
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
                    sel_pitch: u32,
                    fault: FaultSink,
                    mut y: DisjointSlice<f32>,
                ) {
                    static mut TAB: SharedArray<u32, IQ2XXS_TAB_WORDS> = SharedArray::UNINIT;
                    static mut WS: SharedArray<f32, { ROWS * SLOTS }> = SharedArray::UNINIT;
                    next_may_start();
                    // The launches this one joins write the slots' columns and the shared rows.
                    still_written(q);
                    still_written(d8);
                    still_written(sh);
                    // SAFETY: TAB is this block's alone; every thread of the 256-thread block fills
                    // it here, before any return.
                    let tab = unsafe { Iq2XxsTab::fill(SharedArray::as_raw_mut_ptr(&raw mut TAB)) };
                    // SAFETY: the launch contract's lengths; a place below n_card names an expert's
                    // n rows, n a multiple of ROWS; WS is this block's.
                    unsafe {
                        join_block::<_, true>(
                            (weights, (sel, sel_pitch as usize), sh),
                            (n, m, n_card),
                            (w_pitch, gate, base),
                            fault,
                            SharedArray::as_raw_mut_ptr(&raw mut WS),
                            &mut y,
                            #[inline(always)]
                            |row_w, lane| raw_ask::<$TD>(w, row_w, lane),
                            #[inline(always)]
                            |asked, slot, row_w, lane| {
                                raw_rows::<$TD>(asked, row_w, (q, d8), slot, lane, tab)
                            },
                        )
                    }
                }
            )*
        }

        /// The types an entry reads, in the table's order, each with its name and the bytes of a
        /// super-block.
        pub(crate) const TYPES: &[(GgmlType, &str, usize)] = &[
            $( (GgmlType::$ggml, stringify!($ggml), $bb), )*
            $( (GgmlType::$tggml, stringify!($tggml), $tbb), )*
        ];

        impl RawDownJoinKernels {
            /// The launch of `ty`'s entry over what
            /// [`DownJoinKernels::enqueue`](crate::kquant::down_join::DownJoinKernels::enqueue)
            /// checked: the stack `w`, the columns `act`, the join `a` and its scalars `s`, on the
            /// grid `cfg`.
            pub(crate) fn launch(
                &self,
                stream: &CudaStream,
                (ty, w): (GgmlType, &DeviceTensor<u32>),
                act: &Q8Act,
                (a, s, cfg): (&DownJoin<'_>, JoinScalars, LaunchConfig1D),
                y: &mut DeviceBuffer<f32>,
            ) -> Result<(), GpuError> {
                let k = &self.module;
                match ty {
                    $(
                        GgmlType::$ggml => {
                            let prep = k.$prep(cfg)?;
                            k.$entry(
                                stream, &prep, w.buf(), &act.q4, &act.d8, a.weights, a.sel, a.sh,
                                s.n, s.m, s.n_card, s.w_pitch, s.gate, s.base, s.sel_pitch,
                                a.fault, y,
                            )?;
                        }
                    )*
                    $(
                        GgmlType::$tggml => {
                            let prep = k.$tprep(cfg)?;
                            k.$tentry(
                                stream, &prep, w.buf(), &act.q4, &act.d8, a.weights, a.sel, a.sh,
                                s.n, s.m, s.n_card, s.w_pitch, s.gate, s.base, s.sel_pitch,
                                a.fault, y,
                            )?;
                        }
                    )*
                    _ => return Err(unread(ty)),
                }
                Ok(())
            }
        }
    };
}

/// The entries' launchers.
pub(crate) struct RawDownJoinKernels {
    module: raw_down_join::LoadedModule,
}

impl RawDownJoinKernels {
    /// Load the module into `ctx`. Load-time only.
    pub(crate) fn load(ctx: &Arc<CudaContext>) -> Result<RawDownJoinKernels, GpuError> {
        // SAFETY: this package owns raw_down_join's embedded bundle; its launchers check their
        // launch contracts.
        let module = unsafe { crate::shared_module!(raw_down_join, ctx)? };
        Ok(RawDownJoinKernels { module })
    }
}

/// The name and the bytes of a super-block of a type an entry reads, `None` for any other.
#[must_use]
pub(crate) fn raw_type(ty: GgmlType) -> Option<(&'static str, usize)> {
    TYPES
        .iter()
        .find(|(t, ..)| *t == ty)
        .map(|&(_, name, bb)| (name, bb))
}

/// The refusal of a type no entry reads.
pub(crate) fn unread(ty: GgmlType) -> GpuError {
    GpuError::shape(
        "raw_down_join",
        format!("no joined down reads raw blocks of {ty}"),
    )
}

raw_down_join_module! {
    plain {
        Iq1S IQ1_S bb 50 iq1_s_down_join prepare_iq1_s_down_join;
        Iq1M IQ1_M bb 56 iq1_m_down_join prepare_iq1_m_down_join;
        Iq2Xs IQ2_XS bb 74 iq2_xs_down_join prepare_iq2_xs_down_join;
        Iq2S IQ2_S bb 82 iq2_s_down_join prepare_iq2_s_down_join;
        Iq3Xxs IQ3_XXS bb 98 iq3_xxs_down_join prepare_iq3_xxs_down_join;
        Iq3S IQ3_S bb 110 iq3_s_down_join prepare_iq3_s_down_join;
        Iq4Xs IQ4_XS bb 136 iq4_xs_down_join prepare_iq4_xs_down_join;
        Q2k Q2_K bb 84 q2_k_down_join prepare_q2_k_down_join;
    }
    tab {
        Iq2Xxs IQ2_XXS bb 66 iq2_xxs_down_join prepare_iq2_xxs_down_join;
    }
}
