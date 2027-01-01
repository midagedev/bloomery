//! The card's expert-select entries over a quant type's file blocks, one
//! `#[cuda_module]` for every type of the two families that already have a
//! generic body, and the one struct that holds it ([`QuantSelKernels`]).
//!
//! - Raw blocks ([`crate::iq_sel`]'s `RawSb`): the format's own sub-block
//!   decode feeds the plane rule's `dp4a` chains. A type takes a `gate_up`
//!   entry ([`gate_up_sel_body`], one stack pair and a rule as a launch
//!   argument), a `gate_up_tab` entry (the gate·up of a format with a shared
//!   table), a `down` entry ([`down_sel_body`], slot `s` against column
//!   `s`) or a `down_tab` entry (the down of a format with a shared table,
//!   slot `s` against column `s / slots_per_col`), and, where the relu²
//!   leg's rule names the type (`kernels::relu2_iq_runs`), a `down32` or
//!   `down32_tab` entry ([`down_sel32_body`]: slot `s` against column `s` of
//!   the 32-value activation, each sub-block against its own block scale).
//! - Walk A ([`crate::kquant::walk::SbDecode`]): the decoder feeds
//!   [`row_dot_1col`](crate::kquant::walk::row_dot_1col). A type takes a
//!   `gemv` (down), `gate_up`, `gemv_at` or `gate_up_at` entry (the `_at`
//!   forms read each slot's expert from an arena by offset), and a `gemv_cols`
//!   and `gate_up_cols` entry (a run of tokens reads each distinct expert once).
//!
//! [`quant_sel_module!`] writes the entries from one line a type. Each entry
//! is a thin `#[kernel]` over the generic body: the thread-row split and the
//! early return are the entry's, the body is the family's, so the entry's PTX
//! is the hand-written wrapper's. A body moved into a helper changes the PTX
//! (thread-id ranges, block order), so the entries keep their own thread-row
//! lines, and `thread::index_1d` stays in the entry's own tokens, where the
//! kernel attribute rewrites it (a call inside a nested macro is not
//! rewritten). The macro emits the whole `#[cuda_module]`, not kernels inside
//! a hand-written one: a kernel a macro emits into a hand-written module gets
//! no launcher (docs/upstream/nvlabs-ledger.md). Entry names are the PTX
//! entry names, and each `prepare` ident names the `prepare_*` launcher
//! `#[cuda_module]` derives from its entry: a macro cannot join identifiers.
//!
//! What a new type of either family costs here is its line in the invocation
//! below and its decoder (`impl RawSb` in `iq_sel.rs`, `impl SbDecode` beside
//! `kquant::walk`). The raw family's launch dispatch ([`RawType`], the
//! `launch_raw_*` matches) and the Walk A family's launchers
//! (`enqueue_gemv_q5k_sel` and its kin) come from the same line, so a caller
//! of a new type calls the method the line names.
//!
//! The launch contracts spell the stacks in the format's file bytes
//! (`4 · w.len() >= .. · bb · n_sb`, `w` in whole words) for the raw family
//! and in super-block words for Walk A; `bb` and `words` are literals, and a
//! `const` assert per line holds each to its decoder's constant.
//!
//! The types are the card columns of each type's `gguf::QRow`, read through
//! `kernels::gate_up` and `kernels::down`: a const assert per line refuses a
//! line that has a gate·up or down entry where the row names none, or lacks
//! one where the row names one. The lines stay here because they name this
//! module's PTX entries, which the pure row cannot.

use crate::GpuError;
use crate::cols4::Cols4Kernels;
use crate::cores::l2_prefetch;
use crate::fault::FaultSink;
use crate::iq::{IQ2XXS_TAB_WORDS, Iq2XxsTab};
use crate::iq_sel::{
    Iq1M, Iq1S, Iq2S, Iq2Xs, Iq2Xxs, Iq3S, Iq3Xxs, Iq4Xs, Q1_0, Q2_0, Q2k, RawDown32Launch,
    RawDownLaunch, RawGateUpLaunch, RawSb, blk32_kernels, down_sel_body, down_sel32_body,
    down_warp_rows, gate_up_sel_body,
};
use crate::kquant::cols::{
    DOWN_WARP_ROWS, Run, WalkA, down_cols_body, down_cols_grid, gate_up_cols_body,
};
use crate::kquant::sel::{
    ARENA_PARTS, Fmt, GateUpAct, GateUpAt, SelDown, SelDownAt, down_at_dims, down_dims,
    gate_up_act_at_body, gate_up_act_body, gate_up_at_dims, gate_up_dims, gemv_at_body,
    gemv_sel_body, prefetch_gate_up_row, walk_a_planes,
};
use crate::kquant::walk::{Q4k, SbDecode, row_dot, store_token_major};
use crate::kquant::{Q5k, Q8_0};
use crate::raw_cols::RawColsKernels;
use crate::{DeviceTensor, Q8Act, launch_u32};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, thread};
use cuda_host::cuda_module;
use gguf::quant::GgmlType;
use model::placement::kernels;
use std::marker::PhantomData;
use std::sync::Arc;

/// Threads per block of every entry, one warp per output row.
pub const THREADS: u32 = 256;
/// Output rows a block computes: one per warp.
pub const ROWS_PER_BLOCK: usize = THREADS as usize / 32;
/// The most columns an entry that reads a dense matrix once dots
/// (`walk_gemv_mcol`, whose launch contract spells it as a literal).
const ONCE_COLS: usize = 8;

// The entries' launch attributes spell the block as a literal.
const _: () = assert!(THREADS == 256);

/// A raw-block type's row in the invocation: what its launchers check a stack
/// against and which entries it has.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RawType {
    pub(crate) ty: GgmlType,
    /// The type's ggml name, as the launchers' errors spell it.
    pub(crate) name: &'static str,
    /// File bytes per 256-value super-block.
    pub(crate) bb: usize,
    pub(crate) gate_up: bool,
    /// The down reads a column a run of `slots_per_col` slots (`down_tab`).
    pub(crate) down_cols: bool,
    /// A down over the 32-value activation (`down32` or `down32_tab`).
    pub(crate) down32: bool,
}

/// The entry-writing macro: one `#[cuda_module]` named `$m` holding every
/// entry of the lines, `$S` the struct that owns its launchers, `$hm` the
/// hand-written module that is bound with it (the 32-value-block entry,
/// whose body is not generic over either decoder trait).
macro_rules! quant_sel_module {
    (
        module: $m:ident,
        owner: $S:ident,
        hand: $hm:ident,
        raw {
            $(
                $RTy:ident $rggml:ident bb $bb:tt {
                    $(
                        gate_up: $gu:ident, $gup:ident,
                    )?
                    $(
                        gate_up_tab: $gut:ident, $gutp:ident, $GTab:ident, $gtabw:ident,
                    )?
                    $(
                        down: $dn:ident, $dnp:ident,
                    )?
                    $(
                        down_tab: $dt:ident, $dtp:ident, $Tab:ident, $tabw:ident,
                    )?
                    $(
                        down32: $d3:ident, $d3p:ident,
                    )?
                    $(
                        down32_tab: $d3t:ident, $d3tp:ident, $T3ab:ident, $t3abw:ident,
                    )?
                }
            )*
        }
        walk {
            $(
                $WTy:ident $wggml:ident words $ww:tt {
                    $(
                        walk_gemv: $gv:ident, $gvp:ident, $gve:ident,
                    )?
                    $(
                        walk_gate_up: $wgu:ident, $wgup:ident, $wgue:ident,
                            prefetch $wgf:ident, $wgfp:ident,
                    )?
                    $(
                        walk_gemv_mcol: $gvm:ident, $gvmp:ident, $gvme:ident,
                    )?
                    $(
                        walk_gemv_cols: $gvc:ident, $gvcp:ident, $gvce:ident,
                    )?
                    $(
                        walk_gate_up_cols: $wgc:ident, $wgcp:ident, $wgce:ident,
                    )?
                    $(
                        walk_gemv_at: $gva:ident, $gvap:ident, $gvae:ident,
                    )?
                    $(
                        walk_gate_up_at: $wgua:ident, $wguap:ident, $wguae:ident,
                    )?
                }
            )*
        }
    ) => {
        $( const _: () = assert!(<$RTy as RawSb>::BB == $bb); )*
        $( const _: () = assert!(<$WTy as SbDecode>::WORDS == $ww); )*
        // A raw line has a `gate_up` or `gate_up_tab` entry exactly where
        // `kernels::gate_up` has a row for its type and a `down` or `down_tab`
        // entry exactly where `kernels::down` has one; a Walk A line has a
        // `walk_gate_up` entry exactly where `kernels::gate_up` has a row.
        $(
            const _: () = assert!(
                kernels::gate_up(GgmlType::$rggml).is_some()
                    == (<[&str]>::len(&[$( stringify!($gu) ),*])
                        + <[&str]>::len(&[$( stringify!($gut) ),*])
                        == 1)
            );
            const _: () = assert!(
                kernels::down(GgmlType::$rggml).is_some()
                    == (<[&str]>::len(&[$( stringify!($dn) ),*])
                        + <[&str]>::len(&[$( stringify!($dt) ),*])
                        == 1)
            );
            // A `down32` or `down32_tab` entry exactly where the relu² leg's
            // rule names the type (`kernels::relu2_iq_runs`).
            const _: () = assert!(
                kernels::relu2_iq_runs(GgmlType::$rggml)
                    == (<[&str]>::len(&[$( stringify!($d3) ),*])
                        + <[&str]>::len(&[$( stringify!($d3t) ),*])
                        == 1)
            );
        )*
        $(
            const _: () = assert!(
                kernels::gate_up(GgmlType::$wggml).is_some()
                    == (<[&str]>::len(&[$( stringify!($wgu) ),*]) == 1)
            );
        )*

        #[allow(
            dead_code,
            reason = "#[cuda_module] derives an `_unchecked` launcher per entry that no caller uses"
        )]
        #[cuda_module]
        pub(crate) mod $m {
            use super::*;

            $(
                $(
                    /// The gate·up `_sel` over raw blocks of the line's type
                    /// ([`gate_up_sel_body`]): the rule is a launch argument,
                    /// and `m_cols` only bounds the activation in the launch
                    /// contract.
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
                            4 * wg.len() >= n_experts * rows_per_expert * $bb * n_sb,
                            4 * wu.len() >= n_experts * rows_per_expert * $bb * n_sb,
                            slots_per_col >= 1,
                            n_slots <= m_cols * slots_per_col,
                            q.len() >= m_cols * 256 * n_grp,
                            d8.len() >= m_cols * 2 * n_sb,
                            sel.len() >= n_slots,
                            h.len() >= n_slots * rows_per_expert
                        )
                    )]
                    pub fn $gu(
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
                        n_grp: u32,
                        act: u32,
                        limit: f32,
                        fault: FaultSink,
                        mut h: DisjointSlice<f32>,
                    ) {
                        // m_cols only bounds the activation in the launch contract.
                        let _ = m_cols;
                        let t = thread::index_1d().get() % THREADS as usize;
                        let row = (thread::index_1d().get() / THREADS as usize) * ROWS_PER_BLOCK + t / 32;
                        if row >= n_slots as usize * rows_per_expert as usize {
                            return;
                        }
                        // The launch contract is the body's (`bb` bytes a
                        // super-block); the host passes n_grp = ceil(n_sb/4)
                        // and one of Act::code's codes; the return above is
                        // warp-uniform (a warp's lanes share `row`) and keeps
                        // row in range.
                        gate_up_sel_body::<$RTy, $RTy>(
                            wg,
                            wu,
                            q,
                            d8,
                            sel,
                            n_experts,
                            rows_per_expert,
                            slots_per_col,
                            n_sb,
                            n_grp,
                            act,
                            limit,
                            fault,
                            row,
                            &mut h,
                            ((), ()),
                        );
                    }
                )?

                $(
                    /// The gate·up `_sel` over raw blocks of a format with a
                    /// shared table ([`gate_up_sel_body`]): the table is
                    /// filled into shared memory ahead of any return, the
                    /// rule is a launch argument, and `m_cols` only bounds
                    /// the activation in the launch contract.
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
                            4 * wg.len() >= n_experts * rows_per_expert * $bb * n_sb,
                            4 * wu.len() >= n_experts * rows_per_expert * $bb * n_sb,
                            slots_per_col >= 1,
                            n_slots <= m_cols * slots_per_col,
                            q.len() >= m_cols * 256 * n_grp,
                            d8.len() >= m_cols * 2 * n_sb,
                            sel.len() >= n_slots,
                            h.len() >= n_slots * rows_per_expert
                        )
                    )]
                    pub fn $gut(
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
                        n_grp: u32,
                        act: u32,
                        limit: f32,
                        fault: FaultSink,
                        mut h: DisjointSlice<f32>,
                    ) {
                        static mut TAB: SharedArray<u32, $gtabw> = SharedArray::UNINIT;
                        // SAFETY: TAB is this block's alone; every thread of the
                        // 256-thread block fills it here, before any return.
                        let tab = unsafe { $GTab::fill(SharedArray::as_raw_mut_ptr(&raw mut TAB)) };
                        // m_cols only bounds the activation in the launch contract.
                        let _ = m_cols;
                        let t = thread::index_1d().get() % THREADS as usize;
                        let row = (thread::index_1d().get() / THREADS as usize) * ROWS_PER_BLOCK + t / 32;
                        if row >= n_slots as usize * rows_per_expert as usize {
                            return;
                        }
                        // The launch contract is the body's (`bb` bytes a
                        // super-block); the host passes n_grp = ceil(n_sb/4)
                        // and one of Act::code's codes; the return above is
                        // warp-uniform (a warp's lanes share `row`) and keeps
                        // row in range.
                        gate_up_sel_body::<$RTy, $RTy>(
                            wg,
                            wu,
                            q,
                            d8,
                            sel,
                            n_experts,
                            rows_per_expert,
                            slots_per_col,
                            n_sb,
                            n_grp,
                            act,
                            limit,
                            fault,
                            row,
                            &mut h,
                            (tab, tab),
                        );
                    }
                )?

                $(
                    /// The down `_sel` over raw blocks of the line's type
                    /// ([`down_sel_body`]): eight warps a 256-thread block, each
                    /// [`down_warp_rows`] output rows; output row `n = slot ·
                    /// rows_per_expert + r` is `y[n]`, the dot of weight row
                    /// `sel[slot] · rows_per_expert + r` with column `slot` of
                    /// the [`Q8Act`](crate::tensor::Q8Act).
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
                            4 * w.len() >= n_experts * rows_per_expert * $bb * n_sb,
                            q.len() >= n_slots * 256 * n_grp,
                            d8.len() >= n_slots * 2 * n_sb,
                            sel.len() >= n_slots,
                            y.len() >= n_slots * rows_per_expert
                        )
                    )]
                    pub fn $dn(
                        w: &[u32],
                        q: &[u32],
                        d8: &[f32],
                        sel: &[u32],
                        n_experts: u32,
                        rows_per_expert: u32,
                        n_slots: u32,
                        n_sb: u32,
                        n_grp: u32,
                        fault: FaultSink,
                        mut y: DisjointSlice<f32>,
                    ) {
                        let t = thread::index_1d().get() % THREADS as usize;
                        let at = (thread::index_1d().get() / THREADS as usize) * ROWS_PER_BLOCK + t / 32;
                        let warp_rows = down_warp_rows(n_sb, rows_per_expert) as usize;
                        if at * warp_rows >= n_slots as usize * rows_per_expert as usize {
                            return;
                        }
                        // The launch contract is the body's; the host passes
                        // n_grp = ceil(n_sb/4); the return above is
                        // warp-uniform and, the rows even where a warp takes
                        // two, keeps the warp's rows in range.
                        down_sel_body::<$RTy>(
                            w,
                            q,
                            d8,
                            sel,
                            n_experts,
                            rows_per_expert,
                            1,
                            n_sb,
                            n_grp,
                            fault,
                            at,
                            &mut y,
                            (),
                        );
                    }
                )?

                $(
                    /// The down `_sel` over raw blocks of a format with a
                    /// shared table ([`down_sel_body`]): the table is filled
                    /// into shared memory ahead of any return, and slot `s`
                    /// reads column `s / slots_per_col` of the activation (a
                    /// routed up shares a token's column; a down is
                    /// `slots_per_col` 1). `m_cols` only bounds the activation
                    /// in the launch contract.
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
                            4 * w.len() >= n_experts * rows_per_expert * $bb * n_sb,
                            slots_per_col >= 1,
                            n_slots <= m_cols * slots_per_col,
                            q.len() >= m_cols * 256 * n_grp,
                            d8.len() >= m_cols * 2 * n_sb,
                            sel.len() >= n_slots,
                            y.len() >= n_slots * rows_per_expert
                        )
                    )]
                    pub fn $dt(
                        w: &[u32],
                        q: &[u32],
                        d8: &[f32],
                        sel: &[u32],
                        n_experts: u32,
                        rows_per_expert: u32,
                        n_slots: u32,
                        m_cols: u32,
                        slots_per_col: u32,
                        n_sb: u32,
                        n_grp: u32,
                        fault: FaultSink,
                        mut y: DisjointSlice<f32>,
                    ) {
                        static mut TAB: SharedArray<u32, $tabw> = SharedArray::UNINIT;
                        // SAFETY: TAB is this block's alone; every thread of the
                        // 256-thread block fills it here, before any return.
                        let tab = unsafe { $Tab::fill(SharedArray::as_raw_mut_ptr(&raw mut TAB)) };
                        // m_cols only bounds the activation in the launch contract.
                        let _ = m_cols;
                        let t = thread::index_1d().get() % THREADS as usize;
                        let at = (thread::index_1d().get() / THREADS as usize) * ROWS_PER_BLOCK + t / 32;
                        let warp_rows = down_warp_rows(n_sb, rows_per_expert) as usize;
                        if at * warp_rows >= n_slots as usize * rows_per_expert as usize {
                            return;
                        }
                        // The launch contract is the body's (n_slots <= m_cols ·
                        // slots_per_col, so every slot's column is below
                        // m_cols); the host passes n_grp = ceil(n_sb/4); the
                        // return above is warp-uniform and, the rows even where
                        // a warp takes two, keeps the warp's rows in range.
                        down_sel_body::<$RTy>(
                            w,
                            q,
                            d8,
                            sel,
                            n_experts,
                            rows_per_expert,
                            slots_per_col,
                            n_sb,
                            n_grp,
                            fault,
                            at,
                            &mut y,
                            tab,
                        );
                    }
                )?

                $(
                    /// The down `_sel` over raw blocks of the line's type and
                    /// the 32-value activation ([`down_sel32_body`]): one warp
                    /// per output row, eight rows per 256-thread block; thread
                    /// row `n = slot · rows_per_expert + r` stores `y[n]`, the
                    /// dot of weight row `sel[slot] · rows_per_expert + r` with
                    /// column `slot` of the
                    /// [`Q8Blocks32`](crate::q5::Q8Blocks32), each sub-block
                    /// against its own block's scale.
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
                            4 * w.len() >= n_experts * rows_per_expert * $bb * n_sb,
                            q.len() >= n_slots * 256 * n_grp,
                            d8.len() >= n_slots * 8 * n_sb,
                            sel.len() >= n_slots,
                            y.len() >= n_slots * rows_per_expert
                        )
                    )]
                    pub fn $d3(
                        w: &[u32],
                        q: &[u32],
                        d8: &[f32],
                        sel: &[u32],
                        n_experts: u32,
                        rows_per_expert: u32,
                        n_slots: u32,
                        n_sb: u32,
                        n_grp: u32,
                        fault: FaultSink,
                        mut y: DisjointSlice<f32>,
                    ) {
                        let t = thread::index_1d().get() % THREADS as usize;
                        let row = (thread::index_1d().get() / THREADS as usize) * ROWS_PER_BLOCK + t / 32;
                        if row >= n_slots as usize * rows_per_expert as usize {
                            return;
                        }
                        // The launch contract is the body's; the host passes
                        // n_grp = ceil(n_sb/4) (the activation's q_stride is
                        // 256 · n_grp); the return above is warp-uniform and
                        // keeps row in range.
                        down_sel32_body::<$RTy>(
                            w,
                            q,
                            d8,
                            sel,
                            n_experts,
                            rows_per_expert,
                            n_sb,
                            n_grp,
                            fault,
                            row,
                            &mut y,
                            (),
                        );
                    }
                )?

                $(
                    /// The down `_sel` over raw blocks of a format with a
                    /// shared table and the 32-value activation
                    /// ([`down_sel32_body`]): the table is filled into shared
                    /// memory ahead of any return; slot `s` reads column `s`
                    /// of the [`Q8Blocks32`](crate::q5::Q8Blocks32), each
                    /// sub-block against its own block's scale.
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
                            4 * w.len() >= n_experts * rows_per_expert * $bb * n_sb,
                            q.len() >= n_slots * 256 * n_grp,
                            d8.len() >= n_slots * 8 * n_sb,
                            sel.len() >= n_slots,
                            y.len() >= n_slots * rows_per_expert
                        )
                    )]
                    pub fn $d3t(
                        w: &[u32],
                        q: &[u32],
                        d8: &[f32],
                        sel: &[u32],
                        n_experts: u32,
                        rows_per_expert: u32,
                        n_slots: u32,
                        n_sb: u32,
                        n_grp: u32,
                        fault: FaultSink,
                        mut y: DisjointSlice<f32>,
                    ) {
                        static mut TAB: SharedArray<u32, $t3abw> = SharedArray::UNINIT;
                        // SAFETY: TAB is this block's alone; every thread of the
                        // 256-thread block fills it here, before any return.
                        let tab = unsafe { $T3ab::fill(SharedArray::as_raw_mut_ptr(&raw mut TAB)) };
                        let t = thread::index_1d().get() % THREADS as usize;
                        let row = (thread::index_1d().get() / THREADS as usize) * ROWS_PER_BLOCK + t / 32;
                        if row >= n_slots as usize * rows_per_expert as usize {
                            return;
                        }
                        // The launch contract is the body's; the host passes
                        // n_grp = ceil(n_sb/4) (the activation's q_stride is
                        // 256 · n_grp); the return above is warp-uniform and
                        // keeps row in range.
                        down_sel32_body::<$RTy>(
                            w,
                            q,
                            d8,
                            sel,
                            n_experts,
                            rows_per_expert,
                            n_sb,
                            n_grp,
                            fault,
                            row,
                            &mut y,
                            tab,
                        );
                    }
                )?
            )*

            $(
                $(
                    /// The Walk A down `_sel` of the line's type
                    /// ([`gemv_sel_body`]), four blocks an SM pinned: a
                    /// register count past 64 spills (the spill ratchet's red)
                    /// instead of dropping a resident block.
                    #[allow(
                        clippy::too_many_arguments,
                        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
                    )]
                    #[kernel]
                    #[launch_bounds(256, 4)]
                    #[launch_contract(
                        domain = 1,
                        block = (256, 1, 1),
                        requires = (
                            w.len() >= n_experts * rows_per_expert * $ww * n_sb,
                            q.len() >= n_slots * 256 * iters,
                            s8.len() >= n_slots * 8 * n_sb,
                            d8.len() >= n_slots * 2 * n_sb,
                            sel.len() >= n_slots,
                            y.len() >= n_slots * rows_per_expert
                        )
                    )]
                    pub fn $gv(
                        w: &[u32],
                        q: &[u32],
                        s8: &[i32],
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
                        let t = thread::index_1d().get() % THREADS as usize;
                        let row = (thread::index_1d().get() / THREADS as usize) * ROWS_PER_BLOCK + t / 32;
                        if row >= n_slots as usize * rows_per_expert as usize {
                            return;
                        }
                        // SAFETY: the launch contract is the body's (`words` =
                        // the decoder's WORDS); the host passes iters =
                        // ceil(n_sb/4); the return above is warp-uniform (a
                        // warp's lanes share `row`) and keeps row in range.
                        unsafe {
                            gemv_sel_body::<$WTy>(
                                w,
                                q,
                                s8,
                                d8,
                                sel,
                                n_experts,
                                rows_per_expert,
                                n_sb,
                                iters,
                                fault,
                                row,
                                &mut y,
                            );
                        }
                    }
                )?

                $(
                    /// The Walk A gate·up of the line's type with its rule as
                    /// an argument ([`gate_up_act_body`]), four blocks an SM
                    /// pinned as the down.
                    #[allow(
                        clippy::too_many_arguments,
                        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
                    )]
                    #[kernel]
                    #[launch_bounds(256, 4)]
                    #[launch_contract(
                        domain = 1,
                        block = (256, 1, 1),
                        requires = (
                            wg.len() >= n_experts * rows_per_expert * $ww * n_sb,
                            wu.len() >= n_experts * rows_per_expert * $ww * n_sb,
                            slots_per_col >= 1,
                            n_slots <= m_cols * slots_per_col,
                            q.len() >= m_cols * 256 * iters,
                            s8.len() >= m_cols * 8 * n_sb,
                            d8.len() >= m_cols * 2 * n_sb,
                            sel.len() >= n_slots,
                            h.len() >= n_slots * rows_per_expert
                        )
                    )]
                    pub fn $wgu(
                        wg: &[u32],
                        wu: &[u32],
                        q: &[u32],
                        s8: &[i32],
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
                        // m_cols only bounds the activation in the launch contract.
                        let _ = m_cols;
                        let t = thread::index_1d().get() % THREADS as usize;
                        let row = (thread::index_1d().get() / THREADS as usize) * ROWS_PER_BLOCK + t / 32;
                        if row >= n_slots as usize * rows_per_expert as usize {
                            return;
                        }
                        // SAFETY: the launch contract is the body's (`words` =
                        // the decoder's WORDS); the host passes iters =
                        // ceil(n_sb/4) and one of Act::code's codes; the return
                        // above is warp-uniform and keeps row in range.
                        unsafe {
                            gate_up_act_body::<$WTy>(
                                wg,
                                wu,
                                q,
                                s8,
                                d8,
                                sel,
                                n_experts,
                                rows_per_expert,
                                slots_per_col,
                                n_sb,
                                iters,
                                act,
                                limit,
                                fault,
                                row,
                                &mut h,
                            );
                        }
                    }

                    /// The Walk A gate·up with each warp's gate and up rows asked of L2
                    /// first ([`prefetch_gate_up_row`]): the entry an
                    /// integrated device launches.
                    #[allow(
                        clippy::too_many_arguments,
                        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
                    )]
                    #[kernel]
                    #[launch_bounds(256, 4)]
                    #[launch_contract(
                        domain = 1,
                        block = (256, 1, 1),
                        requires = (
                            wg.len() >= n_experts * rows_per_expert * $ww * n_sb,
                            wu.len() >= n_experts * rows_per_expert * $ww * n_sb,
                            slots_per_col >= 1,
                            n_slots <= m_cols * slots_per_col,
                            q.len() >= m_cols * 256 * iters,
                            s8.len() >= m_cols * 8 * n_sb,
                            d8.len() >= m_cols * 2 * n_sb,
                            sel.len() >= n_slots,
                            h.len() >= n_slots * rows_per_expert
                        )
                    )]
                    pub fn $wgf(
                        wg: &[u32],
                        wu: &[u32],
                        q: &[u32],
                        s8: &[i32],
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
                        // m_cols only bounds the activation in the launch contract.
                        let _ = m_cols;
                        let t = thread::index_1d().get() % THREADS as usize;
                        let row = (thread::index_1d().get() / THREADS as usize) * ROWS_PER_BLOCK + t / 32;
                        if row >= n_slots as usize * rows_per_expert as usize {
                            return;
                        }
                        // SAFETY: the launch contract is this fn's, and row is in
                        // range by the return above.
                        unsafe {
                            prefetch_gate_up_row::<$WTy>(
                                wg,
                                wu,
                                sel,
                                n_experts,
                                rows_per_expert,
                                n_sb,
                                row,
                            );
                        }
                        // SAFETY: the launch contract is the body's (`words` =
                        // the decoder's WORDS); the host passes iters =
                        // ceil(n_sb/4) and one of Act::code's codes; the return
                        // above is warp-uniform and keeps row in range.
                        unsafe {
                            gate_up_act_body::<$WTy>(
                                wg,
                                wu,
                                q,
                                s8,
                                d8,
                                sel,
                                n_experts,
                                rows_per_expert,
                                slots_per_col,
                                n_sb,
                                iters,
                                act,
                                limit,
                                fault,
                                row,
                                &mut h,
                            );
                        }
                    }
                )?

                $(
                    /// A dense matrix of the line's type against `m_cols`
                    /// (1..=8) q8_1 columns, token-major: `y[c · n_rows + r]`
                    /// is the one-column launch of column `c`, bit for bit
                    /// (`kquant::walk::row_dot`). One warp a row, each weight
                    /// word read once for all the columns; `ahead` asks L2 for
                    /// the row first.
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
                            w.len() >= n_rows * $ww * n_sb,
                            q.len() >= m_cols * 256 * iters,
                            s8.len() >= m_cols * 8 * n_sb,
                            d8.len() >= m_cols * 2 * n_sb,
                            y.len() >= n_rows * m_cols,
                            m_cols >= 1,
                            m_cols <= 8
                        )
                    )]
                    pub fn $gvm(
                        w: &[u32],
                        q: &[u32],
                        s8: &[i32],
                        d8: &[f32],
                        n_rows: u32,
                        m_cols: u32,
                        n_sb: u32,
                        iters: u32,
                        ahead: u32,
                        mut y: DisjointSlice<f32>,
                    ) {
                        let t = thread::index_1d().get() % THREADS as usize;
                        let row = (thread::index_1d().get() / THREADS as usize) * ROWS_PER_BLOCK + t / 32;
                        let rows = n_rows as usize;
                        if row >= rows {
                            return;
                        }
                        let (lane, m, n_sb) = (t % 32, m_cols as usize, n_sb as usize);
                        if ahead != 0 {
                            let bytes = 4 * $ww * n_sb;
                            l2_prefetch(w, row * bytes, bytes, lane);
                        }
                        // SAFETY: row < n_rows, so the row's words and the
                        // columns' windows are the launch contract's; the host
                        // passes iters = ceil(n_sb/4); the return above is
                        // warp-uniform and m_cols a launch-wide 1..=8.
                        let f = unsafe {
                            row_dot::<$WTy>(w, q, s8, d8, n_sb, iters, row, 0, m, lane)
                        };
                        // SAFETY: y.len() >= n_rows · m_cols, and row row's
                        // values are this warp's alone.
                        unsafe { store_token_major(&f, m, (rows, row), lane, &mut y) };
                    }
                )?

                $(
                    /// The Walk A down of the line's type over a run whose
                    /// slots can name one expert ([`down_cols_body`]), a warp
                    /// taking `warp_rows` rows of a slot; `ahead` asks L2 for a
                    /// warp's rows first.
                    #[allow(
                        clippy::too_many_arguments,
                        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
                    )]
                    #[kernel]
                    #[launch_bounds(256, 4)]
                    #[launch_contract(
                        domain = 1,
                        block = (256, 1, 1),
                        requires = (
                            w.len() >= n_experts * rows_per_expert * $ww * n_sb,
                            q.len() >= n_slots * 256 * iters,
                            s8.len() >= n_slots * 8 * n_sb,
                            d8.len() >= n_slots * 2 * n_sb,
                            sel.len() >= n_slots,
                            y.len() >= n_slots * rows_per_expert,
                            warp_rows >= 1,
                            rows_per_expert == slot_warps * warp_rows
                        )
                    )]
                    pub fn $gvc(
                        w: &[u32],
                        q: &[u32],
                        s8: &[i32],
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
                        let t = thread::index_1d().get() % THREADS as usize;
                        let at = (thread::index_1d().get() / THREADS as usize) * ROWS_PER_BLOCK + t / 32;
                        let walk = WalkA::<$WTy> {
                            q,
                            s8,
                            d8,
                            n_sb: n_sb as usize,
                            iters,
                            format: PhantomData,
                        };
                        let run = Run {
                            sel,
                            n_experts,
                            rows_per_expert,
                            n_slots,
                            ahead: ahead != 0,
                            fault,
                        };
                        // SAFETY: the launch contract is the body's (`words` =
                        // the decoder's WORDS); the host passes iters =
                        // ceil(n_sb/4).
                        unsafe { down_cols_body(&walk, w, &run, (at, slot_warps, warp_rows), &mut y) };
                    }
                )?

                $(
                    /// The Walk A gate·up of the line's type over a run whose
                    /// slots can name one expert ([`gate_up_cols_body`]);
                    /// `ahead` asks L2 for each warp's two rows first.
                    #[allow(
                        clippy::too_many_arguments,
                        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
                    )]
                    #[kernel]
                    #[launch_bounds(256, 4)]
                    #[launch_contract(
                        domain = 1,
                        block = (256, 1, 1),
                        requires = (
                            wg.len() >= n_experts * rows_per_expert * $ww * n_sb,
                            wu.len() >= n_experts * rows_per_expert * $ww * n_sb,
                            slots_per_col >= 1,
                            n_slots <= m_cols * slots_per_col,
                            q.len() >= m_cols * 256 * iters,
                            s8.len() >= m_cols * 8 * n_sb,
                            d8.len() >= m_cols * 2 * n_sb,
                            sel.len() >= n_slots,
                            h.len() >= n_slots * rows_per_expert
                        )
                    )]
                    pub fn $wgc(
                        wg: &[u32],
                        wu: &[u32],
                        q: &[u32],
                        s8: &[i32],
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
                        // m_cols only bounds the activation in the launch contract.
                        let _ = m_cols;
                        let t = thread::index_1d().get() % THREADS as usize;
                        let row = (thread::index_1d().get() / THREADS as usize) * ROWS_PER_BLOCK + t / 32;
                        if row >= n_slots as usize * rows_per_expert as usize {
                            return;
                        }
                        let walk = WalkA::<$WTy> {
                            q,
                            s8,
                            d8,
                            n_sb: n_sb as usize,
                            iters,
                            format: PhantomData,
                        };
                        let run = Run {
                            sel,
                            n_experts,
                            rows_per_expert,
                            n_slots,
                            ahead: ahead != 0,
                            fault,
                        };
                        // SAFETY: the launch contract is the body's (`words` =
                        // the decoder's WORDS); the host passes iters =
                        // ceil(n_sb/4) and one of Act::code's codes; the return
                        // above is warp-uniform and keeps row in range.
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
                )?

                $(
                    /// The Walk A down arena entry of the line's type
                    /// ([`gemv_at_body`]), four blocks an SM pinned as the
                    /// stack down.
                    #[allow(
                        clippy::too_many_arguments,
                        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
                    )]
                    #[kernel]
                    #[launch_bounds(256, 4)]
                    #[launch_contract(
                        domain = 1,
                        block = (256, 1, 1),
                        requires = (
                            offs.len() >= n_slots * 3,
                            q.len() >= n_slots * 256 * iters,
                            s8.len() >= n_slots * 8 * n_sb,
                            d8.len() >= n_slots * 2 * n_sb,
                            y.len() >= n_slots * rows_per_expert
                        )
                    )]
                    pub fn $gva(
                        arena: &[u32],
                        offs: &[u64],
                        q: &[u32],
                        s8: &[i32],
                        d8: &[f32],
                        rows_per_expert: u32,
                        n_slots: u32,
                        n_sb: u32,
                        iters: u32,
                        fault: FaultSink,
                        mut y: DisjointSlice<f32>,
                    ) {
                        let t = thread::index_1d().get() % THREADS as usize;
                        let row = (thread::index_1d().get() / THREADS as usize) * ROWS_PER_BLOCK + t / 32;
                        if row >= n_slots as usize * rows_per_expert as usize {
                            return;
                        }
                        // SAFETY: the launch contract is the body's (3 =
                        // ARENA_PARTS); the host passes iters = ceil(n_sb/4);
                        // the return above is warp-uniform and keeps row in
                        // range.
                        unsafe {
                            gemv_at_body::<$WTy>(
                                arena,
                                offs,
                                q,
                                s8,
                                d8,
                                rows_per_expert,
                                n_sb,
                                iters,
                                fault,
                                row,
                                &mut y,
                            );
                        }
                    }
                )?

                $(
                    /// The Walk A gate·up arena entry of the line's type
                    /// ([`gate_up_act_at_body`]), four blocks an SM pinned as
                    /// the stack down.
                    #[allow(
                        clippy::too_many_arguments,
                        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
                    )]
                    #[kernel]
                    #[launch_bounds(256, 4)]
                    #[launch_contract(
                        domain = 1,
                        block = (256, 1, 1),
                        requires = (
                            offs.len() >= n_slots * 3,
                            slots_per_col >= 1,
                            n_slots <= m_cols * slots_per_col,
                            q.len() >= m_cols * 256 * iters,
                            s8.len() >= m_cols * 8 * n_sb,
                            d8.len() >= m_cols * 2 * n_sb,
                            h.len() >= n_slots * rows_per_expert
                        )
                    )]
                    pub fn $wgua(
                        arena: &[u32],
                        offs: &[u64],
                        q: &[u32],
                        s8: &[i32],
                        d8: &[f32],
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
                        // m_cols only bounds the activation in the launch contract.
                        let _ = m_cols;
                        let t = thread::index_1d().get() % THREADS as usize;
                        let row = (thread::index_1d().get() / THREADS as usize) * ROWS_PER_BLOCK + t / 32;
                        if row >= n_slots as usize * rows_per_expert as usize {
                            return;
                        }
                        // SAFETY: the launch contract is the body's (3 =
                        // ARENA_PARTS); the host passes iters = ceil(n_sb/4)
                        // and one of Act::code's codes; the return above is
                        // warp-uniform and keeps row in range.
                        unsafe {
                            gate_up_act_at_body::<$WTy>(
                                arena,
                                offs,
                                q,
                                s8,
                                d8,
                                rows_per_expert,
                                slots_per_col,
                                n_sb,
                                iters,
                                act,
                                limit,
                                fault,
                                row,
                                &mut h,
                            );
                        }
                    }
                )?
            )*
        }

        /// The loaded expert-select module and its launchers. Owns no stream:
        /// every enqueue takes the engine stream, so launches order with the
        /// step and are capturable.
        pub struct $S {
            pub(crate) module: $m::LoadedModule,
            pub(crate) hand: $hm::LoadedModule,
            /// The fault word of the `Gpu` that owns the context: the launches'
            /// sinks point into it, and the modules keep it alive.
            _fault: Arc<DeviceBuffer<u32>>,
            /// [`crate::row_prefetch`] of the context's device: the Walk A
            /// gate·ups launch their `_prefetch` entries.
            row_prefetch: bool,
            /// [`crate::reads_once`] of the context's device.
            pub(crate) read_once: bool,
            /// The raw types' entries of a dense matrix over several columns.
            raw_cols: RawColsKernels,
            /// The entries of a dense matrix over two to eight interleaved columns.
            pub(crate) cols4: Cols4Kernels,
        }

        impl $S {
            /// Load this file's device bundle into `ctx`, whose launches raise
            /// into `word`, the fault word of the `Gpu` that owns `ctx`
            /// ([`crate::Gpu::fault_word`]); a word of another context is
            /// refused. Load-time only.
            pub fn load(
                ctx: &Arc<CudaContext>,
                word: &Arc<DeviceBuffer<u32>>,
            ) -> Result<$S, GpuError> {
                let fault =
                    crate::module_fault_word(ctx, word, concat!(stringify!($S), "::load"))?;
                // SAFETY: this package owns $m's embedded bundle; its
                // launchers check their launch contracts.
                let module = unsafe { crate::shared_module!($m, ctx)? };
                // SAFETY: this package owns $hm's embedded bundle; its
                // launchers check their launch contracts.
                let hand = unsafe { crate::shared_module!($hm, ctx)? };
                Ok($S {
                    module,
                    hand,
                    _fault: fault,
                    row_prefetch: crate::row_prefetch(ctx)?,
                    read_once: crate::reads_once(ctx)?,
                    raw_cols: RawColsKernels::load(ctx)?,
                    cols4: Cols4Kernels::load(ctx)?,
                })
            }

            /// The raw-block types the invocation lists, in its order.
            pub(crate) const RAW_TYPES: &'static [RawType] = &[
                $(
                    RawType {
                        ty: GgmlType::$rggml,
                        name: stringify!($rggml),
                        bb: $bb,
                        gate_up: <[&str]>::len(&[$( stringify!($gu) ),*])
                            + <[&str]>::len(&[$( stringify!($gut) ),*])
                            == 1,
                        down_cols: <[&str]>::len(&[$( stringify!($dt) ),*]) == 1,
                        down32: <[&str]>::len(&[$( stringify!($d3) ),*])
                            + <[&str]>::len(&[$( stringify!($d3t) ),*])
                            == 1,
                    },
                )*
            ];

            /// Launch the raw-block gate·up entry of `ty` over `grid` blocks
            /// of [`THREADS`]; an `Err` names a type with no such entry.
            pub(crate) fn launch_raw_gate_up(
                &self,
                stream: &CudaStream,
                ty: GgmlType,
                grid: u32,
                a: &RawGateUpLaunch<'_>,
                fault: FaultSink,
                h: &mut DeviceBuffer<f32>,
            ) -> Result<(), GpuError> {
                let cfg = LaunchConfig1D::new(grid, THREADS, 0);
                match ty {
                    $( $(
                        GgmlType::$rggml => {
                            let prep = self.module.$gup(cfg)?;
                            self.module.$gu(
                                stream,
                                &prep,
                                a.wg,
                                a.wu,
                                a.q,
                                a.d8,
                                a.sel,
                                a.n_experts,
                                a.rows_per_expert,
                                a.n_slots,
                                a.m_cols,
                                a.slots_per_col,
                                a.n_sb,
                                a.n_grp,
                                a.act,
                                a.limit,
                                fault,
                                h,
                            )?;
                        }
                    )? $(
                        GgmlType::$rggml => {
                            let prep = self.module.$gutp(cfg)?;
                            self.module.$gut(
                                stream,
                                &prep,
                                a.wg,
                                a.wu,
                                a.q,
                                a.d8,
                                a.sel,
                                a.n_experts,
                                a.rows_per_expert,
                                a.n_slots,
                                a.m_cols,
                                a.slots_per_col,
                                a.n_sb,
                                a.n_grp,
                                a.act,
                                a.limit,
                                fault,
                                h,
                            )?;
                        }
                    )? )*
                    other => {
                        return Err(GpuError::shape(
                            "launch_raw_gate_up",
                            format!("no raw-block gate·up entry for {other:?}"),
                        ));
                    }
                }
                Ok(())
            }

            /// Launch the raw-block down entry of `ty` over `grid` blocks of
            /// [`THREADS`]; an `Err` names a type with no such entry.
            pub(crate) fn launch_raw_down(
                &self,
                stream: &CudaStream,
                ty: GgmlType,
                grid: u32,
                a: &RawDownLaunch<'_>,
                fault: FaultSink,
                y: &mut DeviceBuffer<f32>,
            ) -> Result<(), GpuError> {
                let cfg = LaunchConfig1D::new(grid, THREADS, 0);
                match ty {
                    $( $(
                        GgmlType::$rggml => {
                            let prep = self.module.$dnp(cfg)?;
                            self.module.$dn(
                                stream,
                                &prep,
                                a.w,
                                a.q,
                                a.d8,
                                a.sel,
                                a.n_experts,
                                a.rows_per_expert,
                                a.n_slots,
                                a.n_sb,
                                a.n_grp,
                                fault,
                                y,
                            )?;
                        }
                    )? $(
                        GgmlType::$rggml => {
                            let prep = self.module.$dtp(cfg)?;
                            self.module.$dt(
                                stream,
                                &prep,
                                a.w,
                                a.q,
                                a.d8,
                                a.sel,
                                a.n_experts,
                                a.rows_per_expert,
                                a.n_slots,
                                a.m_cols,
                                a.slots_per_col,
                                a.n_sb,
                                a.n_grp,
                                fault,
                                y,
                            )?;
                        }
                    )? )*
                    other => {
                        return Err(GpuError::shape(
                            "launch_raw_down",
                            format!("no raw-block down entry for {other:?}"),
                        ));
                    }
                }
                Ok(())
            }

            /// Launch the raw-block 32-value down entry of `ty` over `grid`
            /// blocks of [`THREADS`]; an `Err` names a type with no such
            /// entry.
            pub(crate) fn launch_raw_down32(
                &self,
                stream: &CudaStream,
                ty: GgmlType,
                grid: u32,
                a: &RawDown32Launch<'_>,
                fault: FaultSink,
                y: &mut DeviceBuffer<f32>,
            ) -> Result<(), GpuError> {
                let cfg = LaunchConfig1D::new(grid, THREADS, 0);
                match ty {
                    $( $(
                        GgmlType::$rggml => {
                            let prep = self.module.$d3p(cfg)?;
                            self.module.$d3(
                                stream,
                                &prep,
                                a.w,
                                a.q,
                                a.d8,
                                a.sel,
                                a.n_experts,
                                a.rows_per_expert,
                                a.n_slots,
                                a.n_sb,
                                a.n_grp,
                                fault,
                                y,
                            )?;
                        }
                    )? $(
                        GgmlType::$rggml => {
                            let prep = self.module.$d3tp(cfg)?;
                            self.module.$d3t(
                                stream,
                                &prep,
                                a.w,
                                a.q,
                                a.d8,
                                a.sel,
                                a.n_experts,
                                a.rows_per_expert,
                                a.n_slots,
                                a.n_sb,
                                a.n_grp,
                                fault,
                                y,
                            )?;
                        }
                    )? )*
                    other => {
                        return Err(GpuError::shape(
                            "launch_raw_down32",
                            format!("no raw-block 32-value down entry for {other:?}"),
                        ));
                    }
                }
                Ok(())
            }

            $( $(
                /// Enqueue the Walk A down `_sel` of the line's type over
                /// rows in the file's block layout: slot `s` writes `y[s ·
                /// rows_per_expert ..][..rows_per_expert]` as the rows of
                /// expert `sel[s]` dotted with column `s` of `a.act`
                /// ([`crate::kquant::sel`] for the host tier's slot and ids past the
                /// stack, which raise on `fault`). A non-routed down is a
                /// one-expert stack with every id 0. Asynchronous,
                /// allocation-free, capturable.
                pub fn $gve(
                    &self,
                    stream: &CudaStream,
                    a: &SelDown<'_>,
                    fault: FaultSink,
                    y: &mut DeviceBuffer<f32>,
                ) -> Result<(), GpuError> {
                    let fmt = Fmt { name: stringify!($wggml), words: $ww };
                    let d = down_dims(stringify!($gve), fmt, a, y.len())?;
                    let prep = self
                        .module
                        .$gvp(LaunchConfig1D::new(d.grid, THREADS, 0))?;
                    let (q, s8, d8) = walk_a_planes(a.act);
                    self.module.$gv(
                        stream,
                        &prep,
                        a.w.buf(),
                        q,
                        s8,
                        d8,
                        a.sel,
                        d.n_experts,
                        d.rows_per_expert,
                        d.n_slots,
                        d.n_sb,
                        d.iters,
                        fault,
                        y,
                    )?;
                    Ok(())
                }
            )? )*

            $( $(
                /// Enqueue the Walk A gate·up of the line's type over rows in
                /// the file's block layout: slot `s` writes `h[s ·
                /// rows_per_expert ..][..rows_per_expert]` as `a.rule` over
                /// the rows of expert `sel[s]` of both stacks dotted with
                /// column `s / slots_per_col` of `a.act`
                /// ([`crate::kquant::sel`] for the host tier's slot and ids past the
                /// stack, which raise on `fault` and write NaN). A
                /// non-routed gate·up is a one-expert stack with every id 0.
                /// Asynchronous, allocation-free, capturable.
                pub fn $wgue(
                    &self,
                    stream: &CudaStream,
                    a: &GateUpAct<'_>,
                    fault: FaultSink,
                    h: &mut DeviceBuffer<f32>,
                ) -> Result<(), GpuError> {
                    let fmt = Fmt { name: stringify!($wggml), words: $ww };
                    let d = gate_up_dims(stringify!($wgue), fmt, a, h.len())?;
                    let cfg = LaunchConfig1D::new(d.grid, THREADS, 0);
                    let (q, s8, d8) = walk_a_planes(a.act);
                    if self.row_prefetch {
                        let prep = self.module.$wgfp(cfg)?;
                        self.module.$wgf(
                            stream,
                            &prep,
                            a.wg.buf(),
                            a.wu.buf(),
                            q,
                            s8,
                            d8,
                            a.sel,
                            d.n_experts,
                            d.rows_per_expert,
                            d.n_slots,
                            d.m_cols,
                            d.slots_per_col,
                            d.n_sb,
                            d.iters,
                            d.act,
                            d.limit,
                            fault,
                            h,
                        )?;
                    } else {
                        let prep = self.module.$wgup(cfg)?;
                        self.module.$wgu(
                            stream,
                            &prep,
                            a.wg.buf(),
                            a.wu.buf(),
                            q,
                            s8,
                            d8,
                            a.sel,
                            d.n_experts,
                            d.rows_per_expert,
                            d.n_slots,
                            d.m_cols,
                            d.slots_per_col,
                            d.n_sb,
                            d.iters,
                            d.act,
                            d.limit,
                            fault,
                            h,
                        )?;
                    }
                    Ok(())
                }
            )? )*

            $( $(
                /// Enqueue `y = w · act` for a dense matrix `w` of the line's
                /// type (rows of whole super-blocks) over the `act.m()` columns
                /// `act`, token-major: column `c`'s rows from `c · w.rows()`,
                /// each the one-column launch's bit for bit, each weight read
                /// once. Asynchronous, allocation-free, capturable.
                pub fn $gvme(
                    &self,
                    stream: &CudaStream,
                    w: &DeviceTensor<u32>,
                    act: &Q8Act,
                    y: &mut DeviceBuffer<f32>,
                ) -> Result<(), GpuError> {
                    const WHAT: &str = stringify!($gvme);
                    let (rows, m, n_sb) = (w.rows(), act.m(), act.n_sb());
                    if w.cols() != $ww * n_sb || y.len() < rows * m {
                        return Err(GpuError::shape(
                            WHAT,
                            format!(
                                "{rows} rows of {} words against {m} columns of {n_sb} \
                                 super-blocks ({} words a row) into {} values",
                                w.cols(),
                                $ww * n_sb,
                                y.len()
                            ),
                        ));
                    }
                    let n_rows = launch_u32(WHAT, "n_rows", rows)?;
                    let grid = n_rows.div_ceil(ROWS_PER_BLOCK as u32);
                    let prep = self
                        .module
                        .$gvmp(LaunchConfig1D::new(grid, THREADS, 0))?;
                    let n_sb = launch_u32(WHAT, "n_sb", n_sb)?;
                    let (q, s8, d8) = walk_a_planes(act);
                    self.module.$gvm(
                        stream,
                        &prep,
                        w.buf(),
                        q,
                        s8,
                        d8,
                        n_rows,
                        launch_u32(WHAT, "m", m)?,
                        n_sb,
                        n_sb.div_ceil(4),
                        u32::from(self.row_prefetch),
                        y,
                    )?;
                    Ok(())
                }
            )? )*

            $( $(
                /// Enqueue the Walk A down `_sel` of the line's type over a run
                /// whose slots can name one expert: the rows of the slot-local
                /// down for `a`, bit for bit, each distinct expert's weights read
                /// once. The ids, the refusals and the faults are its.
                /// Asynchronous, allocation-free, capturable.
                pub fn $gvce(
                    &self,
                    stream: &CudaStream,
                    a: &SelDown<'_>,
                    fault: FaultSink,
                    y: &mut DeviceBuffer<f32>,
                ) -> Result<(), GpuError> {
                    let fmt = Fmt { name: stringify!($wggml), words: $ww };
                    let d = down_dims(stringify!($gvce), fmt, a, y.len())?;
                    let (grid, slot_warps) =
                        down_cols_grid(stringify!($gvce), a.n_slots, a.rows_per_expert)?;
                    let prep = self
                        .module
                        .$gvcp(LaunchConfig1D::new(grid, THREADS, 0))?;
                    let (q, s8, d8) = walk_a_planes(a.act);
                    self.module.$gvc(
                        stream,
                        &prep,
                        a.w.buf(),
                        q,
                        s8,
                        d8,
                        a.sel,
                        d.n_experts,
                        d.rows_per_expert,
                        d.n_slots,
                        d.n_sb,
                        d.iters,
                        slot_warps,
                        DOWN_WARP_ROWS,
                        u32::from(self.row_prefetch),
                        fault,
                        y,
                    )?;
                    Ok(())
                }
            )? )*

            $( $(
                /// Enqueue the Walk A gate·up of the line's type over a run
                /// whose slots can name one expert: the rows of the slot-local
                /// gate·up for `a`, bit for bit, each distinct expert's weights
                /// read once. The ids, the refusals and the faults are its.
                /// Asynchronous, allocation-free, capturable.
                pub fn $wgce(
                    &self,
                    stream: &CudaStream,
                    a: &GateUpAct<'_>,
                    fault: FaultSink,
                    h: &mut DeviceBuffer<f32>,
                ) -> Result<(), GpuError> {
                    let fmt = Fmt { name: stringify!($wggml), words: $ww };
                    let d = gate_up_dims(stringify!($wgce), fmt, a, h.len())?;
                    let prep = self
                        .module
                        .$wgcp(LaunchConfig1D::new(d.grid, THREADS, 0))?;
                    let (q, s8, d8) = walk_a_planes(a.act);
                    self.module.$wgc(
                        stream,
                        &prep,
                        a.wg.buf(),
                        a.wu.buf(),
                        q,
                        s8,
                        d8,
                        a.sel,
                        d.n_experts,
                        d.rows_per_expert,
                        d.n_slots,
                        d.m_cols,
                        d.slots_per_col,
                        d.n_sb,
                        d.iters,
                        d.act,
                        d.limit,
                        u32::from(self.row_prefetch),
                        fault,
                        h,
                    )?;
                    Ok(())
                }
            )? )*

            $( $(
                /// Enqueue the Walk A down arena entry of the line's type: as
                /// the stack down, slot `s`'s expert the down part at its
                /// offset in `a.arena` (`ARENA_SKIP` skips the slot, a part
                /// past the arena raises on `fault`). Asynchronous,
                /// allocation-free, capturable.
                pub fn $gvae(
                    &self,
                    stream: &CudaStream,
                    a: &SelDownAt<'_>,
                    fault: FaultSink,
                    y: &mut DeviceBuffer<f32>,
                ) -> Result<(), GpuError> {
                    let d = down_at_dims(stringify!($gvae), a, y.len())?;
                    let prep = self
                        .module
                        .$gvap(LaunchConfig1D::new(d.grid, THREADS, 0))?;
                    let (q, s8, d8) = walk_a_planes(a.act);
                    self.module.$gva(
                        stream,
                        &prep,
                        a.arena,
                        a.offs,
                        q,
                        s8,
                        d8,
                        d.rows_per_expert,
                        d.n_slots,
                        d.n_sb,
                        d.iters,
                        fault,
                        y,
                    )?;
                    Ok(())
                }
            )? )*

            $( $(
                /// Enqueue the Walk A gate·up arena entry of the line's type:
                /// as the stack gate·up, slot `s`'s expert the gate and up
                /// parts at its offsets in `a.arena` (a part past the arena
                /// raises on `fault` and writes NaN). Asynchronous,
                /// allocation-free, capturable.
                pub fn $wguae(
                    &self,
                    stream: &CudaStream,
                    a: &GateUpAt<'_>,
                    fault: FaultSink,
                    h: &mut DeviceBuffer<f32>,
                ) -> Result<(), GpuError> {
                    let d = gate_up_at_dims(stringify!($wguae), a, h.len())?;
                    let prep = self
                        .module
                        .$wguap(LaunchConfig1D::new(d.grid, THREADS, 0))?;
                    let (q, s8, d8) = walk_a_planes(a.act);
                    self.module.$wgua(
                        stream,
                        &prep,
                        a.arena,
                        a.offs,
                        q,
                        s8,
                        d8,
                        d.rows_per_expert,
                        d.n_slots,
                        d.m_cols,
                        d.slots_per_col,
                        d.n_sb,
                        d.iters,
                        d.act,
                        d.limit,
                        fault,
                        h,
                    )?;
                    Ok(())
                }
            )? )*
        }
    };
}

quant_sel_module! {
    module: quant_sel,
    owner: QuantSelKernels,
    hand: blk32_kernels,
    raw {
        Iq2Xxs IQ2_XXS bb 66 {
            gate_up_tab: iq2_xxs_gate_up_sel, prepare_iq2_xxs_gate_up_sel, Iq2XxsTab, IQ2XXS_TAB_WORDS,
            down_tab: iq2_xxs_gemv_sel, prepare_iq2_xxs_gemv_sel, Iq2XxsTab, IQ2XXS_TAB_WORDS,
            down32_tab: iq2_xxs_gemv_sel32, prepare_iq2_xxs_gemv_sel32, Iq2XxsTab, IQ2XXS_TAB_WORDS,
        }
        Iq2Xs IQ2_XS bb 74 {
            gate_up: iq2_xs_gate_up_sel, prepare_iq2_xs_gate_up_sel,
            down: iq2_xs_gemv_sel, prepare_iq2_xs_gemv_sel,
        }
        Iq2S IQ2_S bb 82 {
            gate_up: iq2_s_gate_up_sel, prepare_iq2_s_gate_up_sel,
            down: iq2_s_gemv_sel, prepare_iq2_s_gemv_sel,
        }
        Iq1S IQ1_S bb 50 {
            gate_up: iq1_s_gate_up_sel, prepare_iq1_s_gate_up_sel,
            down: iq1_s_gemv_sel, prepare_iq1_s_gemv_sel,
            down32: iq1_s_gemv_sel32, prepare_iq1_s_gemv_sel32,
        }
        Iq1M IQ1_M bb 56 {
            gate_up: iq1_m_gate_up_sel, prepare_iq1_m_gate_up_sel,
            down: iq1_m_gemv_sel, prepare_iq1_m_gemv_sel,
        }
        Q1_0 Q1_0 bb 36 {
            gate_up: q1_0_gate_up_sel, prepare_q1_0_gate_up_sel,
            down: q1_0_gemv_sel, prepare_q1_0_gemv_sel,
        }
        Iq3Xxs IQ3_XXS bb 98 {
            gate_up: iq3_xxs_gate_up_sel, prepare_iq3_xxs_gate_up_sel,
            down: iq3_xxs_gemv_sel, prepare_iq3_xxs_gemv_sel,
        }
        Iq3S IQ3_S bb 110 {
            gate_up: iq3_s_gate_up_sel, prepare_iq3_s_gate_up_sel,
            down: iq3_s_gemv_sel, prepare_iq3_s_gemv_sel,
        }
        Iq4Xs IQ4_XS bb 136 {
            gate_up: iq4_xs_gate_up_sel, prepare_iq4_xs_gate_up_sel,
            down: iq4_xs_gemv_sel, prepare_iq4_xs_gemv_sel,
        }
        Q2k Q2_K bb 84 {
            gate_up: q2_k_gate_up_sel, prepare_q2_k_gate_up_sel,
            down: q2_k_gemv_sel, prepare_q2_k_gemv_sel,
        }
        Q2_0 Q2_0 bb 72 {
            gate_up: q2_0_gate_up_sel, prepare_q2_0_gate_up_sel,
            down: q2_0_gemv_sel, prepare_q2_0_gemv_sel,
        }
    }
    walk {
        Q4k Q4_K words 36 {
            walk_gate_up: kq_gate_up_act_q4k, prepare_kq_gate_up_act_q4k, enqueue_gate_up_q4k,
                prefetch kq_gate_up_act_q4k_prefetch, prepare_kq_gate_up_act_q4k_prefetch,
            walk_gemv_cols: kq_gemv_q4k_cols, prepare_kq_gemv_q4k_cols, enqueue_gemv_q4k_cols,
            walk_gate_up_cols: kq_gate_up_act_q4k_cols, prepare_kq_gate_up_act_q4k_cols, enqueue_gate_up_q4k_cols,
            walk_gate_up_at: kq_gate_up_act_q4k_at, prepare_kq_gate_up_act_q4k_at, enqueue_gate_up_q4k_at,
        }
        Q5k Q5_K words 44 {
            walk_gemv: q5k_gemv_sel, prepare_q5k_gemv_sel, enqueue_gemv_q5k_sel,
            walk_gate_up: kq_gate_up_act_q5k, prepare_kq_gate_up_act_q5k, enqueue_gate_up_q5k,
                prefetch kq_gate_up_act_q5k_prefetch, prepare_kq_gate_up_act_q5k_prefetch,
            walk_gemv_mcol: kq_gemv_q5k_mcol, prepare_kq_gemv_q5k_mcol, enqueue_gemv_q5k_mcol,
            walk_gemv_cols: kq_gemv_q5k_cols, prepare_kq_gemv_q5k_cols, enqueue_gemv_q5k_cols,
            walk_gate_up_cols: kq_gate_up_act_q5k_cols, prepare_kq_gate_up_act_q5k_cols, enqueue_gate_up_q5k_cols,
            walk_gemv_at: q5k_gemv_sel_at, prepare_q5k_gemv_sel_at, enqueue_gemv_q5k_sel_at,
            walk_gate_up_at: kq_gate_up_act_q5k_at, prepare_kq_gate_up_act_q5k_at, enqueue_gate_up_q5k_at,
        }
        Q8_0 Q8_0 words 68 {
            walk_gemv: q8_0_gemv_sel, prepare_q8_0_gemv_sel, enqueue_gemv_q8_0_sel,
            walk_gate_up: kq_gate_up_act_q8_0, prepare_kq_gate_up_act_q8_0, enqueue_gate_up_q8_0,
                prefetch kq_gate_up_act_q8_0_prefetch, prepare_kq_gate_up_act_q8_0_prefetch,
        }
    }
}

impl QuantSelKernels {
    /// `y = w · act` for a dense Q5_K matrix over the `act.m()` columns `act`,
    /// token-major. Two to [`ONCE_COLS`] columns take the entry that reads and
    /// decodes each row once for all of them
    /// ([`QuantSelKernels::enqueue_gemv_q5k_mcol`]), and so does one column on a
    /// device where that is the faster form ([`crate::reads_once`]: it asks L2
    /// for each row ahead). Any other launch is the down over the matrix as one
    /// expert, a slot a column: `one` holds that expert's id, 0, for each
    /// column, and an id past it raises on `fault`. Either writes the same bits.
    /// Asynchronous, allocation-free, capturable.
    pub fn enqueue_gemv_q5k_dense(
        &self,
        stream: &CudaStream,
        (w, act, one): (&DeviceTensor<u32>, &Q8Act, &DeviceBuffer<u32>),
        fault: FaultSink,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let m = act.m();
        if m <= ONCE_COLS && (m > 1 || self.read_once) {
            return self.enqueue_gemv_q5k_mcol(stream, w, act, y);
        }
        let down = SelDown {
            w,
            act,
            sel: one,
            n_slots: act.m(),
            rows_per_expert: w.rows(),
        };
        self.enqueue_gemv_q5k_sel(stream, &down, fault, y)
    }

    /// `y = w · act` for a dense matrix of a type whose dense launch is the down
    /// `_sel` over one expert, over the `act.m()` columns `act`, token-major:
    /// [`QuantSelKernels::enqueue_gemv_q5k_dense`] for Q5_K; for the others the raw-block
    /// down of `ty` ([`QuantSelKernels::enqueue_gemv_sel`]) at one column, and past it the
    /// entry that reads each weight once for all of them ([`RawColsKernels::enqueue`]), the
    /// same bits a column; a type with neither is refused by name. `one` holds the expert's id, 0, for
    /// each column; a `_sel` launch raises an id past it on `fault`, and the entries that read each
    /// weight once read no id. Asynchronous, allocation-free,
    /// capturable.
    pub fn enqueue_gemv_one_expert(
        &self,
        stream: &CudaStream,
        ty: GgmlType,
        (w, act, one): (&DeviceTensor<u32>, &Q8Act, &DeviceBuffer<u32>),
        fault: FaultSink,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        if ty == GgmlType::Q5_K {
            return self.enqueue_gemv_q5k_dense(stream, (w, act, one), fault, y);
        }
        if act.m() > 1 && RawColsKernels::reads(ty) {
            return self.raw_cols.enqueue(stream, ty, (w, act), y);
        }
        let down = SelDown {
            w,
            act,
            sel: one,
            n_slots: act.m(),
            rows_per_expert: w.rows(),
        };
        self.enqueue_gemv_sel(stream, ty, &down, fault, y)
    }
}

// The arena entries' contracts spell the table's parts a slot as 3.
const _: () = assert!(ARENA_PARTS == 3);

#[cfg(test)]
mod prefetch_tests {
    use super::QuantSelKernels;
    use crate::kquant::Act;
    use crate::kquant::sel::GateUpAct;
    use crate::span_test::Lcg;
    use crate::{DeviceTensor, Gpu, Q8Act};
    use cuda_core::DeviceBuffer;

    /// Slots through experts of an odd row count, over the file layouts of Q4_K, Q5_K and Q8_0: the
    /// twins' rows are the plain entries' bit for bit.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it"]
    fn hw_gate_up_act_prefetch_is_the_plain_entry_bit_for_bit() {
        const EXPERTS: usize = 5;
        const SEL: [u32; 6] = [3, 0, 4, 1, 1, 2];
        let gpu = Gpu::new().expect("card");
        let stream = gpu.stream();
        let load = |rows| QuantSelKernels {
            row_prefetch: rows,
            ..QuantSelKernels::load(gpu.context(), gpu.fault_word()).expect("module")
        };
        let (plain, twin) = (load(false), load(true));
        let sel = DeviceBuffer::from_host(stream, &SEL).expect("ids");
        let mut rng = Lcg(0x5eed_0006);
        // Bytes a super-block of 256 values, and the bytes apart of its f16 scales.
        for (name, block, scales) in [
            ("q4_k", 144usize, &[0usize, 2][..]),
            ("q5_k", 176, &[0, 2]),
            ("q8_0", 272, &[0, 34, 68, 102, 136, 170, 204, 238]),
        ] {
            for (k, rows) in [(256usize, 24usize), (768, 40), (1536, 64)] {
                let mut stack = || {
                    let mut bytes: Vec<u8> = (0..EXPERTS * rows * k / 256 * block)
                        .map(|_| (rng.next_u32() >> 16) as u8)
                        .collect();
                    for b in bytes.chunks_exact_mut(block) {
                        for &at in scales {
                            // f16 values in [2^-10, 2^-9): finite rows.
                            let h = (5u16 << 10) | (rng.next_u32() >> 22) as u16;
                            b[at..at + 2].copy_from_slice(&h.to_le_bytes());
                        }
                    }
                    let words: Vec<u32> = bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| u32::from_le_bytes(*c))
                        .collect();
                    let cols = k / 256 * block / 4;
                    DeviceTensor::upload(stream, &words, EXPERTS * rows, cols).expect("stack")
                };
                let (wg, wu) = (stack(), stack());
                let x: Vec<f32> = (0..k).map(|_| rng.half_to_one_and_a_half() - 1.0).collect();
                let x = DeviceBuffer::from_host(stream, &x).expect("x");
                let mut act = Q8Act::with_k(stream, 1, k).expect("act");
                gpu.enqueue_quantize_q8_1(&x, &mut act).expect("quantize");
                let run = |kernels: &QuantSelKernels| {
                    let mut h = DeviceBuffer::from_host(stream, &vec![7.5f32; SEL.len() * rows])
                        .expect("h");
                    let a = GateUpAct {
                        wg: &wg,
                        wu: &wu,
                        act: &act,
                        sel: &sel,
                        n_slots: SEL.len(),
                        rows_per_expert: rows,
                        slots_per_col: SEL.len(),
                        rule: Act::SiluMul,
                    };
                    let sink = gpu.unlabelled_sink();
                    match name {
                        "q4_k" => kernels.enqueue_gate_up_q4k(stream, &a, sink, &mut h),
                        "q5_k" => kernels.enqueue_gate_up_q5k(stream, &a, sink, &mut h),
                        _ => kernels.enqueue_gate_up_q8_0(stream, &a, sink, &mut h),
                    }
                    .expect("launch");
                    stream.synchronize().expect("sync");
                    let h = h.to_host_vec(stream).expect("rows");
                    h.into_iter().map(f32::to_bits).collect::<Vec<u32>>()
                };
                let (a, b) = (run(&plain), run(&twin));
                let case = format!("{name} k={k} rows={rows}");
                assert!(
                    gpu.take_fault().expect("fault word").is_none(),
                    "{case}: a fault"
                );
                assert!(
                    a.iter().all(|&v| v != 7.5f32.to_bits()),
                    "{case}: a row untouched"
                );
                assert!(a == b, "{case}: the twin differs from the plain gate-up");
            }
        }
    }

    /// A dense Q5_K matrix against one to eight columns, on a device of either
    /// kind ([`QuantSelKernels::enqueue_gemv_q5k_dense`]): column `c`'s rows are
    /// the down's on that column alone bit for bit, over widths of whole and
    /// partial iterations and a row count that does not fill the last block.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it"]
    fn hw_a_dense_q5k_gemv_of_several_columns_is_each_column_alone() {
        const COLS: usize = 8;
        const ROWS: usize = 61;
        const SENT: f32 = 7.5;
        let gpu = Gpu::new().expect("card");
        let stream = gpu.stream();
        let one = DeviceBuffer::from_host(stream, &[0u32; COLS]).expect("ids");
        let load = |once| QuantSelKernels {
            read_once: once,
            ..QuantSelKernels::load(gpu.context(), gpu.fault_word()).expect("module")
        };
        let forms = [
            ("one column by the down", load(false)),
            ("read once", load(true)),
        ];
        let mut rng = Lcg(0x5eed_0050);
        for n_sb in [1usize, 4, 6, 12, 13] {
            let k = 256 * n_sb;
            let words: Vec<u32> = (0..ROWS * n_sb * 44)
                .map(|i| {
                    let v = rng.next_u32();
                    // Two f16 scales in [2^-10, 2^-9) lead a super-block: finite rows.
                    if i % 44 == 0 {
                        0x1400_1400 | (v & 0x03ff_03ff)
                    } else {
                        v
                    }
                })
                .collect();
            let w = DeviceTensor::upload(stream, &words, ROWS, 44 * n_sb).expect("matrix");
            let x: Vec<f32> = (0..COLS * k)
                .map(|_| rng.half_to_one_and_a_half() - 1.0)
                .collect();
            let run = |kernels: &QuantSelKernels, x: &[f32], m: usize| {
                let x = DeviceBuffer::from_host(stream, x).expect("x");
                let mut act = Q8Act::with_slots(stream, m, k).expect("act");
                gpu.enqueue_quantize_q8_1(&x, &mut act).expect("quantize");
                let host = vec![SENT; (m + 1) * ROWS];
                let mut y = DeviceBuffer::from_host(stream, &host).expect("y");
                let sink = gpu.unlabelled_sink();
                kernels
                    .enqueue_gemv_q5k_dense(stream, (&w, &act, &one), sink, &mut y)
                    .expect("launch");
                stream.synchronize().expect("sync");
                let y = y.to_host_vec(stream).expect("rows");
                assert!(
                    y[m * ROWS..].iter().all(|&v| v == SENT),
                    "n_sb={n_sb} m={m}: a value past the columns"
                );
                y[..m * ROWS]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<u32>>()
            };
            let alone: Vec<Vec<u32>> = (0..COLS)
                .map(|c| run(&forms[0].1, &x[c * k..(c + 1) * k], 1))
                .collect();
            assert!(
                alone[0] != alone[1],
                "n_sb={n_sb}: two columns of one value"
            );
            for (name, kernels) in &forms {
                for m in 1..=COLS {
                    let got = run(kernels, &x[..m * k], m);
                    for (c, want) in alone.iter().take(m).enumerate() {
                        assert!(
                            got[c * ROWS..(c + 1) * ROWS] == want[..],
                            "{name}, n_sb={n_sb} m={m}: column {c} is not its own launch"
                        );
                    }
                }
            }
        }
        assert!(gpu.take_fault().expect("fault word").is_none(), "a fault");
    }
}
