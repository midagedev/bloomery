//! A routed gate and up of one K-quant type with their SwiGLU and the down's quantizer, in one launch
//! over the route table: one block of `grouped.rs`'s walk over the gate's slab and the up's together.
//!
//! The block is sixteen warps where a GEMM's is eight, warps 0..8 on [`SLAB`] rows of the gate and
//! 8..16 on the same rows of the up, over one staging of the tile's activation columns; the walk sees
//! one slab of [`GEMM_BM`] rows. The cells meet in shared memory, where the rule
//! (`kquant::act::apply`) takes them, and as a slab is one 128-value block of a slot's column each
//! warp then rounds whole blocks into the down GEMM's activations. The gate's and the up's rows are
//! written nowhere.
//!
//! One block of sixteen warps is resident an SM, as many warps as two of the GEMM's blocks: the held
//! cells beside two blocks' stages would not fit an SM's shared window (101,376 bytes on cc 8.6), and
//! beside one block's they do, the activation stages being held once.
//!
//! Numeric contract: the walk is `gemm_block!`'s and the block's rounding is the plain quantizer's
//! ([`round_block`]), so a column holds the bytes `GemmKernels::enqueue_gemm` twice and then
//! `GemmKernels::enqueue_swiglu_act_quant` leave in the planes a GEMM reads (`q6`, `s8`, `d8`), and
//! the refused blocks and faults those raise. The `q3` and `q4` permutations, which only a gemv reads,
//! are not written.

use super::grouped::{
    B_COL_W, B_STAGE_W, GEMM_BM as SLAB, GEMM_NT, GemmLaunch, GemmStack, Q4K_SB_WORDS, S8_STAGE,
    WT_ROW_W,
};
use super::route::tile_parts;
use super::{GEMM_BN, GemmAct, GemmInput, GemmRoute, GemmWeight};
use crate::cores::{q6_slot, q8_quad};
use crate::fault::{FaultSink, FaultSite};
use crate::kquant::Act;
use crate::tensor::DeviceTensor;
use crate::{GpuError, launch_u32};
use cuda_core::{CudaContext, CudaStream, LaunchConfig1D};
use cuda_device::{
    DisjointSlice, DynamicSharedArray, SharedArray, kernel, launch_bounds, launch_contract, thread,
    warp,
};
use cuda_host::cuda_module;
use std::sync::Arc;

// The names the walk's macros take from where they expand (`grouped.rs`), at this block's shape.

/// Rows a block walks: the gate's slab, then the up's.
const GEMM_BM: usize = 2 * SLAB;
/// Threads a block: a warp every sixteen rows.
const GEMM_THREADS: usize = 2 * GEMM_BM;
/// [`GEMM_THREADS`] as the block width a launch takes.
const GEMM_THREADS_U32: u32 = GEMM_THREADS as u32;
/// Shared words of the block's range vote, one a warp.
const VOTE_WORDS: usize = GEMM_THREADS / 32;
/// u32 words one stage of the block's staged rows takes.
const WT_STAGE_W: usize = GEMM_BM * WT_ROW_W;

/// f32 words between two columns of the held cells: the slab's rows and four of pad, so the cells one
/// store phase writes land in distinct banks and a lane's four rows are one aligned 16-byte read.
const HELD_PITCH: usize = SLAB + 4;
/// Byte offset of the held cells in the block's dynamic shared memory, after the two stages of rows.
const HELD_AT: usize = 2 * WT_STAGE_W * 4;
/// Bytes of the block's dynamic shared memory.
const DYN_BYTES: usize = HELD_AT + GEMM_BN * HELD_PITCH * 4;
const DYN_BYTES_U32: u32 = DYN_BYTES as u32;

// The entry's attributes spell the block and its dynamic bytes as literals, and the rule's largest
// code.
const _: () = assert!(GEMM_THREADS_U32 == 512 && DYN_BYTES_U32 as usize == DYN_BYTES);
const _: () = assert!(DYN_BYTES == 74_752 && crate::kquant::act::ACT_MAX == 4);
// Every activation chunk and every row chunk of a step has one thread, as in `grouped.rs`.
const _: () = assert!((GEMM_BN * 8).is_multiple_of(GEMM_THREADS) && SLAB == 128);

/// Block `b` of column `col` rounded as `q8_1_quant_vals` rounds it — the scale the block's largest
/// magnitude over 127, the codes and their sums `q8_quad`'s, a block holding a value that is not
/// finite refused with a NaN scale and zero codes — into the planes a GEMM reads. Whether the block
/// was refused, on every lane.
///
/// # Safety
/// All 32 lanes of the warp call it with one `(col, b)`, no other warp with that pair; `v` holds values
/// `128 · b + 4 · lane .. + 4` of the column; the planes hold the column at `n_sb` super-blocks
/// (`GemmAct`), `b < 2 · n_sb`.
#[inline(always)]
pub(crate) unsafe fn round_block(
    v: [f32; 4],
    (col, b): (usize, usize),
    (n_sb, half_it): (usize, usize),
    q6: &mut DisjointSlice<u32>,
    s8: &mut DisjointSlice<i32>,
    d8: &mut DisjointSlice<f32>,
) -> bool {
    let lane = warp::lane_id() as usize;
    let refused = warp::ballot(!crate::fault::quad_finite(v)) != 0;
    let amax = warp::reduce_max_f32(v[0].abs().max(v[1].abs()).max(v[2].abs()).max(v[3].abs()));
    let d = if amax > 0.0 { amax / 127.0 } else { 1.0 };
    let (word, quad) = q8_quad(v, d);
    let (word, quad, d) = if refused {
        (0, 0, f32::NAN)
    } else {
        (word, quad, d)
    };
    let mut sum = quad;
    sum += warp::shuffle_xor(sum as u32, 1) as i32;
    sum += warp::shuffle_xor(sum as u32, 2) as i32;
    sum += warp::shuffle_xor(sum as u32, 4) as i32;
    // SAFETY: `q6_slot` maps the column's value words onto its 128 · half_it slots, the sums' group
    // 4b + lane / 8 is below 8 · n_sb and the scale's entry below 2 · n_sb (this fn's contract); one
    // lane writes each.
    unsafe {
        *q6.get_unchecked_mut(col * 128 * half_it + q6_slot((32 * b + lane) as u32) as usize) =
            word;
        if lane & 7 == 0 {
            *s8.get_unchecked_mut(col * 8 * n_sb + 4 * b + (lane >> 3)) = sum;
        }
        if lane == 0 {
            *d8.get_unchecked_mut(col * 2 * n_sb + b) = d;
        }
    }
    refused
}

/// The staged rows of a gate and up, the forms `gemm_block!` expects of a weight path. `w` is the
/// pair of stacks' first words; both are one shape, so a chunk is at one offset in either.
macro_rules! wst_q4k_pair {
    (@tile $wt:ident) => {
        // The first bytes of the block's dynamic shared memory, 16-byte aligned.
        DynamicSharedArray::<u32, 16>::get()
    };
    (@decl [$wt:ident] $ws:ident, $hdr:ident; $w:ident, $e:ident, $rows_n:ident, $rt:ident,
     $row0:ident, $g:ident, $tid:ident, $wid:ident, $n_sb:ident, $rows32:ident, $n_sb32:ident,
     $sb_units:expr) => {
        // The host refuses a stack of 2^32 bytes or more, so no offset wraps. `rows32` is the pair's.
        let $ws = {
            let row_bytes = 4 * $n_sb32 * ($sb_units as u32);
            let row = $e as u32 * ($rows32 / 2) + $rt as u32 * SLAB as u32;
            let tid = $tid as u32;
            let (ra, c) = (tid / 4, tid % 4);
            let rh = tid % GEMM_BM as u32;
            (
                (row + ra) * row_bytes + 16 + 16 * c,
                (row + rh % SLAB as u32) * row_bytes,
                ra as usize * WT_ROW_W + 4 + 4 * c as usize,
                rh as usize * WT_ROW_W,
                (16 * $wid + $g) * WT_ROW_W,
            )
        };
        let mut $hdr = [[0u32; 4]; 2];
    };
    (@stage [$wt:ident] $ws:ident; $w:ident, $sb:expr, $hh:expr, $st:expr, $tid:ident,
     $sb_units:expr) => {{
        let hh: usize = $hh;
        // SAFETY: each source is 16 bytes at a chunk's offset in its row at step 0, moved
        // `sb · sb_units + 16 · hh` words on: inside that row's super-block `sb` (the launch contract
        // holds the rows of both stacks), 16-byte aligned — every term is a multiple of sixteen bytes
        // over a stack the launcher checked 16-byte aligned. Each destination is that chunk's place
        // in stage `st`, 16-byte aligned: gate rows 0..SLAB, up rows after them.
        unsafe {
            let at = $sb * $sb_units + 16 * hh;
            let (gate, up) = ($w.0.add(at), $w.1.add(at));
            let dst = $wt.add($st * WT_STAGE_W);
            cp_async_cg_16(dst.add($ws.2), gate.byte_add($ws.0 as usize));
            cp_async_cg_16(dst.add($ws.2 + SLAB * WT_ROW_W), up.byte_add($ws.0 as usize));
            if hh == 0 && $tid < GEMM_BM {
                let head = if $tid < SLAB { gate } else { up };
                cp_async_cg_16(dst.add($ws.3), head.byte_add($ws.1 as usize));
            }
        }
    }};
    // Nothing is read at a step's head: the step's words arrived with its copy group.
    (@head [$wt:ident] $dec:ident, $w:ident, $ws:ident, $active:ident, $sb:ident, $hh:ident,
     $t:ident, $sb_units:expr) => {{
        let _ = $sb;
    }};
    (@after [$wt:ident] $ws:ident, $hdr:ident; $st:ident, $hh:ident, $t:ident, $raw:ident) => {{
        let () = $raw;
        // SAFETY: rows 16·wid + g and 16·wid + g + 8 of the pair's slab are this warp's, so both are
        // rows of stage `st`.
        let (p0, p1) = unsafe {
            let p0 = $wt.add($st * WT_STAGE_W).add($ws.4);
            (p0, p0.add(8 * WT_ROW_W))
        };
        if $hh == 0 {
            // SAFETY: a row's first four words are its super-block's header, staged at the
            // super-block's first half, 16-byte aligned, and published by the barrier after the
            // stage's wait.
            unsafe {
                $hdr = [(*(p0 as *const U32x4)).0, (*(p1 as *const U32x4)).0];
            }
        }
        (q4k_dec!(@load $hdr[0], p0, $t), q4k_dec!(@load $hdr[1], p1, $t))
    }};
}

/// What `gemm_block!`'s arms do for the sink `gate_up(held, (code, limit), (osb, ohalf, oq, os, od,
/// fault))` (the module doc).
///
/// - `@store`: a walk's cells, as `range_walks!` gives them: the up's into the held words, then the
///   gate's through the rule over them. Every thread of the block enters: it holds the barrier
///   between the two, and nothing else writes the held words.
/// - `@round`: every live column's block of the slab, a warp a column. Every thread of the block
///   enters: it holds the block's barrier.
/// - `@refused`: a refused slot's block of the slab `r / GEMM_BM`, as the quantizer refuses a block
///   whose inputs are NaN; the thread of row `r % GEMM_BM` enters, and a slab's first 32 rows are one
///   warp's.
macro_rules! gate_up {
    (@cells $mode:ident, $nx:expr, ($nt_live:ident, $t:ident, $row0:ident, $g:ident, $len:ident,
        $rt:ident), |$j:ident, $at:ident| $body:block) => {{
        let slab = ($row0 + $g - $rt * GEMM_BM) % SLAB;
        gemm_nts!($mode, $nx, false, $nt_live, |nt, j0| {
            for i in 0..4usize {
                ::cuda_device::thread::__unroll_config::<0>();
                let n = 8 * nt + 2 * $t + (i & 1);
                if n < $len {
                    let $j = j0 + i;
                    let $at = n * HELD_PITCH + slab + 8 * (i / 2);
                    $body
                }
            }
        });
    }};
    (@store $mode:ident, $nx:expr, $acc:ident, $held:ident, ($code:ident, $limit:ident),
        $cx:tt) => {{
        // Warp-uniform: the up's warps are the block's second half.
        let up = thread::threadIdx_x() as usize >= GEMM_THREADS / 2;
        if up {
            gate_up!(@cells $mode, $nx, $cx, |j, at| {
                // SAFETY: column n < GEMM_BN and a slab row below SLAB: inside the held words, one
                // lane of one up warp a cell.
                unsafe { *$held.add(at) = $acc[j] };
            });
        }
        thread::sync_threads();
        if !up {
            gate_up!(@cells $mode, $nx, $cx, |j, at| {
                // SAFETY: as above, one lane of one gate warp a cell, published by the barrier.
                unsafe {
                    let (g, u) = ($acc[j], *$held.add(at));
                    *$held.add(at) = if g.is_finite() & u.is_finite() {
                        crate::kquant::act::apply($code, $limit, g, u)
                    } else {
                        f32::NAN
                    };
                }
            });
        }
    }};
    (@round $held:ident, ($osb:ident, $ohalf:ident, $oq:ident, $os:ident, $od:ident, $fault:ident),
        ($len:ident, $slot_sh:ident, $rt:ident, $wid:ident)) => {{
        thread::sync_threads();
        let lane = warp::lane_id() as usize;
        let mut n = $wid;
        while n < $len {
            // SAFETY: n < GEMM_BN bounds both reads: the slot, and the held column's 128 rows, four a
            // lane, 16-byte aligned (the array is, and HELD_PITCH and 4 · lane are multiples of
            // four), published by the barrier above.
            let (slot, w) = unsafe {
                (
                    *$slot_sh.add(n) as usize,
                    (*$held.add(n * HELD_PITCH + 4 * lane).cast::<U32x4>()).0,
                )
            };
            let v = [
                f32::from_bits(w[0]),
                f32::from_bits(w[1]),
                f32::from_bits(w[2]),
                f32::from_bits(w[3]),
            ];
            // SAFETY: the warp enters with one (slot, rt); a slot is in one tile, and the tile's slab
            // rt this block's; the planes hold every slot's column and rt < 2 · osb (launch
            // contract).
            let refused = unsafe {
                round_block(
                    v,
                    (slot, $rt),
                    ($osb as usize, $ohalf as usize),
                    &mut $oq,
                    &mut $os,
                    &mut $od,
                )
            };
            if refused && lane == 0 {
                $fault.raise(FaultSite::QuantColumn);
            }
            n += GEMM_THREADS / 32;
        }
    }};
    (@refused ($osb:ident, $ohalf:ident, $oq:ident, $os:ident, $od:ident, $fault:ident), $slot:expr,
        $r:expr) => {{
        let (slot, r): (usize, usize) = ($slot, $r);
        if r % GEMM_BM < 32 {
            // SAFETY: one whole warp handles this (slot, slab), and no tile lists a refused slot; the
            // planes hold its column (launch contract).
            let refused = unsafe {
                round_block(
                    [f32::NAN; 4],
                    (slot, r / GEMM_BM),
                    ($osb as usize, $ohalf as usize),
                    &mut $oq,
                    &mut $os,
                    &mut $od,
                )
            };
            if refused && r % 32 == 0 {
                $fault.raise(FaultSite::QuantColumn);
            }
        }
    }};
}

#[cuda_module]
mod gate_up_kernels {
    use super::*;
    use crate::cores::q4k_scale_min;
    use crate::flash::half_bits_to_f32;
    use cuda_device::async_copy::{
        cp_async_ca_4, cp_async_cg_16, cp_async_commit_group, cp_async_wait_group,
    };
    use cuda_device::vector::{F32x2, U32x4};
    use cuda_device::wmma::mma_m16n8k32_s32_s8;

    /// The module doc's launch for a Q4_K gate `wg` and up `wu` of `n_experts` experts, rows of
    /// `36 · n_sb` words, into a scratch of K = `rows` = `256 · osb`.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(512, 1)]
    #[launch_contract(
        domain = 1,
        block = (512, 1, 1),
        dynamic_shared = 74752,
        requires = (
            wg.len() >= n_experts * rows * 36 * n_sb,
            wu.len() >= n_experts * rows * 36 * n_sb,
            q6.len() >= act_cols * 128 * half_it,
            s8.len() >= act_cols * 8 * n_sb,
            d8.len() >= act_cols * 2 * n_sb,
            cols.len() >= n_slots,
            tiles.len() >= 2 * max_tiles,
            n_tiles.len() >= 2,
            code <= 4,
            osb >= 1,
            rows == 256 * osb,
            2 * ohalf >= osb,
            oq.len() >= n_slots * 128 * ohalf,
            os.len() >= n_slots * 8 * osb,
            od.len() >= n_slots * 2 * osb
        )
    )]
    pub fn gemm_q4k_gate_up(
        wg: &[u32],
        wu: &[u32],
        q6: &[u32],
        s8: &[i32],
        d8: &[f32],
        cols: &[u32],
        tiles: &[u32],
        n_tiles: &[u32],
        n_experts: u32,
        rows: u32,
        n_sb: u32,
        half_it: u32,
        act_cols: u32,
        n_slots: u32,
        max_tiles: u32,
        slot_div: u32,
        row_tiles: u32,
        code: u32,
        limit: f32,
        osb: u32,
        ohalf: u32,
        mut oq: DisjointSlice<u32>,
        mut os: DisjointSlice<i32>,
        mut od: DisjointSlice<f32>,
        fault: FaultSink,
    ) {
        // The walk's rows are the pair's, its stack both stacks' first words.
        let (pair_rows, w) = (2 * rows, (wg.as_ptr(), wu.as_ptr()));
        let held = DynamicSharedArray::<f32, 16>::offset(HELD_AT);
        gemm_block!(
            dec: q4k_dec,
            wst: wst_q4k_pair(wt),
            walk: split,
            sb_units: Q4K_SB_WORDS,
            params: (w, q6, s8, d8, cols, tiles, n_tiles, n_experts, pair_rows, n_sb, half_it,
                act_cols, n_slots, max_tiles, slot_div, row_tiles,
                [gate_up(held, (code, limit), (osb, ohalf, oq, os, od, fault))]),
        );
    }
}

/// [`GateUpKernels::enqueue`]'s arguments: the stacks of `route.n_experts() · rows_per_expert` rows of
/// K = `act.k()`, the unit's columns, the table its last fill left, and the rule.
pub struct GateUpArgs<'a> {
    pub ty: GemmWeight,
    pub gate: &'a DeviceTensor<u32>,
    pub up: &'a DeviceTensor<u32>,
    pub rows_per_expert: usize,
    pub act: &'a GemmAct,
    pub route: &'a GemmRoute,
    pub input: GemmInput,
    pub rule: Act,
}

/// The fused launch, loaded into a context.
pub struct GateUpKernels {
    module: gate_up_kernels::LoadedModule,
}

impl GateUpKernels {
    /// Load this file's device bundle into `ctx`. Load-time only.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<GateUpKernels, GpuError> {
        // SAFETY: this crate owns the embedded device bundle produced for the module above; the
        // launcher checks its launch contract.
        let module = unsafe { crate::shared_module!(gate_up_kernels, ctx)? };
        Ok(GateUpKernels { module })
    }

    /// Whether a gate and up of type `ty` whose experts have `rows` rows run in the one launch: a type
    /// with an entry and whole super-blocks of the down's activations.
    #[must_use]
    pub fn fuses(ty: GemmWeight, rows: usize) -> bool {
        ty == GemmWeight::Q4K && rows > 0 && rows.is_multiple_of(2 * SLAB)
    }

    /// Enqueue `out = q8_1(rule(gate · x, up · x))` over the route's slots, in the planes a GEMM reads
    /// (the module doc). A slot in no tile that is not refused, a host's under a remapped route, keeps
    /// its column. Refused by name: what `GemmKernels::enqueue_gemm` refuses of either stack, a type or
    /// rows [`GateUpKernels::fuses`] does not take, a rule [`Act::code`] refuses, an `out` of another K
    /// or of fewer columns than the slots. Asynchronous, allocation-free, capturable.
    pub fn enqueue(
        &self,
        stream: &CudaStream,
        a: &GateUpArgs<'_>,
        out: &mut GemmAct,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "GateUpKernels::enqueue";
        let rows = a.rows_per_expert;
        let stack = |w| GemmStack {
            ty: a.ty,
            w,
            rows_per_expert: rows,
            act: a.act,
            route: a.route,
            input: a.input,
        };
        let l = GemmLaunch::check_stack(WHAT, &stack(a.gate))?;
        GemmLaunch::check_stack(WHAT, &stack(a.up))?;
        let slots = l.n_slots as usize;
        if !Self::fuses(a.ty, rows) || out.k() != rows || out.cols() < slots {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{:?} experts of {rows} rows into {} columns of {} values: a Q4_K gate and up of \
                     whole {}-row super-blocks, a column a slot ({slots}) of as many values",
                    a.ty,
                    out.cols(),
                    out.k(),
                    2 * SLAB
                ),
            ));
        }
        let (code, limit) = a.rule.code(WHAT)?;
        let osb = out.n_sb();
        let p = out.planes_mut();
        let prep = self.module.prepare_gemm_q4k_gate_up(LaunchConfig1D::new(
            l.grid,
            GEMM_THREADS_U32,
            DYN_BYTES_U32,
        ))?;
        self.module.gemm_q4k_gate_up(
            stream,
            &prep,
            a.gate.buf(),
            a.up.buf(),
            a.act.q6(),
            a.act.s8(),
            a.act.d8(),
            &a.route.cols,
            &a.route.tiles,
            &a.route.n_tiles,
            l.n_experts,
            l.rows,
            l.n_sb,
            l.half_it,
            l.act_cols,
            l.n_slots,
            l.max_tiles,
            l.slot_div,
            l.row_tiles,
            code,
            limit,
            launch_u32(WHAT, "super-blocks", osb)?,
            launch_u32(WHAT, "iterations", osb.div_ceil(2))?,
            p.q6,
            p.s8,
            p.d8,
            fault,
        )?;
        Ok(())
    }
}
