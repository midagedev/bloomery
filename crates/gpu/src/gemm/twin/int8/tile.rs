//! The product over int8 planes: tiles of 128 rows by 128 columns on 256 threads, 64 codes of every line a stage, three
//! stages in shared memory, two ahead, as [`crate::gemm::f32tile`]'s MMA tile.

use super::{BIAS, BIAS_BITS, RUN, SIDE, col_scale_at, row_scale_at, scales};
use crate::gemm::ProductOut;
use crate::gemm::f32tile::ProductCell;
use crate::gemm::gemm32::raster32;
use crate::gemm::twin::entries::THREADS;
use crate::{GpuError, launch_u32};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::async_copy::{cp_async_cg_16, cp_async_commit_group, cp_async_wait_group};
use cuda_device::float::{fma_rn_f32, mul_rn_f32};
use cuda_device::shared::cvta_generic_to_shared_u32;
use cuda_device::vector::F32x4;
use cuda_device::wmma::{ldmatrix_x4_shared_u32, mma_m16n8k32_s32_s8};
use cuda_device::{
    DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, thread, warp,
};
use cuda_host::cuda_module;
use std::sync::Arc;

/// Words of a line's 64 codes, a stage.
const LINE: usize = 16;
/// Lines a pass of the block stages: a thread holds one of a line's four 16-byte pieces.
const PASS: usize = SIDE / 2;
const _: () = assert!(THREADS == 4 * PASS);
/// Words of a stage's row lines, before its column lines.
const COLS_AT: usize = SIDE * LINE;
const STAGE: usize = 2 * SIDE * LINE;
const STAGES: usize = 3;
/// Stages of a run of values under one scale.
const RUN_STAGES: usize = RUN / (4 * LINE);
/// Tiles a group of the raster runs along a row of the output before the next ones.
const GROUP: usize = 8;

/// The word of piece `slot` of staged line `line`, permuted by the line's pair so that the eight lines one `ldmatrix`
/// phase reads at one slot cover all 32 banks.
#[inline(always)]
fn piece_at(line: usize, slot: usize) -> usize {
    line * LINE + 4 * (slot ^ ((line >> 1) & 3))
}

struct Operands<'a> {
    q: &'a [u32],
    s: &'a [f32],
    xq: &'a [u32],
    d: &'a [u32],
    rows: usize,
    k: usize,
    n: usize,
    /// Parts of the lines' runs, a product each ([`body`]).
    parts: usize,
}

/// Eight scales of a plane from `p`.
///
/// # Safety
/// `p` is 16-byte aligned and eight live f32s, or their bits, follow it.
#[inline(always)]
unsafe fn eight(p: *const f32) -> [f32; 8] {
    // SAFETY: this fn's contract.
    let (a, b) = unsafe { ((*p.cast::<F32x4>()).0, (*p.add(4).cast::<F32x4>()).0) };
    [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]
}

/// The tile, a warp 64 rows by 32 columns in four row by four column fragments. The products of a run chain from
/// [`BIAS_BITS`], so the i32 sum read as an f32 is `BIAS + sum`; a fused multiply-add by the row's scale takes the
/// constant off, exact before its one rounding, and a second applies the column's scale and adds.
///
/// `PARTS`: the grid runs the tiles `parts` times, pass `p` over the `p`-th of `parts` equal spans of the lines' runs into
/// the `p`-th `n · rows` cells of `y`, so few rows of many values fill a card with short blocks.
///
/// # Safety
/// The entry's launch contract; the scale planes hold [`scales`] of the rows and of the columns; `sh` holds
/// `STAGES · STAGE` aligned words; with `PARTS`, `y` holds every part's cells and `parts` divides the lines' runs.
#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
unsafe fn body<C: ProductCell, const PARTS: bool>(
    o: Operands<'_>,
    y: &mut DisjointSlice<C>,
    sh: *mut u32,
) {
    let (row_tiles, col_tiles) = (o.rows.div_ceil(SIDE), o.n.div_ceil(SIDE));
    let block = thread::blockIdx_x() as usize;
    let (part, block) = if PARTS {
        let tiles = row_tiles * col_tiles;
        (block / tiles, block % tiles)
    } else {
        (0, block)
    };
    if PARTS && part >= o.parts {
        return; // block-uniform, before the first barrier
    }
    let Some((col_tile, row_tile)) = raster32(block, row_tiles, col_tiles, GROUP) else {
        return;
    };
    let (row0, col0) = (row_tile * SIDE, col_tile * SIDE);
    let tid = thread::threadIdx_x() as usize;
    let lane = warp::lane_id() as usize;
    let (g, t) = (lane / 4, lane % 4);
    let (wr, wc) = (tid / 128 * 64, tid / 32 % 4 * 32);
    let line_words = o.k / 4;
    let blocks = o.k / RUN;
    // The part's runs, and its first.
    let runs = if PARTS { blocks / o.parts } else { blocks };
    let run0 = part * runs;
    let stages = if PARTS {
        runs * RUN_STAGES
    } else {
        line_words / LINE
    };
    // SAFETY: `sh` is this block's shared allocation.
    let shared = unsafe { cvta_generic_to_shared_u32(sh.cast_const().cast::<u8>()) };

    // This thread's piece `slot` of lines `line` and `line + PASS` of both operands; a line past the last is staged as
    // the last.
    let (line, slot) = (tid / 4, tid % 4);
    let to = piece_at(line, slot);
    let (mut w_at, mut x_at) = ([0usize; 2], [0usize; 2]);
    for i in 0..2 {
        thread::__unroll_config::<0>();
        let from = run0 * (RUN / 4) + 4 * slot;
        w_at[i] = (row0 + line + i * PASS).min(o.rows - 1) * line_words + from;
        x_at[i] = (col0 + line + i * PASS).min(o.n - 1) * line_words + from;
    }
    // Stage `s` into its buffer: this thread's copies and their group.
    macro_rules! stage_in {
        ($s:expr) => {{
            let s = $s;
            let buf = sh.wrapping_add(s % STAGES * STAGE + to);
            for i in 0..2 {
                thread::__unroll_config::<0>();
                // SAFETY: stage `s` lies inside K and the lines inside the operands; each destination is this thread's
                // own aligned 16 bytes of a buffer no warp reads before the next barrier.
                unsafe {
                    cp_async_cg_16(
                        buf.wrapping_add(i * PASS * LINE),
                        o.q.as_ptr().add(w_at[i] + s * LINE),
                    );
                    cp_async_cg_16(
                        buf.wrapping_add(COLS_AT + i * PASS * LINE),
                        o.xq.as_ptr().add(x_at[i] + s * LINE),
                    );
                }
            }
            // SAFETY: closes this thread's copies of the stage.
            unsafe { cp_async_commit_group() };
        }};
    }
    stage_in!(0);
    stage_in!(1);

    // [row fragment][column fragment]: the running products, and the closed runs' sums.
    let mut sum = [[[BIAS_BITS; 4]; 4]; 4];
    let mut acc = [[[0.0f32; 4]; 4]; 4];
    let (mut r, mut x) = ([0.0f32; 8], [0.0f32; 8]);
    let a_lane = piece_at(lane % 16, lane / 16);
    let b_lane = piece_at(lane % 8 + 8 * (lane / 16), lane / 8 % 2);
    for s in 0..stages {
        // SAFETY: two groups precede this wait; the oldest is stage `s`.
        unsafe { cp_async_wait_group(1) };
        thread::sync_threads();
        if s + 2 < stages {
            stage_in!(s + 2);
        } else {
            // SAFETY: an empty group, so that the next wait's oldest of two is the last stage.
            unsafe { cp_async_commit_group() };
        }
        // A run's scales are read at its first stage and used behind its last, so no product waits for them.
        if s % RUN_STAGES == 0 {
            let b = run0 + s / RUN_STAGES;
            // SAFETY: rows `row0 + wr ..` and columns `col0 + wc ..` of whole tiles, which the planes hold; the index of
            // the first of a lane's eight is a multiple of eight, from an aligned base, which the launcher checks.
            unsafe {
                r = eight(o.s.as_ptr().add(row_scale_at(row0 + wr + g, b, blocks)));
                let d = o.d.as_ptr().cast::<f32>();
                x = eight(d.add(col_scale_at(col0 + wc + 2 * t, b, blocks)));
            }
        }
        let stage = shared + (4 * (s % STAGES) * STAGE) as u32;
        for step in 0..2 {
            thread::__unroll_config::<0>();
            let half = 8 * step;
            let mut b = [[0u32; 4]; 2];
            for j in 0..2 {
                thread::__unroll_config::<0>();
                let at = COLS_AT + (wc + 16 * j) * LINE + (b_lane ^ half);
                // SAFETY: the warp is converged; each lane's 16-byte row lies in this published stage.
                b[j] = unsafe { ldmatrix_x4_shared_u32(stage + (4 * at) as u32) };
            }
            for m in 0..4 {
                thread::__unroll_config::<0>();
                let at = (wr + 16 * m) * LINE + (a_lane ^ half);
                // SAFETY: as the columns', in the stage's row lines.
                let a = unsafe { ldmatrix_x4_shared_u32(stage + (4 * at) as u32) };
                for j in 0..4 {
                    thread::__unroll_config::<0>();
                    let b = [b[j / 2][2 * (j % 2)], b[j / 2][2 * (j % 2) + 1]];
                    // SAFETY: the whole warp is converged, both operands in the instruction's fragment layout.
                    sum[m][j] = unsafe { mma_m16n8k32_s32_s8(sum[m][j], a, b) };
                }
            }
        }
        if s % RUN_STAGES == RUN_STAGES - 1 {
            let mut off = [0.0f32; 8];
            for i in 0..8 {
                thread::__unroll_config::<0>();
                off[i] = mul_rn_f32(-BIAS, r[i]);
            }
            for m in 0..4 {
                thread::__unroll_config::<0>();
                for j in 0..4 {
                    thread::__unroll_config::<0>();
                    for i in 0..4 {
                        thread::__unroll_config::<0>();
                        let h = 2 * m + i / 2;
                        let v = f32::from_bits(sum[m][j][i] as u32);
                        let v = fma_rn_f32(v, r[h], off[h]);
                        acc[m][j][i] = fma_rn_f32(v, x[2 * j + i % 2], acc[m][j][i]);
                        sum[m][j][i] = BIAS_BITS;
                    }
                }
            }
        }
    }
    for m in 0..4 {
        thread::__unroll_config::<0>();
        for j in 0..4 {
            thread::__unroll_config::<0>();
            for i in 0..4 {
                thread::__unroll_config::<0>();
                let row = row0 + wr + 16 * m + g + 8 * (i / 2);
                let col = col0 + wc + 8 * j + 2 * t + i % 2;
                if row < o.rows && col < o.n {
                    let at = part * (o.n * o.rows) + col * o.rows + row;
                    // SAFETY: a live cell of this part, inside `y`, and this lane alone holds it.
                    unsafe { *y.get_unchecked_mut(at) = C::of(acc[m][j][i]) };
                }
            }
        }
    }
}

macro_rules! tile_entries {
    ($($entry:ident: $C:ty;)*) => {
        #[allow(
            dead_code,
            reason = "#[cuda_module] derives an `_unchecked` launcher per entry that no caller uses"
        )]
        #[cuda_module]
        mod int8_tile_kernels {
            use super::*;

            $(
                /// The product over int8 planes ([`body`]). A lane keeps 64 i32 sums and an f32 beside each, so an SM's
                /// registers hold one block.
                #[kernel]
                #[launch_bounds(256, 1)]
                #[launch_contract(
                    domain = 1,
                    block = (256, 1, 1),
                    requires = (
                        rows >= 1,
                        n >= 1,
                        k >= 256,
                        4 * q.len() >= rows * k,
                        4 * xq.len() >= n * k,
                        y.len() >= n * rows
                    )
                )]
                #[allow(
                    clippy::too_many_arguments,
                    reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
                )]
                pub fn $entry(
                    q: &[u32],
                    s: &[f32],
                    xq: &[u32],
                    d: &[u32],
                    rows: u32,
                    k: u32,
                    n: u32,
                    mut y: DisjointSlice<$C>,
                ) {
                    #[allow(
                        static_mut_refs,
                        reason = "shared-memory static accessed through its raw pointer"
                    )]
                    static mut SH: SharedArray<u32, 12288, 16> = SharedArray::UNINIT;
                    const { assert!(STAGES * STAGE == 12288) };
                    let sh = (&raw mut SH).cast::<u32>();
                    let o = Operands {
                        q,
                        s,
                        xq,
                        d,
                        rows: rows as usize,
                        k: k as usize,
                        n: n as usize,
                        parts: 1,
                    };
                    // SAFETY: the launch contract, and the scale planes' lengths, which the launcher checks; `SH` is the
                    // block's.
                    unsafe { body::<$C, false>(o, &mut y, sh) }
                }
            )*

            /// The product in `parts` parts of the lines' runs ([`body`]), each part's cells behind the last's.
            #[kernel]
            #[launch_bounds(256, 1)]
            #[launch_contract(
                domain = 1,
                block = (256, 1, 1),
                requires = (
                    rows >= 1,
                    n >= 1,
                    k >= 256,
                    parts >= 1,
                    4 * q.len() >= rows * k,
                    4 * xq.len() >= n * k,
                    y.len() >= parts * n * rows
                )
            )]
            #[allow(
                clippy::too_many_arguments,
                reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
            )]
            pub fn int8_twin_gemm_parts(
                q: &[u32],
                s: &[f32],
                xq: &[u32],
                d: &[u32],
                rows: u32,
                k: u32,
                n: u32,
                parts: u32,
                mut y: DisjointSlice<f32>,
            ) {
                #[allow(
                    static_mut_refs,
                    reason = "shared-memory static accessed through its raw pointer"
                )]
                static mut SH: SharedArray<u32, 12288, 16> = SharedArray::UNINIT;
                let sh = (&raw mut SH).cast::<u32>();
                let o = Operands {
                    q,
                    s,
                    xq,
                    d,
                    rows: rows as usize,
                    k: k as usize,
                    n: n as usize,
                    parts: parts as usize,
                };
                // SAFETY: the launch contract, and the scale planes' lengths and the parts, which the launcher checks;
                // `SH` is the block's.
                unsafe { body::<f32, true>(o, &mut y, sh) }
            }
        }
    };
}

tile_entries! {
    int8_twin_gemm: f32;
    int8_twin_gemm_bf16: u16;
}

pub(super) struct Kernels {
    module: int8_tile_kernels::LoadedModule,
}

impl Kernels {
    /// Load this file's device bundle into `ctx`. Load-time only.
    pub(super) fn load(ctx: &Arc<CudaContext>) -> Result<Kernels, GpuError> {
        // SAFETY: this crate owns the embedded device bundle produced for the module above; the launchers check its
        // launch contracts.
        let module = unsafe { crate::shared_module!(int8_tile_kernels, ctx)? };
        Ok(Kernels { module })
    }

    /// The grid of one pass over the product's tiles, its planes checked.
    fn tiles(
        what: &'static str,
        (q, s): (&DeviceBuffer<u32>, &DeviceBuffer<f32>),
        (xq, d): (&DeviceBuffer<u32>, &DeviceBuffer<u32>),
        (rows, k, n): (usize, usize, usize),
    ) -> Result<usize, GpuError> {
        let at = [
            q.cu_deviceptr(),
            s.cu_deviceptr(),
            xq.cu_deviceptr(),
            d.cu_deviceptr(),
        ];
        if !at.iter().all(|a| a.is_multiple_of(16))
            || s.len() < scales(rows, k)
            || d.len() < scales(n, k)
        {
            return Err(GpuError::shape(
                what,
                format!(
                    "{} row scales and {} column scales for {rows} rows and {n} columns of {k}, at 16-byte addresses",
                    s.len(),
                    d.len()
                ),
            ));
        }
        Ok(rows.div_ceil(SIDE) * n.div_ceil(SIDE))
    }

    /// The product of a matrix's planes (`q`, `s`) and the first `n` columns of (`xq`, `d`).
    pub(super) fn enqueue(
        &self,
        stream: &CudaStream,
        (q, s): (&DeviceBuffer<u32>, &DeviceBuffer<f32>),
        (xq, d): (&DeviceBuffer<u32>, &DeviceBuffer<u32>),
        (rows, k, n): (usize, usize, usize),
        y: ProductOut<'_>,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "Int8Twin::gemm";
        let tiles = Kernels::tiles(WHAT, (q, s), (xq, d), (rows, k, n))?;
        let grid = launch_u32(WHAT, "grid", tiles)?;
        let cfg = LaunchConfig1D::new(grid, THREADS as u32, 0);
        let (rows, k, n) = (
            launch_u32(WHAT, "rows", rows)?,
            launch_u32(WHAT, "k", k)?,
            launch_u32(WHAT, "n", n)?,
        );
        match y {
            ProductOut::F32(y) => {
                let prep = self.module.prepare_int8_twin_gemm(cfg)?;
                self.module
                    .int8_twin_gemm(stream, &prep, q, s, xq, d, rows, k, n, y)?;
            }
            ProductOut::Bf16(y) => {
                let prep = self.module.prepare_int8_twin_gemm_bf16(cfg)?;
                self.module
                    .int8_twin_gemm_bf16(stream, &prep, q, s, xq, d, rows, k, n, y)?;
            }
        }
        Ok(())
    }

    /// [`Kernels::enqueue`] in `parts` products, each over its part of the lines' runs into its `n · rows` cells of `y`.
    pub(super) fn enqueue_parts(
        &self,
        stream: &CudaStream,
        (q, s): (&DeviceBuffer<u32>, &DeviceBuffer<f32>),
        (xq, d): (&DeviceBuffer<u32>, &DeviceBuffer<u32>),
        (rows, k, n): (usize, usize, usize),
        parts: usize,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "Int8Twin::gemm_parts";
        let tiles = Kernels::tiles(WHAT, (q, s), (xq, d), (rows, k, n))?;
        if parts == 0 || !(k / RUN).is_multiple_of(parts) || y.len() < parts * n * rows {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{parts} parts of lines of {} runs, {} cells for {rows} rows and {n} columns of each",
                    k / RUN,
                    y.len()
                ),
            ));
        }
        let grid = launch_u32(WHAT, "grid", parts * tiles)?;
        let prep = self
            .module
            .prepare_int8_twin_gemm_parts(LaunchConfig1D::new(grid, THREADS as u32, 0))?;
        let (rows, k, n, parts) = (
            launch_u32(WHAT, "rows", rows)?,
            launch_u32(WHAT, "k", k)?,
            launch_u32(WHAT, "n", n)?,
            launch_u32(WHAT, "parts", parts)?,
        );
        self.module
            .int8_twin_gemm_parts(stream, &prep, q, s, xq, d, rows, k, n, parts, y)?;
        Ok(())
    }
}
