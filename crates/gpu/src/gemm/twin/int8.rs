//! The int8 twin of a dense matrix: the file's own codes written once as plain int8 rows with each block's scale as an
//! f32, and the product over them on the int8 tensor cores. A bench's door (`gate_gemm --bench-arm int8`): no model
//! reads through it.
//!
//! Nothing of the weight is rounded: a value is `scale · code` with the code of the file and the scale the file's two
//! factors multiplied, which an f32 holds exactly. It takes the types whose value has no minimum and whose scale covers
//! 32 values (IQ4_XS, IQ3_S) or 16 (Q6_K), and refuses every other by name.
//!
//! Planes of a `rows × k` matrix, `kb = k / 32`, `H` scales a step of 32 values:
//! - the codes, `k / 4` words a row, in value order;
//! - the scales, indexed `[row / 16][step][row % 8][h][row / 8 % 2]`, so a lane reads the scales of both rows its MMA
//!   fragment holds in one load.
//!
//! The columns are a [`GemmAct32`]'s codes and its scales re-laid as `[col / 8][step][col % 8 / 2][col % 2]`
//! ([`Int8Twin::columns`], on the host: the bench does not time it).
//!
//! The tile is 128 rows by 128 columns on 256 threads: 64 codes of every line a stage, three stages in shared memory,
//! two ahead, as [`crate::gemm::f32tile`]'s MMA tile. An MMA starts from `0x4b400000`, so its i32 result read as an f32
//! is `12582912 + sum`, and one fused multiply-add by the row's scale takes the constant off: exact before its one
//! rounding while the scale has 22 significant bits or fewer. A second one applies the column's scale and adds.

use crate::gemm::GemmAct32;
use crate::tensor::DeviceTensor;
use crate::{Gpu, GpuError};
use cuda_core::{CudaStream, DeviceBuffer};
use gguf::GgmlType;

/// Rows and columns of a tile.
const SIDE: usize = 128;
/// Values a step multiplies, and an activation scale covers.
const STEP: usize = 32;

struct Slot {
    q: DeviceBuffer<u32>,
    s: DeviceBuffer<f32>,
    /// The type the slot holds, absent before its first write.
    ty: Option<GgmlType>,
}

/// Slots of one matrix shape's int8 planes, and the room of the columns' scales.
pub struct Int8Twin {
    #[cfg(bloomery_nvfp4_mma)]
    kernels: entries::Kernels,
    slots: Vec<Slot>,
    d: DeviceBuffer<f32>,
    rows: usize,
    k: usize,
    cols: usize,
}

/// Scales a step of 32 values has in type `ty`; `None` for a type this twin does not take.
fn scales(ty: GgmlType) -> Option<usize> {
    match ty {
        GgmlType::IQ4_XS | GgmlType::IQ3_S => Some(1),
        GgmlType::Q6_K => Some(2),
        _ => None,
    }
}

impl Int8Twin {
    /// `slots` places for a `rows × k` matrix and room for `cols` columns. Load-time only. Refused by name: a build
    /// without the native tensor-core products, and a shape that is no whole number of tiles.
    pub fn new(
        gpu: &Gpu,
        slots: usize,
        (rows, k): (usize, usize),
        cols: usize,
    ) -> Result<Int8Twin, GpuError> {
        const WHAT: &str = "Int8Twin::new";
        if rows == 0 || cols == 0 || k == 0 {
            return Err(GpuError::shape(WHAT, format!("{rows} x {k} x {cols}")));
        }
        if !rows.is_multiple_of(SIDE) || !cols.is_multiple_of(SIDE) || !k.is_multiple_of(256) {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{rows} x {k} under {cols} columns: whole tiles of {SIDE} and whole super-blocks wanted"
                ),
            ));
        }
        #[cfg(not(bloomery_nvfp4_mma))]
        {
            let _ = (gpu, slots);
            Err(GpuError::state(
                WHAT,
                "a build with the native tensor-core products",
            ))
        }
        #[cfg(bloomery_nvfp4_mma)]
        {
            let stream = gpu.stream();
            let slots = (0..slots)
                .map(|_| {
                    Ok(Slot {
                        q: DeviceBuffer::zeroed(stream, rows * k / 4)?,
                        s: DeviceBuffer::zeroed(stream, rows * k / 16)?,
                        ty: None,
                    })
                })
                .collect::<Result<_, GpuError>>()?;
            Ok(Int8Twin {
                kernels: entries::Kernels::load(gpu.context())?,
                slots,
                d: DeviceBuffer::zeroed(stream, cols * k / STEP)?,
                rows,
                k,
                cols,
            })
        }
    }

    /// The scales of the first `n` columns `act` holds, in the tile's order. It waits for the card; a caller times none
    /// of it.
    pub fn columns(
        &mut self,
        stream: &CudaStream,
        act: &GemmAct32,
        n: usize,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "Int8Twin::columns";
        if act.k() != self.k || n != self.cols || act.filled() < n {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{} filled columns of {} values: {n} of {} wanted, and room for {}",
                    act.filled(),
                    act.k(),
                    self.k,
                    self.cols
                ),
            ));
        }
        let steps = self.k / STEP;
        let from = act.d().to_host_vec(stream)?;
        let mut to = vec![0.0f32; n * steps];
        for c in 0..n {
            for s in 0..steps {
                to[((c / 8 * steps + s) * 4 + c % 8 / 2) * 2 + c % 2] = from[c * steps + s];
            }
        }
        self.d = DeviceBuffer::from_host(stream, &to)?;
        Ok(())
    }

    /// The planes of the matrix `w` of type `ty` into place `at`: one launch.
    pub fn write(
        &mut self,
        gpu: &Gpu,
        at: usize,
        (ty, w): (GgmlType, &DeviceTensor<u32>),
    ) -> Result<(), GpuError> {
        const WHAT: &str = "Int8Twin::write";
        if scales(ty).is_none() {
            return Err(GpuError::shape(
                WHAT,
                format!("{ty}: a type with no int8 twin"),
            ));
        }
        let places = self.slots.len();
        let slot = (self.slots.get_mut(at))
            .ok_or_else(|| GpuError::shape(WHAT, format!("place {at} of {places}")))?;
        #[cfg(bloomery_nvfp4_mma)]
        self.kernels
            .enqueue_write(gpu, (ty, w), (self.rows, self.k), slot)?;
        #[cfg(not(bloomery_nvfp4_mma))]
        let _ = (gpu, w);
        slot.ty = Some(ty);
        Ok(())
    }

    /// `y[c · rows + r]` the product of row `r` of place `at` and column `c` of `act`, whose scales
    /// [`Int8Twin::columns`] re-laid.
    pub fn gemm(
        &self,
        stream: &CudaStream,
        at: usize,
        act: &GemmAct32,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "Int8Twin::gemm";
        let slot = (self.slots.get(at))
            .ok_or_else(|| GpuError::shape(WHAT, format!("place {at} of {}", self.slots.len())))?;
        let Some(ty) = slot.ty else {
            return Err(GpuError::state(WHAT, "a place written before its product"));
        };
        let Some(h) = scales(ty) else {
            return Err(GpuError::shape(
                WHAT,
                format!("{ty}: a type with no int8 twin"),
            ));
        };
        #[cfg(bloomery_nvfp4_mma)]
        {
            self.kernels.enqueue_gemm(
                stream,
                (slot, h),
                (act.q(), &self.d),
                (self.rows, self.k, self.cols),
                y,
            )
        }
        #[cfg(not(bloomery_nvfp4_mma))]
        {
            let _ = (stream, act, y, h, &slot.q, &slot.s, &self.d, self.rows);
            Err(GpuError::state(
                WHAT,
                "a build with the native tensor-core products",
            ))
        }
    }
}

#[cfg(bloomery_nvfp4_mma)]
mod entries {
    use super::super::entries::{SHARED, THREADS};
    use super::super::rows::TwinRow;
    use super::{SIDE, STEP, Slot};
    use crate::gemm::gemm32::raster32;
    use crate::gemm::wide_rows::{Iq3S, Iq4Xs, Q6k};
    use crate::tensor::DeviceTensor;
    use crate::{Gpu, GpuError, launch_u32};
    use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
    use cuda_device::async_copy::{cp_async_cg_16, cp_async_commit_group, cp_async_wait_group};
    use cuda_device::float::{fma_rn_f32, mul_rn_f32};
    use cuda_device::shared::cvta_generic_to_shared_u32;
    use cuda_device::vector::{F32x2, F32x4, U32x4};
    use cuda_device::wmma::{ldmatrix_x4_shared_u32, mma_m16n8k16_s32_s8, mma_m16n8k32_s32_s8};
    use cuda_device::{
        DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, thread, warp,
    };
    use cuda_host::cuda_module;
    use gguf::GgmlType;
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
    /// Tiles a group of the raster runs along a row of the output before the next ones.
    const GROUP: usize = 8;
    /// An f32 whose last place is one: an MMA that starts from its bits leaves the f32 `BIAS + sum` for
    /// `|sum| < 2^22`; a step's is at most `32 · 128 · 128 = 2^19`.
    const BIAS: f32 = 12_582_912.0;
    const BIAS_BITS: i32 = 0x4b40_0000;

    /// Thread `t`'s sixteen values: their codes into `q`, and their scale into `s` where the type's scale is theirs
    /// (`H = 2`) or they are the first of its 32 (`H = 1`).
    ///
    /// # Safety
    /// The entries' launch contract; `sh` is the block's [`SHARED`] words.
    #[inline(always)]
    unsafe fn write_body<R: TwinRow, const H: usize>(
        t: usize,
        w: &[u32],
        (halves, k): (usize, usize),
        q: &mut DisjointSlice<u32>,
        s: &mut DisjointSlice<f32>,
        sh: *mut u32,
    ) {
        // A thread past the last half runs that half again and stores nothing: the block's barrier needs it.
        let live = t / 8 < halves;
        let half = if live { t / 8 } else { halves - 1 };
        let u = t % 8;
        let (x, hh, uu) = ((half / 2 * R::BB) as u32, (half % 2) as u32, u as u32);
        let r = R::load(w, x, hh, uu);
        let mut a = R::codes(&r, x, hh, uu);
        if !R::RUN {
            // SAFETY: `at` gives each of the half's 32 words to one unit's word, `t % THREADS / 8` is the half's place
            // among the block's 32, and every store is before the barrier.
            unsafe {
                let lines = sh.add(32 * (t % THREADS / 8));
                *lines.add(R::at(u, 0)) = a[0];
                *lines.add(R::at(u, 1)) = a[1];
                *lines.add(R::at(u, 2)) = a[2];
                *lines.add(R::at(u, 3)) = a[3];
            }
            thread::sync_threads();
            // SAFETY: words `4u .. 4u + 4` of the half, 16-byte aligned, written before the barrier.
            a = unsafe { (*sh.add(32 * (t % THREADS / 8) + 4 * u).cast::<U32x4>()).0 };
        }
        let [scale, _] = R::affine(&r, x, hh, uu);
        if live {
            // SAFETY: sub-block `t < 8 · halves` owns words `4t .. 4t + 4`, 16-byte aligned from an aligned base, which
            // the launcher checks.
            unsafe { *q.as_mut_ptr().add(4 * t).cast::<U32x4>() = U32x4(a) };
            let (row, sub) = (t / (k / 16), t % (k / 16));
            let (step, h) = (sub / 2, sub % 2);
            if h < H {
                let at = ((row / 16 * (k / STEP) + step) * 8 + row % 8) * 2 * H;
                // SAFETY: the index is the plane's own of (row, step, h), this thread's alone, under
                // a value for every sixteen codes, which the contract holds.
                unsafe { *s.get_unchecked_mut(at + 2 * h + row / 8 % 2) = scale };
            }
        }
    }

    /// The word of piece `slot` of staged line `line`, permuted by the line's pair so that the eight lines one
    /// `ldmatrix` phase reads at one slot cover all 32 banks.
    #[inline(always)]
    fn piece_at(line: usize, slot: usize) -> usize {
        line * LINE + 4 * (slot ^ ((line >> 1) & 3))
    }

    struct Operands<'a> {
        q: &'a [u32],
        s: &'a [f32],
        xq: &'a [u32],
        d: &'a [f32],
        rows: usize,
        k: usize,
        n: usize,
    }

    /// The tile (module doc).
    ///
    /// # Safety
    /// The entry's launch contract, over whole tiles; `sh` holds `STAGES · STAGE` aligned words.
    #[inline(always)]
    #[allow(
        clippy::needless_range_loop,
        reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
    )]
    unsafe fn gemm_body<const H: usize>(o: Operands<'_>, y: &mut DisjointSlice<f32>, sh: *mut u32) {
        let block = thread::blockIdx_x() as usize;
        let Some((col_tile, row_tile)) = raster32(block, o.rows / SIDE, o.n / SIDE, GROUP) else {
            return;
        };
        let (row0, col0) = (row_tile * SIDE, col_tile * SIDE);
        let tid = thread::threadIdx_x() as usize;
        let lane = warp::lane_id() as usize;
        let (g, t) = (lane / 4, lane % 4);
        let (wr, wc) = (tid / 128 * 64, tid / 32 % 4 * 32);
        let (line_words, steps) = (o.k / 4, o.k / STEP);
        let stages = steps / 2;
        // SAFETY: `sh` is this block's shared allocation.
        let shared = unsafe { cvta_generic_to_shared_u32(sh.cast_const().cast::<u8>()) };

        // This thread's piece `slot` of lines `line` and `line + PASS` of both operands.
        let (line, slot) = (tid / 4, tid % 4);
        let (w_at, x_at) = (
            (row0 + line) * line_words + 4 * slot,
            (col0 + line) * line_words + 4 * slot,
        );
        let to = [piece_at(line, slot), piece_at(line + PASS, slot)];
        // Stage `s` into its buffer: four copies and their group.
        macro_rules! stage_in {
            ($s:expr) => {{
                let s = $s;
                let buf = sh.wrapping_add(s % STAGES * STAGE);
                for i in 0..2 {
                    thread::__unroll_config::<0>();
                    let far = i * PASS * line_words + s * LINE;
                    // SAFETY: stage `s` lies inside K and the lines inside the operands; each destination is this
                    // thread's own aligned 16 bytes of a buffer no warp reads before the next barrier.
                    unsafe {
                        cp_async_cg_16(buf.wrapping_add(to[i]), o.q.as_ptr().add(w_at + far));
                        cp_async_cg_16(
                            buf.wrapping_add(COLS_AT + to[i]),
                            o.xq.as_ptr().add(x_at + far),
                        );
                    }
                }
                // SAFETY: closes this thread's four copies of the stage.
                unsafe { cp_async_commit_group() };
            }};
        }
        stage_in!(0);
        stage_in!(1);

        // [row fragment][column fragment] sums of the warp's 64 by 32 outputs.
        let mut acc = [[[0.0f32; 4]; 4]; 4];
        let a_lane = piece_at(lane % 16, lane / 16);
        let b_lane = piece_at(lane % 8 + 8 * (lane / 16), lane / 8 % 2);
        let (s_row, d_col) = ((row0 + wr) / 16 * steps, (col0 + wc) / 8 * steps);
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
            let stage = shared + (4 * (s % STAGES) * STAGE) as u32;
            for step in 0..2 {
                thread::__unroll_config::<0>();
                let kb = 2 * s + step;
                let half = 8 * step;
                let mut sx = [[0.0f32; 2]; 4];
                for j in 0..4 {
                    thread::__unroll_config::<0>();
                    let at = ((d_col + j * steps + kb) * 4 + t) * 2;
                    // SAFETY: the scales of columns `8j + 2t` and the next of this warp, a live 8-byte pair.
                    sx[j] = unsafe { (*o.d.as_ptr().add(at).cast::<F32x2>()).0 };
                }
                let mut b = [[0u32; 4]; 2];
                for j in 0..2 {
                    thread::__unroll_config::<0>();
                    let at = COLS_AT + (wc + 16 * j) * LINE + (b_lane ^ half);
                    // SAFETY: the warp is converged; each lane's 16-byte row lies in this published stage.
                    b[j] = unsafe { ldmatrix_x4_shared_u32(stage + (4 * at) as u32) };
                }
                for m in 0..4 {
                    thread::__unroll_config::<0>();
                    let at = ((s_row + m * steps + kb) * 8 + g) * 2 * H;
                    // SAFETY: the scales of rows `16m + g` and eight on, `H` a row, inside the plane.
                    let sr: [f32; 4] = unsafe {
                        if H == 2 {
                            (*o.s.as_ptr().add(at).cast::<F32x4>()).0
                        } else {
                            let p = (*o.s.as_ptr().add(at).cast::<F32x2>()).0;
                            [p[0], p[1], 0.0, 0.0]
                        }
                    };
                    let at = (wr + 16 * m) * LINE + (a_lane ^ half);
                    // SAFETY: as the columns', in the stage's row lines.
                    let a = unsafe { ldmatrix_x4_shared_u32(stage + (4 * at) as u32) };
                    for j in 0..4 {
                        thread::__unroll_config::<0>();
                        let b = [b[j / 2][2 * (j % 2)], b[j / 2][2 * (j % 2) + 1]];
                        for h in 0..H {
                            thread::__unroll_config::<0>();
                            // SAFETY: the whole warp is converged, and both operands are in the MMA's fragment layout:
                            // a step's low and high sixteen values are words 0, 1 and 2, 3 of `a`, 0 and 1 of `b`.
                            let c = unsafe {
                                if H == 2 {
                                    mma_m16n8k16_s32_s8(
                                        [BIAS_BITS; 4],
                                        [a[2 * h], a[2 * h + 1]],
                                        b[h],
                                    )
                                } else {
                                    mma_m16n8k32_s32_s8([BIAS_BITS; 4], a, b)
                                }
                            };
                            for i in 0..4 {
                                thread::__unroll_config::<0>();
                                let r = sr[2 * h + i / 2];
                                let v = f32::from_bits(c[i] as u32);
                                let v = fma_rn_f32(v, r, mul_rn_f32(-BIAS, r));
                                acc[m][j][i] = fma_rn_f32(v, sx[j][i % 2], acc[m][j][i]);
                            }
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
                    // SAFETY: the tiles are whole, so the cell is inside `y`, and this lane alone holds it.
                    unsafe { *y.get_unchecked_mut(col * o.rows + row) = acc[m][j][i] };
                }
            }
        }
    }

    macro_rules! int8_entries {
        (writes { $($write:ident: $R:ty, $bb:literal, $wh:literal;)* } products { $($gemm:ident: $gh:literal;)* }) => {
            $(const _: () = assert!(<$R as TwinRow>::BB == $bb);)*

            #[allow(
                dead_code,
                reason = "#[cuda_module] derives an `_unchecked` launcher per entry that no caller uses"
            )]
            #[cuda_module]
            mod int8_twin_kernels {
                use super::*;

                $(
                    /// The matrix's int8 planes ([`write_body`]).
                    #[kernel]
                    #[launch_bounds(256)]
                    #[launch_contract(
                        domain = 1,
                        block = (256, 1, 1),
                        requires = (
                            halves >= 1,
                            k >= 256,
                            8 * w.len() >= halves * $bb,
                            q.len() >= 32 * halves,
                            s.len() >= 8 * halves
                        )
                    )]
                    pub fn $write(
                        w: &[u32],
                        halves: u32,
                        k: u32,
                        mut q: DisjointSlice<u32>,
                        mut s: DisjointSlice<f32>,
                    ) {
                        #[allow(
                            static_mut_refs,
                            reason = "shared-memory static accessed through its raw pointer"
                        )]
                        static mut SH: SharedArray<u32, SHARED, 16> = SharedArray::UNINIT;
                        let sh = (&raw mut SH).cast::<u32>();
                        let t = thread::index_1d().get();
                        let dims = (halves as usize, k as usize);
                        // SAFETY: the launch contract; `SH` is the block's.
                        unsafe { write_body::<$R, $wh>(t, w, dims, &mut q, &mut s, sh) }
                    }
                )*

                $(
                    /// The product over int8 planes ([`gemm_body`]).
                    #[kernel]
                    #[launch_bounds(256, 2)]
                    #[launch_contract(
                        domain = 1,
                        block = (256, 1, 1),
                        requires = (
                            rows >= 128,
                            n >= 128,
                            k >= 256,
                            4 * q.len() >= rows * k,
                            16 * s.len() >= rows * k,
                            4 * xq.len() >= n * k,
                            32 * d.len() >= n * k,
                            y.len() >= n * rows
                        )
                    )]
                    #[allow(
                        clippy::too_many_arguments,
                        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
                    )]
                    pub fn $gemm(
                        q: &[u32],
                        s: &[f32],
                        xq: &[u32],
                        d: &[f32],
                        rows: u32,
                        k: u32,
                        n: u32,
                        mut y: DisjointSlice<f32>,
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
                        };
                        // SAFETY: the launch contract over whole tiles, which the launcher checks; `SH` is the block's.
                        unsafe { gemm_body::<$gh>(o, &mut y, sh) }
                    }
                )*
            }
        };
    }

    int8_entries! {
        writes {
            int8_twin_q6k: Q6k, 210, 2;
            int8_twin_iq4xs: Iq4Xs, 136, 1;
            int8_twin_iq3s: Iq3S, 110, 1;
        }
        products {
            int8_gemm_by32: 1;
            int8_gemm_by16: 2;
        }
    }

    pub(super) struct Kernels {
        module: int8_twin_kernels::LoadedModule,
    }

    impl Kernels {
        /// Load this file's device bundle into `ctx`. Load-time only.
        pub(super) fn load(ctx: &Arc<CudaContext>) -> Result<Kernels, GpuError> {
            // SAFETY: this crate owns the embedded device bundle produced for the module above; the launchers check its
            // launch contracts.
            let module = unsafe { crate::shared_module!(int8_twin_kernels, ctx)? };
            Ok(Kernels { module })
        }

        /// The planes of the `rows × k` matrix `w` into `slot`.
        pub(super) fn enqueue_write(
            &self,
            gpu: &Gpu,
            (ty, w): (GgmlType, &DeviceTensor<u32>),
            (rows, k): (usize, usize),
            slot: &mut Slot,
        ) -> Result<(), GpuError> {
            const WHAT: &str = "Int8Twin::write";
            // A matrix's bytes are addressed in 32 bits.
            launch_u32(WHAT, "matrix bytes", 4 * w.buf().len())?;
            if !slot.q.cu_deviceptr().is_multiple_of(16) {
                return Err(GpuError::state(WHAT, "a slot at a 16-byte address"));
            }
            let halves = rows * k / 128;
            let blocks = launch_u32(WHAT, "blocks", (8 * halves).div_ceil(THREADS))?;
            let cfg = LaunchConfig1D::new(blocks, THREADS as u32, 0);
            let (halves, k) = (
                launch_u32(WHAT, "halves", halves)?,
                launch_u32(WHAT, "k", k)?,
            );
            macro_rules! launch {
                ($prepare:ident, $entry:ident) => {{
                    let prep = self.module.$prepare(cfg)?;
                    self.module.$entry(
                        gpu.stream(),
                        &prep,
                        w.buf(),
                        halves,
                        k,
                        &mut slot.q,
                        &mut slot.s,
                    )?;
                }};
            }
            match ty {
                GgmlType::Q6_K => launch!(prepare_int8_twin_q6k, int8_twin_q6k),
                GgmlType::IQ4_XS => launch!(prepare_int8_twin_iq4xs, int8_twin_iq4xs),
                GgmlType::IQ3_S => launch!(prepare_int8_twin_iq3s, int8_twin_iq3s),
                ty => {
                    return Err(GpuError::shape(
                        WHAT,
                        format!("{ty}: a type with no int8 twin"),
                    ));
                }
            }
            Ok(())
        }

        /// The product of `slot`'s planes, `h` scales a step, with the columns' codes `xq` and re-laid scales `d`.
        pub(super) fn enqueue_gemm(
            &self,
            stream: &CudaStream,
            (slot, h): (&Slot, usize),
            (xq, d): (&DeviceBuffer<u32>, &DeviceBuffer<f32>),
            (rows, k, n): (usize, usize, usize),
            y: &mut DeviceBuffer<f32>,
        ) -> Result<(), GpuError> {
            const WHAT: &str = "Int8Twin::gemm";
            if !xq.cu_deviceptr().is_multiple_of(16) || !slot.s.cu_deviceptr().is_multiple_of(16) {
                return Err(GpuError::state(WHAT, "operands at a 16-byte address"));
            }
            let grid = launch_u32(WHAT, "grid", rows / SIDE * (n / SIDE))?;
            let cfg = LaunchConfig1D::new(grid, THREADS as u32, 0);
            let (rows, k, n) = (
                launch_u32(WHAT, "rows", rows)?,
                launch_u32(WHAT, "k", k)?,
                launch_u32(WHAT, "n", n)?,
            );
            macro_rules! launch {
                ($prepare:ident, $entry:ident) => {{
                    let prep = self.module.$prepare(cfg)?;
                    self.module
                        .$entry(stream, &prep, &slot.q, &slot.s, xq, d, rows, k, n, y)?;
                }};
            }
            match h {
                1 => launch!(prepare_int8_gemm_by32, int8_gemm_by32),
                2 => launch!(prepare_int8_gemm_by16, int8_gemm_by16),
                h => {
                    return Err(GpuError::shape(
                        WHAT,
                        format!("{h} scales a step: one or two wanted"),
                    ));
                }
            }
            Ok(())
        }
    }
}
