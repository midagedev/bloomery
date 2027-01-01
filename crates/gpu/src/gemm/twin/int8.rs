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
//!
//! [`Int8Wide`] is the same product with a scale a 256 values of a row and of a column, or one a whole row
//! ([`WideRule`]), which the file's types do not have: its codes are the file's values rounded to the nearest of 255
//! levels of that scale, and its columns are quantized again under the same rule. The products of a scale's steps chain
//! in the i32 accumulators, so the two multiply-adds run once a scale instead of once a step or twice.

use crate::fault::FaultSink;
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

/// What one scale of an [`Int8Wide`] covers of a weight row and of a column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WideRule {
    /// 256 values: a file super-block.
    Block,
    /// All `k` values.
    Row,
}

impl WideRule {
    /// Scales a row of `k` values has.
    fn scales(self, k: usize) -> usize {
        match self {
            WideRule::Block => k / 256,
            WideRule::Row => 1,
        }
    }
}

/// The largest `k` whose whole row of products, at most `127 · 127` each, stays inside an i32.
const ROW_K: usize = 133_120;
const _: () = assert!(ROW_K * 127 * 127 <= i32::MAX as usize && ROW_K.is_multiple_of(256));
/// The largest sum of a block's 256 products, which stays where an MMA started from [`BIAS`] leaves an exact f32.
const BLOCK_SUM: i32 = 256 * 127 * 127;
const _: () = assert!(f32::from_bits((BIAS_BITS + BLOCK_SUM) as u32) == BIAS + BLOCK_SUM as f32);
const _: () = assert!(f32::from_bits((BIAS_BITS - BLOCK_SUM) as u32) == BIAS - BLOCK_SUM as f32);

/// An f32 whose last place is one: an MMA that starts from its bits leaves the f32 `BIAS + sum` for `|sum| < 2^22`. A
/// file block's step is at most `32 · 128 · 128 = 2^19`, a wide block's eight `256 · 127 · 127 = 4,129,024`.
const BIAS: f32 = 12_582_912.0;
const BIAS_BITS: i32 = 0x4b40_0000;

/// Where the scale of block `b` of row `row` stands in a plane of `blocks` a row: the eight a lane of the product reads
/// for its rows, eight apart, in one run.
#[inline(always)]
fn row_scale_at(row: usize, b: usize, blocks: usize) -> usize {
    ((row / 64 * blocks + b) * 8 + row % 8) * 8 + row % 64 / 8
}

/// [`row_scale_at`] of a column: the eight of a lane's columns, two of every eight of a run of 32.
#[inline(always)]
fn col_scale_at(col: usize, b: usize, blocks: usize) -> usize {
    ((col / 32 * blocks + b) * 4 + col % 8 / 2) * 8 + col % 32 / 8 * 2 + col % 2
}

struct WideSlot {
    q: DeviceBuffer<u32>,
    s: DeviceBuffer<f32>,
    written: bool,
}

/// Slots of one matrix shape's int8 planes under a [`WideRule`], and one set of columns under the same rule.
pub struct Int8Wide {
    #[cfg(bloomery_nvfp4_mma)]
    kernels: wide_entries::Kernels,
    slots: Vec<WideSlot>,
    /// The blocks' largest magnitudes between the two launches of a [`WideRule::Row`] write.
    peaks: DeviceBuffer<f32>,
    xq: DeviceBuffer<u32>,
    d: DeviceBuffer<f32>,
    rule: WideRule,
    rows: usize,
    k: usize,
    cols: usize,
    /// Columns the last [`Int8Wide::columns`] wrote.
    filled: usize,
}

impl Int8Wide {
    /// `slots` places for a `rows × k` matrix and room for `cols` columns under `rule`. Load-time only. Refused by name:
    /// a build without the native tensor-core products, an empty shape, a width of no whole super-blocks, and under
    /// [`WideRule::Row`] one whose sums an i32 does not hold.
    pub fn new(
        gpu: &Gpu,
        slots: usize,
        (rows, k): (usize, usize),
        cols: usize,
        rule: WideRule,
    ) -> Result<Int8Wide, GpuError> {
        const WHAT: &str = "Int8Wide::new";
        if rows == 0 || cols == 0 || k == 0 || !k.is_multiple_of(256) {
            return Err(GpuError::shape(
                WHAT,
                format!("{rows} x {k} under {cols} columns: whole super-blocks of 256 wanted"),
            ));
        }
        if rule == WideRule::Row && k > ROW_K {
            return Err(GpuError::shape(
                WHAT,
                format!("a row of {k} values under one scale: {ROW_K} at most"),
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
            let scales = rule.scales(k);
            // A tile reads the scales of all its rows and columns, the last one's too.
            let row_scales = rows.next_multiple_of(SIDE) * scales;
            let col_scales = cols.next_multiple_of(2 * SIDE) * scales;
            let slots = (0..slots)
                .map(|_| {
                    Ok(WideSlot {
                        q: DeviceBuffer::zeroed(stream, rows * k / 4)?,
                        s: DeviceBuffer::zeroed(stream, row_scales)?,
                        written: false,
                    })
                })
                .collect::<Result<_, GpuError>>()?;
            let peaks = match rule {
                WideRule::Block => 1,
                WideRule::Row => rows * (k / 256),
            };
            Ok(Int8Wide {
                kernels: wide_entries::Kernels::load(gpu.context())?,
                slots,
                peaks: DeviceBuffer::zeroed(stream, peaks)?,
                xq: DeviceBuffer::zeroed(stream, cols * k / 4)?,
                d: DeviceBuffer::zeroed(stream, col_scales)?,
                rule,
                rows,
                k,
                cols,
                filled: 0,
            })
        }
    }

    /// The planes of the matrix `w` of type `ty` into place `at`: one launch, or two under [`WideRule::Row`], whose scale
    /// is not known before the whole row was read. A block (a row) with a value that is not finite has a NaN scale, so
    /// every output of its row is NaN.
    pub fn write(
        &mut self,
        gpu: &Gpu,
        at: usize,
        (ty, w): (GgmlType, &DeviceTensor<u32>),
    ) -> Result<(), GpuError> {
        const WHAT: &str = "Int8Wide::write";
        let places = self.slots.len();
        let slot = (self.slots.get_mut(at))
            .ok_or_else(|| GpuError::shape(WHAT, format!("place {at} of {places}")))?;
        slot.written = false;
        #[cfg(bloomery_nvfp4_mma)]
        {
            self.kernels.enqueue_write(
                gpu,
                (ty, w),
                (self.rows, self.k, self.rule),
                &mut self.peaks,
                slot,
            )?;
            slot.written = true;
            Ok(())
        }
        #[cfg(not(bloomery_nvfp4_mma))]
        {
            let _ = (gpu, ty, w, &slot.q, &slot.s, &self.peaks);
            Err(GpuError::state(
                WHAT,
                "a build with the native tensor-core products",
            ))
        }
    }

    /// The first `n` columns of `x`, `k` values each, as int8 rows under the rule: one launch. A block (a column) with a
    /// value that is not finite has a NaN scale and raises [`FaultSite::QuantColumn`] into `fault`.
    ///
    /// [`FaultSite::QuantColumn`]: crate::FaultSite::QuantColumn
    pub fn columns(
        &mut self,
        stream: &CudaStream,
        x: &DeviceBuffer<f32>,
        n: usize,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "Int8Wide::columns";
        if n == 0 || n > self.cols || x.len() < n * self.k {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{n} columns of {} values from {} in room for {}",
                    self.k,
                    x.len(),
                    self.cols
                ),
            ));
        }
        self.filled = 0;
        #[cfg(bloomery_nvfp4_mma)]
        {
            self.kernels.enqueue_columns(
                stream,
                (x, n, self.k, self.rule),
                (&mut self.xq, &mut self.d),
                fault,
            )?;
            self.filled = n;
            Ok(())
        }
        #[cfg(not(bloomery_nvfp4_mma))]
        {
            let _ = (stream, fault, &self.xq, &self.d);
            Err(GpuError::state(
                WHAT,
                "a build with the native tensor-core products",
            ))
        }
    }

    /// `y[c · rows + r]` the product of row `r` of place `at` and column `c` of the columns written last, in tiles of 128
    /// rows by `tile` columns: 128, or 256, which only [`WideRule::Row`] has the registers for. An output's bits are
    /// its row's and its column's alone, whatever the tile and the other columns.
    pub fn gemm(
        &self,
        stream: &CudaStream,
        at: usize,
        tile: usize,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "Int8Wide::gemm";
        let slot = (self.slots.get(at))
            .ok_or_else(|| GpuError::shape(WHAT, format!("place {at} of {}", self.slots.len())))?;
        if !slot.written || self.filled == 0 {
            return Err(GpuError::state(
                WHAT,
                "a place and columns written before their product",
            ));
        }
        if y.len() < self.filled * self.rows {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{} outputs of {} columns of {} rows",
                    y.len(),
                    self.filled,
                    self.rows
                ),
            ));
        }
        #[cfg(bloomery_nvfp4_mma)]
        {
            self.kernels.enqueue_gemm(
                stream,
                (self.rule, tile),
                (slot, &self.xq, &self.d),
                (self.rows, self.k, self.filled),
                y,
            )
        }
        #[cfg(not(bloomery_nvfp4_mma))]
        {
            let _ = (stream, tile);
            Err(GpuError::state(
                WHAT,
                "a build with the native tensor-core products",
            ))
        }
    }

    /// Place `at`'s planes and the columns' on the host, for a check. It waits for the card.
    pub fn planes(&self, stream: &CudaStream, at: usize) -> Result<Int8Planes, GpuError> {
        const WHAT: &str = "Int8Wide::planes";
        let slot = (self.slots.get(at))
            .ok_or_else(|| GpuError::shape(WHAT, format!("place {at} of {}", self.slots.len())))?;
        Ok(Int8Planes {
            q: slot.q.to_host_vec(stream)?,
            s: slot.s.to_host_vec(stream)?,
            xq: self.xq.to_host_vec(stream)?,
            d: self.d.to_host_vec(stream)?,
            rule: self.rule,
            k: self.k,
        })
    }
}

/// An [`Int8Wide`] place and its columns on the host.
pub struct Int8Planes {
    q: Vec<u32>,
    s: Vec<f32>,
    xq: Vec<u32>,
    d: Vec<f32>,
    rule: WideRule,
    k: usize,
}

impl Int8Planes {
    fn codes(plane: &[u32], line: usize, k: usize) -> impl Iterator<Item = i32> {
        let words = &plane[line * k / 4..][..k / 4];
        words
            .iter()
            .flat_map(|w| w.to_le_bytes().map(|b| i32::from(b as i8)))
    }

    fn scale(&self, row: usize, b: usize) -> f32 {
        self.s[row_scale_at(row, b, self.rule.scales(self.k))]
    }

    fn col_scale(&self, col: usize, b: usize) -> f32 {
        self.d[col_scale_at(col, b, self.rule.scales(self.k))]
    }

    /// Values a scale covers.
    fn run(&self) -> usize {
        self.k / self.rule.scales(self.k)
    }

    /// The values row `row`'s codes and scales stand for.
    #[must_use]
    pub fn row(&self, row: usize) -> Vec<f64> {
        let codes = Int8Planes::codes(&self.q, row, self.k).enumerate();
        codes
            .map(|(i, c)| f64::from(c) * f64::from(self.scale(row, i / self.run())))
            .collect()
    }

    /// The values column `col`'s codes and scales stand for.
    #[must_use]
    pub fn column(&self, col: usize) -> Vec<f64> {
        let codes = Int8Planes::codes(&self.xq, col, self.k).enumerate();
        codes
            .map(|(i, c)| f64::from(c) * f64::from(self.col_scale(col, i / self.run())))
            .collect()
    }

    /// The output the product's rule gives row `row` and column `col`, bit for bit the card's.
    #[must_use]
    pub fn cell(&self, row: usize, col: usize) -> f32 {
        let (a, b): (Vec<i32>, Vec<i32>) = (
            Int8Planes::codes(&self.q, row, self.k).collect(),
            Int8Planes::codes(&self.xq, col, self.k).collect(),
        );
        let sum = |a: &[i32], b: &[i32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<i32>();
        match self.rule {
            WideRule::Row => sum(&a, &b) as f32 * self.scale(row, 0) * self.col_scale(col, 0),
            WideRule::Block => {
                let runs = a.as_chunks::<256>().0.iter().zip(b.as_chunks::<256>().0);
                runs.enumerate().fold(0.0f32, |acc, (i, (a, b))| {
                    let (v, r) = (
                        f32::from_bits((BIAS_BITS + sum(a, b)) as u32),
                        self.scale(row, i),
                    );
                    v.mul_add(r, -BIAS * r).mul_add(self.col_scale(col, i), acc)
                })
            }
        }
    }
}

/// The rounding of the wide planes, the same on the card and the host.
#[cfg(any(bloomery_nvfp4_mma, test))]
mod wide_round {
    #[cfg(bloomery_nvfp4_mma)]
    use super::super::encode::four;
    use super::BIAS;

    /// The least magnitude a scale is made for, a block of zeros' too: 2^-100, whose scale and inverse are normal.
    const LEAST: f32 = f32::from_bits((127 - 100) << 23);

    /// The scale of values of largest magnitude `amax`, and its inverse: a 127th of it, up to the next f32 of 22
    /// significant bits, so that `3 · 2^22` times a scale is exact. NaN and 0 for a magnitude that is not finite.
    #[inline(always)]
    pub(super) fn scale(amax: f32) -> (f32, f32) {
        let s = amax.max(LEAST) * (1.0 / 127.0);
        let s = f32::from_bits((s.to_bits() + 3) & !3);
        if amax.is_finite() {
            (s, 1.0 / s)
        } else {
            (f32::NAN, 0.0)
        }
    }

    /// The int8 code of `v` under the inverse scale `inv`, in the low byte: nearest, ties to even, -127 to 127.
    #[inline(always)]
    #[allow(
        clippy::manual_clamp,
        reason = "a NaN takes the bound here, where `clamp` keeps it and its bits would be the code"
    )]
    fn code(v: f32, inv: f32) -> u32 {
        ((v * inv).max(-127.0).min(127.0) + BIAS).to_bits() & 0xff
    }

    #[inline(always)]
    pub(super) fn word(v: [f32; 4], inv: f32) -> u32 {
        code(v[0], inv) | (code(v[1], inv) << 8) | (code(v[2], inv) << 16) | (code(v[3], inv) << 24)
    }

    /// The four code words of sixteen values `s·A + o`, `A` the int8 values of `a` in value order.
    #[cfg(bloomery_nvfp4_mma)]
    #[inline(always)]
    pub(super) fn words(a: [u32; 4], so: [f32; 2], inv: f32) -> [u32; 4] {
        [
            word(four(a[0], so), inv),
            word(four(a[1], so), inv),
            word(four(a[2], so), inv),
            word(four(a[3], so), inv),
        ]
    }
}

#[cfg(bloomery_nvfp4_mma)]
mod entries {
    use super::super::entries::{SHARED, THREADS};
    use super::super::rows::TwinRow;
    use super::{BIAS, BIAS_BITS, SIDE, STEP, Slot};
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
    pub(super) const LINE: usize = 16;
    /// Lines a pass of the block stages: a thread holds one of a line's four 16-byte pieces.
    pub(super) const PASS: usize = SIDE / 2;
    const _: () = assert!(THREADS == 4 * PASS);
    /// Words of a stage's row lines, before its column lines.
    pub(super) const COLS_AT: usize = SIDE * LINE;
    const STAGE: usize = 2 * SIDE * LINE;
    pub(super) const STAGES: usize = 3;
    /// Tiles a group of the raster runs along a row of the output before the next ones.
    pub(super) const GROUP: usize = 8;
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
    pub(super) fn piece_at(line: usize, slot: usize) -> usize {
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

#[cfg(bloomery_nvfp4_mma)]
mod wide_entries {
    use super::super::encode::peak;
    use super::super::entries::{SHARED, THREADS};
    use super::super::rows::TwinRow;
    use super::entries::{COLS_AT, GROUP, LINE, PASS, STAGES, piece_at};
    use super::{
        BIAS, BIAS_BITS, SIDE, WideRule, WideSlot, col_scale_at, row_scale_at, wide_round as round,
    };
    use crate::fault::{FaultSink, FaultSite, quad_finite};
    use crate::gemm::gemm32::raster32;
    use crate::gemm::wide_rows::{Iq3S, Iq4Xs, Q4k, Q5k, Q6k};
    use crate::tensor::DeviceTensor;
    use crate::{Gpu, GpuError, launch_u32};
    use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
    use cuda_device::async_copy::{cp_async_cg_16, cp_async_commit_group, cp_async_wait_group};
    use cuda_device::float::{fma_rn_f32, mul_rn_f32};
    use cuda_device::shared::cvta_generic_to_shared_u32;
    use cuda_device::vector::{F32x4, U32x2, U32x4};
    use cuda_device::wmma::{ldmatrix_x4_shared_u32, mma_m16n8k32_s32_s8};
    use cuda_device::{
        DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, thread, warp,
    };
    use cuda_host::cuda_module;
    use gguf::GgmlType;
    use std::sync::Arc;

    /// What a write launch does: a block's codes under its own scale; the blocks' largest magnitudes alone; a block's
    /// codes under its row's scale, from those magnitudes.
    const OWN: u32 = 0;
    const PEAKS: u32 = 1;
    const BY_ROW: u32 = 2;
    /// Values a lane holds of a column's 256.
    const LANE: usize = 8;
    /// Stages of a file super-block.
    const BLOCK_STAGES: usize = 256 / (4 * LINE);

    /// Thread `t`'s sixteen values, sub-block `t` of the matrix: their codes into `q`, and with the fifteen threads
    /// beside it the super-block's scale into `s` or its largest magnitude into `p` ([`OWN`], [`PEAKS`], [`BY_ROW`]).
    ///
    /// # Safety
    /// The entries' launch contract, `p` a value a super-block for the two modes of a row's scale; `sh` is the block's
    /// [`SHARED`] words.
    #[inline(always)]
    unsafe fn write_body<R: TwinRow>(
        t: usize,
        w: &[u32],
        (halves, k, mode): (usize, usize, u32),
        p: &mut DisjointSlice<f32>,
        q: &mut DisjointSlice<u32>,
        s: &mut DisjointSlice<f32>,
        sh: *mut u32,
    ) {
        // A thread past the last half runs that half again and stores nothing: the shuffles and the barrier need it.
        // The halves are even, so a live super-block has its sixteen threads.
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
        let so = R::affine(&r, x, hh, uu);
        // `max` drops a NaN, so a factor that is not finite is an infinite magnitude.
        let finite = so[0].is_finite() & so[1].is_finite();
        let mut amax = if finite { peak(a, so) } else { f32::INFINITY };
        amax = amax.max(warp::shuffle_xor_f32(amax, 1));
        amax = amax.max(warp::shuffle_xor_f32(amax, 2));
        amax = amax.max(warp::shuffle_xor_f32(amax, 4));
        amax = amax.max(warp::shuffle_xor_f32(amax, 8));
        let blocks = k / 256;
        let (row, b) = (half / 2 / blocks, half / 2 % blocks);
        let first = live && t.is_multiple_of(16);
        if mode == PEAKS {
            if first {
                // SAFETY: super-block `t / 16` of the matrix, this thread's alone, inside `p` by this fn's contract.
                unsafe { *p.get_unchecked_mut(row * blocks + b) = amax };
            }
            return;
        }
        if mode == BY_ROW {
            amax = 0.0;
            let mut i = 0;
            while i < blocks {
                // SAFETY: the row's magnitudes, inside `p`, which this launch writes nowhere.
                amax = amax.max(unsafe { *p.as_mut_ptr().add(row * blocks + i) });
                i += 1;
            }
        }
        let (scale, inv) = round::scale(amax);
        let v = round::words(a, so, inv);
        if live {
            // SAFETY: sub-block `t < 8 · halves` owns words `4t .. 4t + 4`, 16-byte aligned from an aligned base, which
            // the launcher checks.
            unsafe { *q.as_mut_ptr().add(4 * t).cast::<U32x4>() = U32x4(v) };
        }
        if first && (mode == OWN || b == 0) {
            let at = if mode == OWN {
                row_scale_at(row, b, blocks)
            } else {
                row_scale_at(row, 0, 1)
            };
            // SAFETY: the plane's own index of (row, scale), this thread's alone; the launcher checks the plane holds
            // whole runs of 64 rows.
            unsafe { *s.get_unchecked_mut(at) = scale };
        }
    }

    /// The eight values of `v`'s largest magnitude, infinite when one is not finite.
    #[inline(always)]
    fn peak8(v: [[f32; 4]; 2]) -> f32 {
        let four = |v: [f32; 4]| (v[0].abs().max(v[1].abs())).max(v[2].abs().max(v[3].abs()));
        if quad_finite(v[0]) & quad_finite(v[1]) {
            four(v[0]).max(four(v[1]))
        } else {
            f32::INFINITY
        }
    }

    /// The largest `v` of the warp's lanes.
    #[inline(always)]
    fn warp_max(mut v: f32) -> f32 {
        v = v.max(warp::shuffle_xor_f32(v, 1));
        v = v.max(warp::shuffle_xor_f32(v, 2));
        v = v.max(warp::shuffle_xor_f32(v, 4));
        v = v.max(warp::shuffle_xor_f32(v, 8));
        v.max(warp::shuffle_xor_f32(v, 16))
    }

    #[derive(Clone, Copy)]
    struct Operands<'a> {
        q: &'a [u32],
        s: &'a [f32],
        xq: &'a [u32],
        d: &'a [f32],
        rows: usize,
        k: usize,
        n: usize,
    }

    /// Eight scales of a plane from `at`, a multiple of eight.
    ///
    /// # Safety
    /// `at + 8` is at most the plane's length, and the plane is 16-byte aligned.
    #[inline(always)]
    unsafe fn eight(plane: &[f32], at: usize) -> [f32; 8] {
        // SAFETY: this fn's contract; `at` is a multiple of four, so both loads are aligned.
        let (a, b) = unsafe {
            (
                (*plane.as_ptr().add(at).cast::<F32x4>()).0,
                (*plane.as_ptr().add(at + 4).cast::<F32x4>()).0,
            )
        };
        [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]
    }

    /// The tile: 128 rows by `32 · J` columns on 256 threads, a warp 64 rows by `8 · J` columns in four row by `J` column
    /// fragments, staged as the file-scale tile's. With `ROW` the products of all of K chain from zero; else those of a
    /// super-block chain from [`BIAS_BITS`] and close into an f32 sum by its two scales.
    ///
    /// # Safety
    /// The entry's launch contract; `J` is 4 or 8; the scale planes hold whole tiles of rows and of columns; `sh` holds
    /// `STAGES` stages of `(SIDE + 32 · J) · LINE` aligned words.
    #[inline(always)]
    #[allow(
        clippy::needless_range_loop,
        reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
    )]
    unsafe fn gemm_body<const J: usize, const ROW: bool>(
        o: Operands<'_>,
        y: &mut DisjointSlice<f32>,
        sh: *mut u32,
    ) {
        const { assert!(J == 4 || (J == 8 && ROW)) };
        let width = 32 * J;
        let block = thread::blockIdx_x() as usize;
        let (row_tiles, col_tiles) = (o.rows.div_ceil(SIDE), o.n.div_ceil(width));
        let Some((col_tile, row_tile)) = raster32(block, row_tiles, col_tiles, GROUP * 4 / J)
        else {
            return;
        };
        let (row0, col0) = (row_tile * SIDE, col_tile * width);
        let tid = thread::threadIdx_x() as usize;
        let lane = warp::lane_id() as usize;
        let (g, t) = (lane / 4, lane % 4);
        let (wr, wc) = (tid / 128 * 64, tid / 32 % 4 * 8 * J);
        let line_words = o.k / 4;
        let stages = line_words / LINE;
        let stage_words = (SIDE + width) * LINE;
        // SAFETY: `sh` is this block's shared allocation.
        let shared = unsafe { cvta_generic_to_shared_u32(sh.cast_const().cast::<u8>()) };

        // This thread's piece `slot` of every PASS-th line of both operands; a line past the last is staged as the last.
        let (line, slot) = (tid / 4, tid % 4);
        let to = piece_at(line, slot);
        let (mut w_at, mut x_at) = ([0usize; 2], [0usize; 4]);
        for i in 0..2 {
            thread::__unroll_config::<0>();
            w_at[i] = (row0 + line + i * PASS).min(o.rows - 1) * line_words + 4 * slot;
        }
        for i in 0..J / 2 {
            thread::__unroll_config::<0>();
            x_at[i] = (col0 + line + i * PASS).min(o.n - 1) * line_words + 4 * slot;
        }
        // Stage `s` into its buffer: this thread's copies and their group.
        macro_rules! stage_in {
            ($s:expr) => {{
                let s = $s;
                let buf = sh.wrapping_add(s % STAGES * stage_words + to);
                for i in 0..2 {
                    thread::__unroll_config::<0>();
                    // SAFETY: stage `s` lies inside K and the line inside the matrix; the destination is this thread's
                    // own aligned 16 bytes of a buffer no warp reads before the next barrier.
                    unsafe {
                        cp_async_cg_16(
                            buf.wrapping_add(i * PASS * LINE),
                            o.q.as_ptr().add(w_at[i] + s * LINE),
                        )
                    };
                }
                for i in 0..J / 2 {
                    thread::__unroll_config::<0>();
                    // SAFETY: as the rows', in the stage's column lines.
                    unsafe {
                        cp_async_cg_16(
                            buf.wrapping_add(COLS_AT + i * PASS * LINE),
                            o.xq.as_ptr().add(x_at[i] + s * LINE),
                        )
                    };
                }
                // SAFETY: closes this thread's copies of the stage.
                unsafe { cp_async_commit_group() };
            }};
        }
        stage_in!(0);
        stage_in!(1);

        let blocks = if ROW { 1 } else { o.k / 256 };
        // The scales `b` of this lane's eight rows, and of its eight columns of each 32.
        macro_rules! scales {
            ($b:expr) => {{
                let b = $b;
                let mut x = [[0.0f32; 8]; 2];
                // SAFETY: rows `row0 + wr ..` and columns `col0 + wc ..` of whole tiles, which the planes hold; the index
                // of the first of a lane's eight is a multiple of eight.
                let r = unsafe { eight(o.s, row_scale_at(row0 + wr + g, b, blocks)) };
                for c in 0..J / 4 {
                    thread::__unroll_config::<0>();
                    let at = col_scale_at(col0 + wc + 32 * c + 2 * t, b, blocks);
                    // SAFETY: as the rows'.
                    x[c] = unsafe { eight(o.d, at) };
                }
                (r, x)
            }};
        }

        let start = if ROW { 0 } else { BIAS_BITS };
        // [row fragment][column fragment]: the running products, and the closed blocks' sums.
        let mut sum = [[[start; 4]; J]; 4];
        let mut acc = [[[0.0f32; 4]; J]; 4];
        let (mut r, mut x) = ([0.0f32; 8], [[0.0f32; 8]; 2]);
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
            // A block's scales are read at its first stage and used behind its last, so no product waits for them.
            if !ROW && s % BLOCK_STAGES == 0 {
                (r, x) = scales!(s / BLOCK_STAGES);
            }
            let stage = shared + (4 * (s % STAGES) * stage_words) as u32;
            for step in 0..2 {
                thread::__unroll_config::<0>();
                let half = 8 * step;
                let mut b = [[0u32; 4]; 4];
                for j in 0..J / 2 {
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
                    for j in 0..J {
                        thread::__unroll_config::<0>();
                        let b = [b[j / 2][2 * (j % 2)], b[j / 2][2 * (j % 2) + 1]];
                        // SAFETY: the whole warp is converged, both operands in the instruction's fragment layout.
                        sum[m][j] = unsafe { mma_m16n8k32_s32_s8(sum[m][j], a, b) };
                    }
                }
            }
            if !ROW && s % BLOCK_STAGES == BLOCK_STAGES - 1 {
                let mut off = [0.0f32; 8];
                for i in 0..8 {
                    thread::__unroll_config::<0>();
                    off[i] = mul_rn_f32(-BIAS, r[i]);
                }
                for m in 0..4 {
                    thread::__unroll_config::<0>();
                    for j in 0..J {
                        thread::__unroll_config::<0>();
                        for i in 0..4 {
                            thread::__unroll_config::<0>();
                            let h = 2 * m + i / 2;
                            let v = f32::from_bits(sum[m][j][i] as u32);
                            let v = fma_rn_f32(v, r[h], off[h]);
                            acc[m][j][i] =
                                fma_rn_f32(v, x[j / 4][2 * (j % 4) + i % 2], acc[m][j][i]);
                            sum[m][j][i] = start;
                        }
                    }
                }
            }
        }
        if ROW {
            (r, x) = scales!(0);
        }
        for m in 0..4 {
            thread::__unroll_config::<0>();
            for j in 0..J {
                thread::__unroll_config::<0>();
                for i in 0..4 {
                    thread::__unroll_config::<0>();
                    let v = if ROW {
                        let v = mul_rn_f32(sum[m][j][i] as f32, r[2 * m + i / 2]);
                        mul_rn_f32(v, x[j / 4][2 * (j % 4) + i % 2])
                    } else {
                        acc[m][j][i]
                    };
                    let row = row0 + wr + 16 * m + g + 8 * (i / 2);
                    let col = col0 + wc + 8 * j + 2 * t + i % 2;
                    if row < o.rows && col < o.n {
                        // SAFETY: a live cell, inside `y`, and this lane alone holds it.
                        unsafe { *y.get_unchecked_mut(col * o.rows + row) = v };
                    }
                }
            }
        }
    }

    macro_rules! wide_entries {
        (writes { $($write:ident: $R:ty, $bb:literal;)* }
         products { $($gemm:ident: $J:literal, $row:literal, $words:literal, $per_sm:literal;)* }) => {
            $(const _: () = assert!(<$R as TwinRow>::BB == $bb);)*

            #[allow(
                dead_code,
                reason = "#[cuda_module] derives an `_unchecked` launcher per entry that no caller uses"
            )]
            #[cuda_module]
            mod int8_wide_kernels {
                use super::*;

                $(
                    /// The matrix's wide int8 planes ([`write_body`]).
                    #[kernel]
                    #[launch_bounds(256)]
                    #[launch_contract(
                        domain = 1,
                        block = (256, 1, 1),
                        requires = (
                            halves >= 2,
                            k >= 256,
                            8 * w.len() >= halves * $bb,
                            q.len() >= 32 * halves
                        )
                    )]
                    #[allow(
                        clippy::too_many_arguments,
                        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
                    )]
                    pub fn $write(
                        w: &[u32],
                        halves: u32,
                        k: u32,
                        mode: u32,
                        mut p: DisjointSlice<f32>,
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
                        let dims = (halves as usize, k as usize, mode);
                        // SAFETY: the launch contract, and the planes' lengths, which the launcher checks; `SH` is the
                        // block's.
                        unsafe { write_body::<$R>(t, w, dims, &mut p, &mut q, &mut s, sh) }
                    }
                )*

                /// The columns' codes and scales, a warp a column: lane `l` holds values `8l .. 8l + 8` of each 256. With
                /// `by_row` the column has one scale, of a first pass over it.
                #[kernel]
                #[launch_bounds(256)]
                #[launch_contract(
                    domain = 1,
                    block = (256, 1, 1),
                    requires = (
                        n >= 1,
                        k >= 256,
                        x.len() >= n * k,
                        4 * xq.len() >= n * k
                    )
                )]
                pub fn int8_wide_columns(
                    x: &[f32],
                    n: u32,
                    k: u32,
                    by_row: u32,
                    mut xq: DisjointSlice<u32>,
                    mut d: DisjointSlice<f32>,
                    fault: FaultSink,
                ) {
                    let (c, lane) = (thread::index_1d().get() / 32, warp::lane_id() as usize);
                    if c >= n as usize {
                        return; // warp-uniform: one warp a column
                    }
                    let (k, by_row) = (k as usize, by_row != 0);
                    let blocks = k / 256;
                    let values = |b: usize| {
                        let at = c * k + 256 * b + LANE * lane;
                        // SAFETY: eight values of column `c < n`'s block `b < k / 256`, 16-byte aligned from an aligned
                        // base, which the launcher checks.
                        unsafe {
                            [
                                (*x.as_ptr().add(at).cast::<F32x4>()).0,
                                (*x.as_ptr().add(at + 4).cast::<F32x4>()).0,
                            ]
                        }
                    };
                    let mut column = 0.0f32;
                    if by_row {
                        let mut b = 0;
                        while b < blocks {
                            column = column.max(peak8(values(b)));
                            b += 1;
                        }
                        column = warp_max(column);
                    }
                    let mut refused = false;
                    let mut b = 0;
                    while b < blocks {
                        let v = values(b);
                        let amax = if by_row { column } else { warp_max(peak8(v)) };
                        refused |= !amax.is_finite();
                        let (scale, inv) = round::scale(amax);
                        let words = U32x2([round::word(v[0], inv), round::word(v[1], inv)]);
                        // SAFETY: words `2l` and `2l + 1` of the block's 64, an aligned pair, this lane's alone.
                        unsafe {
                            *xq.as_mut_ptr()
                                .add(c * k / 4 + 64 * b + 2 * lane)
                                .cast::<U32x2>() = words;
                        }
                        if lane == 0 && (!by_row || b == 0) {
                            let at = if by_row {
                                col_scale_at(c, 0, 1)
                            } else {
                                col_scale_at(c, b, blocks)
                            };
                            // SAFETY: the plane's own index of (column, scale), this lane's alone; the launcher checks
                            // the plane holds whole runs of 32 columns.
                            unsafe { *d.get_unchecked_mut(at) = scale };
                        }
                        b += 1;
                    }
                    if refused && lane == 0 {
                        fault.raise(FaultSite::QuantColumn);
                    }
                }

                $(
                    /// The product over wide int8 planes ([`gemm_body`]).
                    #[kernel]
                    #[launch_bounds(256, $per_sm)]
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
                        static mut SH: SharedArray<u32, $words, 16> = SharedArray::UNINIT;
                        const { assert!(STAGES * (SIDE + 32 * $J) * LINE == $words) };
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
                        // SAFETY: the launch contract, and the scale planes' lengths, which the launcher checks; `SH` is
                        // the block's.
                        unsafe { gemm_body::<$J, $row>(o, &mut y, sh) }
                    }
                )*
            }
        };
    }

    wide_entries! {
        writes {
            int8_wide_q4k: Q4k, 144;
            int8_wide_q5k: Q5k, 176;
            int8_wide_q6k: Q6k, 210;
            int8_wide_iq4xs: Iq4Xs, 136;
            int8_wide_iq3s: Iq3S, 110;
        }
        // The last number is the blocks an SM holds, which shares its 65,536 registers out: 128 a thread for two blocks.
        // A lane keeps 64 i32 sums in a tile of 128 columns and 128 in one of 256, and a closing product an f32 beside
        // each, so only the first of the row's forms fits two.
        products {
            int8_wide_gemm_block: 4, false, 12288, 1;
            int8_wide_gemm_row: 4, true, 12288, 2;
            int8_wide_gemm_row_c256: 8, true, 18432, 1;
        }
    }

    pub(super) struct Kernels {
        module: int8_wide_kernels::LoadedModule,
    }

    /// Whether every one of `at` is 16-byte aligned, as the vector loads and the copies want.
    fn aligned(what: &'static str, at: &[u64]) -> Result<(), GpuError> {
        if at.iter().all(|a| a.is_multiple_of(16)) {
            Ok(())
        } else {
            Err(GpuError::state(what, "planes at a 16-byte address"))
        }
    }

    impl Kernels {
        /// Load this module's device bundle into `ctx`. Load-time only.
        pub(super) fn load(ctx: &Arc<CudaContext>) -> Result<Kernels, GpuError> {
            // SAFETY: this crate owns the embedded device bundle produced for the module above; the launchers check its
            // launch contracts.
            let module = unsafe { crate::shared_module!(int8_wide_kernels, ctx)? };
            Ok(Kernels { module })
        }

        /// The planes of the `rows × k` matrix `w` into `slot`, by way of `peaks` under a row's scale.
        pub(super) fn enqueue_write(
            &self,
            gpu: &Gpu,
            (ty, w): (GgmlType, &DeviceTensor<u32>),
            (rows, k, rule): (usize, usize, WideRule),
            peaks: &mut DeviceBuffer<f32>,
            slot: &mut WideSlot,
        ) -> Result<(), GpuError> {
            const WHAT: &str = "Int8Wide::write";
            // A matrix's bytes are addressed in 32 bits.
            launch_u32(WHAT, "matrix bytes", 4 * w.buf().len())?;
            aligned(WHAT, &[slot.q.cu_deviceptr()])?;
            let modes: &[u32] = match rule {
                WideRule::Block => &[OWN],
                WideRule::Row => &[PEAKS, BY_ROW],
            };
            let room = match rule {
                WideRule::Block => 0,
                WideRule::Row => rows * (k / 256),
            };
            if slot.s.len() < rows.next_multiple_of(SIDE) * rule.scales(k) || peaks.len() < room {
                return Err(GpuError::shape(
                    WHAT,
                    format!("{} scales and {} peaks", slot.s.len(), peaks.len()),
                ));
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
                    for &mode in modes {
                        self.module.$entry(
                            gpu.stream(),
                            &prep,
                            w.buf(),
                            halves,
                            k,
                            mode,
                            peaks,
                            &mut slot.q,
                            &mut slot.s,
                        )?;
                    }
                }};
            }
            match ty {
                GgmlType::Q4_K => launch!(prepare_int8_wide_q4k, int8_wide_q4k),
                GgmlType::Q5_K => launch!(prepare_int8_wide_q5k, int8_wide_q5k),
                GgmlType::Q6_K => launch!(prepare_int8_wide_q6k, int8_wide_q6k),
                GgmlType::IQ4_XS => launch!(prepare_int8_wide_iq4xs, int8_wide_iq4xs),
                GgmlType::IQ3_S => launch!(prepare_int8_wide_iq3s, int8_wide_iq3s),
                ty => {
                    return Err(GpuError::shape(
                        WHAT,
                        format!("{ty}: a type with no wide int8 twin"),
                    ));
                }
            }
            Ok(())
        }

        /// The first `n` columns of `x` into the codes `xq` and the scales `d`.
        pub(super) fn enqueue_columns(
            &self,
            stream: &CudaStream,
            (x, n, k, rule): (&DeviceBuffer<f32>, usize, usize, WideRule),
            (xq, d): (&mut DeviceBuffer<u32>, &mut DeviceBuffer<f32>),
            fault: FaultSink,
        ) -> Result<(), GpuError> {
            const WHAT: &str = "Int8Wide::columns";
            aligned(WHAT, &[x.cu_deviceptr(), xq.cu_deviceptr()])?;
            if d.len() < n.next_multiple_of(2 * SIDE) * rule.scales(k) {
                return Err(GpuError::shape(WHAT, format!("{} scales", d.len())));
            }
            let blocks = launch_u32(WHAT, "blocks", n.div_ceil(THREADS / 32))?;
            let prep = self.module.prepare_int8_wide_columns(LaunchConfig1D::new(
                blocks,
                THREADS as u32,
                0,
            ))?;
            self.module.int8_wide_columns(
                stream,
                &prep,
                x,
                launch_u32(WHAT, "n", n)?,
                launch_u32(WHAT, "k", k)?,
                u32::from(rule == WideRule::Row),
                xq,
                d,
                fault,
            )?;
            Ok(())
        }

        /// The product of `slot`'s planes and the first `n` columns of (`xq`, `d`), in tiles of `tile` columns.
        pub(super) fn enqueue_gemm(
            &self,
            stream: &CudaStream,
            (rule, tile): (WideRule, usize),
            (slot, xq, d): (&WideSlot, &DeviceBuffer<u32>, &DeviceBuffer<f32>),
            (rows, k, n): (usize, usize, usize),
            y: &mut DeviceBuffer<f32>,
        ) -> Result<(), GpuError> {
            const WHAT: &str = "Int8Wide::gemm";
            let (q, s) = (&slot.q, &slot.s);
            aligned(
                WHAT,
                &[
                    q.cu_deviceptr(),
                    s.cu_deviceptr(),
                    xq.cu_deviceptr(),
                    d.cu_deviceptr(),
                ],
            )?;
            let scales = rule.scales(k);
            if s.len() < rows.next_multiple_of(SIDE) * scales
                || d.len() < n.next_multiple_of(2 * SIDE) * scales
            {
                return Err(GpuError::shape(
                    WHAT,
                    format!("{} row scales and {} column scales", s.len(), d.len()),
                ));
            }
            let grid = launch_u32(WHAT, "grid", rows.div_ceil(SIDE) * n.div_ceil(tile.max(1)))?;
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
                        .$entry(stream, &prep, q, s, xq, d, rows, k, n, y)?;
                }};
            }
            match (rule, tile) {
                (WideRule::Block, 128) => {
                    launch!(prepare_int8_wide_gemm_block, int8_wide_gemm_block)
                }
                (WideRule::Row, 128) => launch!(prepare_int8_wide_gemm_row, int8_wide_gemm_row),
                (WideRule::Row, 256) => {
                    launch!(prepare_int8_wide_gemm_row_c256, int8_wide_gemm_row_c256)
                }
                (rule, tile) => {
                    return Err(GpuError::shape(
                        WHAT,
                        format!("a tile of {tile} columns under {rule:?}: 128, or 256 under Row"),
                    ));
                }
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::wide_round as round;
    use super::{BIAS, col_scale_at, row_scale_at};

    /// A wide scale has 22 significant bits and is a 127th of the magnitude or the next such value over it, so no code
    /// passes 127 and a value is off by at most half a scale; a block of zeros has a finite scale; a magnitude that is not
    /// finite has a NaN one. Mutants: the two low bits kept, 128 for 127, the bias left out of the code.
    #[test]
    fn a_wide_scale_covers_its_values() {
        for amax in [
            0.0f32,
            1e-38,
            3.1e-5,
            0.999_999_9,
            1.0,
            127.0,
            4.5e7,
            3.4e38,
        ] {
            let (s, inv) = round::scale(amax);
            assert!(s.is_normal() && inv.is_normal(), "{amax:e}: {s:e} {inv:e}");
            assert_eq!(s.to_bits() & 3, 0, "{amax:e}");
            let exact = f64::from(BIAS) * f64::from(s);
            assert!(exact > f64::from(f32::MAX) || f64::from(exact as f32) == exact);
            assert!(f64::from(amax) <= 127.000_1 * f64::from(s), "{amax:e}");
            if amax > 1e-30 {
                assert!(f64::from(amax) >= 126.999 * f64::from(s), "{amax:e}");
            }
            for i in 0..=1000 {
                let v = amax * (i as f32 / 500.0 - 1.0);
                let code = round::word([v, -v, 0.0, amax], inv)
                    .to_le_bytes()
                    .map(|b| b as i8);
                assert_eq!((code[0], code[2]), (-code[1], 0), "{v:e}");
                let off = (f64::from(code[0]) * f64::from(s) - f64::from(v)).abs();
                assert!(off <= 0.500_1 * f64::from(s), "{v:e} under {s:e}");
            }
        }
        assert_eq!(
            round::word([1.0, -1.0, 0.0, 0.5], round::scale(1.0).1),
            0x4000_817f
        );
        for amax in [f32::INFINITY, f32::NAN] {
            // The writers hand a magnitude that is not finite on as an infinity; a NaN is none either.
            assert!(round::scale(amax).0.is_nan());
        }
    }

    /// The scale planes' indices are one to one over whole tiles, and the eight a lane reads are its own rows' and
    /// columns'. Mutants: `row / 8 % 8` by `row / 16`, the pair's bit dropped.
    #[test]
    fn the_scale_planes_have_a_place_a_scale() {
        const BLOCKS: usize = 3;
        for (n, at) in [
            (256, row_scale_at as fn(usize, usize, usize) -> usize),
            (256, col_scale_at),
        ] {
            let mut seen = vec![false; n * BLOCKS];
            for line in 0..n {
                for b in 0..BLOCKS {
                    assert!(!std::mem::replace(&mut seen[at(line, b, BLOCKS)], true));
                }
            }
        }
        for b in 0..BLOCKS {
            for i in 0..8 {
                assert_eq!(
                    row_scale_at(64 + 5 + 8 * i, b, BLOCKS),
                    row_scale_at(64 + 5, b, BLOCKS) + i
                );
                assert_eq!(
                    col_scale_at(96 + 6 + 8 * (i / 2) + i % 2, b, BLOCKS),
                    col_scale_at(96 + 6, b, BLOCKS) + i
                );
            }
            assert!(row_scale_at(69, b, BLOCKS).is_multiple_of(8));
            assert!(col_scale_at(102, b, BLOCKS).is_multiple_of(8));
        }
    }

    /// The card's planes of every type hold the file's values to half a scale, the scale the least of its run; a product
    /// is [`super::Int8Planes::cell`] bit for bit under both rules, in tiles of 128 and of 256 columns, over one column
    /// and over widths at each side of a tile's, and writes no cell past its columns; a matrix written in another's place
    /// takes nothing of it. A column with a value that is not finite raises `QuantColumn`, its outputs are NaN and the
    /// others keep their bits. Mutants: a clamp of `x_at` left out, `col < o.n` dropped from the store, the last block's
    /// close skipped, the scales read at the block's last stage of the block before.
    #[cfg(bloomery_nvfp4_mma)]
    #[test]
    #[ignore = "needs a card with the native tensor-core products"]
    fn hw_a_wide_product_is_its_rule_at_every_width() -> Result<(), crate::GpuError> {
        use super::super::tests::stack;
        use super::{Int8Wide, WideRule};
        use crate::FaultSite;
        use cuda_core::DeviceBuffer;
        use gguf::GgmlType;
        const ROWS: usize = 200;
        const K: usize = 512;
        const COLS: usize = 300;
        const SPARE: f32 = 7.5;
        let types: [(GgmlType, usize, &[usize]); 5] = [
            (GgmlType::Q4_K, 144, &[0, 2]),
            (GgmlType::Q5_K, 176, &[0, 2]),
            (GgmlType::IQ4_XS, 136, &[0]),
            (GgmlType::IQ3_S, 110, &[0]),
            (GgmlType::Q6_K, 210, &[208]),
        ];
        let gpu = crate::Gpu::new()?;
        let (stream, sink) = (gpu.stream(), gpu.unlabelled_sink());
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut x: Vec<f32> = (0..COLS * K)
            .map(|i| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let v = (state >> 40) as f32 / 8_388_608.0 - 1.0;
                if i % 769 == 5 { 50.0 * v } else { v }
            })
            .collect();
        let good = DeviceBuffer::from_host(stream, &x)?;
        x[3 * K + 300] = f32::INFINITY;
        x[130 * K] = f32::NAN;
        let bad = DeviceBuffer::from_host(stream, &x)?;
        for (rule, tiles) in [
            (WideRule::Block, &[128usize][..]),
            (WideRule::Row, &[128, 256]),
        ] {
            let run = K / rule.scales(K);
            let mut twin = Int8Wide::new(&gpu, 2, (ROWS, K), COLS, rule)?;
            twin.columns(stream, &good, COLS, sink)?;
            let mut y = DeviceBuffer::<f32>::zeroed(stream, COLS * ROWS + 64)?;
            assert!(
                twin.gemm(stream, 1, 128, &mut y).is_err(),
                "an unwritten place"
            );
            for (ty, bb, d_at) in types {
                let (words, want) = stack(ty, bb, ROWS * K / 256, d_at);
                let w = crate::DeviceTensor::upload(stream, &words, 1, words.len())?;
                twin.write(&gpu, 0, (ty, &w))?;
                let p = twin.planes(stream, 0)?;
                for (r, want) in want.as_chunks::<K>().0.iter().enumerate() {
                    for (b, (want, got)) in
                        (want.chunks_exact(run).zip(p.row(r).chunks_exact(run))).enumerate()
                    {
                        let s = f64::from(p.scale(r, b));
                        let amax = want.iter().fold(0.0f64, |m, v| m.max(f64::from(v.abs())));
                        assert!(
                            amax <= 127.001 * s && amax >= 126.999 * s,
                            "{ty} row {r}: {s:e} for {amax:e}"
                        );
                        for (got, want) in got.iter().zip(want) {
                            let off = (got - f64::from(*want)).abs();
                            assert!(off <= 0.501 * s, "{ty} row {r}: {got:e} for {want:e}");
                        }
                    }
                }
            }
            let p = twin.planes(stream, 0)?;
            let rule_cells: Vec<u32> = (0..COLS * ROWS)
                .map(|i| p.cell(i % ROWS, i / ROWS).to_bits())
                .collect();
            for &tile in tiles {
                for n in [1usize, 127, 129, 256, COLS] {
                    let what = format!("{rule:?}, {n} columns in tiles of {tile}");
                    let mut y = DeviceBuffer::from_host(stream, &vec![SPARE; COLS * ROWS + 64])?;
                    twin.columns(stream, &good, n, sink)?;
                    twin.gemm(stream, 0, tile, &mut y)?;
                    let got = y.to_host_vec(stream)?;
                    for (i, (got, want)) in got.iter().zip(&rule_cells).take(n * ROWS).enumerate() {
                        let at = (i % ROWS, i / ROWS);
                        assert_eq!(got.to_bits(), *want, "{what}: cell {at:?}");
                    }
                    assert!(
                        got[n * ROWS..].iter().all(|v| *v == SPARE),
                        "{what}: a cell past the last column"
                    );
                }
                assert_eq!(gpu.take_fault()?, None, "{rule:?}");
                twin.columns(stream, &bad, COLS, sink)?;
                twin.gemm(stream, 0, tile, &mut y)?;
                let fault = gpu.take_fault()?.expect("a refused column");
                assert_eq!(fault.code, FaultSite::QuantColumn as u32);
                for (i, (got, want)) in y.to_host_vec(stream)?.iter().zip(&rule_cells).enumerate() {
                    let (r, c) = (i % ROWS, i / ROWS);
                    if c == 3 || c == 130 {
                        assert!(got.is_nan(), "{rule:?} row {r} of the refused column {c}");
                    } else {
                        assert_eq!(
                            got.to_bits(),
                            *want,
                            "{rule:?} row {r} column {c} beside them"
                        );
                    }
                }
            }
            let w = crate::DeviceTensor::upload(stream, &[0u32; 36], 1, 36)?;
            assert!(twin.write(&gpu, 0, (GgmlType::Q8_0, &w)).is_err());
            twin.columns(stream, &good, COLS, sink)?;
            assert!(twin.gemm(stream, 0, 128, &mut y).is_err(), "a failed write");
            assert!(twin.gemm(stream, 0, 192, &mut y).is_err(), "a tile of 192");
        }
        assert!(Int8Wide::new(&gpu, 1, (128, 200), 128, WideRule::Block).is_err());
        assert!(Int8Wide::new(&gpu, 1, (128, 133_376), 128, WideRule::Row).is_err());
        Ok(())
    }
}
