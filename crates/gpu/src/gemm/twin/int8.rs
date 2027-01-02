//! The int8 twin of a low-bit matrix, made on the card from the file's bytes, and the product over it.
//!
//! [`RUN`] consecutive values of a row, a file super-block, take one f32 scale, a 127th of their largest magnitude, and
//! each value the nearest of the 255 codes of it ([`round`]). The rows a product multiplies take the same form, a scale a
//! [`RUN`] values of each ([`Int8Twin::columns`], [`MmaForm::Int8`]). So the products of a run's eight steps chain in the
//! tensor cores' i32 accumulators and two fused multiply-adds close it: the product runs at the MXFP8 tile's rate, over
//! codes five times nearer the file's values.
//!
//! One scale a run is weak where one value stands far over the rest: such blocks are counted as they are made, a matrix's
//! and the rows' ([`Int8Twin::take_outliers`]).
//!
//! Planes of a `rows × k` matrix, `b = k / RUN`:
//! - the codes, `k / 4` words a row, in value order;
//! - the scales, `b` a row, whole tiles of rows, where [`row_scale_at`] puts them; the columns' are at [`col_scale_at`].

#[cfg(bloomery_nvfp4_mma)]
pub(crate) mod columns;
#[cfg(any(bloomery_nvfp4_mma, test))]
mod round;
#[cfg(test)]
mod tests;
#[cfg(bloomery_nvfp4_mma)]
mod tile;
#[cfg(bloomery_nvfp4_mma)]
mod turn;
#[cfg(bloomery_nvfp4_mma)]
mod write;
#[cfg(bloomery_nvfp4_mma)]
pub(crate) use turn::RUNS;

use crate::fault::FaultSink;
use crate::gemm::{GemmAct32, MmaForm, ProductOut};
use crate::tensor::DeviceTensor;
use crate::{Gpu, GpuError};
use cuda_core::{CudaStream, DeviceBuffer};
use gguf::GgmlType;
use model::placement::kernels::TwinForm;
use std::cell::RefCell;

/// Values a scale covers, of a weight row and of a column.
pub(crate) const RUN: usize = model::placement::kernels::INT8_RUN as usize;
/// Rows and columns of a tile.
pub(crate) const SIDE: usize = 128;
const _: () = assert!(SIDE == model::placement::kernels::INT8_TILE as usize);

/// An f32 whose last place is one: an MMA that starts from its bits leaves the f32 `BIAS + sum` for `|sum| < 2^22`, which
/// the products of a run, `RUN · 127 · 127 = 4,129,024` at most, stay under.
const BIAS: f32 = 12_582_912.0;
const BIAS_BITS: i32 = 0x4b40_0000;
const _: () = {
    let sum = (RUN * 127 * 127) as i32;
    assert!(f32::from_bits((BIAS_BITS + sum) as u32) == BIAS + sum as f32);
    assert!(f32::from_bits((BIAS_BITS - sum) as u32) == BIAS - sum as f32);
};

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

/// Scales the planes of `lines` rows or columns of `k` values hold, as the plan counts them ([`TwinForm::scales`]): a tile
/// reads those of all its lines, the last one's too.
pub(crate) const fn scales(lines: usize, k: usize) -> usize {
    TwinForm::Int8.scales(lines as u64, k as u64) as usize
}

struct Slot {
    q: DeviceBuffer<u32>,
    s: DeviceBuffer<f32>,
}

/// What [`Int8Twin::take_outliers`] reads.
struct Counted {
    /// Blocks over the rule's ratio since the load, the matrices' and the rows', each modulo 2^32.
    words: DeviceBuffer<u32>,
    /// Those taken so far.
    seen: [u32; 2],
    /// The blocks made since the last take, the matrices' and the rows'.
    made: [u64; 2],
}

/// The int8 blocks a call made and how many of them one value stands so far over that the block is off by more than
/// its MXFP8 form would be (`round::over`): `[over, made]`, of the matrices and of the rows they multiply.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Outliers {
    pub weights: [u64; 2],
    pub rows: [u64; 2],
}

/// The order a tile's blocks walk their stages in ([`Int8Twin::set_walk`]). Every cell has the same bits in both.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Int8Walk {
    /// A stage's copies, then its products, then its run's close: what every load runs.
    #[default]
    Staged,
    /// Every other work of a stage between products, the last four of them held over the next barrier: a bench's alone
    /// until it is timed.
    Held,
}

/// Slots of int8 planes, which matrices take turns in.
pub(crate) struct Int8Twin {
    #[cfg(bloomery_nvfp4_mma)]
    write: write::Kernels,
    #[cfg(bloomery_nvfp4_mma)]
    columns: columns::Kernels,
    #[cfg(bloomery_nvfp4_mma)]
    tile: tile::Kernels,
    #[cfg(bloomery_nvfp4_mma)]
    walk: Int8Walk,
    slots: Vec<Slot>,
    counted: RefCell<Counted>,
}

/// Rows of values an int8 matrix is made of ([`Int8Twin::write_values`]).
#[derive(Clone, Copy)]
pub enum ValueRows<'a> {
    /// BF16 values, two a word.
    Bf16(&'a DeviceTensor<u32>),
    F32(&'a DeviceTensor<f32>),
}

impl ValueRows<'_> {
    pub(crate) fn rows(self) -> usize {
        match self {
            ValueRows::Bf16(w) => w.rows(),
            ValueRows::F32(w) => w.rows(),
        }
    }

    /// Values a row.
    pub(crate) fn k(self) -> usize {
        match self {
            ValueRows::Bf16(w) => 2 * w.cols(),
            ValueRows::F32(w) => w.cols(),
        }
    }
}

/// A matrix's planes in a slot: `rows` rows of `k` values.
#[derive(Clone, Copy)]
pub(crate) struct Int8Planes<'a> {
    slot: &'a Slot,
    rows: usize,
    k: usize,
}

#[cfg(not(bloomery_nvfp4_mma))]
pub(super) const NATIVE: &str = "a build with the native tensor-core products";

impl Int8Twin {
    /// A slot of each of `slots`, the values and the scales it has room for. Load-time only. Refused by name: a build
    /// without the native tensor-core products, and a slot of no whole super-blocks.
    pub(crate) fn new(gpu: &Gpu, slots: &[(usize, usize)]) -> Result<Int8Twin, GpuError> {
        const WHAT: &str = "Int8Twin::new";
        if let Some((values, _)) = (slots.iter())
            .find(|(values, s)| *values == 0 || *s == 0 || !values.is_multiple_of(RUN))
        {
            return Err(GpuError::shape(
                WHAT,
                format!("a slot of {values} values: whole super-blocks wanted"),
            ));
        }
        #[cfg(not(bloomery_nvfp4_mma))]
        {
            let _ = gpu;
            Err(GpuError::state(WHAT, NATIVE))
        }
        #[cfg(bloomery_nvfp4_mma)]
        {
            let stream = gpu.stream();
            let slots = (slots.iter())
                .map(|&(values, scales)| {
                    Ok(Slot {
                        q: DeviceBuffer::zeroed(stream, values / 4)?,
                        s: DeviceBuffer::zeroed(stream, scales)?,
                    })
                })
                .collect::<Result<_, GpuError>>()?;
            Ok(Int8Twin {
                write: write::Kernels::load(gpu.context())?,
                columns: columns::Kernels::load(gpu.context())?,
                tile: tile::Kernels::load(gpu.context())?,
                walk: Int8Walk::default(),
                slots,
                counted: RefCell::new(Counted {
                    words: DeviceBuffer::zeroed(stream, 2)?,
                    seen: [0; 2],
                    made: [0; 2],
                }),
            })
        }
    }

    /// The walk of every product from here on.
    #[cfg(bloomery_nvfp4_mma)]
    pub(crate) fn set_walk(&mut self, walk: Int8Walk) {
        self.walk = walk;
    }

    /// Device bytes of the slots and of the counters beside them ([`TwinForm::once_bytes`]).
    #[must_use]
    pub(crate) fn bytes(&self) -> usize {
        let slots = self.slots.iter();
        let slots: usize = slots.map(|s| s.q.num_bytes() + s.s.num_bytes()).sum();
        slots + self.counted.borrow().words.num_bytes()
    }

    /// Write the planes of the `rows × k` matrix `w` of type `ty` into slot `at`: one launch on the engine stream, no
    /// allocation, no wait. A block with a value that is not finite has a NaN scale, so every output of its row is NaN.
    pub(crate) fn write(
        &mut self,
        gpu: &Gpu,
        at: usize,
        (ty, w): (GgmlType, &DeviceTensor<u32>),
        (rows, k): (usize, usize),
    ) -> Result<(), GpuError> {
        const WHAT: &str = "Int8Twin::write";
        let slots = self.slots.len();
        let slot = (self.slots.get_mut(at))
            .ok_or_else(|| GpuError::shape(WHAT, format!("slot {at} of {slots}")))?;
        fits(WHAT, slot, (rows, k))?;
        #[cfg(bloomery_nvfp4_mma)]
        {
            let counted = self.counted.get_mut();
            self.write
                .enqueue(gpu, (ty, w), (rows, k), slot, &mut counted.words)?;
            counted.made[0] += (rows * k / RUN) as u64;
            Ok(())
        }
        #[cfg(not(bloomery_nvfp4_mma))]
        {
            let _ = (gpu, ty, w);
            Err(GpuError::state(WHAT, NATIVE))
        }
    }

    /// Write the planes of `of`'s matrices into slot `at`, the rows of each below the last's: a launch each on the engine
    /// stream, no allocation, no wait. What they hold is [`Int8Twin::write`]'s of the same values. Refused by name:
    /// matrices of two widths, and more rows than the slot holds.
    pub(crate) fn write_values(
        &mut self,
        gpu: &Gpu,
        at: usize,
        of: &[ValueRows<'_>],
    ) -> Result<(), GpuError> {
        const WHAT: &str = "Int8Twin::write_values";
        let slots = self.slots.len();
        let slot = (self.slots.get_mut(at))
            .ok_or_else(|| GpuError::shape(WHAT, format!("slot {at} of {slots}")))?;
        let k = of.first().map_or(0, |w| w.k());
        if of.iter().any(|w| w.k() != k || w.rows() == 0) {
            return Err(GpuError::shape(WHAT, "matrices of one width, rows in each"));
        }
        let rows: usize = of.iter().map(|w| w.rows()).sum();
        fits(WHAT, slot, (rows, k))?;
        #[cfg(bloomery_nvfp4_mma)]
        {
            let counted = self.counted.get_mut();
            let mut row0 = 0;
            for &w in of {
                self.write
                    .enqueue_values(gpu, w, (row0, k), slot, &mut counted.words)?;
                row0 += w.rows();
            }
            counted.made[0] += (rows * k / RUN) as u64;
            Ok(())
        }
        #[cfg(not(bloomery_nvfp4_mma))]
        {
            let _ = gpu;
            Err(GpuError::state(WHAT, NATIVE))
        }
    }

    /// `launch` with the two counters, for a launch of the caller's that writes `blocks` runs of rows itself and counts the
    /// outliers' among them in word 1 ([`columns::put_runs`]).
    #[cfg(bloomery_nvfp4_mma)]
    pub(crate) fn counting(
        &self,
        blocks: usize,
        launch: impl FnOnce(&mut DeviceBuffer<u32>) -> Result<(), GpuError>,
    ) -> Result<(), GpuError> {
        let mut counted = self.counted.borrow_mut();
        launch(&mut counted.words)?;
        counted.made[1] += blocks as u64;
        Ok(())
    }

    /// The product of `w` and the `n` columns whose codes and scales' bits are (`xq`, `d`), in `parts` equal parts of the
    /// lines' runs: cell `p · n · rows + c · rows + r` of `y` is the sum of row `r` and column `c` over part `p`, by the
    /// rule a whole product sums all of them ([`Int8Host::part`]).
    #[cfg(bloomery_nvfp4_mma)]
    pub(crate) fn gemm_parts(
        &self,
        stream: &CudaStream,
        w: Int8Planes<'_>,
        (xq, d, n): (&DeviceBuffer<u32>, &DeviceBuffer<u32>, usize),
        parts: usize,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let (q, s) = (&w.slot.q, &w.slot.s);
        let of = (w.rows, w.k, n);
        (self.tile).enqueue_parts((stream, self.walk), (q, s), (xq, d), of, parts, y)
    }

    /// Slot `at`'s planes as `rows` rows of `k` values, as the last [`Int8Twin::write`] left them.
    pub(crate) fn planes(
        &self,
        at: usize,
        (rows, k): (usize, usize),
    ) -> Result<Int8Planes<'_>, GpuError> {
        const WHAT: &str = "Int8Twin::planes";
        let slot = (self.slots.get(at))
            .ok_or_else(|| GpuError::shape(WHAT, format!("slot {at} of {}", self.slots.len())))?;
        fits(WHAT, slot, (rows, k))?;
        Ok(Int8Planes { slot, rows, k })
    }

    /// The [`MmaForm::Int8`] form of the first `n` columns of the f32 rows `x` into `act`, made with room for it: one
    /// launch. A block with a value that is not finite has a NaN scale and raises [`FaultSite::QuantColumn`] into `fault`.
    ///
    /// [`FaultSite::QuantColumn`]: crate::FaultSite::QuantColumn
    pub(crate) fn columns(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<f32>,
        n: usize,
        act: &mut GemmAct32,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        #[cfg(bloomery_nvfp4_mma)]
        {
            let blocks = (n * act.k() / RUN) as u64;
            let mut counted = self.counted.borrow_mut();
            self.columns
                .enqueue(stream, (x, n), act, &mut counted.words, fault)?;
            counted.made[1] += blocks;
            Ok(())
        }
        #[cfg(not(bloomery_nvfp4_mma))]
        {
            let _ = (stream, x, n, act, fault);
            Err(GpuError::state("Int8Twin::columns", NATIVE))
        }
    }

    /// `y[c · rows + r]` the product of row `r` of `w` and column `c` of the first `n` of `x`, by their form in `act`:
    /// false, with nothing launched, where `act` holds no such form of them. A cell's bits are its row's and its column's
    /// alone, whatever `n`.
    pub(crate) fn gemm(
        &self,
        stream: &CudaStream,
        w: Int8Planes<'_>,
        (x, n, act): (&DeviceBuffer<f32>, usize, &GemmAct32),
        y: ProductOut<'_>,
    ) -> Result<bool, GpuError> {
        const WHAT: &str = "Int8Twin::gemm";
        if act.k() != w.k {
            return Err(GpuError::shape(
                WHAT,
                format!("columns of {} values under rows of {}", act.k(), w.k),
            ));
        }
        let Some(form) = act.form_of(MmaForm::Int8, x, n) else {
            return Ok(false);
        };
        #[cfg(bloomery_nvfp4_mma)]
        {
            self.tile.enqueue(
                (stream, self.walk),
                (&w.slot.q, &w.slot.s),
                (&form.words, &form.scales),
                (w.rows, w.k, n),
                y,
            )?;
            Ok(true)
        }
        #[cfg(not(bloomery_nvfp4_mma))]
        {
            let _ = (stream, form, w.rows, y);
            Err(GpuError::state(WHAT, NATIVE))
        }
    }

    /// The blocks made since the last call of this and the outliers' among them; `None`, with nothing read, where none was
    /// made. It waits for the card.
    pub(crate) fn take_outliers(&self, stream: &CudaStream) -> Result<Option<Outliers>, GpuError> {
        let mut counted = self.counted.borrow_mut();
        let [weights, rows] = counted.made;
        if weights + rows == 0 {
            return Ok(None);
        }
        let now = counted.words.to_host_vec(stream)?;
        let over = [0, 1].map(|i| u64::from(now[i].wrapping_sub(counted.seen[i])));
        counted.seen = [now[0], now[1]];
        counted.made = [0; 2];
        Ok(Some(Outliers {
            weights: [over[0], weights],
            rows: [over[1], rows],
        }))
    }
}

impl Int8Planes<'_> {
    /// The matrix's rows and the values of each.
    pub(crate) fn dims(self) -> (usize, usize) {
        (self.rows, self.k)
    }
}

/// A `rows × k` matrix in `slot`, refused by name past its room and at a width of no whole super-blocks.
fn fits(what: &'static str, slot: &Slot, (rows, k): (usize, usize)) -> Result<(), GpuError> {
    let whole = rows > 0 && k > 0 && k.is_multiple_of(RUN);
    if whole && rows * k / 4 <= slot.q.len() && scales(rows, k) <= slot.s.len() {
        return Ok(());
    }
    Err(GpuError::shape(
        what,
        format!(
            "{rows} rows of {k} values in a slot of {} and {} scales",
            4 * slot.q.len(),
            slot.s.len()
        ),
    ))
}

/// A matrix's int8 planes and its columns' on the host, for a check of a product against the rule.
pub struct Int8Host {
    q: Vec<u32>,
    s: Vec<f32>,
    xq: Vec<u32>,
    d: Vec<f32>,
    k: usize,
}

impl Int8Host {
    /// The int8 form of `v`, whole runs of 256 values, by the writers' rule on the host: the codes, and a scale a run.
    /// Refused by name on a build without the native tensor-core products, which has no writer.
    pub fn rule(v: &[f32]) -> Result<(Vec<i8>, Vec<f32>), GpuError> {
        #[cfg(bloomery_nvfp4_mma)]
        {
            let (mut codes, mut scales) = (Vec::with_capacity(v.len()), Vec::new());
            for run in v.as_chunks::<RUN>().0 {
                let finite = run.iter().all(|v| v.is_finite());
                let amax = run.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let (s, inv) = round::scale(if finite { amax } else { f32::INFINITY });
                codes.extend(run.iter().map(|&v| round::code(v, inv) as u8 as i8));
                scales.push(s);
            }
            Ok((codes, scales))
        }
        #[cfg(not(bloomery_nvfp4_mma))]
        {
            let _ = v;
            Err(GpuError::state("Int8Host::rule", NATIVE))
        }
    }

    /// `w`'s planes and `act`'s int8 form on the host. It waits for the card.
    pub(crate) fn of(
        stream: &CudaStream,
        w: Int8Planes<'_>,
        (x, n, act): (&DeviceBuffer<f32>, usize, &GemmAct32),
    ) -> Result<Int8Host, GpuError> {
        let form = act.form_of(MmaForm::Int8, x, n).ok_or(GpuError::state(
            "Int8Host::of",
            "the int8 form of the rows, written before",
        ))?;
        let bits = form.scales.to_host_vec(stream)?;
        Ok(Int8Host {
            q: w.slot.q.to_host_vec(stream)?,
            s: w.slot.s.to_host_vec(stream)?,
            xq: form.words.to_host_vec(stream)?,
            d: bits.into_iter().map(f32::from_bits).collect(),
            k: w.k,
        })
    }

    /// `w`'s planes on the host and the columns whose codes are `xq` and scales `d`, where [`Int8Host::of`]'s form puts
    /// them. It waits for the card.
    pub(crate) fn over(
        stream: &CudaStream,
        w: Int8Planes<'_>,
        (xq, d): (Vec<u32>, Vec<f32>),
    ) -> Result<Int8Host, GpuError> {
        Ok(Int8Host {
            q: w.slot.q.to_host_vec(stream)?,
            s: w.slot.s.to_host_vec(stream)?,
            xq,
            d,
            k: w.k,
        })
    }

    fn line(&self, plane: &[u32], line: usize, scale: impl Fn(usize) -> f32) -> Vec<(i32, f32)> {
        let words = &plane[line * self.k / 4..][..self.k / 4];
        let codes = words.iter().flat_map(|w| w.to_le_bytes());
        codes
            .enumerate()
            .map(|(i, b)| (i32::from(b as i8), scale(i / RUN)))
            .collect()
    }

    fn row(&self, row: usize) -> Vec<(i32, f32)> {
        let blocks = self.k / RUN;
        self.line(&self.q, row, |b| self.s[row_scale_at(row, b, blocks)])
    }

    fn column(&self, col: usize) -> Vec<(i32, f32)> {
        let blocks = self.k / RUN;
        self.line(&self.xq, col, |b| self.d[col_scale_at(col, b, blocks)])
    }

    /// The values row `row`'s codes and scales stand for.
    #[must_use]
    pub fn row_values(&self, row: usize) -> Vec<f64> {
        let line = self.row(row).into_iter();
        line.map(|(c, s)| f64::from(c) * f64::from(s)).collect()
    }

    /// The values column `col`'s codes and scales stand for.
    #[must_use]
    pub fn column_values(&self, col: usize) -> Vec<f64> {
        let line = self.column(col).into_iter();
        line.map(|(c, s)| f64::from(c) * f64::from(s)).collect()
    }

    /// The output the product gives row `row` and column `col`, bit for bit the card's.
    #[must_use]
    pub fn cell(&self, row: usize, col: usize) -> f32 {
        self.part(row, col, (0, 1))
    }

    /// [`Int8Host::cell`] over part `p` of `parts` of the runs alone ([`Int8Twin::gemm_parts`]).
    #[must_use]
    pub fn part(&self, row: usize, col: usize, (p, parts): (usize, usize)) -> f32 {
        let (a, b) = (self.row(row), self.column(col));
        let runs = a.as_chunks::<RUN>().0.iter().zip(b.as_chunks::<RUN>().0);
        let n = self.k / RUN / parts;
        runs.skip(p * n).take(n).fold(0.0f32, |acc, (a, b)| {
            let sum: i32 = a.iter().zip(b).map(|(a, b)| a.0 * b.0).sum();
            let (v, r) = (f32::from_bits((BIAS_BITS + sum) as u32), a[0].1);
            v.mul_add(r, -BIAS * r).mul_add(b[0].1, acc)
        })
    }
}
