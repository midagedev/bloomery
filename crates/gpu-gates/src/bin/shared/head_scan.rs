//! `bench_picks`' probe of a head read in two bits: a Q6_K head's scores from the two high bits of every value, held in
//! planes of their own ([`Planes`]), 656 bytes a row of 2,048 values against the row's 1,680. No engine path launches it.
//!
//! A value of Q6_K is `d * s * (16 h + l - 32)`, `h` its two high bits and `l` its four low ones. The scan takes `l` as
//! 8, the middle of its range, so a value is `8 d s (2 h - 3)` and a sub-block's product over an activation's `x` is
//! `8 d s (sum(2 h x) - 3 sum(x))`: the first sum is four `dp4a`, which start from the second ([`Cols`] holds it). A row
//! would then be scored again from its Q6_K bytes where it is among the best; the probe times the scan alone.
//!
//! A warp reads a row in one 16-byte load a lane. Lane `4 b + 2 g + e` holds bytes `32 g + 16 e ..` of super-block
//! `b`'s 64 high-bit bytes, which are its four sub-blocks `8 g + 2 k + e`, `k` the bit pair (`dequant_row`'s order), and
//! the activation's q8 words lie in that order too, four loads of 16 bytes a lane for each column.

use bloomery_gpu::cores::half_to_f32;
use bloomery_gpu::fused::Q8ActHost;
use bloomery_gpu::{Gpu, GpuError, check_alignment};
use bloomery_gpu_gates::GateError;
use cuda_core::{CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::dotprod::dp4a_s32;
use cuda_device::vector::U32x4;
use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread, warp};
use cuda_host::cuda_module;

/// Values of a row, the width the planes are laid out for.
pub const K: usize = 2048;
/// Columns a launch takes at most.
pub const COLS: usize = 4;
/// Super-blocks of a row, and the bytes of one in the file.
const SB: usize = K / 256;
const SB_BYTES: usize = 210;
/// Words a row takes in each of [`Planes`]' three.
const ROW: [usize; 3] = [128, 32, 4];
/// Elements a column takes in each of [`Cols`]' three.
const COL: [usize; 3] = [512, 128, 16];

// The entry's launch contract spells these as literals.
const _: () = assert!(ROW[0] == 16 * SB && ROW[1] == 4 * SB && ROW[2] == SB / 2);
const _: () = assert!(COL[0] == K / 4 && COL[1] == K / 16 && COL[2] == K / 128);

/// Bytes a row takes in the planes.
pub const ROW_BYTES: usize = 4 * (ROW[0] + ROW[1] + ROW[2]);

/// A matrix's planes: the high bits, a word of four sub-block scales a lane, and the super-blocks' `d`, two a word.
pub struct Planes<B> {
    codes: B,
    scales: B,
    d: B,
}

/// One to [`COLS`] activation columns in the scan's order: their q8 words, `-3 sum(x)` a sub-block, and the scale of
/// each 128 values.
pub struct Cols<Q, T, D> {
    q: Q,
    t: T,
    d8: D,
    pub m: usize,
}

pub type HostCols = Cols<Vec<u32>, Vec<i32>, Vec<f32>>;
pub type CardCols = Cols<DeviceBuffer<u32>, DeviceBuffer<i32>, DeviceBuffer<f32>>;

/// The lane that holds half `g`, side `e` of super-block `b`.
fn lane_of(b: usize, g: usize, e: usize) -> usize {
    4 * b + 2 * g + e
}

/// The planes of a Q6_K matrix of rows of [`K`] values, `w` its bytes as words.
pub fn planes(w: &[u32]) -> Planes<Vec<u32>> {
    let rows = 4 * w.len() / (SB * SB_BYTES);
    let byte = |at: usize| w[at / 4] >> (8 * (at % 4)) & 0xFF;
    let word = |at: [usize; 4]| (0..4).fold(0, |v, i| v | byte(at[i]) << (8 * i));
    let mut p = Planes {
        codes: vec![0; rows * ROW[0]],
        scales: vec![0; rows * ROW[1]],
        d: vec![0; rows * ROW[2]],
    };
    for row in 0..rows {
        for b in 0..SB {
            let base = (row * SB + b) * SB_BYTES;
            for (g, e) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                let lane = lane_of(b, g, e);
                let run = base + 128 + 32 * g + 16 * e;
                for i in 0..4 {
                    p.codes[row * ROW[0] + 4 * lane + i] =
                        word([0, 1, 2, 3].map(|j| run + 4 * i + j));
                }
                p.scales[row * ROW[1] + lane] =
                    word([0, 1, 2, 3].map(|k| base + 192 + 8 * g + 2 * k + e));
            }
            p.d[row * ROW[2] + b / 2] |=
                (byte(base + 208) | byte(base + 209) << 8) << (16 * (b % 2));
        }
    }
    p
}

/// `w`'s matrix with every value's four low bits at 8: the one whose Q6_K product is the scan's.
pub fn low_bits_at_the_middle(w: &[u32]) -> Vec<u32> {
    let mut out = w.to_vec();
    for (i, v) in out.iter_mut().enumerate() {
        for j in 0..4 {
            if (4 * i + j) % SB_BYTES < 128 {
                *v = *v & !(0xFF << (8 * j)) | 0x88 << (8 * j);
            }
        }
    }
    out
}

/// The first `m` columns of `a`, the q8_1 form of columns of [`K`] values, in the scan's order. `a.q6` holds word `i` of
/// sub-block `s` of super-block `b` at `128 (b / 2) + 32 i + 16 (b % 2) + s` of its column.
pub fn cols(a: &Q8ActHost, m: usize) -> HostCols {
    let mut c = Cols {
        q: vec![0; m * COL[0]],
        t: vec![0; m * COL[1]],
        d8: a.d8[..m * COL[2]].to_vec(),
        m,
    };
    for col in 0..m {
        for b in 0..SB {
            for (g, e) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                let lane = lane_of(b, g, e);
                for k in 0..4 {
                    let mut sum = 0;
                    for i in 0..4 {
                        let s = 8 * g + 2 * k + e;
                        let v = a.q6[col * COL[0] + 128 * (b / 2) + 32 * i + 16 * (b % 2) + s];
                        c.q[col * COL[0] + 128 * k + 4 * lane + i] = v;
                        sum += v
                            .to_le_bytes()
                            .map(|x| i32::from(x as i8))
                            .iter()
                            .sum::<i32>();
                    }
                    c.t[col * COL[1] + 4 * lane + k] = -3 * sum;
                }
            }
        }
    }
    c
}

/// The scan's planes as the entry takes them.
#[derive(Clone, Copy)]
struct Read<'a> {
    codes: &'a [u32],
    scales: &'a [u32],
    d: &'a [u32],
    q: &'a [u32],
    t: &'a [i32],
    d8: &'a [f32],
}

/// Row `row` against `m` columns, one warp: `y[c n_rows + row]`.
///
/// # Safety
///
/// `p` meets `head_scan`'s launch contract for `n_rows` rows and `m` (1..=[`COLS`]) columns, its planes on 16-byte
/// boundaries; `row < n_rows`; all 32 lanes of the warp are here, and no other warp writes row `row`.
#[inline(always)]
unsafe fn scan_row(
    p: Read<'_>,
    row: usize,
    lane: usize,
    n_rows: usize,
    m: usize,
    y: &mut DisjointSlice<f32>,
) {
    macro_rules! wide {
        ($s:expr, $i:expr) => {
            // SAFETY: the element index is a multiple of 4 and its four lie in the plane, by the caller's contract.
            unsafe { (*$s.as_ptr().add($i).cast::<U32x4>()).0 }
        };
    }
    let h = wide!(p.codes, 128 * row + 4 * lane);
    // SAFETY: lane < 32 and row < n_rows keep both inside a row's words.
    let (s, d) = unsafe {
        (
            *p.scales.get_unchecked(32 * row + lane),
            *p.d.get_unchecked(4 * row + (lane >> 3)),
        )
    };
    let d = 8.0 * half_to_f32((d >> (16 * (lane as u32 >> 2 & 1))) as u16);

    let mut t = [[0u32; 4]; COLS];
    macro_rules! sums {
        ($($c:literal)*) => {
            $(
                if m > $c {
                    t[$c] = wide!(p.t, 128 * $c + 4 * lane);
                }
            )*
        };
    }
    sums!(0 1 2 3);

    let mut a = [0i32; COLS];
    macro_rules! pair {
        ($k:literal) => {
            // Twice the bit pair of each of four values: the pair at bits 1 and 2 of its byte, the others masked.
            let v = [
                pair!(@twice $k, h[0]),
                pair!(@twice $k, h[1]),
                pair!(@twice $k, h[2]),
                pair!(@twice $k, h[3]),
            ];
            let sc = ((s << (24 - 8 * $k)) as i32) >> 24;
            pair!(@col $k, v, sc, 0 1 2 3);
        };
        (@twice $k:literal, $w:expr) => {
            $w.rotate_right((2 * $k + 31) % 32) & 0x0606_0606
        };
        (@col $k:literal, $v:ident, $sc:ident, $($c:literal)*) => {
            $(
                if m > $c {
                    let q = wide!(p.q, 512 * $c + 128 * $k + 4 * lane);
                    let t = t[$c][$k] as i32;
                    let t = dp4a_s32($v[0], q[0], t);
                    let t = dp4a_s32($v[1], q[1], t);
                    let t = dp4a_s32($v[2], q[2], t);
                    a[$c] += dp4a_s32($v[3], q[3], t) * $sc;
                }
            )*
        };
    }
    pair!(0);
    pair!(1);
    pair!(2);
    pair!(3);

    macro_rules! store {
        ($($c:literal)*) => {
            $(
                if m > $c {
                    // SAFETY: $c < m and lane >> 1 < 16 keep the block's scale inside the column's.
                    let e = unsafe { *p.d8.get_unchecked(16 * $c + (lane >> 1)) };
                    let v = warp::reduce_sum_f32(a[$c] as f32 * (d * e));
                    if lane == 0 {
                        // SAFETY: $c < m and row < n_rows keep the index inside y; lane 0 of this warp alone writes it.
                        unsafe { *y.get_unchecked_mut($c * n_rows + row) = v };
                    }
                }
            )*
        };
    }
    store!(0 1 2 3);
}

#[cuda_module]
mod scan_kernels {
    use super::*;

    /// `n_rows` rows against `m_cols` (1..=4) columns, `per_warp` rows a warp one after another.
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
            codes.len() >= n_rows * 128,
            scales.len() >= n_rows * 32,
            d.len() >= n_rows * 4,
            q.len() >= m_cols * 512,
            t.len() >= m_cols * 128,
            d8.len() >= m_cols * 16,
            y.len() >= m_cols * n_rows
        )
    )]
    pub fn head_scan(
        codes: &[u32],
        scales: &[u32],
        d: &[u32],
        q: &[u32],
        t: &[i32],
        d8: &[f32],
        n_rows: u32,
        m_cols: u32,
        per_warp: u32,
        mut y: DisjointSlice<f32>,
    ) {
        let i = thread::index_1d().get();
        let (first, lane) = (i / 32 * per_warp as usize, i % 32);
        let p = Read {
            codes,
            scales,
            d,
            q,
            t,
            d8,
        };
        let mut j = 0;
        while j < per_warp as usize && first + j < n_rows as usize {
            // SAFETY: the launch contract is the walk's, `HeadScan::enqueue` checks the columns and the planes'
            // boundaries, the loop keeps the row in range, and warps hold disjoint runs of rows.
            unsafe { scan_row(p, first + j, lane, n_rows as usize, m_cols as usize, &mut y) };
            j += 1;
        }
    }
}

/// The scan's entry, loaded.
pub struct HeadScan(scan_kernels::LoadedModule);

impl HeadScan {
    pub fn load(gpu: &Gpu) -> Result<HeadScan, GateError> {
        // SAFETY: the module is this crate's own `scan_kernels`, built with the binary.
        let m = unsafe { bloomery_gpu::shared_module!(scan_kernels, gpu.context())? };
        Ok(HeadScan(m))
    }

    /// The scan of `w` over `x`'s columns, column by column into `y`, `per_warp` rows a warp.
    pub fn enqueue(
        &self,
        stream: &CudaStream,
        w: &Planes<DeviceBuffer<u32>>,
        x: &CardCols,
        per_warp: usize,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "HeadScan::enqueue";
        let rows = w.codes.len() / ROW[0];
        if !(1..=COLS).contains(&x.m) || !(1..=rows).contains(&per_warp) {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{} columns, {per_warp} rows a warp; 1..={COLS} and 1..={rows}",
                    x.m
                ),
            ));
        }
        check_alignment::<U32x4, _>(WHAT, "codes", &w.codes)?;
        check_alignment::<U32x4, _>(WHAT, "q", &x.q)?;
        check_alignment::<U32x4, _>(WHAT, "t", &x.t)?;
        let u = |n: usize| {
            u32::try_from(n).map_err(|_| GpuError::shape(WHAT, format!("{n} is past u32")))
        };
        let blocks = u(rows.div_ceil(8 * per_warp))?;
        let prep = self
            .0
            .prepare_head_scan(LaunchConfig1D::new(blocks, 256, 0))?;
        self.0.head_scan(
            stream,
            &prep,
            &w.codes,
            &w.scales,
            &w.d,
            &x.q,
            &x.t,
            &x.d8,
            u(rows)?,
            u(x.m)?,
            u(per_warp)?,
            y,
        )?;
        Ok(())
    }
}

impl Planes<Vec<u32>> {
    pub fn upload(&self, stream: &CudaStream) -> Result<Planes<DeviceBuffer<u32>>, GpuError> {
        Ok(Planes {
            codes: DeviceBuffer::from_host(stream, &self.codes)?,
            scales: DeviceBuffer::from_host(stream, &self.scales)?,
            d: DeviceBuffer::from_host(stream, &self.d)?,
        })
    }
}

impl HostCols {
    pub fn upload(&self, stream: &CudaStream) -> Result<CardCols, GpuError> {
        Ok(Cols {
            q: DeviceBuffer::from_host(stream, &self.q)?,
            t: DeviceBuffer::from_host(stream, &self.t)?,
            d8: DeviceBuffer::from_host(stream, &self.d8)?,
            m: self.m,
        })
    }
}
