//! MXFP6 (`GgmlType::MXFP6`: E2M3 values under a power-of-two scale a 32) on
//! the card: the weight's planes, and the gemvs that read them.
//!
//! An E2M3 code `s ee mmm` with two zero bits under its sign, `s 00 ee mmm`,
//! is the E4M3 byte of its value times `2^-6`: the subnormal rows of both
//! formats step by an eighth, and the exponent biases differ by 6. So a code
//! is an E4M3 byte whose bits 5 and 6 are free, and three words of four such
//! bytes hold a fourth word's codes in their free bits.
//!
//! A row is groups of 512 values, 96 words a group in three planes `A`, `B`,
//! `C` of 32. Word `l` of plane `p` holds values `128p + 4l .. + 4` of the
//! group in its own bits, and the free bits of the three words `l` hold values
//! `384 + 4l .. + 4`: byte `i` of that fourth word has bits 0 and 1 in `A`'s
//! bits 5 and 6, bits 2 and 3 in `B`'s, bit 4 in `C`'s bit 5 and bit 7 in
//! `C`'s bit 6. The scales are E8M0 bytes, four to a word, as MXFP8's planes
//! keep them, each the scale its block's E4M3 bytes take.
//!
//! [`Mxfp6Bytes`] unpacks a word as a walk asks for it, so every walk over
//! byte blocks reads the format and a sum is bit for bit the MXFP8 walk's over
//! the same values: the gemvs here (`q8f32`'s MXFP8 entries over these
//! planes), and the prompt's tiles in [`crate::gemm`].

use crate::fault::FaultSink;
use crate::q8f32::{
    ByteBlocks, E4m3GemvArgs, E4m3Scales, E4m3Weight, GemvOut, Mxfp8Bytes, STAGED_COLS,
    STAGED_MAX_COLS, blocks_gemv_ids, blocks_gemv_mcol_staged, blocks_lane_partial_1col,
    blocks_lane_partials_m, check_gemv_geometry, gemv_lane_sums, staged_shared, store_sums,
};
use crate::{GpuError, launch_u32};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::vector::F32x4;
use cuda_device::{
    DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, thread, warp,
};
use cuda_host::cuda_module;
use std::sync::Arc;

/// Values of a group: a row holds whole groups.
pub(crate) const GROUP: usize = 512;
/// Words of a group's three planes.
pub(crate) const GROUP_WORDS: usize = 96;
/// The bits of a plane's word that are its own four codes.
const OWN: u32 = 0x9F9F_9F9F;

const _: () = assert!(GROUP.is_multiple_of(crate::q8f32::STAGED_K));

/// A plane's word without the bits it holds for the fourth.
#[inline(always)]
pub(crate) fn own(word: u32) -> u32 {
    word & OWN
}

/// The fourth word of codes, from the free bits of the three planes' words.
#[inline(always)]
pub(crate) fn fourth(a: u32, b: u32, c: u32) -> u32 {
    ((a >> 5) & 0x0303_0303)
        | ((b >> 3) & 0x0C0C_0C0C)
        | ((c >> 1) & 0x1010_1010)
        | ((c << 1) & 0x8080_8080)
}

/// Where code word `i` of a weight, its rows back to back, lies: the word of
/// its group's plane `A` and the plane that holds it, 3 for the free bits of
/// the three.
#[inline(always)]
pub(crate) fn word_at(i: usize) -> (usize, usize) {
    ((i >> 7) * GROUP_WORDS + (i & 31), (i >> 5) & 3)
}

/// MXFP6 in its planes (module doc): MXFP8's bytes and scales, a word unpacked
/// as it is read.
pub(crate) struct Mxfp6Bytes;

impl ByteBlocks for Mxfp6Bytes {
    type Scale = u32;

    #[inline(always)]
    unsafe fn word(w: &[u32], i: usize) -> u32 {
        let (at, plane) = word_at(i);
        if plane < 3 {
            // SAFETY: values 4i .. 4i + 4 lie in the rows (this fn's contract),
            // so their group's 96 words, `at + 32 * plane` among them, do.
            own(unsafe { *w.get_unchecked(at + 32 * plane) })
        } else {
            // SAFETY: the same group's words `at`, `at + 32` and `at + 64`.
            let (a, b, c) = unsafe {
                (
                    *w.get_unchecked(at),
                    *w.get_unchecked(at + 32),
                    *w.get_unchecked(at + 64),
                )
            };
            fourth(a, b, c)
        }
    }

    const GROUPED: bool = true;

    #[inline(always)]
    unsafe fn four(w: &[u32], i: usize) -> [u32; 4] {
        let (at, _) = word_at(i);
        // SAFETY: the group's words `at`, `at + 32` and `at + 64` hold the four
        // words' codes, which lie in the rows (this fn's contract).
        let (a, b, c) = unsafe {
            (
                *w.get_unchecked(at),
                *w.get_unchecked(at + 32),
                *w.get_unchecked(at + 64),
            )
        };
        [own(a), own(b), own(c), fourth(a, b, c)]
    }

    #[inline(always)]
    fn value(q: u32) -> f32 {
        Mxfp8Bytes::value(q)
    }

    #[inline(always)]
    fn values(q: u32) -> [f32; 4] {
        Mxfp8Bytes::values(q)
    }

    #[inline(always)]
    unsafe fn scale_at(e: &[u32], b: usize) -> u32 {
        // SAFETY: block b's scale is inside e (this fn's contract).
        unsafe { Mxfp8Bytes::scale_at(e, b) }
    }

    #[inline(always)]
    fn scale(word: u32, b: usize) -> f32 {
        Mxfp8Bytes::scale(word, b)
    }

    #[inline(always)]
    fn row_blocks(k: usize) -> usize {
        Mxfp8Bytes::row_blocks(k)
    }
}

/// `k` with the low bits a whole number of groups leaves zero cleared, which
/// folds [`word_at`]'s plane in a walk's unrolled steps.
#[inline(always)]
fn groups_of(k: u32) -> u32 {
    k & !(GROUP as u32 - 1)
}

#[cuda_module]
mod mxfp6_kernels {
    use super::*;

    /// `y[r]` the sum of row `r` of `w` by the `k` values of `x`: a warp a
    /// row, eight rows a block, bit for bit `mxfp8_gemv` over the same values.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            16 * w.len() >= 3 * n_rows * k,
            128 * e.len() >= n_rows * k,
            x.len() >= k,
            y.len() >= n_rows
        )
    )]
    pub fn mxfp6_gemv(
        w: &[u32],
        e: &[u32],
        x: &[f32],
        n_rows: u32,
        k: u32,
        mut y: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get() % 256;
        let row = (thread::index_1d().get() / 256) * 8 + t / 32;
        if row >= n_rows as usize {
            return;
        }
        let lane = warp::lane_id() as usize & 31;
        // SAFETY: row < n_rows puts the row's groups and scales inside w and e
        // (the launch contract; the launcher checks k a multiple of 512), and
        // x holds k values.
        let f =
            unsafe { blocks_lane_partial_1col::<Mxfp6Bytes>(w, e, x, groups_of(k), row, 0, lane) };
        let s = warp::reduce_sum_f32(f);
        if lane == 0 {
            // SAFETY: row < n_rows <= y.len() by the launch contract, and only
            // lane 0 of the row's warp writes slot row.
            unsafe { *y.get_unchecked_mut(row) = s };
        }
    }

    /// `mxfp6_gemv` of `m_cols` columns: column c bit for bit its launch on
    /// column c, row r's column c at `y[r*y_row + c*y_col]`.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            16 * w.len() >= 3 * n_rows * k,
            128 * e.len() >= n_rows * k,
            x.len() >= m_cols * k,
            y.len() >= n_rows * m_cols
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the flat arguments (rust-quality R8)"
    )]
    pub fn mxfp6_gemv_mcol(
        w: &[u32],
        e: &[u32],
        x: &[f32],
        n_rows: u32,
        k: u32,
        m_cols: u32,
        y_row: u32,
        y_col: u32,
        mut y: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get() % 256;
        let row = (thread::index_1d().get() / 256) * 8 + t / 32;
        if row >= n_rows as usize {
            return;
        }
        let lane = warp::lane_id() as usize & 31;
        let k = groups_of(k);
        // SAFETY: row < n_rows puts the row's groups and scales inside w and e
        // (the launch contract; the launcher checks k a multiple of 512), and
        // x.len() >= m_cols*k covers every column.
        let Some(f) = (unsafe {
            blocks_lane_partials_m::<Mxfp6Bytes>(w, e, x, k, row, 0, k as usize, m_cols, lane)
        }) else {
            return;
        };
        let sums = gemv_lane_sums(f, m_cols);
        if lane == 0 {
            // SAFETY: the launcher selects row-major or token-major strides within y;
            // this row's lane 0 alone writes these slots.
            unsafe {
                store_sums(
                    &mut y,
                    row * y_row as usize,
                    y_col as usize,
                    m_cols as usize,
                    &sums,
                );
            }
        }
    }

    /// `mxfp6_gemv_mcol` of [`STAGED_COLS`] columns, a step's activations read
    /// once a block (`q8f32::blocks_gemv_mcol_staged`): the same bits.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            16 * w.len() >= 3 * n_rows * k,
            128 * e.len() >= n_rows * k,
            x.len() >= 4 * k,
            y.len() >= n_rows * 4
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the flat arguments (rust-quality R8)"
    )]
    pub fn mxfp6_gemv_mcol_staged(
        w: &[u32],
        e: &[u32],
        x: &[f32],
        n_rows: u32,
        k: u32,
        y_row: u32,
        y_col: u32,
        mut y: DisjointSlice<f32>,
    ) {
        static mut STAGE: SharedArray<f32, { staged_shared(STAGED_COLS) }, 16> =
            SharedArray::UNINIT;
        // SAFETY: STAGE is this block's own shared allocation of
        // staged_shared(STAGED_COLS) values, 16-byte aligned; the raw form
        // reaches the `static mut` without a reference.
        let sh = unsafe { SharedArray::as_raw_mut_ptr(&raw mut STAGE) }.cast::<F32x4>();
        let (k, m) = (groups_of(k), STAGED_COLS);
        // SAFETY: every thread of the 256-wide block calls it converged over
        // the launcher's ceil(n_rows / 8) blocks; the launch contract bounds
        // w, e, x and y at STAGED_COLS columns; the launcher passes x from a
        // 16-byte aligned base and k a multiple of 512, and its row-major or
        // token-major strides keep every row's slots apart.
        unsafe {
            blocks_gemv_mcol_staged::<Mxfp6Bytes, STAGED_COLS>(
                w, e, x, n_rows, k, m, y_row, y_col, &mut y, sh,
            )
        };
    }

    /// `mxfp6_gemv_mcol_staged` of `m` columns, more than [`STAGED_COLS`] and
    /// at most [`STAGED_MAX_COLS`]: the same bits.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            16 * w.len() >= 3 * n_rows * k,
            128 * e.len() >= n_rows * k,
            m > 4,
            m <= 8,
            x.len() >= m * k,
            y.len() >= n_rows * m
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the flat arguments (rust-quality R8)"
    )]
    pub fn mxfp6_gemv_mcol_staged_wide(
        w: &[u32],
        e: &[u32],
        x: &[f32],
        n_rows: u32,
        k: u32,
        m: u32,
        y_row: u32,
        y_col: u32,
        mut y: DisjointSlice<f32>,
    ) {
        static mut STAGE: SharedArray<f32, { staged_shared(STAGED_MAX_COLS) }, 16> =
            SharedArray::UNINIT;
        // SAFETY: STAGE is this block's own shared allocation of
        // staged_shared(STAGED_MAX_COLS) values, 16-byte aligned; the raw form
        // reaches the `static mut` without a reference.
        let sh = unsafe { SharedArray::as_raw_mut_ptr(&raw mut STAGE) }.cast::<F32x4>();
        let (k, m) = (groups_of(k), m as usize);
        // SAFETY: every thread of the 256-wide block calls it converged over
        // the launcher's ceil(n_rows / 8) blocks with the same m, 4 < m <=
        // STAGED_MAX_COLS; the launch contract bounds w, e, x and y at m
        // columns; the launcher passes x from a 16-byte aligned base and k a
        // multiple of 512, and its strides keep every row's slots apart.
        unsafe {
            blocks_gemv_mcol_staged::<Mxfp6Bytes, STAGED_MAX_COLS>(
                w, e, x, n_rows, k, m, y_row, y_col, &mut y, sh,
            )
        };
    }

    /// The code words of `4 * n` places of `w` as MXFP8's plane holds them, a
    /// thread a 16-byte line.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            w.len() >= 3 * n,
            y.len() >= 4 * n
        )
    )]
    pub fn mxfp6_unpack(w: &[u32], n: u32, mut y: DisjointSlice<u32>) {
        let i = thread::index_1d().get();
        if i >= n as usize {
            return;
        }
        for j in 0..4 {
            // SAFETY: i < n puts word 4i + j inside the plane's whole groups
            // (the launcher checks them whole) and inside y; this thread alone
            // writes its line.
            unsafe { *y.get_unchecked_mut(4 * i + j) = Mxfp6Bytes::word(w, 4 * i + j) };
        }
    }

    /// Selected rows, with row-major output and checked ids: launch row `i`
    /// is row `ids[i]`'s, bit for bit, and an id past the matrix raises
    /// `FaultSite::TokenId` and writes NaN.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            16 * w.len() >= 3 * n_matrix * k,
            128 * e.len() >= n_matrix * k,
            ids.len() >= n_rows,
            x.len() >= m_cols * k,
            y.len() >= n_rows * m_cols
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the flat arguments (rust-quality R8)"
    )]
    pub fn mxfp6_gemv_ids(
        w: &[u32],
        e: &[u32],
        x: &[f32],
        ids: &[u32],
        n_rows: u32,
        n_matrix: u32,
        k: u32,
        m_cols: u32,
        fault: FaultSink,
        y: DisjointSlice<f32>,
    ) {
        // SAFETY: the launch contract bounds each buffer; the host checks k, a
        // multiple of 512, and m.
        unsafe {
            blocks_gemv_ids::<Mxfp6Bytes>(
                (w, e),
                x,
                (ids, n_rows, n_matrix),
                (groups_of(k), m_cols),
                fault,
                y,
            )
        };
    }
}

/// The loaded gemvs over MXFP6 planes.
pub(crate) struct Mxfp6Kernels {
    module: mxfp6_kernels::LoadedModule,
}

impl Mxfp6Kernels {
    pub(crate) fn load(ctx: &Arc<CudaContext>) -> Result<Mxfp6Kernels, GpuError> {
        // SAFETY: this package owns the embedded device bundle produced for
        // the module above; the launchers check its launch contracts.
        let module = unsafe { crate::shared_module!(mxfp6_kernels, ctx)? };
        Ok(Mxfp6Kernels { module })
    }

    /// `Q8F32Kernels::enqueue_e4m3_gemv` for a weight of MXFP6 planes: the staged
    /// entries from [`STAGED_COLS`] columns on where `x` starts on 16 bytes,
    /// the same bits either way.
    pub(crate) fn enqueue_gemv(
        &self,
        stream: &CudaStream,
        a: E4m3GemvArgs<'_>,
    ) -> Result<(), GpuError> {
        let E4m3GemvArgs { w, x, m, out, y } = a;
        let what = "enqueue_e4m3_gemv";
        let (rows, k) = w.dimensions(what)?;
        check_gemv_geometry(what, rows, k, x.len(), m, y.len())?;
        let (n_rows, k) = (launch_u32(what, "n_rows", rows)?, launch_u32(what, "k", k)?);
        let cfg = LaunchConfig1D::new(n_rows.div_ceil(8), 256, 0);
        let (w, e, module) = (w.qs.buf(), w.e.buf(), &self.module);
        if m == 1 {
            let prep = module.prepare_mxfp6_gemv(cfg)?;
            module.mxfp6_gemv(stream, &prep, w, e, x, n_rows, k, y)?;
            return Ok(());
        }
        let cols = launch_u32(what, "m", m)?;
        let (y_row, y_col) = match out {
            GemvOut::RowMajor => (cols, 1),
            GemvOut::TokenMajor => (1, n_rows),
        };
        let staged = m >= STAGED_COLS && x.cu_deviceptr().is_multiple_of(16);
        if staged && m == STAGED_COLS {
            let prep = module.prepare_mxfp6_gemv_mcol_staged(cfg)?;
            module.mxfp6_gemv_mcol_staged(stream, &prep, w, e, x, n_rows, k, y_row, y_col, y)?;
        } else if staged {
            let prep = module.prepare_mxfp6_gemv_mcol_staged_wide(cfg)?;
            module.mxfp6_gemv_mcol_staged_wide(
                stream, &prep, w, e, x, n_rows, k, cols, y_row, y_col, y,
            )?;
        } else {
            let prep = module.prepare_mxfp6_gemv_mcol(cfg)?;
            module.mxfp6_gemv_mcol(stream, &prep, w, e, x, n_rows, k, cols, y_row, y_col, y)?;
        }
        Ok(())
    }

    /// `w`'s codes at the front of `out`, rows × k/4 words, as MXFP8's plane holds them.
    pub(crate) fn enqueue_unpack(
        &self,
        stream: &CudaStream,
        w: E4m3Weight<'_>,
        out: &mut DeviceBuffer<u32>,
    ) -> Result<(), GpuError> {
        let what = "enqueue_mxfp6_unpack";
        let (rows, k) = w.dimensions(what)?;
        if w.scales != E4m3Scales::Mxfp6 || out.len() < rows * k / 4 {
            return Err(GpuError::shape(
                what,
                format!(
                    "{rows} rows of {k} {:?} values into {} words",
                    w.scales,
                    out.len()
                ),
            ));
        }
        let n = launch_u32(what, "lines", rows * k / 16)?;
        let prep =
            self.module
                .prepare_mxfp6_unpack(LaunchConfig1D::new(n.div_ceil(256), 256, 0))?;
        self.module
            .mxfp6_unpack(stream, &prep, w.qs.buf(), n, out)?;
        Ok(())
    }

    /// `mxfp6_gemv_ids` of the checked shape `(rows, n_matrix, k, m)`:
    /// `Q8F32Kernels::enqueue_mxfp8_gemv_ids`' launch for an MXFP6 weight.
    #[allow(
        clippy::too_many_arguments,
        reason = "one checked launch's grid, planes, rows and shape"
    )]
    pub(crate) fn gemv_ids(
        &self,
        stream: &CudaStream,
        cfg: LaunchConfig1D,
        (w, e): (&DeviceBuffer<u32>, &DeviceBuffer<u32>),
        (x, ids): (&DeviceBuffer<f32>, &DeviceBuffer<u32>),
        (rows, n_matrix, k, m): (u32, u32, u32, u32),
        fault: FaultSink,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let prep = self.module.prepare_mxfp6_gemv_ids(cfg)?;
        self.module
            .mxfp6_gemv_ids(stream, &prep, w, e, x, ids, rows, n_matrix, k, m, fault, y)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{GROUP, GROUP_WORDS, Mxfp6Bytes, word_at};
    use crate::q8f32::ByteBlocks;

    /// The card's word of every place of two rows is the word the host packed
    /// there.
    ///
    /// FAIL-first: with `fourth`'s bits of `C` read from `B` the words of
    /// plane 3 differ.
    #[test]
    fn a_word_unpacks_as_the_host_packed_it() {
        let mut z = 1u32;
        let codes: Vec<u32> = (0..4 * GROUP / 4)
            .map(|_| {
                z = z.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (z ^ (z >> 11)) & 0x9F9F_9F9F
            })
            .collect();
        let mut planes = vec![0u32; 4 * GROUP_WORDS];
        for (g, out) in codes
            .as_chunks::<128>()
            .0
            .iter()
            .zip(planes.as_chunks_mut::<96>().0)
        {
            *out = gguf::quant::mxfp6_pack(g).expect("codes of six bits");
        }
        for (i, want) in codes.iter().enumerate() {
            // SAFETY: word i lies in the four packed groups.
            let got = unsafe { Mxfp6Bytes::word(&planes, i) };
            assert_eq!(got, *want, "word {i} at {:?}", word_at(i));
        }
    }
}
