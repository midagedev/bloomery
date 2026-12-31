//! A dense matrix of raw i-quant, Q2_K or Q2_0 blocks against several q8_1 columns, each weight
//! read once: `iq_sel.rs`'s one-expert down launches a slot a column, so it reads the whole matrix
//! again for every column; these entries keep one warp a row whatever the columns, decode a
//! sub-block once ([`RawSb::sub`]) and fold it into every column's sum ([`RawSb::fold`]). Column
//! `c` of a row is the one-column launch's value bit for bit: the same lane split, factors and
//! fused multiply-adds in the same order.
//!
//! One entry a type of [`SiteTy::one_expert_sel`](crate::site::SiteTy::one_expert_sel), declared in
//! one table ([`raw_cols_module`]); IQ2_XXS's fills the block's shared table ([`Iq2XxsTab`]) ahead
//! of any return, as its `_sel` entries do. `crate::quant_sel::QuantSelKernels::enqueue_gemv_one_expert`
//! launches them from two columns on.

use crate::iq::{ActCols, IQ2XXS_TAB_WORDS, Iq2XxsTab};
use crate::iq_sel::{
    Iq1M, Iq1S, Iq2S, Iq2Xs, Iq2Xxs, Iq3S, Iq3Xxs, Iq4Xs, Q2_0, Q2k, RawSb, stack_experts,
};
use crate::kquant::walk::store_token_major;
use crate::quant_sel::{ROWS_PER_BLOCK, THREADS};
use crate::tensor::Q8Act;
use crate::{DeviceTensor, GpuError, launch_u32};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, thread};
use cuda_host::cuda_module;
use gguf::quant::GgmlType;
use std::sync::Arc;

/// The most columns an entry takes: a [`Q8Act`]'s.
const COLS: usize = 8;

/// Lane `lane`'s partial sums of row `row` against the first `m_cols` columns, the caller reducing
/// each over the warp; columns past `m_cols` stay 0.0.
///
/// # Safety
///
/// `w` holds `row + 1` rows of `n_sb` super-blocks of `D::BB` bytes back to back, `q` at least
/// `m_cols · 256 · n_grp` words and `d8` `m_cols · 2 · n_sb` scales (`n_grp = ceil(n_sb / 4)`),
/// `m_cols <= 8` is warp-uniform, `lane < 32`, and `tab` is `D`'s table, filled.
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
)]
#[inline(always)]
unsafe fn row_dots<D: RawSb>(
    w: &[u32],
    (q, d8): (&[u32], &[f32]),
    (n_sb, n_grp): (usize, usize),
    row: usize,
    m_cols: usize,
    lane: usize,
    tab: D::Tab,
) -> [f32; COLS] {
    let a = ActCols {
        q,
        d8,
        q0: 0,
        q_col: 256 * n_grp,
        d0: 0,
        d_col: 2 * n_sb,
    };
    let n_sub = 8 * n_sb;
    let base = row * D::BB * n_sb;
    let mut f = [0.0f32; COLS];
    let mut b = lane;
    while b < n_sub {
        // The super-block b >> 3 < n_sb of the row, inside the stream by this fn's contract.
        let (wv, fac, d) = D::sub(w, base + D::BB * (b >> 3), b & 7, tab);
        macro_rules! each {
            ($($c:literal)*) => {
                $(
                    if m_cols > $c {
                        // SAFETY: b < n_sub and column $c < m_cols keep the words and the scale
                        // inside the planes by this fn's contract.
                        let (xw, dx) = unsafe { a.col($c, b) };
                        f[$c] = D::fold(f[$c], (&wv, fac, d), (&xw, dx));
                    }
                )*
            };
        }
        each!(0 1 2 3 4 5 6 7);
        b += 32;
    }
    f
}

/// The module and its launcher: a line a raw type, `bb` its super-block bytes as the literal the
/// launch contract needs, `tab` the entries that fill IQ2_XXS's table.
macro_rules! raw_cols_module {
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
        mod raw_cols {
            use super::*;

            $(
                /// `y[c · n_rows + r]` = row `r` of the matrix against column `c < m_cols` (module
                /// doc).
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
                        4 * w.len() >= n_rows * $bb * n_sb,
                        q.len() >= m_cols * 256 * n_grp,
                        d8.len() >= m_cols * 2 * n_sb,
                        y.len() >= n_rows * m_cols,
                        m_cols >= 1,
                        m_cols <= 8
                    )
                )]
                pub fn $entry(
                    w: &[u32],
                    q: &[u32],
                    d8: &[f32],
                    n_rows: u32,
                    m_cols: u32,
                    n_sb: u32,
                    n_grp: u32,
                    mut y: DisjointSlice<f32>,
                ) {
                    let t = thread::index_1d().get() % THREADS as usize;
                    let row = (thread::index_1d().get() / THREADS as usize) * ROWS_PER_BLOCK + t / 32;
                    let (rows, m, lane) = (n_rows as usize, m_cols as usize, t % 32);
                    if row >= rows {
                        return;
                    }
                    let dims = (n_sb as usize, n_grp as usize);
                    // SAFETY: row < n_rows, so its blocks and the columns' windows are the launch
                    // contract's; the host passes n_grp = ceil(n_sb / 4); the return above is
                    // warp-uniform and m_cols a launch-wide 1..=8.
                    let f = unsafe { row_dots::<$D>(w, (q, d8), dims, row, m, lane, ()) };
                    // SAFETY: y.len() >= n_rows · m_cols, and row row's values are this warp's alone.
                    unsafe { store_token_major(&f, m, (rows, row), lane, &mut y) };
                }
            )*

            $(
                /// `y[c · n_rows + r]` = row `r` of the matrix against column `c < m_cols` (module
                /// doc).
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
                        4 * w.len() >= n_rows * $tbb * n_sb,
                        q.len() >= m_cols * 256 * n_grp,
                        d8.len() >= m_cols * 2 * n_sb,
                        y.len() >= n_rows * m_cols,
                        m_cols >= 1,
                        m_cols <= 8
                    )
                )]
                pub fn $tentry(
                    w: &[u32],
                    q: &[u32],
                    d8: &[f32],
                    n_rows: u32,
                    m_cols: u32,
                    n_sb: u32,
                    n_grp: u32,
                    mut y: DisjointSlice<f32>,
                ) {
                    static mut TAB: SharedArray<u32, IQ2XXS_TAB_WORDS> = SharedArray::UNINIT;
                    // SAFETY: TAB is this block's alone; every thread of the 256-thread block fills
                    // it here, before any return.
                    let tab = unsafe { Iq2XxsTab::fill(SharedArray::as_raw_mut_ptr(&raw mut TAB)) };
                    let t = thread::index_1d().get() % THREADS as usize;
                    let row = (thread::index_1d().get() / THREADS as usize) * ROWS_PER_BLOCK + t / 32;
                    let (rows, m, lane) = (n_rows as usize, m_cols as usize, t % 32);
                    if row >= rows {
                        return;
                    }
                    let dims = (n_sb as usize, n_grp as usize);
                    // SAFETY: row < n_rows, so its blocks and the columns' windows are the launch
                    // contract's; the host passes n_grp = ceil(n_sb / 4); the return above is
                    // warp-uniform and m_cols a launch-wide 1..=8.
                    let f = unsafe { row_dots::<$TD>(w, (q, d8), dims, row, m, lane, tab) };
                    // SAFETY: y.len() >= n_rows · m_cols, and row row's values are this warp's alone.
                    unsafe { store_token_major(&f, m, (rows, row), lane, &mut y) };
                }
            )*
        }

        /// The types an entry reads, in the table's order, each with its name and the bytes of a
        /// super-block.
        const TYPES: &[(GgmlType, &str, usize)] = &[
            $( (GgmlType::$ggml, stringify!($ggml), $bb), )*
            $( (GgmlType::$tggml, stringify!($tggml), $tbb), )*
        ];

        impl RawColsKernels {
            /// `y = w · act` for a dense matrix `w` of raw blocks of type `ty` (rows of whole
            /// super-blocks) over the `act.m()` columns `act`, token-major: column `c`'s rows from
            /// `c · w.rows()`. A type no entry reads is refused by name. Asynchronous,
            /// allocation-free, capturable.
            pub fn enqueue(
                &self,
                stream: &CudaStream,
                ty: GgmlType,
                (w, act): (&DeviceTensor<u32>, &Q8Act),
                y: &mut DeviceBuffer<f32>,
            ) -> Result<(), GpuError> {
                const WHAT: &str = "RawColsKernels::enqueue";
                let (rows, m, n_sb) = (w.rows(), act.m(), act.n_sb());
                let Some((_, name, bb)) = TYPES.iter().find(|(t, ..)| *t == ty) else {
                    return Err(GpuError::shape(
                        WHAT,
                        format!("no several-column entry reads raw blocks of {ty}"),
                    ));
                };
                stack_experts(WHAT, name, *bb, w, n_sb, rows)?;
                if y.len() < rows * m {
                    return Err(GpuError::shape(
                        WHAT,
                        format!("{rows} rows of {m} columns into {} values", y.len()),
                    ));
                }
                let n_rows = launch_u32(WHAT, "n_rows", rows)?;
                let n_sb = launch_u32(WHAT, "n_sb", n_sb)?;
                let n_grp = n_sb.div_ceil(4);
                let m = launch_u32(WHAT, "m", m)?;
                let cfg = LaunchConfig1D::new(n_rows.div_ceil(ROWS_PER_BLOCK as u32), THREADS, 0);
                match ty {
                    $(
                        GgmlType::$ggml => {
                            let prep = self.module.$prep(cfg)?;
                            self.module.$entry(
                                stream, &prep, w.buf(), &act.q4, &act.d8, n_rows, m, n_sb, n_grp, y,
                            )?;
                        }
                    )*
                    $(
                        GgmlType::$tggml => {
                            let prep = self.module.$tprep(cfg)?;
                            self.module.$tentry(
                                stream, &prep, w.buf(), &act.q4, &act.d8, n_rows, m, n_sb, n_grp, y,
                            )?;
                        }
                    )*
                    _ => {
                        return Err(GpuError::state(WHAT, "a type of the table without its launch"));
                    }
                }
                Ok(())
            }
        }
    };
}

/// The entries' launchers.
pub struct RawColsKernels {
    module: raw_cols::LoadedModule,
}

impl RawColsKernels {
    /// Load the module into `ctx`. Load-time only.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<RawColsKernels, GpuError> {
        // SAFETY: this package owns raw_cols' embedded bundle; its launchers check their launch
        // contracts.
        let module = unsafe { crate::shared_module!(raw_cols, ctx)? };
        Ok(RawColsKernels { module })
    }

    /// Whether an entry reads raw blocks of `ty`.
    #[must_use]
    pub fn reads(ty: GgmlType) -> bool {
        TYPES.iter().any(|(t, ..)| *t == ty)
    }
}

raw_cols_module! {
    plain {
        Iq1S IQ1_S bb 50 iq1_s_gemv_cols prepare_iq1_s_gemv_cols;
        Iq1M IQ1_M bb 56 iq1_m_gemv_cols prepare_iq1_m_gemv_cols;
        Iq2Xs IQ2_XS bb 74 iq2_xs_gemv_cols prepare_iq2_xs_gemv_cols;
        Iq2S IQ2_S bb 82 iq2_s_gemv_cols prepare_iq2_s_gemv_cols;
        Iq3Xxs IQ3_XXS bb 98 iq3_xxs_gemv_cols prepare_iq3_xxs_gemv_cols;
        Iq3S IQ3_S bb 110 iq3_s_gemv_cols prepare_iq3_s_gemv_cols;
        Iq4Xs IQ4_XS bb 136 iq4_xs_gemv_cols prepare_iq4_xs_gemv_cols;
        Q2k Q2_K bb 84 q2_k_gemv_cols prepare_q2_k_gemv_cols;
        Q2_0 Q2_0 bb 72 q2_0_gemv_cols prepare_q2_0_gemv_cols;
    }
    tab {
        Iq2Xxs IQ2_XXS bb 66 iq2_xxs_gemv_cols prepare_iq2_xxs_gemv_cols;
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::{COLS, TYPES};
    use crate::quant_sel::QuantSelKernels;
    use crate::span_test::Lcg;
    use crate::{DeviceTensor, Gpu, Q8Act};
    use cuda_core::DeviceBuffer;
    use gguf::quant::{GgmlType, dequant_row, f32_to_f16_bits};

    /// Byte offsets of the f16 scales of a super-block of `ty`: the bytes a random block may not
    /// draw, or its rows are not finite.
    fn scales(ty: GgmlType) -> &'static [usize] {
        match ty {
            // IQ1_M packs its scale over the high nibbles of its four sub-block words.
            GgmlType::IQ1_M => &[],
            GgmlType::Q2_K => &[80, 82],
            GgmlType::Q4_K | GgmlType::Q5_K => &[0, 2],
            GgmlType::Q6_K => &[208],
            // Four 64-value blocks of 18 bytes.
            GgmlType::Q2_0 => &[0, 18, 36, 54],
            _ => &[0],
        }
    }

    /// `rows` rows of `n_sb` random super-blocks of `ty`, `bb` bytes each, every scale finite.
    pub(crate) fn matrix(
        ty: GgmlType,
        bb: usize,
        rows: usize,
        n_sb: usize,
        rng: &mut Lcg,
    ) -> Vec<u8> {
        let mut out = Vec::with_capacity(rows * n_sb * bb);
        for _ in 0..rows * n_sb {
            let mut b: Vec<u8> = (0..bb).map(|_| (rng.next_u32() >> 13) as u8).collect();
            for &at in scales(ty) {
                let d = 0.01 * (rng.half_to_one_and_a_half() - 1.0);
                b[at..at + 2].copy_from_slice(&f32_to_f16_bits(d).to_le_bytes());
            }
            if ty == GgmlType::IQ1_M {
                // The scale's sixteen bits are the high nibbles of the words at bytes 48 to 55; the
                // top nibble 1 keeps its exponent off the infinities.
                b[55] = (b[55] & 0x0f) | 0x10;
            }
            out.extend_from_slice(&b);
        }
        out
    }

    /// Every raw-block type over one to eight columns: column `c`'s rows are the one-column launch's
    /// on that column bit for bit, over widths of whole and partial iterations and a row count that
    /// does not fill the last block, nothing past the columns written; and each value is the plain
    /// f64 dot of the row's own dequantization (`dequant_row`) with the column's 8-bit reading, within
    /// the rounding of its f32 terms. The widths take both sides of a warp's 32 sub-blocks (4
    /// super-blocks), and 27B's 5,120 and 6,144.
    ///
    /// Mutants: `ActCols::q_col` 0 in `row_dots` (every column reads column 0's codes: column 1 is
    /// not its own launch); `d_col` 0 (its scales); `each!` without 7 (column 7 is 0.0).
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it"]
    fn hw_a_raw_block_gemv_of_several_columns_is_each_column_alone() {
        const ROWS: usize = 61;
        const SENT: f32 = 7.5;
        let gpu = Gpu::new().expect("card");
        let stream = gpu.stream();
        let kernels = QuantSelKernels::load(gpu.context(), gpu.fault_word()).expect("module");
        let one = DeviceBuffer::from_host(stream, &[0u32; COLS]).expect("ids");
        let mut rng = Lcg(0x5eed_0051);
        for &(ty, name, bb) in TYPES {
            for n_sb in [1usize, 3, 4, 5, 20, 24] {
                let k = 256 * n_sb;
                let bytes = matrix(ty, bb, ROWS, n_sb, &mut rng);
                let mut padded = bytes.clone();
                padded.resize(bytes.len().next_multiple_of(4 * ROWS), 0);
                let words: Vec<u32> = padded
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| u32::from_le_bytes(*b))
                    .collect();
                let w =
                    DeviceTensor::upload(stream, &words, ROWS, words.len() / ROWS).expect("matrix");
                let x: Vec<f32> = (0..COLS * k)
                    .map(|_| rng.half_to_one_and_a_half() - 1.0)
                    .collect();
                let run = |x: &[f32], m: usize| {
                    let x = DeviceBuffer::from_host(stream, x).expect("x");
                    let mut act = Q8Act::with_slots(stream, m, k).expect("act");
                    gpu.enqueue_quantize_q8_1(&x, &mut act).expect("quantize");
                    let host = vec![SENT; (m + 1) * ROWS];
                    let mut y = DeviceBuffer::from_host(stream, &host).expect("y");
                    let sink = gpu.unlabelled_sink();
                    kernels
                        .enqueue_gemv_one_expert(stream, ty, (&w, &act, &one), sink, &mut y)
                        .expect("launch");
                    stream.synchronize().expect("sync");
                    let y = y.to_host_vec(stream).expect("rows");
                    assert!(
                        y[m * ROWS..].iter().all(|&v| v == SENT),
                        "{name} n_sb={n_sb} m={m}: a value past the columns"
                    );
                    y[..m * ROWS].to_vec()
                };
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
                let alone: Vec<Vec<f32>> =
                    (0..COLS).map(|c| run(&x[c * k..(c + 1) * k], 1)).collect();
                assert!(
                    alone[0] != alone[1],
                    "{name} n_sb={n_sb}: two columns of one value"
                );
                for m in 2..=COLS {
                    let got = run(&x[..m * k], m);
                    for (c, want) in alone.iter().take(m).enumerate() {
                        assert!(
                            bits(&got[c * ROWS..(c + 1) * ROWS]) == bits(want),
                            "{name} n_sb={n_sb} m={m}: column {c} is not its own launch"
                        );
                    }
                }
                // The oracle: the row's dequantization times the activation, whose 8-bit reading is
                // off by at most half a step, `max |x| / 254 <= 0.5 / 254`, a value.
                let mut wv = vec![0.0f32; k];
                for r in 0..ROWS {
                    let rb = bb * n_sb;
                    dequant_row(ty, &bytes[r * rb..(r + 1) * rb], &mut wv).expect("dequant");
                    for (c, col) in alone.iter().enumerate() {
                        let xc = &x[c * k..(c + 1) * k];
                        let dot: f64 = wv
                            .iter()
                            .zip(xc)
                            .map(|(&a, &b)| f64::from(a) * f64::from(b))
                            .sum();
                        let mass: f64 = wv.iter().map(|&a| f64::from(a).abs()).sum();
                        let bound = mass * (0.5 / 254.0) * 1.01;
                        let err = (f64::from(col[r]) - dot).abs();
                        assert!(
                            err <= bound,
                            "{name} n_sb={n_sb} row {r} column {c}: {} against {dot}, bound {bound}",
                            col[r]
                        );
                    }
                }
            }
        }
        assert!(gpu.take_fault().expect("fault word").is_none(), "a fault");
    }
}
