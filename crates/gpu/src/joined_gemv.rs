//! One gemv over the rows of several weights of one width, each in the form its file holds: the
//! rows of a joined matrix ([`crate::joined`]) whose parts the file wrote in several types, in one
//! launch.
//!
//! A warp takes a row of the joined matrix, finds the weight that holds it and walks the row as
//! that weight's own gemv does: a raw i-quant or Q2_K row by its super-block decoder
//! ([`crate::iq_sel`]'s `RawSb`), a Q4_K row by Walk A ([`crate::kquant::walk`]), a BF16 row by the
//! vector walk of [`crate::q8f32`]. The quantized rows read one q8_1 form of `x`, the BF16 rows `x`
//! itself. Each value is the part's own gemv's, bit for bit, so which launch runs is a matter of
//! time alone.
//!
//! Why one launch: a part's gemv on a card that serves one conversation is a few microseconds, most
//! of it its launch and the drain before the next; the rows of all the parts fill the card at once.
//!
//! Past one column a row's weights are read and decoded once and dotted with every column, where a
//! raw block type's own gemv decodes its rows again a column: the same entry over one part is that
//! type's launch at two to eight columns.
//!
//! `listed_gemv` is the one-column walk over the rows an id list names of one weight, in the list's
//! order: a draft's head over the ids it may propose.

use crate::fault::{FaultSink, FaultSite};
use crate::iq::{ActCols, IQ2XXS_TAB_WORDS, Iq2XxsTab};
use crate::iq_sel::{Iq1M, Iq1S, Iq2S, Iq2Xs, Iq2Xxs, Iq3S, Iq3Xxs, Iq4Xs, Q2k, RawSb};
use crate::kquant::walk::{Q4k, row_dot, row_dot_1col};
use crate::q8f32::{
    bf16_vec_lane_partial_1col, bf16_vec_lane_partials, bf16_vec_walk, gemv_lane_sums, store_sums,
};
use crate::tensor::{DeviceTensor, Q8Act};
use crate::weights::DevWeight;
use crate::{Gpu, GpuError, launch_u32};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{
    DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, thread, warp,
};
use cuda_host::cuda_module;
use gguf::GgmlType;
use model::placement::kernels::narrow;
use std::sync::Arc;

/// Threads of a block: eight rows, a warp each.
const THREADS: u32 = 256;
const ROWS_PER_BLOCK: usize = 8;
/// The most weights a launch reads.
pub const MAX_RUNS: usize = narrow::RUNS;
/// The most columns a launch dots.
pub const MAX_COLS: usize = narrow::COLS;
// The entries take five weights, and their launch contracts spell the columns as a literal.
const _: () = assert!(MAX_RUNS == 5 && MAX_COLS == 8);

/// The forms an entry walks, as its code of them.
const BF16: u32 = 0;
const Q4_K: u32 = 1;
const Q2_K: u32 = 2;
const IQ1_S: u32 = 3;
const IQ1_M: u32 = 4;
const IQ2_XXS: u32 = 5;
const IQ2_XS: u32 = 6;
const IQ2_S: u32 = 7;
const IQ3_XXS: u32 = 8;
const IQ3_S: u32 = 9;
const IQ4_XS: u32 = 10;

/// The block-quantized types the entries walk: the code and a super-block's bytes.
const TYPES: [(GgmlType, u32, usize); 10] = [
    (GgmlType::Q4_K, Q4_K, 144),
    (GgmlType::Q2_K, Q2_K, Q2k::BB),
    (GgmlType::IQ1_S, IQ1_S, Iq1S::BB),
    (GgmlType::IQ1_M, IQ1_M, Iq1M::BB),
    (GgmlType::IQ2_XXS, IQ2_XXS, Iq2Xxs::BB),
    (GgmlType::IQ2_XS, IQ2_XS, Iq2Xs::BB),
    (GgmlType::IQ2_S, IQ2_S, Iq2S::BB),
    (GgmlType::IQ3_XXS, IQ3_XXS, Iq3Xxs::BB),
    (GgmlType::IQ3_S, IQ3_S, Iq3S::BB),
    (GgmlType::IQ4_XS, IQ4_XS, Iq4Xs::BB),
];

// The entries walk the types the rule sends here, and no other.
const _: () = {
    assert!(TYPES.len() == narrow::WALKED.len());
    let mut i = 0;
    while i < TYPES.len() {
        assert!(narrow::among(TYPES[i].0, &narrow::WALKED));
        i += 1;
    }
};

/// The form of `ty`'s rows in an entry: its code and a super-block's bytes.
fn coded(ty: GgmlType) -> Option<(u32, usize)> {
    TYPES.iter().find(|t| t.0 == ty).map(|t| (t.1, t.2))
}

// ---------------------------------------------------------------- device

/// What a launch reads besides its weights.
#[derive(Clone, Copy)]
struct Rows<'a> {
    x: &'a [f32],
    q: &'a [u32],
    s8: &'a [i32],
    d8: &'a [f32],
    k: u32,
    n_sb: usize,
    iters: u32,
    /// Columns, the same in every thread.
    m: usize,
}

/// Lane `lane`'s partials of row `row` of raw format `D` against the first `M.min(a.m)` columns of
/// `a`: every sub-block decoded once and folded into each column in the order the format's
/// one-column gemv does ([`crate::iq_sel`]'s down body). Columns past them stay 0.0.
///
/// # Safety
///
/// `w` holds rows `0 ..= row` of `a.n_sb` super-blocks of `D::BB` bytes, the planes of `a` `a.m`
/// (1..=8) columns of `256 · a.iters` words and `2 · a.n_sb` scales, `a.iters = ceil(a.n_sb / 4)`,
/// `lane < 32`, and `tab` is `D`'s table.
#[inline(always)]
unsafe fn raw_row<D: RawSb, const M: usize>(
    w: &[u32],
    a: Rows<'_>,
    row: usize,
    lane: usize,
    tab: D::Tab,
) -> [f32; 8] {
    let cols = ActCols {
        q: a.q,
        d8: a.d8,
        q0: 0,
        q_col: 256 * a.iters as usize,
        d0: 0,
        d_col: 2 * a.n_sb,
    };
    let mut f = [0.0f32; 8];
    let n_sub = 8 * a.n_sb;
    let base = row * D::BB * a.n_sb;
    let mut b = lane;
    while b < n_sub {
        // b < n_sub: super-block b >> 3 is inside the row, `sub`'s contract.
        let (wv, fac, d) = D::sub(w, base + D::BB * (b >> 3), b & 7, tab);
        macro_rules! col {
            ($c:literal) => {
                if M > $c && ($c == 0 || a.m > $c) {
                    // SAFETY: column $c < a.m and sub-block b < n_sub, inside the planes by
                    // this fn's contract.
                    let (xw, dx) = unsafe { cols.col($c, b) };
                    f[$c] = D::fold(f[$c], (&wv, fac, d), (&xw, dx));
                }
            };
        }
        col!(0);
        col!(1);
        col!(2);
        col!(3);
        col!(4);
        col!(5);
        col!(6);
        col!(7);
        b += 32;
    }
    f
}

/// Lane `lane`'s partials of row `row` of the weight `w` in the form `code`, `M` 1 for one column
/// and 8 for `a.m` of them. A BF16 row over an `x` with no vector view (the launcher refuses one)
/// is NaN.
///
/// # Safety
///
/// `w` holds rows `0 ..= row` in the form `code`; `a`'s planes and `x` hold its `a.m` columns, `x`
/// and a BF16 `w` 16-byte aligned; `lane < 32`; `tab` is the block's filled table where `code` is
/// IQ2_XXS.
#[inline(always)]
unsafe fn partials<const M: usize>(
    (w, code): (&[u32], u32),
    a: Rows<'_>,
    row: usize,
    lane: usize,
    tab: Iq2XxsTab,
) -> [f32; 8] {
    // SAFETY: every arm's contract is this fn's.
    unsafe {
        match code {
            BF16 if M == 1 => {
                let f = bf16_vec_lane_partial_1col(w, a.x, a.k, row, lane);
                [f.unwrap_or(f32::NAN), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            }
            BF16 => {
                bf16_vec_lane_partials(w, a.x, a.k, row, a.m as u32, lane).unwrap_or([f32::NAN; 8])
            }
            Q4_K if M == 1 => {
                let f = row_dot_1col::<Q4k>(w, a.q, a.s8, a.d8, a.n_sb, a.iters, row, 0, lane);
                [f, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            }
            Q4_K => row_dot::<Q4k>(w, a.q, a.s8, a.d8, a.n_sb, a.iters, row, 0, a.m, lane),
            Q2_K => raw_row::<Q2k, M>(w, a, row, lane, ()),
            IQ1_S => raw_row::<Iq1S, M>(w, a, row, lane, ()),
            IQ1_M => raw_row::<Iq1M, M>(w, a, row, lane, ()),
            IQ2_XXS => raw_row::<Iq2Xxs, M>(w, a, row, lane, tab),
            IQ2_XS => raw_row::<Iq2Xs, M>(w, a, row, lane, ()),
            IQ2_S => raw_row::<Iq2S, M>(w, a, row, lane, ()),
            IQ3_XXS => raw_row::<Iq3Xxs, M>(w, a, row, lane, ()),
            IQ3_S => raw_row::<Iq3S, M>(w, a, row, lane, ()),
            _ => raw_row::<Iq4Xs, M>(w, a, row, lane, ()),
        }
    }
}

/// The weight that holds row `row` of the joined matrix, with its form and the row's place in it:
/// the five weights as an entry takes them, `(words, rows, form)`. A row past the first four's is
/// the last one's.
#[inline(always)]
fn pick(runs: [(&[u32], u32, u32); MAX_RUNS], row: usize) -> (&[u32], u32, usize) {
    let [
        (w0, n0, c0),
        (w1, n1, c1),
        (w2, n2, c2),
        (w3, n3, c3),
        (w4, _, c4),
    ] = runs;
    let e0 = n0 as usize;
    let e1 = e0 + n1 as usize;
    let e2 = e1 + n2 as usize;
    let e3 = e2 + n3 as usize;
    if row < e0 {
        (w0, c0, row)
    } else if row < e1 {
        (w1, c1, row - e0)
    } else if row < e2 {
        (w2, c2, row - e1)
    } else if row < e3 {
        (w3, c3, row - e2)
    } else {
        (w4, c4, row - e3)
    }
}

/// The block's IQ2_XXS table at `sh`, filled where `tabled` is not 0.
///
/// # Safety
///
/// Every thread of the 256-thread block calls it, before any return, with the launch's `tabled` and
/// the block's own table words; no IQ2_XXS row is decoded where `tabled` is 0.
#[inline(always)]
unsafe fn table(tabled: u32, sh: *mut u32) -> Iq2XxsTab {
    if tabled != 0 {
        // SAFETY: this fn's contract.
        unsafe { Iq2XxsTab::fill(sh) }
    } else {
        // SAFETY: this fn's contract.
        unsafe { Iq2XxsTab::unfilled(sh) }
    }
}

/// The body of the joined entries, one warp a row of the joined matrix (module doc): `M` 1 for one
/// column, 8 for `a.m`.
///
/// # Safety
///
/// Every thread of the 256-thread block calls it, before any return; `sh` is the block's own table
/// words; the weights hold `rows` rows in all, each in its form, inside `runs`' words; `a`'s planes
/// hold its `a.m` (1..=8, 1 at `M` 1) columns, `x` and a BF16 weight 16-byte aligned; `tabled` is
/// not 0 where a weight is IQ2_XXS; `y` holds `rows · a.m` values; `at` is the thread's own index in
/// the launch, read by the entry since only a kernel's body can read it.
#[inline(always)]
unsafe fn joined_body<const M: usize>(
    at: usize,
    runs: [(&[u32], u32, u32); MAX_RUNS],
    rows: u32,
    tabled: u32,
    a: Rows<'_>,
    sh: *mut u32,
    y: &mut DisjointSlice<f32>,
) {
    // SAFETY: this fn's contract.
    let tab = unsafe { table(tabled, sh) };
    let t = at % THREADS as usize;
    let row = (at / THREADS as usize) * ROWS_PER_BLOCK + t / 32;
    if row >= rows as usize {
        return;
    }
    let lane = warp::lane_id() as usize;
    let (w, code, r) = pick(runs, row);
    // SAFETY: row < rows, so r is a row of w; the rest is this fn's contract.
    let f = unsafe { partials::<M>((w, code), a, r, lane, tab) };
    let sums = gemv_lane_sums(f, a.m as u32);
    if lane == 0 {
        // SAFETY: row + c · rows < rows · m <= y.len() for c < m; lane 0 of the row's warp alone
        // writes the row's slots.
        unsafe { store_sums(y, row, rows as usize, a.m, &sums) };
    }
}

#[cuda_module]
mod joined_gemv_kernels {
    use super::*;

    /// `y[r] = (W · x)[r]` over the rows of up to five weights, one column (module doc).
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: five weights with their rows, row bytes and forms (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            4 * w0.len() >= n0 * b0,
            4 * w1.len() >= n1 * b1,
            4 * w2.len() >= n2 * b2,
            4 * w3.len() >= n3 * b3,
            4 * w4.len() >= n4 * b4,
            x.len() >= m_cols * k,
            q.len() >= m_cols * 256 * iters,
            s8.len() >= m_cols * 8 * n_sb,
            d8.len() >= m_cols * 2 * n_sb,
            y.len() >= rows * m_cols,
            m_cols >= 1,
            m_cols <= 8
        )
    )]
    pub fn joined_gemv(
        w0: &[u32],
        n0: u32,
        b0: u32,
        c0: u32,
        w1: &[u32],
        n1: u32,
        b1: u32,
        c1: u32,
        w2: &[u32],
        n2: u32,
        b2: u32,
        c2: u32,
        w3: &[u32],
        n3: u32,
        b3: u32,
        c3: u32,
        w4: &[u32],
        n4: u32,
        b4: u32,
        c4: u32,
        rows: u32,
        tabled: u32,
        x: &[f32],
        q: &[u32],
        s8: &[i32],
        d8: &[f32],
        k: u32,
        n_sb: u32,
        iters: u32,
        m_cols: u32,
        mut y: DisjointSlice<f32>,
    ) {
        static mut TAB: SharedArray<u32, IQ2XXS_TAB_WORDS> = SharedArray::UNINIT;
        // A row's bytes bound the weights in the launch contract alone, and one column is this entry.
        let _ = (b0, b1, b2, b3, b4, m_cols);
        // SAFETY: TAB is this block's alone; the address is taken, nothing read.
        let sh = unsafe { SharedArray::as_raw_mut_ptr(&raw mut TAB) };
        let runs = [
            (w0, n0, c0),
            (w1, n1, c1),
            (w2, n2, c2),
            (w3, n3, c3),
            (w4, n4, c4),
        ];
        let a = Rows {
            x,
            q,
            s8,
            d8,
            k,
            n_sb: n_sb as usize,
            iters,
            m: 1,
        };
        // SAFETY: the launch contract's lengths; the launcher counts `rows`, checks the alignments
        // a BF16 row needs and each weight's bytes a row against its form, and sets `tabled`.
        unsafe { joined_body::<1>(thread::index_1d().get(), runs, rows, tabled, a, sh, &mut y) }
    }

    /// `y[c · rows + r]`, the columns `c < m_cols` (2..=8) of [`joined_gemv`], each row decoded
    /// once.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: five weights with their rows, row bytes and forms (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            4 * w0.len() >= n0 * b0,
            4 * w1.len() >= n1 * b1,
            4 * w2.len() >= n2 * b2,
            4 * w3.len() >= n3 * b3,
            4 * w4.len() >= n4 * b4,
            x.len() >= m_cols * k,
            q.len() >= m_cols * 256 * iters,
            s8.len() >= m_cols * 8 * n_sb,
            d8.len() >= m_cols * 2 * n_sb,
            y.len() >= rows * m_cols,
            m_cols >= 1,
            m_cols <= 8
        )
    )]
    pub fn joined_gemv_mcol(
        w0: &[u32],
        n0: u32,
        b0: u32,
        c0: u32,
        w1: &[u32],
        n1: u32,
        b1: u32,
        c1: u32,
        w2: &[u32],
        n2: u32,
        b2: u32,
        c2: u32,
        w3: &[u32],
        n3: u32,
        b3: u32,
        c3: u32,
        w4: &[u32],
        n4: u32,
        b4: u32,
        c4: u32,
        rows: u32,
        tabled: u32,
        x: &[f32],
        q: &[u32],
        s8: &[i32],
        d8: &[f32],
        k: u32,
        n_sb: u32,
        iters: u32,
        m_cols: u32,
        mut y: DisjointSlice<f32>,
    ) {
        static mut TAB: SharedArray<u32, IQ2XXS_TAB_WORDS> = SharedArray::UNINIT;
        // A row's bytes bound the weights in the launch contract alone.
        let _ = (b0, b1, b2, b3, b4);
        // SAFETY: TAB is this block's alone; the address is taken, nothing read.
        let sh = unsafe { SharedArray::as_raw_mut_ptr(&raw mut TAB) };
        let runs = [
            (w0, n0, c0),
            (w1, n1, c1),
            (w2, n2, c2),
            (w3, n3, c3),
            (w4, n4, c4),
        ];
        let a = Rows {
            x,
            q,
            s8,
            d8,
            k,
            n_sb: n_sb as usize,
            iters,
            m: m_cols as usize,
        };
        // SAFETY: the launch contract's lengths; the launcher counts `rows`, checks the alignments
        // a BF16 row needs and each weight's bytes a row against its form, and sets `tabled`.
        unsafe { joined_body::<8>(thread::index_1d().get(), runs, rows, tabled, a, sh, &mut y) }
    }

    /// `y[i] = W[ids[i]] · x` over the weight `w` of `n_matrix` rows in the form `code`, one column,
    /// one warp a listed row (module doc). The id load and its refusal are warp-uniform: an id at or
    /// past `n_matrix` raises [`FaultSite::TokenId`], reads no weight word and stores NaN.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the flat arguments (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            4 * w.len() >= n_matrix * bytes,
            ids.len() >= n_rows,
            x.len() >= k,
            q.len() >= 256 * iters,
            s8.len() >= 8 * n_sb,
            d8.len() >= 2 * n_sb,
            y.len() >= n_rows
        )
    )]
    pub fn listed_gemv(
        w: &[u32],
        n_matrix: u32,
        bytes: u32,
        code: u32,
        ids: &[u32],
        n_rows: u32,
        tabled: u32,
        x: &[f32],
        q: &[u32],
        s8: &[i32],
        d8: &[f32],
        k: u32,
        n_sb: u32,
        iters: u32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
    ) {
        static mut TAB: SharedArray<u32, IQ2XXS_TAB_WORDS> = SharedArray::UNINIT;
        // A row's bytes bound the weight in the launch contract alone.
        let _ = bytes;
        // SAFETY: TAB is this block's alone, every thread of the block is here, and the launcher
        // sets `tabled` for an IQ2_XXS weight.
        let tab = unsafe { table(tabled, SharedArray::as_raw_mut_ptr(&raw mut TAB)) };
        let t = thread::index_1d().get() % THREADS as usize;
        let row = (thread::index_1d().get() / THREADS as usize) * ROWS_PER_BLOCK + t / 32;
        if row >= n_rows as usize {
            return;
        }
        // SAFETY: row < n_rows <= ids.len() by the launch contract.
        let id = unsafe { *ids.get_unchecked(row) };
        let lane = warp::lane_id() as usize;
        let sum = if id < n_matrix {
            let a = Rows {
                x,
                q,
                s8,
                d8,
                k,
                n_sb: n_sb as usize,
                iters,
                m: 1,
            };
            // SAFETY: id < n_matrix: a row of w, inside it and the planes by the launch contract;
            // the launcher checked the row's bytes against the form.
            let f = unsafe { partials::<1>((w, code), a, id as usize, lane, tab) };
            warp::reduce_sum_f32(f[0])
        } else {
            if lane == 0 {
                fault.raise(FaultSite::TokenId);
            }
            f32::NAN
        };
        if lane == 0 {
            // SAFETY: row < n_rows <= y.len(); lane 0 of the row's warp alone writes it.
            unsafe { *y.get_unchecked_mut(row) = sum };
        }
    }
}

// ---------------------------------------------------------------- host

/// The rows [`JoinedGemvKernels::enqueue_listed`] takes: `y[i] = W[ids[i]] · x`.
struct ListedRows<'a> {
    w: &'a DevWeight,
    ids: &'a DeviceBuffer<u32>,
    /// Ids of the list the launch reads.
    rows: usize,
    x: &'a DeviceBuffer<f32>,
    /// The q8_1 form of `x`, one column.
    act: &'a Q8Act,
}

/// Whether [`JoinedGemvKernels::enqueue_listed`] walks the rows of `w`: a block-quantized weight of
/// a type in the entries' table, its rows whole super-blocks.
fn lists(w: &DevWeight) -> bool {
    matches!(w, DevWeight::KQuant { ty, k, .. }
        if coded(*ty).is_some() && *k > 0 && k.is_multiple_of(256))
}

/// One weight of a launch as the entry takes it.
#[derive(Clone, Copy)]
struct Run<'a> {
    w: &'a DeviceTensor<u32>,
    rows: u32,
    /// Bytes a row.
    bytes: u32,
    code: u32,
}

/// `w` as a run of rows of `k` values, with its rows' first `x` at `x_addr`; `None` for a form or an
/// alignment no entry walks.
fn run(w: &DevWeight, k: usize, x_addr: u64) -> Option<Run<'_>> {
    let (t, code, bytes) = match w {
        DevWeight::KQuant { ty, w, .. } if k > 0 && k.is_multiple_of(256) => {
            let (code, sb) = coded(*ty)?;
            (w, code, k / 256 * sb)
        }
        DevWeight::Bf16 { w, .. } if bf16_vec_walk(k, w.buf().cu_deviceptr(), x_addr) => {
            (w, BF16, 2 * k)
        }
        _ => return None,
    };
    Some(Run {
        w: t,
        rows: u32::try_from(t.rows()).ok()?,
        bytes: u32::try_from(bytes).ok()?,
        code,
    })
}

/// A launch over weights every one of which an entry walks ([`JoinedGemv::over`]).
pub struct JoinedGemv<'a> {
    /// The weights in row order, `None` past the last.
    runs: [Option<Run<'a>>; MAX_RUNS],
    k: usize,
}

impl<'a> JoinedGemv<'a> {
    /// The launch over the rows of `parts`, in order, against rows of `x`; `None` where one of them
    /// is of a form, a width or an alignment no entry walks, none reads quantized rows, or there are
    /// more than [`MAX_RUNS`]: the caller launches each by itself.
    #[must_use]
    pub fn over(
        parts: impl IntoIterator<Item = &'a DevWeight>,
        x: &DeviceBuffer<f32>,
    ) -> Option<JoinedGemv<'a>> {
        let mut runs = [None; MAX_RUNS];
        let (mut k, mut coded) = (0, false);
        for (i, p) in parts.into_iter().enumerate() {
            if i == 0 {
                k = p.k();
            }
            let r = run(p, k, x.cu_deviceptr()).filter(|_| p.k() == k)?;
            coded |= r.code != BF16;
            *runs.get_mut(i)? = Some(r);
        }
        coded.then_some(JoinedGemv { runs, k })
    }

    fn runs(&self) -> impl Iterator<Item = &Run<'a>> {
        self.runs.iter().flatten()
    }

    /// Values a row of `x` holds.
    #[must_use]
    pub fn k(&self) -> usize {
        self.k
    }
}

/// The loaded module. Owns no stream: each enqueue takes its stream.
pub struct JoinedGemvKernels {
    module: joined_gemv_kernels::LoadedModule,
}

impl JoinedGemvKernels {
    /// Load this file's device bundle into `ctx`. Load-time only.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<JoinedGemvKernels, GpuError> {
        // SAFETY: this package owns the embedded device bundle produced for the module above;
        // every launcher checks its launch contract.
        let module = unsafe { crate::shared_module!(joined_gemv_kernels, ctx)? };
        Ok(JoinedGemvKernels { module })
    }

    /// Enqueue `y[c · rows + r] = (W · x_c)[r]` for the columns `c < act.m()` (1..=8) of `x`, whose
    /// q8_1 form is `act`, over the rows of `j` in order. Refused by name: a width other than
    /// `act`'s, a column count past [`MAX_COLS`], a weight, `x` or `y` shorter than its rows.
    /// Asynchronous, allocation-free, capturable.
    pub fn enqueue(
        &self,
        stream: &CudaStream,
        j: &JoinedGemv<'_>,
        (x, act): (&DeviceBuffer<f32>, &Q8Act),
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        const W: &str = "joined_gemv";
        let (k, m) = (j.k, act.m());
        let rows: usize = j.runs().map(|r| r.rows as usize).sum();
        if act.k() != k || !(1..=MAX_COLS).contains(&m) || x.len() < m * k || y.len() < rows * m {
            return Err(GpuError::shape(
                W,
                format!(
                    "{m} columns of {} quantized values over weights of {k}, {} values of x into {} \
                     for {rows} rows; one launch is 1..={MAX_COLS} columns",
                    act.k(),
                    x.len(),
                    y.len()
                ),
            ));
        }
        for (i, r) in j.runs().enumerate() {
            let words = r.w.buf().len();
            if r.rows == 0 || 4 * words < r.rows as usize * r.bytes as usize {
                let detail = format!(
                    "weight {i}: {words} words for {} rows of {} bytes",
                    r.rows, r.bytes
                );
                return Err(GpuError::shape(W, detail));
            }
        }
        let first = j.runs().next().ok_or(GpuError::state(W, "a weight"))?;
        // An entry reads no row of a weight it is given with none.
        let none = Run { rows: 0, ..*first };
        let [a, b, c, d, e] = j.runs.map(|r| r.unwrap_or(none));
        let tabled = u32::from(j.runs().any(|r| r.code == IQ2_XXS));
        let grid = launch_u32(W, "grid", rows.div_ceil(ROWS_PER_BLOCK))?;
        let rows = launch_u32(W, "rows", rows)?;
        let (k, n_sb) = (launch_u32(W, "k", k)?, launch_u32(W, "n_sb", act.n_sb())?);
        let m = launch_u32(W, "m", m)?;
        let cfg = LaunchConfig1D::new(grid, THREADS, 0);
        macro_rules! launch {
            ($prepare:ident, $entry:ident) => {{
                let prep = self.module.$prepare(cfg)?;
                self.module.$entry(
                    stream,
                    &prep,
                    a.w.buf(),
                    a.rows,
                    a.bytes,
                    a.code,
                    b.w.buf(),
                    b.rows,
                    b.bytes,
                    b.code,
                    c.w.buf(),
                    c.rows,
                    c.bytes,
                    c.code,
                    d.w.buf(),
                    d.rows,
                    d.bytes,
                    d.code,
                    e.w.buf(),
                    e.rows,
                    e.bytes,
                    e.code,
                    rows,
                    tabled,
                    x,
                    &act.q4,
                    &act.s8,
                    &act.d8,
                    k,
                    n_sb,
                    n_sb.div_ceil(4),
                    m,
                    y,
                )?;
            }};
        }
        if m == 1 {
            launch!(prepare_joined_gemv, joined_gemv);
        } else {
            launch!(prepare_joined_gemv_mcol, joined_gemv_mcol);
        }
        Ok(())
    }

    /// Enqueue `y[i] = W[ids[i]] · x` for the first `a.rows` ids: each value the weight's own
    /// one-column gemv's at that row, bit for bit. An id past the weight's rows raises
    /// [`FaultSite::TokenId`] on `fault`, its value NaN. Refused by name: a weight [`lists`] refuses,
    /// a form of another width or more than one column, a list, an `x` or a `y` shorter than the
    /// rows. Asynchronous, allocation-free, capturable.
    fn enqueue_listed(
        &self,
        stream: &CudaStream,
        a: ListedRows<'_>,
        fault: FaultSink,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        const W: &str = "listed_gemv";
        let ListedRows {
            w,
            ids,
            rows,
            x,
            act,
        } = a;
        let k = w.k();
        let r = (lists(w).then(|| run(w, k, x.cu_deviceptr())).flatten()).ok_or_else(|| {
            GpuError::shape(
                W,
                format!("no entry lists the rows of a {k}-value weight of this form"),
            )
        })?;
        let words = r.w.buf().len();
        if act.k() != k
            || act.m() != 1
            || x.len() < k
            || rows == 0
            || ids.len() < rows
            || y.len() < rows
            || 4 * words < r.rows as usize * r.bytes as usize
        {
            return Err(GpuError::shape(
                W,
                format!(
                    "{rows} of {} ids over {} rows of {k} values in {words} words, {} columns of {} \
                     quantized values, {} values of x into {}",
                    ids.len(),
                    r.rows,
                    act.m(),
                    act.k(),
                    x.len(),
                    y.len()
                ),
            ));
        }
        let grid = launch_u32(W, "grid", rows.div_ceil(ROWS_PER_BLOCK))?;
        let n_sb = launch_u32(W, "n_sb", act.n_sb())?;
        let prep = self
            .module
            .prepare_listed_gemv(LaunchConfig1D::new(grid, THREADS, 0))?;
        self.module.listed_gemv(
            stream,
            &prep,
            r.w.buf(),
            r.rows,
            r.bytes,
            r.code,
            ids,
            launch_u32(W, "rows", rows)?,
            u32::from(r.code == IQ2_XXS),
            x,
            &act.q4,
            &act.s8,
            &act.d8,
            launch_u32(W, "k", k)?,
            n_sb,
            n_sb.div_ceil(4),
            fault,
            y,
        )?;
        Ok(())
    }
}

/// The listed rows of one block-quantized weight against one f32 row: the launch and the q8_1 form
/// it reads.
pub struct ListedGemv {
    kernels: JoinedGemvKernels,
    act: Q8Act,
}

impl ListedGemv {
    /// The launch over the rows of `w`; `None` for a weight of a form no entry lists. Load-time
    /// only.
    pub fn over(gpu: &Gpu, w: &DevWeight) -> Result<Option<ListedGemv>, GpuError> {
        if !lists(w) {
            return Ok(None);
        }
        Ok(Some(ListedGemv {
            kernels: JoinedGemvKernels::load(gpu.context())?,
            act: Q8Act::with_k(gpu.stream(), 1, w.k())?,
        }))
    }

    /// Device bytes of the form.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.act.device_bytes()
    }

    /// Enqueue the quantization of `x` and `y[i] = W[ids[i]] · x` over the first `rows` of `ids`
    /// ([`JoinedGemvKernels::enqueue_listed`]). Two launches. Asynchronous, allocation-free.
    pub fn enqueue(
        &mut self,
        gpu: &Gpu,
        (w, ids, rows): (&DevWeight, &DeviceBuffer<u32>, usize),
        x: &DeviceBuffer<f32>,
        fault: FaultSink,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        gpu.enqueue_quantize_q8_1_on(gpu.stream(), x, &mut self.act, fault)?;
        let a = ListedRows {
            w,
            ids,
            rows,
            x,
            act: &self.act,
        };
        self.kernels.enqueue_listed(gpu.stream(), a, fault, y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card_leg::tests::{stack_bytes, words_of};
    use crate::cores::q4_slot;
    use crate::site::{ByName, ByNameKernels, Out};
    use crate::span_test::Lcg;
    use crate::weights::Weights;

    /// Three super-blocks a row: the last quad of a column's words is a part of one.
    const K: usize = 768;
    const SENT: f32 = -77.5;
    /// A dot's distance from the exact one, as a share of the sum of its terms' magnitudes.
    const EXACT: f64 = 1e-5;

    /// Every form an entry walks is in one of these launches, the first and the last weight of one
    /// among them.
    const LAUNCHES: [&[(GgmlType, usize)]; 4] = [
        &[
            (GgmlType::IQ4_XS, 13),
            (GgmlType::BF16, 8),
            (GgmlType::IQ3_S, 5),
            (GgmlType::Q4_K, 16),
            (GgmlType::IQ2_XXS, 3),
        ],
        &[
            (GgmlType::IQ1_S, 9),
            (GgmlType::IQ1_M, 1),
            (GgmlType::IQ2_XS, 7),
            (GgmlType::IQ2_S, 12),
            (GgmlType::IQ3_XXS, 6),
        ],
        &[(GgmlType::Q2_K, 11), (GgmlType::BF16, 6)],
        &[(GgmlType::IQ2_XXS, 17)],
    ];

    /// `rows` rows of [`K`] values of `ty` as the file holds them, every value finite.
    fn file_rows(ty: GgmlType, rows: usize, seed: u32) -> Vec<u8> {
        if ty == GgmlType::BF16 {
            // Both signs, any mantissa, magnitudes in [2^-6, 2^-2).
            let mut rng = Lcg(seed);
            let value = |_| {
                let v = rng.next_u32() >> 16;
                let half = (v & 0x807f) | (121 + (v >> 8 & 3)) << 7;
                u16::try_from(half).expect("16 bits").to_le_bytes()
            };
            return (0..rows * K).flat_map(value).collect();
        }
        let mut bytes = stack_bytes(ty, rows, K, u64::from(seed));
        if ty == GgmlType::Q2_K {
            // Q2_K's two scales close its block.
            for b in bytes.chunks_mut(84) {
                b[80..84].copy_from_slice(&[0x35, 0x15, 0x71, 0x16]);
            }
        }
        bytes
    }

    fn weight(gpu: &Gpu, ty: GgmlType, rows: usize, bytes: &[u8]) -> Result<DevWeight, GpuError> {
        let words = words_of(bytes, rows);
        let w = DeviceTensor::upload(gpu.stream(), &words, rows, words.len() / rows)?;
        Ok(match ty {
            GgmlType::BF16 => DevWeight::Bf16 { w, k: K },
            _ => DevWeight::KQuant { ty, w, k: K },
        })
    }

    /// The listed rows of each block-quantized weight `names` of `w`, a list out of order that
    /// repeats an id: the joined entry's values at those rows, bit for bit, nothing past the list
    /// written; an id past the weight raises the fault, its value NaN and no other's.
    fn listed(gpu: &Gpu, kernels: &JoinedGemvKernels, w: &Weights, names: &[String]) {
        let stream = gpu.stream();
        let mut rng = Lcg(0x1d5);
        let x: Vec<f32> = (0..K).map(|_| rng.half_to_one_and_a_half() - 1.0).collect();
        let x = DeviceBuffer::from_host(stream, &x).expect("x");
        let mut act = Q8Act::with_slots(stream, 1, K).expect("the form");
        gpu.enqueue_quantize_q8_1_on(stream, &x, &mut act, gpu.unlabelled_sink())
            .expect("the quantization");
        for name in names {
            let held = w.resident("test", name).expect("held");
            if !lists(held) {
                continue;
            }
            let n = held.rows() as u32;
            let mut whole = DeviceBuffer::<f32>::zeroed(stream, held.rows()).expect("y");
            let j = JoinedGemv::over([held], &x).expect("a launch");
            kernels
                .enqueue(stream, &j, (&x, &act), &mut whole)
                .expect("the whole weight");
            let whole = whole.to_host_vec(stream).expect("the rows");
            for past in [None, Some(4usize)] {
                let mut ids: Vec<u32> = (0..n + 9).map(|i| (n - 1 + 5 * i) % n).collect();
                if let Some(at) = past {
                    ids[at] = n;
                }
                let list = DeviceBuffer::from_host(stream, &ids).expect("the list");
                let mut y = DeviceBuffer::from_host(stream, &vec![SENT; ids.len()]).expect("y");
                let rows = ids.len() - 1;
                let a = ListedRows {
                    w: held,
                    ids: &list,
                    rows,
                    x: &x,
                    act: &act,
                };
                kernels
                    .enqueue_listed(stream, a, gpu.unlabelled_sink(), &mut y)
                    .expect("the listed rows");
                let y = y.to_host_vec(stream).expect("the rows");
                assert_eq!(y[rows], SENT, "{name}: past the list");
                for (i, (&v, &id)) in y[..rows].iter().zip(&ids).enumerate() {
                    match whole.get(id as usize) {
                        Some(want) => {
                            assert_eq!(v.to_bits(), want.to_bits(), "{name}: {i}, row {id}");
                        }
                        None => assert!(v.is_nan(), "{name}: {i}, id {id}: {v}"),
                    }
                }
                let fault = gpu.take_fault().expect("the fault word");
                assert_eq!(fault.is_some(), past.is_some(), "{name}");
            }
        }
    }

    /// Rows of weights of every form the entries walk, up to five in a launch ([`LAUNCHES`]), at one
    /// column and at 2, 3 and 8: each value is the exact dot of its dequantized row with the
    /// column — the quantized one for a block-quantized row, `x` itself for a BF16 one — within
    /// [`EXACT`] of its terms' magnitudes, and the bits of its weight's own by-name launch; nothing
    /// past the rows is written and no fault is raised. No launch is offered for more weights than
    /// the entry reads, weights of two widths, or BF16 rows alone.
    ///
    /// Mutants: `pick` ending a weight at `<=` (the first row of the next reads the wrong weight);
    /// the row stored at `row · m + c`; `raw_row`'s guard on `a.m` gone (columns past `m` read past
    /// the planes; at two columns the sums are right and the store is not, so the sentinel holds
    /// it: the guard's mutant to run is `a.m > $c + 1`, whose last column is 0); `tabled` always 0
    /// (IQ2_XXS rows from unfilled words); a BF16 row read against the q8_1 form.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_rows_of_several_forms_are_their_own_gemvs_in_one_launch() {
        for (ty, code, _) in TYPES {
            let run = LAUNCHES.iter().any(|l| l.iter().any(|p| p.0 == ty));
            assert!(run, "{ty} (form {code}) is in no launch");
        }
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let stream = gpu.stream();
        let kernels = JoinedGemvKernels::load(gpu.context()).expect("the kernels");
        let by_name = ByNameKernels::load(&gpu).expect("the by-name kernels");
        let mut rng = Lcg(0x6a67);
        for (l, parts) in LAUNCHES.iter().enumerate() {
            let mut w = Weights::default();
            let mut values: Vec<(bool, Vec<f32>)> = Vec::new();
            let names: Vec<String> = (0..parts.len()).map(|i| format!("derived.{i}")).collect();
            for (i, &(ty, rows)) in parts.iter().enumerate() {
                let bytes = file_rows(ty, rows, 0x1_0001 * (8 * l + i + 1) as u32);
                let mut v = vec![0.0f32; rows * K];
                gguf::quant::dequant_row(ty, &bytes, &mut v).expect("valid blocks");
                values.push((ty == GgmlType::BF16, v));
                let held = weight(&gpu, ty, rows, &bytes).expect("the weight");
                w.insert_derived(names[i].clone(), held)
                    .expect("a free name");
            }
            let rows: usize = parts.iter().map(|p| p.1).sum();
            for m in [1usize, 2, 3, MAX_COLS] {
                let case = format!("launch {l}, m = {m}");
                let x: Vec<f32> = (0..m * K)
                    .map(|_| rng.half_to_one_and_a_half() - 1.0)
                    .collect();
                let dx = DeviceBuffer::from_host(stream, &x).expect("x");
                let mut act = Q8Act::with_slots(stream, m, K).expect("the form");
                gpu.enqueue_quantize_q8_1_on(stream, &dx, &mut act, gpu.unlabelled_sink())
                    .expect("the quantization");
                let sent = vec![SENT; (rows + 3) * m];
                let mut y = DeviceBuffer::from_host(stream, &sent).expect("y");
                let held = names.iter().map(|n| w.resident("test", n).expect("held"));
                let j = JoinedGemv::over(held, &dx).expect("a launch");
                kernels
                    .enqueue(stream, &j, (&dx, &act), &mut y)
                    .expect("the launch");
                let got = y.to_host_vec(stream).expect("the rows");
                assert!(got[rows * m..].iter().all(|&v| v == SENT), "{case}: past");

                let words = act.q4.to_host_vec(stream).expect("the codes");
                let d8 = act.d8.to_host_vec(stream).expect("the scales");
                let stride = words.len() / m;
                let coded = |c: usize, i: usize| {
                    let word = words[c * stride + q4_slot((i / 4) as u32) as usize];
                    let code = word.to_le_bytes()[i % 4].cast_signed();
                    f64::from(code) * f64::from(d8[c * (K / 128) + i / 128])
                };
                let mut own = ByName::for_sites(&gpu, &w, names.iter().map(String::as_str), m)
                    .expect("the by-name unit");
                let mut at = 0;
                for ((name, (wide, v)), &(ty, n)) in names.iter().zip(&values).zip(*parts) {
                    let mut z = DeviceBuffer::from_host(stream, &vec![SENT; n * m]).expect("z");
                    let kk = (Some(&by_name), None);
                    let sink = gpu.unlabelled_sink();
                    own.gemv_on(
                        &gpu,
                        stream,
                        kk,
                        (&w, name),
                        sink,
                        &dx,
                        m,
                        Out::whole(&mut z),
                    )
                    .expect("the weight's own launch");
                    let z = z.to_host_vec(stream).expect("the rows");
                    for (r, row) in v.chunks(K).enumerate() {
                        for c in 0..m {
                            let (mut want, mut mass) = (0.0f64, 0.0f64);
                            for (i, a) in row.iter().enumerate() {
                                let xv = if *wide {
                                    f64::from(x[c * K + i])
                                } else {
                                    coded(c, i)
                                };
                                want += f64::from(*a) * xv;
                                mass += (f64::from(*a) * xv).abs();
                            }
                            let v = got[c * rows + at + r];
                            assert!(
                                (f64::from(v) - want).abs() <= EXACT * mass,
                                "{case}: {ty} row {r}, column {c}: {v}, the dot {want} of mass {mass}"
                            );
                            assert_eq!(
                                v.to_bits(),
                                z[c * n + r].to_bits(),
                                "{case}: {ty} row {r}, column {c}: {v}, its own launch {}",
                                z[c * n + r]
                            );
                        }
                    }
                    at += n;
                }
                let short = kernels.enqueue(
                    stream,
                    &j,
                    (&dx, &act),
                    &mut DeviceBuffer::zeroed(stream, rows * m - 1).expect("a short y"),
                );
                assert!(short.is_err(), "{case}: an output a value short");
            }
            listed(&gpu, &kernels, &w, &names);
            let dx = DeviceBuffer::<f32>::zeroed(stream, K).expect("x");
            let one = w.resident("test", &names[0]).expect("held");
            assert!(JoinedGemv::over([one; MAX_RUNS + 1], &dx).is_none());
            let bytes = file_rows(GgmlType::BF16, 2, 5);
            let bf16 = weight(&gpu, GgmlType::BF16, 2, &bytes).expect("the weight");
            assert!(JoinedGemv::over([&bf16], &dx).is_none());
            let half = DevWeight::Bf16 {
                w: DeviceTensor::zeroed(stream, 4, K / 4).expect("the weight"),
                k: K / 2,
            };
            assert!(JoinedGemv::over([one, &half], &dx).is_none());
        }
        assert!(gpu.take_fault().expect("the fault word").is_none());
    }
}
