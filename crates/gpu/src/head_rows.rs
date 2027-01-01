//! A draft head's row list over the target's `output.weight`: the list's rows
//! of the matrix dotted with the head's q8_1 rows, read in place, by the
//! matrix's type ([`RowListKernels`]), and the list with its argmax's
//! readback ([`HeadRows`]).
//!
//! Launch row `r` dots the matrix's row `ids[r]` — or row `r` itself when no
//! map is given — against activation column `c` and writes `y[r·m + c]`, the
//! layout `crate::mtp`'s `argmax_p_rows_fault` reads. One entry a type, for
//! every column count: value `n = r·m + c` is one warp's, eight a 256-thread
//! block, so the `m` warps of a row are neighbours and its later columns read
//! the row where the first left it.
//!
//! - `q4k_gemv_ids`, `q5k_gemv_ids`: Walk A
//!   ([`crate::kquant::walk::row_dot_1col`]) with the type's decoder.
//! - `iq4_xs_gemv_ids`: the raw-block walk of `crate::iq_sel`'s downs with
//!   the type's decoder.
//! - Q6_K goes to [`crate::q6k_ids`]' pair.
//!
//! A row's dot is the type's dense launch's
//! (`QuantSelKernels::enqueue_gemv_one_expert`, `Gpu::enqueue_gemv_q4k`) of
//! that row and column, bit for bit: the same loads, terms and order.
//!
//! An id at or past the matrix's rows raises [`FaultSite::TokenId`] before the
//! row's first weight load (warp-uniform) and writes the row's outputs NaN.
//! Never clamped.

use crate::fault::{FaultSink, FaultSite};
use crate::iq::ActCols;
use crate::iq_sel::{Iq4Xs, RawSb};
use crate::kquant::Q5k;
use crate::kquant::sel::walk_a_planes;
use crate::kquant::walk::{Q4k, SbDecode, row_dot_1col};
use crate::mtp::{ArgmaxPArgs, MtpKernels};
use crate::q6k_ids::{Q6kIdsArgs, Q6kIdsKernels};
use crate::tensor::{DeviceTensor, Q8Act};
use crate::{Gpu, GpuError, launch_u32};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread, warp};
use cuda_host::cuda_module;
use gguf::quant::GgmlType;
use std::sync::Arc;

/// Threads of a block of every entry, and its warps, one an output value.
const THREADS: u32 = 256;
const WARPS: usize = THREADS as usize / 32;
// Every type an entry here reads is one a pick may give a list
// (`kernels::head_rows`).
const _: () = {
    use model::placement::kernels::head_rows;
    assert!(
        head_rows(GgmlType::Q4_K)
            && head_rows(GgmlType::Q5_K)
            && head_rows(GgmlType::Q6_K)
            && head_rows(GgmlType::IQ4_XS)
    );
};
// The entries' launch attributes and contracts spell the block and each
// format's super-block as literals.
const _: () = assert!(THREADS == 256);
const _: () = assert!(<Q4k as SbDecode>::WORDS == 36 && <Q5k as SbDecode>::WORDS == 44);
const _: () = assert!(<Iq4Xs as RawSb>::BB == 136);

/// The matrix row that output value `n` dots, `map(n / m)`, or `None` for an
/// id at or past `n_matrix`, for which `y[n]` is NaN and
/// [`FaultSite::TokenId`] raised. Warp-uniform: a warp's lanes share `n`.
///
/// # Safety
///
/// `n < n_rows · m` for a launch whose `ids` holds `mapped · n_rows` words and
/// `y` `n_rows · m` values, `m >= 1`; `n` is the calling warp's alone.
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
)]
unsafe fn listed_row(
    ids: &[u32],
    n_matrix: u32,
    m: u32,
    mapped: u32,
    fault: FaultSink,
    n: usize,
    lane: usize,
    y: &mut DisjointSlice<f32>,
) -> Option<usize> {
    // In u32: the launcher bounds n_rows · m to u32, and a usize division is
    // a 64-bit emulation ahead of the first weight load.
    let row = n as u32 / m;
    let id = if mapped != 0 {
        // SAFETY: row < n_rows <= ids.len() by this fn's contract.
        unsafe { *ids.get_unchecked(row as usize) }
    } else {
        row
    };
    if id >= n_matrix {
        if lane == 0 {
            fault.raise(FaultSite::TokenId);
            // SAFETY: n < n_rows · m <= y.len() by this fn's contract; lane 0
            // of the value's warp alone writes y[n].
            unsafe { *y.get_unchecked_mut(n) = f32::NAN };
        }
        return None;
    }
    Some(id as usize)
}

/// The body of a Walk A entry over format `D`: output value `n`.
///
/// # Safety
///
/// The entry's launch contract with `D::WORDS` words a super-block, `n_grp =
/// ceil(n_sb / 4)`, and [`listed_row`]'s; all 32 lanes of the warp are here.
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
)]
unsafe fn walk_ids_body<D: SbDecode>(
    w: &[u32],
    q: &[u32],
    s8: &[i32],
    d8: &[f32],
    ids: &[u32],
    n_matrix: u32,
    m: u32,
    n_sb: u32,
    n_grp: u32,
    mapped: u32,
    fault: FaultSink,
    n: usize,
    y: &mut DisjointSlice<f32>,
) {
    let lane = warp::lane_id() as usize;
    // SAFETY: this fn's contract.
    let Some(row) = (unsafe { listed_row(ids, n_matrix, m, mapped, fault, n, lane, y) }) else {
        return;
    };
    let col = (n as u32 % m) as usize;
    // SAFETY: row < n_matrix rows of `w` and col < m columns of the planes by
    // this fn's contract; all 32 lanes of the warp are here (the return above
    // is warp-uniform).
    let f = unsafe { row_dot_1col::<D>(w, q, s8, d8, n_sb as usize, n_grp, row, col, lane) };
    let sum = warp::reduce_sum_f32(f);
    if lane == 0 {
        // SAFETY: n < n_rows · m <= y.len() by this fn's contract; lane 0 of
        // the value's warp alone writes y[n].
        unsafe { *y.get_unchecked_mut(n) = sum };
    }
}

/// The body of a raw-block entry over format `D`: output value `n`, the walk
/// and term of `iq_sel`'s down.
///
/// # Safety
///
/// The entry's launch contract with `D::BB` bytes a super-block, `n_grp =
/// ceil(n_sb / 4)`, and [`listed_row`]'s; all 32 lanes of the warp are here.
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
)]
unsafe fn raw_ids_body<D: RawSb<Tab = ()>>(
    w: &[u32],
    q: &[u32],
    d8: &[f32],
    ids: &[u32],
    n_matrix: u32,
    m: u32,
    n_sb: u32,
    n_grp: u32,
    mapped: u32,
    fault: FaultSink,
    n: usize,
    y: &mut DisjointSlice<f32>,
) {
    let lane = warp::lane_id() as usize;
    // SAFETY: this fn's contract.
    let Some(row) = (unsafe { listed_row(ids, n_matrix, m, mapped, fault, n, lane, y) }) else {
        return;
    };
    let col = (n as u32 % m) as usize;
    let a = ActCols {
        q,
        d8,
        q0: col * 256 * n_grp as usize,
        q_col: 0,
        d0: col * 2 * n_sb as usize,
        d_col: 0,
    };
    let n_sub = 8 * n_sb as usize;
    let base = row * D::BB * n_sb as usize;
    let mut f = 0.0f32;
    let mut b = lane;
    while b < n_sub {
        let x = base + D::BB * (b >> 3);
        // SAFETY: b < n_sub, so super-block b >> 3 of row `row` < n_matrix is
        // inside the matrix and sub-block b inside column col < m of the
        // planes, by this fn's contract.
        let ((xw, dx), (wv, fac, d)) = unsafe { (a.col(0, b), D::sub(w, x, b & 7, ())) };
        f = D::fold(f, (&wv, fac, d), (&xw, dx));
        b += 32;
    }
    let sum = warp::reduce_sum_f32(f);
    if lane == 0 {
        // SAFETY: as walk_ids_body's store.
        unsafe { *y.get_unchecked_mut(n) = sum };
    }
}

#[cuda_module]
mod head_rows_kernels {
    use super::*;

    /// The Q4_K row-list product (module doc): warp `n` stores `y[n]`, row
    /// `n / m`'s dot with column `n % m`.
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
            w.len() >= n_matrix * 36 * n_sb,
            m >= 1,
            q.len() >= m * 256 * n_grp,
            s8.len() >= m * 8 * n_sb,
            d8.len() >= m * 2 * n_sb,
            mapped <= 1,
            ids.len() >= mapped * n_rows,
            y.len() >= n_rows * m
        )
    )]
    pub fn q4k_gemv_ids(
        w: &[u32],
        q: &[u32],
        s8: &[i32],
        d8: &[f32],
        ids: &[u32],
        n_rows: u32,
        n_matrix: u32,
        m: u32,
        n_sb: u32,
        n_grp: u32,
        mapped: u32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get() % THREADS as usize;
        let n = (thread::index_1d().get() / THREADS as usize) * WARPS + t / 32;
        if n >= n_rows as usize * m as usize {
            return;
        }
        // SAFETY: the launch contract is the body's (`Q4k::WORDS` words a
        // super-block, n_grp = ceil(n_sb / 4) from the host); the return above
        // is warp-uniform (a warp's lanes share `n`) and keeps n in range.
        unsafe {
            walk_ids_body::<Q4k>(
                w, q, s8, d8, ids, n_matrix, m, n_sb, n_grp, mapped, fault, n, &mut y,
            );
        }
    }

    /// The Q5_K row-list product (module doc): warp `n` stores `y[n]`, row
    /// `n / m`'s dot with column `n % m`.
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
            w.len() >= n_matrix * 44 * n_sb,
            m >= 1,
            q.len() >= m * 256 * n_grp,
            s8.len() >= m * 8 * n_sb,
            d8.len() >= m * 2 * n_sb,
            mapped <= 1,
            ids.len() >= mapped * n_rows,
            y.len() >= n_rows * m
        )
    )]
    pub fn q5k_gemv_ids(
        w: &[u32],
        q: &[u32],
        s8: &[i32],
        d8: &[f32],
        ids: &[u32],
        n_rows: u32,
        n_matrix: u32,
        m: u32,
        n_sb: u32,
        n_grp: u32,
        mapped: u32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get() % THREADS as usize;
        let n = (thread::index_1d().get() / THREADS as usize) * WARPS + t / 32;
        if n >= n_rows as usize * m as usize {
            return;
        }
        // SAFETY: the launch contract is the body's (`Q5k::WORDS` words a
        // super-block, n_grp = ceil(n_sb / 4) from the host); the return above
        // is warp-uniform (a warp's lanes share `n`) and keeps n in range.
        unsafe {
            walk_ids_body::<Q5k>(
                w, q, s8, d8, ids, n_matrix, m, n_sb, n_grp, mapped, fault, n, &mut y,
            );
        }
    }

    /// The IQ4_XS row-list product (module doc): warp `n` stores `y[n]`, row
    /// `n / m`'s dot with column `n % m`.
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
            4 * w.len() >= n_matrix * 136 * n_sb,
            m >= 1,
            q.len() >= m * 256 * n_grp,
            d8.len() >= m * 2 * n_sb,
            mapped <= 1,
            ids.len() >= mapped * n_rows,
            y.len() >= n_rows * m
        )
    )]
    pub fn iq4_xs_gemv_ids(
        w: &[u32],
        q: &[u32],
        d8: &[f32],
        ids: &[u32],
        n_rows: u32,
        n_matrix: u32,
        m: u32,
        n_sb: u32,
        n_grp: u32,
        mapped: u32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get() % THREADS as usize;
        let n = (thread::index_1d().get() / THREADS as usize) * WARPS + t / 32;
        if n >= n_rows as usize * m as usize {
            return;
        }
        // SAFETY: the launch contract is the body's (136 bytes a super-block,
        // n_grp = ceil(n_sb / 4) from the host); the return above is
        // warp-uniform and keeps n in range.
        unsafe {
            raw_ids_body::<Iq4Xs>(
                w, q, d8, ids, n_matrix, m, n_sb, n_grp, mapped, fault, n, &mut y,
            );
        }
    }
}

/// [`RowListKernels::enqueue`]'s arguments: the matrix's word plane, the q8_1
/// activation (the launch reads its first `m` columns), the row → matrix-row
/// map (`None`: row `r` reads row `r`, the full head) with the stand-in word
/// an entry takes in its place, the output rows, the logits (`rows · m` f32,
/// `m` a row) and the sink.
pub struct RowListArgs<'a> {
    pub w: &'a DeviceTensor<u32>,
    pub act: &'a Q8Act,
    pub map: Option<&'a DeviceBuffer<u32>>,
    pub no_map: &'a DeviceBuffer<u32>,
    pub rows: usize,
    pub m: usize,
    pub y: &'a mut DeviceBuffer<f32>,
    pub fault: FaultSink,
}

/// The row-list products by the matrix's type (module doc). Owns no stream
/// and no fault word: each enqueue takes the engine stream and the caller's
/// sink.
pub struct RowListKernels {
    module: head_rows_kernels::LoadedModule,
    q6: Q6kIdsKernels,
}

impl RowListKernels {
    /// Load this file's device bundle, and the Q6_K pair's, into `ctx`.
    /// Load-time only.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<RowListKernels, GpuError> {
        // SAFETY: this package owns the embedded device bundle produced for
        // the module above; the launcher checks its launch contracts.
        let module = unsafe { crate::shared_module!(head_rows_kernels, ctx)? };
        Ok(RowListKernels {
            module,
            q6: Q6kIdsKernels::load(ctx)?,
        })
    }

    /// Whether a launch here reads a matrix of type `ty`: the types of
    /// [`model::placement::kernels::head_rows`] that read q8_1 rows.
    #[must_use]
    pub const fn reads(ty: GgmlType) -> bool {
        matches!(
            ty,
            GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K | GgmlType::IQ4_XS
        )
    }

    /// Enqueue the row-list product over the matrix `a.w` of type `ty` (module
    /// doc): `y[r·m + c]` is its row `map(r)` dotted with activation column
    /// `c`, column `c` of an `m`-column launch the `m = 1` launch of column `c`
    /// bit for bit. Refused by name: a type no entry reads, `m` of zero or past
    /// the activation's columns, `rows` zero or past the matrix's, a weight of
    /// another width than the activation's, a map shorter than `rows`, an empty
    /// stand-in and `y` shorter than `rows · m`; and what
    /// [`Q6kIdsKernels::enqueue_gemv_q6k_ids`] refuses of a Q6_K one.
    /// Asynchronous, allocation-free, capturable.
    pub fn enqueue(
        &self,
        stream: &CudaStream,
        ty: GgmlType,
        a: RowListArgs<'_>,
    ) -> Result<(), GpuError> {
        let what = "head_rows::RowListKernels::enqueue";
        let sb_words = match ty {
            GgmlType::Q6_K => {
                return self.q6.enqueue_gemv_q6k_ids(
                    stream,
                    Q6kIdsArgs {
                        w: a.w,
                        act: a.act,
                        map: a.map,
                        no_map: a.no_map,
                        rows: a.rows,
                        m: a.m,
                        y: a.y,
                        fault: a.fault,
                    },
                );
            }
            GgmlType::Q4_K => <Q4k as SbDecode>::WORDS,
            GgmlType::Q5_K => <Q5k as SbDecode>::WORDS,
            GgmlType::IQ4_XS => <Iq4Xs as RawSb>::BB / 4,
            other => {
                return Err(GpuError::shape(
                    what,
                    format!(
                        "no row-list launch reads {other}; Q4_K, Q5_K, Q6_K and IQ4_XS have one"
                    ),
                ));
            }
        };
        let (n_matrix, m, rows, n_sb) = (a.w.rows(), a.m, a.rows, a.act.n_sb());
        if m == 0 || m > a.act.m() {
            return Err(GpuError::shape(
                what,
                format!(
                    "need 1 <= m <= {} (the activation's columns), got m={m}",
                    a.act.m()
                ),
            ));
        }
        if rows == 0 || rows > n_matrix {
            return Err(GpuError::shape(
                what,
                format!("{rows} output rows of a matrix of {n_matrix} rows"),
            ));
        }
        if a.w.cols() != sb_words * n_sb {
            return Err(GpuError::shape(
                what,
                format!(
                    "{ty} rows are {sb_words}*{n_sb} = {} words at K={}, got {}",
                    sb_words * n_sb,
                    a.act.k(),
                    a.w.cols()
                ),
            ));
        }
        if a.map.is_some_and(|map| map.len() < rows) || a.no_map.is_empty() {
            return Err(GpuError::shape(
                what,
                format!(
                    "a map of {:?} words (at least rows = {rows}) and a stand-in of {}",
                    a.map.map(DeviceBuffer::len),
                    a.no_map.len()
                ),
            ));
        }
        if a.y.len() < rows * m {
            return Err(GpuError::shape(
                what,
                format!("y.len() {} < rows*m = {}", a.y.len(), rows * m),
            ));
        }
        // The bodies count the outputs in u32.
        let values = launch_u32(what, "rows*m", rows * m)?;
        let cfg = LaunchConfig1D::new(values.div_ceil(WARPS as u32), THREADS, 0);
        let n_matrix = launch_u32(what, "n_matrix", n_matrix)?;
        let rows = launch_u32(what, "rows", rows)?;
        let m = launch_u32(what, "m", m)?;
        let n_grp = launch_u32(what, "n_grp", n_sb.div_ceil(4))?;
        let n_sb = launch_u32(what, "n_sb", n_sb)?;
        let mapped = u32::from(a.map.is_some());
        let map = a.map.unwrap_or(a.no_map);
        let (q, s8, d8) = walk_a_planes(a.act);
        let w = a.w.buf();
        match ty {
            GgmlType::Q4_K => {
                let prep = self.module.prepare_q4k_gemv_ids(cfg)?;
                self.module.q4k_gemv_ids(
                    stream, &prep, w, q, s8, d8, map, rows, n_matrix, m, n_sb, n_grp, mapped,
                    a.fault, a.y,
                )?;
            }
            GgmlType::Q5_K => {
                let prep = self.module.prepare_q5k_gemv_ids(cfg)?;
                self.module.q5k_gemv_ids(
                    stream, &prep, w, q, s8, d8, map, rows, n_matrix, m, n_sb, n_grp, mapped,
                    a.fault, a.y,
                )?;
            }
            _ => {
                let prep = self.module.prepare_iq4_xs_gemv_ids(cfg)?;
                self.module.iq4_xs_gemv_ids(
                    stream, &prep, w, q, d8, map, rows, n_matrix, m, n_sb, n_grp, mapped, a.fault,
                    a.y,
                )?;
            }
        }
        Ok(())
    }
}

/// One row's list head beside a [`crate::head::Head`]: the list's ids, the
/// products that read them, and the argmax's readback. The head's own
/// norm, activation and logits are [`crate::head::Head::enqueue_listed`]'s to
/// hand in.
pub struct HeadRows {
    ids: DeviceBuffer<u32>,
    rows: usize,
    vocab: usize,
    k: RowListKernels,
    argmax: MtpKernels,
    /// The row's token, its probability's bits, then the fault word and site
    /// mask: word 0 is the token, and [`crate::head::read_tokens`] reads the
    /// whole as two words and the pair.
    out: DeviceBuffer<u32>,
    done: DeviceBuffer<u32>,
    no_map: DeviceBuffer<u32>,
}

impl HeadRows {
    /// The word of [`HeadRows::words`] the fault pair starts at.
    pub(crate) const FAULT_AT: usize = 2;

    /// The list `ids` over a vocabulary of `vocab`. Refused by name: an empty
    /// list, one longer than the vocabulary, and an id past it. Load-time
    /// only.
    pub fn open(gpu: &Gpu, vocab: usize, ids: &[u32]) -> Result<HeadRows, GpuError> {
        const WHAT: &str = "head_rows::HeadRows::open";
        if let Some(&id) = ids.iter().find(|&&id| id as usize >= vocab) {
            return Err(GpuError::shape(
                WHAT,
                format!("the head's list names id {id}, past the vocabulary's {vocab}"),
            ));
        }
        if ids.is_empty() || ids.len() > vocab {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "the head's list holds {} rows; a list holds 1 to the vocabulary's {vocab}",
                    ids.len()
                ),
            ));
        }
        let stream = gpu.stream();
        Ok(HeadRows {
            ids: DeviceBuffer::from_host(stream, ids)?,
            rows: ids.len(),
            vocab,
            k: RowListKernels::load(gpu.context())?,
            argmax: MtpKernels::load(gpu.context())?,
            out: DeviceBuffer::zeroed(stream, HeadRows::FAULT_AT + 2)?,
            done: DeviceBuffer::zeroed(stream, 1)?,
            no_map: DeviceBuffer::zeroed(stream, 1)?,
        })
    }

    /// The rows the head scores.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The list's ids on the card.
    pub(crate) fn ids(&self) -> &DeviceBuffer<u32> {
        &self.ids
    }

    /// The argmax's readback (field doc).
    pub(crate) fn words(&self) -> &DeviceBuffer<u32> {
        &self.out
    }

    /// Device bytes of the list and the readback words.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.ids.num_bytes()
            + self.out.num_bytes()
            + self.done.num_bytes()
            + self.no_map.num_bytes()
    }

    /// The list's rows of the matrix `w` of type `ty` dotted with column 0 of
    /// `act`, into the first [`HeadRows::rows`] values of `y`.
    pub(crate) fn project(
        &self,
        stream: &CudaStream,
        (ty, w): (GgmlType, &DeviceTensor<u32>),
        act: &Q8Act,
        fault: FaultSink,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        self.k.enqueue(
            stream,
            ty,
            RowListArgs {
                w,
                act,
                map: Some(&self.ids),
                no_map: &self.no_map,
                rows: self.rows,
                m: 1,
                y,
                fault,
            },
        )
    }

    /// The argmax over the first [`HeadRows::rows`] values of `logits`, its
    /// token the list's id of that row, into [`HeadRows::words`].
    pub(crate) fn pick(
        &mut self,
        stream: &CudaStream,
        logits: &DeviceBuffer<f32>,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        self.argmax.enqueue_argmax_p_rows_fault(
            stream,
            ArgmaxPArgs {
                x: logits,
                n: self.rows,
                m: 1,
                map: Some(&self.ids),
                no_map: &self.no_map,
                vocab: self.vocab,
                fault,
                out: &mut self.out,
                done: &mut self.done,
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{RowListArgs, RowListKernels};
    use crate::fault::{Fault, FaultSite, LAYER_NONE};
    use crate::quant_sel::QuantSelKernels;
    use crate::span_test::Lcg;
    use crate::{DeviceTensor, Gpu, Q8Act};
    use cuda_core::DeviceBuffer;
    use gguf::quant::GgmlType;

    /// The matrix's rows, and the listed ones: out of order, a repeat, the
    /// first and the last, and a count that leaves the last block part full.
    const ROWS: usize = 61;
    const LIST: [u32; 11] = [60, 3, 3, 0, 59, 17, 8, 42, 1, 33, 20];
    const COLS: usize = 8;
    const SENT: f32 = 7.5;
    /// The types with an entry here, and the words of their super-block.
    const TYPES: [(GgmlType, usize); 3] = [
        (GgmlType::Q4_K, 36),
        (GgmlType::Q5_K, 44),
        (GgmlType::IQ4_XS, 34),
    ];

    /// A matrix of [`ROWS`] rows of `n_sb` super-blocks of random codes, each
    /// block's leading f16 scales in `[2^-10, 2^-9)`: finite rows.
    fn matrix(gpu: &Gpu, rng: &mut Lcg, sb_words: usize, n_sb: usize) -> DeviceTensor<u32> {
        let words: Vec<u32> = (0..ROWS * n_sb * sb_words)
            .map(|i| {
                let v = rng.next_u32();
                if i % sb_words == 0 {
                    0x1400_1400 | (v & 0x03ff_03ff)
                } else {
                    v
                }
            })
            .collect();
        DeviceTensor::upload(gpu.stream(), &words, ROWS, sb_words * n_sb).expect("matrix")
    }

    /// The q8_1 form of the first `m` of `x`'s columns of `k` values from
    /// column `from`.
    fn quantized(gpu: &Gpu, x: &[f32], k: usize, from: usize, m: usize) -> Q8Act {
        let dev = DeviceBuffer::from_host(gpu.stream(), &x[from * k..(from + m) * k]).expect("x");
        let mut act = Q8Act::with_k(gpu.stream(), m, k).expect("act");
        gpu.enqueue_quantize_q8_1(&dev, &mut act).expect("quantize");
        act
    }

    /// The type's dense launch over column 0 of `act`: a value a matrix row.
    fn dense(
        gpu: &Gpu,
        sel: &QuantSelKernels,
        ty: GgmlType,
        w: &DeviceTensor<u32>,
        act: &Q8Act,
    ) -> Vec<f32> {
        let stream = gpu.stream();
        let mut y = DeviceBuffer::from_host(stream, &[SENT; ROWS]).expect("y");
        if ty == GgmlType::Q4_K {
            gpu.enqueue_gemv_q4k(w, act, &mut y).expect("dense");
        } else {
            let one = DeviceBuffer::from_host(stream, &[0u32]).expect("id");
            sel.enqueue_gemv_one_expert(stream, ty, (w, act, &one), gpu.unlabelled_sink(), &mut y)
                .expect("dense");
        }
        y.to_host_vec(stream).expect("rows")
    }

    /// Every type's list launch, with a map and without, at one, three and
    /// eight columns, over widths of whole and partial iterations: value
    /// `r·m + c` is the dense one-column launch's row `map(r)` on column `c`
    /// bit for bit, and nothing past `rows · m` is written.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it"]
    fn hw_a_listed_row_is_the_dense_launchs_row() {
        let gpu = Gpu::new().expect("card");
        let stream = gpu.stream();
        let k_ids = RowListKernels::load(gpu.context()).expect("module");
        let sel = QuantSelKernels::load(gpu.context(), gpu.fault_word()).expect("module");
        let ids = DeviceBuffer::from_host(stream, &LIST).expect("ids");
        let no_map = DeviceBuffer::from_host(stream, &[u32::MAX]).expect("stand-in");
        let mut rng = Lcg(0x5eed_0061);
        for (ty, sb_words) in TYPES {
            assert!(RowListKernels::reads(ty), "{ty}");
            for n_sb in [1usize, 4, 6, 13, 20] {
                let k = 256 * n_sb;
                let w = matrix(&gpu, &mut rng, sb_words, n_sb);
                let x: Vec<f32> = (0..COLS * k)
                    .map(|_| rng.half_to_one_and_a_half() - 1.0)
                    .collect();
                let want: Vec<Vec<f32>> = (0..COLS)
                    .map(|c| dense(&gpu, &sel, ty, &w, &quantized(&gpu, &x, k, c, 1)))
                    .collect();
                for m in [1usize, 3, COLS] {
                    let act = quantized(&gpu, &x, k, 0, m);
                    for map in [Some(&ids), None] {
                        let rows = if map.is_some() { LIST.len() } else { ROWS };
                        let mut y =
                            DeviceBuffer::from_host(stream, &vec![SENT; rows * m + 1]).expect("y");
                        k_ids
                            .enqueue(
                                stream,
                                ty,
                                RowListArgs {
                                    w: &w,
                                    act: &act,
                                    map,
                                    no_map: &no_map,
                                    rows,
                                    m,
                                    y: &mut y,
                                    fault: gpu.unlabelled_sink(),
                                },
                            )
                            .expect("launch");
                        let got = y.to_host_vec(stream).expect("logits");
                        let case = format!("{ty} n_sb={n_sb} m={m} mapped={}", map.is_some());
                        assert!(gpu.take_fault().expect("word").is_none(), "{case}: a fault");
                        for r in 0..rows {
                            let id = map.map_or(r, |_| LIST[r] as usize);
                            for c in 0..m {
                                assert_eq!(
                                    got[r * m + c].to_bits(),
                                    want[c][id].to_bits(),
                                    "{case}: row {r} (matrix row {id}) column {c}"
                                );
                            }
                        }
                        assert_eq!(got[rows * m], SENT, "{case}: wrote past its values");
                    }
                }
            }
        }
    }

    /// An id at the matrix's row count raises [`FaultSite::TokenId`] and
    /// writes its row NaN, every other row as without it.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it"]
    fn hw_an_id_past_the_matrix_is_a_fault_and_a_nan_row() {
        const M: usize = 3;
        let gpu = Gpu::new().expect("card");
        let stream = gpu.stream();
        let k_ids = RowListKernels::load(gpu.context()).expect("module");
        let no_map = DeviceBuffer::from_host(stream, &[0u32]).expect("stand-in");
        let mut rng = Lcg(0x5eed_0062);
        for (ty, sb_words) in TYPES {
            let w = matrix(&gpu, &mut rng, sb_words, 5);
            let x: Vec<f32> = (0..M * 1280)
                .map(|_| rng.half_to_one_and_a_half() - 1.0)
                .collect();
            let act = quantized(&gpu, &x, 1280, 0, M);
            let run = |ids: &[u32]| {
                let map = DeviceBuffer::from_host(stream, ids).expect("ids");
                let mut y = DeviceBuffer::from_host(stream, &vec![SENT; ids.len() * M]).expect("y");
                let a = RowListArgs {
                    w: &w,
                    act: &act,
                    map: Some(&map),
                    no_map: &no_map,
                    rows: ids.len(),
                    m: M,
                    y: &mut y,
                    fault: gpu.unlabelled_sink(),
                };
                k_ids.enqueue(stream, ty, a).expect("launch");
                let y = y.to_host_vec(stream).expect("logits");
                (y, gpu.take_fault().expect("word"))
            };
            let (clean, none) = run(&[5, 7, 11, 2]);
            assert!(none.is_none(), "{ty}: a fault without a bad id");
            let (got, fault) = run(&[5, ROWS as u32, 11, 2]);
            assert_eq!(
                fault,
                Some(Fault::at(LAYER_NONE, FaultSite::TokenId)),
                "{ty}"
            );
            for (i, (g, c)) in got.iter().zip(&clean).enumerate() {
                if i / M == 1 {
                    assert!(g.is_nan(), "{ty}: value {i} of the bad row is {g}");
                } else {
                    assert_eq!(g.to_bits(), c.to_bits(), "{ty}: value {i} moved");
                }
            }
        }
    }

    /// What the launcher refuses, by name and before a launch.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it"]
    fn hw_the_list_launch_refuses_by_name() {
        let gpu = Gpu::new().expect("card");
        let stream = gpu.stream();
        let k_ids = RowListKernels::load(gpu.context()).expect("module");
        let mut rng = Lcg(0x5eed_0063);
        let w = matrix(&gpu, &mut rng, 44, 4);
        let act = quantized(&gpu, &[0.5; 2 * 1024], 1024, 0, 2);
        let ids = DeviceBuffer::from_host(stream, &LIST).expect("ids");
        let word = DeviceBuffer::from_host(stream, &[0u32]).expect("stand-in");
        let refused = |ty, map: Option<&DeviceBuffer<u32>>, rows: usize, m: usize, len: usize| {
            let mut y = DeviceBuffer::<f32>::zeroed(stream, len).expect("y");
            let a = RowListArgs {
                w: &w,
                act: &act,
                map,
                no_map: &word,
                rows,
                m,
                y: &mut y,
                fault: gpu.unlabelled_sink(),
            };
            k_ids
                .enqueue(stream, ty, a)
                .err()
                .map(|e| e.to_string())
                .unwrap_or_else(|| "accepted".to_owned())
        };
        let q5 = GgmlType::Q5_K;
        for (got, want) in [
            (
                refused(GgmlType::Q3_K, Some(&ids), 11, 1, 11),
                "no row-list launch reads",
            ),
            (
                refused(GgmlType::Q4_K, Some(&ids), 11, 1, 11),
                "rows are 36*4",
            ),
            (refused(q5, Some(&ids), 11, 3, 33), "1 <= m <= 2"),
            (refused(q5, Some(&ids), 0, 1, 11), "0 output rows"),
            (refused(q5, None, ROWS + 1, 1, 99), "62 output rows"),
            (
                refused(q5, Some(&ids), 12, 1, 12),
                "a map of Some(11) words",
            ),
            (
                refused(q5, Some(&ids), 11, 2, 21),
                "y.len() 21 < rows*m = 22",
            ),
        ] {
            assert!(got.contains(want), "{got:?} does not say {want:?}");
        }
    }
}
