//! The delta step of a verify whose rows may be refused: a layer keeps one state, at the last position
//! known to stand, and a row past it as a record of what it does to the state. Taking rows back is then
//! nothing but the next launch folding fewer of them, where a lane of state a row is 4 MiB a layer.
//!
//! A row's record is its key, its rounded update `u = (v − S'ᵀk)·β` a value column and its decay a key,
//! `3·HEAD` values a value head ([`RECORD`]). Folding it is the rule's own two operations on the state it
//! was made on, `S' = decay·S` and `S = fma(k, u, S')`, so the state is the step's bit for bit however many
//! rows later it is folded. The records ring by position ([`RECORD_ROWS`]), each slot's position beside them.
//!
//! - `kda_delta_records`, a verify's launch: reads the state at `from`, folds the records of `from .. pos[0]`
//!   in registers, and with `commit` writes that state back and stamps it `pos[0]`: every one of those rows
//!   stands. Then its own `m` rows run on, each leaving `o` and its record, none the state. A walk of two
//!   units one layer apart runs it once a unit: the first with `commit`, the second from the first's
//!   position, folding the first's rows without writing them, since they may still be refused.
//! - `kda_delta_settle`, ahead of a launch that reads the state alone (a step, a prompt's unit, a
//!   checkpoint's copy): the fold of `from .. to`, written back.
//!
//! A launch on a state that stands elsewhere than `from`, a slot that holds another position's record, and
//! rows past the ring raise [`FaultSite::DeltaStamp`]; a non-finite `o` raises [`FaultSite::LinearDelta`].

pub mod twin;

use super::delta::{
    KEYS_PER_LANE, LANES_PER_COLUMN, column_sum, decay_row, grouped_arg, key_of, lane_dot,
    lane_keys, update_row,
};
use super::{BLOCK, DECAY_KEY, HEAD, LinearShape};
use crate::cores::global_addr;
use crate::fault::{FaultSink, FaultSite};
use crate::tensor::check_alignment;
use crate::{Gpu, GpuError, LAYER_HEAD, launch_u32, sink_over};
use cuda_core::{CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::float::mul_rn_f32;
use cuda_device::vector::U32x4;
use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread};
use cuda_host::cuda_module;
use std::sync::Arc;

/// The rows a store's records hold: those a pass may still take back and the next pass's own.
pub const RECORD_ROWS: usize = 8;

/// The values of a row's record a value head: its key, its update a value column, its decay a key.
pub const RECORD: usize = 3 * HEAD;

/// The mark of a slot no launch has written: no position a call starts at.
const UNWRITTEN: u32 = u32::MAX;

/// Value columns a block runs, `kda_delta_lanes`' own: four warps of four.
const COLUMNS: usize = 16;

const _: () = assert!(HEAD == 128 && BLOCK as usize == COLUMNS * LANES_PER_COLUMN);

/// Where a thread of either launch works: its value head, its value column and its lane of the keys.
#[derive(Clone, Copy)]
struct Cell {
    h: usize,
    col: usize,
    j: usize,
}

impl Cell {
    #[inline(always)]
    fn here() -> Cell {
        let (b, tid) = (
            thread::blockIdx_x() as usize,
            thread::threadIdx_x() as usize,
        );
        let per = HEAD / COLUMNS;
        Cell {
            h: b / per,
            col: (b % per) * COLUMNS + tid / LANES_PER_COLUMN,
            j: tid % LANES_PER_COLUMN,
        }
    }

    /// The first value of the column in the state.
    #[inline(always)]
    fn keys_at(self) -> usize {
        (self.h * HEAD + self.col) * HEAD
    }

    /// The first value of the head's record of position `p`.
    #[inline(always)]
    fn record_at(self, p: u32, n_v: usize) -> usize {
        ((p as usize % RECORD_ROWS) * n_v + self.h) * RECORD
    }
}

/// The records of `from .. to` folded into the lane's keys `s`.
///
/// # Safety
///
/// `record` addresses [`RECORD_ROWS`] rows of `n_v` records, 16-byte aligned, whose slots of `from .. to` no
/// thread writes while this launch runs; `to − from <= RECORD_ROWS`; `cell.h < n_v`.
#[inline(always)]
unsafe fn fold(
    mut s: [f32; KEYS_PER_LANE],
    cell: Cell,
    record: *const f32,
    n_v: usize,
    (from, to): (u32, u32),
) -> [f32; KEYS_PER_LANE] {
    let base = global_addr(record);
    let mut p = from;
    while p != to {
        let at = cell.record_at(p, n_v);
        // SAFETY: the record of a row of the ring for a head below n_v: HEAD keys at `at` and HEAD decays at
        // `at + 2·HEAD`, both multiples of four floats from an aligned base.
        let k = unsafe { lane_keys::<false>(base + 4 * at as u64, cell.j) };
        // SAFETY: as above.
        let decay = unsafe { lane_keys::<false>(base + 4 * (at + 2 * HEAD) as u64, cell.j) };
        // SAFETY: col < HEAD, inside the record's updates.
        let u = unsafe { *record.add(at + HEAD + cell.col) };
        s = update_row(decay_row::<DECAY_KEY>(s, decay, 0.0), k, u);
        p = p.wrapping_add(1);
    }
    s
}

/// Whether the state stands at `from` and the slots of `from .. to` hold their positions' records.
///
/// # Safety
///
/// `stamp` holds a word and `marks` [`RECORD_ROWS`]; only the calling thread writes them in this launch, and
/// it has written none yet.
#[inline(always)]
unsafe fn stands(stamp: *const u32, marks: *const u32, (from, to): (u32, u32)) -> bool {
    // SAFETY: the store's one stamp.
    let mut ok = unsafe { *stamp } == from;
    let mut p = from;
    while p != to {
        // SAFETY: p mod RECORD_ROWS is a slot.
        ok &= unsafe { *marks.add(p as usize % RECORD_ROWS) } == p;
        p = p.wrapping_add(1);
    }
    ok
}

/// Lane `j`'s keys `v` of the `HEAD` values at `to`.
///
/// # Safety
///
/// `to` addresses `HEAD` writable values, of which this thread alone touches lane `j`'s.
#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
unsafe fn put_keys(to: *mut f32, j: usize, v: [f32; KEYS_PER_LANE]) {
    for i in 0..KEYS_PER_LANE {
        cuda_device::thread::__unroll_config::<0>();
        // SAFETY: key_of < HEAD.
        unsafe { *to.add(key_of(j, i)) = v[i] };
    }
}

#[cuda_module]
mod record_kernels {
    use super::*;

    /// A verify's `m` rows (module doc): `8·n_v` blocks of 128 threads, laid out as `kda_delta_lanes`.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(128)]
    #[launch_contract(
        domain = 1,
        block = (128, 1, 1),
        requires = (
            qkv.len() >= m * (2 * n_k + n_v) * 128,
            beta.len() >= m * n_v,
            decay.len() >= m * n_v * 128,
            from.len() >= 1,
            pos.len() >= 1,
            o.len() >= m * n_v * 128,
            state.len() >= n_v * 16384,
            stamp.len() >= 1,
            record.len() >= 8 * n_v * 384,
            marks.len() >= 8
        )
    )]
    pub fn kda_delta_records(
        qkv: &[f32],
        beta: &[f32],
        decay: &[f32],
        n_k: u32,
        n_v: u32,
        grouped: u32,
        m: u32,
        commit: u32,
        from: &[u32],
        pos: &[u32],
        fault: FaultSink,
        mut o: DisjointSlice<f32>,
        mut state: DisjointSlice<f32>,
        mut stamp: DisjointSlice<u32>,
        mut record: DisjointSlice<f32>,
        mut marks: DisjointSlice<u32>,
    ) {
        let (o, state, stamp) = (o.as_mut_ptr(), state.as_mut_ptr(), stamp.as_mut_ptr());
        let (record, marks) = (record.as_mut_ptr(), marks.as_mut_ptr());
        let cell = Cell::here();
        let books = thread::blockIdx_x() == 0 && thread::threadIdx_x() == 0;
        // SAFETY: a word each, by the contract; no launch writes them while this one runs.
        let (from, p0) = unsafe { (*from.get_unchecked(0), *pos.get_unchecked(0)) };
        let pending = p0.wrapping_sub(from);
        if pending as usize > RECORD_ROWS || pending as usize + m as usize > RECORD_ROWS {
            if books {
                fault.raise(FaultSite::DeltaStamp);
            }
            return; // uniform over the launch
        }
        if books {
            // SAFETY: the store's stamp and marks, which this thread alone reads and writes, read first.
            if !unsafe { stands(stamp.cast_const(), marks.cast_const(), (from, p0)) } {
                fault.raise(FaultSite::DeltaStamp);
            }
        }
        let (nk, nv, m) = (n_k as usize, n_v as usize, m as usize);
        if cell.h >= nv {
            return; // block-uniform
        }
        let kh = if grouped != 0 {
            cell.h / (nv / nk)
        } else {
            cell.h % nk
        };
        // SAFETY: the column of a head below n_v, aligned; this thread alone writes its keys, after this.
        let s = unsafe {
            lane_keys::<false>(
                global_addr(state.cast_const()) + 4 * cell.keys_at() as u64,
                cell.j,
            )
        };
        // SAFETY: the slots folded are pending rows', and this launch writes those of the m rows after
        // them: at most RECORD_ROWS together, so no slot is both.
        let mut s = unsafe { fold(s, cell, record.cast_const(), nv, (from, p0)) };
        if commit != 0 {
            // SAFETY: this thread's keys of its column of a head below n_v, read above.
            unsafe { put_keys(state.add(cell.keys_at()), cell.j, s) };
        }
        let channels = (2 * nk + nv) * HEAD;
        let (qkv_g, decay_g) = (global_addr(qkv.as_ptr()), global_addr(decay.as_ptr()));
        let mut raised = false;
        let mut t = 0usize;
        while t < m {
            let (row, head) = (t * channels, t * nv + cell.h);
            // SAFETY: the key head kh < n_k of row t < m, aligned; no launch writes qkv while this one runs.
            let k =
                unsafe { lane_keys::<true>(qkv_g + 4 * (row + (nk + kh) * HEAD) as u64, cell.j) };
            // SAFETY: as above, the query head.
            let q = unsafe { lane_keys::<true>(qkv_g + 4 * (row + kh * HEAD) as u64, cell.j) };
            // SAFETY: the decays of a head below m·n_v, aligned.
            let d = unsafe { lane_keys::<true>(decay_g + 4 * (head * HEAD) as u64, cell.j) };
            // SAFETY: the row's value channel of this head and column, inside its channels.
            let v = unsafe { *qkv.get_unchecked(row + (2 * nk + cell.h) * HEAD + cell.col) };
            // SAFETY: head < m·n_v.
            let b = unsafe { *beta.get_unchecked(head) };
            s = decay_row::<DECAY_KEY>(s, d, 0.0);
            let u = mul_rn_f32(v - column_sum(lane_dot(s, k)), b);
            s = update_row(s, k, u);
            let y = column_sum(lane_dot(s, q));
            if !y.is_finite() && !raised {
                fault.raise(FaultSite::LinearDelta);
                raised = true;
            }
            let at = cell.record_at(p0.wrapping_add(t as u32), nv);
            if cell.j == 0 {
                // SAFETY: one lane a column writes the row's output and its record's update.
                unsafe {
                    *o.add(head * HEAD + cell.col) = y;
                    *record.add(at + HEAD + cell.col) = u;
                }
            }
            if cell.col == 0 {
                // SAFETY: column 0's lanes own the record's keys and decays, each written once.
                unsafe {
                    put_keys(record.add(at), cell.j, k);
                    put_keys(record.add(at + 2 * HEAD), cell.j, d);
                }
            }
            t += 1;
        }
        if books {
            if commit != 0 {
                // SAFETY: this thread owns the stamp.
                unsafe { *stamp = p0 };
            }
            let mut t = 0u32;
            while (t as usize) < m {
                let p = p0.wrapping_add(t);
                // SAFETY: a slot of the marks, which this thread owns.
                unsafe { *marks.add(p as usize % RECORD_ROWS) = p };
                t += 1;
            }
        }
    }

    /// The records of `from .. to` folded into the state, which then stands at `to` (module doc).
    #[kernel]
    #[launch_bounds(128)]
    #[launch_contract(
        domain = 1,
        block = (128, 1, 1),
        requires = (
            record.len() >= 8 * n_v * 384,
            marks.len() >= 8,
            state.len() >= n_v * 16384,
            stamp.len() >= 1
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    pub fn kda_delta_settle(
        record: &[f32],
        marks: &[u32],
        n_v: u32,
        from: u32,
        to: u32,
        fault: FaultSink,
        mut state: DisjointSlice<f32>,
        mut stamp: DisjointSlice<u32>,
    ) {
        let (state, stamp) = (state.as_mut_ptr(), stamp.as_mut_ptr());
        let cell = Cell::here();
        let books = thread::blockIdx_x() == 0 && thread::threadIdx_x() == 0;
        if to.wrapping_sub(from) as usize > RECORD_ROWS {
            if books {
                fault.raise(FaultSite::DeltaStamp);
            }
            return; // uniform over the launch
        }
        if books {
            // SAFETY: the store's stamp, this thread's alone, and the marks, which no thread writes.
            if !unsafe { stands(stamp.cast_const(), marks.as_ptr(), (from, to)) } {
                fault.raise(FaultSite::DeltaStamp);
            }
            // SAFETY: this thread owns the stamp.
            unsafe { *stamp = to };
        }
        if cell.h >= n_v as usize {
            return; // block-uniform
        }
        // SAFETY: the column of a head below n_v, aligned; this thread alone writes its keys, after this.
        let s = unsafe {
            lane_keys::<false>(
                global_addr(state.cast_const()) + 4 * cell.keys_at() as u64,
                cell.j,
            )
        };
        // SAFETY: the ring's rows of n_v records, which no thread writes.
        let s = unsafe { fold(s, cell, record.as_ptr(), n_v as usize, (from, to)) };
        // SAFETY: this thread's keys of its column of a head below n_v.
        unsafe { put_keys(state.add(cell.keys_at()), cell.j, s) };
    }
}

/// A layer's records: what its rows past the state's position do to it.
pub struct KdaRecords {
    record: DeviceBuffer<f32>,
    marks: DeviceBuffer<u32>,
}

impl KdaRecords {
    /// The bytes of a layer's records at `shape`: what a plan counts.
    #[must_use]
    pub const fn bytes_at(shape: LinearShape) -> usize {
        RECORD_ROWS * (shape.n_v * RECORD * size_of::<f32>() + size_of::<u32>())
    }

    /// No row recorded. Load-time only.
    pub fn new(stream: &CudaStream, shape: LinearShape) -> Result<KdaRecords, GpuError> {
        Ok(KdaRecords {
            record: DeviceBuffer::zeroed(stream, RECORD_ROWS * shape.n_v * RECORD)?,
            marks: DeviceBuffer::from_host(stream, &[UNWRITTEN; RECORD_ROWS])?,
        })
    }

    #[must_use]
    pub fn bytes(&self) -> usize {
        self.record.num_bytes() + self.marks.num_bytes()
    }
}

/// A store's state and stamp, one lane ([`super::kda_book::KdaStore::stamped`]).
pub struct Stamped<'a> {
    pub state: &'a mut DeviceBuffer<f32>,
    pub stamp: &'a mut DeviceBuffer<u32>,
}

/// A verify's rows of one layer: the conv's output `[m][C]`, β `[m][n_v]` and the decays `[m][n_v][HEAD]`,
/// the positions (`pos[0]` the first row's), the position the state stands at in `from`, whether the rows
/// before `pos[0]` stand, and the output `[m][n_v][HEAD]`.
pub struct RecordArgs<'a> {
    pub qkv: &'a DeviceBuffer<f32>,
    pub beta: &'a DeviceBuffer<f32>,
    pub decay: &'a DeviceBuffer<f32>,
    pub from: &'a DeviceBuffer<u32>,
    pub pos: &'a DeviceBuffer<u32>,
    pub shape: LinearShape,
    pub m: usize,
    pub commit: bool,
    pub fault: FaultSink,
    pub o: &'a mut DeviceBuffer<f32>,
}

/// The loaded module, with the fault word its settles raise into: a settle runs where a body holds a stream
/// alone.
pub struct RecordKernels {
    module: record_kernels::LoadedModule,
    fault: Arc<DeviceBuffer<u32>>,
}

/// The first of `lens` shorter than its launch reads, named.
fn check_lens(what: &'static str, lens: &[(&str, usize, usize)]) -> Result<(), GpuError> {
    match lens.iter().find(|(_, got, need)| got < need) {
        None => Ok(()),
        Some((name, got, need)) => Err(GpuError::shape(
            what,
            format!("{name}.len() {got} < {need}"),
        )),
    }
}

impl RecordKernels {
    /// Load this file's device bundle on `gpu`. Load-time only.
    pub fn load(gpu: &Gpu) -> Result<RecordKernels, GpuError> {
        let ctx = gpu.context();
        // SAFETY: this package owns the embedded device bundle produced for the module above; the launchers
        // check its launch contracts.
        let module = unsafe { crate::shared_module!(record_kernels, ctx)? };
        Ok(RecordKernels {
            module,
            fault: Arc::clone(gpu.fault_word()),
        })
    }

    /// The blocks of either launch over `shape`'s value heads.
    fn grid(what: &'static str, shape: LinearShape) -> Result<LaunchConfig1D, GpuError> {
        let blocks = launch_u32(what, "grid", shape.n_v * (HEAD / COLUMNS))?;
        Ok(LaunchConfig1D::new(blocks, BLOCK, 0))
    }

    /// Enqueue `a`'s rows on `st`, recording them in `rec` (module doc). Refused by name: no row, more than
    /// the records hold, and a slice shorter than the launch reads. Asynchronous, allocation-free, capturable.
    pub fn enqueue(
        &self,
        stream: &CudaStream,
        a: RecordArgs<'_>,
        st: Stamped<'_>,
        rec: &mut KdaRecords,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "kda_records::enqueue";
        let RecordArgs {
            shape, m, o, fault, ..
        } = a;
        shape.check(WHAT)?;
        if !(1..=RECORD_ROWS).contains(&m) {
            return Err(GpuError::shape(
                WHAT,
                format!("{m} rows; the records hold {RECORD_ROWS}"),
            ));
        }
        let nv = shape.n_v;
        check_lens(
            WHAT,
            &[
                ("qkv", a.qkv.len(), m * shape.channels()),
                ("beta", a.beta.len(), m * nv),
                ("decay", a.decay.len(), m * nv * HEAD),
                ("from", a.from.len(), 1),
                ("pos", a.pos.len(), 1),
                ("o", o.len(), m * nv * HEAD),
                ("state", st.state.len(), shape.state_len()),
                ("stamp", st.stamp.len(), 1),
                ("record", rec.record.len(), RECORD_ROWS * nv * RECORD),
            ],
        )?;
        check_alignment::<U32x4, _>(WHAT, "qkv", a.qkv)?;
        check_alignment::<U32x4, _>(WHAT, "decay", a.decay)?;
        check_alignment::<U32x4, _>(WHAT, "state", st.state)?;
        check_alignment::<U32x4, _>(WHAT, "record", &rec.record)?;
        let prep = self
            .module
            .prepare_kda_delta_records(Self::grid(WHAT, shape)?)?;
        self.module.kda_delta_records(
            stream,
            &prep,
            a.qkv,
            a.beta,
            a.decay,
            launch_u32(WHAT, "n_k", shape.n_k)?,
            launch_u32(WHAT, "n_v", nv)?,
            grouped_arg(shape.map),
            launch_u32(WHAT, "m", m)?,
            u32::from(a.commit),
            a.from,
            a.pos,
            fault,
            o,
            st.state,
            st.stamp,
            &mut rec.record,
            &mut rec.marks,
        )?;
        Ok(())
    }

    /// Enqueue the fold of the rows `from .. to` of layer `l`'s `rec` into `st`, whose state stands at `from`.
    /// Nothing to fold is no launch. Refused by name: a layer the fault word cannot carry, rows past the
    /// records, and a slice shorter than the launch reads.
    /// Asynchronous, allocation-free, never inside a capture: the positions are the launch's own.
    pub fn enqueue_settle(
        &self,
        stream: &CudaStream,
        (shape, l): (LinearShape, usize),
        st: Stamped<'_>,
        rec: &KdaRecords,
        (from, to): (u32, u32),
    ) -> Result<(), GpuError> {
        const WHAT: &str = "kda_records::enqueue_settle";
        if from == to {
            return Ok(());
        }
        shape.check(WHAT)?;
        let layer = launch_u32(WHAT, "layer", l)?;
        if layer >= LAYER_HEAD {
            return Err(GpuError::shape(
                WHAT,
                format!("layer {l} does not fit the fault word (layers below {LAYER_HEAD})"),
            ));
        }
        if from > to || (to - from) as usize > RECORD_ROWS {
            return Err(GpuError::shape(
                WHAT,
                format!("the rows {from}..{to} of records of {RECORD_ROWS}"),
            ));
        }
        check_lens(
            WHAT,
            &[
                ("state", st.state.len(), shape.state_len()),
                ("stamp", st.stamp.len(), 1),
                ("record", rec.record.len(), RECORD_ROWS * shape.n_v * RECORD),
            ],
        )?;
        check_alignment::<U32x4, _>(WHAT, "state", st.state)?;
        check_alignment::<U32x4, _>(WHAT, "record", &rec.record)?;
        let prep = self
            .module
            .prepare_kda_delta_settle(Self::grid(WHAT, shape)?)?;
        self.module.kda_delta_settle(
            stream,
            &prep,
            &rec.record,
            &rec.marks,
            launch_u32(WHAT, "n_v", shape.n_v)?,
            from,
            to,
            sink_over(&self.fault, layer),
            st.state,
            st.stamp,
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
