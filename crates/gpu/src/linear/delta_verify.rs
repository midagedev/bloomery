//! A Gated DeltaNet verify's delta step (`gdn_delta_verify`): the outputs of
//! `m` rows from the committed state and the carry, each row's key, rounded
//! update scalar and head decay recorded for the replay, the state and its
//! stamps left as they are ([`super::delta`], module doc).
//!
//! Every load of a pass is on its way before the first is used. A verify is
//! short of trips to memory and not of bytes: a loop that asks for a row once
//! it is done with the one before pays a trip a row. Here a pass takes up to
//! [`HELD`] rows. The block asks for their query and key heads once, two
//! values a thread, and shares them, so what a lane keeps for a pass is a
//! value, a β and a decay a row, and the block leaves the registers of the
//! products beside it to them. The state is asked for with the first pass, at
//! lane 0: the lane word is on the same trip, and only a word that names
//! another lane costs a second.
//!
//! Geometry: the delta step's, `8·n_v` blocks of 128 threads, block `b` value
//! columns `16·(b % 8) ..` of head `b / 8`, eight lanes a column. The rule of
//! a row and its numeric contract are [`super::delta`]'s functions, and so
//! are the faults.

use super::delta::{
    COLUMNS_PER_BLOCK, KEYS_PER_LANE, LANES_PER_COLUMN, carry_beta, carry_row, column_sum,
    held_rows, lane_dot, lane_keys, rule_row, rule_update,
};
use super::{BLOCK, CARRY_ROWS, DECAY_HEAD, HEAD};
use crate::cores::global_addr;
use crate::fault::{FaultSink, FaultSite};
use crate::{GpuError, launch_u32};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::vector::{F32x2, F32x4};
use cuda_device::{DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, thread};
use cuda_host::cuda_module;
use std::sync::Arc;

/// Rows of one pass: a drafted round's, the last token's and three drafted.
const HELD: usize = 4;

/// Shared words of one pass: a row's query head, then its key head.
const PASS_WORDS: usize = HELD * 2 * HEAD;

/// The words a verify's replay reads the recorded position and row count from,
/// behind the head decay of the record's first row.
const RECORD_POS: usize = 2 * HEAD + 1;
const RECORD_ROWS: usize = 2 * HEAD + 2;

const _: () = assert!(BLOCK == 128 && HEAD == 128 && COLUMNS_PER_BLOCK == 16);

/// Lane `j`'s sixteen keys of the head the block shares at `sh`, in
/// [`lane_keys`]' order.
///
/// # Safety
///
/// `sh` is 16-byte aligned and addresses `HEAD` f32 of the block's shared
/// memory, written before the last barrier; `j < LANES_PER_COLUMN`.
#[inline(always)]
unsafe fn shared_keys(sh: *const f32, j: usize) -> [f32; KEYS_PER_LANE] {
    let mut v = [0.0f32; KEYS_PER_LANE];
    for r in 0usize..4 {
        thread::__unroll_config::<0>();
        // SAFETY: 32·r + 4·j + 3 < HEAD, a multiple of four floats from an
        // aligned base.
        let w = unsafe { *sh.add(32 * r + 4 * j).cast::<F32x4>() }.0;
        v[4 * r] = w[0];
        v[4 * r + 1] = w[1];
        v[4 * r + 2] = w[2];
        v[4 * r + 3] = w[3];
    }
    v
}

#[cuda_module]
mod delta_verify_kernels {
    use super::*;

    /// The verify of `m` rows (module doc) from lane `lane[lane_at] mod
    /// lanes` of `state`, recorded into `record`.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[allow(
        clippy::needless_range_loop,
        reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
    )]
    #[kernel]
    #[launch_bounds(128)]
    #[launch_contract(
        domain = 1,
        block = (128, 1, 1),
        requires = (
            qkv.len() >= m * (2 * n_k + n_v) * 128,
            beta.len() >= m * n_v,
            decay.len() >= m * n_v,
            lane.len() >= lane_at + 1,
            lanes >= 1,
            m >= 1,
            pos.len() >= 1,
            state.len() >= lanes * n_v * 16384,
            stamp.len() >= lanes,
            carry.len() >= 4,
            o.len() >= m * n_v * 128,
            record.len() >= m * n_v * 384
        )
    )]
    pub fn gdn_delta_verify(
        qkv: &[f32],
        beta: &[f32],
        decay: &[f32],
        state: &[f32],
        stamp: &[u32],
        lane: &[u32],
        lane_at: u32,
        lanes: u32,
        n_k: u32,
        n_v: u32,
        grouped: u32,
        m: u32,
        pos: &[u32],
        carry: &[f32],
        carried: u32,
        fault: FaultSink,
        mut o: DisjointSlice<f32>,
        mut record: DisjointSlice<f32>,
    ) {
        static mut PASS: SharedArray<f32, PASS_WORDS, 16> = SharedArray::UNINIT;
        // SAFETY: this block's own shared allocation, reached without a
        // reference.
        let sh = unsafe { SharedArray::as_raw_mut_ptr(&raw mut PASS) };
        let b = thread::blockIdx_x() as usize;
        let tid = thread::threadIdx_x() as usize;
        let (nk, nv, m) = (n_k as usize, n_v as usize, m as usize);
        let head_blocks = HEAD / COLUMNS_PER_BLOCK;
        let h = b / head_blocks;
        if h >= nv {
            return; // block-uniform
        }
        let j = tid % LANES_PER_COLUMN;
        let col = (b % head_blocks) * COLUMNS_PER_BLOCK + tid / LANES_PER_COLUMN;
        let col_at = (h * HEAD + col) * HEAD;
        let kh = if grouped != 0 { h / (nv / nk) } else { h % nk };
        let books = b == 0 && tid == 0;

        // SAFETY: lane_at < lane.len() and pos holds a word.
        let (word, p0) = unsafe { (*lane.get_unchecked(lane_at as usize), *pos.get_unchecked(0)) };
        let state_g = global_addr(state.as_ptr());
        // SAFETY: the column of lane 0, inside the state, 16-byte aligned by
        // the launcher; no thread writes the state.
        let mut s = unsafe { lane_keys::<true>(state_g + 4 * col_at as u64, j) };
        let mut stamped = if books {
            // SAFETY: a stamp a lane, and lanes >= 1.
            unsafe { *stamp.get_unchecked(0) }
        } else {
            0
        };
        let (held, held_at) = if carried != 0 {
            // SAFETY: the carry's header, its first two words.
            unsafe {
                (
                    carry.get_unchecked(0).to_bits() as usize,
                    carry.get_unchecked(1).to_bits(),
                )
            }
        } else {
            (0, 0)
        };

        // The block's two values of a row: of its query head on the first two
        // warps, of its key head on the others.
        let (half, pair) = (tid / 64, 2 * (tid % 64));
        let ch = (2 * nk + nv) * HEAD;
        let from = (half * nk + kh) * HEAD + pair;
        let v_at = (2 * nk + h) * HEAD + col;
        let o = o.as_mut_ptr();
        let record = record.as_mut_ptr();
        let mut raised = false;
        let mut at = 0usize;
        while at < m {
            let n = (m - at).min(HELD);
            let mut two = [F32x2([0.0; 2]); HELD];
            let (mut vt, mut bt, mut dh) = ([0.0f32; HELD], [0.0f32; HELD], [0.0f32; HELD]);
            for i in 0usize..HELD {
                thread::__unroll_config::<0>();
                if i < n {
                    let t = at + i;
                    // SAFETY: row t < m of qkv, `from` even and from + 1 < ch,
                    // v_at < ch; t·n_v + h < m·n_v in beta and decay.
                    unsafe {
                        two[i] = *qkv.as_ptr().add(t * ch + from).cast::<F32x2>();
                        vt[i] = *qkv.get_unchecked(t * ch + v_at);
                        bt[i] = *beta.get_unchecked(t * nv + h);
                        dh[i] = *decay.get_unchecked(t * nv + h);
                    }
                }
            }
            for i in 0usize..HELD {
                thread::__unroll_config::<0>();
                if i < n {
                    // SAFETY: row i's words, two a thread, inside PASS.
                    unsafe {
                        *sh.add((2 * i + half) * HEAD + pair).cast::<F32x2>() = two[i];
                    }
                }
            }
            thread::sync_threads();
            if at == 0 {
                let c = word % lanes;
                if word >= lanes && tid == 0 {
                    fault.raise(FaultSite::DeltaLane);
                }
                if c != 0 {
                    // SAFETY: as lane 0's, at lane c < lanes.
                    s = unsafe {
                        let lane_len = nv * HEAD * HEAD;
                        lane_keys::<true>(state_g + 4 * (c as usize * lane_len + col_at) as u64, j)
                    };
                    if books {
                        // SAFETY: c < lanes.
                        stamped = unsafe { *stamp.get_unchecked(c as usize) };
                    }
                }
                let rows = held_rows(held, held_at, p0);
                if books {
                    if rows.is_none() {
                        fault.raise(FaultSite::LinearDelta);
                    }
                    if stamped != p0 {
                        fault.raise(FaultSite::DeltaStamp);
                    }
                    // SAFETY: the record's position and row count, which no
                    // row's key, update or decay words hold; this thread's.
                    unsafe {
                        *record.add(RECORD_POS).cast::<u32>() = p0;
                        *record.add(RECORD_ROWS).cast::<u32>() = m as u32;
                    }
                }
                let rows = rows.unwrap_or(0);
                let kv = (nk + nv) * HEAD;
                let carry_g = global_addr(carry.as_ptr());
                let mut t = 0usize;
                while t < rows {
                    let (row, b_at) = (carry_row(t, kv), carry_beta(t, h, kv, nv));
                    // SAFETY: row t < CARRY_ROWS of a whole carry: this
                    // lane's keys of key head kh, 16-byte aligned, the
                    // column's value, and the head's β and decay.
                    let (k, v, bt, dh) = unsafe {
                        (
                            lane_keys::<true>(carry_g + 4 * (row + kh * HEAD) as u64, j),
                            *carry.get_unchecked(row + nk * HEAD + h * HEAD + col),
                            *carry.get_unchecked(b_at),
                            *carry.get_unchecked(b_at + CARRY_ROWS * nv),
                        )
                    };
                    s = rule_row::<DECAY_HEAD>(s, k, [0.0; KEYS_PER_LANE], dh, (v, bt));
                    t += 1;
                }
            }
            for i in 0usize..HELD {
                thread::__unroll_config::<0>();
                if i < n {
                    let t = at + i;
                    // SAFETY: row i of the pass, shared before the barrier.
                    let (q, k) = unsafe {
                        (
                            shared_keys(sh.add(2 * i * HEAD), j),
                            shared_keys(sh.add((2 * i + 1) * HEAD), j),
                        )
                    };
                    let zeros = [0.0; KEYS_PER_LANE];
                    let (next, u) = rule_update::<DECAY_HEAD>(s, k, zeros, dh[i], (vt[i], bt[i]));
                    s = next;
                    let y = column_sum(lane_dot(s, q));
                    if !y.is_finite() && !raised {
                        fault.raise(FaultSite::LinearDelta);
                        raised = true;
                    }
                    let rec = (t * nv + h) * 3 * HEAD;
                    if col == 0 {
                        for r in 0usize..4 {
                            thread::__unroll_config::<0>();
                            // SAFETY: the record's keys of row t < m, column
                            // zero's lanes four each, on a 16-byte bound of
                            // the launcher's aligned base.
                            unsafe {
                                *record.add(rec + 32 * r + 4 * j).cast::<F32x4>() =
                                    F32x4([k[4 * r], k[4 * r + 1], k[4 * r + 2], k[4 * r + 3]]);
                            }
                        }
                    }
                    if j == 0 {
                        // SAFETY: one lane a (row, column): its output, its
                        // update scalar, and column zero's the head decay.
                        unsafe {
                            *o.add((t * nv + h) * HEAD + col) = y;
                            *record.add(rec + HEAD + col) = u;
                            if col == 0 {
                                *record.add(rec + 2 * HEAD) = dh[i];
                            }
                        }
                    }
                }
            }
            at += HELD;
            if at < m {
                // The next pass writes the words this one read.
                thread::sync_threads();
            }
        }
    }
}

/// The launch's arguments as
/// [`super::delta::DeltaKernels::enqueue_delta_recovery`] has checked them.
pub(super) struct DeltaVerifyArgs<'a> {
    pub(super) qkv: &'a DeviceBuffer<f32>,
    pub(super) beta: &'a DeviceBuffer<f32>,
    pub(super) decay: &'a DeviceBuffer<f32>,
    pub(super) state: &'a DeviceBuffer<f32>,
    pub(super) stamp: &'a DeviceBuffer<u32>,
    pub(super) lane: &'a DeviceBuffer<u32>,
    pub(super) lane_at: usize,
    pub(super) lanes: usize,
    pub(super) n_k: usize,
    pub(super) n_v: usize,
    pub(super) grouped: u32,
    pub(super) m: usize,
    pub(super) pos: &'a DeviceBuffer<u32>,
    pub(super) carry: Option<&'a DeviceBuffer<f32>>,
    pub(super) fault: FaultSink,
    pub(super) o: &'a mut DeviceBuffer<f32>,
    pub(super) record: &'a mut DeviceBuffer<f32>,
}

/// The loaded module. Owns no stream: each enqueue takes the engine stream.
pub(super) struct DeltaVerifyKernels {
    module: delta_verify_kernels::LoadedModule,
}

impl DeltaVerifyKernels {
    /// Load this file's device bundle into `ctx`. Load-time only.
    pub(super) fn load(ctx: &Arc<CudaContext>) -> Result<DeltaVerifyKernels, GpuError> {
        // SAFETY: this package owns the embedded device bundle produced for
        // the module above; the launcher checks its launch contract.
        let module = unsafe { crate::shared_module!(delta_verify_kernels, ctx)? };
        Ok(DeltaVerifyKernels { module })
    }

    /// Enqueue a verify, `8·n_v` blocks of 128 threads; the caller has checked
    /// every length and the 16-byte bases of the rows, the state, the carry
    /// and the record. Asynchronous, allocation-free, capturable.
    pub(super) fn enqueue(
        &self,
        stream: &CudaStream,
        a: DeltaVerifyArgs<'_>,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "linear::delta_verify";
        let grid = launch_u32(WHAT, "grid", a.n_v * (HEAD / COLUMNS_PER_BLOCK))?;
        let cfg = LaunchConfig1D::new(grid, BLOCK, 0);
        self.module.gdn_delta_verify(
            stream,
            &self.module.prepare_gdn_delta_verify(cfg)?,
            a.qkv,
            a.beta,
            a.decay,
            a.state,
            a.stamp,
            a.lane,
            launch_u32(WHAT, "lane_at", a.lane_at)?,
            launch_u32(WHAT, "lanes", a.lanes)?,
            launch_u32(WHAT, "n_k", a.n_k)?,
            launch_u32(WHAT, "n_v", a.n_v)?,
            a.grouped,
            launch_u32(WHAT, "m", a.m)?,
            a.pos,
            a.carry.unwrap_or(a.qkv),
            u32::from(a.carry.is_some()),
            a.fault,
            a.o,
            a.record,
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::delta::{
        DeltaArgs, DeltaKernels, DeltaLanesArgs, NEVER, recovery_record_len,
    };
    use super::super::{KHeadMap, LinearShape};
    use super::*;
    use crate::Gpu;
    use crate::overlap::tests::bits;

    const P0: u32 = 40;

    /// `n` values of both signs in ±`scale`.
    fn values(n: usize, seed: u32, scale: f32) -> Vec<f32> {
        (0..n as u32)
            .map(|i| {
                let h = (i ^ seed.wrapping_mul(0x01b3_1fd5)).wrapping_mul(0x9e37_79b9);
                let h = (h ^ (h >> 15)).wrapping_mul(0x85eb_ca6b);
                ((h >> 8) as f32 / (1u32 << 23) as f32 - 1.0) * scale
            })
            .collect()
    }

    /// The verify's outputs are those of the step over the same rows, bit for bit, and its record replays to the state
    /// that step leaves; the verify itself leaves the state and the stamps as they were. At one row, a full pass, one
    /// more and two passes and a row, for tiled and grouped value heads, from the only lane and from the last of three,
    /// with a carry it takes and without one. A stamp at another position, a lane word past the lanes and a value that
    /// is not finite each raise a fault, and a clean call none. Mutants: `at += HELD` one less; the barrier between two
    /// passes taken out; the state read again at lane 0 for every word; the update scalar recorded before β; the key
    /// words written in `two`'s order at the query's place.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_the_verify_is_the_step_and_its_record_the_state() {
        let gpu = Gpu::new().expect("card");
        let st = gpu.stream();
        let delta = DeltaKernels::load(gpu.context()).expect("the modules");
        let up = |v: &[f32]| DeviceBuffer::from_host(st, v).expect("an input");
        for (n_k, n_v, map) in [(4, 8, KHeadMap::Tiled), (2, 8, KHeadMap::Grouped)] {
            let shape = LinearShape { n_k, n_v, map };
            for (m, lanes, c, carried) in [
                (1, 1, 0, false),
                (HELD, 1, 0, true),
                (HELD + 1, 3, 2, true),
                (2 * HELD + 1, 1, 0, false),
            ] {
                let case = format!("{map:?} m={m} lane {c} of {lanes} carry {carried}");
                let mut rows = values(m * shape.channels(), 1, 0.1);
                let qkv = up(&rows);
                rows[(m - 1) * shape.channels() + 2 * n_k * HEAD + 5] = f32::NAN;
                let bad = up(&rows);
                let beta = up(&values(m * n_v, 2, 0.5));
                let decay: Vec<f32> = values(m * n_v, 3, 0.05).iter().map(|v| 0.9 + v).collect();
                let decay = up(&decay);
                let pos = DeviceBuffer::from_host(st, &[P0]).expect("the position");
                let word = |w: u32| DeviceBuffer::from_host(st, &[w]).expect("the lane");
                let mut carry = values(shape.carry_len(), 4, 0.05);
                carry[0] = f32::from_bits(3);
                carry[1] = f32::from_bits(P0);
                let carry = up(&carry);
                let carry = carried.then_some(&carry);
                let first = values(lanes * shape.state_len(), 5, 0.1);
                let stamps = |at: u32| {
                    let mut v = vec![NEVER; lanes];
                    v[c] = at;
                    DeviceBuffer::from_host(st, &v).expect("the stamps")
                };
                let mut record =
                    DeviceBuffer::<f32>::zeroed(st, recovery_record_len(shape, m)).expect("record");
                let mut o = up(&vec![-7.25; m * n_v * HEAD]);
                let mut run = |(each, recovery): (bool, bool),
                               (qkv, lane): (&DeviceBuffer<f32>, u32),
                               state: &mut DeviceBuffer<f32>,
                               stamp: &mut DeviceBuffer<u32>|
                 -> (Vec<u32>, bool) {
                    let args = DeltaLanesArgs {
                        delta: DeltaArgs {
                            qkv,
                            beta: &beta,
                            decay: &decay,
                            lane: &word(lane),
                            lane_at: 0,
                            lanes,
                            shape,
                            m,
                            fault: gpu.unlabelled_sink(),
                            o: &mut o,
                            state,
                        },
                        each,
                        pos: &pos,
                        stamp,
                    };
                    if recovery {
                        delta.enqueue_delta_recovery(st, args, carry, &mut record)
                    } else {
                        delta.enqueue_delta_lanes(st, args, carry)
                    }
                    .expect("a launch");
                    st.synchronize().expect("its end");
                    let fault = gpu.take_fault().expect("the fault word");
                    (bits(st, &o), fault.is_some())
                };
                let (mut a, mut a_stamp) = (up(&first), stamps(P0));
                let want = run((false, false), (&qkv, c as u32), &mut a, &mut a_stamp);
                assert!(!want.1, "{case}: the step");
                let (mut b, mut b_stamp) = (up(&first), stamps(P0));
                let got = run((true, true), (&qkv, c as u32), &mut b, &mut b_stamp);
                assert!(!got.1, "{case}: the verify");
                let part = |g: &[u32], w: &[u32]| g.iter().zip(w).filter(|(g, w)| g != w).count();
                assert_eq!(part(&got.0, &want.0), 0, "{case}: outputs part");
                assert_eq!(
                    part(&bits(st, &b), &bits(st, &up(&first))),
                    0,
                    "{case}: state written"
                );
                let stamp = b_stamp.to_host_vec(st).expect("readback");
                assert_eq!(stamp[c], P0, "{case}: stamp written");
                // The replay leaves the lane of the verify's last row, the step its own.
                assert!(
                    !run((false, true), (&qkv, c as u32), &mut b, &mut b_stamp).1,
                    "{case}"
                );
                let len = shape.state_len();
                let to = (c + m - 1) % lanes;
                let (a, b) = (bits(st, &a), bits(st, &b));
                let (a, b) = (&a[c * len..(c + 1) * len], &b[to * len..(to + 1) * len]);
                assert_eq!(part(b, a), 0, "{case}: replayed states part");

                let mut s = up(&first);
                let verify = (true, true);
                assert!(
                    run(verify, (&qkv, c as u32), &mut s, &mut stamps(P0 + 1)).1,
                    "{case}"
                );
                assert!(
                    run(verify, (&qkv, (c + lanes) as u32), &mut s, &mut stamps(P0)).1,
                    "{case}"
                );
                assert!(
                    run(verify, (&bad, c as u32), &mut s, &mut stamps(P0)).1,
                    "{case}"
                );
            }
        }
    }
}
