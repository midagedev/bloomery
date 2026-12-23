//! A delta layer's conv and delta step of one token in one launch
//! (`gdn_conv_delta`): what `gdn_conv_prep` then `gdn_delta_lanes` leave in
//! the ring, the state, the stamps and `o`, bit for bit, without the conv's
//! rows in memory.
//!
//! Why one launch: at one token both are short of memory work and wait for
//! it, the conv for its ring rows, the step for its state. Here the block
//! asks for both at once.
//!
//! Geometry: the delta step's, `8·n_v` blocks of 128 threads, block `b` value
//! columns `16·(b % 8) ..` of head `b / 8`. Each block computes for itself
//! what its rule reads of the token: warp 0 the query head and warp 1 the key
//! head ([`super::conv`]'s warp over those heads, its norm included), lanes
//! 0..16 of warp 2 the block's own value channels, and lane 0 of warp 3 the
//! head's β and decay; into shared memory, one barrier, then the rule
//! ([`super::delta`]'s body over [`StepRow`]). The eight blocks of a head and
//! the value heads that share a key head read the same query and key inputs,
//! from the cache after the first.
//!
//! The ring: a value channel's new slot is written by the lane that computes
//! it, a query or key head's by the first block that reads the head. The
//! token's own slot is no block's input (the conv reads it from `x`), so the
//! write needs no order against another block's reads.
//!
//! No silent failure: the conv's faults raise
//! [`FaultSite::LinearConv`] and the step's its own, as the two launches do.

use super::conv::{conv_channel_of, head_norm, kda_beta, kda_decay};
use super::delta::{
    COLUMNS_PER_BLOCK, DeltaArgs, DeltaLanesArgs, KEYS_PER_LANE, LaneRow, RowSource,
    check_gdn_lanes, delta_lanes_over, grouped_arg, key_of,
};
use super::{
    BLOCK, CONV_ROWS, CONV_TAPS, DECAY_HEAD, HEAD, KDA_BETA_X1, KDA_GATE_SOFTPLUS, LinearShape,
    RING_ROWS, ring_input,
};
use crate::fault::{FaultSink, FaultSite};
use crate::{GpuError, launch_u32};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{
    DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, thread, warp,
};
use cuda_host::cuda_module;
use std::sync::Arc;

/// Blocks a value head's columns take.
const HEAD_BLOCKS: usize = HEAD / COLUMNS_PER_BLOCK;

/// Shared words of one block: the query head, the key head, the block's
/// value columns, β and the decay.
const ROW_WORDS: usize = 2 * HEAD + COLUMNS_PER_BLOCK + 2;
const V_AT: usize = 2 * HEAD;
const B_AT: usize = V_AT + COLUMNS_PER_BLOCK;

/// The conv inputs one lane asked for before anything of the block waits:
/// four channels' four taps and weights, or β's and the decay's raw values.
#[derive(Clone, Copy)]
struct ConvReads {
    xs: [[f32; CONV_TAPS]; 4],
    wv: [[f32; CONV_TAPS]; 4],
    /// `b, a, dt, ssm_a` on lane 0 of warp 3.
    ba: [f32; 4],
}

/// The token's row for the rule: the lane's reads and where its block's
/// shared row, its ring slot and its heads are.
#[derive(Clone, Copy)]
struct StepRow {
    reads: ConvReads,
    /// The warp's conv head, the channel its lane 0 starts at, and whether
    /// this block writes its ring slot.
    hp: usize,
    at: usize,
    owns: bool,
    n_k: usize,
    eps: f32,
    slot: *mut f32,
    sh: *mut f32,
    fault: FaultSink,
}

/// The channels of a warp's conv head a lane owns: four of a query or key
/// head, one of the block's sixteen value columns on lanes 0..16, none on
/// warp 3.
#[inline(always)]
fn channels(wi: usize, lane: usize) -> usize {
    match wi {
        0 | 1 => 4,
        2 if lane < COLUMNS_PER_BLOCK => 1,
        _ => 0,
    }
}

impl RowSource for StepRow {
    const EARLY: bool = false;

    #[allow(
        clippy::needless_range_loop,
        reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
    )]
    #[inline(always)]
    unsafe fn row<const DECAY: u32>(self, _t: usize) -> LaneRow {
        const { assert!(DECAY == DECAY_HEAD) };
        let tid = thread::threadIdx_x() as usize;
        let (wi, lane) = (tid / 32, tid % 32);
        let r = self.reads;
        let n = channels(wi, lane);
        let mut ok = true;
        let mut vals = [0.0f32; 4];
        let mut sumsq = 0.0f64;
        for i in 0usize..4 {
            thread::__unroll_config::<0>();
            if i < n {
                let s = conv_channel_of(r.xs[i], r.wv[i], &mut ok);
                vals[i] = s;
                sumsq += f64::from(cuda_device::float::mul_rn_f32(s, s));
            }
        }
        if wi < 2 {
            head_norm(&mut vals, sumsq, self.hp, self.n_k, self.eps, &mut ok);
        }
        for i in 0usize..4 {
            thread::__unroll_config::<0>();
            if i < n {
                let c = lane + 32 * i;
                // SAFETY: warp 0 writes words 0..128 of the block's row, warp 1
                // the next 128, warp 2's lanes 0..16 the value words: each one
                // lane's. The ring slot's channel at + c is this lane's alone
                // where the block owns it (`owns`), and no thread of the launch
                // reads the token's own slot.
                unsafe {
                    *self.sh.add(wi * HEAD + c) = vals[i];
                    if self.owns {
                        *self.slot.add(self.at + c) = r.xs[i][CONV_TAPS - 1];
                    }
                }
            }
        }
        if wi == 3 && lane == 0 {
            let [b, a, dt, sa] = r.ba;
            let bt = kda_beta::<KDA_BETA_X1>(b);
            let dc = kda_decay::<KDA_GATE_SOFTPLUS>(a, dt, sa, 0.0);
            let fin = crate::fault::quad_finite(r.ba) & bt.is_finite() & dc.is_finite();
            ok &= fin;
            // SAFETY: the row's last two words, this thread's alone.
            unsafe {
                *self.sh.add(B_AT) = if fin { bt } else { f32::NAN };
                *self.sh.add(B_AT + 1) = if fin { dc } else { f32::NAN };
            }
        }
        if !ok {
            self.fault.raise(FaultSite::LinearConv);
        }
        thread::sync_threads();
        let j = lane % super::delta::LANES_PER_COLUMN;
        let (mut q, mut k) = ([0.0f32; KEYS_PER_LANE], [0.0f32; KEYS_PER_LANE]);
        for i in 0..KEYS_PER_LANE {
            thread::__unroll_config::<0>();
            // SAFETY: key_of < HEAD: inside the query and the key words,
            // written before the barrier.
            unsafe {
                q[i] = *self.sh.add(key_of(j, i));
                k[i] = *self.sh.add(HEAD + key_of(j, i));
            }
        }
        let col = wi * 4 + lane / super::delta::LANES_PER_COLUMN;
        // SAFETY: col < 16 and the last two words, written before the barrier.
        let (vt, bt, dh) = unsafe {
            (
                *self.sh.add(V_AT + col),
                *self.sh.add(B_AT),
                *self.sh.add(B_AT + 1),
            )
        };
        LaneRow {
            k,
            q,
            dk: [0.0; KEYS_PER_LANE],
            vt,
            bt,
            dh,
        }
    }
}

#[cuda_module]
mod conv_step_kernels {
    use super::*;

    /// The conv and the delta step of one token (module doc) on lane
    /// `lane[0] mod lanes` of `state`, in place.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[allow(
        clippy::needless_range_loop,
        reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
    )]
    #[kernel]
    #[allow(
        clippy::manual_is_multiple_of,
        reason = "device code: the remainder of a divisor that is never 0, with no call for the codegen to inline"
    )]
    #[launch_bounds(128)]
    #[launch_contract(
        domain = 1,
        block = (128, 1, 1),
        requires = (
            x.len() >= (2 * n_k + n_v) * 128,
            w.len() >= 4 * (2 * n_k + n_v) * 128,
            ba.len() >= 2 * n_v,
            dt_bias.len() >= n_v,
            ssm_a.len() >= n_v,
            lane.len() >= 1,
            lanes >= 1,
            pos.len() >= 1,
            carry.len() >= 4,
            ring.len() >= 11 * (2 * n_k + n_v) * 128,
            o.len() >= n_v * 128,
            state.len() >= lanes * n_v * 16384,
            stamp.len() >= lanes
        )
    )]
    pub fn gdn_conv_delta(
        x: &[f32],
        w: &[f32],
        ba: &[f32],
        dt_bias: &[f32],
        ssm_a: &[f32],
        eps: f32,
        lane: &[u32],
        lanes: u32,
        n_k: u32,
        n_v: u32,
        grouped: u32,
        pos: &[u32],
        carry: &[f32],
        carried: u32,
        fault: FaultSink,
        mut ring: DisjointSlice<f32>,
        mut o: DisjointSlice<f32>,
        mut state: DisjointSlice<f32>,
        mut stamp: DisjointSlice<u32>,
    ) {
        static mut ROW: SharedArray<f32, ROW_WORDS> = SharedArray::UNINIT;
        let b = thread::blockIdx_x() as usize;
        let tid = thread::threadIdx_x() as usize;
        let (wi, ln) = (tid / 32, warp::lane_id() as usize);
        let (nk, nv) = (n_k as usize, n_v as usize);
        let h = b / HEAD_BLOCKS;
        if h >= nv {
            return; // block-uniform
        }
        let share = nv / nk;
        let (kh, first) = if grouped != 0 {
            (h / share, h % share == 0)
        } else {
            (h % nk, h < nk)
        };
        let ch = (2 * nk + nv) * HEAD;
        // The warp's conv head and its lane 0's channel.
        let (hp, at, owns) = match wi {
            0 => (kh, kh * HEAD, first && b % HEAD_BLOCKS == 0),
            1 => (nk + kh, (nk + kh) * HEAD, first && b % HEAD_BLOCKS == 0),
            _ => (
                2 * nk + h,
                (2 * nk + h) * HEAD + (b % HEAD_BLOCKS) * COLUMNS_PER_BLOCK,
                true,
            ),
        };
        // SAFETY: pos holds a word by the launch contract.
        let p = unsafe { *pos.get_unchecked(0) } as usize;
        let ringp = ring.as_mut_ptr();
        let mut reads = ConvReads {
            xs: [[0.0; CONV_TAPS]; 4],
            wv: [[0.0; CONV_TAPS]; 4],
            ba: [0.0; 4],
        };
        let n = channels(wi, ln);
        for i in 0usize..4 {
            thread::__unroll_config::<0>();
            if i < n {
                let c = at + ln + 32 * i;
                for j in 0..CONV_TAPS {
                    thread::__unroll_config::<0>();
                    let d = CONV_ROWS - j;
                    // SAFETY: c < ch: the token's row for d = 0, else a slot of
                    // the ring's RING_ROWS rows of ch; tap j of channel c is
                    // weight 4c + j < 4·ch <= w.len().
                    unsafe {
                        reads.xs[i][j] = if d == 0 {
                            *x.get_unchecked(c)
                        } else {
                            ring_input(ringp, RING_ROWS, p, d, ch, c)
                        };
                        reads.wv[i][j] = *w.get_unchecked(4 * c + j);
                    }
                }
            }
        }
        if wi == 3 && ln == 0 {
            // SAFETY: h < n_v: β's and α's values of the one row, the bias and
            // the scale of head h, by the launch contract.
            unsafe {
                reads.ba = [
                    *ba.get_unchecked(h),
                    *ba.get_unchecked(nv + h),
                    *dt_bias.get_unchecked(h),
                    *ssm_a.get_unchecked(h),
                ];
            }
        }
        let row = StepRow {
            reads,
            hp,
            at,
            owns,
            n_k: nk,
            eps,
            // SAFETY: the token's slot, a row of the ring.
            slot: unsafe { ringp.add(p % RING_ROWS * ch) },
            // SAFETY: this block's own shared allocation, reached without a
            // reference.
            sh: unsafe { SharedArray::as_raw_mut_ptr(&raw mut ROW) },
            fault,
        };
        // SAFETY: the launch contract holds the lengths the body names, the
        // lane word, `lanes >= 1`, `pos[0]` and `lanes` stamps; `o`, `state`
        // and `stamp` are this launch's own outputs; the launcher checks n_k
        // divides n_v, a carried launch's whole carry, the block and the grid.
        // `row` computes the one token's inputs, every thread of the block
        // calling it once.
        unsafe {
            delta_lanes_over::<DECAY_HEAD, false, _>(
                row,
                lane,
                0,
                lanes,
                n_k,
                n_v,
                grouped,
                (1, 0, 0),
                b,
                pos,
                (carry, carried),
                fault,
                o.as_mut_ptr(),
                state.as_mut_ptr(),
                stamp.as_mut_ptr(),
                core::ptr::null_mut(),
            );
        }
    }
}

/// [`ConvStepKernels::enqueue`]'s conv inputs: one token's channels `x`, its
/// joined β and α rows `ba` (`2·n_v` values), the taps, the decay's bias and
/// scale, the norm's epsilon and the ring.
pub struct ConvStepArgs<'a> {
    pub x: &'a DeviceBuffer<f32>,
    pub ba: &'a DeviceBuffer<f32>,
    pub w: &'a DeviceBuffer<f32>,
    pub dt_bias: &'a DeviceBuffer<f32>,
    pub ssm_a: &'a DeviceBuffer<f32>,
    pub eps: f32,
    pub ring: &'a mut DeviceBuffer<f32>,
}

/// The loaded module. Owns no stream: each enqueue takes the engine stream.
pub struct ConvStepKernels {
    module: conv_step_kernels::LoadedModule,
}

impl ConvStepKernels {
    /// Load this file's device bundle into `ctx`. Load-time only.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<ConvStepKernels, GpuError> {
        // SAFETY: this package owns the embedded device bundle produced for
        // the module above; the launcher checks its launch contract.
        let module = unsafe { crate::shared_module!(conv_step_kernels, ctx)? };
        Ok(ConvStepKernels { module })
    }

    /// Enqueue the conv and the delta step of one token (module doc), the
    /// step `args`' in place, taking first the rows `carry` holds
    /// ([`super::delta::DeltaKernels::enqueue_delta_lanes`]). `args`' `qkv`,
    /// `beta` and `decay` are the conv's rows, checked for their size and not
    /// written. Refused by name: what that launch refuses, more than one
    /// token, row mode, a lane word past the first, and a conv input shorter
    /// than the launch reads. Asynchronous, allocation-free, capturable.
    pub fn enqueue(
        &self,
        stream: &CudaStream,
        conv: ConvStepArgs<'_>,
        args: DeltaLanesArgs<'_>,
        carry: Option<&DeviceBuffer<f32>>,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "linear::conv_step";
        check_gdn_lanes(WHAT, &args, carry, false)?;
        let DeltaLanesArgs {
            delta:
                DeltaArgs {
                    lane,
                    lane_at,
                    lanes,
                    shape,
                    m,
                    fault,
                    o,
                    state,
                    ..
                },
            each,
            pos,
            stamp,
        } = args;
        if m != 1 || each || lane_at != 0 {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "m={m}, row mode {each}, lane word {lane_at}: one token in place on word 0"
                ),
            ));
        }
        check_conv(WHAT, shape, &conv)?;
        let grid = launch_u32(WHAT, "grid", shape.n_v * HEAD_BLOCKS)?;
        let prep = self
            .module
            .prepare_gdn_conv_delta(LaunchConfig1D::new(grid, BLOCK, 0))?;
        self.module.gdn_conv_delta(
            stream,
            &prep,
            conv.x,
            conv.w,
            conv.ba,
            conv.dt_bias,
            conv.ssm_a,
            conv.eps,
            lane,
            launch_u32(WHAT, "lanes", lanes)?,
            launch_u32(WHAT, "n_k", shape.n_k)?,
            launch_u32(WHAT, "n_v", shape.n_v)?,
            grouped_arg(shape.map),
            pos,
            carry.unwrap_or(conv.x),
            u32::from(carry.is_some()),
            fault,
            conv.ring,
            o,
            state,
            stamp,
        )?;
        Ok(())
    }
}

/// Refuse by name a conv input shorter than one token's launch reads.
fn check_conv(
    what: &'static str,
    shape: LinearShape,
    a: &ConvStepArgs<'_>,
) -> Result<(), GpuError> {
    let ch = shape.conv_heads() * HEAD;
    let lens = [
        ("x", a.x.len(), ch),
        ("w", a.w.len(), CONV_TAPS * ch),
        ("ba", a.ba.len(), 2 * shape.n_v),
        ("dt_bias", a.dt_bias.len(), shape.n_v),
        ("ssm_a", a.ssm_a.len(), shape.n_v),
        ("ring", a.ring.len(), shape.ring_len()),
    ];
    match lens.into_iter().find(|(_, got, need)| got < need) {
        Some((name, got, need)) => Err(GpuError::shape(
            what,
            format!("{name}.len() {got} < {need}"),
        )),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::super::conv::{ConvArgs, ConvRows};
    use super::super::delta::NEVER;
    use super::super::{CARRY_ROWS, KHeadMap, LinearKernels};
    use super::*;
    use crate::{Gpu, Window};

    const LANES: usize = 3;
    const EPS: f32 = 1e-6;

    /// `n` values of both signs in ±`scale`.
    fn values(n: usize, seed: u32, scale: f32) -> Vec<f32> {
        let mut s = 0x9E37_79B9_7F4A_7C15u64 ^ u64::from(seed);
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 40) as f32 / (1u32 << 23) as f32 - 1.0) * scale
            })
            .collect()
    }

    /// One arm's store and the token's output.
    struct Store {
        state: DeviceBuffer<f32>,
        stamp: DeviceBuffer<u32>,
        ring: DeviceBuffer<f32>,
        o: DeviceBuffer<f32>,
    }

    impl Store {
        fn new(st: &CudaStream, s: LinearShape, lane: usize) -> Store {
            let mut stamp = vec![NEVER; LANES];
            stamp[lane] = 0;
            Store {
                state: DeviceBuffer::from_host(st, &values(LANES * s.state_len(), 5, 0.3))
                    .expect("the state"),
                stamp: DeviceBuffer::from_host(st, &stamp).expect("the stamps"),
                ring: DeviceBuffer::from_host(st, &values(s.ring_len(), 6, 1.0)).expect("the ring"),
                o: DeviceBuffer::from_host(st, &vec![-7.25f32; s.n_v * HEAD]).expect("o"),
            }
        }

        fn bits(&self, st: &CudaStream) -> [Vec<u32>; 4] {
            let f = |b: &DeviceBuffer<f32>| -> Vec<u32> {
                let v = b.to_host_vec(st).expect("a readback");
                v.into_iter().map(f32::to_bits).collect()
            };
            let stamp = self.stamp.to_host_vec(st).expect("a readback");
            [f(&self.o), f(&self.ring), f(&self.state), stamp]
        }
    }

    /// The launch leaves the ring, the state, the stamps and `o` that
    /// `gdn_conv_prep` then `gdn_delta_lanes` leave, bit for bit, over more
    /// steps than the ring has rows, for tiled and grouped value heads, on a
    /// lane past the first, with a carry the step takes and one that stands at
    /// another position; an input that is not finite faults in both. Refused
    /// by name: two tokens, a lane word past the first, a short `ba`. Mutants:
    /// the ring slot written from tap 1 (`r.xs[i][0]`); the value heads of a
    /// group all writing a query head's slot of the first (`owns` always
    /// false); the key head read from the query head's words.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_the_conv_step_is_the_conv_and_the_step() {
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let st = gpu.stream();
        let lin = LinearKernels::load(gpu.context()).expect("the modules");
        let sink = gpu.unlabelled_sink();
        for (n_k, n_v, map) in [
            (16, 32, KHeadMap::Tiled),
            (8, 32, KHeadMap::Grouped),
            (4, 4, KHeadMap::Tiled),
        ] {
            let shape = LinearShape { n_k, n_v, map };
            let (ch, lane) = (shape.channels(), 1usize);
            let up = |v: &[f32]| DeviceBuffer::from_host(st, v).expect("an input");
            let w = up(&values(CONV_TAPS * ch, 1, 0.8));
            let (dt_bias, ssm_a) = (up(&values(n_v, 2, 0.5)), up(&values(n_v, 3, 0.9)));
            let lane_word = DeviceBuffer::from_host(st, &[lane as u32]).expect("the lane");
            let (mut two, mut one) = (Store::new(st, shape, lane), Store::new(st, shape, lane));
            let mut conv = DeviceBuffer::<f32>::zeroed(st, ch).expect("rows");
            let mut beta = DeviceBuffer::<f32>::zeroed(st, n_v).expect("beta");
            let mut decay = DeviceBuffer::<f32>::zeroed(st, n_v).expect("decay");
            let steps = RING_ROWS + 3;
            for p in 0..=steps {
                let bad = p == steps;
                let case = format!("{shape:?}, position {p}");
                let mut x = values(ch, 100 + p as u32, 2.0);
                if bad {
                    x[ch - 3] = f32::INFINITY;
                }
                let x = up(&x);
                let ba = up(&values(2 * n_v, 200 + p as u32, 1.5));
                let pos = DeviceBuffer::from_host(st, &[p as u32]).expect("the position");
                // A carry of p % CARRY_ROWS rows at this position, or at the next.
                let mut c = values(shape.carry_len(), 300 + p as u32, 0.05);
                c[0] = f32::from_bits((p % (CARRY_ROWS + 1)) as u32);
                c[1] = f32::from_bits(p as u32 + u32::from(p % 4 == 1));
                let carry = up(&c);
                let carry = (p % 3 != 0).then_some(&carry);
                let (b, a) = (
                    Window::of(&ba, 0, n_v).expect("beta's row"),
                    Window::of(&ba, 4 * n_v, n_v).expect("alpha's row"),
                );
                lin.conv
                    .enqueue_conv_prep(
                        st,
                        ConvArgs {
                            x: ConvRows::F32(&x),
                            b_raw: &b,
                            a_raw: &a,
                            ba_pitch: 2 * n_v,
                            w: &w,
                            dt_bias: &dt_bias,
                            ssm_a: &ssm_a,
                            pos: &pos,
                            shape,
                            eps: EPS,
                            m: 1,
                            fault: sink,
                            y: &mut conv,
                            beta: &mut beta,
                            decay: &mut decay,
                            ring: &mut two.ring,
                        },
                    )
                    .expect("the conv");
                let step = |s: &mut Store, one: bool, m: usize, lane_at: usize, ba: &_| {
                    let args = DeltaLanesArgs {
                        delta: DeltaArgs {
                            qkv: &conv,
                            beta: &beta,
                            decay: &decay,
                            lane: &lane_word,
                            lane_at,
                            lanes: LANES,
                            shape,
                            m,
                            fault: sink,
                            o: &mut s.o,
                            state: &mut s.state,
                        },
                        each: false,
                        pos: &pos,
                        stamp: &mut s.stamp,
                    };
                    if !one {
                        return lin.delta.enqueue_delta_lanes(st, args, carry);
                    }
                    let conv = ConvStepArgs {
                        x: &x,
                        ba,
                        w: &w,
                        dt_bias: &dt_bias,
                        ssm_a: &ssm_a,
                        eps: EPS,
                        ring: &mut s.ring,
                    };
                    lin.conv_step.enqueue(st, conv, args, carry)
                };
                step(&mut two, false, 1, 0, &ba).expect("the step");
                st.synchronize().expect("synchronized");
                let f0 = gpu.take_fault().expect("the fault word");
                step(&mut one, true, 1, 0, &ba).expect("the one launch");
                st.synchronize().expect("synchronized");
                let f1 = gpu.take_fault().expect("the fault word");
                assert_eq!(f0.is_some(), bad, "{case}: {f0:?}");
                assert_eq!(f1.is_some(), bad, "{case}: {f1:?}");
                if bad {
                    assert!(step(&mut one, true, 2, 0, &ba).is_err(), "two tokens");
                    assert!(step(&mut one, true, 1, 1, &ba).is_err(), "a lane word past");
                    let few = up(&values(2 * n_v - 1, 9, 1.0));
                    assert!(step(&mut one, true, 1, 0, &few).is_err(), "a short ba");
                    continue;
                }
                let names = ["o", "ring", "state", "stamp"];
                for ((name, a), b) in names.iter().zip(two.bits(st)).zip(one.bits(st)) {
                    let at = a.iter().zip(&b).position(|(a, b)| a != b);
                    assert_eq!((a.len(), at), (b.len(), None), "{case}: {name}");
                }
            }
        }
    }
}
