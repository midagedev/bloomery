//! The norm and the down of a one-column mix as one launch
//! (`hc_gated_enter_4x256`): `hc_gated_norm_4` at one column and
//! `hc_gated_down_4x256` over its `xn`, bit for bit, for streams of
//! [`HIDDEN`] values and a Q8_0 down of rank 256.
//!
//! The two are one dependent pair a mix, eighty times a step, and each is a
//! trip to memory with little to compute. Here every block of the down takes
//! the norm of its own stream ([`super::norm_stream`]'s arithmetic on the same
//! 256 threads), its row's codes asked for before that and the normed stream
//! held in the block's shared memory. A stream is normed 36 times over; the
//! values are 24 KB of L2 a block, and one trip is saved.
//!
//! The combine writes the streams, so the launch reads them from one buffer
//! and writes them to another ([`super::MixArgs::res`] and `to`): of the 36
//! blocks of a stream one writes the streams and `xn`, the others read.

use super::*;
use cuda_device::SharedArray;

/// Values of a stream.
pub const HIDDEN: usize = 2048;
/// Values a thread of the norm holds.
const HELD: usize = HIDDEN / NORM_THREADS;
/// Words of a stream's codes a lane holds.
const WORDS: usize = HIDDEN / 128;
/// Blocks of the launch: the down's tiles, then the inject rows'.
const BLOCKS: usize = DOWN_Q8_BLOCKS_256 + DOWN_INJ_BLOCKS;
/// f32 of a block's shared memory: a stream, then the warps' partial sums.
const SHARED: usize = HIDDEN + NORM_WARPS;

/// The normed stream `s` in shared memory `xs`, whole after the barrier this
/// ends with; `write` names the block that stores it and the streams.
///
/// # Safety
/// The entry's launch contract; every thread of the block calls it, `xs` is
/// the block's [`SHARED`] f32 and nothing else uses them.
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    reason = "device core with a kernel entry's flat arguments; a range `for` is the loop the unroller recognizes"
)]
unsafe fn norm_shared(
    [y, wgt, gamma, res]: [&[f32]; 4],
    (eps, init): (f32, u32),
    (s, tid, write): (usize, usize, bool),
    fault: FaultSink,
    to: &mut DisjointSlice<f32>,
    xn: &mut DisjointSlice<f32>,
    xs: *mut f32,
) {
    let (mut xv, mut yv, mut gv) = ([0.0f32; HELD], [0.0f32; HELD], [0.0f32; HELD]);
    // SAFETY: s < 4 and tid + j·256 < HIDDEN: inside the one column's
    // streams, `y`, the gains and the weights.
    let w = unsafe {
        for j in 0..HELD {
            thread::__unroll_config::<0>();
            let i = tid + j * NORM_THREADS;
            xv[j] = *res.get_unchecked(s * HIDDEN + i);
            yv[j] = *y.get_unchecked(i);
            gv[j] = *gamma.get_unchecked(s * HIDDEN + i);
        }
        *wgt.get_unchecked(s)
    };
    let mut acc = 0.0f32;
    for j in 0..HELD {
        thread::__unroll_config::<0>();
        xv[j] = if init == 1 {
            yv[j]
        } else {
            f32::mul_add(w, yv[j], xv[j])
        };
        acc = f32::mul_add(xv[j], xv[j], acc);
    }
    // SAFETY: the partial sums' slots are the block's own.
    let sum = unsafe { block_sum(acc, tid, xs.add(HIDDEN)) };
    let mean = sum / HIDDEN as f32 + eps;
    let r = if sum.is_finite() && mean.is_finite() {
        1.0 / mean.sqrt()
    } else {
        if write && tid == 0 {
            fault.raise(SITE);
        }
        f32::NAN
    };
    for j in 0..HELD {
        thread::__unroll_config::<0>();
        let i = tid + j * NORM_THREADS;
        let v = (xv[j] * r) * gv[j];
        // SAFETY: i < HIDDEN, this thread's own value; the writing block is
        // stream s's only one.
        unsafe {
            xs.add(i).write(v);
            if write {
                *to.get_unchecked_mut(s * HIDDEN + i) = xv[j];
                *xn.get_unchecked_mut(s * HIDDEN + i) = v;
            }
        }
    }
    thread::sync_threads();
}

#[cuda_module]
pub(super) mod enter_kernels {
    use super::*;

    /// The mix's norm and down (module doc) at one column: block `b` below 128
    /// stream `b % 4`, rows `8·(b / 4) + warp`; the next 16 the inject rows,
    /// block `128 + 4o + s` row `o` stream `s`, warp `w` its chunk `w`.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            init <= 1,
            inject <= 1,
            y.len() >= 2048,
            wgt.len() >= 4,
            gamma.len() >= 8192,
            res.len() >= 8192,
            4 * qs.len() >= 1024 * 2048,
            32 * d.len() >= 1024 * 2048,
            inj.len() >= inject * 16 * 2048,
            to.len() >= 8192,
            xn.len() >= 8192,
            dpart.len() >= 1024,
            ipart.len() >= 16
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        clippy::needless_range_loop,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8); a range `for` is the loop the unroller recognizes"
    )]
    pub fn hc_gated_enter_4x256(
        y: &[f32],
        wgt: &[f32],
        gamma: &[f32],
        res: &[f32],
        qs: &[u32],
        d: &[u16],
        inj: &[f32],
        eps: f32,
        init: u32,
        inject: u32,
        fault: FaultSink,
        mut to: DisjointSlice<f32>,
        mut xn: DisjointSlice<f32>,
        mut dpart: DisjointSlice<f32>,
        mut ipart: DisjointSlice<f32>,
    ) {
        static mut XS: SharedArray<f32, SHARED, 16> = SharedArray::UNINIT;
        let b = thread::blockIdx_x() as usize;
        let tid = thread::threadIdx_x() as usize;
        let (wp, lane) = (tid / 32, warp::lane_id() as usize);
        let s = b % STREAMS;
        // SAFETY: XS is this block's own allocation, reached without a
        // reference.
        let xs = unsafe { SharedArray::as_raw_mut_ptr(&raw mut XS) };
        if b < DOWN_Q8_BLOCKS_256 {
            let row = (b / STREAMS) * DOWN_WARPS + wp;
            let view = row * STREAMS + s;
            let (mut q, mut sc) = ([0u32; WORDS], [0u16; WORDS]);
            for t in 0..WORDS {
                thread::__unroll_config::<0>();
                // SAFETY: row < 256: the row's stream span of codes and scales.
                unsafe {
                    q[t] = *qs.get_unchecked(view * (HIDDEN / 4) + lane + 32 * t);
                    sc[t] = *d.get_unchecked(view * (HIDDEN / 32) + lane / 8 + 4 * t);
                }
            }
            // SAFETY: the launch contract; blocks 0..4 are the writers, one a
            // stream; the values are read back after the barrier.
            let f = unsafe {
                let at = (s, tid, b < STREAMS);
                norm_shared(
                    [y, wgt, gamma, res],
                    (eps, init),
                    at,
                    fault,
                    &mut to,
                    &mut xn,
                    xs,
                );
                let x = xs.cast_const().cast::<F32x4>();
                let mut f = 0.0f32;
                for t in 0..WORDS {
                    thread::__unroll_config::<0>();
                    let v = (*x.add(lane + 32 * t)).to_array();
                    f = word_dot(f, q[t], half_bits_to_f32(sc[t]), v);
                }
                f
            };
            // SAFETY: this warp's (row, s) owns its slot of the 1,024.
            unsafe {
                down_row_end::<1, RANK_256>(
                    [f, 0., 0., 0., 0., 0., 0., 0.],
                    (row, s, lane),
                    fault,
                    &mut dpart,
                );
            }
        } else if inject == 1 && b < BLOCKS {
            let o = (b - DOWN_Q8_BLOCKS_256) / STREAMS;
            let at = wp * (HIDDEN / DOWN_WARPS) + lane;
            let mut wv = [0.0f32; HELD];
            for t in 0..HELD {
                thread::__unroll_config::<0>();
                // SAFETY: o, s < 4 and at + 32 t < HIDDEN: inside the 16 rows.
                wv[t] = unsafe { *inj.get_unchecked((o * STREAMS + s) * HIDDEN + at + 32 * t) };
            }
            // SAFETY: the launch contract; no writer among these blocks; the
            // warps' sums reuse the partial slots after a barrier.
            unsafe {
                let at_s = (s, tid, false);
                norm_shared(
                    [y, wgt, gamma, res],
                    (eps, init),
                    at_s,
                    fault,
                    &mut to,
                    &mut xn,
                    xs,
                );
                let mut f = 0.0f32;
                for t in 0..HELD {
                    thread::__unroll_config::<0>();
                    f = f32::mul_add(wv[t], xs.add(at + 32 * t).read(), f);
                }
                let v = block_sum(f, tid, xs.add(HIDDEN));
                if tid == 0 {
                    if !v.is_finite() {
                        fault.raise(SITE);
                    }
                    *ipart.get_unchecked_mut(o * STREAMS + s) = v;
                }
            }
        }
    }
}

/// The loaded module.
pub struct EnterKernels {
    module: enter_kernels::LoadedModule,
}

impl EnterKernels {
    /// Load the device bundle into `ctx`. Load-time only.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<EnterKernels, GpuError> {
        // SAFETY: this package owns the embedded device bundle produced for
        // the module above; the launcher checks its launch contract.
        let module = unsafe { crate::shared_module!(enter_kernels, ctx)? };
        Ok(EnterKernels { module })
    }
}

impl HcGatedKernels {
    /// Whether a site whose down is `down` and up `up` has the entry launch, at
    /// one column with a combine or an init before the mix: both Q8_0 planes,
    /// streams of [`HIDDEN`] values and a bottleneck of [`RANK_256`].
    #[must_use]
    pub fn enters(geo: Geometry, down: HcMatrix<'_>, up: HcMatrix<'_>) -> bool {
        matches!((down, up), (HcMatrix::Q8_0 { .. }, HcMatrix::Q8_0 { .. }))
            && geo.s() == STREAMS
            && geo.d() == HIDDEN
            && geo.r() == RANK_256
    }

    /// [`HcGatedKernels::enqueue_mix`] in two launches (module doc of
    /// [`self`]), the streams read from `a.res` and written to `to`: the same
    /// `mixed`, scratch and streams bit for bit. Refused by name: a site
    /// [`HcGatedKernels::enters`] does not take, more than one column, a mix
    /// with nothing before it, and what `enqueue_mix` refuses. Asynchronous, allocation-free, capturable.
    pub fn enqueue_enter_mix(
        &self,
        stream: &CudaStream,
        a: MixArgs<'_>,
        to: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "hc_gated::enqueue_enter_mix";
        let geo = a.scratch.geo;
        let (y, init) = match a.before {
            Before::Combine { y } => (y, 0u32),
            Before::CombineFrom { row, .. } => return Err(super::from_row(what, row)),
            Before::Init { y } => (y, 1),
            Before::Plain => {
                return Err(GpuError::shape(what, "a mix with nothing before it"));
            }
        };
        let HcMatrix::Q8_0 { qs, d } = a.w.down else {
            return Err(GpuError::shape(what, "a down that is not Q8_0"));
        };
        if a.m != 1 || !Self::enters(geo, a.w.down, a.w.up) {
            return Err(GpuError::shape(
                what,
                format!("{} columns of {} values, rank {}", a.m, geo.d(), geo.r()),
            ));
        }
        check_mix(
            what,
            (geo, geo.sizes(1)),
            (a.res.len(), Some(y), &*a.mixed),
            &a.w,
        )?;
        if to.len() < STREAMS * HIDDEN {
            return Err(GpuError::shape(what, format!("to.len() {}", to.len())));
        }
        let inject = u32::from(a.w.inject.is_some());
        let s = &mut *a.scratch;
        let grid = DOWN_Q8_BLOCKS_256 + if inject == 1 { DOWN_INJ_BLOCKS } else { 0 };
        let k = &self.enter.module;
        let prep = k.prepare_hc_gated_enter_4x256(LaunchConfig1D::new(
            launch_u32(what, "enter grid", grid)?,
            NORM_THREADS as u32,
            0,
        ))?;
        k.hc_gated_enter_4x256(
            stream,
            &prep,
            y,
            &s.wgt,
            a.w.gamma,
            a.res,
            qs.buf(),
            d.buf(),
            match a.w.inject {
                Some(t) => t.buf(),
                None => a.w.gamma,
            },
            a.eps,
            init,
            inject,
            a.fault,
            to,
            &mut s.xn,
            &mut s.dpart,
            &mut s.ipart,
        )?;
        self.enqueue_up(stream, a, inject)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Gpu;

    /// `n` values in `-1.0..1.0`, another run of them a `seed`.
    fn values(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 40) as f32 / (1u64 << 23) as f32 - 1.0
            })
            .collect()
    }

    /// A Q8_0 matrix's planes: any codes, scales 2^-9 to 2^-6.
    fn planes(
        gpu: &Gpu,
        rows: usize,
        k: usize,
        seed: u64,
    ) -> (DeviceTensor<u32>, DeviceTensor<u16>) {
        let q: Vec<u32> = values(rows * k / 4, seed)
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let d: Vec<u16> = values(rows * k / 32, seed + 1)
            .iter()
            .map(|v| ((6 + (v.to_bits() >> 3) % 4) << 10) as u16 | (v.to_bits() & 0x3ff) as u16)
            .collect();
        (
            DeviceTensor::upload(gpu.stream(), &q, rows, k / 4).expect("codes"),
            DeviceTensor::upload(gpu.stream(), &d, rows, k / 32).expect("scales"),
        )
    }

    /// The two-launch mix is the three-launch mix bit for bit: the streams, the
    /// normed streams, the partials, the bottleneck, the weights and the mixed
    /// values, at an inject site after an init and after a combine and at a
    /// site without an inject; the streams it reads are left as they were, and
    /// a value that is not finite raises the site. Mutants: the combine read
    /// from the buffer it is written to; the writers one stream short.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_the_entered_mix_is_the_mix() {
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let stream = gpu.stream();
        let k = HcGatedKernels::load(gpu.context()).expect("the mix's kernels");
        let geo = Geometry::new(4, 256, 2048).expect("a geometry");
        let up = |v: &[f32]| DeviceBuffer::from_host(stream, v).expect("an upload");
        let wide = STREAMS * HIDDEN;
        let gamma = up(&values(wide, 3)
            .iter()
            .map(|v| 1.0 + 0.1 * v)
            .collect::<Vec<_>>());
        let (dq, dd) = planes(&gpu, RANK_256, wide, 5);
        let (uq, ud) = planes(&gpu, wide, RANK_256, 9);
        let inj = values(STREAMS * wide, 13);
        let inj = DeviceTensor::upload(stream, &inj, STREAMS, wide).expect("the inject rows");
        let sink = gpu.layer_sink(0).expect("a sink");
        for bad in [false, true] {
            let mut first = values(HIDDEN, 17);
            if bad {
                first[700] = f32::INFINITY;
            }
            let (emb, y) = (up(&first), up(&values(HIDDEN, 19)));
            let start = values(wide, 23);
            // The three launches in place, and the two from one buffer to the other.
            let mut res = up(&start);
            let mut two = [up(&start), up(&vec![7.0; wide])];
            let mut scratch = [
                HcScratch::new(stream, geo).expect("a scratch"),
                HcScratch::new(stream, geo).expect("a scratch"),
            ];
            for (site, inject) in [(0, true), (1, true), (2, false)] {
                let before = || {
                    if site == 0 {
                        Before::Init { y: &emb }
                    } else {
                        Before::Combine { y: &y }
                    }
                };
                let w = || SiteWeights {
                    gamma: &gamma,
                    down: HcMatrix::Q8_0 { qs: &dq, d: &dd },
                    up: HcMatrix::Q8_0 { qs: &uq, d: &ud },
                    inject: inject.then_some(&inj),
                };
                let mut mixed = [up(&vec![0.0; HIDDEN]), up(&vec![0.0; HIDDEN])];
                let [s0, s1] = &mut scratch;
                let [m0, m1] = &mut mixed;
                let args = |res, scratch, mixed| MixArgs {
                    res,
                    before: before(),
                    w: w(),
                    eps: 1e-6,
                    m: 1,
                    fault: sink,
                    scratch,
                    mixed,
                };
                k.enqueue_mix(stream, args(&mut res, s0, m0))
                    .expect("the mix");
                stream.synchronize().expect("synchronized");
                let f0 = gpu.take_fault().expect("the fault word");
                let (a, b) = two.split_at_mut(1);
                let (from, to) = if site % 2 == 0 {
                    (&mut a[0], &mut b[0])
                } else {
                    (&mut b[0], &mut a[0])
                };
                let read = from.to_host_vec(stream).expect("the streams read");
                let a = args(from, s1, m1);
                assert!(
                    HcGatedKernels::enters(geo, a.w.down, a.w.up),
                    "site {site}: no entry launch"
                );
                k.enqueue_enter_mix(stream, a, to).expect("the entered mix");
                stream.synchronize().expect("synchronized");
                let f1 = gpu.take_fault().expect("the fault word");
                assert_eq!(f0.is_some(), bad, "site {site}: {f0:?}");
                assert_eq!(f1.is_some(), bad, "site {site}: {f1:?}");
                let host = |b: &DeviceBuffer<f32>| b.to_host_vec(stream).expect("a readback");
                assert!(
                    host(from)
                        .iter()
                        .zip(&read)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "site {site}: the streams it reads were written"
                );
                for (name, a, b) in [
                    ("streams", host(&res), host(to)),
                    ("xn", host(&s0.xn), host(&s1.xn)),
                    ("down partials", host(&s0.dpart), host(&s1.dpart)),
                    ("inject partials", host(&s0.ipart), host(&s1.ipart)),
                    ("bottleneck", host(&s0.lo), host(&s1.lo)),
                    ("weights", host(&s0.wgt), host(&s1.wgt)),
                    ("mixed", host(m0), host(m1)),
                ] {
                    let part = a.iter().zip(&b).position(|(a, b)| {
                        a.to_bits() != b.to_bits() && !(a.is_nan() && b.is_nan())
                    });
                    assert_eq!(part, None, "site {site}, bad {bad}: {name}");
                }
            }
        }
    }
}
