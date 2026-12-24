//! The turn between two sub-layers of identity-mixed hyper-connections (`crate::hc_ident`) in one
//! launch: the sub-layer's output through its sandwich norm and the mix's post into the streams,
//! and from those streams the next sub-layer's gates, its fold and its norm.
//!
//! The four launches it stands for pass the token's streams (`4·n` f32) and three rows of `n`
//! through memory once more each; here a value of the streams is written once and added to the next
//! mix's sums while it is still in a register. The mix rows (`8·4·n` f32) are read once a block of
//! [`TOKENS`] tokens instead of once a token.
//!
//! The rule is the four launches' own, bit for bit, `K = 4·n`:
//!
//! 1. `x = rms_norm(o, gain_out)`: `ElemKernels::enqueue_rms_norm`, its sum
//!    (`elem::rms_partial_sq`), scale and `(scale · gain) · o`.
//! 2. `out = res + x · post`: `hc_ident_post`.
//! 3. `mix_next`, the gates of `out` by the next mix's `w`, `scale` and `base`: `hc_ident_pre`,
//!    each sum over `tid, tid + 256, …` as there.
//! 4. `y`, the fold of `out` by the four pre gates, and `xn = rms_norm(y, gain)`.
//!
//! A token's norm without a finite positive scale (`o`, the streams or the fold) raises
//! [`FaultSite::F32Product`](crate::FaultSite::F32Product) and its values are NaN, as in the four
//! launches; the block's other tokens do not move.

use crate::elem::{RMS_THREADS, RMS_WARPS, rms_partial_sq, rms_scale_checked};
use crate::hc_ident::{HC, MIX, sigmoid_rn, tree};
use crate::{FaultSink, GpuError, launch_u32};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::float::{add_rn_f32, fma_rn_f32, mul_rn_f32};
use cuda_device::{
    DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, thread, warp,
};
use cuda_host::cuda_module;
use std::sync::Arc;

/// Tokens of one block.
const TOKENS: usize = 4;
/// The launch's block width, [`RMS_THREADS`].
const BLOCK: u32 = 256;
const _: () = assert!(BLOCK as usize == RMS_THREADS && RMS_WARPS == 8 && HC == 4 && TOKENS == 4);
/// A token's sums in the block's shared slots: the [`MIX`] dots, the streams' squares, the
/// output's and the fold's.
const SUMS: usize = MIX + 3;
const SQ_STREAMS: usize = MIX;
const SQ_OUT: usize = MIX + 1;
const SQ_FOLD: usize = MIX + 2;
/// Shared slots of the block's reduces: a partial a warp and sum.
const RED: usize = TOKENS * SUMS * RMS_WARPS;
/// Gates of the block's tokens; a lane computes each.
const GATES: usize = TOKENS * MIX;
const _: () = assert!(GATES <= RMS_THREADS);

/// The weights of the eight mix rows at one value of the streams.
#[derive(Clone, Copy)]
struct Weights(f32, f32, f32, f32, f32, f32, f32, f32);

/// One thread's sums of one token: the eight dots and the squares. Named scalars, never an array:
/// an array indexed in a loop is placed in a local depot.
#[derive(Clone, Copy)]
struct Sums {
    a0: f32,
    a1: f32,
    a2: f32,
    a3: f32,
    a4: f32,
    a5: f32,
    a6: f32,
    a7: f32,
    sq: f32,
}

impl Sums {
    #[inline(always)]
    fn zero() -> Sums {
        Sums {
            a0: 0.0,
            a1: 0.0,
            a2: 0.0,
            a3: 0.0,
            a4: 0.0,
            a5: 0.0,
            a6: 0.0,
            a7: 0.0,
            sq: 0.0,
        }
    }

    /// The sums with the streams' next value `v`, `fma(w, v, acc)` as `hc_ident_pre` adds it.
    #[inline(always)]
    fn add(self, w: Weights, v: f32) -> Sums {
        Sums {
            a0: fma_rn_f32(w.0, v, self.a0),
            a1: fma_rn_f32(w.1, v, self.a1),
            a2: fma_rn_f32(w.2, v, self.a2),
            a3: fma_rn_f32(w.3, v, self.a3),
            a4: fma_rn_f32(w.4, v, self.a4),
            a5: fma_rn_f32(w.5, v, self.a5),
            a6: fma_rn_f32(w.6, v, self.a6),
            a7: fma_rn_f32(w.7, v, self.a7),
            sq: fma_rn_f32(v, v, self.sq),
        }
    }
}

/// The warp butterfly of `acc` into the warp's slot of sum `q` of the block's token `j`.
///
/// # Safety
///
/// `red` is the block's [`RED`]-slot shared array, `j < TOKENS`, `q < SUMS`, and the whole warp
/// calls this.
#[inline(always)]
unsafe fn put(red: *mut f32, (j, q): (usize, usize), tid: usize, acc: f32) {
    let p = warp::reduce_sum_f32(acc);
    if warp::lane_id() == 0 {
        // SAFETY: (j·SUMS + q)·RMS_WARPS + tid/32 < RED by this function's contract; one lane a
        // warp writes its own slot before the caller's barrier.
        unsafe {
            *red.add((j * SUMS + q) * RMS_WARPS + tid / 32) = p;
        }
    }
}

#[cuda_module]
mod hc_turn_kernels {
    use super::*;

    /// The module's rule for the tokens `TOKENS·blockIdx.x ..`: `o` (`m·n`) is the sub-layer's
    /// output, `gain_out` its sandwich norm's gain, `mix` the gates its own pre wrote and `res` the
    /// streams it read; `w`, `scale`, `base` and `gain` are the next sub-layer's mix and norm. The
    /// block guard and every branch on `live` are block-uniform, so no barrier and no warp
    /// collective is skipped by a part of the block.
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
            o.len() >= m * n,
            gain_out.len() >= n,
            mix.len() >= m * 8,
            res.len() >= m * 4 * n,
            w.len() >= 8 * 4 * n,
            scale.len() >= 2,
            base.len() >= 8,
            gain.len() >= n,
            out.len() >= m * 4 * n,
            mix_next.len() >= m * 8,
            xn.len() >= m * n
        )
    )]
    pub fn hc_ident_turn(
        o: &[f32],
        gain_out: &[f32],
        mix: &[f32],
        res: &[f32],
        w: &[f32],
        scale: &[f32],
        base: &[f32],
        gain: &[f32],
        eps_norm: f32,
        eps_hc: f32,
        magnitude: f32,
        n: u32,
        m: u32,
        fault: FaultSink,
        mut out: DisjointSlice<f32>,
        mut mix_next: DisjointSlice<f32>,
        mut xn: DisjointSlice<f32>,
    ) {
        static mut RED_S: SharedArray<f32, RED> = SharedArray::UNINIT;
        static mut GATES_S: SharedArray<f32, GATES> = SharedArray::UNINIT;

        let first = thread::blockIdx_x() as usize * TOKENS;
        if first >= m as usize {
            return;
        }
        // Tokens from the block's first on; a token past them repeats the last row's reads and
        // writes nothing.
        let live = m as usize - first;
        let last = live - 1;
        let row = |j: usize| first + if j < last { j } else { last };
        let (t0, t1, t2, t3) = (row(0), row(1), row(2), row(3));
        let tid = thread::threadIdx_x() as usize;
        let n = n as usize;
        let k = HC * n;
        // SAFETY: RED_S and GATES_S are this block's own shared allocations, reached only through
        // these pointers.
        let (red, gates) = unsafe {
            (
                SharedArray::as_raw_mut_ptr(&raw mut RED_S),
                SharedArray::as_raw_mut_ptr(&raw mut GATES_S),
            )
        };

        // 1. The output's norm: each token's squares, then its scale.
        macro_rules! squares {
            ($j:literal, $t:ident) => {
                // SAFETY: $t < m, so $t·n + n <= m·n <= o.len(); tid < 256 = RMS_THREADS; the
                // slot is token $j's own and the whole block arrives.
                unsafe { put(red, ($j, SQ_OUT), tid, rms_partial_sq(o, $t * n, n, tid)) }
            };
        }
        squares!(0, t0);
        squares!(1, t1);
        squares!(2, t2);
        squares!(3, t3);
        thread::sync_threads();
        macro_rules! scale_of {
            ($j:literal, $q:expr) => {
                rms_scale_checked(
                    // SAFETY: the slots of this sum were written before the barrier above.
                    unsafe { tree(red, $j * SUMS + $q) },
                    n as u32,
                    eps_norm,
                    fault,
                    (tid == 0) & (live > $j),
                )
            };
        }
        let (c0, c1, c2, c3) = (
            scale_of!(0, SQ_OUT),
            scale_of!(1, SQ_OUT),
            scale_of!(2, SQ_OUT),
            scale_of!(3, SQ_OUT),
        );

        // 2. The post, a stream after another, each value into the streams and into the next
        //    mix's sums.
        let (mut a0, mut a1, mut a2, mut a3) =
            (Sums::zero(), Sums::zero(), Sums::zero(), Sums::zero());
        let mut s = 0;
        while s < HC {
            // SAFETY: every t < m and s < HC, so t·MIX + HC + s < m·8 <= mix.len().
            let (p0, p1, p2, p3) = unsafe {
                (
                    *mix.get_unchecked(t0 * MIX + HC + s),
                    *mix.get_unchecked(t1 * MIX + HC + s),
                    *mix.get_unchecked(t2 * MIX + HC + s),
                    *mix.get_unchecked(t3 * MIX + HC + s),
                )
            };
            let mut d = tid;
            while d < n {
                let i = s * n + d;
                // SAFETY: d < n and i < k, so d < gain_out.len(), r·k + i < 8·k <= w.len(), and
                // for every t < m, t·n + d < m·n <= o.len() and t·k + i < m·k <= res.len().
                let (g, ws, (o0, o1, o2, o3), (r0, r1, r2, r3)) = unsafe {
                    (
                        *gain_out.get_unchecked(d),
                        Weights(
                            *w.get_unchecked(i),
                            *w.get_unchecked(k + i),
                            *w.get_unchecked(2 * k + i),
                            *w.get_unchecked(3 * k + i),
                            *w.get_unchecked(4 * k + i),
                            *w.get_unchecked(5 * k + i),
                            *w.get_unchecked(6 * k + i),
                            *w.get_unchecked(7 * k + i),
                        ),
                        (
                            *o.get_unchecked(t0 * n + d),
                            *o.get_unchecked(t1 * n + d),
                            *o.get_unchecked(t2 * n + d),
                            *o.get_unchecked(t3 * n + d),
                        ),
                        (
                            *res.get_unchecked(t0 * k + i),
                            *res.get_unchecked(t1 * k + i),
                            *res.get_unchecked(t2 * k + i),
                            *res.get_unchecked(t3 * k + i),
                        ),
                    )
                };
                macro_rules! value {
                    ($j:literal, $t:ident, $c:ident, $o:ident, $r:ident, $p:ident, $a:ident) => {{
                        let v = add_rn_f32($r, mul_rn_f32(($c * g) * $o, $p));
                        if live > $j {
                            // SAFETY: $t < m and i < k, so $t·k + i < m·k <= out.len(); a live
                            // token's row is this block's alone, and the pair (s, d) with d ≡ tid
                            // (mod 256) is this thread's.
                            unsafe {
                                *out.get_unchecked_mut($t * k + i) = v;
                            }
                        }
                        $a = $a.add(ws, v);
                    }};
                }
                value!(0, t0, c0, o0, r0, p0, a0);
                value!(1, t1, c1, o1, r1, p1, a1);
                value!(2, t2, c2, o2, r2, p2, a2);
                value!(3, t3, c3, o3, r3, p3, a3);
                d += RMS_THREADS;
            }
            s += 1;
        }

        // 3. The next mix's gates, a lane a gate.
        macro_rules! put_all {
            ($j:literal, $a:ident) => {
                if live > $j {
                    // SAFETY: the slots are token $j's own; `live` is block-uniform, so whole
                    // warps arrive.
                    unsafe {
                        put(red, ($j, 0), tid, $a.a0);
                        put(red, ($j, 1), tid, $a.a1);
                        put(red, ($j, 2), tid, $a.a2);
                        put(red, ($j, 3), tid, $a.a3);
                        put(red, ($j, 4), tid, $a.a4);
                        put(red, ($j, 5), tid, $a.a5);
                        put(red, ($j, 6), tid, $a.a6);
                        put(red, ($j, 7), tid, $a.a7);
                        put(red, ($j, SQ_STREAMS), tid, $a.sq);
                    }
                }
            };
        }
        put_all!(0, a0);
        put_all!(1, a1);
        put_all!(2, a2);
        put_all!(3, a3);
        thread::sync_threads();
        let (j, r) = (tid / MIX, tid % MIX);
        if (j < TOKENS) & (j < live) {
            // SAFETY: token j < live wrote every slot of its sums before the barrier above; r < 8
            // <= base.len() and r / HC < 2 <= scale.len().
            let (squares, dot, s, b) = unsafe {
                (
                    tree(red, j * SUMS + SQ_STREAMS),
                    tree(red, j * SUMS + r),
                    *scale.get_unchecked(r / HC),
                    *base.get_unchecked(r),
                )
            };
            let rms = rms_scale_checked(squares, k as u32, eps_norm, fault, r == 0);
            let v = add_rn_f32(mul_rn_f32(mul_rn_f32(rms, dot), s), b);
            let g = sigmoid_rn(v);
            let g = if r < HC { g } else { mul_rn_f32(g, magnitude) };
            let g = add_rn_f32(g, eps_hc);
            // SAFETY: tid = j·MIX + r < GATES; j < live, so (first + j)·MIX + r < m·8 <=
            // mix_next.len(); both slots are this lane's alone.
            unsafe {
                *gates.add(tid) = g;
                *mix_next.get_unchecked_mut((first + j) * MIX + r) = g;
            }
        }
        thread::sync_threads();

        // 4. The fold of the streams this thread wrote, and its norm.
        let streams = out.as_mut_ptr().cast_const();
        let mut j = 0;
        while (j < TOKENS) & (j < live) {
            let t = first + j;
            // SAFETY: j < live's gates were written before the barrier above.
            let (p0, p1, p2, p3) = unsafe {
                let g = gates.add(j * MIX);
                (*g, *g.add(1), *g.add(2), *g.add(3))
            };
            let mut acc = 0.0f32;
            let mut d = tid;
            while d < n {
                // SAFETY: t < m and d < n, so t·k + 3n + d < m·k <= out.len(): the four values
                // this thread wrote above (d ≡ tid mod 256 in each stream).
                let (x0, x1, x2, x3) = unsafe {
                    let at = streams.add(t * k + d);
                    (*at, *at.add(n), *at.add(2 * n), *at.add(3 * n))
                };
                let y = add_rn_f32(mul_rn_f32(x0, p0), mul_rn_f32(x1, p1));
                let y = add_rn_f32(y, mul_rn_f32(x2, p2));
                let y = add_rn_f32(y, mul_rn_f32(x3, p3));
                acc += y * y;
                // SAFETY: t·n + d < m·n <= xn.len(); the value is this thread's.
                unsafe {
                    *xn.get_unchecked_mut(t * n + d) = y;
                }
                d += RMS_THREADS;
            }
            // SAFETY: j < TOKENS and the loop's bound is block-uniform, so whole warps arrive.
            unsafe { put(red, (j, SQ_FOLD), tid, acc) };
            j += 1;
        }
        thread::sync_threads();
        let mut j = 0;
        while (j < TOKENS) & (j < live) {
            let t = first + j;
            let c = rms_scale_checked(
                // SAFETY: token j < live's slots were written before the barrier above.
                unsafe { tree(red, j * SUMS + SQ_FOLD) },
                n as u32,
                eps_norm,
                fault,
                tid == 0,
            );
            let mut d = tid;
            while d < n {
                // SAFETY: d < n <= gain.len() and t·n + d < m·n <= xn.len(), the value this
                // thread wrote above.
                unsafe {
                    let v = xn.get_unchecked_mut(t * n + d);
                    *v *= c * *gain.get_unchecked(d);
                }
                d += RMS_THREADS;
            }
            j += 1;
        }
    }
}

/// [`HcTurnKernels::enqueue`]'s arguments over `m` tokens: the sub-layer that ends (its output `o`,
/// `m·n`, its sandwich norm's `gain_out`, the gates `mix` its pre wrote, `m·MIX`, and the streams
/// `res` it read, `m·4·n`), and the one that starts (its mix's `w`, eight rows of `4·n`, `scale`
/// and `base`, and its norm's `gain`); the streams `out` between them, and the next one's gates
/// `mix_next` and normed rows `xn`.
pub struct TurnArgs<'a> {
    pub o: &'a DeviceBuffer<f32>,
    pub gain_out: &'a DeviceBuffer<f32>,
    pub mix: &'a DeviceBuffer<f32>,
    pub res: &'a DeviceBuffer<f32>,
    pub w: &'a DeviceBuffer<f32>,
    pub scale: &'a DeviceBuffer<f32>,
    pub base: &'a DeviceBuffer<f32>,
    pub gain: &'a DeviceBuffer<f32>,
    pub eps_norm: f32,
    pub eps_hc: f32,
    pub magnitude: f32,
    pub n: usize,
    pub m: usize,
    pub out: &'a mut DeviceBuffer<f32>,
    pub mix_next: &'a mut DeviceBuffer<f32>,
    pub xn: &'a mut DeviceBuffer<f32>,
    /// Where a token whose squares leave one of the three norms no scale is raised: one word for the
    /// sub-layer that ends and the one that starts, so a caller that names the first names it for both.
    pub fault: FaultSink,
}

/// The loaded kernel module of the turn.
pub struct HcTurnKernels {
    module: hc_turn_kernels::LoadedModule,
}

impl HcTurnKernels {
    /// Load the kernel module into `ctx`.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<HcTurnKernels, GpuError> {
        // SAFETY: this crate owns the embedded device bundle produced for the module above; the
        // launcher checks its launch contract.
        let module = unsafe { crate::shared_module!(hc_turn_kernels, ctx)? };
        Ok(HcTurnKernels { module })
    }

    /// Enqueue the turn over `a.m` tokens, per the module contract. Asynchronous,
    /// allocation-free, capturable. Refused by name: no tokens, no width, and a short buffer.
    pub fn enqueue(&self, stream: &CudaStream, a: TurnArgs<'_>) -> Result<(), GpuError> {
        const WHAT: &str = "hc_turn::enqueue";
        let (n, m) = (a.n, a.m);
        let k = HC
            .checked_mul(n)
            .filter(|&k| k > 0 && m > 0 && k.checked_mul(m).is_some())
            .ok_or_else(|| GpuError::shape(WHAT, format!("n={n} m={m}: no such launch")))?;
        for (name, len, want) in [
            ("o", a.o.len(), m * n),
            ("gain_out", a.gain_out.len(), n),
            ("mix", a.mix.len(), m * MIX),
            ("res", a.res.len(), m * k),
            ("w", a.w.len(), MIX * k),
            ("scale", a.scale.len(), 2),
            ("base", a.base.len(), MIX),
            ("gain", a.gain.len(), n),
            ("out", a.out.len(), m * k),
            ("mix_next", a.mix_next.len(), m * MIX),
            ("xn", a.xn.len(), m * n),
        ] {
            if len < want {
                return Err(GpuError::shape(
                    WHAT,
                    format!("{name} holds {len} values, the launch needs {want}"),
                ));
            }
        }
        let (n32, m32) = (launch_u32(WHAT, "n", n)?, launch_u32(WHAT, "m", m)?);
        let blocks = launch_u32(WHAT, "blocks", m.div_ceil(TOKENS))?;
        let prep = self
            .module
            .prepare_hc_ident_turn(LaunchConfig1D::new(blocks, BLOCK, 0))?;
        self.module.hc_ident_turn(
            stream,
            &prep,
            a.o,
            a.gain_out,
            a.mix,
            a.res,
            a.w,
            a.scale,
            a.base,
            a.gain,
            a.eps_norm,
            a.eps_hc,
            a.magnitude,
            n32,
            m32,
            a.fault,
            a.out,
            a.mix_next,
            a.xn,
        )?;
        Ok(())
    }
}
