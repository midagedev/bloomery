//! The conv and prep of a Gated DeltaNet layer over a few tokens
//! (`gdn_conv_rows`): what `gdn_conv_prep` writes, bit for bit, for a call
//! of 1 to [`ROWS`] tokens of F32 channels, with every load of a warp on its
//! way before the first is used.
//!
//! Why its own launch: at a few tokens the conv holds the card for the trips
//! of its loads, not for its bytes. `gdn_conv_prep` makes four in a row: the
//! positions, the ring's rows they name, the taps, then β's and the decay's
//! values once the head is done. Here the ring's rows, the taps and the
//! decay's bias and scale are asked for while the projections run
//! (`crate::overlap`), and one trip is left behind their end: the rows they
//! wrote.
//!
//! Geometry: one warp per (token, conv head), four warps per block, no shared
//! memory and no barrier; lane `l` owns channels `l + 32·i` (`i = 0..4`) of
//! its head. A call of at most [`ROWS`] tokens writes ring slots that none of
//! its tokens reads ([`super::conv`], Geometry), so each warp writes its own
//! token's slot and nothing orders the warps.
//!
//! The numeric contract, the positions' rule and the faults are
//! [`super::conv`]'s: the conv, the norm, β and the decay are its functions.

use super::conv::{conv_channel_of, head_norm, kda_beta, kda_decay};
use super::delta::ld4;
use super::{
    BLOCK, CONV_ROWS, CONV_TAPS, HEAD, KDA_BETA_X1, KDA_GATE_SOFTPLUS, RING_ROWS, ring_input,
};
use crate::cores::{global_addr, next_may_start, still_written, wait_for_last};
use crate::fault::{FaultSink, FaultSite};
use crate::{GpuError, launch_u32};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::float::mul_rn_f32;
use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread};
use cuda_host::cuda_module;
use std::sync::Arc;

/// The most tokens of a call: with more, a token's ring slot is one that an
/// earlier token of the call reads.
pub(super) const ROWS: usize = RING_ROWS - CONV_ROWS;

#[cuda_module]
mod conv_rows_kernels {
    use super::*;

    /// The conv and prep of `m <= 8` tokens (module doc). Warp `w = 4·block +
    /// warp` is token `w / H` and conv head `w % H`, `H = 2·n_k + n_v`: heads
    /// below `n_k` are queries, below `2·n_k` keys, the rest values. Token
    /// `t`'s β and α are `ba_pitch·t` values into `b_raw` and `a_raw`.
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
            x.len() >= m * (2 * n_k + n_v) * 128,
            w.len() >= 4 * (2 * n_k + n_v) * 128,
            ba_pitch >= n_v,
            b_raw.len() >= (m - 1) * ba_pitch + n_v,
            a_raw.len() >= (m - 1) * ba_pitch + n_v,
            dt_bias.len() >= n_v,
            ssm_a.len() >= n_v,
            pos.len() >= m,
            m >= 1,
            m <= 8,
            y.len() >= m * (2 * n_k + n_v) * 128,
            beta.len() >= m * n_v,
            decay.len() >= m * n_v,
            ring.len() >= 11 * (2 * n_k + n_v) * 128
        )
    )]
    pub fn gdn_conv_rows(
        x: &[f32],
        w: &[f32],
        b_raw: &[f32],
        a_raw: &[f32],
        dt_bias: &[f32],
        ssm_a: &[f32],
        pos: &[u32],
        eps: f32,
        n_k: u32,
        n_v: u32,
        ba_pitch: u32,
        m: u32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
        mut beta: DisjointSlice<f32>,
        mut decay: DisjointSlice<f32>,
        mut ring: DisjointSlice<f32>,
    ) {
        next_may_start();
        // The projections' outputs; the ring and the positions are of launches
        // before them.
        still_written(x);
        still_written(b_raw);
        still_written(a_raw);
        let tid = thread::threadIdx_x() as usize;
        let wi = thread::blockIdx_x() as usize * 4 + tid / 32;
        let (nk, nv, m) = (n_k as usize, n_v as usize, m as usize);
        let heads = 2 * nk + nv;
        if wi >= m * heads {
            return; // warp-uniform
        }
        let lane = tid % 32;
        let t = wi / heads;
        let hp = wi - t * heads;
        let ch = heads * HEAD;
        let c0 = hp * HEAD + lane;
        // Lane 0 of a value head's warp owns the head's β and decay.
        let books = hp >= 2 * nk && lane == 0;
        let h = if books { hp - 2 * nk } else { 0 };
        let ring = ring.as_mut_ptr();

        // SAFETY: t < m <= pos.len(), and m >= 1.
        let (p0, p) = unsafe { (*pos.get_unchecked(0), *pos.get_unchecked(t)) };
        let contiguous = u64::from(p) == u64::from(p0) + t as u64;
        let p = p as usize;
        let taps = global_addr(w.as_ptr());
        // Tap j of channel i reads the predecessor at distance CONV_ROWS − j.
        let mut xs = [[0.0f32; CONV_TAPS]; 4];
        let mut wv = [[0.0f32; CONV_TAPS]; 4];
        for i in 0usize..4 {
            thread::__unroll_config::<0>();
            let c = c0 + 32 * i;
            // SAFETY: c < ch, so the channel's four taps end at 4·ch <=
            // w.len(), on a 16-byte bound of the launcher's aligned base. A
            // plain load: the assembler may sink a read-only one below the
            // wait, where it is a second trip.
            wv[i] = unsafe { ld4::<false>(taps + 16 * c as u64) };
            for j in 0..CONV_TAPS {
                thread::__unroll_config::<0>();
                let d = CONV_ROWS - j;
                if d > t {
                    // SAFETY: d <= CONV_ROWS < RING_ROWS and c < ch: a row of
                    // the ring, which no launch this one waits for writes and
                    // no token of this call (module doc).
                    xs[i][j] = unsafe { ring_input(ring, RING_ROWS, p, d, ch, c) };
                }
            }
        }
        // SAFETY: h < n_v <= dt_bias.len(), ssm_a.len().
        let (dt, sa) = if books {
            unsafe { (*dt_bias.get_unchecked(h), *ssm_a.get_unchecked(h)) }
        } else {
            (0.0, 0.0)
        };

        wait_for_last();

        for i in 0usize..4 {
            thread::__unroll_config::<0>();
            for j in 0..CONV_TAPS {
                thread::__unroll_config::<0>();
                let d = CONV_ROWS - j;
                if d <= t {
                    // SAFETY: row t − d < m and channel c0 + 32·i < ch of x.
                    xs[i][j] = unsafe { *x.get_unchecked((t - d) * ch + c0 + 32 * i) };
                }
            }
        }
        // SAFETY: row t < m of the β and α rows, head h < n_v.
        let (b, a) = if books {
            let at = t * ba_pitch as usize + h;
            unsafe { (*b_raw.get_unchecked(at), *a_raw.get_unchecked(at)) }
        } else {
            (0.0, 0.0)
        };

        let mut ok = contiguous;
        let mut vals = [0.0f32; 4];
        let mut sumsq = 0.0f64;
        for i in 0usize..4 {
            thread::__unroll_config::<0>();
            let s = conv_channel_of(xs[i], wv[i], &mut ok);
            vals[i] = s;
            sumsq += f64::from(mul_rn_f32(s, s));
        }
        head_norm(&mut vals, sumsq, hp, nk, eps, &mut ok);
        let (y, slot) = (y.as_mut_ptr(), p % RING_ROWS * ch);
        for i in 0usize..4 {
            thread::__unroll_config::<0>();
            let c = c0 + 32 * i;
            let v = if contiguous { vals[i] } else { f32::NAN };
            // SAFETY: t < m and c < ch, inside y (m·ch values); slot is a row
            // of the ring and channel c of it this lane's alone.
            unsafe {
                *y.add(t * ch + c) = v;
                *ring.add(slot + c) = xs[i][CONV_TAPS - 1];
            }
        }
        if books {
            let bt = kda_beta::<KDA_BETA_X1>(b);
            let dc = kda_decay::<KDA_GATE_SOFTPLUS>(a, dt, sa, 0.0);
            let fin = crate::fault::quad_finite([b, a, dt, sa]) & bt.is_finite() & dc.is_finite();
            ok &= fin;
            let at = t * nv + h;
            // SAFETY: at < m·n_v <= beta, decay lengths; one lane per (token,
            // head).
            unsafe {
                *beta.as_mut_ptr().add(at) = if fin { bt } else { f32::NAN };
                *decay.as_mut_ptr().add(at) = if fin { dc } else { f32::NAN };
            }
        }
        if !ok {
            fault.raise(FaultSite::LinearConv);
        }
    }
}

/// The launch's arguments as [`super::conv::ConvKernels::enqueue_conv_prep`]
/// has checked them: that call's, over F32 channels.
pub(super) struct ConvRowsArgs<'a> {
    pub(super) x: &'a DeviceBuffer<f32>,
    pub(super) w: &'a DeviceBuffer<f32>,
    pub(super) b_raw: &'a DeviceBuffer<f32>,
    pub(super) a_raw: &'a DeviceBuffer<f32>,
    pub(super) dt_bias: &'a DeviceBuffer<f32>,
    pub(super) ssm_a: &'a DeviceBuffer<f32>,
    pub(super) pos: &'a DeviceBuffer<u32>,
    pub(super) eps: f32,
    pub(super) n_k: usize,
    pub(super) n_v: usize,
    pub(super) ba_pitch: usize,
    pub(super) m: usize,
    pub(super) fault: FaultSink,
    pub(super) y: &'a mut DeviceBuffer<f32>,
    pub(super) beta: &'a mut DeviceBuffer<f32>,
    pub(super) decay: &'a mut DeviceBuffer<f32>,
    pub(super) ring: &'a mut DeviceBuffer<f32>,
}

/// The loaded module. Owns no stream: each enqueue takes the engine stream.
pub(super) struct ConvRowsKernels {
    module: conv_rows_kernels::LoadedModule,
}

impl ConvRowsKernels {
    /// Load this file's device bundle into `ctx`. Load-time only.
    pub(super) fn load(ctx: &Arc<CudaContext>) -> Result<ConvRowsKernels, GpuError> {
        // SAFETY: this package owns the embedded device bundle produced for
        // the module above; the launcher checks its launch contract.
        let module = unsafe { crate::shared_module!(conv_rows_kernels, ctx)? };
        Ok(ConvRowsKernels { module })
    }

    /// Enqueue the conv and prep of `a.m` tokens, `⌈m·H / 4⌉` blocks of 128
    /// threads. Refused by name: more than [`ROWS`] tokens, and taps whose
    /// base is not 16-byte aligned; the caller has checked every length.
    /// Asynchronous, allocation-free, capturable.
    pub(super) fn enqueue(&self, stream: &CudaStream, a: ConvRowsArgs<'_>) -> Result<(), GpuError> {
        const WHAT: &str = "linear::conv_rows";
        if a.m > ROWS {
            return Err(GpuError::shape(
                WHAT,
                format!("m={}: a call takes at most {ROWS} tokens", a.m),
            ));
        }
        crate::tensor::check_alignment::<cuda_device::vector::F32x4, _>(WHAT, "w", a.w)?;
        let blocks = (a.m * (2 * a.n_k + a.n_v)).div_ceil(4);
        let cfg = LaunchConfig1D::new(launch_u32(WHAT, "grid", blocks)?, BLOCK, 0);
        self.module.gdn_conv_rows(
            stream,
            &self.module.prepare_gdn_conv_rows(cfg)?,
            a.x,
            a.w,
            a.b_raw,
            a.a_raw,
            a.dt_bias,
            a.ssm_a,
            a.pos,
            a.eps,
            launch_u32(WHAT, "n_k", a.n_k)?,
            launch_u32(WHAT, "n_v", a.n_v)?,
            launch_u32(WHAT, "ba_pitch", a.ba_pitch)?,
            launch_u32(WHAT, "m", a.m)?,
            a.fault,
            a.y,
            a.beta,
            a.decay,
            a.ring,
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::conv::{ConvArgs, ConvKernels, ConvRows};
    use super::super::{KHeadMap, LinearShape};
    use super::*;
    use crate::overlap::tests::{HANDED, behind_a_slow_launch, bits};
    use crate::{Gpu, Window};
    use std::cell::RefCell;

    /// `n` values of both signs in ±`scale`.
    fn values(n: usize, seed: u32, scale: f32) -> Vec<f32> {
        (0..n as u32)
            .map(|i| {
                let h = (i ^ seed).wrapping_mul(0x9e37_79b9);
                let h = (h ^ (h >> 15)).wrapping_mul(0x85eb_ca6b);
                ((h >> 8) as f32 / (1u32 << 23) as f32 - 1.0) * scale
            })
            .collect()
    }

    /// The conv set up while a slow launch writes the channels, the β and the α rows it reads, leaves the bits it leaves
    /// when that launch has ended, at one token, at four and at the most a call takes: each token's rows of the call come
    /// from that launch, its rows before the call from the ring. Mutants: a `still_written` taken out; the wait moved
    /// behind the loop over `x`.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_the_conv_waits_for_a_slow_writer_of_its_rows() {
        const EPS: f32 = 1e-6;
        let shape = LinearShape {
            n_k: 4,
            n_v: 8,
            map: KHeadMap::Tiled,
        };
        let (ch, nv) = (shape.channels(), shape.n_v);
        let gpu = Gpu::new().expect("card");
        let st = gpu.stream();
        let conv = ConvKernels::load(gpu.context()).expect("the modules");
        let up = |v: &[f32]| DeviceBuffer::from_host(st, v).expect("an input");
        // The slow launch leaves whole numbers under 512.
        let w = up(&values(CONV_TAPS * ch, 1, 0.01));
        let (dt_bias, ssm_a) = (up(&values(nv, 2, 0.5)), up(&values(nv, 3, 0.01)));
        for m in [1, 4, ROWS] {
            let pos: Vec<u32> = (17..17 + m as u32).collect();
            let pos = DeviceBuffer::from_host(st, &pos).expect("the positions");
            let y = RefCell::new(up(&vec![-7.25; m * ch]));
            let beta = RefCell::new(up(&vec![-7.25; m * nv]));
            let decay = RefCell::new(up(&vec![-7.25; m * nv]));
            let ring = RefCell::new(up(&values(shape.ring_len(), 4, 300.0)));
            let ba_at = m * ch;
            assert!(
                ba_at + 2 * nv * m <= HANDED,
                "the rows are the slow launch's"
            );
            behind_a_slow_launch(
                &gpu,
                &format!("gdn_conv_rows m={m}"),
                &|s, handed| {
                    let n = 2 * nv * m - nv;
                    let b = Window::of(handed, 4 * ba_at, n)?;
                    let a = Window::of(handed, 4 * (ba_at + nv), n)?;
                    conv.enqueue_conv_prep(
                        s,
                        ConvArgs {
                            x: ConvRows::F32(handed),
                            b_raw: &b,
                            a_raw: &a,
                            ba_pitch: 2 * nv,
                            w: &w,
                            dt_bias: &dt_bias,
                            ssm_a: &ssm_a,
                            pos: &pos,
                            shape,
                            eps: EPS,
                            m,
                            fault: gpu.unlabelled_sink(),
                            y: &mut y.borrow_mut(),
                            beta: &mut beta.borrow_mut(),
                            decay: &mut decay.borrow_mut(),
                            ring: &mut ring.borrow_mut(),
                        },
                    )
                },
                &|| {
                    let of = |b: &RefCell<DeviceBuffer<f32>>| bits(st, &b.borrow());
                    [of(&y), of(&beta), of(&decay), of(&ring)].concat()
                },
            );
        }
    }

    /// In the compiled entry the taps and the ring's rows are asked for ahead of the wait, by loads the assembler may not
    /// sink below it: a lane's four quads of taps and its four channels at three distances. Mutants: the wait moved to
    /// the entry's top; the taps read through `ld4::<true>`.
    #[test]
    fn the_compiled_conv_asks_for_taps_and_ring_ahead_of_its_wait() {
        use cuda_host::embedded::{ArtifactPayloadKind, artifact_bundles_from_current_exe};
        if !cfg!(bloomery_grid_wait) {
            eprintln!("skip: no kernel of this build waits");
            return;
        }
        let bundles = artifact_bundles_from_current_exe().expect("the test binary's bundles");
        let (mut entries, mut seen) = (0, 0);
        for b in &bundles {
            let Some(text) = b.payload(ArtifactPayloadKind::Ptx) else {
                continue;
            };
            let text = String::from_utf8_lossy(text);
            for part in text.split("\n.visible .entry ").skip(1) {
                entries += 1;
                if !part.starts_with("gdn_conv_rows(") {
                    continue;
                }
                seen += 1;
                let (ahead, _) = part.split_once("griddepcontrol.wait").expect("a wait");
                let plain = |kind: &str| {
                    let loads = ahead.lines().map(str::trim_start);
                    loads.filter(|l| l.starts_with(kind)).count()
                };
                let (quads, words) = (plain("ld.global.v4."), plain("ld.global."));
                let nc = plain("ld.global.nc");
                assert_eq!(quads, 4, "a lane's taps");
                assert!(
                    words - nc >= quads + 12,
                    "the ring's rows: {words} loads, {nc} nc"
                );
            }
        }
        if entries == 0 {
            eprintln!("skip: the binary was packed, so it carries no PTX to read");
            return;
        }
        assert_eq!(seen, 1, "the entry");
    }
}
