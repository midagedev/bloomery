//! The resident bonus on the softmax router whose last slot is a shared expert's
//! ([`crate::arch::qwen3moe::router`]): the picks of a decode row made again, by its probabilities, with
//! the experts the card does not hold taken at `e^−λ` of theirs.
//!
//! [`crate::route_dial`] adds its bonus λ to a selection value, a score plus the file's bias. This
//! router has no bias: it takes the largest probabilities, so λ is on the logit. `logit + λ` for an
//! expert on the card orders the experts as `p` does for it and `p · e^−λ` for one off it. The picked
//! experts' weights are their unbiased probabilities, renormalized over the picks, the router's own
//! rule.
//!
//! One launch after the router's ([`Steer::enqueue`]) reads the probabilities it left and the layer's
//! row of the slot map, and writes the routed slots' ids and weights over them; the shared expert's slot
//! stays. The map is read when the launch runs, as the handoff after it reads it, so an expert a
//! residency pass moved is seen by both alike, in a captured graph too. A token the router refused has
//! NaN probabilities: its slots stay as the router left them, NaN weights, and its fault is raised.
//! The router's entries are unchanged.

use crate::arch::qwen3moe::router::gated::{ROW_WIDE, RouterOut};
use crate::hybrid::HOST;
use crate::route_core::take;
use crate::{GpuError, launch_u32};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{
    DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, thread, warp,
};
use cuda_host::cuda_module;
use model::arch::models::shape::RouterBody;
use std::sync::Arc;

/// Experts a lane owns (`lane + 32 j`), and a token's.
const PER_LANE: usize = 16;
pub const EXPERTS: usize = 32 * PER_LANE;
/// Tokens a block picks for, a warp each.
const WARPS: usize = 8;
const THREADS_U32: u32 = 256;
// The entry's launch contract spells the block and EXPERTS out; a lane's experts are bits of a u32; the
// block's shared memory is a token's probabilities a warp.
const _: () = assert!(WARPS * 32 == THREADS_U32 as usize && EXPERTS == 512 && PER_LANE <= 32);
const _: () = assert!(ROW_WIDE.per_lane() as usize == PER_LANE && WARPS * EXPERTS * 4 <= 48 * 1024);

/// The largest λ: past it a probability taken at `e^−λ` may underflow, and the host's experts would
/// be ordered by their ids.
pub const LAMBDA_MAX: f32 = 32.0;

#[cuda_module]
mod route_steer_kernels {
    use super::*;

    /// The routed picks of `n_tok` tokens from their probabilities (512 a token), warp `w` of block
    /// `b` token `8 b + w`'s: the `used` largest of `probs[e]` where `map[row_off + e]` is a card slot
    /// and `probs[e] · damp` where it is [`HOST`], ties toward the smaller id, in that order into
    /// `ids[t·(used + 1) + s]`; `weights[t·(used + 1) + s]` the pick's own `probs` over their sum, taken
    /// in f64 in slot order and rounded once. Slot `used` is not written. A token with a probability
    /// that is not finite keeps its slots.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            used >= 1,
            used <= 32,
            probs.len() >= 512 * n_tok,
            map.len() >= row_off + 512,
            ids.len() >= (used + 1) * n_tok,
            weights.len() >= (used + 1) * n_tok
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    pub fn softmax_route_steer_512(
        probs: &[f32],
        map: &[u32],
        row_off: u32,
        damp: f32,
        n_tok: u32,
        used: u32,
        mut ids: DisjointSlice<u32>,
        mut weights: DisjointSlice<f32>,
    ) {
        static mut P: SharedArray<f32, { WARPS * EXPERTS }> = SharedArray::UNINIT;
        let wi = thread::threadIdx_x() as usize / 32;
        let t = thread::blockIdx_x() as usize * WARPS + wi;
        if t >= n_tok as usize {
            return; // warp-uniform
        }
        let lane = warp::lane_id() as usize;
        let used = used as usize;
        // SAFETY: P is this block's own allocation (the raw form reaches the `static mut` without a
        // reference), and warp wi < WARPS takes its EXPERTS entries alone.
        let p = unsafe { SharedArray::as_raw_mut_ptr(&raw mut P).add(wi * EXPERTS) };
        let mut finite = true;
        // Bit j: this lane's expert `lane + 32 j` has a card slot.
        let mut held = 0u32;
        let mut j = 0usize;
        while j < PER_LANE {
            let e = lane + 32 * j;
            // SAFETY: e < EXPERTS and t < n_tok, inside probs, and row_off + e inside map, by the
            // launch contract; entry e of the warp's shared row is this lane's own.
            unsafe {
                let v = *probs.get_unchecked(t * EXPERTS + e);
                let place = *map.get_unchecked(row_off as usize + e);
                *p.add(e) = v;
                // `&`, not `&&`: every test runs.
                finite &= v.is_finite();
                held |= u32::from(place != HOST) << j;
            }
            j += 1;
        }
        // Warp-uniform: every lane leaves the ballot with the same mask.
        if warp::ballot(!finite) != 0 {
            return;
        }
        // Every lane reads each round's winner, whichever lane wrote it.
        warp::sync_mask(u32::MAX);

        let mut taken = 0u32;
        // The picks' f64 sum in slot order (the same on every lane), and this lane's own slot's.
        let mut chosen = 0.0f64;
        let mut mine = 0.0f32;
        let mut s = 0usize;
        while s < used {
            let mut bv = f32::NEG_INFINITY;
            let mut bi = 0u32;
            let mut j = 0usize;
            while j < PER_LANE {
                if (taken >> j) & 1 == 0 {
                    let e = lane + 32 * j;
                    // SAFETY: e < EXPERTS, this lane's own entry.
                    let v = unsafe { *p.add(e) };
                    let v = if (held >> j) & 1 != 0 { v } else { v * damp };
                    if take::<false>(v, e as u32, bv, bi) {
                        bv = v;
                        bi = e as u32;
                    }
                }
                j += 1;
            }
            let mut off = 16u32;
            while off > 0 {
                let (ov, oi) = (warp::shuffle_xor_f32(bv, off), warp::shuffle_xor(bi, off));
                if take::<false>(ov, oi, bv, bi) {
                    bv = ov;
                    bi = oi;
                }
                off >>= 1;
            }
            // Every lane leaves the butterfly with the same winner; its owner marks it taken.
            if bi as usize % 32 == lane {
                taken |= 1 << (bi as usize / 32);
            }
            // SAFETY: bi < EXPERTS, published by the warp sync above and not written since.
            let pw = unsafe { *p.add(bi as usize) };
            chosen += f64::from(pw);
            if lane == s {
                mine = pw;
            }
            if lane == 0 {
                // SAFETY: s < used, inside token t's ids slots (the launch contract); lane 0 alone
                // writes it.
                unsafe { *ids.get_unchecked_mut(t * (used + 1) + s) = bi };
            }
            s += 1;
        }
        let chosen = chosen as f32;
        if lane < used {
            // SAFETY: lane < used, inside token t's weights slots (the launch contract), slot
            // `lane`'s only writer.
            unsafe { *weights.get_unchecked_mut(t * (used + 1) + lane) = mine / chosen };
        }
    }
}

/// A load's resident bonus on this router: the entry, and each layer's factor.
pub struct Steer {
    module: route_steer_kernels::LoadedModule,
    /// `e^−λ` of layer `l`; `None` where the layer keeps its router's picks.
    damp: Vec<Option<f32>>,
}

impl Steer {
    /// The bonus `lambda[l]` of each layer. A λ that is not 0 to [`LAMBDA_MAX`] is refused by name.
    /// Load-time only.
    pub fn load(ctx: &Arc<CudaContext>, lambda: &[Option<f32>]) -> Result<Steer, GpuError> {
        let damp = damps(lambda)?;
        // SAFETY: this package owns the embedded device bundle produced for the module above; the
        // launcher checks its launch contract.
        let module = unsafe { crate::shared_module!(route_steer_kernels, ctx)? };
        Ok(Steer { module, damp })
    }

    /// The layers it steers: a launch each in a walk.
    #[must_use]
    pub fn layers(&self) -> usize {
        self.damp.iter().flatten().count()
    }

    /// Make layer `l`'s picks of `n` tokens again over `out`, which its router's launch wrote on
    /// `stream` before, by the layer's row of the slot map, `map` from `row_off`; nothing for a layer
    /// it does not steer. Buffers cut for another router than the 512-expert one are refused by name.
    /// Asynchronous, allocation-free, capturable.
    pub fn enqueue(
        &self,
        stream: &CudaStream,
        l: usize,
        (map, row_off): (&DeviceBuffer<u32>, usize),
        n: usize,
        out: &mut RouterOut,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "route_steer::enqueue";
        let Some(damp) = self.damp.get(l).copied().flatten() else {
            return Ok(());
        };
        let used = out.used_for(WHAT, RouterBody::Qwen35moe, Some(PER_LANE as u32))?;
        if !(1..=out.tokens()).contains(&n) {
            return Err(GpuError::shape(
                WHAT,
                format!("{n} tokens over buffers for {}", out.tokens()),
            ));
        }
        let grid = launch_u32(WHAT, "grid", n.div_ceil(WARPS))?;
        let cfg = LaunchConfig1D::new(grid, THREADS_U32, 0);
        let prep = self.module.prepare_softmax_route_steer_512(cfg)?;
        self.module.softmax_route_steer_512(
            stream,
            &prep,
            &out.probs,
            map,
            launch_u32(WHAT, "row_off", row_off)?,
            damp,
            launch_u32(WHAT, "n", n)?,
            used,
            &mut out.ids,
            &mut out.weights,
        )?;
        Ok(())
    }
}

/// `e^−λ` of each layer's λ.
fn damps(lambda: &[Option<f32>]) -> Result<Vec<Option<f32>>, GpuError> {
    let of = |l: f32| {
        if (0.0..=LAMBDA_MAX).contains(&l) {
            Ok((-l).exp())
        } else {
            Err(GpuError::shape(
                "route_steer",
                format!(
                    "BLOOMERY_ROUTE_RESIDENT_BONUS={l}: on a softmax router the bonus is on the logit, \
                     0 to {LAMBDA_MAX}"
                ),
            ))
        }
    };
    lambda.iter().map(|l| l.map(of).transpose()).collect()
}

#[cfg(test)]
mod tests {
    use super::{EXPERTS, LAMBDA_MAX, Steer, damps};
    use crate::Gpu;
    use crate::arch::qwen3moe::router::gated::{RouterKernels, RouterOut};
    use crate::hybrid::HOST;
    use crate::route_softmax::RouterDims;
    use crate::span_test::Lcg;
    use cuda_core::DeviceBuffer;
    use model::arch::models::shape::{MoeShape, rules};

    const USED: usize = 10;
    const ROWS: usize = EXPERTS + 1;
    const SLOTS: usize = USED + 1;

    /// The rule a warp runs, over one token's probabilities.
    fn picks(p: &[f32], held: impl Fn(usize) -> bool, damp: f32) -> (Vec<u32>, Vec<f32>) {
        let mut order: Vec<usize> = (0..p.len()).collect();
        let key = |e: usize| if held(e) { p[e] } else { p[e] * damp };
        order.sort_by(|&a, &b| key(b).total_cmp(&key(a)).then(a.cmp(&b)));
        order.truncate(USED);
        let sum = order.iter().fold(0.0f64, |s, &e| s + f64::from(p[e])) as f32;
        (
            order.iter().map(|&e| e as u32).collect(),
            order.iter().map(|&e| p[e] / sum).collect(),
        )
    }

    /// A λ of 0 is the router's own order, a larger one a smaller factor, and a layer without one
    /// stays without. One that would lose the host's order to underflow is refused.
    #[test]
    fn a_bonus_is_a_factor_of_the_hosts_probabilities() {
        let d = damps(&[Some(0.0), None, Some(0.5)]).expect("in range");
        assert_eq!((d[0], d[1]), (Some(1.0), None));
        assert!((d[2].expect("a factor") - 0.606_530_7).abs() < 1e-6);
        assert!(damps(&[Some(LAMBDA_MAX)]).expect("the largest")[0].expect("a factor") > 1e-14);
        for bad in [-0.1, LAMBDA_MAX + 1.0, f32::NAN] {
            assert!(damps(&[Some(bad)]).is_err(), "{bad}");
        }
    }

    /// Over the router's own launch: λ = 0 leaves its ids and weights bit for bit; λ of 0.5 and 4 make
    /// the rule's picks and weights over the probabilities it left, from the map's row at an offset,
    /// and move some; the shared expert's slot, a layer without a bonus and a refused token keep what
    /// the router wrote.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it"]
    fn hw_the_steered_picks_are_the_rules() {
        const N: usize = 5;
        const OFF: usize = 3 * EXPERTS;
        let gpu = Gpu::new().expect("card");
        let stream = gpu.stream();
        let router = RouterKernels::load(gpu.context()).expect("router");
        let mut rng = Lcg(0x5eed_0b05);
        let mut unit = || (rng.next_u32() >> 8) as f32 / (1u32 << 24) as f32;
        let mut logits: Vec<f32> = (0..N * ROWS).map(|_| 6.0 * unit() - 3.0).collect();
        let bad = 2usize;
        logits[bad * ROWS + 77] = f32::NAN;
        let map: Vec<u32> = (0..OFF + EXPERTS)
            .map(|i| if unit() < 0.4 { i as u32 } else { HOST })
            .collect();
        let dims = RouterDims::of(MoeShape {
            rule: rules::SOFTMAX_NORM_GATED,
            experts: EXPERTS as u32,
            top_k: USED as u32,
        })
        .expect("dims");
        let map_card = DeviceBuffer::from_host(stream, &map).expect("map");
        let lambdas = [Some(0.0), Some(0.5), Some(4.0), None];
        let steer = Steer::load(gpu.context(), &lambdas).expect("module");
        assert_eq!(steer.layers(), 3);
        for (l, lambda) in lambdas.into_iter().enumerate() {
            let mut out = RouterOut::with_tokens(stream, dims, N).expect("buffers");
            out.logits = DeviceBuffer::from_host(stream, &logits).expect("logits");
            router
                .enqueue_route(stream, N, gpu.unlabelled_sink(), &mut out)
                .expect("route");
            let probs = out.probs.to_host_vec(stream).expect("probs");
            let ids0 = out.ids.to_host_vec(stream).expect("ids");
            let w0 = out.weights.to_host_vec(stream).expect("weights");
            steer
                .enqueue(stream, l, (&map_card, OFF), N, &mut out)
                .expect("steer");
            let ids = out.ids.to_host_vec(stream).expect("ids");
            let w = out.weights.to_host_vec(stream).expect("weights");
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            if lambda.unwrap_or(0.0) == 0.0 {
                assert_eq!(ids, ids0, "layer {l}");
                assert_eq!(bits(&w), bits(&w0), "layer {l}");
                continue;
            }
            let damp = (-lambda.expect("a bonus")).exp();
            let mut moved = 0;
            for t in 0..N {
                let (at, end) = (t * SLOTS, t * SLOTS + USED);
                assert_eq!(ids[end], ids0[end], "token {t}'s shared slot");
                assert_eq!(w[end].to_bits(), w0[end].to_bits(), "token {t}'s gate");
                if t == bad {
                    assert_eq!(ids[at..end], ids0[at..end]);
                    assert!(w[at..end].iter().all(|x| x.is_nan()));
                    continue;
                }
                let p = &probs[t * EXPERTS..(t + 1) * EXPERTS];
                let (want, want_w) = picks(p, |e| map[OFF + e] != HOST, damp);
                assert_eq!(ids[at..end], want, "layer {l} token {t}");
                assert_eq!(
                    bits(&w[at..end]),
                    bits(&want_w),
                    "layer {l} token {t}'s weights"
                );
                moved += usize::from(ids[at..end] != ids0[at..end]);
            }
            assert!(moved > 0, "a bonus of {lambda:?} moved no pick");
        }
        // The refused token's fault, the router's own.
        assert!(gpu.take_fault().expect("the word").is_some());
    }
}
