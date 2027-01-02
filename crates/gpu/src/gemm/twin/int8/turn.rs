//! What a warp does with [`RUNS`] runs of values it holds side by side, value `l` of each in lane `l`: each run's
//! largest value or sum, a run a pair of lanes, and the codes of four runs turned into the words of each. It names
//! nothing but `cuda_device`, so `crates/warp-sim` runs this file without a card.

use cuda_device::{thread, warp};

/// Runs a warp holds at once.
pub(crate) const RUNS: usize = 16;

/// One halving of [`fold`]: the warp's lanes pair up `2H` apart, one of a pair keeps the first `H` runs it holds and the
/// other the second, each with what its partner held of them.
#[inline(always)]
fn halve<const H: usize, const SUM: bool>(v: &mut [f32; RUNS], lane: usize) {
    let second = lane & (2 * H) != 0;
    for i in 0..H {
        thread::__unroll_config::<0>();
        let (keep, give) = if second {
            (v[i + H], v[i])
        } else {
            (v[i], v[i + H])
        };
        let got = warp::shuffle_xor_f32(give, 2 * H as u32);
        v[i] = if SUM { keep + got } else { keep.max(got) };
    }
}

/// Over the warp, the largest of run `lane / 2`'s values, or `SUM` their sum: sixteen shuffles for the sixteen runs, where
/// one after another they take five each. `v` is spent.
#[inline(always)]
pub(crate) fn fold<const SUM: bool>(v: &mut [f32; RUNS], lane: usize) -> f32 {
    halve::<8, SUM>(v, lane);
    halve::<4, SUM>(v, lane);
    halve::<2, SUM>(v, lane);
    halve::<1, SUM>(v, lane);
    let got = warp::shuffle_xor_f32(v[0], 1);
    if SUM { v[0] + got } else { v[0].max(got) }
}

/// The word of run `lane % 4` that holds the codes of this lane and the three beside it in lane order, from `codes`, this
/// lane's code of each of four runs in byte order.
#[inline(always)]
pub(crate) fn turn(codes: u32, lane: usize) -> u32 {
    let got = warp::shuffle_xor(codes, 2);
    let two = if lane & 2 == 0 {
        (codes & 0xffff) | (got << 16)
    } else {
        (got >> 16) | (codes & 0xffff_0000)
    };
    let got = warp::shuffle_xor(two, 1);
    if lane & 1 == 0 {
        (two & 0x00ff_00ff) | ((got & 0x00ff_00ff) << 8)
    } else {
        ((got >> 8) & 0x00ff_00ff) | (two & 0xff00_ff00)
    }
}
