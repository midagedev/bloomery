//! What a norm's warp does with the int8 runs it holds side by side, ten of a stream of 2,560 values and never more than
//! [`RUNS`], eight of them at a time, without a card:
//! `crates/gpu/src/gemm/twin/int8/turn.rs`, the file the kernel is compiled from, run on a host warp ([`warp_sim`]) in every
//! schedule of [`warp_sim::SCHEDULES`]. Not covered: the block's barriers and its other warps, which
//! `gate-gpu-hc-gated`'s clause 13 runs on the card.

// The source names its warp `cuda_device`.
extern crate warp_sim as cuda_device;

#[path = "../../gpu/src/gemm/twin/int8/turn.rs"]
#[expect(
    clippy::needless_range_loop,
    reason = "a kernel's loop, unrolled over its index"
)]
mod turn;

use turn::{HALF, RUNS, fold, turn};
use warp_sim::{LANES, Output, SCHEDULES, warp};

/// Value `l` of run `r`, small integers whose sums are exact in any order, negative ones among them.
fn value(r: usize, l: usize) -> f32 {
    ((r * 37 + l * 101 + r * l * 7) % 251) as f32 - 125.0
}

/// Each run's largest value and its sum are what its 32 lanes hold, in lanes `2r` and `2r + 1` of either half of the warp,
/// for each eight of the [`RUNS`]. Mutants: a halving by
/// `H` lanes in place of `2H`; the half a lane gives kept; the last shuffle left out.
#[test]
fn a_warp_folds_eight_runs_at_once() {
    for (schedule, first) in SCHEDULES
        .into_iter()
        .flat_map(|s| [(s, 0), (s, RUNS - HALF)])
    {
        let out = Output::new(2 * LANES, f32::NAN);
        let ran = warp_sim::run(schedule, &mut [], |_| {
            let lane = warp::lane_id() as usize;
            let held: [f32; HALF] = std::array::from_fn(|r| value(first + r, lane));
            let top = fold::<false>(&mut held.clone(), lane);
            let sum = fold::<true>(&mut held.clone(), lane);
            // SAFETY: two entries a lane, its own.
            unsafe {
                *out.slice().get_unchecked_mut(lane) = top;
                *out.slice().get_unchecked_mut(LANES + lane) = sum;
            }
        });
        assert_eq!(ran, Ok(()), "{schedule:?}");
        let out = out.into_vec();
        for lane in 0..LANES {
            let run = (0..LANES).map(|l| value(first + lane / 2 % HALF, l));
            let top = run.clone().fold(f32::NEG_INFINITY, f32::max);
            assert_eq!(out[lane], top, "lane {lane}, {schedule:?}");
            assert_eq!(
                out[LANES + lane],
                run.sum::<f32>(),
                "lane {lane}, {schedule:?}"
            );
        }
    }
}

/// Lane `l`'s word is run `l % 4`'s codes of lanes `l / 4 * 4 ..`, in lane order from the low byte. Mutant:
/// the odd lanes' mask the even ones'.
#[test]
fn four_lanes_turn_their_codes_into_words_of_a_run() {
    let code = |r: usize, l: usize| (r * 64 + l + 1) as u32 & 0xff;
    for schedule in SCHEDULES {
        let out = Output::new(LANES, 0u32);
        let ran = warp_sim::run(schedule, &mut [], |_| {
            let lane = warp::lane_id() as usize;
            let codes = (0..4).fold(0, |w, r| w | code(r, lane) << (8 * r));
            // SAFETY: an entry a lane, its own.
            unsafe { *out.slice().get_unchecked_mut(lane) = turn(codes, lane) };
        });
        assert_eq!(ran, Ok(()), "{schedule:?}");
        for (lane, word) in out.into_vec().into_iter().enumerate() {
            let want = (0..4).fold(0, |w, j| w | code(lane % 4, lane / 4 * 4 + j) << (8 * j));
            assert_eq!(word, want, "lane {lane}, {schedule:?}");
        }
    }
}
