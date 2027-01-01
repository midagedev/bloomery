//! The top-k pick of a routing warp, for the routers that softmax one token's experts in one warp:
//! the gated router ([`crate::arch::qwen3moe::router`]) picks through [`top_picks`], and the plain
//! one ([`crate::route_softmax`]) keeps the same scan in its own body.
//!
//! The probabilities stand in the token's `n = 32 · PER_LANE` shared entries, lane `L` owning
//! entries `L + 32 j`. Slot `s` takes the `s`-th expert under [`take`]`::<false>`: the greater
//! probability, and of two equal ones the smaller id. Its weight is its probability over the picks'
//! sum, which is taken in f64 in slot order. Every form of the pick leaves the same bits:
//!
//! - [`SCAN`]: a round a slot, each a walk of the lane's entries out of shared memory and a
//!   butterfly of five steps.
//! - [`ROUNDS`]: a round a slot over entries that stay in registers, the winner found by two
//!   `redux.sync`: the greatest probability, then the smallest id that has it.
//! - [`LIST`]: no rounds. The `used`-th greatest of the 32 lanes' greatest probabilities bounds the
//!   picks from below, since `used` lanes hold an entry at or above it. The entries at or above it
//!   are listed in id order (11.6 on average for the top 10 of 512, in a model of independent
//!   logits), and each lane counts the ones that come before its own. A list past a warp's 32 lanes
//!   falls back to [`SCAN`].
//!
//! A probability is finite and not negative, so its bits order as its value does, and they are at
//! most `1.0`'s: one may be added to them.

use crate::fault::{FaultSink, FaultSite};
use crate::route_core::take;
use cuda_device::{thread, warp};

/// The forms of [`top_picks`].
pub(crate) const SCAN: u32 = 0;
pub(crate) const ROUNDS: u32 = 1;
pub(crate) const LIST: u32 = 2;

/// Entries [`LIST`] holds, a lane each.
const LISTED: u32 = 32;

/// Where a routing warp leaves a token's routing.
pub(crate) trait RouteOut {
    /// Expert `e`'s probability.
    ///
    /// # Safety
    /// `e` is below the experts, written by one lane.
    unsafe fn prob(&mut self, e: usize, v: f32);
    /// Slot `s`'s expert.
    ///
    /// # Safety
    /// `s` is at most the routed slots, written by one lane.
    unsafe fn id(&mut self, s: usize, v: u32);
    /// Slot `s`'s weight.
    ///
    /// # Safety
    /// As [`RouteOut::id`].
    unsafe fn weight(&mut self, s: usize, v: f32);
    /// The router's fault, raised once a token.
    fn raise(&self, fault: FaultSink) {
        fault.raise(FaultSite::Router);
    }
}

/// `(v, i)` becomes the running best `(bv, bi)` when it beats it under
/// [`take`]`::<false>`.
#[inline(always)]
fn keep(v: f32, i: u32, bv: &mut f32, bi: &mut u32) {
    if take::<false>(v, i, *bv, *bi) {
        *bv = v;
        *bi = i;
    }
}

/// A probability `p` as a rescan candidate: itself when its bit `free` is set,
/// else `−inf`, which [`take`]`::<false>` never takes over the seed `(−inf, 0)`
/// or a probability.
#[inline(always)]
fn untaken(free: u32, p: f32) -> f32 {
    if free != 0 { p } else { f32::NEG_INFINITY }
}

/// 1 where entry `a` comes before entry `b`, each a probability's bits and its place, else 0: the
/// greater probability, and of two equal ones the lower place. A place against itself is 0.
#[inline(always)]
fn comes_first(a: (u32, u32), b: (u32, u32)) -> u32 {
    u32::from(a.0 + u32::from(a.1 < b.1) > b.0)
}

/// The top `used` of a token's `32 · PER_LANE` probabilities `p` into `out`'s slots `0 .. used`, ids
/// and weights, in the form `PICK` (module doc). `p` is scratch afterwards.
///
/// # Safety
///
/// All 32 lanes of the warp call it, converged, with the same `p` and `used`; `p` points to
/// `32 · PER_LANE` probabilities (finite, 0 to 1) in the block's shared memory, published to the
/// warp, that no other warp touches; `1 <= used <= 32`; `out`'s slots below `used` are this warp's.
#[inline(always)]
pub(crate) unsafe fn top_picks<const PER_LANE: usize, const PICK: u32>(
    p: *mut f32,
    used: usize,
    out: &mut impl RouteOut,
) {
    const { assert!(PICK == SCAN || PICK == ROUNDS || PICK == LIST) };
    // SAFETY: each form's contract is this fn's; `list_picks` leaves `p` as it was where it says it
    // made no picks.
    unsafe {
        if PICK == ROUNDS {
            round_picks::<PER_LANE>(p, used, out);
        } else if PICK == SCAN || !list_picks::<PER_LANE>(p, used, out) {
            scan_picks::<PER_LANE>(p, used, out);
        }
    }
}

/// [`SCAN`].
///
/// # Safety
/// [`top_picks`]'s.
#[inline(always)]
unsafe fn scan_picks<const PER_LANE: usize>(p: *mut f32, used: usize, out: &mut impl RouteOut) {
    // A lane's taken entries are the bits of one u32, walked four at a time.
    const { assert!(PER_LANE.is_multiple_of(4) && PER_LANE <= 32) };
    let lane = warp::lane_id() as usize;
    let mut taken = 0u32;
    // The chosen probabilities' f64 sum in slot order (the same on every
    // lane), and this lane's own slot's probability.
    let mut chosen = 0.0f64;
    let mut mine = 0.0f32;
    let mut s = 0usize;
    while s < used {
        // Four running bests, one per entry `j` mod 4, merged after the walk:
        // `take` is a total order, so the merge picks the entry one running
        // best picks, on chains a quarter as long.
        let (mut v0, mut i0) = (f32::NEG_INFINITY, 0u32);
        let (mut v1, mut i1) = (f32::NEG_INFINITY, 0u32);
        let (mut v2, mut i2) = (f32::NEG_INFINITY, 0u32);
        let (mut v3, mut i3) = (f32::NEG_INFINITY, 0u32);
        let mut j = 0usize;
        while j < PER_LANE {
            let e = lane + 32 * j;
            // SAFETY: e + 96 < 32·PER_LANE (j + 3 < PER_LANE, a multiple of
            // 4), this lane's own entries.
            let (a, b, c, d) =
                unsafe { (*p.add(e), *p.add(e + 32), *p.add(e + 64), *p.add(e + 96)) };
            let free = !taken >> j;
            keep(untaken(free & 1, a), e as u32, &mut v0, &mut i0);
            keep(untaken(free & 2, b), (e + 32) as u32, &mut v1, &mut i1);
            keep(untaken(free & 4, c), (e + 64) as u32, &mut v2, &mut i2);
            keep(untaken(free & 8, d), (e + 96) as u32, &mut v3, &mut i3);
            j += 4;
        }
        keep(v1, i1, &mut v0, &mut i0);
        keep(v3, i3, &mut v2, &mut i2);
        let (mut bv, mut bi) = (v0, i0);
        keep(v2, i2, &mut bv, &mut bi);
        let mut off = 16u32;
        while off > 0 {
            let (ov, oi) = (warp::shuffle_xor_f32(bv, off), warp::shuffle_xor(bi, off));
            if take::<false>(ov, oi, bv, bi) {
                bv = ov;
                bi = oi;
            }
            off >>= 1;
        }
        // Every lane leaves the butterfly with the same winner; its owner
        // marks it taken.
        if bi as usize % 32 == lane {
            taken |= 1 << (bi as usize / 32);
        }
        // SAFETY: bi < 32·PER_LANE — inside the token's entries, published to
        // the warp and not written since (this fn's contract).
        let pw = unsafe { *p.add(bi as usize) };
        chosen += f64::from(pw);
        if lane == s {
            mine = pw;
        }
        if lane == 0 {
            // SAFETY: s < used, and lane 0 is the slot's only writer.
            unsafe { out.id(s, bi) };
        }
        s += 1;
    }
    let chosen = chosen as f32;
    if lane < used {
        // SAFETY: lane < used, and lane `lane` is the slot's only writer.
        unsafe { out.weight(lane, mine / chosen) };
    }
}

/// [`ROUNDS`].
///
/// # Safety
/// [`top_picks`]'s.
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
#[inline(always)]
unsafe fn round_picks<const PER_LANE: usize>(p: *mut f32, used: usize, out: &mut impl RouteOut) {
    const { assert!(PER_LANE <= 32) };
    let lane = warp::lane_id();
    // An entry's bits plus one; 0 once it is taken.
    let mut v = [0u32; PER_LANE];
    for j in 0..PER_LANE {
        thread::__unroll_config::<0>();
        // SAFETY: lane + 32 j < 32·PER_LANE, this lane's own entry.
        v[j] = unsafe { *p.add(lane as usize + 32 * j) }.to_bits() + 1;
    }
    let mut chosen = 0.0f64;
    let mut mine = 0.0f32;
    let mut s = 0usize;
    while s < used {
        let mut best = [0u32; 4];
        for j in 0..PER_LANE {
            thread::__unroll_config::<0>();
            best[j % 4] = best[j % 4].max(v[j]);
        }
        let own = best[0].max(best[1]).max(best[2].max(best[3]));
        // At least 1: fewer than 32·PER_LANE entries are taken.
        let top = warp::redux_sync_max_u32(u32::MAX, own);
        // A lane's ids ascend with `j`, so its lowest hit is its smallest id.
        let mut hit = 0u32;
        for j in 0..PER_LANE {
            thread::__unroll_config::<0>();
            hit |= u32::from(v[j] == top) << j;
        }
        let first = if hit != 0 {
            lane + 32 * hit.trailing_zeros()
        } else {
            u32::MAX
        };
        let id = warp::redux_sync_min_u32(u32::MAX, first);
        for j in 0..PER_LANE {
            thread::__unroll_config::<0>();
            v[j] = if lane + 32 * j as u32 == id { 0 } else { v[j] };
        }
        let pw = f32::from_bits(top - 1);
        chosen += f64::from(pw);
        if lane as usize == s {
            mine = pw;
        }
        if lane == 0 {
            // SAFETY: s < used, and lane 0 is the slot's only writer.
            unsafe { out.id(s, id) };
        }
        s += 1;
    }
    let chosen = chosen as f32;
    if (lane as usize) < used {
        // SAFETY: lane < used, and lane `lane` is the slot's only writer.
        unsafe { out.weight(lane as usize, mine / chosen) };
    }
}

/// [`LIST`]: whether it made the picks. False, on every lane, where more than [`LISTED`] entries
/// stand at or above the bound; `p` then holds the probabilities again.
///
/// # Safety
/// [`top_picks`]'s.
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
#[inline(always)]
unsafe fn list_picks<const PER_LANE: usize>(
    p: *mut f32,
    used: usize,
    out: &mut impl RouteOut,
) -> bool {
    // The list's probabilities, its ids and the picks' probabilities by slot, 32 words each, stand
    // over the token's entries.
    const { assert!(PER_LANE >= 3 && PER_LANE <= 32 && LISTED == 32) };
    let lane = warp::lane_id();
    let words = p.cast::<u32>();
    let mut v = [0u32; PER_LANE];
    let mut best = [0u32; 4];
    for j in 0..PER_LANE {
        thread::__unroll_config::<0>();
        // SAFETY: lane + 32 j < 32·PER_LANE, this lane's own entry; an f32's bits are a u32.
        v[j] = unsafe { *words.add(lane as usize + 32 * j) };
        best[j % 4] = best[j % 4].max(v[j]);
    }
    let own = best[0].max(best[1]).max(best[2].max(best[3]));
    // The lanes whose greatest comes before this lane's.
    let mut before = 0u32;
    for l in 0..32usize {
        thread::__unroll_config::<0>();
        let l = l as u32;
        before += comes_first((warp::shuffle(own, l), l), (own, lane));
    }
    // The counts are 0 to 31, one lane each, so one lane holds the bound.
    let holder = warp::ballot(before == used as u32 - 1).trailing_zeros();
    let bound = warp::shuffle(own, holder);
    // Every lane has read its entries before the list goes over them.
    warp::sync_mask(u32::MAX);
    let lower_lanes = warp::lanemask_lt();
    let mut listed = 0u32;
    for j in 0..PER_LANE {
        thread::__unroll_config::<0>();
        let here = v[j] >= bound;
        let row = warp::ballot(here);
        let place = listed + (row & lower_lanes).count_ones();
        listed += row.count_ones();
        if here & (place < LISTED) {
            // SAFETY: place < 32, so both words are inside the token's entries (PER_LANE >= 3); a
            // place is one entry's, so one lane writes it.
            unsafe {
                *words.add(place as usize) = v[j];
                *words.add(32 + place as usize) = lane + 32 * j as u32;
            }
        }
    }
    // Warp-uniform: `listed` is summed from ballots.
    if listed > LISTED {
        for j in 0..PER_LANE {
            thread::__unroll_config::<0>();
            // SAFETY: as the load above.
            unsafe { *words.add(lane as usize + 32 * j) = v[j] };
        }
        warp::sync_mask(u32::MAX);
        return false;
    }
    warp::sync_mask(u32::MAX);
    // Lane `L` ranks the list's entry `L`. The list stands in id order, so of two equal entries the
    // earlier one comes first. Past the list a word is an older one, which the count leaves out.
    // SAFETY: lane < 32 and 32 + lane < 64, inside the token's entries, published above.
    let (mine, id) = unsafe { (*words.add(lane as usize), *words.add(32 + lane as usize)) };
    let mut rank = 0u32;
    let mut i = 0u32;
    while i < listed {
        for s in 0..8usize {
            thread::__unroll_config::<0>();
            let k = i + s as u32;
            // SAFETY: i <= 24 (a multiple of 8 below listed <= 32), so k < 32.
            let other = unsafe { *words.add(k as usize) };
            rank += u32::from(k < listed) & comes_first((other, k), (mine, lane));
        }
        i += 8;
    }
    // `used` lanes' greatest stand in the list, so its first `used` ranks are all there.
    let slot = rank as usize;
    let picked = (lane < listed) & (slot < used);
    if picked {
        // SAFETY: slot < used <= 32, so 64 + slot < 96 <= 32·PER_LANE; the ranks differ, so one
        // lane writes the word and the slot.
        unsafe {
            *words.add(64 + slot) = mine;
            out.id(slot, id);
        }
    }
    warp::sync_mask(u32::MAX);
    let mut chosen = 0.0f64;
    let mut s = 0usize;
    while s < used {
        // SAFETY: s < used <= 32: a pick's word, published above.
        chosen += f64::from(f32::from_bits(unsafe { *words.add(64 + s) }));
        s += 1;
    }
    let chosen = chosen as f32;
    if picked {
        // SAFETY: slot < used, and one lane holds the rank.
        unsafe { out.weight(slot, f32::from_bits(mine) / chosen) };
    }
    true
}

/// The least nonzero dividend [`quotient`] takes: from 2^-100 on, over a divisor of 1 to 2^10, no
/// quotient is subnormal and no remainder loses a bit under the smallest f32.
pub(crate) const QUOTIENT_FLOOR: f32 = f32::from_bits((127 - 100) << 23);

/// `x / b` bit for bit from `r = 1 / b`, for a `b` of 1 to 2^10 and an `x` that is 0 or from
/// [`QUOTIENT_FLOOR`] to 1. `x r` lies within 1.5 ulp of the quotient; the first correction brings
/// it within one, and from there a correction by the exact remainder and a correctly rounded `1 / b`
/// rounds as the division does (Markstein). Five operations that pipeline, against the division's
/// own sequence and its branch.
#[inline(always)]
pub(crate) fn quotient(x: f32, b: f32, r: f32) -> f32 {
    let q = x * r;
    let q = r.mul_add(q.mul_add(-b, x), q);
    r.mul_add(q.mul_add(-b, x), q)
}

#[cfg(test)]
mod tests {
    use super::{QUOTIENT_FLOOR, quotient};

    /// [`quotient`] is `/` over its whole domain: seeded dividends by value and by exponent against
    /// divisors by exponent, by value and next below a power of two, both ends and 0.
    #[test]
    fn the_quotient_is_the_division() {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut draw = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state >> 8
        };
        let (one, floor) = (1.0f32.to_bits(), QUOTIENT_FLOOR.to_bits());
        for i in 0..4_000_000u32 {
            let b = match i % 3 {
                0 => f32::from_bits(one + (draw() % (10 << 23)) as u32),
                1 => f32::from_bits(0x3FFF_FFFF - (draw() % 64) as u32 + ((i / 3 % 9) << 23)),
                _ => 1.0 + (draw() % (511 << 14)) as f32 / 16_384.0,
            };
            let x = match i % 5 {
                0 => 0.0,
                1 => 1.0,
                2 => QUOTIENT_FLOOR,
                _ => f32::from_bits(floor + (draw() % u64::from(one - floor)) as u32),
            };
            let got = quotient(x, b, 1.0 / b);
            assert_eq!(
                got.to_bits(),
                (x / b).to_bits(),
                "{x:e} / {b:e} is {:e}, not {got:e}",
                x / b
            );
        }
    }
}
