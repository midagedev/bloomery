//! A routing warp: one token's softmax and top-k pick, for the routers that softmax a token's experts
//! in one warp, the gated one ([`crate::arch::qwen3moe::router`]) and the plain one
//! ([`crate::route_softmax`]): [`route_token`]. The routers that score an expert by its own logit
//! ([`crate::route_body`]) pick by the same rounds ([`select_ord_n`]).
//!
//! `bloomery-warp-sim`'s tests compile this file and run it on the host, a lane at a time.
//!
//! The probabilities stand in the token's `n = 32 · PER_LANE` shared entries, lane `L` owning
//! entries `L + 32 j`. Slot `s` takes the `s`-th expert under [`take`](crate::route_core::take)`::<false>`:
//! the greater probability, and of two equal ones the smaller id. Its weight is its probability over
//! the picks' sum, which is taken in f64 in slot order. The pick has two forms, the same bits:
//!
//! - [`round_picks`]: a round a slot over entries that stay in registers, the winner found by two
//!   `redux.sync`: the greatest probability, then the smallest id that has it. Its time grows with
//!   the picks.
//! - [`list_picks`]: no rounds. The `used`-th greatest of the 32 lanes' greatest probabilities bounds
//!   the picks from below, since `used` lanes hold an entry at or above it. The entries at or above
//!   it are listed in id order (11.6 on average for the top 10 of 512, in a model of independent
//!   logits), and each lane counts the ones that come before its own. Its time does not grow with the
//!   picks; a list past a warp's 32 lanes is left to the rounds.
//!
//! [`LIST_FROM`] is the one place that says which form a pick count takes.
//!
//! A probability is finite and not negative, so its bits order as its value does, and they are at
//! most `1.0`'s: one may be added to them.

use crate::fault::{FaultSink, FaultSite};
use crate::route_core::{floor_divisor, renorm_divisor, sigmoid};
use cuda_device::{DisjointSlice, thread, warp};

/// Picks a token from which a pick lists; a smaller count takes rounds. A round is 0.08 us at 256
/// experts and 0.10 at 512, and the list as long as six to eight of them. [measured, RTX 5090, a fused
/// launch of 1 to 4 rows, `bench_picks --arm router_`]: at 10 picks of 512 experts the list is 0.14 to
/// 0.27 us ahead, at 8 of 256 the two are within 0.06 (with 8 rows the rounds are 0.41 ahead), at one
/// pick the rounds are 0.26 to 0.46 ahead.
pub(crate) const LIST_FROM: usize = 9;

/// Entries [`list_picks`] holds, a lane each, and the most picks a token takes.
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

/// Token `t`'s slots of a router's outputs: `n` probabilities and `slots` ids
/// and weights a token.
pub(crate) struct TokenRoute<'a, 'p, 'i, 'w> {
    pub(crate) t: usize,
    pub(crate) n: usize,
    pub(crate) slots: usize,
    pub(crate) probs: &'a mut DisjointSlice<'p, f32>,
    pub(crate) ids: &'a mut DisjointSlice<'i, u32>,
    pub(crate) weights: &'a mut DisjointSlice<'w, f32>,
}

impl RouteOut for TokenRoute<'_, '_, '_, '_> {
    #[inline(always)]
    unsafe fn prob(&mut self, e: usize, v: f32) {
        // SAFETY: inside token t's probabilities (`route_token`'s contract).
        unsafe { *self.probs.get_unchecked_mut(self.t * self.n + e) = v };
    }
    #[inline(always)]
    unsafe fn id(&mut self, s: usize, v: u32) {
        // SAFETY: inside token t's ids (`route_token`'s contract).
        unsafe { *self.ids.get_unchecked_mut(self.t * self.slots + s) = v };
    }
    #[inline(always)]
    unsafe fn weight(&mut self, s: usize, v: f32) {
        // SAFETY: inside token t's weights (`route_token`'s contract).
        unsafe { *self.weights.get_unchecked_mut(self.t * self.slots + s) = v };
    }
}

/// One token's routing by one warp over `n = 32 · PER_LANE` experts: lane `L`
/// brings the logits of experts `L + 32 j` in `x`, and every lane the same
/// `gate`, the logit of a shared expert that takes a slot of its own. The
/// warp leaves the softmax in `p` and in `out`, then per slot the id and the
/// weight: slots `s < used` in rank order (the pick, in the form [`LIST_FROM`]
/// says at `FROM`), and with a gate slot `used`, the shared expert's, `(n,
/// sigmoid(gate))`. `p` is scratch afterwards.
///
/// The softmax is the contract of [`crate::route_softmax`], op for op, with a
/// stage's `PER_LANE` entries in flight together: the finiteness and the
/// maximum come from one walk, and the divisions by the common sum are
/// [`quotient`]s. The f64 sum alone runs an entry at a time, since its order
/// is part of its bits. A warp with an exp so small that [`quotient`] does not
/// take it divides.
///
/// A token with a logit that is not finite, the gate among them, raises
/// [`FaultSite::Router`] on `fault`, gets NaN probabilities and weights in
/// every slot, and keeps its ids; the warp returns before the softmax.
///
/// # Safety
///
/// All 32 lanes of the warp call it, converged, with the same `gate`, `p` and
/// `used`; `p` points to `32 · PER_LANE` entries of the block's shared memory
/// that no other warp touches; `1 <= used <= 32`; `out`'s `32 · PER_LANE`
/// probabilities, its `used` slots and a gate's are written by this warp
/// alone; `PER_LANE` is 3 to 32.
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
#[inline(always)]
pub(crate) unsafe fn route_token<const PER_LANE: usize, const FROM: usize>(
    x: [f32; PER_LANE],
    gate: Option<f32>,
    p: *mut f32,
    used: usize,
    out: &mut impl RouteOut,
    fault: FaultSink,
) {
    // The softmax's divisor is at most n, [`quotient`]'s bound.
    const { assert!(32 * PER_LANE <= 1024) };
    let lane = warp::lane_id() as usize;
    let mut finite = match gate {
        Some(g) => g.is_finite(),
        None => true,
    };
    let mut best = [f32::NEG_INFINITY; 4];
    for j in 0..PER_LANE {
        thread::__unroll_config::<0>();
        // `&`, not `&&`: every test runs.
        finite &= x[j].is_finite();
        best[j % 4] = best[j % 4].max(x[j]);
    }
    // Warp-uniform: every lane leaves the ballot with the same mask.
    if warp::ballot(!finite) != 0 {
        let mut j = 0usize;
        while j < PER_LANE {
            // SAFETY: lane + 32 j < n — the token's probs slots (this fn's
            // contract); entries `lane + 32 j` are this lane's own.
            unsafe { out.prob(lane + 32 * j, f32::NAN) };
            j += 1;
        }
        if lane == 0 {
            out.raise(fault);
            let slots = used + usize::from(gate.is_some());
            let mut s = 0usize;
            while s < slots {
                // SAFETY: a slot of the token's (this fn's contract); lane 0
                // is the only writer.
                unsafe { out.weight(s, f32::NAN) };
                s += 1;
            }
        }
        return;
    }
    let mx = warp_max(best[0].max(best[1]).max(best[2].max(best[3])));
    let mut e = [0.0f32; PER_LANE];
    let mut small = false;
    for j in 0..PER_LANE {
        thread::__unroll_config::<0>();
        e[j] = (x[j] - mx).exp();
        small |= (e[j] != 0.0) & (e[j] < QUOTIENT_FLOOR);
    }
    let mut sum = 0.0f64;
    for j in 0..PER_LANE {
        thread::__unroll_config::<0>();
        sum += f64::from(e[j]);
    }
    let inv = warp_sum(sum) as f32;
    let r = 1.0 / inv;
    // Warp-uniform, as above.
    if warp::ballot(small) != 0 {
        for j in 0..PER_LANE {
            thread::__unroll_config::<0>();
            e[j] /= inv;
        }
    } else {
        for j in 0..PER_LANE {
            thread::__unroll_config::<0>();
            e[j] = quotient(e[j], inv, r);
        }
    }
    for j in 0..PER_LANE {
        thread::__unroll_config::<0>();
        // SAFETY: lane + 32 j < n — inside the token's shared entries and its
        // probs slots (this fn's contract), this lane's own.
        unsafe {
            *p.add(lane + 32 * j) = e[j];
            out.prob(lane + 32 * j, e[j]);
        }
    }
    // Every lane reads the others' probabilities.
    warp::sync_mask(u32::MAX);
    // SAFETY: `p` holds the token's probabilities, published above, each in 0
    // to 1 (an exp of at most 0 over a sum of at least 1); the rest is this
    // fn's contract. `list_picks` leaves `p` as it was where it says it made
    // no picks.
    unsafe {
        if used < FROM || !list_picks::<PER_LANE>(p, used, out) {
            round_picks::<PER_LANE>(p, used, out);
        }
    }
    if let Some(g) = gate
        && lane == 0
    {
        // SAFETY: slot `used` is the gate's (this fn's contract); lane 0 is
        // its only writer.
        unsafe {
            out.id(used, 32 * PER_LANE as u32);
            out.weight(used, sigmoid(g));
        }
    }
}

/// The greatest of the lanes' `v`, on every lane.
#[inline(always)]
fn warp_max(mut v: f32) -> f32 {
    let mut off = 16u32;
    while off > 0 {
        v = v.max(warp::shuffle_xor_f32(v, off));
        off >>= 1;
    }
    v
}

/// The lanes' `v` summed by a butterfly: both lanes of a pair add the same
/// two values, so every lane leaves with the same sum.
#[inline(always)]
fn warp_sum(mut v: f64) -> f64 {
    let mut off = 16u32;
    while off > 0 {
        v += warp::shuffle_xor_f64(v, off);
        off >>= 1;
    }
    v
}

/// `v` as a key of [`best_entry`]'s that orders as
/// [`take`](crate::route_core::take)`::<LARGER_ID>` orders the value: a greater
/// key for a greater value, one key for both zeros, and 0, an entry that is not
/// there, for what never beats `take`'s seed `(−inf, 0)`: a NaN, and −inf where
/// the smaller id comes first.
#[inline(always)]
pub(crate) fn order_key<const LARGER_ID: bool>(v: f32) -> u32 {
    let size = v.to_bits() & 0x7fff_ffff;
    let key = if v.to_bits() >> 31 != 0 {
        0x8000_0000 - size
    } else {
        0x8000_0000 + size
    };
    if v.is_nan() | (!LARGER_ID & (v == f32::NEG_INFINITY)) {
        0
    } else {
        key
    }
}

/// A round of a pick over the warp's keys, on every lane the greatest and the
/// expert that holds it: lane `L`'s `v[j]` is expert `L + 32 j`'s for `j <
/// per`, 0 where the expert is taken or not there. Of equal keys the smaller
/// id comes first, the larger with `LARGER_ID`. The winner's key is 0
/// afterwards. With no key left the greatest is 0 and the expert one of the
/// entries'.
///
/// All 32 lanes call it, converged, with the same `per`.
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
#[inline(always)]
pub(crate) fn best_entry<const N: usize, const LARGER_ID: bool>(
    v: &mut [u32; N],
    per: usize,
) -> (u32, u32) {
    const { assert!(N <= 32) };
    let lane = warp::lane_id();
    let mut best = [0u32; 4];
    for j in 0..N {
        thread::__unroll_config::<0>();
        if j < per {
            best[j % 4] = best[j % 4].max(v[j]);
        }
    }
    let own = best[0].max(best[1]).max(best[2].max(best[3]));
    let top = warp::redux_sync_max_u32(u32::MAX, own);
    let mut hit = 0u32;
    for j in 0..N {
        thread::__unroll_config::<0>();
        if j < per {
            hit |= u32::from(v[j] == top) << j;
        }
    }
    // A lane's ids ascend with `j`: its lowest hit is its smallest id, its highest the largest.
    let id = if LARGER_ID {
        let last = if hit != 0 {
            lane + 32 * (31 - hit.leading_zeros()) + 1
        } else {
            0
        };
        // A lane holds `top`, so the greatest is at least 1.
        warp::redux_sync_max_u32(u32::MAX, last) - 1
    } else {
        let first = if hit != 0 {
            lane + 32 * hit.trailing_zeros()
        } else {
            u32::MAX
        };
        warp::redux_sync_min_u32(u32::MAX, first)
    };
    for j in 0..N {
        thread::__unroll_config::<0>();
        if j < per {
            v[j] = if lane + 32 * j as u32 == id { 0 } else { v[j] };
        }
    }
    (top, id)
}

/// The selection of a router that scores an expert by its own logit, by one
/// warp: `U` rounds of [`best_entry`] over the selection values `sel_v`, lane
/// `L` holding those of experts `L + 32 j < E` in registers, then lane 0's
/// weights: a slot's `score` over the divisor of the `U` scores' f64 sum in
/// slot order ([`floor_divisor`] with `FLOOR`, else [`renorm_divisor`]), times
/// `scale`. Of equal selection values the larger expert id comes first with
/// `LARGER_ID` (V4.1's rule), the smaller without it (the rule of a reference
/// whose top-k packs the reversed index into its key, Mistral 5's `moe.py`). A
/// round that finds every expert taken or a NaN gives expert 0. With
/// `REFUSE_NAN` a selection value that is not finite makes every weight NaN.
/// A weight that is not finite raises [`FaultSite::Router`].
///
/// # Safety
///
/// All 32 lanes of the warp call it, converged; `⌈E / 32⌉ <= 32`; `score` and
/// `sel_v` are shared arrays of `E` values published by a barrier, `slot_p`
/// one of `U` that lane 0 alone uses; `ids` and `weights` hold `at + U`
/// values, of which the calling block is the only writer of `at ..`.
#[allow(
    clippy::too_many_arguments,
    reason = "the selecting block's shared arrays, its lane and scale, the fault and the outputs"
)]
#[inline(always)]
pub(crate) unsafe fn select_ord_n<
    const E: usize,
    const U: usize,
    const REFUSE_NAN: bool,
    const FLOOR: bool,
    const LARGER_ID: bool,
>(
    score: *const f32,
    sel_v: *const f32,
    slot_p: *mut f32,
    lane: usize,
    scale: f32,
    fault: FaultSink,
    ids: &mut DisjointSlice<u32>,
    weights: &mut DisjointSlice<f32>,
    at: usize,
) {
    const { assert!(E.div_ceil(32) <= 32) };
    let mut v = [0u32; 32];
    let mut finite = true;
    #[allow(
        clippy::needless_range_loop,
        reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
    )]
    for j in 0..32 {
        thread::__unroll_config::<0>();
        let e = lane + 32 * j;
        // At a multiple of 32 every `e` of a live `j` is below `E`: the guard
        // is a compile-time `true` and leaves no instruction.
        if j < const { E.div_ceil(32) } && (const { E.is_multiple_of(32) } || e < E) {
            // SAFETY: e < E (lane < 32 and j < E / 32 at a multiple of 32, the
            // guard otherwise), published by the caller's barrier.
            let x = unsafe { *sel_v.add(e) };
            finite &= x.is_finite();
            v[j] = order_key::<LARGER_ID>(x);
        }
    }
    // A non-finite lane is not a winner. Refuse it by NaN weights so the
    // finite rank order in `ids` is not a defined pick.
    let poisoned = const { REFUSE_NAN } && warp::any(!finite);
    let mut s = 0usize;
    while s < U {
        let (top, e) = best_entry::<32, LARGER_ID>(&mut v, const { E.div_ceil(32) });
        if lane == 0 {
            let e = if top != 0 { e } else { 0 };
            // SAFETY: e < E (a key that is not 0 is one of a lane's own
            // experts'); s < U; lane 0 alone writes and reads slot_p; at + s <
            // at + U is inside ids by this fn's contract.
            unsafe {
                *slot_p.add(s) = *score.add(e as usize);
                *ids.get_unchecked_mut(at + s) = e;
            }
        }
        s += 1;
    }
    if lane != 0 {
        return;
    }
    if poisoned {
        let mut s = 0usize;
        while s < U {
            fault.raise(FaultSite::Router);
            // SAFETY: at + s < at + U; lane 0 is the only writer.
            unsafe { *weights.get_unchecked_mut(at + s) = f32::NAN };
            s += 1;
        }
    } else {
        let mut sum = 0.0f64;
        let mut s = 0usize;
        while s < U {
            // SAFETY: s < U, this lane's own write.
            sum += f64::from(unsafe { *slot_p.add(s) });
            s += 1;
        }
        let sum = if const { FLOOR } {
            floor_divisor(sum as f32)
        } else {
            renorm_divisor(sum as f32)
        };
        let mut s = 0usize;
        while s < U {
            // SAFETY: s < U, this lane's own write.
            let wt = unsafe { *slot_p.add(s) } / sum * scale;
            if !wt.is_finite() {
                fault.raise(FaultSite::Router);
            }
            // SAFETY: at + s < at + U is inside weights by this fn's contract;
            // lane 0 is the only writer.
            unsafe { *weights.get_unchecked_mut(at + s) = wt };
            s += 1;
        }
    }
}

/// 1 where entry `a` comes before entry `b`, each a probability's bits and its place, else 0: the
/// greater probability, and of two equal ones the lower place. A place against itself is 0.
#[inline(always)]
fn comes_first(a: (u32, u32), b: (u32, u32)) -> u32 {
    u32::from(a.0 + u32::from(a.1 < b.1) > b.0)
}

/// The top `used` of a token's `32 · PER_LANE` probabilities `p` into `out`'s
/// slots `0 .. used`, ids and weights, a round a slot.
///
/// # Safety
///
/// All 32 lanes of the warp call it, converged, with the same `p` and `used`;
/// `p` points to `32 · PER_LANE` probabilities (finite, 0 to 1) in the block's
/// shared memory, published to the warp, that no other warp touches; `1 <=
/// used <= 32`; `out`'s slots below `used` are this warp's.
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
#[inline(always)]
unsafe fn round_picks<const PER_LANE: usize>(p: *mut f32, used: usize, out: &mut impl RouteOut) {
    let lane = warp::lane_id() as usize;
    // An entry's bits plus one, so a probability of 0 is a key too.
    let mut v = [0u32; PER_LANE];
    for j in 0..PER_LANE {
        thread::__unroll_config::<0>();
        // SAFETY: lane + 32 j < 32·PER_LANE, this lane's own entry.
        v[j] = unsafe { *p.add(lane + 32 * j) }.to_bits() + 1;
    }
    // The chosen probabilities' f64 sum in slot order (the same on every
    // lane), and this lane's own slot's probability.
    let mut chosen = 0.0f64;
    let mut mine = 0.0f32;
    let mut s = 0usize;
    while s < used {
        // At least 1: fewer than 32·PER_LANE entries are taken.
        let (top, id) = best_entry::<PER_LANE, false>(&mut v, PER_LANE);
        let pw = f32::from_bits(top - 1);
        chosen += f64::from(pw);
        if lane == s {
            mine = pw;
        }
        if lane == 0 {
            // SAFETY: s < used, and lane 0 is the slot's only writer.
            unsafe { out.id(s, id) };
        }
        s += 1;
    }
    let chosen = chosen as f32;
    if lane < used {
        // SAFETY: lane < used, and lane `lane` is the slot's only writer.
        unsafe { out.weight(lane, mine / chosen) };
    }
}

/// [`round_picks`]' slots from the entries at or above a bound, listed and
/// ranked once: whether it made the picks. False, on every lane, where more
/// than [`LISTED`] entries stand at or above the bound; `p` then holds the
/// probabilities again.
///
/// # Safety
/// [`round_picks`]'.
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
    // Every lane's words of the list stand before a lane reads one, or puts its own entries back over
    // them.
    warp::sync_mask(u32::MAX);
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
