//! The listed prefill walk over heads of 256 values in a block small enough
//! that an SM holds two: `flash_gqa_prefill`'s `prefill_256_sel` over an f16
//! cache, its bits, with the block's work cut so that nothing is computed
//! twice and no copy is waited for alone.
//!
//! A block is one (row, key head) of four warps. What a warp owns of a tile
//! of [`KEY_TILE`] listed keys:
//! - the scores of its sixteen keys, one k16 step of the value product, over
//!   both dim halves (`S_lo + S_hi`, each half's k16 chain ascending from
//!   zero);
//! - the weights of those keys, once the four warps' maxima have met;
//! - `P̂·V` over its 64 dims and all of the tile's keys.
//!
//! So each key row and each value slice is read by the warp that copied it:
//! a warp's copies need its own order alone, and the block meets twice a
//! tile, for the maxima and for the weights. Every warp adds the weights'
//! sums for itself, in the whole walk's order.
//!
//! Staging: a tile is eight parts a warp, four of keys (its two n8 key tiles,
//! each in two dim halves) and four of values (sixteen keys of its dims), a
//! part [`PART_BYTES`] bytes. Part `i` of the keys and part `i` of the values
//! take the same place in turn: a place is filled again as soon as its warp
//! has read it, so while one part is read the three after it are on their
//! way, across tiles too. A part's lines lie in the whole walk's permuted
//! layout (`flash_gqa_prefill::staged`).
//!
//! Strata's prompt attention (v0.2.47, `qsa_prompt_attn.cu`, MIT) is the
//! precedent for a block a (row, key head) of four warps, each with its own
//! stage, and several blocks an SM; its warps split the dims for both
//! products and its cache is int8, this walk's split and bits are
//! `prefill_256_sel`'s.

use crate::fault::{FaultSink, FaultSite};
use crate::flash::{dev_exp, f32x2_to_f16x2_bits};
use crate::flash_gqa::{PACK_8, PACK_12, SEL_NAN4};
use crate::flash_gqa_prefill::{
    HEAD_256, KEY_TILE, NormedRows, QueryRows, SigmoidGate, exp_weight, fmax, prefill_pack_store,
    staged,
};
use cuda_device::async_copy::{cp_async_cg_16, cp_async_commit_group, cp_async_wait_group};
use cuda_device::convert::{cvt_f16x2_f32, cvt_f32x2_f16x2};
use cuda_device::float::{add_rn_f32, mul_rn_f32};
use cuda_device::vector::{F32x4, U32x4};
use cuda_device::{DisjointSlice, DynamicSharedArray, shared, thread, warp, wmma};

/// Warps of a block: one a k16 step of a tile, and one a quarter of the dims.
const WARPS: usize = KEY_TILE / 16;
/// Threads of a block.
pub(crate) const THREADS_RING: u32 = 128;
const THREADS: usize = THREADS_RING as usize;
const _: () = assert!(THREADS == WARPS * 32 && KEY_TILE == 64 && HEAD_256 == 256);
/// Rows of a query fragment.
const ROWS: usize = 16;
/// u32 words of a cache row, of a 128-byte line, and of half a row.
const ROW_WORDS: usize = HEAD_256 / 2;
const LINE: usize = 32;
const HALF_WORDS: usize = ROW_WORDS / 2;
/// Parts of a tile's keys a warp reads, and of its values: as many as the
/// places they take in turn.
const PARTS: usize = 4;
/// Bytes of a part: eight keys of half a row, or sixteen keys of a quarter.
const PART_BYTES: usize = 8 * HALF_WORDS * 4;
const _: () = assert!(PART_BYTES == 2048 && PART_BYTES == 16 * LINE * 4);
/// u32 words of a place: every warp's part.
const PLACE_WORDS: usize = WARPS * PART_BYTES / 4;
/// The groups of copies younger than the part a warp waits for: every other
/// place's.
const YOUNGER: u32 = PARTS as u32 - 1;
/// u32 words of a row's weights: four k16 steps of a lane's two, for the four
/// lanes of a fragment row.
const WEIGHT_WORDS: usize = KEY_TILE / 2;
/// Bytes of a block's dynamic shared memory: the places, the weights of the
/// query heads and the warps' maxima of them, in that order.
const DYN_BYTES: usize = PARTS * PLACE_WORDS * 4 + PACK_12 * WEIGHT_WORDS * 4 + PACK_12 * WARPS * 4;
pub(crate) const DYN_BYTES_RING: u32 = DYN_BYTES as u32;
// `#[launch_contract(dynamic_shared = ...)]` takes a literal.
const _: () = assert!(DYN_BYTES_RING as usize == DYN_BYTES && DYN_BYTES == 34_496);
/// Blocks an SM holds at once: with the KiB the card keeps a block, two fit
/// the 100 KiB of shared memory an SM of every card this crate builds for has.
pub(crate) const BLOCKS_A_SM: usize = 2;
const _: () = assert!(BLOCKS_A_SM * (DYN_BYTES + 1024) <= 100 * 1024);
// The staged query fragment takes one place.
const _: () = assert!(ROWS * ROW_WORDS == PLACE_WORDS);
const _: () = assert!(PACK_8 <= PACK_12 && PACK_12 <= ROWS && PACK_12 <= THREADS);

/// Chunk `c` (sixteen bytes) of line `q` of staged key `key` lies in a part of
/// `lines` lines a key at this word: `staged`'s permutation in the line.
#[inline(always)]
const fn part_word(key: usize, lines: usize, q: usize, c: usize) -> usize {
    staged(key, LINE * q + 4 * c, LINE * lines)
}

/// What the copies' and the loads' constant offsets rest on: a key four on
/// permutes by another constant, a key eight on by the same one, a line on by
/// the same one, and a 32-byte sector stays one.
const fn part_holds(lines: usize, keys: usize) -> bool {
    let mut key = 0;
    while key < keys {
        let mut q = 0;
        while q < lines {
            let mut c = 0;
            while c < 8 {
                let at = part_word(key, lines, q, c);
                if at != part_word(key % 8, lines, 0, c) + (key / 8 * 8 * lines + q) * LINE
                    || at / 8 != part_word(key, lines, q, c ^ 1) / 8
                    || at >= PART_BYTES / 4
                {
                    return false;
                }
                c += 1;
            }
            q += 1;
        }
        key += 1;
    }
    true
}
const _: () = assert!(part_holds(2, 8) && part_holds(1, 16));

/// The walk of the module doc over the f16 planes `kc` and `vc`: block `b` is
/// row `t = b % m` and key head `b / m`, its `PACK` query heads read from the
/// `[q | gate]` rows through `rows` and each output value stored under its
/// gate, `prefill_256_sel`'s contract at `NormedRows` and `SigmoidGate` and its
/// bits. A count of zero or past `width` raises [`FaultSite::KeyCount`], reads
/// no key and writes NaN; a list entry at or past `ctx` raises
/// [`FaultSite::PoolSelect`] and stages NaN, so its row is NaN. Keys at or past
/// the count are staged as zeros and masked.
///
/// SAFETY: the gated entries' launch contract (`n_sel` and `rows.pos` hold `m`
/// values, `list` `m · width` entries, `rows.qg` `m · n_kv · PACK` rows of 512
/// values, `y` as many of 256, the gain 256, the table `ctx` rows of 64, the
/// planes `n_kv · ctx` rows of 256 values, 16-byte aligned), a block of
/// [`THREADS_RING`] threads and [`DYN_BYTES_RING`] bytes of dynamic shared
/// memory starting at the block's shared base.
#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
pub(crate) unsafe fn prefill_256_ring<const PACK: usize>(
    (rows, gate): (NormedRows<'_>, SigmoidGate<'_>),
    (kc, vc): (&[u16], &[u16]),
    (list, n_sel): (&[u32], &[u32]),
    scale: f32,
    (n_kv, ctx, width, m): (u32, u32, u32, u32),
    fault: FaultSink,
    mut y: DisjointSlice<f32>,
) {
    const { assert!(PACK == PACK_8 || PACK == PACK_12) };
    let b = thread::blockIdx_x() as usize;
    let (m, nkv) = (m as usize, n_kv as usize);
    if b >= m * nkv {
        return; // block-uniform
    }
    let (t, kh) = (b % m, b / m);
    let n_head = nkv * PACK;
    let row0 = t * n_head + kh * PACK;
    let tid = thread::threadIdx_x() as usize;
    let lane = warp::lane_id() as usize;
    let wid = tid / 32;
    let g = lane / 4;
    let t4 = lane % 4;

    // The places at byte 0, the weights and the maxima after them: every
    // write is ordered before its reads by the block's barrier, or by the
    // warp's where one warp alone writes and reads.
    let (stage, wt, mx) = (
        DynamicSharedArray::<u32, 16>::get(),
        DynamicSharedArray::<u32, 16>::offset(PARTS * PLACE_WORDS * 4),
        DynamicSharedArray::<f32, 16>::offset(PARTS * PLACE_WORDS * 4 + PACK_12 * WEIGHT_WORDS * 4),
    );

    // SAFETY: t < m <= n_sel.len() (launch contract).
    let count = unsafe { *n_sel.get_unchecked(t) };
    let refused = count == 0 || count > width;
    let cnt = if refused { 0 } else { count };
    if tid == 0 && refused {
        fault.raise(FaultSite::KeyCount);
    }
    let bad = [refused; 2];
    let tiles = cnt.div_ceil(KEY_TILE as u32);

    // ---- the copies. A lane copies chunk `c` of the keys `a, a + 4, ..` of a
    // part: one instruction of the warp is four whole lines, each 32-byte
    // sector of the cache in one of the part.
    let (a, c) = (lane / 8, lane % 8);
    let plane = kh * ctx as usize * ROW_WORDS + 4 * c;
    let k_src = kc.as_ptr().cast::<u32>().wrapping_add(plane);
    let v_src = vc.as_ptr().cast::<u32>().wrapping_add(plane + LINE * wid);
    // The warp's part of place 0, in words, and the lane's first two chunks of a
    // key part and of a value part in it.
    let share = wid * (PART_BYTES / 4);
    let k_dst = [
        share + part_word(a, 2, 0, c),
        share + part_word(a + 4, 2, 0, c),
    ];
    let v_dst = [
        share + part_word(a, 1, 0, c),
        share + part_word(a + 4, 1, 0, c),
    ];
    let list_row = list.as_ptr().wrapping_add(t * width as usize);
    // The cache row of listed key `$j`, a key past the count the last one's.
    macro_rules! listed {
        ($j:expr) => {{
            let j: u32 = $j;
            // SAFETY: only where the count is at least 1: the entry is below
            // it, so below width, and t < m: inside list (launch contract).
            unsafe { *list_row.add(j.min(cnt - 1) as usize) }
        }};
    }
    // The first listed key a lane copies of part `$i` of tile `$kb`'s keys, and
    // of its values; the next ones are four on.
    macro_rules! key_of {
        (K, $kb:expr, $i:expr) => {
            KEY_TILE as u32 * $kb + (16 * wid + 8 * ($i / 2) + a) as u32
        };
        (V, $kb:expr, $i:expr) => {
            KEY_TILE as u32 * $kb + (16 * $i + a) as u32
        };
    }
    // The sixteen bytes at `$d` of listed key `$j`, cache row `$r`: a copy from
    // `$s`, NaN for a row past the cache, zeros for a key past the count.
    macro_rules! copy_bounded {
        ($d:expr, $s:expr, $j:expr, $r:expr) => {{
            let (d, j, r): (*mut u32, u32, u32) = ($d, $j, $r);
            if j < cnt && r < ctx {
                // SAFETY: row r < ctx of key head kh lies inside the plane
                // (launch contract), rows are 512 bytes and the plane is
                // 16-byte aligned (host-checked); `d` is this lane's own
                // chunk of its warp's part.
                unsafe { cp_async_cg_16(d, $s) };
            } else {
                if j < cnt {
                    fault.raise(FaultSite::PoolSelect);
                }
                let fill = if j < cnt { SEL_NAN4 as u32 } else { 0 };
                // SAFETY: `d` is 16 bytes of the warp's part, 16-byte aligned,
                // this lane's chunk alone, read after the warp's next meeting.
                unsafe { *d.cast::<U32x4>() = U32x4::splat(fill) };
            }
        }};
    }
    // Part `$i` of tile `$kb` into place `$i`, from the cache rows `$r` of the
    // lane's keys; one group a part.
    macro_rules! fill {
        (K, $i:expr, $kb:expr, $r:expr) => {{
            let (i, kb, r): (usize, u32, [u32; 2]) = ($i, $kb, $r);
            let clean = KEY_TILE as u32 * (kb + 1) <= cnt && !warp::any(r[0] >= ctx || r[1] >= ctx);
            for e in 0..2 {
                thread::__unroll_config::<0>();
                let src = k_src.wrapping_add(r[e] as usize * ROW_WORDS + HALF_WORDS * (i % 2));
                let dst = stage.wrapping_add(k_dst[e] + PLACE_WORDS * i);
                for q in 0..2 {
                    thread::__unroll_config::<0>();
                    let (d, s) = (dst.wrapping_add(LINE * q), src.wrapping_add(LINE * q));
                    if clean {
                        // SAFETY: as `copy_bounded!`, every key of the tile
                        // below the count and its row below ctx.
                        unsafe { cp_async_cg_16(d, s) };
                    } else {
                        copy_bounded!(d, s, key_of!(K, kb, i) + 4 * e as u32, r[e]);
                    }
                }
            }
            // SAFETY: closes this lane's copies above as one group.
            unsafe { cp_async_commit_group() };
        }};
        (V, $i:expr, $kb:expr, $r:expr) => {{
            let (i, kb, r): (usize, u32, [u32; 4]) = ($i, $kb, $r);
            let clean = KEY_TILE as u32 * (kb + 1) <= cnt
                && !warp::any(r[0] >= ctx || r[1] >= ctx || r[2] >= ctx || r[3] >= ctx);
            for e in 0..4 {
                thread::__unroll_config::<0>();
                let s = v_src.wrapping_add(r[e] as usize * ROW_WORDS);
                let d = stage.wrapping_add(v_dst[e % 2] + PLACE_WORDS * i + 8 * LINE * (e / 2));
                if clean {
                    // SAFETY: as `copy_bounded!`, every key of the tile below
                    // the count and its row below ctx.
                    unsafe { cp_async_cg_16(d, s) };
                } else {
                    copy_bounded!(d, s, key_of!(V, kb, i) + 4 * e as u32, r[e]);
                }
            }
            // SAFETY: closes this lane's copies above as one group.
            unsafe { cp_async_commit_group() };
        }};
    }
    macro_rules! key_rows {
        ($i:expr, $kb:expr) => {{
            let j = key_of!(K, $kb, $i);
            [listed!(j), listed!(j + 4)]
        }};
    }
    // The part the warp reads next has landed for each of its lanes.
    macro_rules! landed {
        () => {{
            // SAFETY: waits for this lane's groups but the newest ones, the
            // parts behind this one; the warp's meeting then orders every
            // lane's copies and stores before its reads.
            unsafe { cp_async_wait_group(YOUNGER) };
            warp::sync_mask(u32::MAX);
        }};
    }

    // ---- the first tile's keys, but for the place the query rows take.
    if tiles > 0 {
        for i in 0..PARTS - 1 {
            thread::__unroll_config::<0>();
            fill!(K, i, 0, key_rows!(i, 0));
        }
    }
    // The query heads' scales and positions, a warp a head, then their values
    // normalized, turned and rounded to f16 pairs: thread `tid` stages word
    // `tid` of every row, the rows past the pack zero.
    let (ws, wp) = (wt.cast::<f32>(), wt.wrapping_add(PACK_12));
    for i in 0..PACK.div_ceil(WARPS) {
        thread::__unroll_config::<0>();
        let j = wid + WARPS * i;
        if j < PACK {
            // SAFETY: t < m and row0 + j < m·n_head; the whole warp takes this
            // branch (j is the warp's).
            let (s, p) = unsafe { rows.head(t, row0 + j) };
            if lane == 0 {
                // SAFETY: j and PACK_12 + j are below the weights' words; one
                // lane per head writes its two.
                unsafe {
                    *ws.add(j) = s;
                    *wp.add(j) = p;
                }
            }
        }
    }
    thread::sync_threads();
    let held = stage.wrapping_add(PLACE_WORDS * (PARTS - 1));
    let mut qv = [[0.0f32; 2]; ROWS];
    for e in 0..PACK {
        thread::__unroll_config::<0>();
        // SAFETY: e < PACK, written before the barrier above; t < m, row0 + e
        // < m·n_head and 2·tid + 1 < HEAD_256.
        unsafe {
            let (s, p) = (*ws.add(e), *wp.add(e));
            qv[e] = [
                rows.value(row0 + e, 2 * tid, s, p),
                rows.value(row0 + e, 2 * tid + 1, s, p),
            ];
        }
    }
    for e in 0..ROWS {
        thread::__unroll_config::<0>();
        // SAFETY: row e < ROWS and word tid < ROW_WORDS: inside the last place;
        // one owner per word.
        unsafe {
            *held.add(staged(e, tid, ROW_WORDS)) = f32x2_to_f16x2_bits(qv[e][0], qv[e][1]);
        }
    }
    thread::sync_threads();
    // The sixteen rows as A fragments, one a k16 step of the head.
    let mut qa = [[0u32; 4]; 2 * HALF_WORDS / 8];
    for kk in 0..2 * HALF_WORDS / 8 {
        thread::__unroll_config::<0>();
        // SAFETY: row lane % 16 and words 8·kk + 4·(lane/16) .. + 4 are one
        // whole chunk of the place, published by the barrier above; every lane
        // issues the load.
        qa[kk] = unsafe {
            let p = held.add(staged(lane % 16, 8 * kk + 4 * (lane / 16), ROW_WORDS));
            wmma::ldmatrix_x4_shared_u32(shared::cvta_generic_to_shared_u32(
                p.cast_const().cast::<u8>(),
            ))
        };
    }
    // Every warp has its fragments before the last place is filled.
    thread::sync_threads();
    if tiles > 0 {
        fill!(K, PARTS - 1, 0, key_rows!(PARTS - 1, 0));
    }

    // ---- this lane's `ldmatrix` addresses in place 0: of a key part, chunks
    // `4·s + lane/8` of key `lane % 8`; of a value part, chunk `2·nd + lane/16`
    // of key `lane % 16`.
    macro_rules! at_of {
        ($w:expr) => {{
            let p = stage.wrapping_add(share + $w);
            // SAFETY: a chunk of the warp's part of place 0 (`part_holds`); only
            // the address is formed here.
            unsafe { shared::cvta_generic_to_shared_u32(p.cast_const().cast::<u8>()) }
        }};
    }
    let k_at = [
        at_of!(part_word(lane % 8, 2, 0, lane / 8)),
        at_of!(part_word(lane % 8, 2, 0, 4 + lane / 8)),
    ];
    let mut v_at = [0u32; 4];
    for nd in 0..4 {
        thread::__unroll_config::<0>();
        v_at[nd] = at_of!(part_word(lane % 16, 1, 0, 2 * nd + lane / 16));
    }
    let place = |i: usize| (4 * PLACE_WORDS * i) as u32;

    // This lane's words of the weights and its slots of the maxima, of fragment
    // rows `g` and `g + 8`; a row past the pack has none.
    let real = [g < PACK, g + 8 < PACK];
    let mut mrow = [f32::NEG_INFINITY; 2];
    let mut l = [0.0f32; 2];
    let mut o = [[0.0f32; 4]; 8];
    let mut kb = 0u32;
    while kb < tiles {
        let full = KEY_TILE as u32 * (kb + 1) <= cnt;
        let more = kb + 1 < tiles;

        // ---- the scores of the warp's sixteen keys, a half of the dims a part;
        // each place then takes the tile's values.
        let mut half = [[[0.0f32; 4]; 2]; 2];
        for i in 0..PARTS {
            thread::__unroll_config::<0>();
            let j = key_of!(V, kb, i);
            let r = [listed!(j), listed!(j + 4), listed!(j + 8), listed!(j + 12)];
            landed!();
            let (nt, dh) = (i / 2, i % 2);
            for cg in 0..4 {
                thread::__unroll_config::<0>();
                let at = k_at[cg % 2] + place(i) + (4 * LINE * (cg / 2)) as u32;
                let kk = 8 * dh + 2 * cg;
                // SAFETY: the chunk is whole inside the warp's part, landed;
                // every lane issues the load, then both `mma.sync` with its own
                // fragments.
                unsafe {
                    let bf = wmma::ldmatrix_x4_shared_u32(at);
                    let s = wmma::mma_m16n8k16_f32_f16(half[nt][dh], qa[kk], [bf[0], bf[1]]);
                    half[nt][dh] = wmma::mma_m16n8k16_f32_f16(s, qa[kk + 1], [bf[2], bf[3]]);
                }
            }
            // Every lane has read the part: its place is free.
            warp::sync_mask(u32::MAX);
            fill!(V, i, kb, r);
        }

        // ---- the scaled scores and the warp's maxima of its two rows a lane.
        let key0 = KEY_TILE as u32 * kb + (16 * wid + 2 * t4) as u32;
        let mut sc = [[f32::NEG_INFINITY; 4]; 2];
        let mut top = [f32::NEG_INFINITY; 2];
        for nt in 0..2 {
            thread::__unroll_config::<0>();
            for j in 0usize..4 {
                thread::__unroll_config::<0>();
                if full || cnt > key0 + (8 * nt + j % 2) as u32 {
                    sc[nt][j] = mul_rn_f32(add_rn_f32(half[nt][0][j], half[nt][1][j]), scale);
                }
                top[j / 2] = fmax(top[j / 2], sc[nt][j]);
            }
        }
        for h in 0usize..2 {
            thread::__unroll_config::<0>();
            let x = fmax(top[h], warp::shuffle_xor_f32(top[h], 1));
            let x = fmax(x, warp::shuffle_xor_f32(x, 2));
            if t4 == 0 && real[h] {
                // SAFETY: row g + 8·h < PACK and wid < WARPS: this warp's slot
                // of the row, one lane's.
                unsafe { *mx.add((g + 8 * h) * WARPS + wid) = x };
            }
        }
        thread::sync_threads();

        // ---- the row's running maximum, the rescale, the warp's weights.
        let mut f = [1.0f32; 2];
        for h in 0usize..2 {
            thread::__unroll_config::<0>();
            if real[h] {
                let row = g + 8 * h;
                // SAFETY: the row's four slots, 16-byte aligned, written before
                // the barrier above.
                let x = unsafe { *mx.add(row * WARPS).cast::<F32x4>() }.0;
                let x = fmax(fmax(x[0], x[1]), fmax(x[2], x[3]));
                let m_new = fmax(mrow[h], x);
                if m_new > mrow[h] {
                    f[h] = if mrow[h] > f32::NEG_INFINITY {
                        dev_exp(mrow[h] - m_new)
                    } else {
                        0.0
                    };
                    mrow[h] = m_new;
                }
                l[h] = mul_rn_f32(l[h], f[h]);
                for nt in 0..2 {
                    thread::__unroll_config::<0>();
                    let mut p = [0.0f32; 2];
                    for e in 0..2 {
                        thread::__unroll_config::<0>();
                        if full || cnt > key0 + (8 * nt + e) as u32 {
                            p[e] = exp_weight(sc[nt][2 * h + e] - mrow[h]);
                        }
                    }
                    // SAFETY: word 2·wid + nt of this lane's eight of the row:
                    // below PACK_12·WEIGHT_WORDS, one lane's.
                    unsafe {
                        *wt.add(row * WEIGHT_WORDS + 8 * t4 + 2 * wid + nt) =
                            cvt_f16x2_f32(p[0], p[1]);
                    }
                }
            }
        }
        thread::sync_threads();

        // ---- the tile's weights as A fragments and their sums, in every warp.
        let mut pa = [[0u32; 4]; PARTS];
        for h in 0usize..2 {
            thread::__unroll_config::<0>();
            if real[h] {
                for v in 0..2 {
                    thread::__unroll_config::<0>();
                    // SAFETY: this lane's eight words of the row, 16-byte
                    // aligned, written before the barrier above.
                    let w = unsafe {
                        *wt.add((g + 8 * h) * WEIGHT_WORDS + 8 * t4 + 4 * v)
                            .cast::<U32x4>()
                    }
                    .0;
                    (pa[2 * v][h], pa[2 * v][2 + h]) = (w[0], w[1]);
                    (pa[2 * v + 1][h], pa[2 * v + 1][2 + h]) = (w[2], w[3]);
                }
            }
        }
        for kk in 0..PARTS {
            thread::__unroll_config::<0>();
            for e in 0usize..4 {
                thread::__unroll_config::<0>();
                let (r0, r1) = cvt_f32x2_f16x2(pa[kk][e]);
                l[e % 2] = add_rn_f32(add_rn_f32(l[e % 2], r0), r1);
            }
        }
        if warp::any(f[0] != 1.0 || f[1] != 1.0) {
            for nd in 0..8 {
                thread::__unroll_config::<0>();
                for j in 0usize..4 {
                    thread::__unroll_config::<0>();
                    o[nd][j] = mul_rn_f32(o[nd][j], f[j / 2]);
                }
            }
        }

        // ---- O += P̂·V over the warp's dims, a k16 step a part; each place then
        // takes the next tile's keys.
        for i in 0..PARTS {
            thread::__unroll_config::<0>();
            let r = key_rows!(i, kb + 1);
            landed!();
            for nd in 0..4 {
                thread::__unroll_config::<0>();
                // SAFETY: the chunk is whole inside the warp's part, landed;
                // every lane issues the load, then both `mma.sync` with its own
                // fragments.
                unsafe {
                    let bf = wmma::ldmatrix_x4_trans_shared_u32(v_at[nd] + place(i));
                    o[2 * nd] = wmma::mma_m16n8k16_f32_f16(o[2 * nd], pa[i], [bf[0], bf[1]]);
                    o[2 * nd + 1] =
                        wmma::mma_m16n8k16_f32_f16(o[2 * nd + 1], pa[i], [bf[2], bf[3]]);
                }
            }
            // Every lane has read the part: its place is free.
            warp::sync_mask(u32::MAX);
            if more {
                fill!(K, i, kb + 1, r);
            } else {
                // SAFETY: an empty group, so the waits count parts past the
                // last tile's keys too.
                unsafe { cp_async_commit_group() };
            }
        }
        kb += 1;
    }

    {
        const STORE_PACK: usize = 1;
        let store_rows = row0 + PACK;
        let store_heads = STORE_PACK;
        let store_head0 = 0;
        // Each flattened query head is one output row.
        prefill_pack_store! {
            acc: (o, l, bad, 8),
            rows: (row0, store_rows, STORE_PACK, g, t4),
            cols: (64 * wid, HEAD_256),
            out: (y, store_heads, store_head0),
            gate: gate,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The copies of a part cover its bytes once, each from the chunk the
    /// loads read there, as the walk's constant offsets spell them: a key part's
    /// two keys a lane of two lines, a value part's four of one.
    #[test]
    fn a_parts_copies_cover_what_its_loads_read() {
        for (lines, keys) in [(2, 8), (1, 16)] {
            let mut held = [None; PART_BYTES / 16];
            for lane in 0..32 {
                let (a, c) = (lane / 8, lane % 8);
                for e in 0..keys / 4 {
                    for q in 0..lines {
                        let base = part_word(a + 4 * (e % 2), lines, 0, c);
                        let at = base + 8 * LINE * lines * (e / 2) + LINE * q;
                        assert_eq!(at, part_word(a + 4 * e, lines, q, c));
                        assert_eq!(held[at / 4].replace((a + 4 * e, 8 * q + c)), None);
                    }
                }
            }
            for lane in 0..32 {
                let (row, first) = if lines == 2 {
                    (lane % 8, lane / 8)
                } else {
                    (lane % 16, lane / 16)
                };
                let step = if lines == 2 { 4 } else { 2 };
                for s in 0..8 * lines / step {
                    let chunk = step * s + first;
                    let at = part_word(row, lines, 0, chunk % 8) + LINE * (chunk / 8);
                    assert_eq!(held[at / 4], Some((row, chunk)), "lane {lane} load {s}");
                }
            }
        }
    }
}
