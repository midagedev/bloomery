//! The prompt form's walk in 8-bit digits (`gdn_delta_digits`): what
//! `gdn_delta_prepared` computes ([`super::delta`], module doc), from the
//! same records, with the state's three products — `Sᵀk`, `Sᵀq` and the
//! update — on the tensor cores' int8 form, whose sums are exact.
//!
//! A product `A·B` takes each operand as an integer of three signed 8-bit
//! digits, `x·s = d₂·2¹⁶ + d₁·2⁸ + d₀` rounded to nearest ([`digits`]):
//! - a stored row (a key row, a query row) at the scale that takes its
//!   largest value to [`TOP`] ([`row_scale`]);
//! - a value column of the state, or of the update's solved rows, at the
//!   power of two that takes its largest value to `[TOP/2, TOP]`
//!   ([`column_scale`]).
//!
//! The eight digit products of weight `2⁸` and up ([`KEY_TERMS`],
//! [`TIME_TERMS`]) each sum in an i32 that cannot wrap: 128 products of two
//! digits are under `2²¹`, and [`digit_sum`]'s `2⁸·(three of them) + two` under
//! `2³¹`. The product of weight 1 is left out. The sum becomes an f32 in two
//! parts and joins `D·S` in one fused step, so a sum the one-token rule keeps
//! finite stays finite while the terms cancel against the state.
//!
//! The update's K is sixteen rows, half an MMA's depth: one MMA takes two
//! digit products of one weight, each in its own half.
//!
//! The solved rows `u` and the outputs `o` keep `gdn_delta_prepared`'s
//! products of BF16 parts ([`split_mma`]): their left operand grows a row at
//! a time, and a column's scale would make a row's bits depend on the chunk's
//! later rows, which a call that ends inside the chunk does not have. The
//! state is whole before a chunk reads it, and a chunk updates it only when
//! all its rows are there, so its scales are the same however a prompt is
//! cut (module doc of [`super::delta`], "Carry").
//!
//! The block holds two chunks' tiles: while it updates the state over one it
//! stages the next, so a chunk has one barrier.
//!
//! No silent failure: a row or column with a value that is not finite, or a
//! column with one past `1.98·2¹²⁷`, takes a scale back that is not finite, so
//! every product of it is not finite either and reaches the walk's test of
//! `o` and of the state.

use super::delta::{
    CHUNK_WORDS, CallRows, PLANES, PREPARED_COLUMNS, chunk_plane, chunk_qk_regs, frag_parts, ld1,
    split_mma,
};
use super::{BLOCK, CHUNK_ROWS as CHUNK, HEAD};
use crate::cores::global_addr;
use crate::fault::{FaultSink, FaultSite, quad_finite};
use cuda_device::float::{fma_rn_f32, rcp_approx_ftz_f32};
use cuda_device::prmt::prmt;
use cuda_device::wmma::mma_m16n8k32_s32_s8;
use cuda_device::{
    DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, ptx_asm, thread, warp,
};
use cuda_host::cuda_module;

/// Digits of an operand.
const DIGITS: usize = 3;

/// The magnitude a stored row's largest value takes: three signed digits
/// hold up to `127·(2¹⁶ + 2⁸ + 1) = 8,355,711`, and this leaves the scale's
/// rounding room.
const TOP: f32 = 8_323_072.0;

/// A scale's least magnitude, `2⁻¹⁰⁰`'s bits: a row or column under it takes
/// the scale of a largest value of `2⁻¹⁰⁰`, which is finite both ways.
const LEAST: u32 = 27 << 23;

/// Word stride of a [`HEAD`]-wide row's digit plane, four digits a word; the
/// four spare words keep a warp's fragment loads off one bank.
const ROW: usize = HEAD / 4 + 4;

/// Word offsets into a chunk's tiles. Digit plane `p` of query row `t` lies
/// at `ROW·(CHUNK·p + t)`, of a key row [`K_IMG`] on. Its word `8·s + 4·f + q`
/// holds keys `32·s + 16·f + 2·q + {0, 1, 8, 9}`: the keys one lane of thread
/// group `q` holds of an accumulator fragment, in an int8 fragment's order.
const K_IMG: usize = DIGITS * CHUNK * ROW;
/// The keys by time, digit plane `p` at `4·HEAD·p`: word `4·key + q` holds
/// rows `2·q + {0, 1, 8, 9}`.
const T_IMG: usize = 2 * K_IMG;
/// The inverse's BF16 pairs, part `p` at `256·p`, the causal product's 128 on.
const PAIRS: usize = T_IMG + DIGITS * HEAD * 4;
/// The query rows' and key rows' scales back, `2⁸` in both.
const Q_BACK: usize = PAIRS + PLANES * 256;
const K_BACK: usize = Q_BACK + CHUNK;
/// The record's decays, β and final factors, in its order.
const D: usize = K_BACK + CHUNK;
const B: usize = D + CHUNK;
const END: usize = B + CHUNK;
/// Words of a chunk's tiles.
const TILES: usize = END + CHUNK;

/// Shared words of `gdn_delta_digits`: two chunks' tiles.
const DIGIT_WORDS: usize = 2 * TILES;

const _: () = assert!(HEAD == 128 && CHUNK == 16 && BLOCK == 128 && DIGITS == 3 && PLANES == 3);
const _: () = assert!(4 * DIGIT_WORDS <= 48 * 1024);

/// The eight digit products of a 128-key sum, `(weight, A's digit, B's)`: a
/// term of weight `w` counts `2^(8·(w + 1))`. Two of one weight are never
/// next to each other, so no MMA waits for the one before it.
const KEY_TERMS: [(usize, usize, usize); 8] = [
    (3, 2, 2),
    (2, 2, 1),
    (1, 2, 0),
    (0, 1, 0),
    (2, 1, 2),
    (1, 1, 1),
    (0, 0, 1),
    (1, 0, 2),
];

/// Index of the zero word behind a tile's digit words.
const NONE: usize = DIGITS;

/// The same eight products of a sixteen-row sum as five MMAs, `(weight, A's
/// digit and B's in the first half, A's and B's in the second)`.
const TIME_TERMS: [(usize, usize, usize, usize, usize); 5] = [
    (1, 2, 0, 1, 1),
    (3, 2, 2, 2, NONE),
    (2, 2, 1, 1, 2),
    (0, 1, 0, 0, 1),
    (1, 0, 2, 0, NONE),
];

/// `x` to the nearest i32, ties to even; zero for a NaN.
#[inline(always)]
fn nearest(x: f32) -> i32 {
    let v: i32;
    // SAFETY: a conversion between registers.
    unsafe {
        ptx_asm!("cvt.rni.s32.f32 %0, %1;", out("=r") v, in("f") x);
    }
    v
}

/// `v`'s three signed digits as its low bytes, each in two's complement, for
/// `|v| <= 8,355,711`: byte `i` of `v + 0x808080` is digit `i` plus 128.
#[inline(always)]
fn split_digits(v: i32) -> u32 {
    (v as u32).wrapping_add(0x0080_8080) ^ 0x0080_8080
}

/// The digits of `x·s`.
#[inline(always)]
fn digits(x: f32, s: f32) -> u32 {
    split_digits(nearest(x * s))
}

/// Two values' digits by plane: digit 0 of both in the first word's low
/// half, digit 1 in its high half, digit 2 in the second word's low half.
#[inline(always)]
fn digit_pair(a: u32, b: u32) -> [u32; 2] {
    [prmt(a, b, 0x5140), prmt(a, b, 0x6262)]
}

/// Two pairs' words of four digits, one word a plane.
#[inline(always)]
fn digit_words(lo: [u32; 2], hi: [u32; 2]) -> [u32; DIGITS] {
    [
        prmt(lo[0], hi[0], 0x5410),
        prmt(lo[0], hi[0], 0x7632),
        prmt(lo[1], hi[1], 0x5410),
    ]
}

/// The bits of `|x|`: their order is the magnitudes', a NaN's past every
/// other.
#[inline(always)]
fn magnitude(x: f32) -> u32 {
    x.to_bits() & 0x7fff_ffff
}

/// The larger of two words.
#[inline(always)]
fn larger(a: u32, b: u32) -> u32 {
    if a > b { a } else { b }
}

/// A stored row's scale and its scale back times `2⁸`, from the bits of its
/// largest magnitude: that value takes [`TOP`]. The scale back of a row with
/// a value that is not finite is not finite.
#[inline(always)]
fn row_scale(top: u32) -> (f32, f32) {
    let back = f32::from_bits(larger(top, LEAST)) * (1.0 / TOP);
    (rcp_approx_ftz_f32(back), back * 256.0)
}

/// A column's scale, a power of two, and its scale back, from the bits of
/// its largest magnitude `m`: `m·s` lies in `[2²², 1.985·2²²)`, or in
/// `[1.984·2²¹, 2²²)` where `m`'s mantissa is past 1.984. The scale back is a
/// NaN when `m` is not finite, or past `1.984·2¹²⁷`.
#[inline(always)]
fn column_scale(top: u32) -> (f32, f32) {
    let e = (larger(top, LEAST) + 0x0002_0000) >> 23;
    let back = if e >= 255 {
        f32::NAN
    } else {
        f32::from_bits((e - 22) << 23)
    };
    (f32::from_bits((276 - e) << 23), back)
}

/// The larger magnitudes of a fragment's two rows, `top` so far.
#[inline(always)]
fn fold_tops(top: [u32; 2], v: [f32; 4]) -> [u32; 2] {
    [
        larger(top[0], larger(magnitude(v[0]), magnitude(v[1]))),
        larger(top[1], larger(magnitude(v[2]), magnitude(v[3]))),
    ]
}

/// Both rows' [`column_scale`]s, `(scales, scales back)`, from each lane's
/// own largest magnitudes: the four lanes of a thread group hold a row.
#[inline(always)]
fn group_scales(top: [u32; 2]) -> ([f32; 2], [f32; 2]) {
    let of_group = |m: u32| {
        let m = larger(m, warp::shuffle_xor(m, 1));
        larger(m, warp::shuffle_xor(m, 2))
    };
    let (s0, b0) = column_scale(of_group(top[0]));
    let (s1, b1) = column_scale(of_group(top[1]));
    ([s0, s1], [b0, b1])
}

/// The digit words of two adjacent accumulator tiles: of each of the
/// fragment's two rows, four columns' digits by plane, in the order an int8
/// A fragment takes half its columns.
#[inline(always)]
fn tile_digits(lo: [f32; 4], hi: [f32; 4], s: [f32; 2]) -> [[u32; DIGITS]; 2] {
    [
        digit_words(
            digit_pair(digits(lo[0], s[0]), digits(lo[1], s[0])),
            digit_pair(digits(hi[0], s[0]), digits(hi[1], s[0])),
        ),
        digit_words(
            digit_pair(digits(lo[2], s[1]), digits(lo[3], s[1])),
            digit_pair(digits(hi[2], s[1]), digits(hi[3], s[1])),
        ),
    ]
}

/// Cell `i` of a tile's four weights' sums, times `2⁻⁸`.
#[inline(always)]
fn digit_sum(c: [[i32; 4]; 4], i: usize) -> f32 {
    let hi = (c[3][i] << 8).wrapping_add(c[2][i]);
    let lo = (c[1][i] << 8).wrapping_add(c[0][i]);
    fma_rn_f32(hi as f32, 65536.0, lo as f32)
}

/// Stage four rows' worth of a chunk, piece `part` of [`chunk_qk_regs`]': the
/// query piece `q` and the key piece `k` of row `tid / 32 + 4·part` as digits
/// into `tiles`, the key piece by time too, and both rows' scales back.
///
/// # Safety
///
/// `tiles` addresses [`TILES`] words of the block's shared memory that no
/// thread reads until the next barrier; every lane of the warp executes the
/// call; the block is 128 threads and `part < 4`.
#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
unsafe fn stage_rows(tiles: *mut u32, part: usize, q: [f32; 4], k: [f32; 4]) {
    let tid = thread::threadIdx_x() as usize;
    let (w, l) = (tid / 32, tid % 32);
    let t = w + 4 * part;
    let top = |v: [f32; 4]| {
        let m = fold_tops([0, 0], v);
        row_scale(warp::redux_sync_max_u32(u32::MAX, larger(m[0], m[1])))
    };
    let (qs, qb) = top(q);
    let (ks, kb) = top(k);
    if l == 0 {
        // SAFETY: row t < CHUNK of the query rows' scales; this thread alone writes it.
        unsafe { *tiles.add(Q_BACK + t) = qb.to_bits() };
        // SAFETY: row t < CHUNK of the key rows' scales; this thread alone writes it.
        unsafe { *tiles.add(K_BACK + t) = kb.to_bits() };
    }
    let halves = tiles.cast::<u16>();
    let bytes = tiles.cast::<u8>();
    // This lane's keys 4·l .. 4·l + 4 are the low (keys + 0, 1) or high
    // (+ 8, 9) half of words `word` and `word + 1`.
    let (word, half) = (4 * (l / 4) + 2 * (l % 2), l / 2 % 2);
    for pair in 0usize..2 {
        thread::__unroll_config::<0>();
        let (k0, k1) = (digits(k[2 * pair], ks), digits(k[2 * pair + 1], ks));
        let rows = [
            digit_pair(digits(q[2 * pair], qs), digits(q[2 * pair + 1], qs)),
            digit_pair(k0, k1),
        ];
        for r in 0usize..2 {
            thread::__unroll_config::<0>();
            let planes = [rows[r][0], rows[r][0] >> 16, rows[r][1]];
            for p in 0usize..DIGITS {
                thread::__unroll_config::<0>();
                let at = r * K_IMG + ROW * (CHUNK * p + t) + word + pair;
                // SAFETY: word at < T_IMG of the tiles; this thread alone writes this half.
                unsafe { *halves.add(2 * at + half) = planes[p] as u16 };
            }
        }
        let by_time = [k0, k1];
        for i in 0usize..2 {
            thread::__unroll_config::<0>();
            let key = 4 * l + 2 * pair + i;
            for p in 0usize..DIGITS {
                thread::__unroll_config::<0>();
                let at = T_IMG + 4 * (HEAD * p + key) + t % 8 / 2;
                // SAFETY: word at < PAIRS of the tiles, byte t % 2 + 2·(t / 8) < 4 of it: row
                // t's alone, written by this thread alone.
                unsafe { *bytes.add(4 * at + t % 2 + 2 * (t / 8)) = (by_time[i] >> (8 * p)) as u8 };
            }
        }
    }
}

/// One thread's global reads of chunk `chunk`'s `count` rows (value head `h`
/// of `nv`, key head `kh`, the warp's columns from `col0`): the query and key
/// pieces ([`chunk_qk_regs`]), the warp's own values in an accumulator
/// fragment's layout (rows past `count` zero), and the record's words as
/// `gdn_delta_prepared` reads them.
///
/// # Safety
///
/// Rows `start .. start + count` of `rows` lie inside its buffers, 16-byte
/// aligned, the chunk's record lies inside `work`, and no thread writes
/// either while the kernel runs; the block is 128 threads.
#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
unsafe fn chunk_reads(
    rows: CallRows,
    work: u64,
    (chunk, count): (usize, usize),
    (h, kh, col0, nv): (usize, usize, usize, usize),
) -> ([[f32; 4]; 8], [[f32; 4]; 2], [f32; 5]) {
    let tid = thread::threadIdx_x() as usize;
    let (g, q) = (tid % 32 / 4, tid % 4);
    let start = chunk * CHUNK;
    // SAFETY: the caller's rows.
    let qk = unsafe { chunk_qk_regs(rows, (start, count), kh) };
    let mut v = [[0.0f32; 4]; 2];
    for tt in 0usize..2 {
        thread::__unroll_config::<0>();
        for i in 0usize..4 {
            thread::__unroll_config::<0>();
            let (col, t) = (g + i / 2 * 8, 8 * tt + 2 * q + i % 2);
            if t < count {
                // SAFETY: one of the warp's columns of row start + t.
                v[tt][i] = unsafe { ld1(rows.value(start + t, h * HEAD + col0 + col)) };
            }
        }
    }
    let rec = work + 4 * ((chunk * nv + h) * CHUNK_WORDS) as u64;
    let at = 8 * tid as u64;
    // SAFETY: cells 2·tid and the next of the record's inverse.
    let (i0, i1) = unsafe { (ld1(rec + at), ld1(rec + at + 4)) };
    // SAFETY: cells 2·tid and the next of the record's causal product.
    let (p0, p1) = unsafe { (ld1(rec + 1024 + at), ld1(rec + 1028 + at)) };
    let meta = if tid < 3 * CHUNK {
        // SAFETY: word 512 + tid < CHUNK_WORDS of the record.
        unsafe { ld1(rec + 2048 + 4 * tid as u64) }
    } else {
        0.0
    };
    (qk, v, [i0, i1, p0, p1, meta])
}

/// Stage [`chunk_reads`]' record words into `tiles`: the inverse's and the
/// causal product's pair words in BF16 parts, the decays, β and final
/// factors as they are.
///
/// # Safety
///
/// As [`stage_rows`].
#[inline(always)]
unsafe fn stage_record(tiles: *mut u32, words: [f32; 5]) {
    let tid = thread::threadIdx_x() as usize;
    for p in 0usize..PLANES {
        thread::__unroll_config::<0>();
        // SAFETY: 256·p + tid < 256·PLANES: pair word tid of part p's inverse, this thread's.
        unsafe { *tiles.add(PAIRS + 256 * p + tid) = chunk_plane(words[0], words[1], p) };
        // SAFETY: 256·p + 128 + tid < 256·PLANES: pair word tid of part p's causal product,
        // this thread's.
        unsafe { *tiles.add(PAIRS + 256 * p + 128 + tid) = chunk_plane(words[2], words[3], p) };
    }
    if tid < 3 * CHUNK {
        // SAFETY: D + tid < TILES for tid < 48; this thread alone writes the word.
        unsafe { *tiles.add(D + tid) = words[4].to_bits() };
    }
}

/// `gdn_delta_digits`' scalars, and its buffers as global addresses.
#[derive(Clone, Copy)]
struct DigitWalk {
    rows: CallRows,
    work: u64,
    /// Value heads, rows carried and the call's own, and whether its last
    /// chunk stays out of the state.
    nv: usize,
    all: usize,
    keep: bool,
    /// The block's value head, its key head, and the block's first column.
    h: usize,
    kh: usize,
    col0: usize,
}

/// The walk of a block over a call's chunks: `gdn_delta_prepared`'s, its
/// products as the module doc says. `state` is the block's value head in the
/// lane it runs on, `o` the call's outputs.
///
/// # Safety
///
/// The block is 128 threads and every one executes the call. `shared`
/// addresses [`DIGIT_WORDS`] words of its shared memory. `w`'s rows and
/// records lie inside their buffers, the rows 16-byte aligned, and no thread
/// writes them while the kernel runs. `state` addresses `HEAD·HEAD` f32 and
/// `o` the call's `(all − lead)·nv·HEAD`, and no other block touches the
/// block's columns of either.
#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
unsafe fn digits_body(
    shared: *mut u32,
    w: DigitWalk,
    fault: FaultSink,
    o: *mut f32,
    state: *mut f32,
) {
    let tid = thread::threadIdx_x() as usize;
    let (g, q) = (tid % 32 / 4, tid % 4);
    let col0 = w.col0 + tid / 32 * 16;
    let lead = w.rows.lead;
    // The warp's sixteen columns' state, transposed, as `gdn_delta_prepared`
    // holds it: tile `kt` the accumulator fragment of columns `col0 ..` by
    // keys `8·kt ..`.
    let mut st = [[0.0f32; 4]; 16];
    for kt in 0usize..16 {
        thread::__unroll_config::<0>();
        for i in 0usize..4 {
            thread::__unroll_config::<0>();
            let (col, key) = (col0 + g + i / 2 * 8, kt * 8 + 2 * q + i % 2);
            // SAFETY: the grid gives each (key, column) one thread, which
            // reads it here and writes it after the walk.
            st[kt][i] = unsafe { *state.add(col * HEAD + key) };
        }
    }
    let mut top = [0u32; 2];
    for kt in 0usize..16 {
        thread::__unroll_config::<0>();
        top = fold_tops(top, st[kt]);
    }
    let at = (w.h, w.kh, col0, w.nv);
    // SAFETY: the first chunk's rows and records, by the contract.
    let mut next = unsafe { chunk_reads(w.rows, w.work, (0, w.all.min(CHUNK)), at) };
    for part in 0usize..4 {
        thread::__unroll_config::<0>();
        // SAFETY: the first chunk's tiles; no thread reads them before the walk's first barrier.
        unsafe { stage_rows(shared, part, next.0[part], next.0[4 + part]) };
    }
    // SAFETY: as above.
    unsafe { stage_record(shared, next.2) };
    let mut v = next.1;
    let mut raised = false;
    for chunk in 0..w.all.div_ceil(CHUNK) {
        let start = chunk * CHUNK;
        let count = (w.all - start).min(CHUNK);
        let tiles = shared.wrapping_add(chunk % 2 * TILES);
        let staged = shared.wrapping_add((chunk + 1) % 2 * TILES);
        let more = start + CHUNK < w.all;
        // Past this barrier the chunk's tiles are whole, and no warp reads
        // the ones staged below: the chunk before this one was their last.
        thread::sync_threads();
        let scalar = |at: usize| {
            // SAFETY: a word of the chunk's tiles, whole past the barrier.
            f32::from_bits(unsafe { *tiles.add(at) })
        };
        // Sᵀk, then Sᵀq, tile `tt` of each rows `8·tt ..`: four sums a weight.
        let (s_up, s_back) = group_scales(top);
        let mut sums = [[[0i32; 4]; 4]; 4];
        for step in 0usize..4 {
            thread::__unroll_config::<0>();
            let lo = tile_digits(st[4 * step], st[4 * step + 1], s_up);
            let hi = tile_digits(st[4 * step + 2], st[4 * step + 3], s_up);
            let mut rows = [[[0u32; 2]; DIGITS]; 4];
            for n in 0usize..4 {
                thread::__unroll_config::<0>();
                let image = if n < 2 { K_IMG } else { 0 };
                for p in 0usize..DIGITS {
                    thread::__unroll_config::<0>();
                    let row = image + ROW * (CHUNK * p + n % 2 * 8 + g) + 8 * step + q;
                    // SAFETY: word 8·step + q of plane p of row 8·(n % 2) + g of the chunk's
                    // whole tiles.
                    rows[n][p][0] = unsafe { *tiles.add(row) };
                    // SAFETY: the word 4 on, in the same row of the plane.
                    rows[n][p][1] = unsafe { *tiles.add(row + 4) };
                }
            }
            for term in 0usize..KEY_TERMS.len() {
                thread::__unroll_config::<0>();
                let (weight, pa, pb) = KEY_TERMS[term];
                for n in 0usize..4 {
                    thread::__unroll_config::<0>();
                    let a = [lo[0][pa], lo[1][pa], hi[0][pa], hi[1][pa]];
                    // SAFETY: every lane runs this step with its documented fragments.
                    sums[n][weight] =
                        unsafe { mma_m16n8k32_s32_s8(sums[n][weight], a, rows[n][pb]) };
                }
            }
        }
        let mut kp = [[0.0f32; 4]; 2];
        let mut qp = [[0.0f32; 4]; 2];
        for tt in 0usize..2 {
            thread::__unroll_config::<0>();
            for i in 0usize..4 {
                thread::__unroll_config::<0>();
                let t = 8 * tt + 2 * q + i % 2;
                kp[tt][i] = digit_sum(sums[tt], i) * (s_back[i / 2] * scalar(K_BACK + t));
                qp[tt][i] = digit_sum(sums[2 + tt], i) * (s_back[i / 2] * scalar(Q_BACK + t));
            }
        }
        if more {
            let n = (w.all - start - CHUNK).min(CHUNK);
            // SAFETY: the next chunk's rows and records, by the contract.
            next = unsafe { chunk_reads(w.rows, w.work, (chunk + 1, n), at) };
        }
        // rᵀ: βₜ·(vₜ − Dₜ·Sᵀkₜ), cell (column, time) of the fragments.
        let mut rt = [[0.0f32; 4]; 2];
        for tt in 0usize..2 {
            thread::__unroll_config::<0>();
            for i in 0usize..4 {
                thread::__unroll_config::<0>();
                let t = 8 * tt + 2 * q + i % 2;
                rt[tt][i] = scalar(B + t) * (v[tt][i] - scalar(D + t) * kp[tt][i]);
            }
        }
        // Row 8·tt + g of each part's pairs at `at` (the inverse at 0, the
        // causal product at 128).
        let pairs = |at: usize, tt: usize| {
            let row = tiles
                .cast_const()
                .wrapping_add(PAIRS + at + (8 * tt + g) * 8 + q);
            [row, row.wrapping_add(256), row.wrapping_add(512)]
        };
        // uᵀ = rᵀ·(I + A)⁻ᵀ, then oᵀ = Dₜ·Sᵀqₜ + uᵀ·Pᵀ, P the causal product.
        let r_split = frag_parts(rt[0], rt[1]);
        let mut ut = [[0.0f32; 4]; 2];
        for tt in 0usize..2 {
            thread::__unroll_config::<0>();
            // SAFETY: row 8·tt + g of the chunk's whole inverse.
            ut[tt] = unsafe { split_mma(r_split, pairs(0, tt), [0.0; 4]) };
        }
        let u_split = frag_parts(ut[0], ut[1]);
        for tt in 0usize..2 {
            thread::__unroll_config::<0>();
            let mut acc = [0.0f32; 4];
            for i in 0usize..4 {
                thread::__unroll_config::<0>();
                acc[i] = scalar(D + 8 * tt + 2 * q + i % 2) * qp[tt][i];
            }
            // SAFETY: row 8·tt + g of the chunk's whole causal product.
            let y = unsafe { split_mma(u_split, pairs(128, tt), acc) };
            for i in 0usize..4 {
                thread::__unroll_config::<0>();
                let (col, t) = (col0 + g + i / 2 * 8, 8 * tt + 2 * q + i % 2);
                // A carried row's output is the carrying call's.
                if t < count && start + t >= lead {
                    if !y[i].is_finite() && !raised {
                        fault.raise(FaultSite::LinearDelta);
                        raised = true;
                    }
                    let row = start + t - lead;
                    // SAFETY: a row of the call, a column of head h: inside o, one lane a cell.
                    unsafe { *o.add((row * w.nv + w.h) * HEAD + col) = y[i] };
                }
            }
        }
        // A chunk the call leaves incomplete, or keeps, stays out of the
        // state (`gdn_delta_prepared`); it is the call's last.
        if count < CHUNK || w.keep && start + CHUNK == w.all {
            continue;
        }
        // The state after the chunk: D·Sᵀ + (u ⊙ D/Dₜ)ᵀ·K, the key rows'
        // scales back taken into the left operand.
        let mut et = [[0.0f32; 4]; 2];
        for tt in 0usize..2 {
            thread::__unroll_config::<0>();
            for i in 0usize..4 {
                thread::__unroll_config::<0>();
                let t = 8 * tt + 2 * q + i % 2;
                et[tt][i] = ut[tt][i] * (scalar(END + t) * scalar(K_BACK + t));
            }
        }
        let (e_up, e_back) = group_scales(fold_tops(fold_tops([0, 0], et[0]), et[1]));
        let e = tile_digits(et[0], et[1], e_up);
        let d = scalar(D + CHUNK - 1);
        top = [0, 0];
        for group in 0usize..4 {
            thread::__unroll_config::<0>();
            let mut keys = [[0u32; DIGITS + 1]; 4];
            for n in 0usize..4 {
                thread::__unroll_config::<0>();
                for p in 0usize..DIGITS {
                    thread::__unroll_config::<0>();
                    let key = 8 * (4 * group + n) + g;
                    // SAFETY: word q of key `key`'s plane p of the chunk's whole keys by time.
                    keys[n][p] = unsafe { *tiles.add(T_IMG + 4 * (HEAD * p + key) + q) };
                }
            }
            let mut sums = [[[0i32; 4]; 4]; 4];
            for term in 0usize..TIME_TERMS.len() {
                thread::__unroll_config::<0>();
                let (weight, a0, b0, a1, b1) = TIME_TERMS[term];
                for n in 0usize..4 {
                    thread::__unroll_config::<0>();
                    let a = [e[0][a0], e[1][a0], e[0][a1], e[1][a1]];
                    let b = [keys[n][b0], keys[n][b1]];
                    // SAFETY: every lane runs this step with its documented fragments.
                    sums[n][weight] = unsafe { mma_m16n8k32_s32_s8(sums[n][weight], a, b) };
                }
            }
            // A quarter of the next chunk's tiles, under the group's MMAs.
            if more {
                // SAFETY: the tiles no warp reads before the next barrier.
                unsafe { stage_rows(staged, group, next.0[group], next.0[4 + group]) };
            }
            for n in 0usize..4 {
                thread::__unroll_config::<0>();
                let kt = 4 * group + n;
                for i in 0usize..4 {
                    thread::__unroll_config::<0>();
                    st[kt][i] = fma_rn_f32(digit_sum(sums[n], i), e_back[i / 2], st[kt][i] * d);
                }
                top = fold_tops(top, st[kt]);
                if !quad_finite(st[kt]) && !raised {
                    fault.raise(FaultSite::LinearDelta);
                    raised = true;
                }
            }
        }
        if more {
            // SAFETY: as above.
            unsafe { stage_record(staged, next.2) };
            v = next.1;
        }
    }
    for kt in 0usize..16 {
        thread::__unroll_config::<0>();
        for i in 0usize..4 {
            thread::__unroll_config::<0>();
            let (col, key) = (col0 + g + i / 2 * 8, kt * 8 + 2 * q + i % 2);
            // SAFETY: the cell this thread read before the walk.
            unsafe { *state.add(col * HEAD + key) = st[kt][i] };
        }
    }
}

#[cuda_module]
pub(super) mod digit_kernels {
    use super::*;

    /// `gdn_delta_prepared` in 8-bit digits (module doc): the same launch,
    /// block for block, its lane, stamp, carry and `keep` rules too.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(128, 2)]
    #[launch_contract(
        domain = 1,
        block = (128, 1, 1),
        requires = (
            qkv.len() >= m * (2 * n_k + n_v) * 128,
            carry.len() >= 4 + 16 * ((n_k + n_v) * 128 + 2 * n_v),
            work.len() >= chunks * n_v * 560 + 1,
            chunks * 16 >= m + 16,
            lane.len() >= lane_at + 1,
            lanes >= 1,
            pos.len() >= 1,
            o.len() >= m * n_v * 128,
            state.len() >= lanes * n_v * 16384,
            stamp.len() >= lanes
        )
    )]
    pub fn gdn_delta_digits(
        qkv: &[f32],
        carry: &[f32],
        work: &[u32],
        lane: &[u32],
        lane_at: u32,
        lanes: u32,
        n_k: u32,
        n_v: u32,
        grouped: u32,
        m: u32,
        chunks: u32,
        keep: u32,
        pos: &[u32],
        fault: FaultSink,
        mut o: DisjointSlice<f32>,
        mut state: DisjointSlice<f32>,
        mut stamp: DisjointSlice<u32>,
    ) {
        static mut TWO_CHUNKS: SharedArray<u32, DIGIT_WORDS> = SharedArray::UNINIT;
        let block = thread::blockIdx_x() as usize;
        let h = block / (HEAD / PREPARED_COLUMNS);
        let (nk, nv, m) = (n_k as usize, n_v as usize, m as usize);
        // SAFETY: the lead word, inside work by the contract.
        let lead = unsafe { *work.get_unchecked(chunks as usize * nv * CHUNK_WORDS) } as usize;
        let word = lane[lane_at as usize];
        let slot = (word % lanes) as usize;
        if block == 0 && thread::threadIdx_x() == 0 {
            if word >= lanes {
                fault.raise(FaultSite::DeltaLane);
            }
            let stamp = stamp.as_mut_ptr();
            // SAFETY: slot < lanes, inside the stamps; block 0's thread 0 is
            // their only reader and writer in the launch.
            let at = unsafe { *stamp.add(slot) };
            if at != pos[0] {
                fault.raise(FaultSite::DeltaStamp);
            }
            // SAFETY: slot < lanes bounds this stamp; block 0's thread 0 alone writes it after
            // reading its old value.
            unsafe { *stamp.add(slot) = pos[0].wrapping_add(m as u32) };
        }
        let walk = DigitWalk {
            rows: CallRows {
                qkv: global_addr(qkv.as_ptr()),
                old: global_addr(carry.as_ptr()),
                lead,
                ch: (2 * nk + nv) * HEAD,
                kv: (nk + nv) * HEAD,
                nk,
            },
            work: global_addr(work.as_ptr()),
            nv,
            all: lead + m,
            keep: keep != 0,
            h,
            kh: if grouped != 0 { h / (nv / nk) } else { h % nk },
            col0: block % (HEAD / PREPARED_COLUMNS) * PREPARED_COLUMNS,
        };
        // SAFETY: TWO_CHUNKS is this block's own shared allocation; the launch
        // contract holds the lengths, slot < lanes and h < n_v the state's head, the
        // grid two blocks a value head of 64 columns each, and the launcher refuses
        // rows that are not 16-byte aligned.
        unsafe {
            digits_body(
                SharedArray::as_raw_mut_ptr(&raw mut TWO_CHUNKS),
                walk,
                fault,
                o.as_mut_ptr(),
                state.as_mut_ptr().add((slot * nv + h) * HEAD * HEAD),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{DIGITS, KEY_TERMS, LEAST, NONE, TIME_TERMS, column_scale, split_digits};

    /// Digit `i` of a split value.
    fn digit(w: u32, i: usize) -> i32 {
        i32::from((w >> (8 * i)) as u8 as i8)
    }

    /// Three digits hold every value a scale lets through, and the first
    /// value past them does not fit.
    #[test]
    fn three_digits_hold_every_scaled_value() {
        for v in (-8_355_711..=8_355_711)
            .step_by(997)
            .chain([8_355_711, 0, -1, 127, 128])
        {
            let w = split_digits(v);
            let back = (digit(w, 2) << 16) + (digit(w, 1) << 8) + digit(w, 0);
            assert_eq!(back, v);
            assert_eq!(w >> 24, 0, "{v}: a fourth digit");
        }
        let w = split_digits(8_355_712);
        assert_ne!(
            (digit(w, 2) << 16) + (digit(w, 1) << 8) + digit(w, 0),
            8_355_712
        );
    }

    /// A column's largest value keeps 22 bits or more and never passes the
    /// three digits; its scale back is exact, and a NaN where no scale is.
    #[test]
    fn a_column_scale_keeps_the_largest_value_inside_the_digits() {
        for e in (28u32..254).step_by(5) {
            for frac in [0u32, 1, 0x40_0000, 0x7d_ffff, 0x7e_0000, 0x7f_ffff] {
                let top = e << 23 | frac;
                let (s, back) = column_scale(top);
                let v = f32::from_bits(top) * s;
                assert!(v.abs() <= 8_355_711.0, "{top:#x}: {v}");
                assert!(v.abs() >= 0.99 * 4_194_304.0, "{top:#x}: {v}");
                assert_eq!(s * back, 1.0);
            }
        }
        assert_eq!(column_scale(0), column_scale(LEAST));
        for top in [0x7f80_0000, 0x7fc0_0000, 0x7f7f_ffff] {
            assert!(column_scale(top).1.is_nan(), "{top:#x}");
        }
    }

    /// Both lists take the same eight digit products, each once and at its
    /// own weight.
    #[test]
    fn both_term_lists_take_the_eight_products_once() {
        let want: Vec<(usize, usize, usize)> = (0..DIGITS)
            .flat_map(|a| (0..DIGITS).map(move |b| (a, b)))
            .filter(|&(a, b)| a + b > 0)
            .map(|(a, b)| (a + b - 1, a, b))
            .collect();
        let mut keys = KEY_TERMS.to_vec();
        keys.sort_unstable();
        let mut time: Vec<_> = TIME_TERMS
            .iter()
            .flat_map(|&(w, a0, b0, a1, b1)| [(w, a0, b0), (w, a1, b1)])
            .filter(|&(_, _, b)| b != NONE)
            .collect();
        time.sort_unstable();
        let mut want = want;
        want.sort_unstable();
        assert_eq!(keys, want);
        assert_eq!(time, want);
    }
}
