//! The prompt form's walk (`gdn_delta_staged`; [`super::delta`], module
//! doc), its staging beside it: the chunks' rows and records in, the outputs
//! and the state out, with the state's three products — `Sᵀk`, `Sᵀq` and
//! the update — on the tensor cores' int8 form.
//!
//! Two roles. A block is eight warps over 64 value columns. Warps 0–3 walk:
//! each holds sixteen columns of the state in registers and takes the chunks
//! in order. Warps 4–7 stage: while the walkers are in chunk `c` they read
//! chunk `c + 1`'s rows and records and lay out its tiles in the other of the
//! block's two tile sets. A walker's only global reads are its own values,
//! issued half a chunk ahead.
//!
//! One block barrier a chunk, at its top, orders the two. Chunk `c`'s tiles
//! are in set `c mod 2`: the stagers wrote them before barrier `c` (chunk 0's
//! before the loop), the walkers read them between barriers `c` and `c + 1`,
//! and the stagers write that set again, with chunk `c + 2`'s, only after
//! barrier `c + 1`. So no word of a set is read and written between two
//! barriers. In the last chunk the stagers write nothing. The state is never
//! shared: a walker reads its cells before the walk and writes them after it.
//!
//! A product `A·B` takes each operand as an integer of three 8-bit digits,
//! `x·s = d₂·2¹⁶ + d₁·2⁸ + d₀`, at the scale that takes the largest value of
//! its vector to [`TOP`] ([`scales`]): a stored row (a key row, a query row),
//! a column of the state, a column of the update's solved rows. All are
//! rounded to nearest, the state's to an even integer: its digits come from
//! one fused add and a shift ([`state_digits`]), and an f32 add holds 23 bits.
//!
//! The projections take the six digit products of weight `2¹⁶` and up
//! ([`KEY_TERMS`]), the update the eight of `2⁸` and up ([`TIME_TERMS`]). Each
//! sum is scaled to fit one i32 ([`projected`], [`updated`]), rounded to
//! nearest there, and becomes an f32 in one rounding; the update's joins
//! `D·S` in one fused step, so products that cancel against it do not
//! overflow on the way.
//!
//! Error. What the integers lose is the operands' rounding and the digit
//! products left out, both as large for a column's or a row's small values
//! as for its largest. A projection of a column `s` by a row `x`
//! is off by `3.2·10⁻⁷·max|s|·max|x|` rms [derived: the two products of
//! weight `2⁸` left out, over 128 keys], and a row of the update puts
//! `3.5·10⁻⁸·|u|·max|k|` rms into every cell [derived: the key's rounding].
//! So the error relative to `o` follows the largest value of the column, not
//! the column's own size: a key channel that stands far above the others, and
//! that the query does not hold, costs the others' digits. `gate_linear`'s
//! `prompt` clause holds even and uneven channels against an f64 scan, the
//! uneven ones within a band it derives from the scan's own largest values.
//!
//! An error with one sign in every chunk adds up over a prompt's chunks where
//! a random one grows with their root, and the state remembers hundreds of
//! them. So no step here may lean: a sum cut to its word toward `−∞` is half
//! a unit low in each cell of each chunk, which over 256 chunks can cost `o`
//! more than the digits do (an emulation of this body, on rows fitted to a
//! model's last delta layer).
//!
//! The update's K is sixteen rows, half an MMA's depth: one MMA takes two
//! digit products of one weight, each in its own half.
//!
//! The solved rows `u` and the outputs `o` are products of BF16 parts
//! ([`parts_mma`]): their left operand grows a row at a time, and a column's
//! scale would make a row's bits depend on the chunk's later rows, which a
//! call that ends inside the chunk does not have. Those rows are zeros in
//! every tile, and their outputs are not stored. The state is whole before a
//! chunk reads it, and a chunk updates it only when all its rows are there,
//! so its scales are the same however a prompt is cut (module doc of
//! [`super::delta`], "Carry").
//!
//! No silent failure: a row or column with a value that is not finite takes a
//! scale back that is not finite, so every product of it is not finite
//! either. A walker folds every output and
//! every column's largest value into one word that turns to a NaN and stays
//! one, and raises [`FaultSite::LinearDelta`] on it after the walk.

use super::delta::{CHUNK_WORDS, CallRows, PLANES, SPLIT_TERMS, chunk_plane, frag_parts, ld1};
use super::{CHUNK_ROWS as CHUNK, HEAD};
use crate::cores::global_addr;
use crate::fault::{FaultSink, FaultSite};
use cuda_device::float::{fma_rn_f32, rcp_approx_ftz_f32};
use cuda_device::prmt::prmt;
use cuda_device::wmma::{mma_m16n8k16_f32_bf16, mma_m16n8k32_s32_s8};
use cuda_device::{
    DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, ptx_asm, thread, warp,
};
use cuda_host::cuda_module;

/// Threads of a `gdn_delta_staged` block: four walking warps, four staging.
pub(super) const STAGED_BLOCK: u32 = 256;
/// Value columns of a block: four walking warps of two eight-column tiles.
pub(super) const WALK_COLUMNS: usize = 64;
/// Threads of one role.
const ROLE: usize = STAGED_BLOCK as usize / 2;

/// Digits of an operand.
const DIGITS: usize = 3;

/// The magnitude the largest value of a row or column takes: three signed
/// digits reach `±8,355,711` both ways, and this leaves the scale's and the
/// product's rounding room. A state value's integer is twice one of at most
/// half of this.
const TOP: f32 = 8_323_072.0;

/// A scale's least magnitude, `2⁻¹⁰⁰`'s bits: a row or column under it takes
/// the scale of a largest value of `2⁻¹⁰⁰`, which is finite both ways.
const LEAST: u32 = 27 << 23;

/// Word offsets into a chunk's tiles. Digit plane `p` of query row `t` lies at
/// [`row_word`]`(p, t, s)` for keys `32·s ..`, a key row's [`K_IMG`] on: word
/// `2·q + f` from there holds keys `32·s + 16·f + 2·q + {0, 1, 8, 9}`, the keys
/// lane `q` of a thread group holds of an accumulator fragment, in an int8
/// fragment's order.
const K_IMG: usize = DIGITS * CHUNK * HEAD / 4;
/// The keys by time: word `key` of row `4·p + q` ([`T_ROW`] words) holds digit
/// `p` of `key` in rows `2·q + {0, 1, 8, 9}`.
const T_IMG: usize = 2 * K_IMG;
/// Words of a by-time row; the eight past the keys put a warp's 32 reads on
/// 32 banks.
const T_ROW: usize = HEAD + 8;
/// The records' BF16 pairs, part `p` at `256·p`, the inverse's 128 then the
/// causal product's: pair `q + 4·f` of a row at its word `2·q + f`.
const PAIRS: usize = T_IMG + 4 * DIGITS * T_ROW;
/// Sixteen f32 a chunk: a key row's and a query row's scale back times its
/// decay `Dₜ` and `2²²` ([`projected`]), and a key row's times the final factor
/// `D/Dₜ` and `2¹⁹` ([`updated`]).
const DK: usize = PAIRS + PLANES * 256;
const DQ: usize = DK + CHUNK;
const EK: usize = DQ + CHUNK;
/// β and the decays `Dₜ`.
const B: usize = EK + CHUNK;
const D: usize = B + CHUNK;
/// Words of a chunk's tiles.
const TILES: usize = D + CHUNK;

/// Shared pairs of words of `gdn_delta_staged`: two chunks' tiles.
const TWO_SETS: usize = TILES;

const _: () = assert!(HEAD == 128 && CHUNK == 16 && ROLE == 128 && DIGITS == 3 && PLANES == 3);
const _: () = assert!(TILES.is_multiple_of(2) && 8 * TWO_SETS <= 48 * 1024);

/// The six digit products of a projection's 128-key sum, `(accumulator, the
/// state's digit, the row's)`: accumulator `a` counts `2^(8·(a + 2))`. Two of
/// one accumulator are never next to each other, so no MMA waits for the one
/// before it.
const KEY_TERMS: [(usize, usize, usize); 6] = [
    (0, 2, 0),
    (1, 2, 1),
    (0, 1, 1),
    (2, 2, 2),
    (0, 0, 2),
    (1, 1, 2),
];

/// Index of the zero word behind a tile's digit words.
const NONE: usize = DIGITS;

/// The eight products of weight `2⁸` and up of a sixteen-row sum as five
/// MMAs, `(accumulator, A's digit and B's in the first half, A's and B's in
/// the second)`: accumulator `a` counts `2^(8·(a + 1))`.
const TIME_TERMS: [(usize, usize, usize, usize, usize); 5] = [
    (1, 2, 0, 1, 1),
    (3, 2, 2, 2, NONE),
    (2, 2, 1, 1, 2),
    (0, 1, 0, 0, 1),
    (1, 0, 2, 0, NONE),
];

/// Word of digit plane `p` of a stored row `t` where its keys `32·s ..` start:
/// eight rows' words lie on all 32 banks.
#[inline(always)]
const fn row_word(p: usize, t: usize, s: usize) -> usize {
    HEAD / 4 * (CHUNK * p + t) + 8 * ((s + t) % 4)
}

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
const fn split_digits(v: i32) -> u32 {
    (v as u32).wrapping_add(0x0080_8080) ^ 0x0080_8080
}

/// Four values' digits, a word a plane, the values in byte order.
#[inline(always)]
fn by_plane(v: [u32; 4]) -> [u32; DIGITS] {
    let lo = prmt(v[0], v[1], 0x5140);
    let hi = prmt(v[2], v[3], 0x5140);
    [
        prmt(lo, hi, 0x5410),
        prmt(lo, hi, 0x7632),
        prmt(prmt(v[0], v[1], 0x6262), prmt(v[2], v[3], 0x6262), 0x5410),
    ]
}

/// What [`state_digits`] adds: `1.5·2²³`, which leaves the integer nearest a
/// value up to `2²²` either way in the sum's low 23 bits.
const DIGIT_BIAS: f32 = 12_582_912.0;

/// Twice the integer `v` as digit bytes, from the bits of `v + `[`DIGIT_BIAS`]:
/// the low two plus 128, the top one as it is, for `v` up to 4,177,855 either
/// way. One shift-and-add: what it adds is `0x8080` for the two bytes and
/// `−2²³`, twice the bias's half, in the 24 bits read.
#[inline(always)]
const fn doubled(biased: u32) -> u32 {
    (biased << 1).wrapping_add(0x0080_8080)
}

/// Four values of a column as signed digit words of the even integers nearest
/// `2·x·s`, for `|x·s| <= 4,177,855`.
#[inline(always)]
fn state_digits(x: [f32; 4], s: f32) -> [u32; DIGITS] {
    let [d0, d1, d2] = by_plane([
        doubled(fma_rn_f32(x[0], s, DIGIT_BIAS).to_bits()),
        doubled(fma_rn_f32(x[1], s, DIGIT_BIAS).to_bits()),
        doubled(fma_rn_f32(x[2], s, DIGIT_BIAS).to_bits()),
        doubled(fma_rn_f32(x[3], s, DIGIT_BIAS).to_bits()),
    ]);
    [d0 ^ 0x8080_8080, d1 ^ 0x8080_8080, d2]
}

/// A chunk's four rows of digit words (one plane, a key a byte) as four keys'
/// words, a row a byte.
#[inline(always)]
fn transposed(w: [u32; 4]) -> [u32; 4] {
    let (a, b) = (prmt(w[0], w[1], 0x5140), prmt(w[2], w[3], 0x5140));
    let (c, d) = (prmt(w[0], w[1], 0x7362), prmt(w[2], w[3], 0x7362));
    [
        prmt(a, b, 0x5410),
        prmt(a, b, 0x7632),
        prmt(c, d, 0x5410),
        prmt(c, d, 0x7632),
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

/// The larger of `top` and `|x|`, a NaN if either is.
#[inline(always)]
fn farther(top: f32, x: f32) -> f32 {
    let v: f32;
    // SAFETY: a comparison between registers.
    unsafe {
        ptx_asm!(
            "{ .reg .f32 m; abs.f32 m, %2; max.NaN.f32 %0, %1, m; }",
            out("=f") v,
            in("f") top,
            in("f") x,
        );
    }
    v
}

/// The larger magnitudes of a fragment's two rows, `top` so far.
#[inline(always)]
fn fold_tops(top: [f32; 2], v: [f32; 4]) -> [f32; 2] {
    [
        farther(farther(top[0], v[0]), v[1]),
        farther(farther(top[1], v[2]), v[3]),
    ]
}

/// The scale back of a row or column, from the bits of its largest magnitude:
/// what one unit of its integers is worth. Not finite when that value is not.
#[inline(always)]
fn scale_back(top: u32) -> f32 {
    f32::from_bits(larger(top, LEAST)) * (1.0 / TOP)
}

/// A row's or column's scale, which takes its largest magnitude to [`TOP`],
/// and its scale back, from that magnitude's bits.
#[inline(always)]
fn scales(top: u32) -> (f32, f32) {
    let back = scale_back(top);
    (rcp_approx_ftz_f32(back), back)
}

/// Both rows' [`scales`], `(scales, scales back)`, from each lane's own
/// largest magnitudes: the four lanes of a thread group hold a row.
#[inline(always)]
fn group_scales(top: [f32; 2]) -> ([f32; 2], [f32; 2]) {
    let of_group = |m: f32| {
        let m = larger(m.to_bits(), warp::shuffle_xor(m.to_bits(), 1));
        larger(m, warp::shuffle_xor(m, 2))
    };
    let (s0, b0) = scales(of_group(top[0]));
    let (s1, b1) = scales(of_group(top[1]));
    ([s0, s1], [b0, b1])
}

/// A projection's sum times `2⁻²²` to the nearest integer, from its three
/// accumulators: 128 products of two integers up to [`TOP`] are under `2³¹`
/// of it.
#[inline(always)]
const fn projected(c: [i32; 3]) -> i32 {
    (c[2] << 10)
        .wrapping_add(c[1] << 2)
        .wrapping_add((c[0] + 32) >> 6)
}

/// An update's sum times `2⁻¹⁹` to the nearest integer, from its four
/// accumulators: sixteen products of two integers up to [`TOP`] are under
/// `2³¹` of it. Two cuts in a row are one, so the half is added once, between
/// them, where it costs no instruction.
#[inline(always)]
const fn updated(c: [i32; 4]) -> i32 {
    (c[3] << 13)
        .wrapping_add(c[2] << 5)
        .wrapping_add((c[1] + (c[0] >> 8) + 4) >> 3)
}

/// Two f32 at global address `g` in one load, through the read-only path.
///
/// # Safety
///
/// `g` is 8-byte aligned and addresses two f32 of global memory no thread
/// writes while the kernel runs.
#[inline(always)]
unsafe fn ld2(g: u64) -> [f32; 2] {
    let (a, b): (f32, f32);
    // SAFETY: the caller's contract.
    unsafe {
        ptx_asm!(
            "ld.global.nc.v2.f32 {%0, %1}, [%2];",
            out("=f") a,
            out("=f") b,
            in("l") g,
        );
    }
    [a, b]
}

/// The two words at an even offset `at` of `tiles`, in one load.
///
/// # Safety
///
/// `at + 1 <` [`TILES`], `tiles` is a chunk's tiles, 8-byte aligned, and no
/// thread writes the words before the next barrier.
#[inline(always)]
unsafe fn word_pair(tiles: *const u32, at: usize) -> [u32; 2] {
    // SAFETY: the caller's words.
    let v = unsafe { *tiles.add(at).cast::<u64>() };
    [v as u32, (v >> 32) as u32]
}

/// A staging thread's rows of a chunk: the four whose bytes make one word of
/// the keys by time.
#[inline(always)]
const fn staged_row(w: usize, j: usize) -> usize {
    2 * w + j % 2 + j / 2 * 8
}

/// `gdn_delta_staged`'s scalars, and its buffers as global addresses.
#[derive(Clone, Copy)]
struct StagedWalk {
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

/// Lay out chunk `chunk`'s tiles at `tiles`: thread `tid` of the staging
/// role's 128. Warp `w` takes rows [`staged_row`]`(w, ..)`, and its lane four
/// keys of each, a tile's word; a row past the call's, and a carried row's
/// query, count as zero.
///
/// # Safety
///
/// `tiles` is a tile set of the block's shared memory, 8-byte aligned, that
/// no thread reads and no other role writes until the next barrier; every
/// lane of the warp executes the call; `chunk` is one of the walk's.
#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
unsafe fn stage(tiles: *mut u32, walk: StagedWalk, chunk: usize, tid: usize) {
    let (w, l) = (tid / 32, tid % 32);
    let (s, f, q) = (l / 8, l / 4 % 2, l % 4);
    let key = 32 * s + 16 * f + 2 * q;
    let StagedWalk { rows, all, .. } = walk;
    let start = chunk * CHUNK;
    // Every global read first: the rows' pieces (a query row, a key row), then the record's words.
    let mut piece = [[[0.0f32; 4]; 4]; 2];
    for j in 0usize..4 {
        thread::__unroll_config::<0>();
        let r = start + staged_row(w, j);
        if r < all {
            // SAFETY: keys `key`, key + 1 of a whole key head of row r, at an even offset.
            let lo = unsafe { ld2(rows.key(r, walk.kh) + 4 * key as u64) };
            // SAFETY: the keys eight on, in the same sixteen.
            let hi = unsafe { ld2(rows.key(r, walk.kh) + 4 * (key + 8) as u64) };
            piece[1][j] = [lo[0], lo[1], hi[0], hi[1]];
            if r >= rows.lead {
                // SAFETY: the same keys of the row's query head.
                let lo = unsafe { ld2(rows.query(r, walk.kh) + 4 * key as u64) };
                // SAFETY: as above.
                let hi = unsafe { ld2(rows.query(r, walk.kh) + 4 * (key + 8) as u64) };
                piece[0][j] = [lo[0], lo[1], hi[0], hi[1]];
            }
        }
    }
    let rec = walk.work + 4 * ((chunk * walk.nv + walk.h) * CHUNK_WORDS) as u64;
    // SAFETY: cells 2·tid and the next of the record's inverse.
    let inverse = unsafe { ld2(rec + 8 * tid as u64) };
    // SAFETY: cells 2·tid and the next of the record's causal product.
    let causal = unsafe { ld2(rec + 1024 + 8 * tid as u64) };
    // Lanes 0 to 3 each take one of the warp's rows' scalars.
    let (own, t) = (l < 4, staged_row(w, l % 4));
    let meta = rec + 2048 + 4 * t as u64;
    // SAFETY: word 512 + t of the record: Dₜ, t < 16.
    let decay = unsafe { ld1(meta) };
    // SAFETY: word 528 + t: βₜ.
    let beta = unsafe { ld1(meta + 64) };
    // SAFETY: word 544 + t: D/Dₜ.
    let end = unsafe { ld1(meta + 128) };
    let mut back = [0.0f32; 2];
    for side in 0usize..2 {
        thread::__unroll_config::<0>();
        let mut words = [[0u32; 4]; DIGITS];
        for j in 0usize..4 {
            thread::__unroll_config::<0>();
            let x = piece[side][j];
            let top = larger(
                larger(magnitude(x[0]), magnitude(x[1])),
                larger(magnitude(x[2]), magnitude(x[3])),
            );
            let (up, down) = scales(warp::redux_sync_max_u32(u32::MAX, top));
            let v = [
                nearest(x[0] * up),
                nearest(x[1] * up),
                nearest(x[2] * up),
                nearest(x[3] * up),
            ];
            if l == j {
                back[side] = down * 524_288.0;
            }
            let digits = by_plane([
                split_digits(v[0]),
                split_digits(v[1]),
                split_digits(v[2]),
                split_digits(v[3]),
            ]);
            for p in 0usize..DIGITS {
                thread::__unroll_config::<0>();
                words[p][j] = digits[p];
                let at = side * K_IMG + row_word(p, staged_row(w, j), s) + 2 * q + f;
                // SAFETY: at < T_IMG: this lane's word of plane p of the row, its alone.
                unsafe { *tiles.add(at) = digits[p] };
            }
        }
        if side == 1 {
            for p in 0usize..DIGITS {
                thread::__unroll_config::<0>();
                let keys = transposed(words[p]);
                let at = T_IMG + T_ROW * (4 * p + w) + key;
                let pair = |a: u32, b: u32| u64::from(a) | u64::from(b) << 32;
                // SAFETY: at + 9 < PAIRS and at is even: words of this lane's keys `key` and
                // key + 1, its alone.
                unsafe { *tiles.add(at).cast::<u64>() = pair(keys[0], keys[1]) };
                // SAFETY: as above, the keys eight on.
                unsafe { *tiles.add(at + 8).cast::<u64>() = pair(keys[2], keys[3]) };
            }
        }
    }
    // Pair tid % 8 of row tid / 8: word 2·(pair % 4) + pair / 4 of the row.
    let at = PAIRS + tid / 8 * 8 + 2 * (tid % 4) + tid % 8 / 4;
    for p in 0usize..PLANES {
        thread::__unroll_config::<0>();
        // SAFETY: a word of part p's inverse below 256·PLANES, this thread's.
        unsafe { *tiles.add(at + 256 * p) = chunk_plane(inverse[0], inverse[1], p) };
        // SAFETY: the causal product's 128 words on, this thread's.
        unsafe { *tiles.add(at + 256 * p + 128) = chunk_plane(causal[0], causal[1], p) };
    }
    if own {
        let scalars = [
            (DK, decay * (8.0 * back[1])),
            (DQ, decay * (8.0 * back[0])),
            (EK, end * back[1]),
            (B, beta),
            (D, decay),
        ];
        for i in 0usize..scalars.len() {
            thread::__unroll_config::<0>();
            // SAFETY: row t < CHUNK of one of the tiles' scalar columns; this lane alone writes it.
            unsafe { *tiles.add(scalars[i].0 + t) = scalars[i].1.to_bits() };
        }
    }
}

/// A walking lane's values of chunk `chunk`: columns `col` and `col + 8` of
/// the block's head at rows `8·tt + 2·q + {0, 1}`, an accumulator fragment's
/// layout; a row past the call's reads as zero.
///
/// # Safety
///
/// The call's rows lie inside `walk.rows`' buffers and no thread writes them.
#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
unsafe fn values(walk: StagedWalk, chunk: usize, col: usize, q: usize) -> [[f32; 4]; 2] {
    let mut v = [[0.0f32; 4]; 2];
    for tt in 0usize..2 {
        thread::__unroll_config::<0>();
        for i in 0usize..2 {
            thread::__unroll_config::<0>();
            let r = chunk * CHUNK + 8 * tt + 2 * q + i;
            // Rows past the last read the last and drop it, so no lane branches.
            let held = if r < walk.all { r } else { walk.all - 1 };
            let at = walk.rows.value(held, walk.h * HEAD + col);
            // SAFETY: column `col` of the head in a row the call holds.
            let (a, b) = unsafe { (ld1(at), ld1(at + 32)) };
            v[tt][i] = if r < walk.all { a } else { 0.0 };
            v[tt][2 + i] = if r < walk.all { b } else { 0.0 };
        }
    }
    v
}

/// A warp's 16 × 8 step `A·B + c` over 16 values of three BF16 parts each:
/// the terms of [`SPLIT_TERMS`] below the high parts' from a zero
/// accumulator, then `c` in one f32 rounding, then the high parts' term, so
/// only that term's sum aligns to `c`.
///
/// # Safety
///
/// Every lane of the warp executes the call, `a` [`frag_parts`] and `b` its
/// two words of each part's B row.
#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
unsafe fn parts_mma(a: [[u32; 4]; PLANES], b: [[u32; 2]; PLANES], c: [f32; 4]) -> [f32; 4] {
    let mut acc = [0.0; 4];
    for i in 0usize..SPLIT_TERMS.len() {
        thread::__unroll_config::<0>();
        if i == SPLIT_TERMS.len() - 1 {
            for j in 0usize..4 {
                thread::__unroll_config::<0>();
                acc[j] += c[j];
            }
        }
        let (pa, pb) = SPLIT_TERMS[i];
        // SAFETY: every lane runs this step with its documented fragments.
        acc = unsafe { mma_m16n8k16_f32_bf16(acc, a[pa], b[pb]) };
    }
    acc
}

/// The walk of a block over a call's chunks (module doc). `state` is the
/// block's value head in the lane it runs on, `o` the call's outputs.
///
/// # Safety
///
/// The block is [`STAGED_BLOCK`] threads and every one executes the call.
/// `shared` addresses `2·`[`TILES`] words of its shared memory, 8-byte
/// aligned. `walk`'s rows and records lie inside their buffers, the rows
/// 16-byte aligned and the records 8-byte aligned, and no thread writes them
/// while the kernel runs. `state` addresses `HEAD·HEAD` f32 and `o` the
/// call's `(all − lead)·nv·HEAD`, and no other block touches the block's
/// columns of either.
#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
unsafe fn staged_body(
    shared: *mut u32,
    walk: StagedWalk,
    fault: FaultSink,
    o: *mut f32,
    state: *mut f32,
) {
    let tid = thread::threadIdx_x() as usize;
    let walks = tid < ROLE;
    let (g, q) = (tid % 32 / 4, tid % 4);
    let col = walk.col0 + tid % ROLE / 32 * 16 + g;
    let (all, lead) = (walk.all, walk.rows.lead);
    let chunks = all.div_ceil(CHUNK);
    // The warp's sixteen columns' state, transposed: tile `kt` the accumulator
    // fragment of its columns by keys `8·kt ..`. `bad` turns to a NaN with the
    // first value that is not finite.
    let mut st = [[0.0f32; 4]; 16];
    let mut top = [0.0f32; 2];
    let mut next = [[0.0f32; 4]; 2];
    let mut bad = 0.0f32;
    if walks {
        for kt in 0usize..16 {
            thread::__unroll_config::<0>();
            for i in 0usize..4 {
                thread::__unroll_config::<0>();
                let cell = (col + i / 2 * 8) * HEAD + kt * 8 + 2 * q + i % 2;
                // SAFETY: the grid gives each (key, column) one walking thread, which reads it
                // here and writes it after the walk.
                st[kt][i] = unsafe { *state.add(cell) };
            }
            top = fold_tops(top, st[kt]);
        }
        // SAFETY: the call's rows, by the contract.
        next = unsafe { values(walk, 0, col, q) };
    } else {
        // SAFETY: the first set; no thread reads it before the walk's first barrier.
        unsafe { stage(shared, walk, 0, tid - ROLE) };
    }
    for chunk in 0..chunks {
        let set = |c: usize| shared.wrapping_add(c % 2 * TILES);
        // Past this barrier the chunk's tiles are whole, and no walker reads
        // the other set: the chunk before this one was its last.
        thread::sync_threads();
        if !walks {
            if chunk + 1 < chunks {
                // SAFETY: the set no walker reads before the next barrier.
                unsafe { stage(set(chunk + 1), walk, chunk + 1, tid - ROLE) };
            }
            continue;
        }
        let tiles = set(chunk).cast_const();
        let start = chunk * CHUNK;
        // The fragments' four rows of a scalar column: 2·q, 2·q + 1, 8 on.
        let column = |at: usize| {
            // SAFETY: rows of a scalar column of the chunk's whole tiles, an even offset.
            let lo = unsafe { word_pair(tiles, at + 2 * q) };
            // SAFETY: as above.
            let hi = unsafe { word_pair(tiles, at + 8 + 2 * q) };
            [lo, hi]
        };
        let scale = |c: [[u32; 2]; 2], tt: usize, i: usize| f32::from_bits(c[tt][i % 2]);
        // Sᵀk, then Sᵀq, tile `tt` of each rows `8·tt ..`.
        let (s_up, s_back) = group_scales(top);
        let mut sums = [[[0i32; 4]; 3]; 4];
        for s in 0usize..4 {
            thread::__unroll_config::<0>();
            let (lo, hi) = ([st[4 * s], st[4 * s + 1]], [st[4 * s + 2], st[4 * s + 3]]);
            let row = |x: [[f32; 4]; 2], r: usize| {
                let four = [x[0][2 * r], x[0][2 * r + 1], x[1][2 * r], x[1][2 * r + 1]];
                state_digits(four, 0.5 * s_up[r])
            };
            let a = [row(lo, 0), row(lo, 1), row(hi, 0), row(hi, 1)];
            let mut b = [[[0u32; 2]; DIGITS]; 4];
            for n in 0usize..4 {
                thread::__unroll_config::<0>();
                let image = if n < 2 { K_IMG } else { 0 };
                for p in 0usize..DIGITS {
                    thread::__unroll_config::<0>();
                    let at = image + row_word(p, n % 2 * 8 + g, s) + 2 * q;
                    // SAFETY: this lane's two words of plane p of row 8·(n % 2) + g of the
                    // chunk's whole tiles, an even offset.
                    b[n][p] = unsafe { word_pair(tiles, at) };
                }
            }
            for term in 0usize..KEY_TERMS.len() {
                thread::__unroll_config::<0>();
                let (acc, pa, pb) = KEY_TERMS[term];
                for n in 0usize..4 {
                    thread::__unroll_config::<0>();
                    let a = [a[0][pa], a[1][pa], a[2][pa], a[3][pa]];
                    // SAFETY: every lane runs this step with its documented fragments.
                    sums[n][acc] = unsafe { mma_m16n8k32_s32_s8(sums[n][acc], a, b[n][pb]) };
                }
            }
        }
        let sum =
            |n: usize, i: usize| projected([sums[n][0][i], sums[n][1][i], sums[n][2][i]]) as f32;
        let (dk, dq, beta) = (column(DK), column(DQ), column(B));
        let v = next;
        // SAFETY: the call's rows, by the contract (past its last chunk they read as zero).
        next = unsafe { values(walk, chunk + 1, col, q) };
        // rᵀ: βₜ·(vₜ − Dₜ·Sᵀkₜ), and Dₜ·Sᵀqₜ, cell (column, time) of the fragments.
        let mut rt = [[0.0f32; 4]; 2];
        let mut qt = [[0.0f32; 4]; 2];
        for tt in 0usize..2 {
            thread::__unroll_config::<0>();
            for i in 0usize..4 {
                thread::__unroll_config::<0>();
                let y = sum(tt, i) * (s_back[i / 2] * scale(dk, tt, i));
                rt[tt][i] = scale(beta, tt, i) * (v[tt][i] - y);
                qt[tt][i] = sum(2 + tt, i) * (s_back[i / 2] * scale(dq, tt, i));
            }
        }
        // Row 8·tt + g of each part's pairs at `at` (the inverse at 0, the
        // causal product at 128).
        let pairs = |at: usize, tt: usize| {
            let at = PAIRS + at + (8 * tt + g) * 8 + 2 * q;
            // SAFETY: this lane's two words of the row in each part's pairs of the chunk's
            // whole tiles, an even offset.
            unsafe {
                [
                    word_pair(tiles, at),
                    word_pair(tiles, at + 256),
                    word_pair(tiles, at + 512),
                ]
            }
        };
        // uᵀ = rᵀ·(I + A)⁻ᵀ, then oᵀ = Dₜ·Sᵀqₜ + uᵀ·Pᵀ, P the causal product.
        let r_split = frag_parts(rt[0], rt[1]);
        let mut ut = [[0.0f32; 4]; 2];
        for tt in 0usize..2 {
            thread::__unroll_config::<0>();
            // SAFETY: every lane of the warp, row 8·tt + g of the inverse.
            ut[tt] = unsafe { parts_mma(r_split, pairs(0, tt), [0.0; 4]) };
        }
        let u_split = frag_parts(ut[0], ut[1]);
        for tt in 0usize..2 {
            thread::__unroll_config::<0>();
            // SAFETY: every lane of the warp, row 8·tt + g of the causal product.
            let y = unsafe { parts_mma(u_split, pairs(128, tt), qt[tt]) };
            for i in 0usize..4 {
                thread::__unroll_config::<0>();
                bad = fma_rn_f32(y[i], 0.0, bad);
                let r = start + 8 * tt + 2 * q + i % 2;
                // A carried row's output is the carrying call's.
                if r >= lead && r < all {
                    let at = ((r - lead) * walk.nv + walk.h) * HEAD + col + i / 2 * 8;
                    // SAFETY: a row of the call, a column of head h: inside o, one lane a cell.
                    unsafe { *o.add(at) = y[i] };
                }
            }
        }
        // A chunk the call leaves incomplete, or keeps, stays out of the
        // state (`super::delta`'s module doc, "Carry"); it is the call's last.
        if start + CHUNK > all || walk.keep && start + CHUNK == all {
            continue;
        }
        // The state after the chunk: D·Sᵀ + (u ⊙ D/Dₜ)ᵀ·K, the key rows'
        // scales back taken into the left operand.
        let ek = column(EK);
        let mut et = [[0.0f32; 4]; 2];
        for tt in 0usize..2 {
            thread::__unroll_config::<0>();
            for i in 0usize..4 {
                thread::__unroll_config::<0>();
                et[tt][i] = ut[tt][i] * scale(ek, tt, i);
            }
        }
        let (e_up, e_back) = group_scales(fold_tops(fold_tops([0.0; 2], et[0]), et[1]));
        let row = |r: usize| {
            by_plane([
                split_digits(nearest(et[0][2 * r] * e_up[r])),
                split_digits(nearest(et[0][2 * r + 1] * e_up[r])),
                split_digits(nearest(et[1][2 * r] * e_up[r])),
                split_digits(nearest(et[1][2 * r + 1] * e_up[r])),
            ])
        };
        let e = [row(0), row(1)];
        // SAFETY: the chunk's last decay, a word of its whole tiles.
        let d = f32::from_bits(unsafe { *tiles.add(D + CHUNK - 1) });
        top = [0.0; 2];
        for group in 0usize..4 {
            thread::__unroll_config::<0>();
            let mut keys = [[0u32; DIGITS + 1]; 4];
            for n in 0usize..4 {
                thread::__unroll_config::<0>();
                for p in 0usize..DIGITS {
                    thread::__unroll_config::<0>();
                    let at = T_IMG + T_ROW * (4 * p + q) + 8 * (4 * group + n) + g;
                    // SAFETY: word q of the key's plane p of the chunk's whole keys by time.
                    keys[n][p] = unsafe { *tiles.add(at) };
                }
            }
            let mut sums = [[[0i32; 4]; 4]; 4];
            for term in 0usize..TIME_TERMS.len() {
                thread::__unroll_config::<0>();
                let (acc, a0, b0, a1, b1) = TIME_TERMS[term];
                for n in 0usize..4 {
                    thread::__unroll_config::<0>();
                    let a = [e[0][a0], e[1][a0], e[0][a1], e[1][a1]];
                    let b = [keys[n][b0], keys[n][b1]];
                    // SAFETY: every lane runs this step with its documented fragments.
                    sums[n][acc] = unsafe { mma_m16n8k32_s32_s8(sums[n][acc], a, b) };
                }
            }
            for n in 0usize..4 {
                thread::__unroll_config::<0>();
                let kt = 4 * group + n;
                for i in 0usize..4 {
                    thread::__unroll_config::<0>();
                    let c = [sums[n][0][i], sums[n][1][i], sums[n][2][i], sums[n][3][i]];
                    st[kt][i] = fma_rn_f32(updated(c) as f32, e_back[i / 2], st[kt][i] * d);
                }
                top = fold_tops(top, st[kt]);
            }
        }
        bad = fma_rn_f32(top[0], 0.0, fma_rn_f32(top[1], 0.0, bad));
    }
    if walks {
        if bad.is_nan() {
            fault.raise(FaultSite::LinearDelta);
        }
        for kt in 0usize..16 {
            thread::__unroll_config::<0>();
            for i in 0usize..4 {
                thread::__unroll_config::<0>();
                let cell = (col + i / 2 * 8) * HEAD + kt * 8 + 2 * q + i % 2;
                // SAFETY: the cell this thread read before the walk.
                unsafe { *state.add(cell) = st[kt][i] };
            }
        }
    }
}

#[cuda_module]
pub(super) mod staged_kernels {
    use super::*;

    /// The prompt form's second launch (module doc): block `b` walks value
    /// head `b / 2`'s columns `64·(b mod 2) ..` over the carried rows and the
    /// call's. The lane is `lane[lane_at]`, its stamp is checked against
    /// `pos[0]` and written as the position after the call, as
    /// `gdn_delta_lanes` does; with `keep` a last chunk the call completes
    /// stays out of the state.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256, 1)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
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
    pub fn gdn_delta_staged(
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
        static mut TWO_CHUNKS: SharedArray<u64, TWO_SETS> = SharedArray::UNINIT;
        let block = thread::blockIdx_x() as usize;
        let h = block / (HEAD / WALK_COLUMNS);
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
        let walk = StagedWalk {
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
            col0: block % (HEAD / WALK_COLUMNS) * WALK_COLUMNS,
        };
        // SAFETY: TWO_CHUNKS is this block's own shared allocation, 8-byte aligned; the launch
        // contract holds the lengths, slot < lanes and h < n_v the state's head, the
        // grid two blocks a value head of 64 columns each, and the launcher refuses
        // rows that are not 16-byte aligned and records that are not 8-byte aligned.
        unsafe {
            staged_body(
                SharedArray::as_raw_mut_ptr(&raw mut TWO_CHUNKS).cast::<u32>(),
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
    use super::{
        CHUNK, DIGIT_BIAS, DIGITS, HEAD, KEY_TERMS, LEAST, NONE, TIME_TERMS, TOP, doubled,
        projected, row_word, scale_back, split_digits, staged_row, updated,
    };

    /// Digit `i` of a split value.
    fn digit(w: u32, i: usize) -> i32 {
        i32::from((w >> (8 * i)) as u8 as i8)
    }

    /// The integer three digit words hold.
    fn back(w: u32) -> i32 {
        (digit(w, 2) << 16) + (digit(w, 1) << 8) + digit(w, 0)
    }

    /// The digits [`super::state_digits`] gives `v`: those of `2·v`.
    fn state_digits(v: f32) -> u32 {
        doubled(v.mul_add(1.0, DIGIT_BIAS).to_bits()) ^ 0x8080
    }

    /// Three digits hold every value a scale lets through, and the first
    /// value past them does not fit.
    #[test]
    fn three_digits_hold_every_scaled_value() {
        for v in (-8_355_711..=8_355_711)
            .step_by(997)
            .chain([8_355_711, 0, -1, 127, 128])
        {
            assert_eq!(back(split_digits(v)), v);
            assert_eq!(split_digits(v) >> 24, 0, "{v}: a fourth digit");
        }
        assert_ne!(back(split_digits(8_355_712)), 8_355_712);
    }

    /// One add and a shift give twice a state value as three signed digits,
    /// over the whole range they hold, and not past it.
    #[test]
    fn one_add_gives_twice_a_state_value() {
        for v in (-4_177_855..=4_177_855)
            .step_by(499)
            .chain([4_177_855, TOP as i32 / 2, 0, -1])
        {
            assert_eq!(back(state_digits(v as f32)), 2 * v);
        }
        assert_ne!(back(state_digits(4_177_857.0)), 2 * 4_177_857);
    }

    /// A scale takes the largest value of a row or column to [`TOP`] within a
    /// rounding or two, half of it inside what one add holds, for every finite
    /// value from the least up. A value that is not finite has no scale back.
    #[test]
    fn a_scale_keeps_the_largest_value_inside_the_digits() {
        let slack = f64::from(TOP) * 2f64.powi(-22);
        for e in (27u32..254).step_by(5).chain([254]) {
            for frac in [0u32, 1, 0x40_0000, 0x7b_ffff, 0x7c_0000, 0x7f_ffff] {
                let top = e << 23 | frac;
                let back = scale_back(top);
                assert!(back.is_normal(), "{top:#x}");
                // The reciprocal is a unit off at most.
                let at = f64::from(f32::from_bits(top)) / f64::from(back);
                assert!((at - f64::from(TOP)).abs() < slack, "{top:#x}: {at}");
            }
        }
        assert!(f64::from(TOP) + 2.0 * slack < 2.0 * 4_177_855.0);
        assert_eq!(scale_back(0), scale_back(LEAST));
        for top in [0x7f80_0000, 0x7fc0_0000, 0x7fff_ffff] {
            assert!(!scale_back(top).is_finite(), "{top:#x}");
        }
    }

    /// Each list takes every digit product of its least weight and up once,
    /// at its own accumulator.
    #[test]
    fn the_term_lists_take_their_products_once() {
        let want = |least: usize| {
            let mut all: Vec<_> = (0..DIGITS)
                .flat_map(|a| (0..DIGITS).map(move |b| (a, b)))
                .filter(|&(a, b)| a + b >= least)
                .map(|(a, b)| (a + b - least, a, b))
                .collect();
            all.sort_unstable();
            all
        };
        let mut keys = KEY_TERMS.to_vec();
        keys.sort_unstable();
        let mut time: Vec<_> = TIME_TERMS
            .iter()
            .flat_map(|&(w, a0, b0, a1, b1)| [(w, a0, b0), (w, a1, b1)])
            .filter(|&(_, _, b)| b != NONE)
            .collect();
        time.sort_unstable();
        assert_eq!(keys, want(2));
        assert_eq!(time, want(1));
    }

    /// The accumulators of a projection of 128 keys, and its exact sum less
    /// the digit products it leaves out.
    fn projection(pairs: &[(i32, i32)]) -> ([i32; 3], i64) {
        let (mut c, mut want) = ([0i32; 3], 0i64);
        for &(x, k) in pairs {
            let (a, b) = (state_digits(x as f32), split_digits(k));
            for (acc, pa, pb) in KEY_TERMS {
                let part = digit(a, pa) * digit(b, pb);
                c[acc] += part;
                want += i64::from(part) << (8 * (acc + 2));
            }
        }
        (c, want)
    }

    /// The accumulators of an update of sixteen rows, and its exact sum less
    /// the digit product it leaves out.
    fn update(pairs: &[(i32, i32)]) -> ([i32; 4], i64) {
        let (mut c, mut want) = ([0i32; 4], 0i64);
        for &(x, k) in pairs {
            let (a, b) = (split_digits(x), split_digits(k));
            for (acc, a0, b0, a1, b1) in TIME_TERMS {
                let second = if b1 == NONE { 0 } else { digit(b, b1) };
                let part = digit(a, a0) * digit(b, b0) + digit(a, a1) * second;
                c[acc] += part;
                want += i64::from(part) << (8 * (acc + 1));
            }
        }
        (c, want)
    }

    /// A projection and an update at the largest their scales let through,
    /// all of one sign, do not wrap: they are their sums to the nearest unit.
    #[test]
    fn the_largest_sums_fit() {
        let top = TOP as i32 + 4;
        for (x, k) in [(top, top), (-top, top), (top, -top), (154, -1)] {
            let (c, want) = projection(&[(x / 2, k); 128]);
            let whole = 128.0 * f64::from(x) * f64::from(k);
            let left = 128.0 * 256.0 * 2.0 * 16384.0;
            assert!((want as f64 - whole).abs() <= left * 1.01, "{x}·{k}");
            let off = f64::from(projected(c)) - want as f64 / f64::from(1 << 22);
            assert!(off.abs() <= 0.5, "{x}·{k}: {off}");
            let (c, want) = update(&[(x, k); CHUNK]);
            let whole = 16.0 * f64::from(x) * f64::from(k);
            assert!((want as f64 - whole).abs() <= 16.0 * 16384.0, "{x}·{k}");
            let off = f64::from(updated(c)) - want as f64 / f64::from(1 << 19);
            assert!(off.abs() <= 0.5, "{x}·{k}: {off}");
        }
    }

    /// Neither sum leans: over many operands the mean of what its rounding
    /// moves is nothing, where a cut toward `−∞` moves every sum by half a
    /// unit the same way.
    #[test]
    fn the_sums_do_not_lean() {
        const N: usize = 20_000;
        let mut at = 7u64;
        let mut next = |top: i32| {
            at = at
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (at >> 33) as i32 % (2 * top + 1) - top
        };
        let (mut key, mut time) = (0.0, 0.0);
        for _ in 0..N {
            let rows: [_; HEAD] = std::array::from_fn(|_| (next(TOP as i32 / 2), next(TOP as i32)));
            let (c, want) = projection(&rows);
            key += f64::from(projected(c)) - want as f64 / f64::from(1 << 22);
            let rows: [_; CHUNK] = std::array::from_fn(|_| (next(TOP as i32), next(TOP as i32)));
            let (c, want) = update(&rows);
            time += f64::from(updated(c)) - want as f64 / f64::from(1 << 19);
        }
        // A uniform rounding's mean over N is off by 0.29/√N = 0.002 rms.
        let (key, time) = (key / N as f64, time / N as f64);
        assert!(key.abs() < 0.02 && time.abs() < 0.02, "{key} {time}");
    }

    /// The stagers' rows are the chunk's, each once, and eight rows' words of
    /// one plane lie on every bank twice.
    #[test]
    fn the_tiles_hold_each_row_once() {
        let mut rows: Vec<_> = (0..16).map(|i| staged_row(i / 4, i % 4)).collect();
        rows.sort_unstable();
        assert!(rows.into_iter().eq(0..CHUNK));
        for s in 0..4 {
            let mut banks = [0; 32];
            for t in 0..8 {
                for word in 0..8 {
                    banks[(row_word(1, t, s) + word) % 32] += 1;
                }
            }
            assert_eq!(banks, [2; 32]);
        }
    }
}
