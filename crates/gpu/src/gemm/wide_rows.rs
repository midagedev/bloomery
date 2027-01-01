//! The wide GEMM's weight rows (`wide.rs`): what one thread reads of a super-block and what it leaves in
//! the block's staged rows, one [`WideRow`] a type.
//!
//! A row's half super-block, 128 values, is eight units of sixteen, one thread a unit: [`WideRow::load`]
//! reads the unit's raw words a step ahead, and once they are there [`WideRow::codes`] makes four words of
//! int8 values, [`WideRow::factor`] one byte and [`WideRow::scales`] the half's two floats. In the stage a
//! row is its 128 values in value order ([`WideRow::at`] says where a unit's words go), then the two
//! floats, then the eight factor bytes, [`A_ROW_W`] words in all.
//!
//! With `A` a staged value, `a` an activation code, `f` a factor byte and `d`, `m` the two floats, the
//! integers the block forms ([`Sum`], [`Min`]) are those of the module's numeric contract (`grouped.rs`),
//! so the bits are:
//!
//! - Q3_K stages `A = (32 − s)·q`, `s` the stored 6-bit scale and `q` in −4..=3: within −128..=124, where
//!   `(s − 32)·q` reaches 128. The float is `−d`, and `(−d)·(−isum)` is `d·isum` to the bit.
//! - IQ1_S and IQ1_M weights times their scale, `(8g ± 1)(2s + 1)`, reach ±135 and are odd: `A` is `u` of
//!   `2u + 1`, within −68..=67, and `isum = 2·Σ u·a + Σ a`.
//! - Q2_K stages `A = sc·q`, at most 45, and its eight minima as the factors, whose sums `Σ m·a` the
//!   tensor cores take over the byte `m` repeated.
//! - Q4_K and Q5_K stage their codes, with four scales and four minima as the factors.
//! - Q1_0 stages its `±1`, with no factor; the float is the half's own `d`.
//! - Every other type stages its codes, with a factor per 32 values or per 16.

use super::grouped::{
    IQ1M_SB_BYTES, IQ1S_SB_BYTES, IQ2S_SB_BYTES, IQ2XS_SB_BYTES, IQ2XXS_SB_BYTES, IQ3S_QH, IQ3S_QS,
    IQ3S_SB_BYTES, IQ3S_SCALES, IQ3S_SIGNS, IQ3XXS_SB_BYTES, IQ4XS_SB_WORDS, Q1_0_SB_BYTES,
    Q2K_SB_BYTES, Q3K_D, Q3K_QS, Q3K_SB_BYTES, Q3K_SCALES, Q4K_SB_BYTES, Q5K_SB_BYTES, Q6K_D,
    Q6K_QH, Q6K_SB_BYTES, Q6K_SCALES, iq4xs_scale, q2k_scaled, q3k_code, q5k_code,
};
use crate::cores::{q4k_scale_min, q6k_dequant};
use crate::flash::half_bits_to_f32;
use crate::iq::{
    iq1_sel, iq1m_scale_bits, iq2_group, iq2s_group, iq2xxs_grid_half, iq3_group, iq3s_group,
    iq4_word, sign_mask4, signed4, signs_of, unit_signs4,
};
use crate::kquant::q8_0::q8_0_code;
use cuda_device::prmt::prmt;

/// Words of a staged row: 128 int8 values, two floats, eight factor bytes. Nine 16-byte quads, so the
/// eight rows an `ldmatrix` phase reads land in distinct bank quads.
pub(super) const A_ROW_W: usize = 36;
/// The float words of a staged row: the scale, then the negated minimum's.
pub(super) const A_SCALE: usize = 32;
/// The first of the two factor words.
pub(super) const A_FACTOR: usize = 34;
const _: () = assert!((A_ROW_W / 4) % 2 == 1 && A_FACTOR + 2 == A_ROW_W);

/// How a block's integer `isum` comes out of the staged values.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Sum {
    /// `Σ A·a`: the scales are in the values.
    Plain,
    /// `2·Σ A·a + Σ a`: the values are odd and halved.
    Odd,
    /// `Σ_j f_j·Σ A·a` over the four 32-value sub-blocks, `f_j` factor byte `2j`, signed.
    By32,
    /// The same over the eight 16-value ones, `f_j` factor byte `j`.
    By16,
}

/// What a block's `imin` is made of.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Min {
    None,
    /// Factor byte `2j + 1`, per 32 values.
    By32,
    /// Factor byte `j`, per 16 values.
    By16,
}

/// One type's rows. In every method `x` is the byte of the super-block's first word in the stack, `hh` its
/// half and `u < 8` the unit.
///
/// The caller keeps the super-block's `BB` bytes from `x`, padded to whole words, inside `w`, and `x` a
/// multiple of the type's super-block bytes (rust-quality R28: a crate-internal trait over unchecked reads
/// under a caller-kept boundary).
pub(super) trait WideRow {
    /// File bytes of a super-block.
    const BB: usize;
    const SUM: Sum;
    const MIN: Min;
    /// A unit's four words are consecutive.
    const RUN: bool;
    /// A pair launch reads the raw words under a branch on the thread having a row (`pair.rs`, `ask`).
    const PAIR_BRANCH: bool = false;

    /// The unit's raw words, zero past the ones the type reads.
    fn load(w: &[u32], x: u32, hh: u32, u: u32) -> [u32; 8];
    /// The unit's sixteen int8 values, four a word.
    fn codes(r: &[u32; 8], x: u32, hh: u32, u: u32) -> [u32; 4];
    /// The word of the row's 32 that the unit's word `i` is.
    fn at(u: usize, i: usize) -> usize;
    /// Factor byte `u` of the row, in the low eight bits.
    fn factor(r: &[u32; 8], x: u32, hh: u32, u: u32) -> u32;
    /// The two floats, read on unit 0.
    fn scales(r: &[u32; 8], x: u32) -> [f32; 2];
}

/// The word holding byte `byte` of the stack.
///
/// # Safety
/// The byte is inside `w`.
#[inline(always)]
unsafe fn word(w: &[u32], byte: u32) -> u32 {
    // SAFETY: this fn's contract.
    unsafe { *w.get_unchecked((byte >> 2) as usize) }
}

/// The halfword at even byte `byte` of its word `v`.
#[inline(always)]
fn half(v: u32, byte: u32) -> u32 {
    (v >> (8 * (byte & 2))) & 0xffff
}

/// Byte `byte` of its word `v`.
#[inline(always)]
fn byte(v: u32, byte: u32) -> u32 {
    (v >> (8 * (byte & 3))) & 0xff
}

/// The four bytes at even byte `at`, from the words holding the first and the last of them.
#[inline(always)]
fn four(v0: u32, v1: u32, at: u32) -> u32 {
    q8_0_code(v0, v1, 8 * (at & 2))
}

/// `b·k + add` of each byte `b` of `v`, modulo 256: the two's complement byte of the product whenever it
/// is one, whatever the signs. `k` and `add` below 256.
#[inline(always)]
pub(super) fn scale_bytes(v: u32, k: u32, add: u32) -> u32 {
    const EVEN: u32 = 0x00ff_00ff;
    let add = add * 0x0001_0001;
    let e = (v & EVEN) * k + add;
    let o = ((v >> 8) & EVEN) * k + add;
    (e & EVEN) | ((o & EVEN) << 8)
}

/// A unit's words `4u ..`.
#[inline(always)]
fn at_run(u: usize, i: usize) -> usize {
    4 * u + i
}

/// A unit's words where a code word holds the same four values of the four 32-value planes.
#[inline(always)]
fn at_planes(u: usize, i: usize) -> usize {
    8 * i + u
}

/// A unit's words where a code word holds, in its low nibbles, values of one 32-value half of a 64-value
/// group and in its high ones the same of the other.
#[inline(always)]
fn at_nibbles64(u: usize, i: usize) -> usize {
    16 * (u >> 2) + 2 * (u & 3) + (i & 1) + 8 * (i >> 1)
}

/// [`at_nibbles64`] over the 16-value halves of a 32-value sub-block.
#[inline(always)]
fn at_nibbles32(u: usize, i: usize) -> usize {
    8 * (u >> 1) + 2 * (u & 1) + (i & 1) + 4 * (i >> 1)
}

/// The low and the high nibbles of two words, each nibble a byte.
#[inline(always)]
fn nibbles(v: [u32; 2]) -> [u32; 4] {
    const LOW: u32 = 0x0f0f_0f0f;
    [v[0] & LOW, v[1] & LOW, (v[0] >> 4) & LOW, (v[1] >> 4) & LOW]
}

/// The f16 of the halfword `v`.
#[inline(always)]
fn float(v: u32) -> f32 {
    half_bits_to_f32(v as u16)
}

pub(super) struct Q2k;

impl WideRow for Q2k {
    const BB: usize = Q2K_SB_BYTES;
    const SUM: Sum = Sum::Plain;
    const MIN: Min = Min::By16;
    const RUN: bool = false;

    #[inline(always)]
    fn load(w: &[u32], x: u32, hh: u32, u: u32) -> [u32; 8] {
        // SAFETY: bytes below 84 of a word-aligned super-block, inside `w` by the trait's contract.
        unsafe {
            [
                word(w, x + 16 + 32 * hh + 4 * u),
                word(w, x + 8 * hh),
                word(w, x + 8 * hh + 4),
                word(w, x + 80),
                0,
                0,
                0,
                0,
            ]
        }
    }

    #[inline(always)]
    fn codes(r: &[u32; 8], _: u32, _: u32, u: u32) -> [u32; 4] {
        let e = 8 * (u >> 2);
        [
            q2k_scaled(r[0], r[1] >> e),
            q2k_scaled(r[0] >> 2, r[1] >> (16 + e)),
            q2k_scaled(r[0] >> 4, r[2] >> e),
            q2k_scaled(r[0] >> 6, r[2] >> (16 + e)),
        ]
    }

    #[inline(always)]
    fn at(u: usize, i: usize) -> usize {
        at_planes(u, i)
    }

    #[inline(always)]
    fn factor(r: &[u32; 8], _: u32, _: u32, u: u32) -> u32 {
        let v = if u < 4 { r[1] } else { r[2] };
        (v >> (8 * (u & 3) + 4)) & 15
    }

    #[inline(always)]
    fn scales(r: &[u32; 8], _: u32) -> [f32; 2] {
        [float(r[3] & 0xffff), -float(r[3] >> 16)]
    }
}

pub(super) struct Q3k;

impl WideRow for Q3k {
    const BB: usize = Q3K_SB_BYTES;
    const SUM: Sum = Sum::Plain;
    const MIN: Min = Min::None;
    const RUN: bool = false;
    const PAIR_BRANCH: bool = true;

    #[inline(always)]
    fn load(w: &[u32], x: u32, hh: u32, u: u32) -> [u32; 8] {
        let q = x + Q3K_QS as u32 + 32 * hh + 4 * u;
        let h = x + 4 * u;
        let s = x + Q3K_SCALES as u32;
        // SAFETY: `x` is even, so the last byte of each four-byte window and the words of the twelve scale
        // bytes and the `d` after them are inside the super-block, inside `w` by the trait's contract.
        unsafe {
            [
                word(w, q),
                word(w, q + 3),
                word(w, h),
                word(w, h + 3),
                word(w, s),
                word(w, s + 4),
                word(w, s + 8),
                word(w, s + 12),
            ]
        }
    }

    #[inline(always)]
    fn codes(r: &[u32; 8], x: u32, hh: u32, u: u32) -> [u32; 4] {
        // The windows' offsets are `x`'s modulo four: `Q3K_QS`, `Q3K_SCALES` and a unit are whole words.
        let (qs, hm) = (four(r[0], r[1], x), four(r[2], r[3], x));
        let a2 = four(r[6], r[7], x);
        let e = 8 * (u >> 2);
        // Chunk pair `p`'s scale word, a byte a 16-value sub-block (`q3k_scale_word`).
        let pair = |lo: u32, p: u32| {
            ((lo >> (4 * hh)) & 0x0f0f_0f0f) | (((a2 >> (4 * hh + 2 * p)) & 0x0303_0303) << 4)
        };
        let (s0, s1) = (
            pair(four(r[4], r[5], x), 0) >> e,
            pair(four(r[5], r[6], x), 1) >> e,
        );
        let value = |j: u32, s: u32| {
            scale_bytes(
                q3k_code(qs, hm, j, 4 * hh + j),
                32u32.wrapping_sub(s & 63) & 0xff,
                0,
            )
        };
        [
            value(0, s0),
            value(1, s0 >> 16),
            value(2, s1),
            value(3, s1 >> 16),
        ]
    }

    #[inline(always)]
    fn at(u: usize, i: usize) -> usize {
        at_planes(u, i)
    }

    #[inline(always)]
    fn factor(_: &[u32; 8], _: u32, _: u32, _: u32) -> u32 {
        0
    }

    #[inline(always)]
    fn scales(r: &[u32; 8], x: u32) -> [f32; 2] {
        const _: () = assert!(Q3K_D == Q3K_SCALES + 12);
        [-float(half(r[7], x)), 0.0]
    }
}

pub(super) struct Q4k;

impl WideRow for Q4k {
    const BB: usize = Q4K_SB_BYTES;
    const SUM: Sum = Sum::By32;
    const MIN: Min = Min::By32;
    const RUN: bool = false;

    #[inline(always)]
    fn load(w: &[u32], x: u32, hh: u32, u: u32) -> [u32; 8] {
        let q = x + 16 + 64 * hh + 32 * (u >> 2) + 8 * (u & 3);
        // SAFETY: bytes below 144 of a word-aligned super-block, inside `w` by the trait's contract.
        unsafe {
            [
                word(w, x),
                word(w, x + 4),
                word(w, x + 8),
                word(w, x + 12),
                word(w, q),
                word(w, q + 4),
                0,
                0,
            ]
        }
    }

    #[inline(always)]
    fn codes(r: &[u32; 8], _: u32, _: u32, _: u32) -> [u32; 4] {
        nibbles([r[4], r[5]])
    }

    #[inline(always)]
    fn at(u: usize, i: usize) -> usize {
        at_nibbles64(u, i)
    }

    #[inline(always)]
    fn factor(r: &[u32; 8], _: u32, hh: u32, u: u32) -> u32 {
        let (sc, m) = q4k_scale_min((4 * hh + (u >> 1)) as usize, r[1], r[2], r[3]);
        (if u & 1 == 0 { sc } else { m }) as u32
    }

    #[inline(always)]
    fn scales(r: &[u32; 8], _: u32) -> [f32; 2] {
        [float(r[0] & 0xffff), -float(r[0] >> 16)]
    }
}

pub(super) struct Q5k;

impl WideRow for Q5k {
    const BB: usize = Q5K_SB_BYTES;
    const SUM: Sum = Sum::By32;
    const MIN: Min = Min::By32;
    const RUN: bool = false;

    #[inline(always)]
    fn load(w: &[u32], x: u32, hh: u32, u: u32) -> [u32; 8] {
        let q = x + 48 + 64 * hh + 32 * (u >> 2) + 8 * (u & 3);
        let h = x + 16 + 8 * (u & 3);
        // SAFETY: bytes below 176 of a word-aligned super-block, inside `w` by the trait's contract.
        unsafe {
            [
                word(w, x),
                word(w, x + 4),
                word(w, x + 8),
                word(w, x + 12),
                word(w, q),
                word(w, q + 4),
                word(w, h),
                word(w, h + 4),
            ]
        }
    }

    #[inline(always)]
    fn codes(r: &[u32; 8], _: u32, hh: u32, u: u32) -> [u32; 4] {
        let j = 4 * hh + 2 * (u >> 2);
        [
            q5k_code(r[4], r[6], 0, j),
            q5k_code(r[5], r[7], 0, j),
            q5k_code(r[4], r[6], 4, j + 1),
            q5k_code(r[5], r[7], 4, j + 1),
        ]
    }

    #[inline(always)]
    fn at(u: usize, i: usize) -> usize {
        at_nibbles64(u, i)
    }

    #[inline(always)]
    fn factor(r: &[u32; 8], x: u32, hh: u32, u: u32) -> u32 {
        Q4k::factor(r, x, hh, u)
    }

    #[inline(always)]
    fn scales(r: &[u32; 8], x: u32) -> [f32; 2] {
        Q4k::scales(r, x)
    }
}

pub(super) struct Q6k;

impl WideRow for Q6k {
    const BB: usize = Q6K_SB_BYTES;
    const SUM: Sum = Sum::By16;
    const MIN: Min = Min::None;
    const RUN: bool = false;

    #[inline(always)]
    fn load(w: &[u32], x: u32, hh: u32, u: u32) -> [u32; 8] {
        let l = x + 64 * hh + 4 * u;
        let h = x + Q6K_QH as u32 + 32 * hh + 4 * u;
        // SAFETY: `x` is even, so the last byte of each four-byte window, the scale byte and the `d` are
        // inside the super-block, inside `w` by the trait's contract.
        unsafe {
            [
                word(w, l),
                word(w, l + 3),
                word(w, l + 32),
                word(w, l + 35),
                word(w, h),
                word(w, h + 3),
                word(w, x + Q6K_SCALES as u32 + 8 * hh + u),
                word(w, x + Q6K_D as u32),
            ]
        }
    }

    #[inline(always)]
    fn codes(r: &[u32; 8], x: u32, _: u32, _: u32) -> [u32; 4] {
        let (l0, l1, h) = (
            four(r[0], r[1], x),
            four(r[2], r[3], x),
            four(r[4], r[5], x),
        );
        [
            q6k_dequant(l0, h, 0, 0),
            q6k_dequant(l1, h, 0, 2),
            q6k_dequant(l0, h, 4, 4),
            q6k_dequant(l1, h, 4, 6),
        ]
    }

    #[inline(always)]
    fn at(u: usize, i: usize) -> usize {
        at_planes(u, i)
    }

    #[inline(always)]
    fn factor(r: &[u32; 8], x: u32, _: u32, u: u32) -> u32 {
        byte(r[6], x + u)
    }

    #[inline(always)]
    fn scales(r: &[u32; 8], x: u32) -> [f32; 2] {
        [float(half(r[7], x)), 0.0]
    }
}

pub(super) struct Iq2Xxs;

impl WideRow for Iq2Xxs {
    const BB: usize = IQ2XXS_SB_BYTES;
    const SUM: Sum = Sum::By32;
    const MIN: Min = Min::None;
    const RUN: bool = true;

    #[inline(always)]
    fn load(w: &[u32], x: u32, hh: u32, u: u32) -> [u32; 8] {
        let at = x + 2 + 32 * hh + 8 * (u >> 1);
        // SAFETY: `x` is even, so the unit's index halfword and both ends of the aux word are inside the
        // super-block, inside `w` by the trait's contract.
        unsafe {
            [
                word(w, x),
                word(w, at + 2 * (u & 1)),
                word(w, at + 4),
                word(w, at + 7),
                0,
                0,
                0,
                0,
            ]
        }
    }

    #[inline(always)]
    fn codes(r: &[u32; 8], x: u32, _: u32, u: u32) -> [u32; 4] {
        let i = half(r[1], x + 2 + 2 * (u & 1));
        let aux = four(r[2], r[3], x + 2) >> (14 * (u & 1));
        let group = |i: u32, s: u32| {
            let s = signs_of(s & 127);
            [
                signed4(iq2xxs_grid_half(i, 0), sign_mask4(s)),
                signed4(iq2xxs_grid_half(i, 1), sign_mask4(s >> 4)),
            ]
        };
        let ([a, b], [c, d]) = (group(i, aux), group(i >> 8, aux >> 7));
        [a, b, c, d]
    }

    #[inline(always)]
    fn at(u: usize, i: usize) -> usize {
        at_run(u, i)
    }

    #[inline(always)]
    fn factor(r: &[u32; 8], x: u32, _: u32, _: u32) -> u32 {
        2 * (four(r[2], r[3], x + 2) >> 28) + 1
    }

    #[inline(always)]
    fn scales(r: &[u32; 8], x: u32) -> [f32; 2] {
        [float(half(r[0], x)) * 0.125, 0.0]
    }
}

pub(super) struct Iq2Xs;

impl WideRow for Iq2Xs {
    const BB: usize = IQ2XS_SB_BYTES;
    const SUM: Sum = Sum::By16;
    const MIN: Min = Min::None;
    const RUN: bool = true;

    #[inline(always)]
    fn load(w: &[u32], x: u32, hh: u32, u: u32) -> [u32; 8] {
        let at = x + 2 + 32 * hh + 4 * u;
        // SAFETY: `x` is even, so both ends of the unit's two codes and the scale byte are inside the
        // super-block, inside `w` by the trait's contract.
        unsafe {
            [
                word(w, x),
                word(w, at),
                word(w, at + 3),
                word(w, x + 66 + 4 * hh + (u >> 1)),
                0,
                0,
                0,
                0,
            ]
        }
    }

    #[inline(always)]
    fn codes(r: &[u32; 8], x: u32, _: u32, _: u32) -> [u32; 4] {
        let c = four(r[1], r[2], x + 2);
        let ((a, b), (c, d)) = (iq2_group(c & 0xffff), iq2_group(c >> 16));
        [a, b, c, d]
    }

    #[inline(always)]
    fn at(u: usize, i: usize) -> usize {
        at_run(u, i)
    }

    #[inline(always)]
    fn factor(r: &[u32; 8], x: u32, _: u32, u: u32) -> u32 {
        2 * ((byte(r[3], x + 2 + (u >> 1)) >> (4 * (u & 1))) & 15) + 1
    }

    #[inline(always)]
    fn scales(r: &[u32; 8], x: u32) -> [f32; 2] {
        [float(half(r[0], x)) * 0.125, 0.0]
    }
}

pub(super) struct Iq2S;

impl WideRow for Iq2S {
    const BB: usize = IQ2S_SB_BYTES;
    const SUM: Sum = Sum::By16;
    const MIN: Min = Min::None;
    const RUN: bool = true;

    #[inline(always)]
    fn load(w: &[u32], x: u32, hh: u32, u: u32) -> [u32; 8] {
        let v = 16 * hh + 2 * u;
        let s = 4 * hh + (u >> 1);
        // SAFETY: `x` is even, so the index and sign halfwords, the high-bit byte and the scale byte are
        // each in one word, inside the super-block, inside `w` by the trait's contract.
        unsafe {
            [
                word(w, x),
                word(w, x + 2 + v),
                word(w, x + 34 + v),
                word(w, x + 66 + s),
                word(w, x + 74 + s),
                0,
                0,
                0,
            ]
        }
    }

    #[inline(always)]
    fn codes(r: &[u32; 8], x: u32, _: u32, u: u32) -> [u32; 4] {
        let (at, sb) = (x + 2 + 2 * u, x + 2 + (u >> 1));
        let (i, sg) = (half(r[1], at), half(r[2], at));
        let hi = byte(r[3], sb) >> (4 * (u & 1));
        let ((a, b), (c, d)) = (
            iq2s_group((i & 0xff) | ((hi & 3) << 8), sg),
            iq2s_group((i >> 8) | ((hi & 12) << 6), sg >> 8),
        );
        [a, b, c, d]
    }

    #[inline(always)]
    fn at(u: usize, i: usize) -> usize {
        at_run(u, i)
    }

    #[inline(always)]
    fn factor(r: &[u32; 8], x: u32, _: u32, u: u32) -> u32 {
        2 * ((byte(r[4], x + 2 + (u >> 1)) >> (4 * (u & 1))) & 15) + 1
    }

    #[inline(always)]
    fn scales(r: &[u32; 8], x: u32) -> [f32; 2] {
        [float(half(r[0], x)) * 0.125, 0.0]
    }
}

/// `(w − 1)/2` of the three IQ1 weights `w = 8g ± 1` a delta sign has, as the bytes of a `prmt` table the
/// grid's selectors index (`iq::iq1_sel`): −4, 0, 4, or −5, −1, 3 where it is negative.
#[inline(always)]
fn iq1_halves(neg: bool) -> u32 {
    if neg { 0x0003_fffb } else { 0x0004_00fc }
}

/// `u` of `(2r + 1)(2s + 1) = 2u + 1` for the table of `r` of a delta sign: `r·(2s + 1) + s`.
#[inline(always)]
fn iq1_scaled(neg: bool, s: u32) -> u32 {
    scale_bytes(iq1_halves(neg), 2 * s + 1, s)
}

pub(super) struct Iq1S;

impl WideRow for Iq1S {
    const BB: usize = IQ1S_SB_BYTES;
    const SUM: Sum = Sum::Odd;
    const MIN: Min = Min::None;
    const RUN: bool = true;

    #[inline(always)]
    fn load(w: &[u32], x: u32, hh: u32, u: u32) -> [u32; 8] {
        // SAFETY: `x` is even, so the index halfword and the sub-block's `qh` are each in one word, inside
        // the super-block, inside `w` by the trait's contract.
        unsafe {
            [
                word(w, x),
                word(w, x + 2 + 16 * hh + 2 * u),
                word(w, x + 34 + 8 * hh + 2 * (u >> 1)),
                0,
                0,
                0,
                0,
                0,
            ]
        }
    }

    #[inline(always)]
    fn codes(r: &[u32; 8], x: u32, _: u32, u: u32) -> [u32; 4] {
        let i = half(r[1], x + 2 + 2 * u);
        let h = half(r[2], x + 2 + 2 * (u >> 1));
        let hi = h >> (6 * (u & 1));
        let tab = iq1_scaled(h & 0x8000 != 0, (h >> 12) & 7);
        let (s0, s1) = (
            iq1_sel((i & 0xff) | ((hi & 7) << 8)),
            iq1_sel((i >> 8) | (((hi >> 3) & 7) << 8)),
        );
        [
            prmt(tab, 0, s0),
            prmt(tab, 0, s0 >> 16),
            prmt(tab, 0, s1),
            prmt(tab, 0, s1 >> 16),
        ]
    }

    #[inline(always)]
    fn at(u: usize, i: usize) -> usize {
        at_run(u, i)
    }

    #[inline(always)]
    fn factor(_: &[u32; 8], _: u32, _: u32, _: u32) -> u32 {
        0
    }

    #[inline(always)]
    fn scales(r: &[u32; 8], x: u32) -> [f32; 2] {
        [float(half(r[0], x)) * 0.125, 0.0]
    }
}

pub(super) struct Iq1M;

impl WideRow for Iq1M {
    const BB: usize = IQ1M_SB_BYTES;
    const SUM: Sum = Sum::Odd;
    const MIN: Min = Min::None;
    const RUN: bool = true;

    #[inline(always)]
    fn load(w: &[u32], x: u32, hh: u32, u: u32) -> [u32; 8] {
        // SAFETY: bytes below 56 of a word-aligned super-block, inside `w` by the trait's contract.
        unsafe {
            [
                word(w, x + 16 * hh + 2 * u),
                word(w, x + 32 + 8 * hh + u),
                word(w, x + 48),
                word(w, x + 52),
                0,
                0,
                0,
                0,
            ]
        }
    }

    #[inline(always)]
    fn codes(r: &[u32; 8], _: u32, hh: u32, u: u32) -> [u32; 4] {
        let (i, hq) = (half(r[0], 2 * u), byte(r[1], u));
        // Scale `8·hh + u` of the sixteen: three bits, four to a halfword.
        let sw = if hh == 1 { r[3] } else { r[2] };
        let s = (sw >> (16 * (u >> 2) + 3 * (u & 3))) & 7;
        let (s0, s1) = (
            iq1_sel((i & 0xff) | ((hq & 7) << 8)),
            iq1_sel((i >> 8) | (((hq >> 4) & 7) << 8)),
        );
        let (t0, t1) = (iq1_scaled(hq & 8 != 0, s), iq1_scaled(hq & 128 != 0, s));
        [
            prmt(t0, 0, s0),
            prmt(t0, 0, s0 >> 16),
            prmt(t1, 0, s1),
            prmt(t1, 0, s1 >> 16),
        ]
    }

    #[inline(always)]
    fn at(u: usize, i: usize) -> usize {
        at_run(u, i)
    }

    #[inline(always)]
    fn factor(_: &[u32; 8], _: u32, _: u32, _: u32) -> u32 {
        0
    }

    #[inline(always)]
    fn scales(r: &[u32; 8], _: u32) -> [f32; 2] {
        let sc = [
            r[2] as u16,
            (r[2] >> 16) as u16,
            r[3] as u16,
            (r[3] >> 16) as u16,
        ];
        [half_bits_to_f32(iq1m_scale_bits(sc)) * 0.125, 0.0]
    }
}

pub(super) struct Q1_0;

impl WideRow for Q1_0 {
    const BB: usize = Q1_0_SB_BYTES;
    const SUM: Sum = Sum::Plain;
    const MIN: Min = Min::None;
    const RUN: bool = true;

    #[inline(always)]
    fn load(w: &[u32], x: u32, hh: u32, u: u32) -> [u32; 8] {
        // A half is a block of its own: `d`, then a bit a value.
        let (d, q) = (x + 18 * hh, x + 18 * hh + 2 + 2 * u);
        // SAFETY: bytes below 36 of a word-aligned super-block, each halfword in one word, inside `w` by the
        // trait's contract.
        let (d, q) = unsafe { (half(word(w, d), d), half(word(w, q), q)) };
        [d, q, 0, 0, 0, 0, 0, 0]
    }

    #[inline(always)]
    fn codes(r: &[u32; 8], _: u32, _: u32, _: u32) -> [u32; 4] {
        [
            unit_signs4(r[1]),
            unit_signs4(r[1] >> 4),
            unit_signs4(r[1] >> 8),
            unit_signs4(r[1] >> 12),
        ]
    }

    #[inline(always)]
    fn at(u: usize, i: usize) -> usize {
        at_run(u, i)
    }

    #[inline(always)]
    fn factor(_: &[u32; 8], _: u32, _: u32, _: u32) -> u32 {
        0
    }

    #[inline(always)]
    fn scales(r: &[u32; 8], _: u32) -> [f32; 2] {
        [float(r[0]), 0.0]
    }
}

pub(super) struct Iq3Xxs;

impl WideRow for Iq3Xxs {
    const BB: usize = IQ3XXS_SB_BYTES;
    const SUM: Sum = Sum::By32;
    const MIN: Min = Min::None;
    const RUN: bool = true;

    #[inline(always)]
    fn load(w: &[u32], x: u32, hh: u32, u: u32) -> [u32; 8] {
        let (at, aux) = (x + 2 + 32 * hh + 4 * u, x + 66 + 16 * hh + 4 * (u >> 1));
        // SAFETY: `x` is even, so both ends of the unit's index bytes and of the aux word are inside the
        // super-block, inside `w` by the trait's contract.
        unsafe {
            [
                word(w, x),
                word(w, at),
                word(w, at + 3),
                word(w, aux),
                word(w, aux + 3),
                0,
                0,
                0,
            ]
        }
    }

    #[inline(always)]
    fn codes(r: &[u32; 8], x: u32, _: u32, u: u32) -> [u32; 4] {
        let c = four(r[1], r[2], x + 2);
        let aux = four(r[3], r[4], x + 2) >> (14 * (u & 1));
        let ((a, b), (c, d)) = (
            iq3_group(c, c >> 8, aux),
            iq3_group(c >> 16, c >> 24, aux >> 7),
        );
        [a, b, c, d]
    }

    #[inline(always)]
    fn at(u: usize, i: usize) -> usize {
        at_run(u, i)
    }

    #[inline(always)]
    fn factor(r: &[u32; 8], x: u32, _: u32, _: u32) -> u32 {
        2 * (four(r[3], r[4], x + 2) >> 28) + 1
    }

    #[inline(always)]
    fn scales(r: &[u32; 8], x: u32) -> [f32; 2] {
        [float(half(r[0], x)) * 0.25, 0.0]
    }
}

pub(super) struct Iq3S;

impl WideRow for Iq3S {
    const BB: usize = IQ3S_SB_BYTES;
    const SUM: Sum = Sum::By32;
    const MIN: Min = Min::None;
    const RUN: bool = true;
    const PAIR_BRANCH: bool = true;

    #[inline(always)]
    fn load(w: &[u32], x: u32, hh: u32, u: u32) -> [u32; 8] {
        let at = x + IQ3S_QS as u32 + 32 * hh + 4 * u;
        let s = 4 * hh + (u >> 1);
        // SAFETY: `x` is even, so both ends of the unit's index bytes, its sign halfword, the high-bit byte
        // and the scale byte are inside the super-block, inside `w` by the trait's contract.
        unsafe {
            [
                word(w, x),
                word(w, at),
                word(w, at + 3),
                word(w, x + IQ3S_QH as u32 + s),
                word(w, x + IQ3S_SIGNS as u32 + 16 * hh + 2 * u),
                word(w, x + IQ3S_SCALES as u32 + (s >> 1)),
                0,
                0,
            ]
        }
    }

    #[inline(always)]
    fn codes(r: &[u32; 8], x: u32, _: u32, u: u32) -> [u32; 4] {
        let c = four(r[1], r[2], x + 2);
        let hi = byte(r[3], x + 2 + (u >> 1)) >> (4 * (u & 1));
        let sg = half(r[4], x + 2 + 2 * u);
        let ((a, b), (c, d)) = (iq3s_group(c, hi, 0, sg), iq3s_group(c, hi, 2, sg >> 8));
        [a, b, c, d]
    }

    #[inline(always)]
    fn at(u: usize, i: usize) -> usize {
        at_run(u, i)
    }

    #[inline(always)]
    fn factor(r: &[u32; 8], x: u32, hh: u32, u: u32) -> u32 {
        2 * ((byte(r[5], x + 2 + 2 * hh + (u >> 2)) >> (4 * ((u >> 1) & 1))) & 15) + 1
    }

    #[inline(always)]
    fn scales(r: &[u32; 8], x: u32) -> [f32; 2] {
        [float(half(r[0], x)), 0.0]
    }
}

pub(super) struct Iq4Xs;

impl WideRow for Iq4Xs {
    const BB: usize = 4 * IQ4XS_SB_WORDS;
    const SUM: Sum = Sum::By32;
    const MIN: Min = Min::None;
    const RUN: bool = false;

    #[inline(always)]
    fn load(w: &[u32], x: u32, hh: u32, u: u32) -> [u32; 8] {
        let q = x + 8 + 64 * hh + 8 * u;
        // SAFETY: bytes below 136 of a word-aligned super-block, inside `w` by the trait's contract.
        unsafe {
            [
                word(w, x),
                word(w, x + 4),
                word(w, q),
                word(w, q + 4),
                0,
                0,
                0,
                0,
            ]
        }
    }

    #[inline(always)]
    fn codes(r: &[u32; 8], _: u32, _: u32, _: u32) -> [u32; 4] {
        let ((l0, h0), (l1, h1)) = (iq4_word(r[2]), iq4_word(r[3]));
        [l0, l1, h0, h1]
    }

    #[inline(always)]
    fn at(u: usize, i: usize) -> usize {
        at_nibbles32(u, i)
    }

    #[inline(always)]
    fn factor(r: &[u32; 8], _: u32, hh: u32, u: u32) -> u32 {
        iq4xs_scale(r[0], r[1], 4 * hh + (u >> 1)) as u32
    }

    #[inline(always)]
    fn scales(r: &[u32; 8], _: u32) -> [f32; 2] {
        [float(r[0] & 0xffff), 0.0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gguf::quant::{GgmlType, dequant_row};

    /// One half super-block of a row as the block's threads stage it: values, floats, factor bytes. Every
    /// word is written once.
    fn staged<T: WideRow>(w: &[u32], x: u32, hh: u32) -> ([i8; 128], [f32; 2], [u8; 8]) {
        let (mut words, mut writes, mut factors, mut scales) =
            ([0u32; 32], [0u32; 32], [0u8; 8], [0.0; 2]);
        for u in 0..8 {
            let r = T::load(w, x, hh, u);
            for (i, v) in T::codes(&r, x, hh, u).into_iter().enumerate() {
                let at = T::at(u as usize, i);
                assert!(!T::RUN || at == 4 * u as usize + i);
                words[at] = v;
                writes[at] += 1;
            }
            factors[u as usize] = T::factor(&r, x, hh, u) as u8;
            if u == 0 {
                scales = T::scales(&r, x);
            }
        }
        assert_eq!(writes, [1; 32]);
        let mut vals = [0i8; 128];
        for (v, b) in vals
            .iter_mut()
            .zip(words.iter().flat_map(|w| w.to_le_bytes()))
        {
            *v = b as i8;
        }
        (vals, scales, factors)
    }

    /// Value `j` of a staged half, as the block's sums weigh it.
    fn value<T: WideRow>(j: usize, (a, d, f): &([i8; 128], [f32; 2], [u8; 8])) -> f64 {
        let a = i64::from(a[j]);
        let q = match T::SUM {
            Sum::Plain => a,
            Sum::Odd => 2 * a + 1,
            Sum::By32 => a * i64::from(f[2 * (j / 32)] as i8),
            Sum::By16 => a * i64::from(f[j / 16] as i8),
        };
        let m = match T::MIN {
            Min::None => 0,
            Min::By32 => f[2 * (j / 32) + 1],
            Min::By16 => f[j / 16],
        };
        f64::from(d[0]) * q as f64 + f64::from(d[1]) * f64::from(m)
    }

    /// Every value of random super-blocks of `ty`, each at the byte its index puts it, against ggml's
    /// dequantizer.
    fn check<T: WideRow>(ty: GgmlType, d_at: &[usize]) {
        const N: usize = 512;
        let mut s = 0x9e37_79b9_7f4a_7c15u64 ^ T::BB as u64;
        let mut bytes: Vec<u8> = (0..N * T::BB)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 32) as u8
            })
            .collect();
        for b in bytes.chunks_exact_mut(T::BB) {
            for &at in d_at {
                // A half of exponent 8..=15, so that no scale is zero or infinite.
                b[at + 1] = 0x20 | (b[at + 1] & 0x9f);
            }
        }
        // Super-blocks of one byte repeated reach the ends of every field.
        for (k, b) in [0u8, 0xff, 0x0f, 0xf0].into_iter().enumerate() {
            for (i, v) in bytes[k * T::BB..(k + 1) * T::BB].iter_mut().enumerate() {
                if !d_at.iter().any(|&at| i == at || i == at + 1) {
                    *v = b;
                }
            }
        }
        let mut want = vec![0.0f32; 256 * N];
        dequant_row(ty, &bytes, &mut want).expect("a row of whole super-blocks");
        bytes.resize(bytes.len().next_multiple_of(4), 0);
        let w: Vec<u32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        for sb in 0..N {
            for hh in 0..2 {
                let row = staged::<T>(&w, (sb * T::BB) as u32, hh as u32);
                for j in 0..128 {
                    let (got, want) = (value::<T>(j, &row), want[256 * sb + 128 * hh + j]);
                    let want = f64::from(want);
                    let band = 4e-7 * (want.abs() + 64.0 * f64::from(row.1[1].abs()));
                    assert!(
                        (got - want).abs() <= band,
                        "{ty:?} super-block {sb} half {hh} value {j}: staged {got:e}, file {want:e}"
                    );
                }
            }
        }
    }

    /// The types whose decode runs off the card. IQ1_S, IQ1_M and IQ4_XS permute bytes with `prmt`, which
    /// only a device executes: `gate_gemm --case dense_raw` holds them, on the card.
    #[test]
    fn a_staged_row_holds_the_files_values() {
        check::<Q2k>(GgmlType::Q2_K, &[80, 82]);
        check::<Q3k>(GgmlType::Q3_K, &[108]);
        check::<Q4k>(GgmlType::Q4_K, &[0, 2]);
        check::<Q5k>(GgmlType::Q5_K, &[0, 2]);
        check::<Q6k>(GgmlType::Q6_K, &[208]);
        check::<Iq2Xxs>(GgmlType::IQ2_XXS, &[0]);
        check::<Iq2Xs>(GgmlType::IQ2_XS, &[0]);
        check::<Iq2S>(GgmlType::IQ2_S, &[0]);
        check::<Iq3Xxs>(GgmlType::IQ3_XXS, &[0]);
        check::<Iq3S>(GgmlType::IQ3_S, &[0]);
        check::<Q1_0>(GgmlType::Q1_0, &[0, 18]);
    }

    #[test]
    fn a_byte_scale_wraps_as_twos_complement() {
        for (a, k, add) in [
            (-4i32, 32i32, 0i32),
            (3, 32, 0),
            (-4, -31, 0),
            (-5, 15, 7),
            (4, 15, 7),
        ] {
            let v = u32::from_le_bytes([a as i8 as u8; 4]);
            let got = scale_bytes(v, k as u32 & 0xff, add as u32);
            assert_eq!(got.to_le_bytes().map(|b| b as i8), [(a * k + add) as i8; 4]);
        }
    }
}
