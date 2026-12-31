//! A dense matrix of the file's own low-bit blocks over a few BF16 columns, on the BF16 tensor
//! cores: what a verify's 2 to [`A16_COLS`] rows run where the one-column entries
//! ([`crate::iq_sel`]) would read the matrix once a column.
//!
//! Each super-block row is read and decoded once a launch, by the decoder the gemv reads it with
//! ([`RawSb::sub`]; Q3_K's is here), and its values meet every column. [`crate::mxfp4`]'s Q4_K entry has the
//! same shape: 16 rows a block, the row's values split over the block's eight warps, the warps' partials met in shared
//! memory.
//!
//! - **The split.** Warp `v` takes the 128-value halves `v, v + 8, ..` of a row. Lane `(g, t)` of a
//!   warp decodes the 32-value sub-block `4 · (h & 1) + t` of half `h` for rows `g` and `g + 8` and reads the same 32
//!   values of columns `g` and `g + 8`. A half is eight `m16n8k16` products: product `j` takes the four values of word
//!   `j` of each lane's sub-block, so every lane's K slots are its own values on the weight's side and the column's
//!   alike, and the half's 128 values are each taken once.
//! - **The value.** A weight enters as BF16, its integer times its scale (`d` times the sub-block's
//!   factor) in one fused step: a served arm, not the gemv's rule. The gemv rounds the column to
//!   int8 a 128-value block; here the column, the scale and the weight each round to BF16's eight bits, which
//!   leaves the row nearer the f32 product than the gemv's.
//! - **Non-finite scales.** A NaN or infinite `d` makes its values NaN or infinite, so its row is
//!   never a finite number, as the gemv's.

use crate::cores::{half_to_f32, q3k_aux_scales, q3k_sub_scale};
use crate::iq::{IQ2XXS_TAB_WORDS, Iq2XxsTab, dp4_halves};
use crate::iq_sel::{Iq1M, Iq1S, Iq2S, Iq2Xs, Iq2Xxs, Iq3S, Iq3Xxs, Iq4Xs, Q2_0, Q2k, RawSb};
use crate::kquant::q8_0::q8_0_code;
use crate::tensor::DeviceTensor;
use crate::{GpuError, launch_u32};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::bf16x2::fma_bf16x2;
use cuda_device::convert::cvt_bf16x2_f32;
use cuda_device::prmt::prmt;
use cuda_device::vector::{U32x4, as_vectors};
use cuda_device::wmma::mma_m16n8k16_f32_bf16;
use cuda_device::{DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, thread};
use cuda_host::cuda_module;
use gguf::quant::GgmlType;
use model::arch::dspark::head_matrix;
use runtime::dspark::HeadMatrix;
use std::sync::Arc;

/// The most columns a launch takes: two tiles of eight.
pub const A16_COLS: usize = 16;
/// Threads of a block.
const THREADS: u32 = 256;
/// Rows of a block.
const ROWS: usize = 16;
/// f32 slots of a block's shared partials: a warp, a column tile, a lane and its four values.
const PART: usize = 8 * 2 * 32 * 4;

// The entries' launch attributes spell the block as a literal.
const _: () = assert!(THREADS == 256 && A16_COLS == ROWS);

/// What turns one half (16 values) of a decoded sub-block to BF16: a value is `code · s + c`.
#[derive(Clone, Copy)]
pub(crate) struct Half {
    /// The scale, twice.
    s: u32,
    /// The addend, twice.
    c: u32,
}

impl Half {
    /// The half of the scale `s` whose signed bytes [`signed_pair`] reads: the addend takes the
    /// 128 it lifts them by back out.
    #[inline(always)]
    fn signed(s: f32) -> Half {
        let c = -128.0 * s;
        Half {
            s: cvt_bf16x2_f32(s, s),
            c: cvt_bf16x2_f32(c, c),
        }
    }
}

/// Bytes `sel` picks of `word` (0 the low two, 1 the high two), a byte a halfword.
#[inline(always)]
fn halfwords(word: u32, sel: u32) -> u32 {
    prmt(word, 0, 0x4140 + 0x0202 * sel)
}

/// Two signed bytes, a halfword each in `h`, as BF16 values times the half's scale. The byte's low
/// seven bits under BF16's exponent of 128 are `128 + low` exactly; the addend is `−128 s` for a
/// byte of no sign bit and `−256 s` for one with it, one step of the exponent field, which the
/// sign bit's own place (bit 7 of a halfword) adds.
#[inline(always)]
fn signed_pair(h: u32, half: Half) -> u32 {
    let lifted = (h & 0x007f_007f) | 0x4300_4300;
    fma_bf16x2(lifted, half.s, half.c.wrapping_add(h & 0x0080_0080))
}

/// Two codes of two bits, a halfword each in `h`, as BF16 values `code · s + c`: the code's bytes
/// out of the four values' own.
#[inline(always)]
fn code_pair(h: u32, half: Half) -> u32 {
    // The BF16 of 0, 1, 2 and 3: 0x0000, 0x3f80, 0x4000, 0x4040.
    let at = ((h | (h >> 8)) & 0x0303) * 0x11;
    fma_bf16x2(prmt(0x4000_8000, 0x4040_3f00, 0x4040 + at), half.s, half.c)
}

/// A raw super-block whose values this module lays out in BF16.
pub(crate) trait A16Sb: RawSb {
    /// The two halves of a decoded sub-block, from its factors and `d`.
    fn halves(fac: Self::Fac, d: f32) -> [Half; 2];

    /// Two weight bytes, a halfword each, as BF16 values.
    #[inline(always)]
    fn pair(h: u32, half: Half) -> u32 {
        signed_pair(h, half)
    }
}

/// The types of one factor a sub-block.
macro_rules! one_factor {
    ($($ty:ident)*) => {
        $(
            impl A16Sb for $ty {
                #[inline(always)]
                fn halves(fac: i32, d: f32) -> [Half; 2] {
                    [Half::signed(d * fac as f32); 2]
                }
            }
        )*
    };
}

/// The types of a factor a 16-value half.
macro_rules! two_factors {
    ($($ty:ident)*) => {
        $(
            impl A16Sb for $ty {
                #[inline(always)]
                fn halves(fac: (i32, i32), d: f32) -> [Half; 2] {
                    [Half::signed(d * fac.0 as f32), Half::signed(d * fac.1 as f32)]
                }
            }
        )*
    };
}

one_factor!(Iq2Xxs Iq1S Iq3Xxs Iq3S Iq4Xs);
two_factors!(Iq2Xs Iq2S Iq1M Q3k);

impl A16Sb for Q2_0 {
    #[inline(always)]
    fn halves(_: (), d: f32) -> [Half; 2] {
        [Half::signed(d); 2]
    }
}

impl A16Sb for Q2k {
    #[inline(always)]
    fn halves(fac: Self::Fac, d: f32) -> [Half; 2] {
        let ((k0, k1), (m0, m1), dmin) = fac.parts();
        let half = |k: i32, m: i32| {
            let (s, c) = (d * k as f32, -(dmin * m as f32));
            Half {
                s: cvt_bf16x2_f32(s, s),
                c: cvt_bf16x2_f32(c, c),
            }
        };
        [half(k0, m0), half(k1, m1)]
    }

    #[inline(always)]
    fn pair(h: u32, half: Half) -> u32 {
        code_pair(h, half)
    }
}

/// Q3_K's super-block: 32 bytes of high bits, two runs of 32 bytes of two-bit codes (four
/// 32-value sub-blocks each), 12 bytes of scales and `d`.
pub(crate) struct Q3k;

/// Byte offsets inside [`Q3k`]'s super-block.
const Q3K_CODES: usize = 32;
const Q3K_SCALES: usize = 96;
const Q3K_D: usize = 108;

impl RawSb for Q3k {
    const BB: usize = 110;
    type Fac = (i32, i32);
    type Tab = ();
    /// The sub-block's eight words of codes and of high bits, the scale field's three and the word
    /// that holds `d`.
    type Raw = ([u32; 8], [u32; 8], [u32; 3], u32);

    #[inline(always)]
    fn load(w: &[u32], x: usize, ib: usize) -> Self::Raw {
        // SAFETY: the whole super-block lies inside the stream by this fn's contract, x is even,
        // and every window starts inside it: a high-bit window ends at byte x + 35 and a code
        // window at x + 99 at the latest, and the last scale window ends at most in the word that holds
        // byte x + 109, `d`'s own second byte.
        let win = |at: usize| unsafe {
            q8_0_code(
                *w.get_unchecked(at >> 2),
                *w.get_unchecked((at >> 2) + 1),
                8 * (at & 3) as u32,
            )
        };
        let codes = x + Q3K_CODES + 32 * (ib >> 2);
        let eight = |at: usize| {
            [
                win(at),
                win(at + 4),
                win(at + 8),
                win(at + 12),
                win(at + 16),
                win(at + 20),
                win(at + 24),
                win(at + 28),
            ]
        };
        let a = x + Q3K_SCALES;
        // SAFETY: x + Q3K_D + 1 is the super-block's last byte, and x even keeps both in one word.
        let dw = unsafe { *w.get_unchecked((x + Q3K_D) >> 2) };
        (eight(codes), eight(x), [win(a), win(a + 4), win(a + 8)], dw)
    }

    #[inline(always)]
    fn decode(raw: Self::Raw, x: usize, ib: usize, _: ()) -> ([u32; 8], (i32, i32), f32) {
        let (q, h, t, dw) = raw;
        let (field, high) = (2 * (ib & 3) as u32, ib as u32);
        // `code − 4 · (1 − high)` a byte, the bias keeping the subtract from borrowing.
        let word = |q: u32, h: u32| {
            (((q >> field) & 0x0303_0303) | 0x8080_8080)
                .wrapping_sub(((!h >> high) & 0x0101_0101) << 2)
                ^ 0x8080_8080
        };
        let wv = [
            word(q[0], h[0]),
            word(q[1], h[1]),
            word(q[2], h[2]),
            word(q[3], h[3]),
            word(q[4], h[4]),
            word(q[5], h[5]),
            word(q[6], h[6]),
            word(q[7], h[7]),
        ];
        let t = q3k_aux_scales(t[0], t[1], t[2]);
        (
            wv,
            (q3k_sub_scale(&t, 2 * ib), q3k_sub_scale(&t, 2 * ib + 1)),
            half_to_f32((dw >> (8 * ((x + Q3K_D) & 2) as u32)) as u16),
        )
    }

    #[inline(always)]
    fn dot(wv: &[u32; 8], fac: (i32, i32), xw: &[u32; 8]) -> i32 {
        let (s0, s1) = dp4_halves(wv, xw);
        fac.0 * s0 + fac.1 * s1
    }
}

/// The value of `W · x` this thread stores ([`store`] says which), of the block's rows `row0 ..
/// row0 + 16` over the `m` (1..=16) BF16 columns `xb`: the module doc's walk, the warps' partials
/// summed in warp order. 0 for a thread that stores none.
///
/// # Safety
///
/// `part` is this block's shared array of [`PART`] values, and all 256 threads of the block call
/// this with one `row0 < n_rows`; `w` holds `n_rows` rows of `n_sb` super-blocks of `D::BB` bytes,
/// `xb` `m` columns of `32 · n_sb` vectors of eight values; `tab` is `D`'s table, filled.
#[inline(always)]
unsafe fn reduce<D: A16Sb>(
    (w, n_rows, row0): (&[u32], usize, usize),
    xb: &[U32x4],
    (m, n_sb): (usize, usize),
    tab: D::Tab,
    part: *mut f32,
) -> f32 {
    let tid = thread::threadIdx_x() as usize;
    let (warp, lane) = (tid / 32, tid % 32);
    let (g, t) = (lane >> 2, lane & 3);
    let halves = 2 * n_sb;
    let two = m > 8;
    // Rows past n_rows read row0's bytes, columns past m column 0's: neither is stored.
    let (ra, rb) = (row0 + g, row0 + g + 8);
    let ra = if ra < n_rows { ra } else { row0 };
    let rb = if rb < n_rows { rb } else { row0 };
    let (c0, c1) = (if g < m { g } else { 0 }, if g + 8 < m { g + 8 } else { 0 });
    let row_bytes = D::BB * n_sb;
    let (at_a, at_b) = (ra * row_bytes, rb * row_bytes);
    let col = 32 * n_sb;
    let (x_a, x_b) = (c0 * col + 4 * t, c1 * col + 4 * t);
    let (mut acc0, mut acc1) = ([0.0f32; 4], [0.0f32; 4]);
    macro_rules! walk {
        ($two:literal) => {{
            let mut h = warp;
            while h < halves {
                let (sb, ib) = (h >> 1, 4 * (h & 1) + t);
                // ra, rb < n_rows and sb < n_sb: both super-blocks are inside the stream, at an even byte.
                let (wa, fa, da) = D::sub(w, at_a + D::BB * sb, ib, tab);
                let (wb, fb, db) = D::sub(w, at_b + D::BB * sb, ib, tab);
                let (ha, hb) = (D::halves(fa, da), D::halves(fb, db));
                // One 16-value half of the lane's sub-block: four products, two vectors of a column.
                macro_rules! half {
                    ($n:literal) => {{
                        // SAFETY: c0, c1 < m and 16 h + 4 t + 2 $n + 1 < 32 n_sb: inside a column.
                        let read = |at: usize| unsafe {
                            [
                                xb.get_unchecked(at + 16 * h + 2 * $n).0,
                                xb.get_unchecked(at + 16 * h + 2 * $n + 1).0,
                            ]
                        };
                        let x0 = read(x_a);
                        let x1 = if $two { read(x_b) } else { x0 };
                        macro_rules! product {
                            ($j:literal) => {{
                                const WORD: usize = 4 * $n + $j;
                                const AT: usize = 2 * ($j % 2);
                                let a = [
                                    D::pair(halfwords(wa[WORD], 0), ha[$n]),
                                    D::pair(halfwords(wb[WORD], 0), hb[$n]),
                                    D::pair(halfwords(wa[WORD], 1), ha[$n]),
                                    D::pair(halfwords(wb[WORD], 1), hb[$n]),
                                ];
                                // SAFETY: every lane of the warp runs this product with its own fragments.
                                acc0 = unsafe {
                                    mma_m16n8k16_f32_bf16(
                                        acc0,
                                        a,
                                        [x0[$j / 2][AT], x0[$j / 2][AT + 1]],
                                    )
                                };
                                if $two {
                                    // SAFETY: as the first tile's product, with the second's columns.
                                    acc1 = unsafe {
                                        mma_m16n8k16_f32_bf16(
                                            acc1,
                                            a,
                                            [x1[$j / 2][AT], x1[$j / 2][AT + 1]],
                                        )
                                    };
                                }
                            }};
                        }
                        product!(0);
                        product!(1);
                        product!(2);
                        product!(3);
                    }};
                }
                half!(0);
                half!(1);
                h += 8;
            }
        }};
    }
    if two {
        walk!(true);
    } else {
        walk!(false);
    }
    // SAFETY: the warp, the tile, the lane and the value name a slot below PART, one writer each.
    unsafe {
        let at = part.add((warp * 2 * 32 + lane) * 4);
        *at = acc0[0];
        *at.add(1) = acc0[1];
        *at.add(2) = acc0[2];
        *at.add(3) = acc0[3];
        if two {
            let at = part.add(((warp * 2 + 1) * 32 + lane) * 4);
            *at = acc1[0];
            *at.add(1) = acc1[1];
            *at.add(2) = acc1[2];
            *at.add(3) = acc1[3];
        }
    }
    thread::sync_threads();
    let (tile, (r, c)) = (tid >> 7, cell(tid));
    if (tile == 0 || two) && c < m && row0 + r < n_rows {
        let mut sum = 0.0f32;
        let mut v = 0;
        while v < 8 {
            // SAFETY: a slot below PART, written before the barrier.
            sum += unsafe { *part.add((v * 2 + tile) * 128 + (tid & 127)) };
            v += 1;
        }
        sum
    } else {
        0.0
    }
}

/// The row of its block and the column whose value thread `tid` sums: the place a product leaves
/// value `tid & 3` of lane `(tid >> 2) & 31` in column tile `tid >> 7`.
#[inline(always)]
fn cell(tid: usize) -> (usize, usize) {
    let (g, t, i) = ((tid >> 4) & 7, (tid >> 2) & 3, tid & 3);
    (g + 8 * (i >> 1), 8 * (tid >> 7) + 2 * t + (i & 1))
}

/// Thread `tid`'s value into `y`: `y[c · n_rows + r]`, or `y[r · m + c]` under `row_major`.
///
/// # Safety
///
/// `y.len() >= m · n_rows`, `m <= 16`, and `row0` is this block's alone.
#[inline(always)]
unsafe fn store(
    value: f32,
    (n_rows, row0, m): (usize, usize, usize),
    row_major: bool,
    y: &mut DisjointSlice<f32>,
) {
    let (r, c) = cell(thread::threadIdx_x() as usize);
    let r = row0 + r;
    if c < m && r < n_rows {
        let at = if row_major { r * m + c } else { c * n_rows + r };
        // SAFETY: c < m and r < n_rows bound the index, and one thread holds a cell.
        unsafe { *y.get_unchecked_mut(at) = value };
    }
}

/// The words of the BF16 pairs `xb`, which its writer stores in f32 slots.
#[inline(always)]
fn pair_words(xb: &[f32]) -> &[u32] {
    // SAFETY: u32 and f32 have one size and one alignment, and every bit pattern is a u32.
    unsafe { core::slice::from_raw_parts(xb.as_ptr().cast::<u32>(), xb.len()) }
}

/// The module and its launcher from one line a type: the entry, the `prepare_*` name the module
/// derives for it, and for a decoder that reads a shared table the table and its words.
macro_rules! raw_a16_module {
    ($(
        $Ty:ident $ggml:ident bb $bb:tt : $entry:ident, $prep:ident
        $( , table $Tab:ident $words:ident )? ;
    )*) => {
        $( const _: () = assert!(<$Ty as RawSb>::BB == $bb); )*

        #[allow(
            dead_code,
            reason = "#[cuda_module] derives an `_unchecked` launcher per entry that no caller uses"
        )]
        #[cuda_module]
        pub(crate) mod raw_a16_kernels {
            use super::*;

            $(
                /// `y = W · x` for a matrix of the line's type over `m` (1..=16) BF16 columns
                /// ([`reduce`]): 16 rows a block, token-major, or row-major where `row_major` is not 0.
                #[allow(
                    clippy::too_many_arguments,
                    reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
                )]
                #[kernel]
                #[launch_bounds(256, 2)]
                #[launch_contract(
                    domain = 1,
                    block = (256, 1, 1),
                    requires = (
                        4 * w.len() >= n_rows * $bb * n_sb,
                        xb.len() >= m * 128 * n_sb,
                        y.len() >= m * n_rows,
                        m >= 1,
                        m <= 16
                    )
                )]
                pub fn $entry(
                    w: &[u32],
                    xb: &[f32],
                    n_rows: u32,
                    m: u32,
                    n_sb: u32,
                    row_major: u32,
                    mut y: DisjointSlice<f32>,
                ) {
                    static mut PARTS: SharedArray<f32, PART> = SharedArray::UNINIT;
                    // SAFETY: PARTS is this block's own shared array.
                    let part = unsafe { SharedArray::as_raw_mut_ptr(&raw mut PARTS) };
                    let tab = ();
                    $(
                        static mut TAB: SharedArray<u32, $words> = SharedArray::UNINIT;
                        // SAFETY: TAB is this block's alone, and all 256 threads fill it before any return.
                        let tab: $Tab = unsafe {
                            let () = tab;
                            $Tab::fill(SharedArray::as_raw_mut_ptr(&raw mut TAB))
                        };
                    )?
                    let Some(xv) = as_vectors::<U32x4>(pair_words(xb)) else {
                        return;
                    };
                    let (n_rows, m, n_sb) = (n_rows as usize, m as usize, n_sb as usize);
                    let row0 = thread::blockIdx_x() as usize * ROWS;
                    if row0 >= n_rows {
                        return;
                    }
                    // SAFETY: the launch contract bounds w, xb and y, the return above row0, and
                    // every thread of the block shares both.
                    unsafe {
                        let v = reduce::<$Ty>((w, n_rows, row0), xv, (m, n_sb), tab, part);
                        store(v, (n_rows, row0, m), row_major != 0, &mut y);
                    }
                }
            )*
        }

        /// The types an entry reads, with the file bytes of a super-block.
        const TYPES: &[(GgmlType, usize)] = &[ $( (GgmlType::$ggml, $bb) ),* ];

        impl RawA16Kernels {
            /// The entry of `ty` over `grid` blocks; `None` where no line names the type.
            fn launch(
                &self,
                stream: &CudaStream,
                (ty, grid): (GgmlType, u32),
                (w, xb): (&DeviceTensor<u32>, &DeviceBuffer<f32>),
                (n_rows, m, n_sb): (u32, u32, u32),
                row_major: bool,
                y: &mut DeviceBuffer<f32>,
            ) -> Result<Option<()>, GpuError> {
                let cfg = LaunchConfig1D::new(grid, THREADS, 0);
                match ty {
                    $(
                        GgmlType::$ggml => {
                            let prep = self.module.$prep(cfg)?;
                            self.module.$entry(
                                stream,
                                &prep,
                                w.buf(),
                                xb,
                                n_rows,
                                m,
                                n_sb,
                                u32::from(row_major),
                                y,
                            )?;
                        }
                    )*
                    _ => return Ok(None),
                }
                Ok(Some(()))
            }
        }
    };
}

raw_a16_module! {
    Iq1S IQ1_S bb 50: iq1_s_a16, prepare_iq1_s_a16;
    Iq1M IQ1_M bb 56: iq1_m_a16, prepare_iq1_m_a16;
    Iq2Xxs IQ2_XXS bb 66: iq2_xxs_a16, prepare_iq2_xxs_a16, table Iq2XxsTab IQ2XXS_TAB_WORDS;
    Iq2Xs IQ2_XS bb 74: iq2_xs_a16, prepare_iq2_xs_a16;
    Iq2S IQ2_S bb 82: iq2_s_a16, prepare_iq2_s_a16;
    Iq3Xxs IQ3_XXS bb 98: iq3_xxs_a16, prepare_iq3_xxs_a16;
    Iq3S IQ3_S bb 110: iq3_s_a16, prepare_iq3_s_a16;
    Iq4Xs IQ4_XS bb 136: iq4_xs_a16, prepare_iq4_xs_a16;
    Q2k Q2_K bb 84: q2_k_a16, prepare_q2_k_a16;
    Q2_0 Q2_0 bb 72: q2_0_a16, prepare_q2_0_a16;
    Q3k Q3_K bb 110: q3_k_a16, prepare_q3_k_a16;
}

// A draft's plan names every type an entry reads as the low-bit head ([`head_matrix`]).
const _: () = {
    let mut i = 0;
    while i < TYPES.len() {
        assert!(
            matches!(head_matrix(TYPES[i].0), Some(HeadMatrix::LowBit)),
            "a type of raw_a16 the draft head's table does not name low-bit"
        );
        i += 1;
    }
};

/// The module's launcher.
pub struct RawA16Kernels {
    module: raw_a16_kernels::LoadedModule,
}

/// How a launch lays its rows out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum A16Order {
    /// `y[c · rows + r]`.
    TokenMajor,
    /// `y[r · m + c]`.
    RowMajor,
}

impl RawA16Kernels {
    /// Load the module into `ctx`. Load-time only.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<RawA16Kernels, GpuError> {
        // SAFETY: this package owns the embedded bundle; its launchers check their contracts.
        let module = unsafe { crate::shared_module!(raw_a16_kernels, ctx)? };
        Ok(RawA16Kernels { module })
    }

    /// Whether an entry reads rows of `k` values of type `ty`.
    #[must_use]
    pub fn takes(ty: GgmlType, k: usize) -> bool {
        k > 0 && k.is_multiple_of(256) && TYPES.iter().any(|t| t.0 == ty)
    }

    /// `y = W · x` for `w`, a matrix of `ty` in the file's own blocks, over the `m`
    /// (1..=[`A16_COLS`]) columns of `k` values `xb` holds as BF16 pairs (`k / 2` words a column),
    /// laid out as `order` says. Refused by name: a type or a width [`RawA16Kernels::takes`] does
    /// not hold, a row of another width, a column count out of range, and buffers too short.
    /// Asynchronous, allocation-free, capturable.
    pub fn enqueue(
        &self,
        stream: &CudaStream,
        (ty, w): (GgmlType, &DeviceTensor<u32>),
        xb: &DeviceBuffer<f32>,
        (m, k): (usize, usize),
        order: A16Order,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "RawA16Kernels::enqueue";
        let refused = || {
            GpuError::shape(
                WHAT,
                format!("{ty} rows of {k} values: no BF16 entry reads them"),
            )
        };
        if !Self::takes(ty, k) {
            return Err(refused());
        }
        crate::tensor::check_alignment::<U32x4, _>(WHAT, "xb", xb)?;
        let (rows, n_sb) = (w.rows(), k / 256);
        let bb = TYPES.iter().find(|t| t.0 == ty).map_or(0, |t| t.1);
        let bytes = rows * bb * n_sb;
        if rows == 0 || w.buf().len() * 4 < bytes {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{ty}: {rows} rows of {n_sb} super-blocks take {bytes} bytes; the matrix holds {}",
                    w.buf().len() * 4
                ),
            ));
        }
        if !(1..=A16_COLS).contains(&m) || xb.len() < m * k / 2 || y.len() < m * rows {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{m} columns (1..={A16_COLS}) of {} words and {rows} rows; got {} words and {} outputs",
                    k / 2,
                    xb.len(),
                    y.len()
                ),
            ));
        }
        let dims = (
            launch_u32(WHAT, "n_rows", rows)?,
            launch_u32(WHAT, "m", m)?,
            launch_u32(WHAT, "n_sb", n_sb)?,
        );
        let grid = launch_u32(WHAT, "grid", rows.div_ceil(ROWS))?;
        self.launch(
            stream,
            (ty, grid),
            (w, xb),
            dims,
            order == A16Order::RowMajor,
            y,
        )?
        .ok_or_else(refused)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flash::f32_to_f16_bits;
    use crate::test_gguf::Rng;

    /// `rows` random rows of `n_sb` super-blocks of `ty` with finite scales, and their values.
    fn random(
        ty: GgmlType,
        bb: usize,
        (rows, n_sb): (usize, usize),
        rng: &mut Rng,
    ) -> (Vec<u8>, Vec<f32>) {
        let mut raw: Vec<u8> = (0..rows * n_sb * bb)
            .map(|_| rng.below(256) as u8)
            .collect();
        let halves: &[usize] = match ty {
            GgmlType::Q3_K => &[108],
            GgmlType::Q2_K => &[80, 82],
            GgmlType::Q2_0 => &[0, 18, 36, 54],
            GgmlType::IQ1_M => &[],
            _ => &[0],
        };
        for sb in raw.chunks_exact_mut(bb) {
            for &at in halves {
                let d = f32_to_f16_bits(rng.uni(0.01, 0.25));
                sb[at..at + 2].copy_from_slice(&d.to_le_bytes());
            }
            if ty == GgmlType::IQ1_M {
                // The scale's four nibbles are the top ones of the last four halfwords.
                let d = f32_to_f16_bits(rng.uni(0.01, 0.25));
                for i in 0..4 {
                    let top = ((d >> (4 * i)) & 15) as u8;
                    sb[49 + 2 * i] = (sb[49 + 2 * i] & 15) | (top << 4);
                }
            }
        }
        let k = 256 * n_sb;
        let mut values = vec![0.0f32; rows * k];
        for (row, out) in raw.chunks_exact(n_sb * bb).zip(values.chunks_exact_mut(k)) {
            gguf::quant::dequant_row(ty, row, out).expect("a row of the type");
        }
        (raw, values)
    }

    /// Every entry against the f64 product of the file's values and the columns: within the BF16
    /// rounding of the weight, its scale and the column, at one and two column tiles, a last block of
    /// few rows, odd super-block counts and both layouts, which hold the same bits.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_raw_a16_is_the_f64_product_of_the_bf16_columns() {
        /// The largest distance the BF16 roundings leave, relative and rms over a launch.
        const BAND: f64 = 6e-3;
        let gpu = crate::Gpu::with_device(0).expect("a Gpu on device 0");
        let stream = gpu.stream();
        let kernels = RawA16Kernels::load(gpu.context()).expect("the BF16 entries");
        let pairs = crate::mxfp4::Nvfp4Kernels::load(gpu.context()).expect("the BF16 pairs");
        let mut rng = Rng(0x7a16_0b16);
        for &(ty, bb) in TYPES {
            for (rows, n_sb) in [(250, 26), (37, 3), (5, 1)] {
                let k = 256 * n_sb;
                let (raw, values) = random(ty, bb, (rows, n_sb), &mut rng);
                // The loader's layout: the rows' bytes end to end, a zero tail to a whole count a row.
                let len = runtime::words::stream_words(raw.len() as u64, rows as u64)
                    .expect("a stack's words") as usize;
                let mut words = vec![0u32; len];
                for (w, b) in words.iter_mut().zip(raw.chunks(4)) {
                    let mut le = [0u8; 4];
                    le[..b.len()].copy_from_slice(b);
                    *w = u32::from_le_bytes(le);
                }
                let w = DeviceTensor::upload(stream, &words, rows, len / rows).expect("matrix");
                for m in [1, 2, 8, 9, 16] {
                    let x: Vec<f32> = (0..m * k).map(|_| rng.uni(-3.0, 3.0)).collect();
                    let xd = DeviceBuffer::from_host(stream, &x).expect("columns");
                    let mut xb = DeviceBuffer::<f32>::zeroed(stream, m * k / 2).expect("pairs");
                    pairs
                        .enqueue_bf16_pairs(stream, &xd, m * k, gpu.unlabelled_sink(), &mut xb)
                        .expect("the BF16 pairs");
                    let run = |order| {
                        let nan = vec![f32::NAN; m * rows];
                        let mut y = DeviceBuffer::from_host(stream, &nan).expect("y");
                        kernels
                            .enqueue(stream, (ty, &w), &xb, (m, k), order, &mut y)
                            .expect("the entry");
                        y.to_host_vec(stream).expect("read y")
                    };
                    let (tokens, major) = (run(A16Order::TokenMajor), run(A16Order::RowMajor));
                    let (mut err, mut norm) = (0.0f64, 0.0f64);
                    for (c, col) in x.chunks_exact(k).enumerate() {
                        for (r, row) in values.chunks_exact(k).enumerate() {
                            let got = tokens[c * rows + r];
                            assert_eq!(
                                major[r * m + c].to_bits(),
                                got.to_bits(),
                                "{ty} k={k} m={m} row {r} column {c}: the layouts differ"
                            );
                            let want: f64 = (row.iter().zip(col))
                                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                                .sum();
                            err += (f64::from(got) - want).powi(2);
                            norm += want * want;
                        }
                    }
                    let rel = (err / norm).sqrt();
                    println!("{ty} rows={rows} k={k} m={m}: rel_rms {rel:.3e}");
                    assert!(rel < BAND, "{ty} rows={rows} k={k} m={m}: {rel:.3e}");
                }
            }
        }
    }

    /// A type or a width no entry reads is refused by name before a launch.
    #[test]
    fn the_entries_take_the_low_bit_types_at_whole_super_blocks() {
        for &(ty, _) in TYPES {
            assert!(RawA16Kernels::takes(ty, 6656) && RawA16Kernels::takes(ty, 256));
            assert!(!RawA16Kernels::takes(ty, 384) && !RawA16Kernels::takes(ty, 0));
        }
        for ty in [GgmlType::Q5_K, GgmlType::Q6_K, GgmlType::Q8_0] {
            assert!(!RawA16Kernels::takes(ty, 6656), "{ty}");
        }
    }
}
