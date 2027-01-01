//! Q8_0-weight and F32-weight gemv with f32 activations (package P3): the
//! two matmul sites whose weights are not K-quants. The attention `q_nope2`
//! site consumes the load-time Q8_0 requant of `wk_b` (32-value blocks), and
//! the MoE router `ffn_gate_inp` is F32. Both are precision-sensitive — a
//! flipped near-tie in the router's top-k changes the token — so activations
//! stay f32 here: the kernel dequantizes inline and accumulates in f32, and
//! the gate band is accordingly tighter than the q8_1-activation kernels'.
//!
//! Q8_0 device layout, fixed at load time (decision 4: format conversion is
//! load-time work):
//! - `qs`: row-major `u32` words, 8 words per 32-value block, code `j` in
//!   word `j/4`, byte `j%4` (little-endian), `k/4` words per row;
//! - `d`: row-major block scales, `k/32` per row, each the Q8_0 block's f16
//!   bits as the file stores them. A lane widens the scale it loads with the
//!   hardware convert (`flash::half_bits_to_f32`); widening f16 to f32 is
//!   exact, so the kernels multiply by the value the reference dequantizes
//!   with and do no f16 arithmetic.
//!
//! MXFP8 (`GgmlType::MXFP8`: OCP MX blocks of 32 F8_E4M3 values and one E8M0
//! scale) is read by the same walk ([`ByteBlocks`]) from two planes fixed at
//! load ([`e4m3_planes`]): `qs` the value bytes laid out as Q8_0's codes,
//! and `e` the blocks' scale bytes in row order, four to a u32 word,
//! `ceil(k/128)` words per row (`k` a multiple of 32). A byte's value is its E4M3
//! value and a block's scale `2^(E − 127)`, each exact in f32, so each term
//! is the reference's product. `mxfp8_gemv` and `mxfp8_gemv_mcol` are
//! `q8_0_gemv` and `q8_0_gemv_mcol` over those planes, under the same
//! numeric contract.
//!
//! FP8_B128 (`GgmlType::FP8_B128`: blocks of 128 F8_E4M3 values along the
//! row, each with an f32 scale) is held in the same two planes
//! ([`e4m3_planes`]), `e` holding each block's scale as its f32 bits, one
//! word a block, so a block's word is the word an MXFP8 plane keeps the
//! four scales of the same 128 values in ([`Fp8B128Bytes`]). A term is the
//! E4M3 value times the scale rounded once, the host's decode.
//! `fp8_b128_gemv`, `fp8_b128_gemv_mcol` and `fp8_b128_gemv_sel_f32` are the
//! MXFP8 entries and the Q8_0 expert select under that decode.
//!
//! MXFP6 (`GgmlType::MXFP6`) is E4M3 values whose codes take six bits, `qs`
//! three words for four and `e` MXFP8's: its entries are [`crate::mxfp6`]'s,
//! which [`Q8F32Kernels::enqueue_e4m3_gemv`] and
//! [`Q8F32Kernels::enqueue_mxfp8_gemv_ids`] launch for such a weight.
//!
//! BF16 (`DevWeight::Bf16`) is the file's words, two values a word, value
//! `2j` of a row in the low half of word `j`. `bf16_gemv` and `bf16_gemv_ids`
//! are `f32_gemv` with each value widened to f32 as it is read
//! ([`Bf16Words`]; the sixteen bits become the f32's high half, exact), and
//! `bf16_tile_gemm` is the F32 tile with each staged value widened the same
//! way (`crate::gemm`'s `Bf16Rows`): their outputs are bit for bit the F32
//! entries' over the widened values. A row of `k` a multiple of 256 whose words
//! and activation are 16-byte aligned is read on the vector walk instead
//! (`bf16_gemv_1col_vec`, `bf16_gemv_mcol_vec`, `bf16_gemv_ids_vec`;
//! `bf16_vec_walk` is the one owner of the choice): the
//! same terms in another order, so those outputs are within rounding of the F32
//! entries' and bit for bit each other's, and the tile stays on the F32 order. A
//! launch that reaches one of them with an activation of no 16-byte vector view
//! (the choice never sends one) raises [`FaultSite::VectorView`] and writes NaN.
//!
//! Numeric contract, every kernel here: one warp owns one output row, each lane
//! accumulates its share of the row sequentially, one f32 multiply-add per
//! term, and the 32 lane sums are then combined by the fixed five-step
//! butterfly (xor 16, 8, 4, 2, 1). A lane's share:
//! - F32: the row's 32-value chunks — value index `32·it + L` for lane L,
//!   chunks in increasing `it`, columns in increasing order;
//! - Q8_0 (`q8_0_gemv`, the single-column decode shape, and every column of
//!   the m-column entries): whole code words — words `L, L + 32, L + 64, …` of the row in
//!   increasing order, each word's four values in byte order.
//! - BF16 vector walk (the `_vec` entries above): step `s` of the row's `k / 256` takes the
//!   lane's eight consecutive values `256·s + 8·L + j`, `j` in increasing order, steps in
//!   increasing `s`, columns in increasing order.
//!
//! The combination tree is a function of (k, m) only — never of the data,
//! the row index, or the grid geometry. Output layout matches the K-quant
//! gemvs, `y[r·m + c]`; `bf16_gemv` and `q8_0_gemv_mcol` can write token-major instead
//! ([`GemvOut`]).
//!
//! `crate::gemm`'s F32 tile (`f32_tile_body`) is the F32 lane share for a
//! block that owns a tile of rows and columns instead of one row (the
//! routers' ubatch logits, the wide F32 products): every (row, column)
//! pair keeps the row walk's 32 lane sums, each taking the row walk's terms
//! in the row walk's order, and goes through the same butterfly, so a tile
//! writes the row walk's bits.
//!
//! `q8_0_gemv` takes one column only; the launcher sends a Q8_0 gemv of
//! `m > 1` columns to `q8_0_gemv_mcol`, where every lane owns the whole code
//! words it owns at `m = 1` and keeps one sum per column, so column c of an `m`-column
//! launch is bit for bit the `m = 1` launch of that column, and each weight
//! word is read once for all `m` columns. `q8_0_gemv_heads_mcol` is the same
//! body over per-head activation windows.
//!
//! `q8_0_gemv_sel_f32` is the expert-select form over a stack of experts in
//! the two planes: slot `s` dots the rows of expert `sel[s]` with activation
//! column `s / slots_per_col`, each row `q8_0_gemv`'s lane walk and
//! butterfly, so a slot's rows are bit for bit `q8_0_gemv` of that expert's
//! rows on that column. An id at or past the stack's experts raises
//! [`FaultSite::ExpertId`] and writes its slot's rows NaN; no slot is the
//! host's here.
//!
//! `q8_0_gemv_ids` and `q8_0_gemv_ids_mcol` are `q8_0_gemv` and
//! `q8_0_gemv_mcol` over a row list of one matrix, read in place: launch row
//! `i` is the matrix's row `ids[i]`, its sums that row's in the plain entry,
//! bit for bit, written row-major at row `i`. An id at or past the matrix's
//! rows raises [`FaultSite::TokenId`] and writes its row NaN.

use crate::GpuError;
use crate::autotune::{Mcol, McolSig, Picks};
use crate::cores::l2_prefetch;
use crate::fault::{FaultSink, FaultSite, LAYER_NONE};
use crate::flash::half_bits_to_f32;
use crate::gemm::{
    Bf16Rows, F32Cols, F32T_THREADS_U32, MMA_THREADS, STAGE_FLOATS, STAGES, bf16_mma_body,
    bf16_mma_launch, f32_tile_body, tile_launch,
};
use crate::launch_u32;
use crate::mxfp6::{self, Mxfp6Kernels};
use crate::planes::{self, Format};
use crate::tensor::{DeviceTensor, Window, WindowMut};
use crate::upload::pack_planes;
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::bf16x2::fma_bf16x2;
use cuda_device::convert::cvt_bf16x2_f32;
use cuda_device::float::add_rn_f32;
use cuda_device::prmt::prmt;
use cuda_device::vector::{F32x4, U32x4, as_vectors};
use cuda_device::wmma::mma_m16n8k16_f32_bf16;
use cuda_device::{
    DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, thread, warp,
};
use cuda_host::cuda_module;
use gguf::quant::GgmlType;
use std::sync::{Arc, OnceLock};

// --------------------------------------------------------------- cores
//
// Same standing as `crate::cores`: ordinary `#[inline(always)]` functions a
// per-op wrapper and a later fused kernel can both call. Slice arguments are
// the whole device buffer plus the row index — the verified core shape
// (`cores::q4k_a_chain` takes a buffer and a base), not a `DisjointSlice`.

/// The values an F32 row walk reads from a weight: an F32 weight's own, or
/// a BF16 weight's widened as they are read ([`Bf16Words`]). Either way the
/// walk multiplies by an f32 value, so a BF16 row is bit for bit the F32 row
/// of its widened values.
pub trait RowValues: Copy {
    /// Value `i` of the weight, its rows back to back.
    ///
    /// # Safety
    ///
    /// `i` is below the weight's value count.
    unsafe fn at(self, i: usize) -> f32;

    /// The [`LANE_UNROLL`] chunk values a lane reads at `at`, values
    /// `at + 32·j` for j = 0..8, each load issued before any value is made
    /// from one, so the loads are in flight together.
    ///
    /// # Safety
    ///
    /// `at + 224` is below the weight's value count.
    #[inline(always)]
    unsafe fn chunks8(self, at: usize) -> [f32; LANE_UNROLL] {
        // SAFETY: at + 32·j <= at + 224, below the value count by this fn's
        // contract.
        unsafe {
            [
                self.at(at),
                self.at(at + 32),
                self.at(at + 64),
                self.at(at + 96),
                self.at(at + 128),
                self.at(at + 160),
                self.at(at + 192),
                self.at(at + 224),
            ]
        }
    }

    /// [`RowValues::chunks8`] at [`LANE_UNROLL_W32`] chunks: values
    /// `at + 32·j` for j = 0..32.
    ///
    /// # Safety
    ///
    /// `at + 992` is below the weight's value count.
    #[inline(always)]
    unsafe fn chunks32(self, at: usize) -> [f32; LANE_UNROLL_W32] {
        // SAFETY: at + 32·j <= at + 992, below the value count by this fn's
        // contract.
        unsafe {
            [
                self.at(at),
                self.at(at + 32),
                self.at(at + 64),
                self.at(at + 96),
                self.at(at + 128),
                self.at(at + 160),
                self.at(at + 192),
                self.at(at + 224),
                self.at(at + 256),
                self.at(at + 288),
                self.at(at + 320),
                self.at(at + 352),
                self.at(at + 384),
                self.at(at + 416),
                self.at(at + 448),
                self.at(at + 480),
                self.at(at + 512),
                self.at(at + 544),
                self.at(at + 576),
                self.at(at + 608),
                self.at(at + 640),
                self.at(at + 672),
                self.at(at + 704),
                self.at(at + 736),
                self.at(at + 768),
                self.at(at + 800),
                self.at(at + 832),
                self.at(at + 864),
                self.at(at + 896),
                self.at(at + 928),
                self.at(at + 960),
                self.at(at + 992),
            ]
        }
    }
}

impl RowValues for &[f32] {
    #[inline(always)]
    unsafe fn at(self, i: usize) -> f32 {
        // SAFETY: i is below the slice's length by this fn's contract.
        unsafe { *self.get_unchecked(i) }
    }
}

/// A BF16 weight's words (`DevWeight::Bf16`): value `2j` in the low half of
/// word `j`, `2j + 1` in its high half.
#[derive(Clone, Copy)]
pub(crate) struct Bf16Words<'a>(pub &'a [u32]);

/// An NVFP4 weight's planes (`DevWeight::Nvfp4`): value `i` of the rows back to back is the
/// code's doubled E2M1 value times its sub-block's `ue4m3(d) / 2`, before the tensor's scale.
#[derive(Clone, Copy)]
pub(crate) struct Nvfp4Values<'a> {
    pub(crate) qs: &'a [u32],
    pub(crate) e: &'a [u32],
}

impl RowValues for Nvfp4Values<'_> {
    #[inline(always)]
    unsafe fn at(self, i: usize) -> f32 {
        let sub = i / 16;
        let off = i % 16;
        // SAFETY: i is inside the weight's logical span; two code words hold each sub-block.
        let q = unsafe { *self.qs.get_unchecked(sub * 2 + (off % 8) / 4) };
        // SAFETY: one scale word holds four sub-blocks inside the same logical span.
        let e = unsafe { *self.e.get_unchecked(sub / 4) };
        let (low, high) = crate::cores::table16_word(q, crate::mxfp4::E2M1);
        let codes = if off < 8 { low } else { high };
        let value = (codes >> (8 * (off % 4))) as u8 as i8 as f32;
        value * crate::mxfp4::ue4m3_half((e >> (8 * (sub % 4))) & 255)
    }
}

/// Code words of an NVFP4 row whose code, scale and activation loads
/// [`nvfp4_lane_partial_1col`] issues before its first multiply-add: a word
/// is ten registers of loaded data per lane (its codes, its scale word and
/// two activation quads).
const NV_WORD_UNROLL: usize = 4;
const _: () = assert!(NV_WORD_UNROLL == 4);

/// Word `w` of an NVFP4 row ([`Nvfp4Values`]' layout) as
/// [`nvfp4_lane_partial_1col`] reads it: the code word, its sub-block's
/// scale and the two activation quads its eight values meet. Word `w` holds
/// sub-block `w / 2`'s values `4·(w % 2) .. + 4` in its low nibbles and
/// `8 + 4·(w % 2) .. + 4` in its high ones, so its quads are `2w − w % 2`
/// and two past it.
///
/// # Safety
///
/// `w` is below the row's `k / 8` words, `wq` and `we` are the row's first
/// code and scale words, inside `qs` and `e` with the row's, and `xq` holds
/// the row's `k / 4` activation quads.
#[inline(always)]
unsafe fn nv_word(
    (qs, e, xq): (&[u32], &[u32], &[F32x4]),
    (wq, we): (usize, usize),
    w: usize,
) -> (u32, f32, F32x4, F32x4) {
    let quad = 2 * w - (w & 1);
    // SAFETY: word w is the row's, inside qs by this fn's contract.
    let q = unsafe { *qs.get_unchecked(wq + w) };
    // SAFETY: the scale word of word w's sub-block is the row's, inside e.
    let s = unsafe { *e.get_unchecked(we + w / 8) };
    // SAFETY: quad 2w - w % 2 < k / 4 holds the word's low values, inside xq.
    let lo = unsafe { *xq.get_unchecked(quad) };
    // SAFETY: quad + 2 < k / 4 holds the word's high values, inside xq.
    let hi = unsafe { *xq.get_unchecked(quad + 2) };
    let s = crate::mxfp4::ue4m3_half((s >> (8 * ((w / 2) % 4))) & 255);
    (q, s, lo, hi)
}

/// `f` plus the dot of one NVFP4 code word ([`nv_word`]) with its quads: each
/// of the eight decoded codes times the sub-block's scale, the weight
/// [`Nvfp4Values`] reads, against its activation, low nibbles first, in byte
/// order, one multiply-add a value. The scale meets the code before the
/// activation does, so a product is the weight's, finite wherever the
/// weight times the activation is.
#[inline(always)]
fn nv_word_dot(f: f32, (q, s, lo, hi): (u32, f32, F32x4, F32x4)) -> f32 {
    let (a, b) = crate::cores::table16_word(q, crate::mxfp4::E2M1);
    let v = |c: u32, i: u32| ((c >> (8 * i)) as u8 as i8 as f32) * s;
    let [x0, x1, x2, x3] = lo.to_array();
    let [x4, x5, x6, x7] = hi.to_array();
    f32_fold_values(
        f,
        |i| v(if i < 4 { a } else { b }, (i % 4) as u32),
        &[x0, x1, x2, x3, x4, x5, x6, x7],
    )
}

/// Lane `lane`'s partial sum for row `row` of an NVFP4 weight of `k` values
/// a row ([`Nvfp4Values`]' layout, `k` a multiple of 64) against one f32
/// activation column `x`: lane L owns whole code words, words `L, L + 32, …`
/// below `k / 8`, in increasing order ([`nv_word_dot`]), with
/// [`NV_WORD_UNROLL`] words' loads hoisted above their multiply-adds: the
/// Q8_0 single-column body's walk ([`blocks_lane_partial_1col`]) over the
/// FP4 words. Activations that are not 16-byte aligned use scalar loads
/// in the same word and value order.
///
/// # Safety
///
/// `qs` holds the row's `k / 8` code words and `e` its `k / 64` scale words
/// (`(row + 1)·k` values), `x.len() >= k`, `k` a positive multiple of 64,
/// `lane < 32`.
#[inline(always)]
unsafe fn nvfp4_lane_partial_1col(
    qs: &[u32],
    e: &[u32],
    x: &[f32],
    k: u32,
    row: usize,
    lane: usize,
) -> f32 {
    let (kk, words) = (k as usize, k as usize / 8);
    // SAFETY: x.len() >= k by the caller contract.
    let xr = unsafe { x.get_unchecked(..kk) };
    let Some(xq) = as_vectors::<F32x4>(xr) else {
        let values = Nvfp4Values { qs, e };
        let mut f = 0.0f32;
        let mut w = lane;
        while w < words {
            let first = 16 * (w / 2) + 4 * (w % 2);
            for off in 0..8 {
                let i = first + off + 4 * (off / 4);
                // SAFETY: w < k/8 puts i inside row, covered by both planes.
                let weight = unsafe { values.at(row * kk + i) };
                // SAFETY: i < kk == xr.len() by the word bound.
                let activation = unsafe { *xr.get_unchecked(i) };
                f = f32::mul_add(weight, activation, f);
            }
            w += 32;
        }
        return f;
    };
    let (planes, at) = ((qs, e, xq), (row * words, row * (kk / 64)));
    let mut f = 0.0f32;
    let mut w = lane;
    while w + 32 * (NV_WORD_UNROLL - 1) < words {
        // SAFETY: w + 96 < words, so word w is within the row.
        let a = unsafe { nv_word(planes, at, w) };
        // SAFETY: w + 96 < words, so word w + 32 is within the row.
        let b = unsafe { nv_word(planes, at, w + 32) };
        // SAFETY: w + 96 < words, so word w + 64 is within the row.
        let c = unsafe { nv_word(planes, at, w + 64) };
        // SAFETY: w + 96 < words is the loop guard.
        let d = unsafe { nv_word(planes, at, w + 96) };
        f = nv_word_dot(f, a);
        f = nv_word_dot(f, b);
        f = nv_word_dot(f, c);
        f = nv_word_dot(f, d);
        w += 32 * NV_WORD_UNROLL;
    }
    while w < words {
        // SAFETY: w < words by the loop guard.
        f = nv_word_dot(f, unsafe { nv_word(planes, at, w) });
        w += 32;
    }
    f
}

impl Bf16Words<'_> {
    /// The f32 of the BF16 value in half `odd` of word `w`: its sixteen bits
    /// as the f32's high half, exact.
    #[inline(always)]
    pub(crate) fn widen(w: u32, odd: bool) -> f32 {
        f32::from_bits(if odd { w & 0xFFFF_0000 } else { w << 16 })
    }
}

impl RowValues for Bf16Words<'_> {
    #[inline(always)]
    unsafe fn at(self, i: usize) -> f32 {
        // SAFETY: value i lies in word i / 2, inside the words because i is
        // below the weight's value count (this fn's contract).
        let w = unsafe { *self.0.get_unchecked(i >> 1) };
        Bf16Words::widen(w, i & 1 == 1)
    }

    // The chunks' words are loaded first and widened after: a widening
    // between two loads waits for the first load's word, so it would hold
    // the next load back and leave one in flight. Value `at + 32·j` is in
    // word `at / 2 + 16·j`, in the half `at`'s parity names.
    #[inline(always)]
    unsafe fn chunks8(self, at: usize) -> [f32; LANE_UNROLL] {
        let (w, odd) = (self.0, at & 1 == 1);
        let at = at >> 1;
        // SAFETY: word at + 16·j holds value 2·at + 32·j <= 2·at + 224,
        // below the value count by this fn's contract.
        let r = unsafe {
            [
                *w.get_unchecked(at),
                *w.get_unchecked(at + 16),
                *w.get_unchecked(at + 32),
                *w.get_unchecked(at + 48),
                *w.get_unchecked(at + 64),
                *w.get_unchecked(at + 80),
                *w.get_unchecked(at + 96),
                *w.get_unchecked(at + 112),
            ]
        };
        let v = |j: usize| Bf16Words::widen(r[j], odd);
        [v(0), v(1), v(2), v(3), v(4), v(5), v(6), v(7)]
    }

    #[inline(always)]
    unsafe fn chunks32(self, at: usize) -> [f32; LANE_UNROLL_W32] {
        let (w, odd) = (self.0, at & 1 == 1);
        let at = at >> 1;
        // SAFETY: word at + 16·j holds value 2·at + 32·j <= 2·at + 992,
        // below the value count by this fn's contract.
        let r = unsafe {
            [
                *w.get_unchecked(at),
                *w.get_unchecked(at + 16),
                *w.get_unchecked(at + 32),
                *w.get_unchecked(at + 48),
                *w.get_unchecked(at + 64),
                *w.get_unchecked(at + 80),
                *w.get_unchecked(at + 96),
                *w.get_unchecked(at + 112),
                *w.get_unchecked(at + 128),
                *w.get_unchecked(at + 144),
                *w.get_unchecked(at + 160),
                *w.get_unchecked(at + 176),
                *w.get_unchecked(at + 192),
                *w.get_unchecked(at + 208),
                *w.get_unchecked(at + 224),
                *w.get_unchecked(at + 240),
                *w.get_unchecked(at + 256),
                *w.get_unchecked(at + 272),
                *w.get_unchecked(at + 288),
                *w.get_unchecked(at + 304),
                *w.get_unchecked(at + 320),
                *w.get_unchecked(at + 336),
                *w.get_unchecked(at + 352),
                *w.get_unchecked(at + 368),
                *w.get_unchecked(at + 384),
                *w.get_unchecked(at + 400),
                *w.get_unchecked(at + 416),
                *w.get_unchecked(at + 432),
                *w.get_unchecked(at + 448),
                *w.get_unchecked(at + 464),
                *w.get_unchecked(at + 480),
                *w.get_unchecked(at + 496),
            ]
        };
        let v = |j: usize| Bf16Words::widen(r[j], odd);
        [
            v(0),
            v(1),
            v(2),
            v(3),
            v(4),
            v(5),
            v(6),
            v(7),
            v(8),
            v(9),
            v(10),
            v(11),
            v(12),
            v(13),
            v(14),
            v(15),
            v(16),
            v(17),
            v(18),
            v(19),
            v(20),
            v(21),
            v(22),
            v(23),
            v(24),
            v(25),
            v(26),
            v(27),
            v(28),
            v(29),
            v(30),
            v(31),
        ]
    }
}

/// Columns whose chunks a trip of [`f32_lane_partials_view`] holds at once.
const VIEW_COLS: usize = 4;

/// [`f32_lane_partials`]' walk on a strided view of `M` columns: row `row`
/// of `k` values of `w`, column `c` of `x` the `k` values at `x0 + c·x_col`;
/// `Σ_it fma(w[row·k + 32·it + lane], x[x0 + c·x_col + 32·it + lane])`,
/// accumulated sequentially in `it`. Columns past `M` stay 0.0.
///
/// A trip takes [`LANE_UNROLL`] chunks of the row and of the first
/// [`VIEW_COLS`] columns, every load before the first multiply-add, so a
/// lane waits for the row once a trip instead of once a chunk. The columns
/// past those load theirs behind the first ones' sums, against the row's
/// chunks the trip still holds: eight columns at once would hold 64 values of
/// `x`, and every launch of an entry takes the registers of its widest arm.
///
/// # Safety
///
/// `w` holds at least `(row + 1) * k` values, `x.len() >= x0 + (M − 1)·x_col
/// + k`, `k` a positive multiple of `32 * LANE_UNROLL` (the walk has no
/// tail), `M` in 1..=8, `lane < 32`.
#[inline(always)]
pub(crate) unsafe fn f32_lane_partials_view<W: RowValues, const M: usize>(
    w: W,
    x: &[f32],
    (k, row): (usize, usize),
    (x0, x_col): (usize, usize),
    lane: usize,
) -> [f32; 8] {
    let (mut a, mut b) = ([0.0f32; VIEW_COLS], [0.0f32; VIEW_COLS]);
    let w_row = row * k;
    let mut kk = lane;
    while kk < k {
        // The columns' loads stand before the row's: a BF16 word is widened
        // as soon as it is asked for, and a load written behind the widening
        // would wait for the word with it.
        // SAFETY: kk + 224 < k, a multiple of 256 (# Safety), so column c < M
        // reads below x0 + (M − 1)·x_col + k <= x.len().
        let xs = unsafe { view_chunks::<M, 0>(x, x0 + kk, x_col) };
        // SAFETY: w_row + kk + 224 < (row + 1)·k, inside w by the contract.
        let wv = unsafe { w.chunks8(w_row + kk) };
        a = view_fold::<M, 0>(a, &wv, &xs);
        if M > VIEW_COLS {
            // SAFETY: as the first columns'.
            let xs = unsafe { view_chunks::<M, VIEW_COLS>(x, x0 + kk, x_col) };
            b = view_fold::<M, VIEW_COLS>(b, &wv, &xs);
        }
        kk += 32 * LANE_UNROLL;
    }
    [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]
}

/// The [`LANE_UNROLL`] chunks at `at` of each of the columns `C0..C0 +
/// VIEW_COLS` of a view, column `c`'s at `at + c·x_col`; a column past `M`
/// loads nothing and reads 0.0.
///
/// # Safety
///
/// `at + c·x_col + 224 < x.len()` for every column `c < M` of the group.
#[inline(always)]
unsafe fn view_chunks<const M: usize, const C0: usize>(
    x: &[f32],
    at: usize,
    x_col: usize,
) -> [[f32; LANE_UNROLL]; VIEW_COLS] {
    let col = |c: usize| {
        if C0 + c < M {
            // SAFETY: column C0 + c < M, this fn's contract.
            unsafe { x.chunks8(at + (C0 + c) * x_col) }
        } else {
            [0.0; LANE_UNROLL]
        }
    };
    [col(0), col(1), col(2), col(3)]
}

/// The sums `f` of the columns `C0..C0 + VIEW_COLS` with a trip's products
/// added, each column's in increasing chunk order; a column past `M` keeps
/// its sum.
#[inline(always)]
fn view_fold<const M: usize, const C0: usize>(
    f: [f32; VIEW_COLS],
    w: &[f32; LANE_UNROLL],
    x: &[[f32; LANE_UNROLL]; VIEW_COLS],
) -> [f32; VIEW_COLS] {
    let col = |c: usize| {
        if C0 + c < M {
            f32_fold_values(f[c], |i| w[i], &x[c])
        } else {
            f[c]
        }
    };
    [col(0), col(1), col(2), col(3)]
}

/// Lane `lane`'s partial sums for one F32 row: `Σ_it fma(w[row·k + 32·it +
/// lane], x[c·k + 32·it + lane])`, accumulated sequentially in `it`.
/// Columns past `m_cols` stay 0.0.
///
/// # Safety
///
/// `w` holds at least `(row + 1) * k` values, `x.len() >= m_cols * k`, `k` a
/// positive multiple of 32, `m_cols` in 1..=8, `lane < 32`. The body reads
/// `w` and `x` unchecked within those bounds.
#[inline(always)]
pub(crate) unsafe fn f32_lane_partials<W: RowValues>(
    w: W,
    x: &[f32],
    k: u32,
    row: usize,
    m_cols: u32,
    lane: usize,
) -> [f32; 8] {
    // One column is the decode shape, and it gets a body of its own. See
    // `f32_lane_partial_1col`.
    if m_cols == 1 {
        // SAFETY: with m_cols 1 this function's safety contract is the
        // callee's.
        let f0 = unsafe { f32_lane_partial_1col(w, x, k, row, lane) };
        return [f0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    }
    let k = k as usize;
    let w_row = row * k;
    let iters = k >> 5;
    let m = m_cols as usize;
    let mut f0 = 0.0f32;
    let mut f1 = 0.0f32;
    let mut f2 = 0.0f32;
    let mut f3 = 0.0f32;
    let mut f4 = 0.0f32;
    let mut f5 = 0.0f32;
    let mut f6 = 0.0f32;
    let mut f7 = 0.0f32;
    let mut it = 0usize;
    // A trip takes [`LANE_UNROLL`] chunks: the row's words once for every
    // column, then the chunks of two columns at a time, both loaded before
    // the first of their multiply-adds, so a trip waits on one load round
    // trip per pair of columns instead of one per column and holds one
    // pair's chunks at a time. When `m_cols` is odd, the last pair's second
    // column reads column 0's chunks, which keeps the pair under one branch,
    // and its sum is reset before the tail. Each column still adds its
    // chunks in increasing `it`; the guarded walk below is the tail.
    let odd = |c: usize| if c < m { c * k } else { 0 };
    let (a3, a5, a7) = (odd(3), odd(5), odd(7));
    while it + LANE_UNROLL <= iters {
        let kk = it * 32 + lane;
        // SAFETY: w_row + kk + 224 < w_row + k, inside w: kk + 224 < k by
        // the loop guard (LANE_UNROLL = 8) and the safety contract.
        let wv = unsafe { w.chunks8(w_row + kk) };
        // SAFETY: kk + 224 < k <= x.len(), since m_cols >= 1.
        let x0 = unsafe { x.chunks8(kk) };
        // SAFETY: m_cols > 1 here, so k + kk + 224 < 2*k <= x.len().
        let x1 = unsafe { x.chunks8(k + kk) };
        f0 = f32_fold_values(f0, |i| wv[i], &x0);
        f1 = f32_fold_values(f1, |i| wv[i], &x1);
        if m_cols > 2 {
            // SAFETY: 2*k + kk + 224 < 3*k <= x.len(), since m_cols > 2.
            let x2 = unsafe { x.chunks8(2 * k + kk) };
            // SAFETY: a3 is 3*k when m_cols > 3 and 0 otherwise, so
            // a3 + kk + 224 < m_cols*k <= x.len().
            let x3 = unsafe { x.chunks8(a3 + kk) };
            f2 = f32_fold_values(f2, |i| wv[i], &x2);
            f3 = f32_fold_values(f3, |i| wv[i], &x3);
        }
        if m_cols > 4 {
            // SAFETY: 4*k + kk + 224 < 5*k <= x.len(), since m_cols > 4.
            let x4 = unsafe { x.chunks8(4 * k + kk) };
            // SAFETY: a5 is 5*k when m_cols > 5 and 0 otherwise; as for a3.
            let x5 = unsafe { x.chunks8(a5 + kk) };
            f4 = f32_fold_values(f4, |i| wv[i], &x4);
            f5 = f32_fold_values(f5, |i| wv[i], &x5);
        }
        if m_cols > 6 {
            // SAFETY: 6*k + kk + 224 < 7*k <= x.len(), since m_cols > 6.
            let x6 = unsafe { x.chunks8(6 * k + kk) };
            // SAFETY: a7 is 7*k when m_cols > 7 and 0 otherwise; as for a3.
            let x7 = unsafe { x.chunks8(a7 + kk) };
            f6 = f32_fold_values(f6, |i| wv[i], &x6);
            f7 = f32_fold_values(f7, |i| wv[i], &x7);
        }
        it += LANE_UNROLL;
    }
    let live = |c: usize, f: f32| if c < m { f } else { 0.0 };
    let (mut f3, mut f5, mut f7) = (live(3, f3), live(5, f5), live(7, f7));
    while it < iters {
        let kk = it * 32 + lane;
        // SAFETY: w_row + kk < (row + 1)·k, inside w by the safety contract.
        let wv = unsafe { w.at(w_row + kk) };
        // Column 0 (always active).
        // SAFETY: kk < k <= x.len() by the safety contract (m_cols >= 1).
        f0 = f32::mul_add(wv, unsafe { *x.get_unchecked(kk) }, f0);
        // Columns 1..7: one launch-uniform guard per column so the work
        // scales with m_cols; each guard makes the column's span live.
        if m_cols > 1 {
            // SAFETY: m_cols > 1 => x.len() >= 2*k > k + kk.
            f1 = f32::mul_add(wv, unsafe { *x.get_unchecked(k + kk) }, f1);
        }
        if m_cols > 2 {
            // SAFETY: m_cols > 2 => x.len() >= 3*k > 2*k + kk.
            f2 = f32::mul_add(wv, unsafe { *x.get_unchecked(2 * k + kk) }, f2);
        }
        if m_cols > 3 {
            // SAFETY: m_cols > 3 => x.len() >= 4*k > 3*k + kk.
            f3 = f32::mul_add(wv, unsafe { *x.get_unchecked(3 * k + kk) }, f3);
        }
        if m_cols > 4 {
            // SAFETY: m_cols > 4 => x.len() >= 5*k > 4*k + kk.
            f4 = f32::mul_add(wv, unsafe { *x.get_unchecked(4 * k + kk) }, f4);
        }
        if m_cols > 5 {
            // SAFETY: m_cols > 5 => x.len() >= 6*k > 5*k + kk.
            f5 = f32::mul_add(wv, unsafe { *x.get_unchecked(5 * k + kk) }, f5);
        }
        if m_cols > 6 {
            // SAFETY: m_cols > 6 => x.len() >= 7*k > 6*k + kk.
            f6 = f32::mul_add(wv, unsafe { *x.get_unchecked(6 * k + kk) }, f6);
        }
        if m_cols > 7 {
            // SAFETY: m_cols > 7 => x.len() >= 8*k > 7*k + kk.
            f7 = f32::mul_add(wv, unsafe { *x.get_unchecked(7 * k + kk) }, f7);
        }
        it += 1;
    }
    [f0, f1, f2, f3, f4, f5, f6, f7]
}

/// `f` with the [`LANE_UNROLL`] chunks of one column added in order:
/// `fma(w[i], x[at + 32·i], ·)` for i = 0..8, the column's loads issued
/// before the first multiply-add.
///
/// # Safety
///
/// `at + 224 < x.len()`.
#[inline(always)]
unsafe fn f32_fold_chunks(f: f32, w: &[f32; LANE_UNROLL], x: &[f32], at: usize) -> f32 {
    // SAFETY: at + 224 < x.len() by this fn's contract.
    let xv = unsafe { x.chunks8(at) };
    f32_fold_values(f, |i| w[i], &xv)
}

/// `f` with the [`LANE_UNROLL`] chunk products of one column added in
/// order: `fma(w[i], x[i], ·)` for i = 0..8.
#[inline(always)]
fn f32_fold_values(f: f32, w: impl Fn(usize) -> f32, x: &[f32; LANE_UNROLL]) -> f32 {
    let [x0, x1, x2, x3, x4, x5, x6, x7] = *x;
    let f = f32::mul_add(w(0), x0, f);
    let f = f32::mul_add(w(1), x1, f);
    let f = f32::mul_add(w(2), x2, f);
    let f = f32::mul_add(w(3), x3, f);
    let f = f32::mul_add(w(4), x4, f);
    let f = f32::mul_add(w(5), x5, f);
    let f = f32::mul_add(w(6), x6, f);
    f32::mul_add(w(7), x7, f)
}

/// Chunks whose loads the F32 single-column body issues before its first
/// multiply-add. The row walk is a dependent chain — each chunk's address is
/// known in advance but its multiply-add feeds the next — so with one chunk
/// in flight a lane pays one memory round trip per chunk and the row's cost
/// is the chunk count times that latency, whatever the grid geometry is.
/// Issuing this many loads first is what turns the walk into a bandwidth
/// problem; it does not touch the accumulation order. The body spells the
/// chunks out one by one, so the value is pinned to the width it is
/// written for. The Q8_0 single-column body walks whole words instead and
/// carries its own width, [`Q8_STEP_UNROLL`].
pub const LANE_UNROLL: usize = 8;
const _: () = assert!(LANE_UNROLL == 8);

/// Lane `lane`'s partial sum for one F32 row against a single activation
/// column: `Σ_it fma(w[row·k + 32·it + lane], x[32·it + lane])`, accumulated
/// sequentially in `it` — [`f32_lane_partials`]'s column 0, in the same order,
/// with [`LANE_UNROLL`] chunks' loads hoisted above the multiply-adds that
/// consume them.
///
/// # Safety
///
/// The safety contract of [`f32_lane_partials`] with `m_cols` 1: `w` holds at
/// least `(row + 1) * k` values, `x.len() >= k`, `k` a positive multiple of
/// 32, `lane < 32`. The body reads `w` and `x` unchecked within those bounds.
#[inline(always)]
pub unsafe fn f32_lane_partial_1col<W: RowValues>(
    w: W,
    x: &[f32],
    k: u32,
    row: usize,
    lane: usize,
) -> f32 {
    let k = k as usize;
    let w_row = row * k;
    let iters = k >> 5;
    let mut f = 0.0f32;
    let mut it = 0usize;
    // Every chunk is picked by a constant index, never by a loop: an array
    // whose element a loop selects is served from a local depot whatever the
    // loop unrolls to, and the round trip that costs is the thing this body
    // exists to avoid. [`f32_fold_chunks`] owns the chunk order.
    while it + LANE_UNROLL <= iters {
        let kk = it * 32 + lane;
        // SAFETY: w_row + kk + 224 < w_row + k, inside w: kk + 224 < k by
        // the loop guard (LANE_UNROLL = 8) and the caller contract.
        let wv = unsafe { w.chunks8(w_row + kk) };
        // SAFETY: kk + 224 < k <= x.len() by the loop guard and the caller
        // contract.
        f = unsafe { f32_fold_chunks(f, &wv, x, kk) };
        it += LANE_UNROLL;
    }
    while it < iters {
        let kk = it * 32 + lane;
        // SAFETY: kk < k by the loop guard, so both reads are inside
        // w[w_row .. w_row + k] and x[0 .. k] by the caller contract.
        let (wv, xv) = unsafe { (w.at(w_row + kk), *x.get_unchecked(kk)) };
        f = f32::mul_add(wv, xv, f);
        it += 1;
    }
    f
}

/// Chunks whose loads [`f32_lane_partial_1col_w32`] issues before its first
/// multiply-add: [`LANE_UNROLL`]'s reasoning at four times the width, for a
/// kernel whose grid holds too few warps to cover a memory round trip with
/// eight chunks each. It costs a register per loaded value, so it belongs
/// to entries that call the walk once per lane; the body spells the chunks
/// out as named scalars, so the value is pinned to the width it is written
/// for.
pub const LANE_UNROLL_W32: usize = 32;
const _: () = assert!(LANE_UNROLL_W32 == 32 && LANE_UNROLL_W32.is_multiple_of(LANE_UNROLL));

/// [`f32_lane_partial_1col`] with [`LANE_UNROLL_W32`] chunks' loads hoisted
/// above their multiply-adds instead of [`LANE_UNROLL`]: the same
/// `Σ_it fma(w[row·k + 32·it + lane], x[32·it + lane])`, accumulated
/// sequentially in `it`, so the result is that function's bit for bit. The
/// chunks past the last whole 32-chunk trip run through the 8-wide trip and
/// then one at a time, continuing the same sum in the same order. A BF16
/// weight's words ([`Bf16Words`]) give the F32 walk of its widened values.
///
/// # Safety
///
/// [`f32_lane_partial_1col`]'s contract: `w` holds at least `(row + 1) * k`
/// values, `x.len() >= k`, `k` a positive multiple of 32, `lane < 32`. The
/// body reads `w` and `x` unchecked within those bounds.
#[inline(always)]
pub unsafe fn f32_lane_partial_1col_w32<W: RowValues>(
    w: W,
    x: &[f32],
    k: u32,
    row: usize,
    lane: usize,
) -> f32 {
    let k = k as usize;
    let w_row = row * k;
    let iters = k >> 5;
    let mut f = 0.0f32;
    let mut it = 0usize;
    // Named scalars, not an array, for [`f32_lane_partial_1col`]'s reason.
    while it + LANE_UNROLL_W32 <= iters {
        let kk = it * 32 + lane;
        // SAFETY: kk + 992 < k by the loop guard (LANE_UNROLL_W32 = 32), so
        // every read is inside the row's values w_row .. w_row + k, which
        // the caller contract covers (w holds (row + 1)·k values).
        let [
            w0,
            w1,
            w2,
            w3,
            w4,
            w5,
            w6,
            w7,
            w8,
            w9,
            w10,
            w11,
            w12,
            w13,
            w14,
            w15,
            w16,
            w17,
            w18,
            w19,
            w20,
            w21,
            w22,
            w23,
            w24,
            w25,
            w26,
            w27,
            w28,
            w29,
            w30,
            w31,
        ] = unsafe { w.chunks32(w_row + kk) };
        // SAFETY: kk + 992 < k <= x.len() by the loop guard and the caller
        // contract.
        let [
            x0,
            x1,
            x2,
            x3,
            x4,
            x5,
            x6,
            x7,
            x8,
            x9,
            x10,
            x11,
            x12,
            x13,
            x14,
            x15,
            x16,
            x17,
            x18,
            x19,
            x20,
            x21,
            x22,
            x23,
            x24,
            x25,
            x26,
            x27,
            x28,
            x29,
            x30,
            x31,
        ] = unsafe { x.chunks32(kk) };
        f = f32::mul_add(w0, x0, f);
        f = f32::mul_add(w1, x1, f);
        f = f32::mul_add(w2, x2, f);
        f = f32::mul_add(w3, x3, f);
        f = f32::mul_add(w4, x4, f);
        f = f32::mul_add(w5, x5, f);
        f = f32::mul_add(w6, x6, f);
        f = f32::mul_add(w7, x7, f);
        f = f32::mul_add(w8, x8, f);
        f = f32::mul_add(w9, x9, f);
        f = f32::mul_add(w10, x10, f);
        f = f32::mul_add(w11, x11, f);
        f = f32::mul_add(w12, x12, f);
        f = f32::mul_add(w13, x13, f);
        f = f32::mul_add(w14, x14, f);
        f = f32::mul_add(w15, x15, f);
        f = f32::mul_add(w16, x16, f);
        f = f32::mul_add(w17, x17, f);
        f = f32::mul_add(w18, x18, f);
        f = f32::mul_add(w19, x19, f);
        f = f32::mul_add(w20, x20, f);
        f = f32::mul_add(w21, x21, f);
        f = f32::mul_add(w22, x22, f);
        f = f32::mul_add(w23, x23, f);
        f = f32::mul_add(w24, x24, f);
        f = f32::mul_add(w25, x25, f);
        f = f32::mul_add(w26, x26, f);
        f = f32::mul_add(w27, x27, f);
        f = f32::mul_add(w28, x28, f);
        f = f32::mul_add(w29, x29, f);
        f = f32::mul_add(w30, x30, f);
        f = f32::mul_add(w31, x31, f);
        it += LANE_UNROLL_W32;
    }
    while it + LANE_UNROLL <= iters {
        let kk = it * 32 + lane;
        // SAFETY: w_row + kk + 224 < w_row + k <= w.len(): kk + 224 < k by
        // the loop guard (LANE_UNROLL = 8) and the caller contract.
        let wv = unsafe { w.chunks8(w_row + kk) };
        // SAFETY: kk + 224 < k <= x.len() by the loop guard and the caller
        // contract.
        f = unsafe { f32_fold_chunks(f, &wv, x, kk) };
        it += LANE_UNROLL;
    }
    while it < iters {
        let kk = it * 32 + lane;
        // SAFETY: kk < k by the loop guard, so both reads are inside
        // w[w_row .. w_row + k] and x[0 .. k] by the caller contract.
        let (wv, xv) = unsafe { (w.at(w_row + kk), *x.get_unchecked(kk)) };
        f = f32::mul_add(wv, xv, f);
        it += 1;
    }
    f
}

/// Values one step of the single-column Q8_0 body covers: each of the 32
/// lanes takes one whole code word — four consecutive values of one block —
/// so a step is 32 consecutive words, 128 values, four blocks, and the warp's
/// code load in a step is one contiguous 128-byte line.
pub(crate) const Q8_STEP: usize = 128;

/// Steps whose code, scale and activation loads the single-column Q8_0 body
/// issues before its first multiply-add: the Q8_0 counterpart of
/// [`LANE_UNROLL`], counted in 128-value steps. A step is six registers of
/// loaded data per lane (a code word, a scale, four activations), so four
/// steps are 24, and the entry keeps four 256-thread blocks per SM. The body
/// spells the steps out as named scalars, so the value is pinned to the
/// width it is written for.
pub const Q8_STEP_UNROLL: usize = 4;
const _: () = assert!(Q8_STEP_UNROLL == 4);

/// A weight of 32-value blocks, one byte a value in the `qs` words and one
/// scale a block in a plane of its own, as the f32-activation walk reads it
/// ([`blocks_lane_partial_1col`], [`blocks_lane_partials_mcol`]): Q8_0
/// ([`Q8_0Bytes`]) and MXFP8 ([`Mxfp8Bytes`]), and MXFP6, whose words its
/// plane unpacks into ([`crate::mxfp6::Mxfp6Bytes`]).
pub(crate) trait ByteBlocks {
    /// One element of the scale plane.
    type Scale: Copy + Default;

    /// Code word `i` of the weight, its rows back to back: values `4i .. 4i +
    /// 4`, a byte a value. The plane's word `i` as it lies.
    ///
    /// # Safety
    ///
    /// Values `4i .. 4i + 4` lie inside the rows `qs` holds.
    #[inline(always)]
    unsafe fn word(qs: &[u32], i: usize) -> u32 {
        // SAFETY: a plane of a byte a value holds those values in word i (this
        // fn's contract).
        unsafe { *qs.get_unchecked(i) }
    }

    /// Whether a walk takes four steps' words by [`ByteBlocks::four`] rather
    /// than each by [`ByteBlocks::word`].
    const GROUPED: bool = false;

    /// Code words `i`, `i + 32`, `i + 64` and `i + 96`, `i` in the first 32 of
    /// 128.
    ///
    /// # Safety
    ///
    /// [`ByteBlocks::word`]'s, for each of the four.
    #[inline(always)]
    unsafe fn four(qs: &[u32], i: usize) -> [u32; 4] {
        // SAFETY: this fn's contract.
        unsafe {
            [
                Self::word(qs, i),
                Self::word(qs, i + 32),
                Self::word(qs, i + 64),
                Self::word(qs, i + 96),
            ]
        }
    }

    /// The value of the byte in the low eight bits of `q`, exact in f32.
    fn value(q: u32) -> f32;

    /// The values of the four bytes of `q`, low byte first: [`ByteBlocks::value`]
    /// of each.
    #[inline(always)]
    fn values(q: u32) -> [f32; 4] {
        [
            Self::value(q),
            Self::value(q >> 8),
            Self::value(q >> 16),
            Self::value(q >> 24),
        ]
    }

    /// The element of the scale plane `d` that holds block `b`'s scale, its
    /// blocks counted from the plane's first, the rows back to back: a plain
    /// load, widened by [`ByteBlocks::scale`] once the step's loads are out.
    ///
    /// # Safety
    ///
    /// Block `b`'s scale lies inside `d`.
    unsafe fn scale_at(d: &[Self::Scale], b: usize) -> Self::Scale;

    /// Block `b`'s scale from the element [`ByteBlocks::scale_at`] loaded.
    fn scale(at: Self::Scale, b: usize) -> f32;

    /// The blocks a row of `k` values takes in the scale plane, the stride
    /// from a row's first block to the next row's: its `k / 32` blocks.
    #[inline(always)]
    fn row_blocks(k: usize) -> usize {
        k >> 5
    }
}

/// Q8_0 in the q8f32 planes (module doc): a byte is a signed code, a block's
/// scale its f16 bits, widened by the hardware convert.
pub(crate) struct Q8_0Bytes;

impl ByteBlocks for Q8_0Bytes {
    type Scale = u16;

    #[inline(always)]
    fn value(q: u32) -> f32 {
        q as u8 as i8 as f32
    }

    #[inline(always)]
    unsafe fn scale_at(d: &[u16], b: usize) -> u16 {
        // SAFETY: block b's scale is inside d by this fn's contract.
        unsafe { *d.get_unchecked(b) }
    }

    #[inline(always)]
    fn scale(bits: u16, _: usize) -> f32 {
        half_bits_to_f32(bits)
    }
}

/// MXFP8 in its two planes (module doc, [`e4m3_planes`]): a byte is an
/// F8_E4M3 value, a block's scale its E8M0 byte, four to a word of the `e`
/// plane.
pub(crate) struct Mxfp8Bytes;

impl ByteBlocks for Mxfp8Bytes {
    type Scale = u32;

    /// F8_E4M3 (OCP E4M3FN): its magnitude twice the UE4M3 half
    /// ([`crate::mxfp4::ue4m3_half`], exact), its sign bit 7. The repack
    /// takes no NaN byte (0x7F, 0xFF).
    #[inline(always)]
    fn value(q: u32) -> f32 {
        let v = 2.0 * crate::mxfp4::ue4m3_half(q & 0x7F);
        f32::from_bits(v.to_bits() | ((q & 0x80) << 24))
    }

    /// Two bytes at a time by the hardware's E4M3 pair convert to f16, then
    /// widened to f32: both steps exact for every byte the repack takes, so
    /// each value is [`Mxfp8Bytes::value`]'s.
    #[cfg(bloomery_e4m3_cvt)]
    #[inline(always)]
    fn values(q: u32) -> [f32; 4] {
        use cuda_device::convert::{cvt_f32x2_f16x2, cvt_rn_f16x2_e4m3x2};
        let (v0, v1) = cvt_f32x2_f16x2(cvt_rn_f16x2_e4m3x2(q as u16));
        let (v2, v3) = cvt_f32x2_f16x2(cvt_rn_f16x2_e4m3x2((q >> 16) as u16));
        [v0, v1, v2, v3]
    }

    /// Word `b / 4`, which holds block `b`'s scale byte.
    #[inline(always)]
    unsafe fn scale_at(d: &[u32], b: usize) -> u32 {
        // SAFETY: word b / 4 holds block b's scale, inside d by this fn's
        // contract.
        unsafe { *d.get_unchecked(b >> 2) }
    }

    /// `2^(E − 127)` for the scale byte `E` of block `b`, byte `b % 4` of
    /// its word: the f32 whose exponent field is `E`, and at `E = 0` the
    /// subnormal `2^-127`. The repack takes no `E = 255` (E8M0's NaN).
    #[inline(always)]
    fn scale(word: u32, b: usize) -> f32 {
        let e = (word >> (8 * (b & 3))) & 0xFF;
        f32::from_bits(if e == 0 { 0x0040_0000 } else { e << 23 })
    }

    /// A row's whole scale words, four blocks a word ([`E4m3Scales::e_cols`]):
    /// a row whose blocks end inside a word starts the next row on the next.
    #[inline(always)]
    fn row_blocks(k: usize) -> usize {
        k.div_ceil(128) << 2
    }
}

/// FP8_B128 in its two planes (module doc, [`e4m3_planes`]): a byte is an
/// F8_E4M3 value as [`Mxfp8Bytes`] reads it, and the four 32-value blocks of
/// a 128-value block share its f32 scale, one word of the `e` plane.
pub(crate) struct Fp8B128Bytes;

impl ByteBlocks for Fp8B128Bytes {
    type Scale = u32;

    #[inline(always)]
    fn value(q: u32) -> f32 {
        Mxfp8Bytes::value(q)
    }

    #[inline(always)]
    fn values(q: u32) -> [f32; 4] {
        Mxfp8Bytes::values(q)
    }

    /// Word `b / 4`, the scale of the 128-value block that 32-value block `b`
    /// lies in: the word [`Mxfp8Bytes`] loads for block `b`.
    #[inline(always)]
    unsafe fn scale_at(d: &[u32], b: usize) -> u32 {
        // SAFETY: word b / 4 is inside d by this fn's contract.
        unsafe { Mxfp8Bytes::scale_at(d, b) }
    }

    /// The f32 whose bits the word holds. The repack takes no scale that is
    /// not finite.
    #[inline(always)]
    fn scale(word: u32, _: usize) -> f32 {
        f32::from_bits(word)
    }
}

/// [`blocks_lane_partial_1col`] for a Q8_0 row in the q8f32 planes.
///
/// # Safety
///
/// As [`blocks_lane_partial_1col`] under [`Q8_0Bytes`]: `d.len() >= (row +
/// 1) * k/32`.
#[inline(always)]
pub unsafe fn q8_0_lane_partial_1col(
    qs: &[u32],
    d: &[u16],
    x: &[f32],
    k: u32,
    row: usize,
    x0: usize,
    lane: usize,
) -> f32 {
    // SAFETY: this fn's contract is the body's under Q8_0Bytes.
    unsafe { blocks_lane_partial_1col::<Q8_0Bytes>(qs, d, x, k, row, x0, lane) }
}

/// [`blocks_lane_partials_mcol`] for a Q8_0 row in the q8f32 planes.
///
/// # Safety
///
/// As [`blocks_lane_partials_mcol`] under [`Q8_0Bytes`]: `d.len() >= (row +
/// 1) * k/32`.
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
)]
pub unsafe fn q8_0_lane_partials_mcol<const M: usize>(
    qs: &[u32],
    d: &[u16],
    x: &[f32],
    k: u32,
    row: usize,
    x0: usize,
    x_col: usize,
    lane: usize,
) -> [f32; 8] {
    // SAFETY: this fn's contract is the body's under Q8_0Bytes.
    unsafe { blocks_lane_partials_mcol::<Q8_0Bytes, M>(qs, d, x, k, row, x0, x_col, lane) }
}

/// The code bytes of a row a `_prefetch` gemv asks for. A row of 16,384 values asked for whole is
/// slower than one asked for not at all (every resident warp's row at once is more than L2 holds),
/// and so is one asked for this many bytes at a time from inside the walk
/// (`docs/perf-tried.md`).
const ASK: usize = 2048;

/// The code bytes of a row `q8_0_gemv_pair` asks for: a pair is matrices of few rows, whose rows
/// asked for at once fit L2, so a row of up to this many values is asked for whole.
const PAIR_ASK: usize = 8192;

/// The bytes a Q8_0 row's walk reads in each plane, `[(byte0, bytes); 2]` for
/// the codes `qs` and then the scales `d`: row `row` of `k` values holds `k`
/// code bytes from byte `row * k` of `qs` and `k / 32` scales (two bytes each)
/// from byte `row * k / 16` of `d`, every one of them read once
/// ([`blocks_lane_partial_1col`] under [`Q8_0Bytes`]). The
/// `_prefetch` gemvs' warps ask L2 for lines of these spans before the walk
/// ([`crate::cores::l2_prefetch`]): the scales whole, the codes' first [`ASK`] bytes.
#[inline(always)]
pub(crate) const fn q8_0_row_spans(row: usize, k: usize) -> [(usize, usize); 2] {
    [(row * k, k), (row * (k >> 4), k >> 4)]
}

/// Step `s` of lane `lane`'s walk: the lane's code word `qs[wq + 32s]`, the
/// scale of block `wd + 4s`, the block that word sits in
/// ([`ByteBlocks::scale`]), and the word's four activations, quad `lane +
/// 32s` of `xq`.
///
/// # Safety
///
/// Word `w = 32s + lane` of the row must exist, `w < k/4`, with `wq`, `wd`
/// and `xq` built as [`blocks_lane_partial_1col`] builds them under its
/// caller contract.
#[inline(always)]
unsafe fn block_step<F: ByteBlocks>(
    qs: &[u32],
    d: &[F::Scale],
    xq: &[F32x4],
    wq: usize,
    wd: usize,
    lane: usize,
    s: usize,
) -> (u32, f32, F32x4) {
    let b = wd + 4 * s;
    // SAFETY: w = 32s + lane < k/4 by this function's contract, so the code
    // word wq + 32s is below row*k/4 + k/4 <= qs.len(), its block b = wd + 4s
    // = row*F::row_blocks(k) + w/8 below row*F::row_blocks(k) + k/32, whose
    // scales d holds, and quad
    // w below k/4 = xq.len().
    let (q, at, v) = unsafe {
        (
            F::word(qs, wq + 32 * s),
            F::scale_at(d, b),
            *xq.get_unchecked(lane + 32 * s),
        )
    };
    (q, F::scale(at, b), v)
}

/// `f` plus one word's four terms, in byte order: `fma(v_j·d, x_j, f)` with
/// `v_j` the value of byte `j` of `q` ([`ByteBlocks::values`]) and `x_j` lane
/// `j` of `x`. The product `v_j·d` is exact in f32 for a Q8_0 block, and for
/// an MXFP8 one whose product is a normal f32, so each term rounds once.
#[inline(always)]
pub(crate) fn word_dot<F: ByteBlocks>(f: f32, q: u32, d: f32, x: F32x4) -> f32 {
    let [x0, x1, x2, x3] = x.to_array();
    let [v0, v1, v2, v3] = F::values(q);
    let f = f32::mul_add(d * v0, x0, f);
    let f = f32::mul_add(d * v1, x1, f);
    let f = f32::mul_add(d * v2, x2, f);
    f32::mul_add(d * v3, x3, f)
}

/// Lane `lane`'s partial sum for one row of 32-value byte blocks of format
/// `F` against a single activation column. The weight at value `kk` of `row`
/// is `v·d`, with `v` the value of the byte in word `qs[row·k/4 + kk/4]`,
/// byte `kk%4` ([`ByteBlocks::value`]), and `d` the scale of block
/// `row·F::row_blocks(k) + kk/32` ([`ByteBlocks::scale`]): the values the reference's
/// dequantizer produces. `x` is read from base `x0`, so a caller can dot
/// against a slice of a wider buffer without subslicing it. Lane L owns
/// whole code words — words `L, L + 32, L + 64, …` below `k/4`, word `w`
/// holding values `4w .. 4w + 3` — and accumulates
/// them in increasing order, each word's four values in byte order, one f32
/// multiply-add per term. [`Q8_STEP_UNROLL`] steps' loads are hoisted above
/// the multiply-adds that consume them; up to three leftover steps run as a
/// hoisted pair and a single, and a `k` that is not a multiple of 128 ends
/// with one word on each of the first `(k % 128) / 4` lanes. A row of at
/// most 128 values — one word per lane at most — skips that ladder: it is
/// the same single word, reached by one test instead of four. The
/// activations are read as one 16-byte quad per word when `x0` leaves them
/// 16-byte aligned, and as four scalars otherwise — the same values in the
/// same order, so the sum does not depend on which.
///
/// # Safety
///
/// `qs.len() >= (row + 1) * k/4`, `d` holds the scales of blocks below
/// `row * F::row_blocks(k) + k/32`, `x.len() >= x0 + k`, `k` a positive multiple of 32,
/// `lane < 32`. The body reads `qs`, `d` and `x` unchecked within those
/// bounds.
#[inline(always)]
pub(crate) unsafe fn blocks_lane_partial_1col<F: ByteBlocks>(
    qs: &[u32],
    d: &[F::Scale],
    x: &[f32],
    k: u32,
    row: usize,
    x0: usize,
    lane: usize,
) -> f32 {
    let k = k as usize;
    let words = k >> 2;
    let steps = k / Q8_STEP;
    // Step 0 of the lane's walk: its word and that word's scale; a step
    // moves both on by 32 words and 4 scales.
    let wq = row * words + lane;
    let wd = row * F::row_blocks(k) + (lane >> 3);
    // SAFETY: x0 + k <= x.len() by the caller contract.
    let xr = unsafe { x.get_unchecked(x0..x0 + k) };
    let mut f = 0.0f32;
    let Some(xq) = as_vectors::<F32x4>(xr) else {
        // Activations not 16-byte aligned at x0: the same walk, one word at a
        // time, through scalar reads.
        let mut w = lane;
        while w < words {
            let b = wd - (lane >> 3) + (w >> 3);
            // SAFETY: w < k/4 by the loop guard, so word row*k/4 + w, its
            // block row*F::row_blocks(k) + w/8 and values 4w .. 4w + 3 of xr are inside
            // qs, d and xr by the caller contract.
            let (q, at, xv) = unsafe {
                (
                    F::word(qs, wq - lane + w),
                    F::scale_at(d, b),
                    F32x4::new([
                        *xr.get_unchecked(4 * w),
                        *xr.get_unchecked(4 * w + 1),
                        *xr.get_unchecked(4 * w + 2),
                        *xr.get_unchecked(4 * w + 3),
                    ]),
                )
            };
            f = word_dot::<F>(f, q, F::scale(at, b), xv);
            w += 32;
        }
        return f;
    };
    // At most 128 values: at most one word per lane, step 0's — the word the
    // ladder below reaches through four tests, each its own branch region,
    // reached here through one.
    if words <= 32 {
        if lane < words {
            // SAFETY: lane < k/4 is the step helper's bound for step 0.
            let (q0, d0, v0) = unsafe { block_step::<F>(qs, d, xq, wq, wd, lane, 0) };
            f = word_dot::<F>(f, q0, d0, v0);
        }
        return f;
    }
    let mut s = 0usize;
    while s + Q8_STEP_UNROLL <= steps {
        // SAFETY: s + 4 <= steps by the loop guard, so steps s .. s + 3 are
        // whole: each lane's word in them is below 32 * steps <= k/4. A
        // grouped format's s is a multiple of four, as its rows are.
        let ((q0, d0, v0), (q1, d1, v1), (q2, d2, v2), (q3, d3, v3)) = unsafe {
            if F::GROUPED {
                let ((q0, d0), (q1, d1), (q2, d2), (q3, d3)) = group_code::<F>(qs, d, wq, wd, s);
                let v = |i: usize| *xq.get_unchecked(lane + 32 * (s + i));
                (
                    (q0, d0, v(0)),
                    (q1, d1, v(1)),
                    (q2, d2, v(2)),
                    (q3, d3, v(3)),
                )
            } else {
                (
                    block_step::<F>(qs, d, xq, wq, wd, lane, s),
                    block_step::<F>(qs, d, xq, wq, wd, lane, s + 1),
                    block_step::<F>(qs, d, xq, wq, wd, lane, s + 2),
                    block_step::<F>(qs, d, xq, wq, wd, lane, s + 3),
                )
            }
        };
        f = word_dot::<F>(f, q0, d0, v0);
        f = word_dot::<F>(f, q1, d1, v1);
        f = word_dot::<F>(f, q2, d2, v2);
        f = word_dot::<F>(f, q3, d3, v3);
        s += Q8_STEP_UNROLL;
    }
    if s + 2 <= steps {
        // SAFETY: s + 2 <= steps by the guard: both steps are whole.
        let ((q0, d0, v0), (q1, d1, v1)) = unsafe {
            (
                block_step::<F>(qs, d, xq, wq, wd, lane, s),
                block_step::<F>(qs, d, xq, wq, wd, lane, s + 1),
            )
        };
        f = word_dot::<F>(f, q0, d0, v0);
        f = word_dot::<F>(f, q1, d1, v1);
        s += 2;
    }
    if s < steps {
        // SAFETY: s < steps by the guard: the step is whole.
        let (q0, d0, v0) = unsafe { block_step::<F>(qs, d, xq, wq, wd, lane, s) };
        f = word_dot::<F>(f, q0, d0, v0);
    }
    if 32 * steps + lane < words {
        // SAFETY: the guard is the step helper's bound for step `steps`.
        let (q0, d0, v0) = unsafe { block_step::<F>(qs, d, xq, wq, wd, lane, steps) };
        f = word_dot::<F>(f, q0, d0, v0);
    }
    f
}

/// Step `s`'s code word and scale of lane `lane`'s walk — [`block_step`]
/// without the activations, for a body that reads several columns against
/// one word.
///
/// # Safety
///
/// As [`block_step`]: word `32s + lane` of the row exists, with `wq` and `wd`
/// built as [`blocks_lane_partials_mcol`] builds them.
#[inline(always)]
pub(crate) unsafe fn block_code<F: ByteBlocks>(
    qs: &[u32],
    d: &[F::Scale],
    wq: usize,
    wd: usize,
    s: usize,
) -> (u32, f32) {
    let b = wd + 4 * s;
    // SAFETY: word 32s + lane < k/4 by this function's contract, so the code
    // word wq + 32s is inside the row's k/4 words and its block wd + 4s
    // inside the row's k/32 scales, both inside qs and d by the caller
    // contract.
    let (q, at) = unsafe { (F::word(qs, wq + 32 * s), F::scale_at(d, b)) };
    (q, F::scale(at, b))
}

/// A step's code word and its block's scale.
type StepCode = (u32, f32);

/// Steps `s .. s + 4`'s code words and scales, four [`block_code`]s', for a
/// format whose words come four at a time ([`ByteBlocks::GROUPED`]).
///
/// # Safety
///
/// As [`block_code`] for each of the four steps, `s` a multiple of four and
/// the row's first word one of 128.
#[inline(always)]
unsafe fn group_code<F: ByteBlocks>(
    qs: &[u32],
    d: &[F::Scale],
    wq: usize,
    wd: usize,
    s: usize,
) -> (StepCode, StepCode, StepCode, StepCode) {
    let at = |i: usize| {
        let b = wd + 4 * (s + i);
        // SAFETY: block_code's bound for step s + i (this fn's contract).
        F::scale(unsafe { F::scale_at(d, b) }, b)
    };
    // SAFETY: block_code's bound for the four words (this fn's contract).
    let [q0, q1, q2, q3] = unsafe { F::four(qs, wq + 32 * s) };
    ((q0, at(0)), (q1, at(1)), (q2, at(2)), (q3, at(3)))
}

/// Lane `lane`'s partial sums for one row of format `F` against `M`
/// activation columns, column c read from base `x0 + c·x_col`. The lane's
/// share of the row is [`blocks_lane_partial_1col`]'s — whole code words `L, L + 32, …` in
/// increasing order, each word's four values in byte order — and each word is
/// loaded once and dotted against every column, one sum per column. Column
/// c's multiply-adds are therefore the single-column body's on column c's
/// activations, term for term and in the same order, and the partial it
/// returns is that body's bit for bit. Columns `M..8` stay 0.0.
///
/// [`Q8_STEP_UNROLL`] steps' code words and scales are loaded before the
/// first multiply-add that uses them; a column's four activation quads are
/// loaded next to its own multiply-adds, one column after another, so the
/// live set is the hoisted words plus one column's quads, not every column's.
/// Leftover whole steps run one at a time and a `k` that is not a multiple
/// of 128 ends with one word on each of the first `(k % 128) / 4` lanes. The
/// activations are read as quads when `x0` and `x_col` leave every column
/// 16-byte aligned, and as scalars otherwise — the same values in the same
/// order.
///
/// # Safety
///
/// `qs.len() >= (row + 1) * k/4`, `d` holds the scales of blocks below
/// `row * F::row_blocks(k) + k/32`, `x.len() >= x0 + (M - 1) * x_col + k`, `k` a positive
/// multiple of 32, `M` in 1..=8, `lane < 32`. The body reads `qs`, `d` and
/// `x` unchecked within those bounds.
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
)]
pub(crate) unsafe fn blocks_lane_partials_mcol<F: ByteBlocks, const M: usize>(
    qs: &[u32],
    d: &[F::Scale],
    x: &[f32],
    k: u32,
    row: usize,
    x0: usize,
    x_col: usize,
    lane: usize,
) -> [f32; 8] {
    const {
        assert!(M > 0);
        assert!(M <= 8);
    };
    let k = k as usize;
    let words = k >> 2;
    let steps = k / Q8_STEP;
    let wq = row * words + lane;
    let wd = row * F::row_blocks(k) + (lane >> 3);
    let span = (M - 1) * x_col + k;
    // SAFETY: x0 + (M-1)*x_col + k <= x.len() by the caller contract.
    let xr = unsafe { x.get_unchecked(x0..x0 + span) };
    let (mut f0, mut f1, mut f2, mut f3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut f4, mut f5, mut f6, mut f7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let Some(xq) = as_vectors::<F32x4>(xr) else {
        // Some column not 16-byte aligned: the same walk, one word at a
        // time, through scalar reads.
        let mut w = lane;
        while w < words {
            // SAFETY: w < k/4 by the loop guard: the code word row*k/4 + w
            // and its block row*F::row_blocks(k) + w/8 are inside qs and d.
            let (q, dv) =
                unsafe { block_code::<F>(qs, d, wq - lane + w, wd - (lane >> 3) + (w >> 3), 0) };
            macro_rules! col_scalar {
                ($f:ident, $c:literal) => {
                    if M > $c {
                        let b = $c * x_col + 4 * w;
                        // SAFETY: b + 3 < (M-1)*x_col + k = xr.len(), since
                        // $c <= M-1 and 4w + 3 < k.
                        let v = unsafe {
                            F32x4::new([
                                *xr.get_unchecked(b),
                                *xr.get_unchecked(b + 1),
                                *xr.get_unchecked(b + 2),
                                *xr.get_unchecked(b + 3),
                            ])
                        };
                        $f = word_dot::<F>($f, q, dv, v);
                    }
                };
            }
            col_scalar!(f0, 0);
            col_scalar!(f1, 1);
            col_scalar!(f2, 2);
            col_scalar!(f3, 3);
            col_scalar!(f4, 4);
            col_scalar!(f5, 5);
            col_scalar!(f6, 6);
            col_scalar!(f7, 7);
            w += 32;
        }
        return [f0, f1, f2, f3, f4, f5, f6, f7];
    };
    // Quads between one column's base and the next.
    let cq = x_col >> 2;
    let mut s = 0usize;
    while s + Q8_STEP_UNROLL <= steps {
        // SAFETY: s + 4 <= steps by the loop guard, so steps s .. s + 3 are
        // whole: each lane's word in them is below 32 * steps <= k/4.
        // A grouped format's s is a multiple of four, as its rows are.
        let ((q0, d0), (q1, d1), (q2, d2), (q3, d3)) = unsafe {
            if F::GROUPED {
                group_code::<F>(qs, d, wq, wd, s)
            } else {
                (
                    block_code::<F>(qs, d, wq, wd, s),
                    block_code::<F>(qs, d, wq, wd, s + 1),
                    block_code::<F>(qs, d, wq, wd, s + 2),
                    block_code::<F>(qs, d, wq, wd, s + 3),
                )
            }
        };
        let a = lane + 32 * s;
        macro_rules! col_trip {
            ($f:ident, $c:literal) => {
                if M > $c {
                    let b = $c * cq + a;
                    // SAFETY: quad a + 96 = word 32(s+3) + lane < k/4 of
                    // column $c <= M-1, whose quads start at $c*cq, all
                    // inside xq (xr.len()/4 = (M-1)*cq + k/4).
                    let (v0, v1, v2, v3) = unsafe {
                        (
                            *xq.get_unchecked(b),
                            *xq.get_unchecked(b + 32),
                            *xq.get_unchecked(b + 64),
                            *xq.get_unchecked(b + 96),
                        )
                    };
                    $f = word_dot::<F>($f, q0, d0, v0);
                    $f = word_dot::<F>($f, q1, d1, v1);
                    $f = word_dot::<F>($f, q2, d2, v2);
                    $f = word_dot::<F>($f, q3, d3, v3);
                }
            };
        }
        col_trip!(f0, 0);
        col_trip!(f1, 1);
        col_trip!(f2, 2);
        col_trip!(f3, 3);
        col_trip!(f4, 4);
        col_trip!(f5, 5);
        col_trip!(f6, 6);
        col_trip!(f7, 7);
        s += Q8_STEP_UNROLL;
    }
    // Whole steps left over, then the partial word: every lane's word of step
    // `steps` exists only when 32 * steps + lane < k/4.
    while s <= steps {
        if s == steps && 32 * steps + lane >= words {
            break;
        }
        // SAFETY: either s < steps (a whole step) or the guard above put
        // this lane's word of step `steps` below k/4.
        let (q0, d0) = unsafe { block_code::<F>(qs, d, wq, wd, s) };
        let a = lane + 32 * s;
        macro_rules! col_one {
            ($f:ident, $c:literal) => {
                if M > $c {
                    // SAFETY: quad a = word 32s + lane < k/4 of column $c <=
                    // M-1, inside xq as in the trip above.
                    let v0 = unsafe { *xq.get_unchecked($c * cq + a) };
                    $f = word_dot::<F>($f, q0, d0, v0);
                }
            };
        }
        col_one!(f0, 0);
        col_one!(f1, 1);
        col_one!(f2, 2);
        col_one!(f3, 3);
        col_one!(f4, 4);
        col_one!(f5, 5);
        col_one!(f6, 6);
        col_one!(f7, 7);
        s += 1;
    }
    [f0, f1, f2, f3, f4, f5, f6, f7]
}

/// [`blocks_lane_partials_mcol`] for a launch-uniform `m_cols`: the body
/// instantiated for that column count. `None` for an `m_cols` outside 1..=8,
/// which the launchers never send.
///
/// # Safety
///
/// As [`blocks_lane_partials_mcol`] with `M = m_cols`.
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
)]
pub(crate) unsafe fn blocks_lane_partials_m<F: ByteBlocks>(
    qs: &[u32],
    d: &[F::Scale],
    x: &[f32],
    k: u32,
    row: usize,
    x0: usize,
    x_col: usize,
    m_cols: u32,
    lane: usize,
) -> Option<[f32; 8]> {
    Some(match m_cols {
        1 => {
            // SAFETY: M = m_cols, so this fn's contract is the body's.
            unsafe { blocks_lane_partials_mcol::<F, 1>(qs, d, x, k, row, x0, x_col, lane) }
        }
        2 => {
            // SAFETY: M = m_cols, so this fn's contract is the body's.
            unsafe { blocks_lane_partials_mcol::<F, 2>(qs, d, x, k, row, x0, x_col, lane) }
        }
        3 => {
            // SAFETY: M = m_cols, so this fn's contract is the body's.
            unsafe { blocks_lane_partials_mcol::<F, 3>(qs, d, x, k, row, x0, x_col, lane) }
        }
        4 => {
            // SAFETY: M = m_cols, so this fn's contract is the body's.
            unsafe { blocks_lane_partials_mcol::<F, 4>(qs, d, x, k, row, x0, x_col, lane) }
        }
        5 => {
            // SAFETY: M = m_cols, so this fn's contract is the body's.
            unsafe { blocks_lane_partials_mcol::<F, 5>(qs, d, x, k, row, x0, x_col, lane) }
        }
        6 => {
            // SAFETY: M = m_cols, so this fn's contract is the body's.
            unsafe { blocks_lane_partials_mcol::<F, 6>(qs, d, x, k, row, x0, x_col, lane) }
        }
        7 => {
            // SAFETY: M = m_cols, so this fn's contract is the body's.
            unsafe { blocks_lane_partials_mcol::<F, 7>(qs, d, x, k, row, x0, x_col, lane) }
        }
        8 => {
            // SAFETY: M = m_cols, so this fn's contract is the body's.
            unsafe { blocks_lane_partials_mcol::<F, 8>(qs, d, x, k, row, x0, x_col, lane) }
        }
        _ => return None,
    })
}

/// The fewest columns [`blocks_gemv_mcol_staged`] takes. Fewer columns keep
/// [`blocks_lane_partials_mcol`]'s walk, which is as fast there on GB10.
pub(crate) const STAGED_COLS: usize = 4;

/// The most columns [`blocks_gemv_mcol_staged`] takes: a launch of more than
/// [`STAGED_COLS`] columns runs a stage of this many, its columns past the
/// launch's idle.
pub(crate) const STAGED_MAX_COLS: usize = 8;

/// The most columns [`Q8F32Kernels::enqueue_q8_0_gemv_wide`] takes: a DFlash2 block of 16 rows.
pub const WIDE_COLS: usize = 16;

/// The values every row's `k` is a multiple of for [`blocks_gemv_mcol_staged`].
pub(crate) const STAGED_K: usize = 512;

/// Values per step of the BF16 vector walk ([`bf16_vec_lane_partial_1col`],
/// [`bf16_vec_lane_partials`]): 32 lanes × 8 BF16 values (`U32x4`) = 256 values.
const BF16_VEC_STEP: usize = 256;

/// The alignment, in bytes, of the base of the words and of the activation the vector walk's
/// 16-byte loads (`U32x4`, `F32x4`) read.
const BF16_VEC_ALIGN: u64 = 16;

/// The site the `_vec` entries raise for an activation with no 16-byte vector view.
const VEC_VIEW_FAULT: FaultSite = FaultSite::VectorView;

/// Whether a BF16 gemv over rows of `k` values, the words at device address `w_addr` and the
/// activation at `x_addr`, reads them on the vector walk ([`bf16_vec_lane_partials`]) and not on
/// the F32 row walk ([`f32_lane_partials`] over [`Bf16Words`]): `k` a positive multiple of
/// [`BF16_VEC_STEP`] and both bases [`BF16_VEC_ALIGN`]-byte aligned. The one owner of the choice,
/// so the dispatch ([`Q8F32Kernels::enqueue_bf16_gemv`], [`Q8F32Kernels::enqueue_bf16_gemv_ids`])
/// and the entries that fold a BF16 gemv into their own launch (`norm_proj_bf16`, whose normed
/// row is a shared array, 16-byte aligned) walk a row in the same order and write the same bits.
pub(crate) fn bf16_vec_walk(k: usize, w_addr: u64, x_addr: u64) -> bool {
    k > 0
        && k.is_multiple_of(BF16_VEC_STEP)
        && w_addr.is_multiple_of(BF16_VEC_ALIGN)
        && x_addr.is_multiple_of(BF16_VEC_ALIGN)
}

#[inline(always)]
pub(crate) fn bf16_lo(word: u32) -> f32 {
    f32::from_bits(word << 16)
}

#[inline(always)]
pub(crate) fn bf16_hi(word: u32) -> f32 {
    f32::from_bits(word & 0xffff_0000)
}

/// Lane `lane`'s partial sum for one BF16 row against a single activation column on the vector
/// walk: step `s` of the row's `k / 256` takes the lane's eight values `256·s + 8·lane + j`
/// (one `U32x4` of words), `acc = fma(w_j, x_j, acc)` for j = 0..8 in order, sequentially in `s`.
/// What a fused entry folds in place of [`bf16_gemv_1col_vec`]'s launch: that kernel's body
/// written out, which stays its own text because moving it moves its PTX, so
/// `norm_proj_bf16`'s test holds the two equal bit for bit. `None` when `x` has no 16-byte
/// vector view (its base not 16-byte aligned).
///
/// # Safety
///
/// `w` holds at least `(row + 1) * k / 2` words and its base is 16-byte aligned, `x.len() >= k`,
/// `k` a positive multiple of [`BF16_VEC_STEP`], `lane < 32`. The body reads `w` unchecked within
/// those bounds.
#[inline(always)]
#[allow(
    clippy::question_mark,
    reason = "device code: the walk keeps the explicit early return the CUDA codegen lowers today; `?` goes through the Try trait"
)]
pub(crate) unsafe fn bf16_vec_lane_partial_1col(
    w: &[u32],
    x: &[f32],
    k: u32,
    row: usize,
    lane: usize,
) -> Option<f32> {
    let k = k as usize;
    let steps = k / BF16_VEC_STEP;
    // SAFETY: x.len() >= k by the caller contract.
    let xs = unsafe { x.get_unchecked(0..k) };
    let Some(xq) = as_vectors::<F32x4>(xs) else {
        return None;
    };
    let w_row = row * (k >> 1) + 4 * lane;
    let mut acc = 0.0f32;
    let mut s = 0usize;
    while s < steps {
        // SAFETY: row < the rows w holds, s < steps, w is 16-byte aligned and w_row + s*128 is
        // 4-word aligned.
        let ww = unsafe { (*w.as_ptr().add(w_row + s * 128).cast::<U32x4>()).0 };
        let xb = s * 64 + 2 * lane;
        // SAFETY: xb + 1 < k / 4 = xq.len().
        let xa = unsafe { xq.get_unchecked(xb).0 };
        // SAFETY: xb + 1 < k / 4 = xq.len().
        let xb_v = unsafe { xq.get_unchecked(xb + 1).0 };
        acc = bf16_lo(ww[0]).mul_add(xa[0], acc);
        acc = bf16_hi(ww[0]).mul_add(xa[1], acc);
        acc = bf16_lo(ww[1]).mul_add(xa[2], acc);
        acc = bf16_hi(ww[1]).mul_add(xa[3], acc);
        acc = bf16_lo(ww[2]).mul_add(xb_v[0], acc);
        acc = bf16_hi(ww[2]).mul_add(xb_v[1], acc);
        acc = bf16_lo(ww[3]).mul_add(xb_v[2], acc);
        acc = bf16_hi(ww[3]).mul_add(xb_v[3], acc);
        s += 1;
    }
    Some(acc)
}

/// Lane `lane`'s partial sums for one BF16 row on the vector walk over `m_cols` activation
/// columns (column `c` at `x[c·k ..]`): each column adds the lane's eight values of a step in the
/// order [`bf16_vec_lane_partial_1col`] does, sequentially in the step, so column `c` is that
/// function's partial on column `c` bit for bit. Columns past `m_cols` stay 0.0. What a fused
/// entry folds in place of [`bf16_gemv_mcol_vec`]'s launch (that kernel's body, as for the
/// one-column walk). `None` when `x` has no 16-byte vector view.
///
/// # Safety
///
/// [`bf16_vec_lane_partial_1col`]'s contract with `x.len() >= m_cols * k` and `m_cols` in 1..=8.
#[inline(always)]
#[allow(
    clippy::question_mark,
    reason = "device code: the walk keeps the explicit early return the CUDA codegen lowers today; `?` goes through the Try trait"
)]
pub(crate) unsafe fn bf16_vec_lane_partials(
    w: &[u32],
    x: &[f32],
    k: u32,
    row: usize,
    m_cols: u32,
    lane: usize,
) -> Option<[f32; 8]> {
    let k = k as usize;
    let m = m_cols as usize;
    let steps = k / BF16_VEC_STEP;
    let k_quads = k >> 2;
    // SAFETY: x.len() >= m * k by the caller contract.
    let xs = unsafe { x.get_unchecked(0..m * k) };
    let Some(xq) = as_vectors::<F32x4>(xs) else {
        return None;
    };
    let w_row = row * (k >> 1) + 4 * lane;
    let mut f = [0.0f32; 8];
    let mut s = 0usize;
    while s < steps {
        // SAFETY: row < the rows w holds, s < steps, w is 16-byte aligned and w_row + s*128 is
        // 4-word aligned.
        let ww = unsafe { (*w.as_ptr().add(w_row + s * 128).cast::<U32x4>()).0 };
        let xb = s * 64 + 2 * lane;
        let (v0, v1, v2, v3) = (
            bf16_lo(ww[0]),
            bf16_hi(ww[0]),
            bf16_lo(ww[1]),
            bf16_hi(ww[1]),
        );
        macro_rules! bf_half {
            ($off:expr, $a:expr, $b:expr, $c:expr, $d:expr) => {
                macro_rules! bf_col {
                    ($ci:literal) => {
                        if m > $ci {
                            // SAFETY: $ci < m, $off < k_quads.
                            let xv = unsafe { (*xq.get_unchecked($ci * k_quads + $off)).0 };
                            let mut acc = f[$ci];
                            acc = $a.mul_add(xv[0], acc);
                            acc = $b.mul_add(xv[1], acc);
                            acc = $c.mul_add(xv[2], acc);
                            acc = $d.mul_add(xv[3], acc);
                            f[$ci] = acc;
                        }
                    };
                }
                bf_col!(0);
                bf_col!(1);
                bf_col!(2);
                bf_col!(3);
                bf_col!(4);
                bf_col!(5);
                bf_col!(6);
                bf_col!(7);
            };
        }
        bf_half!(xb, v0, v1, v2, v3);
        let (v4, v5, v6, v7) = (
            bf16_lo(ww[2]),
            bf16_hi(ww[2]),
            bf16_lo(ww[3]),
            bf16_hi(ww[3]),
        );
        bf_half!(xb + 1, v4, v5, v6, v7);
        s += 1;
    }
    Some(f)
}

/// Shared f32 values of [`blocks_gemv_mcol_staged`]'s two stages of `cols`
/// columns: one step's 128 values of each column a stage.
pub(crate) const fn staged_shared(cols: usize) -> usize {
    2 * cols * Q8_STEP
}

/// The byte-plane gemv of a block of eight rows over `m` columns, `M` the
/// columns its stage holds (`m <= M`), warp `w` of block `b` owning row
/// `8b + w`, with each step's activations read once a block into shared
/// memory instead of once a row: [`blocks_lane_partials_mcol`]'s walk at
/// `m` columns. Before step `j`'s dots stage `j % 2` holds step `j`'s 128
/// values of every column. Thread `32c + q`, `c < m`, loads quad `q` of
/// column `c` of step `j + 1` before the dots and stores it into the other
/// stage after them, and one barrier a step orders those stores before step
/// `j + 1`'s reads and step `j`'s reads before the stage is refilled. Each
/// lane hoists [`Q8_STEP_UNROLL`] steps' code words as the unstaged walk
/// does. Column c's word dots are the m = 1 walk's on column c, term for
/// term and in the same order, so its sum is that walk's bit for bit; lane 0
/// stores it at `y[row · y_row + c · y_col]`.
///
/// # Safety
///
/// Every thread of the 256-wide block calls it converged; `1 <= m <= M <=
/// 8`, `m` the same in every thread; `sh` is the block's own
/// `staged_shared(M)` shared values, 16-byte aligned; `qs` holds `n_rows ·
/// k/4` words and `d` the scales of `n_rows · F::row_blocks(k)` blocks; `k` a positive
/// multiple of 512; `x` holds `m · k` values from a 16-byte aligned base;
/// every `row · y_row + c · y_col` for `row < n_rows`, `c < m` inside `y`, no
/// two the same.
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
)]
pub(crate) unsafe fn blocks_gemv_mcol_staged<F: ByteBlocks, const M: usize>(
    qs: &[u32],
    d: &[F::Scale],
    x: &[f32],
    n_rows: u32,
    k: u32,
    m: usize,
    y_row: u32,
    y_col: u32,
    y: &mut DisjointSlice<f32>,
    sh: *mut F32x4,
) {
    const { assert!(M >= 1 && M <= 8) };
    // Quads of one stage: one step's 128 values of each of the M columns.
    let stage_quads = M * Q8_STEP / 4;
    let k = k as usize;
    let steps = k / Q8_STEP;
    let tid = thread::threadIdx_x() as usize;
    let lane = warp::lane_id() as usize;
    let row = thread::blockIdx_x() as usize * 8 + tid / 32;
    // Warp-uniform: a warp past the last row loads and waits with the block
    // but walks no row.
    let live = row < n_rows as usize;
    let wq = row * (k >> 2) + lane;
    let wd = row * F::row_blocks(k) + (lane >> 3);
    // SAFETY: x.len() >= m·k by this fn's contract.
    let xs = unsafe { x.get_unchecked(0..m * k) };
    // The base is 16-byte aligned and m·k a multiple of 4 by this fn's
    // contract, so the view exists.
    let Some(xq) = as_vectors::<F32x4>(xs) else {
        return;
    };
    // Thread 32c + q, c < m, loads quad q of column c: step j's at src + 32j.
    let loads = tid < 32 * m;
    let src = (tid / 32) * (k >> 2) + tid % 32;
    if loads {
        // SAFETY: quad q < 32 of column c < m's step 0 is inside xq's m·k/4
        // quads.
        let first = unsafe { *xq.get_unchecked(src) };
        // SAFETY: slot tid < 32·m <= stage_quads of stage 0 is inside the
        // block's stage.
        unsafe { *sh.add(tid) = first };
    }
    thread::sync_threads();
    let mut f = [0.0f32; 8];
    // Column $c's dot of the already-scaled word values against its quad of the stage at slot $at.
    macro_rules! col {
        ($c:literal, $v:ident, $at:ident) => {
            if M > $c && m > $c {
                // SAFETY: slot $at + 32·$c of the step's stage is inside the
                // block's stage ($c < M); the barrier before the step ordered
                // its store.
                let [x0, x1, x2, x3] = (unsafe { *sh.add($at + 32 * $c) }).to_array();
                let mut acc = f[$c];
                acc = f32::mul_add($v[0], x0, acc);
                acc = f32::mul_add($v[1], x1, acc);
                acc = f32::mul_add($v[2], x2, acc);
                f[$c] = f32::mul_add($v[3], x3, acc);
            }
        };
    }
    let mut s = 0usize;
    while s < steps {
        macro_rules! code {
            ($i:literal) => {
                if live {
                    // SAFETY: s + $i < steps, since steps is a multiple of
                    // four: word 32(s + $i) + lane of the live row is below
                    // k/4, block_code's bound.
                    unsafe { block_code::<F>(qs, d, wq, wd, s + $i) }
                } else {
                    (0, 0.0)
                }
            };
        }
        let (w0, w1, w2, w3) = if F::GROUPED {
            if live {
                // SAFETY: as `code`, for the four steps from s, a multiple of
                // four; the row starts at a multiple of 128 words, since k is
                // one of 512 values.
                unsafe { group_code::<F>(qs, d, wq, wd, s) }
            } else {
                ((0, 0.0), (0, 0.0), (0, 0.0), (0, 0.0))
            }
        } else {
            (code!(0), code!(1), code!(2), code!(3))
        };
        macro_rules! step {
            ($i:literal, $w:ident) => {
                let j = s + $i;
                let more = loads && j + 1 < steps;
                let next = if more {
                    // SAFETY: step j + 1 < steps, so quad src + 32(j + 1) is
                    // inside column c's k/4 quads, inside xq.
                    unsafe { *xq.get_unchecked(src + 32 * (j + 1)) }
                } else {
                    F32x4::new([0.0; 4])
                };
                if live {
                    let (q, dv) = $w;
                    let [u0, u1, u2, u3] = F::values(q);
                    let wv = [dv * u0, dv * u1, dv * u2, dv * u3];
                    let at = (j & 1) * stage_quads + lane;
                    col!(0, wv, at);
                    col!(1, wv, at);
                    col!(2, wv, at);
                    col!(3, wv, at);
                    col!(4, wv, at);
                    col!(5, wv, at);
                    col!(6, wv, at);
                    col!(7, wv, at);
                }
                if more {
                    // SAFETY: slot tid < 32·m of stage (j + 1) % 2 is inside
                    // the block's stage; the barrier after step j - 1 ordered
                    // its last reads.
                    unsafe { *sh.add(((j + 1) & 1) * stage_quads + tid) = next };
                }
                thread::sync_threads();
            };
        }
        step!(0, w0);
        step!(1, w1);
        step!(2, w2);
        step!(3, w3);
        s += Q8_STEP_UNROLL;
    }
    if !live {
        return;
    }
    let sums = gemv_lane_sums(f, m as u32);
    if lane == 0 {
        // SAFETY: row < n_rows, so this row's m slots are inside y by this
        // fn's contract; lane 0 of the row's warp alone writes them.
        unsafe { store_sums(y, row * y_row as usize, y_col as usize, m, &sums) };
    }
}

/// # Safety
/// The caller validates both planes for F, ids for n_rows, x for k*m,
/// and y for n_rows*m. k is positive and m is in 1..=8.
#[inline(always)]
pub(crate) unsafe fn blocks_gemv_ids<F: ByteBlocks>(
    weight: (&[u32], &[F::Scale]),
    x: &[f32],
    map: (&[u32], u32, u32),
    shape: (u32, u32),
    fault: FaultSink,
    mut y: DisjointSlice<f32>,
) {
    let (qs, d) = weight;
    let (ids, n_rows, n_matrix) = map;
    let (k, m_cols) = shape;
    let t = thread::threadIdx_x() as usize;
    let row = thread::blockIdx_x() as usize * 8 + t / 32;
    if row >= n_rows as usize {
        return;
    }
    // SAFETY: row < n_rows <= ids.len() by the launch contract.
    let id = unsafe { *ids.get_unchecked(row) };
    let lane = warp::lane_id() as usize;
    if id >= n_matrix {
        if lane == 0 {
            fault.raise(FaultSite::TokenId);
            // SAFETY: the slots row*m_cols + c, c < m_cols <= 8, lie in
            // row*m_cols .. (row+1)*m_cols <= n_rows*m_cols <= y.len(), the
            // launch contract's bound; only lane 0 of the row's warp
            // writes them.
            unsafe {
                store_sums(
                    &mut y,
                    row * m_cols as usize,
                    1,
                    m_cols as usize,
                    &[f32::NAN; 8],
                );
            }
        }
        return;
    }
    // SAFETY: id < n_matrix puts the matrix row's words and scales inside
    // qs and d (the host-checked code and scale extents), and
    // column c at c*k with x.len() >= m_cols*k = (m_cols-1)*k + k; the
    // host passes k a positive multiple of 32.
    let f = if m_cols == 1 {
        // SAFETY: the validated row and planes cover this one input column.
        let f = unsafe { blocks_lane_partial_1col::<F>(qs, d, x, k, id as usize, 0, lane) };
        [f, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    } else {
        // SAFETY: the validated row and planes cover the m_cols input columns.
        let Some(f) = (unsafe {
            blocks_lane_partials_m::<F>(qs, d, x, k, id as usize, 0, k as usize, m_cols, lane)
        }) else {
            return;
        };
        f
    };
    let sums = gemv_lane_sums(f, m_cols);
    if lane == 0 {
        // SAFETY: the slots row*m_cols + c, c < m_cols <= 8, lie in
        // row*m_cols .. (row+1)*m_cols <= n_rows*m_cols <= y.len(), the
        // launch contract's bound; only lane 0 of the row's warp writes
        // them.
        unsafe { store_sums(&mut y, row * m_cols as usize, 1, m_cols as usize, &sums) };
    }
}

/// The row's m sums from the per-lane partials: the fixed five-step
/// butterfly per column (`warp::reduce_sum_f32`), columns past `m_cols`
/// left at 0.0. `m_cols` must be warp-uniform — a launch-wide constant in
/// every caller.
#[inline(always)]
pub(crate) fn gemv_lane_sums(f: [f32; 8], m_cols: u32) -> [f32; 8] {
    let s0 = warp::reduce_sum_f32(f[0]);
    if m_cols == 1 {
        return [s0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    }
    let s1 = warp::reduce_sum_f32(f[1]);
    let s2 = if m_cols > 2 {
        warp::reduce_sum_f32(f[2])
    } else {
        0.0
    };
    let s3 = if m_cols > 3 {
        warp::reduce_sum_f32(f[3])
    } else {
        0.0
    };
    let s4 = if m_cols > 4 {
        warp::reduce_sum_f32(f[4])
    } else {
        0.0
    };
    let s5 = if m_cols > 5 {
        warp::reduce_sum_f32(f[5])
    } else {
        0.0
    };
    let s6 = if m_cols > 6 {
        warp::reduce_sum_f32(f[6])
    } else {
        0.0
    };
    let s7 = if m_cols > 7 {
        warp::reduce_sum_f32(f[7])
    } else {
        0.0
    };
    [s0, s1, s2, s3, s4, s5, s6, s7]
}

/// Lane 0's store of a row's `m` sums: `y[base + c·stride] = sums[c]` for
/// `c < m`.
///
/// # Safety
///
/// `1 <= m <= 8`, every slot `base + c·stride` for `c < m` inside `y`, and no other
/// thread of the launch writes any of them.
#[inline(always)]
pub(crate) unsafe fn store_sums(
    y: &mut DisjointSlice<f32>,
    base: usize,
    stride: usize,
    m: usize,
    sums: &[f32; 8],
) {
    // One guarded store per column with a constant index: a loop over `c`
    // would index `sums` at run time and put it in a local depot.
    let [s0, s1, s2, s3, s4, s5, s6, s7] = *sums;
    // SAFETY: each store below is guarded by c < m, so its slot base +
    // c*stride is one this fn's contract puts inside y and gives to this
    // thread alone.
    unsafe {
        *y.get_unchecked_mut(base) = s0;
        if m > 1 {
            *y.get_unchecked_mut(base + stride) = s1;
        }
        if m > 2 {
            *y.get_unchecked_mut(base + 2 * stride) = s2;
        }
        if m > 3 {
            *y.get_unchecked_mut(base + 3 * stride) = s3;
        }
        if m > 4 {
            *y.get_unchecked_mut(base + 4 * stride) = s4;
        }
        if m > 5 {
            *y.get_unchecked_mut(base + 5 * stride) = s5;
        }
        if m > 6 {
            *y.get_unchecked_mut(base + 6 * stride) = s6;
        }
        if m > 7 {
            *y.get_unchecked_mut(base + 7 * stride) = s7;
        }
    }
}

/// The body of a byte-plane expert-select entry over format `F`: thread row
/// `row = slot · rows_per_expert + r` dots weight row `sel[slot] ·
/// rows_per_expert + r` of the stack with activation column `slot /
/// slots_per_col` through [`blocks_lane_partial_1col`] and the butterfly,
/// and lane 0 stores `y[row]`. The id load and its refusal are warp-uniform
/// (a warp's lanes share `row`): an id at or past `n_experts` raises
/// [`FaultSite::ExpertId`], reads no weight word and stores NaN.
///
/// # Safety
///
/// The entry's launch contract over its `n_slots` slots: `qs` and `d` hold
/// the words and block scales of `n_experts · rows_per_expert` rows of `k`
/// values, `k` a positive multiple of 32, `x.len() >= m_cols · k` with
/// `n_slots <= m_cols · slots_per_col`, `sel.len() >= n_slots`, `y.len() >=
/// n_slots · rows_per_expert`; `row < n_slots · rows_per_expert` is the
/// calling warp's row (one warp a row), all 32 lanes of the warp here.
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
)]
#[inline(always)]
unsafe fn blocks_gemv_sel_body<F: ByteBlocks>(
    qs: &[u32],
    d: &[F::Scale],
    x: &[f32],
    sel: &[u32],
    n_experts: u32,
    rows_per_expert: u32,
    slots_per_col: u32,
    k: u32,
    fault: FaultSink,
    row: usize,
    y: &mut DisjointSlice<f32>,
) {
    let rpe = rows_per_expert as usize;
    let slot = row / rpe;
    // SAFETY: slot < n_slots <= sel.len() by this fn's contract.
    let id = unsafe { *sel.get_unchecked(slot) };
    let lane = warp::lane_id() as usize;
    if id >= n_experts {
        if lane == 0 {
            fault.raise(FaultSite::ExpertId);
            // SAFETY: row < n_slots · rows_per_expert <= y.len(); lane 0
            // of the row's warp alone writes y[row].
            unsafe { *y.get_unchecked_mut(row) = f32::NAN };
        }
        return;
    }
    let row_abs = id as usize * rpe + row % rpe;
    let col = slot / slots_per_col as usize;
    // SAFETY: row_abs < n_experts · rows_per_expert puts the row's words and
    // scales inside qs and d, and col < m_cols (slot < n_slots <= m_cols ·
    // slots_per_col) puts the column's k values at col·k inside x.len() >=
    // m_cols·k, by this fn's contract.
    let f = unsafe { blocks_lane_partial_1col::<F>(qs, d, x, k, row_abs, col * k as usize, lane) };
    let s = warp::reduce_sum_f32(f);
    if lane == 0 {
        // SAFETY: row < n_slots · rows_per_expert <= y.len() by this fn's
        // contract; lane 0 of the row's warp alone writes y[row].
        unsafe { *y.get_unchecked_mut(row) = s };
    }
}

// -------------------------------------------------------------- kernels

/// Decode two signed `i8` bytes from halfword `h` (`0` = bytes 0..1, `1` = bytes 2..3)
/// of `word` directly to BF16x2 scaled by `scale_bf` with zero `i2f`/`cvt` ops:
/// `(128 + lo) + (-128 if >=0 else -256)` is bit-exact for all 256 `i8` values `-128..=127`.
#[inline(always)]
fn q8_pair_bf16(word: u32, h: u32, scale_bf: u32) -> u32 {
    let p = prmt(word, 0, 0x4140 + 0x0202 * h);
    let v = fma_bf16x2(
        (p & 0x007f_007f) | 0x4300_4300,
        0x3f80_3f80,
        (p & 0x0080_0080) | 0xc300_c300,
    );
    fma_bf16x2(v, scale_bf, 0x8000_8000)
}

/// One warp's walk of a Q8_0 by BF16 product on the tensor cores: sixteen rows, the lane's two
/// `ra` (of its row group `lane >> 2`) and `rb` (eight rows on), against the lane's activation
/// column `c0` and, with `TWO`, `c1`, over the 128-value steps `s0, s0 + ds, ..` below `end` of
/// the row's `n_blk / 4`. In a step the lane reads 16 of a row's code bytes at once (`t = lane & 3` its
/// quarter of a 64-byte half) and the 16 activations over them, so the walk's sums are the
/// tensor core's: `[ra·c(2t), ra·c(2t + 1), rb·c(2t), rb·c(2t + 1)]` of its columns' eight.
/// `LOOK` steps' loads are issued before the first of their products, so the warp waits for
/// memory once `LOOK` steps; the products' order, and so the sums' bits, do not depend on it.
/// With `WAIT` the lane waits for the grids its own depends on between the first steps' weights and their
/// activations ([`crate::cores::wait_for_last`]): a launch that starts while the one before it still
/// runs has its weights on the way when the activations are there. An entry that never starts so takes it without.
///
/// # Safety
/// Every lane of the warp calls it with its own `(ra, rb)`, `(c0, c1)` and `t`: `ra`, `rb` rows
/// of the planes of `n_blk` (a multiple of 4) blocks a row, `c0`, `c1` columns of `xv`'s
/// `4 * n_blk` vectors each, `t < 4`, `end <= n_blk / 4`, `ds > 0`.
#[inline(always)]
// PIN(2026-10-27): retain indexed ranges because CUDA unrolling needs range loops.
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
pub(crate) unsafe fn w8a16_walk<const TWO: bool, const LOOK: usize, const WAIT: bool>(
    (qv, d, xv): (&[U32x4], &[u16], &[U32x4]),
    (ra, rb): (usize, usize),
    (c0, c1): (usize, usize),
    (n_blk, t): (usize, usize),
    (s0, end, ds): (usize, usize, usize),
) -> ([f32; 4], [f32; 4]) {
    let col_vecs = 4 * n_blk;
    let (mut acc0, mut acc1) = ([0.0f32; 4], [0.0f32; 4]);
    let mut s = s0;
    while s < end {
        // The held steps' scales, code vectors and activation vectors, a step's two halves
        // each; a step past the row's last re-reads the first and multiplies nothing.
        let (mut da, mut db) = ([0u16; LOOK], [0u16; LOOK]);
        let (mut va, mut vb) = ([[[0u32; 4]; 2]; LOOK], [[[0u32; 4]; 2]; LOOK]);
        let (mut x0, mut x1) = ([[[0u32; 4]; 4]; LOOK], [[[0u32; 4]; 4]; LOOK]);
        for j in 0..LOOK {
            thread::__unroll_config::<0>();
            let sj = s + j * ds;
            let b = 4 * (if sj < end { sj } else { s }) + t;
            let (ia, ib) = (ra * n_blk + b, rb * n_blk + b);
            // SAFETY: ra, rb are rows of the planes and b < n_blk (this fn's contract).
            unsafe {
                da[j] = *d.get_unchecked(ia);
                db[j] = *d.get_unchecked(ib);
            }
            for h in 0..2 {
                thread::__unroll_config::<0>();
                // SAFETY: 2*ia + h, 2*ib + h < 2 * rows * n_blk vectors of codes.
                unsafe {
                    va[j][h] = qv.get_unchecked(2 * ia + h).0;
                    vb[j][h] = qv.get_unchecked(2 * ib + h).0;
                }
            }
        }
        if WAIT && s == s0 {
            // The loads above are of weights, which no launch writes.
            crate::cores::wait_for_last();
        }
        for j in 0..LOOK {
            thread::__unroll_config::<0>();
            let sj = s + j * ds;
            let b = 4 * (if sj < end { sj } else { s }) + t;
            for h in 0..4 {
                thread::__unroll_config::<0>();
                // SAFETY: c0, c1 are columns of xv and 4*b + h < 4*n_blk = col_vecs.
                unsafe {
                    x0[j][h] = xv.get_unchecked(c0 * col_vecs + 4 * b + h).0;
                    if TWO {
                        x1[j][h] = xv.get_unchecked(c1 * col_vecs + 4 * b + h).0;
                    }
                }
            }
        }
        for j in 0..LOOK {
            thread::__unroll_config::<0>();
            if j == 0 || s + j * ds < end {
                let (da, db) = (half_bits_to_f32(da[j]), half_bits_to_f32(db[j]));
                let sa = cvt_bf16x2_f32(da, da);
                let sb = cvt_bf16x2_f32(db, db);
                macro_rules! prod {
                    ($h:literal, $j:literal) => {{
                        const LO_W: usize = $j / 2;
                        const HI_W: usize = 2 + $j / 2;
                        const H: u32 = $j % 2;
                        let a = [
                            q8_pair_bf16(va[j][$h][LO_W], H, sa),
                            q8_pair_bf16(vb[j][$h][LO_W], H, sb),
                            q8_pair_bf16(va[j][$h][HI_W], H, sa),
                            q8_pair_bf16(vb[j][$h][HI_W], H, sb),
                        ];
                        let x = [x0[j][2 * $h][$j], x0[j][2 * $h + 1][$j]];
                        // SAFETY: every lane of the warp executes this MMA with its matched
                        // weight and activation fragments.
                        acc0 = unsafe { mma_m16n8k16_f32_bf16(acc0, a, x) };
                        if TWO {
                            let x = [x1[j][2 * $h][$j], x1[j][2 * $h + 1][$j]];
                            // SAFETY: every lane of the warp executes the second column
                            // tile's MMA with its matched fragments.
                            acc1 = unsafe { mma_m16n8k16_f32_bf16(acc1, a, x) };
                        }
                    }};
                }
                prod!(0, 0);
                prod!(0, 1);
                prod!(0, 2);
                prod!(0, 3);
                prod!(1, 0);
                prod!(1, 1);
                prod!(1, 2);
                prod!(1, 3);
            }
        }
        s += LOOK * ds;
    }
    (acc0, acc1)
}

/// A warp's weights of the first `LOOK` steps of [`w8a16_walk`], in registers: a kernel launched while the grid it depends on
/// still runs asks for them before it waits.
pub(crate) struct Held<const LOOK: usize> {
    da: [u16; LOOK],
    db: [u16; LOOK],
    va: [[[u32; 4]; 2]; LOOK],
    vb: [[[u32; 4]; 2]; LOOK],
}

impl<const LOOK: usize> Held<LOOK> {
    /// What a warp that walks no row holds.
    #[inline(always)]
    pub(crate) fn none() -> Held<LOOK> {
        Held {
            da: [0; LOOK],
            db: [0; LOOK],
            va: [[[0; 4]; 2]; LOOK],
            vb: [[[0; 4]; 2]; LOOK],
        }
    }
}

/// Issues the loads of [`Held`]: [`w8a16_walk`]'s arguments of the same names.
///
/// # Safety
/// As [`w8a16_walk`], and `s0 < end`: the first step runs whatever the bounds say.
#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes"
)]
pub(crate) unsafe fn w8a16_hold<const LOOK: usize>(
    (qv, d): (&[U32x4], &[u16]),
    (ra, rb): (usize, usize),
    (n_blk, t): (usize, usize),
    (s0, end, ds): (usize, usize, usize),
) -> Held<LOOK> {
    let mut h = Held {
        da: [0; LOOK],
        db: [0; LOOK],
        va: [[[0; 4]; 2]; LOOK],
        vb: [[[0; 4]; 2]; LOOK],
    };
    for j in 0..LOOK {
        thread::__unroll_config::<0>();
        let sj = s0 + j * ds;
        let b = 4 * (if sj < end { sj } else { s0 }) + t;
        let (ia, ib) = (ra * n_blk + b, rb * n_blk + b);
        // SAFETY: ra, rb are rows of the planes and b < n_blk (this fn's contract).
        unsafe {
            h.da[j] = *d.get_unchecked(ia);
            h.db[j] = *d.get_unchecked(ib);
        }
        for k in 0..2 {
            thread::__unroll_config::<0>();
            // SAFETY: 2*ia + k, 2*ib + k < 2 * rows * n_blk vectors of codes.
            unsafe {
                h.va[j][k] = qv.get_unchecked(2 * ia + k).0;
                h.vb[j][k] = qv.get_unchecked(2 * ib + k).0;
            }
        }
    }
    h
}

/// The most rows of a launch whose warps ask L2 for their rows first (`f32_gemv_mcol`): a fraction of the
/// warps a card holds at once.
const ASKED_ROWS: u32 = 512;

/// [`w8a16_walk`]'s products over held weights: the row's steps are the `LOOK` held ones at most.
///
/// # Safety
/// As [`w8a16_walk`], `h` this lane's [`w8a16_hold`] over the same steps, `s0 < end` and
/// `end <= s0 + LOOK * ds`.
#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes"
)]
pub(crate) unsafe fn w8a16_held<const LOOK: usize>(
    h: &Held<LOOK>,
    xv: &[U32x4],
    c0: usize,
    (n_blk, t): (usize, usize),
    (s0, end, ds): (usize, usize, usize),
) -> [f32; 4] {
    let mut acc = [0.0f32; 4];
    let mut x0 = [[[0u32; 4]; 4]; LOOK];
    for j in 0..LOOK {
        thread::__unroll_config::<0>();
        let sj = s0 + j * ds;
        let b = 4 * (if sj < end { sj } else { s0 }) + t;
        for k in 0..4 {
            thread::__unroll_config::<0>();
            // SAFETY: c0 is a column of xv and 4*b + k < 4*n_blk.
            x0[j][k] = unsafe { xv.get_unchecked(c0 * 4 * n_blk + 4 * b + k).0 };
        }
    }
    for j in 0..LOOK {
        thread::__unroll_config::<0>();
        if j == 0 || s0 + j * ds < end {
            let (da, db) = (half_bits_to_f32(h.da[j]), half_bits_to_f32(h.db[j]));
            let sa = cvt_bf16x2_f32(da, da);
            let sb = cvt_bf16x2_f32(db, db);
            macro_rules! prod {
                ($h:literal, $j:literal) => {{
                    const LO_W: usize = $j / 2;
                    const HI_W: usize = 2 + $j / 2;
                    const H: u32 = $j % 2;
                    let a = [
                        q8_pair_bf16(h.va[j][$h][LO_W], H, sa),
                        q8_pair_bf16(h.vb[j][$h][LO_W], H, sb),
                        q8_pair_bf16(h.va[j][$h][HI_W], H, sa),
                        q8_pair_bf16(h.vb[j][$h][HI_W], H, sb),
                    ];
                    let x = [x0[j][2 * $h][$j], x0[j][2 * $h + 1][$j]];
                    // SAFETY: every lane of the warp executes this MMA with its matched fragments.
                    acc = unsafe { mma_m16n8k16_f32_bf16(acc, a, x) };
                }};
            }
            prod!(0, 0);
            prod!(0, 1);
            prod!(0, 2);
            prod!(0, 3);
            prod!(1, 0);
            prod!(1, 1);
            prod!(1, 2);
            prod!(1, 3);
        }
    }
    acc
}

#[cuda_module]
mod q8f32_kernels {
    use super::*;

    /// F32 gemv, `y[r·m + c] = Σ_k w[r·k + k'] · x[c·k + k']`, M <= 8: one
    /// warp per row, 8 rows per 256-thread block, the K-quant gemvs'
    /// skeleton. The row guard is warp-uniform, so the cores' butterfly
    /// always sees a full warp. Summation order: the module doc's contract.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            w.len() >= n_rows * k,
            x.len() >= m_cols * k,
            y.len() >= n_rows * m_cols
        )
    )]
    pub fn f32_gemv(
        w: &[f32],
        x: &[f32],
        n_rows: u32,
        k: u32,
        m_cols: u32,
        mut y: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get() % 256;
        let row = (thread::index_1d().get() / 256) * 8 + t / 32;
        if row >= n_rows as usize {
            return;
        }
        let lane = warp::lane_id() as usize;
        // SAFETY: row < n_rows, so w.len() >= n_rows·k >= (row + 1)·k, and
        // x.len() >= m_cols·k, by the launch contract; the launcher passes k
        // a positive multiple of 32 and m_cols in 1..=8
        // (`check_gemv_geometry`); lane < 32.
        let partials = unsafe { f32_lane_partials(w, x, k, row, m_cols, lane) };
        let sums = gemv_lane_sums(partials, m_cols);
        if lane == 0 {
            // SAFETY: the slots row*m_cols + c, c < m_cols <= 8, lie in
            // row*m_cols .. (row+1)*m_cols <= n_rows*m_cols <= y.len(), the
            // launch contract's bound; only lane 0 of the row's warp writes
            // them.
            unsafe { store_sums(&mut y, row * m_cols as usize, 1, m_cols as usize, &sums) };
        }
    }

    /// `f32_gemv` in `bf16_gemv`'s output layout: row r's column c lands at
    /// `y[r*y_row + c*y_col]`, the host picking (m_cols, 1) for row-major or
    /// (1, n_rows) for token-major, with one writer per slot. One warp per row,
    /// 8 rows per 256-thread block, [`f32_lane_partials`]' lane walk and
    /// `gemv_lane_sums`' butterfly: every output bit for bit `f32_gemv`'s on its
    /// row and column, so the F32 tile's (`f32_tile_gemm`) too. `k` a positive
    /// multiple of 32 (host-checked). A warp of a launch of at most
    /// [`ASKED_ROWS`] rows asks L2 for its whole row first (`l2_prefetch`): so
    /// few warps leave the card's memory idle between one pass of their walk and
    /// the next, where more keep it busy themselves.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            w.len() >= n_rows * k,
            x.len() >= m_cols * k,
            y.len() >= (n_rows - 1) * y_row + (m_cols - 1) * y_col + 1
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the flat arguments (rust-quality R8)"
    )]
    pub fn f32_gemv_mcol(
        w: &[f32],
        x: &[f32],
        n_rows: u32,
        k: u32,
        m_cols: u32,
        y_row: u32,
        y_col: u32,
        mut y: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get() % 256;
        let row = (thread::index_1d().get() / 256) * 8 + t / 32;
        if row >= n_rows as usize {
            return;
        }
        let lane = warp::lane_id() as usize;
        if n_rows <= ASKED_ROWS {
            // The walk below waits for a trip to DRAM a pass; behind this one,
            // for the first alone.
            let row_bytes = k as usize * size_of::<f32>();
            l2_prefetch(w, row * row_bytes, row_bytes, lane);
        }
        // SAFETY: row < n_rows, so w.len() >= n_rows·k >= (row + 1)·k, and
        // x.len() >= m_cols·k, by the launch contract; the launcher passes k a
        // positive multiple of 32 and m_cols in 1..=8 (`check_gemv_geometry`);
        // lane < 32.
        let partials = unsafe { f32_lane_partials(w, x, k, row, m_cols, lane) };
        let sums = gemv_lane_sums(partials, m_cols);
        if lane == 0 {
            // SAFETY: the slots row*y_row + c*y_col, c < m_cols <= 8, lie at or
            // below (n_rows-1)*y_row + (m_cols-1)*y_col < y.len() by the launch
            // contract, and the host's layout gives each to this row's lane 0
            // alone.
            unsafe {
                store_sums(
                    &mut y,
                    row * y_row as usize,
                    y_col as usize,
                    m_cols as usize,
                    &sums,
                );
            }
        }
    }

    /// `f32_gemv` over a BF16 weight's words (`w` two values a word, the
    /// module doc's BF16 layout), each value widened as it is read
    /// ([`Bf16Words`]): every output bit for bit `f32_gemv`'s over the widened
    /// rows. `k` a positive multiple of 32 (host-checked). Row r's column c
    /// lands at `y[r*y_row + c*y_col]`; the host picks (m_cols, 1) for
    /// row-major or (1, n_rows) for token-major, with one writer per slot.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            2 * w.len() >= n_rows * k,
            x.len() >= m_cols * k,
            y.len() >= (n_rows - 1) * y_row + (m_cols - 1) * y_col + 1
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the flat arguments (rust-quality R8)"
    )]
    pub fn bf16_gemv(
        w: &[u32],
        x: &[f32],
        n_rows: u32,
        k: u32,
        m_cols: u32,
        y_row: u32,
        y_col: u32,
        mut y: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get() % 256;
        let row = (thread::index_1d().get() / 256) * 8 + t / 32;
        if row >= n_rows as usize {
            return;
        }
        let lane = warp::lane_id() as usize;
        // SAFETY: row < n_rows, so the words hold 2·w.len() >= n_rows·k >=
        // (row + 1)·k values, and x.len() >= m_cols·k, by the launch
        // contract; the launcher passes k a positive multiple of 32 and m_cols
        // in 1..=8 (`check_gemv_geometry`); lane < 32.
        let partials = unsafe { f32_lane_partials(Bf16Words(w), x, k, row, m_cols, lane) };
        let sums = gemv_lane_sums(partials, m_cols);
        if lane == 0 {
            // SAFETY: the launcher sets (y_row, y_col) to (m_cols, 1) or
            // (1, n_rows), so row*y_row + c*y_col for c < m_cols is inside
            // y; only lane 0 of this row's warp writes those slots.
            unsafe {
                store_sums(
                    &mut y,
                    row * y_row as usize,
                    y_col as usize,
                    m_cols as usize,
                    &sums,
                )
            };
        }
    }

    /// `bf16_gemv` over a row list of one matrix (module doc): launch row
    /// `i` dots the matrix's row `ids[i]` against `m_cols` f32 activation
    /// columns in [`f32_lane_partials`]' order over the widened values, and
    /// lane 0 stores column c at `y[i·m_cols + c]` — `bf16_gemv`'s output row
    /// `ids[i]`, bit for bit, where [`bf16_vec_walk`] does not hold (the vector
    /// walk's list is `bf16_gemv_ids_vec`). One warp a row, eight rows a
    /// 256-thread block.
    /// The id load and its refusal are warp-uniform: an id at or past
    /// `n_matrix` raises [`FaultSite::TokenId`], reads no weight word and
    /// stores NaN in the row's columns.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            2 * w.len() >= n_matrix * k,
            ids.len() >= n_rows,
            x.len() >= m_cols * k,
            y.len() >= n_rows * m_cols
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the flat arguments (rust-quality R8)"
    )]
    pub fn bf16_gemv_ids(
        w: &[u32],
        x: &[f32],
        ids: &[u32],
        n_rows: u32,
        n_matrix: u32,
        k: u32,
        m_cols: u32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get() % 256;
        let row = (thread::index_1d().get() / 256) * 8 + t / 32;
        if row >= n_rows as usize {
            return;
        }
        // SAFETY: row < n_rows <= ids.len() by the launch contract.
        let id = unsafe { *ids.get_unchecked(row) };
        let lane = warp::lane_id() as usize;
        let sums = if id < n_matrix {
            // SAFETY: id < n_matrix, so the words hold 2·w.len() >=
            // n_matrix·k >= (id + 1)·k values, and x.len() >= m_cols·k, by
            // the launch contract; the launcher passes k a positive multiple
            // of 32 and m_cols in 1..=8; lane < 32.
            let partials =
                unsafe { f32_lane_partials(Bf16Words(w), x, k, id as usize, m_cols, lane) };
            gemv_lane_sums(partials, m_cols)
        } else {
            if lane == 0 {
                fault.raise(FaultSite::TokenId);
            }
            [f32::NAN; 8]
        };
        if lane == 0 {
            // SAFETY: the slots row*m_cols + c, c < m_cols <= 8, lie inside
            // y by the launch contract; only lane 0 of the row's warp writes
            // them.
            unsafe { store_sums(&mut y, row * m_cols as usize, 1, m_cols as usize, &sums) };
        }
    }

    /// `bf16_gemv_ids` on the vector walk, for `k` a positive multiple of 256 and 16-byte
    /// aligned words and activation ([`bf16_vec_walk`]): launch row `i` dots the matrix's row
    /// `ids[i]` against `m_cols` activation columns in [`bf16_vec_lane_partials`]' order, and
    /// lane 0 stores column c at `y[i·m_cols + c]` — `bf16_gemv_1col_vec`'s (one column) or
    /// `bf16_gemv_mcol_vec`'s output row `ids[i]`, bit for bit. One warp a row, four rows a
    /// 128-thread block. The id load and its refusal are warp-uniform: an id at or past
    /// `n_matrix` raises [`FaultSite::TokenId`], reads no weight word and stores NaN in the
    /// row's columns; an activation with no 16-byte vector view raises [`FaultSite::VectorView`]
    /// and stores NaN in every row.
    #[kernel]
    #[launch_bounds(128)]
    #[launch_contract(
        domain = 1,
        block = (128, 1, 1),
        requires = (
            2 * w.len() >= n_matrix * k,
            ids.len() >= n_rows,
            m_cols >= 1,
            m_cols <= 8,
            x.len() >= m_cols * k,
            y.len() >= n_rows * m_cols
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the flat arguments (rust-quality R8)"
    )]
    pub fn bf16_gemv_ids_vec(
        w: &[u32],
        x: &[f32],
        ids: &[u32],
        n_rows: u32,
        n_matrix: u32,
        k: u32,
        m_cols: u32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
    ) {
        let tid = thread::threadIdx_x() as usize;
        let row = thread::blockIdx_x() as usize * 4 + (tid >> 5);
        if row >= n_rows as usize {
            return;
        }
        // SAFETY: row < n_rows <= ids.len() by the launch contract.
        let id = unsafe { *ids.get_unchecked(row) };
        let lane = warp::lane_id() as usize;
        let sums = if id < n_matrix {
            // SAFETY: id < n_matrix, so the words hold 2·w.len() >= n_matrix·k >= (id + 1)·k
            // values, and x.len() >= m_cols·k, by the launch contract; the launcher passes k a
            // positive multiple of 256 and the words 16-byte aligned (`bf16_vec_walk`), m_cols in
            // 1..=8; lane < 32.
            let partials =
                match unsafe { bf16_vec_lane_partials(w, x, k, id as usize, m_cols, lane) } {
                    Some(partials) => partials,
                    None => {
                        if lane == 0 {
                            fault.raise(VEC_VIEW_FAULT);
                        }
                        [f32::NAN; 8]
                    }
                };
            gemv_lane_sums(partials, m_cols)
        } else {
            if lane == 0 {
                fault.raise(FaultSite::TokenId);
            }
            [f32::NAN; 8]
        };
        if lane == 0 {
            // SAFETY: the slots row*m_cols + c, c < m_cols <= 8, lie inside y by the launch
            // contract; only lane 0 of the row's warp writes them.
            unsafe { store_sums(&mut y, row * m_cols as usize, 1, m_cols as usize, &sums) };
        }
    }

    /// The wide F32 product (`crate::gemm`'s `f32_tile_gemm`) over a BF16
    /// weight's words, widened as they are staged (`Bf16Rows`): `w` `rows`
    /// rows of `k` values two a word, `x` `n` columns of `k`; writes
    /// `y[c · rows + r]`, each value bit for bit `f32_gemv`'s over the widened
    /// rows. `k` a positive multiple of the staged line
    /// (`crate::gemm::F32_TILE_LINE`) and `x` 16-byte aligned (host-checked).
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            rows >= 1,
            n >= 1,
            2 * w.len() >= rows * k,
            x.len() >= n * k,
            y.len() >= rows * n
        )
    )]
    pub fn bf16_tile_gemm(
        w: &[u32],
        x: &[f32],
        rows: u32,
        k: u32,
        n: u32,
        mut y: DisjointSlice<f32>,
    ) {
        static mut STAGE: SharedArray<f32, { STAGES * STAGE_FLOATS }, 16> = SharedArray::UNINIT;
        // SAFETY: STAGE is this block's own shared allocation of STAGES ·
        // STAGE_FLOATS values, 16-byte aligned; the raw form reaches the
        // `static mut` without a reference.
        let sh = unsafe { SharedArray::as_raw_mut_ptr(&raw mut STAGE) };
        // SAFETY: every thread of the 256-wide block calls it converged; the
        // host sized the grid, checked k and x's alignment; the words hold
        // rows · k values by the launch contract, the other lengths are the
        // contract's.
        unsafe { f32_tile_body(Bf16Rows(w), x, rows, k, n, &mut y, sh) };
    }

    /// Dense prompt product with BF16 operands and F32 accumulation.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            rows >= 1,
            n >= 1,
            2 * w.len() >= rows * k,
            x.len() >= n * k,
            y.len() >= rows * n
        )
    )]
    pub fn bf16_mma_gemm(
        w: &[u32],
        x: &[f32],
        rows: u32,
        k: u32,
        n: u32,
        mut y: DisjointSlice<f32>,
    ) {
        static mut STAGE: SharedArray<f32, { STAGES * STAGE_FLOATS }, 16> = SharedArray::UNINIT;
        // SAFETY: this block's aligned shared allocation, accessed without a reference.
        let sh = unsafe { SharedArray::as_raw_mut_ptr(&raw mut STAGE) };
        // SAFETY: the checked launch supplies 256 converged threads, the grid,
        // aligned activations and the weight and output spans in the contract.
        unsafe { bf16_mma_body(Bf16Rows(w), F32Cols(x), rows, k, n, &mut y, sh) };
    }

    /// Q8_0 gemv against one f32 activation column, `y[r] = Σ_k' w[r, k'] ·
    /// x[k']`, the decode shape: `f32_gemv`'s skeleton, weights decoded per
    /// the module doc's device layout, each lane's share of the row walked by
    /// [`q8_0_lane_partial_1col`]. `k` a multiple of 32 (host-validated; the
    /// contract binds the word and scale buffers through `k`: 4·qs.len() and
    /// 32·d.len() cover `n_rows * k` values exactly when 32 | k).
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            4 * qs.len() >= n_rows * k,
            32 * d.len() >= n_rows * k,
            x.len() >= k,
            y.len() >= n_rows
        )
    )]
    pub fn q8_0_gemv(
        qs: &[u32],
        d: &[u16],
        x: &[f32],
        n_rows: u32,
        k: u32,
        mut y: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get() % 256;
        let row = (thread::index_1d().get() / 256) * 8 + t / 32;
        if row >= n_rows as usize {
            return;
        }
        let lane = warp::lane_id() as usize;
        // SAFETY: row < n_rows puts the row's words and scales inside qs and
        // d (the contract's 4·qs.len() and 32·d.len() bounds), and x.len() >= k
        // is the one column the body reads from x0 = 0.
        let f = unsafe { q8_0_lane_partial_1col(qs, d, x, k, row, 0, lane) };
        let s = warp::reduce_sum_f32(f);
        if lane == 0 {
            // SAFETY: row < n_rows <= y.len() by the launch contract, and only
            // lane 0 of the row's warp writes slot row.
            unsafe { *y.get_unchecked_mut(row) = s };
        }
    }

    /// `q8_0_gemv` with the head of the warp's row asked of L2 first ([`l2_prefetch`]): its first
    /// [`ASK`] code bytes and its scales ([`q8_0_row_spans`]). The entry an integrated device
    /// launches.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            4 * qs.len() >= n_rows * k,
            32 * d.len() >= n_rows * k,
            x.len() >= k,
            y.len() >= n_rows
        )
    )]
    pub fn q8_0_gemv_prefetch(
        qs: &[u32],
        d: &[u16],
        x: &[f32],
        n_rows: u32,
        k: u32,
        mut y: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get() % 256;
        let row = (thread::index_1d().get() / 256) * 8 + t / 32;
        if row >= n_rows as usize {
            return;
        }
        let lane = warp::lane_id() as usize;
        let [(q0, qn), (d0, dn)] = q8_0_row_spans(row, k as usize);
        l2_prefetch(qs, q0, qn.min(ASK), lane);
        l2_prefetch(d, d0, dn, lane);
        // SAFETY: row < n_rows puts the row's words and scales inside qs and
        // d (the contract's 4·qs.len() and 32·d.len() bounds), and x.len() >= k
        // is the one column the body reads from x0 = 0.
        let f = unsafe { q8_0_lane_partial_1col(qs, d, x, k, row, 0, lane) };
        let s = warp::reduce_sum_f32(f);
        if lane == 0 {
            // SAFETY: row < n_rows <= y.len() by the launch contract, and only
            // lane 0 of the row's warp writes slot row.
            unsafe { *y.get_unchecked_mut(row) = s };
        }
    }

    /// [`q8_0_gemv`] at two warps (two rows) per 64-thread block: bit for bit
    /// `q8_0_gemv`, with 4× as many blocks so mid-size projections (256..16,384
    /// rows) saturate wide GPUs without wave tails.
    #[kernel]
    #[launch_bounds(64)]
    #[launch_contract(
        domain = 1,
        block = (64, 1, 1),
        requires = (
            4 * qs.len() >= n_rows * k,
            32 * d.len() >= n_rows * k,
            x.len() >= k,
            y.len() >= n_rows
        )
    )]
    pub fn q8_0_gemv_w2(
        qs: &[u32],
        d: &[u16],
        x: &[f32],
        n_rows: u32,
        k: u32,
        mut y: DisjointSlice<f32>,
    ) {
        let g = thread::index_1d().get();
        let row = g / 32;
        if row >= n_rows as usize {
            return;
        }
        let lane = warp::lane_id() as usize;
        // SAFETY: row < n_rows puts the row's words and scales inside qs and
        // d (the contract's 4·qs.len() and 32·d.len() bounds), and x.len() >= k.
        let f = unsafe { q8_0_lane_partial_1col(qs, d, x, k, row, 0, lane) };
        let s = warp::reduce_sum_f32(f);
        if lane == 0 {
            // SAFETY: row < n_rows <= y.len() by the launch contract.
            unsafe { *y.get_unchecked_mut(row) = s };
        }
    }

    /// `q8_0_gemv_w2` with the warp's row asked of L2 first, as `q8_0_gemv_prefetch` asks for its
    /// own: the entry an integrated device launches for a matrix of few rows.
    #[kernel]
    #[launch_bounds(64)]
    #[launch_contract(
        domain = 1,
        block = (64, 1, 1),
        requires = (
            4 * qs.len() >= n_rows * k,
            32 * d.len() >= n_rows * k,
            x.len() >= k,
            y.len() >= n_rows
        )
    )]
    pub fn q8_0_gemv_w2_prefetch(
        qs: &[u32],
        d: &[u16],
        x: &[f32],
        n_rows: u32,
        k: u32,
        mut y: DisjointSlice<f32>,
    ) {
        let g = thread::index_1d().get();
        let row = g / 32;
        if row >= n_rows as usize {
            return;
        }
        let lane = warp::lane_id() as usize;
        let [(q0, qn), (d0, dn)] = q8_0_row_spans(row, k as usize);
        l2_prefetch(qs, q0, qn.min(ASK), lane);
        l2_prefetch(d, d0, dn, lane);
        // SAFETY: row < n_rows puts the row's words and scales inside qs and
        // d (the contract's 4·qs.len() and 32·d.len() bounds), and x.len() >= k.
        let f = unsafe { q8_0_lane_partial_1col(qs, d, x, k, row, 0, lane) };
        let s = warp::reduce_sum_f32(f);
        if lane == 0 {
            // SAFETY: row < n_rows <= y.len() by the launch contract.
            unsafe { *y.get_unchecked_mut(row) = s };
        }
    }

    /// Three Q8_0 projections (e.g. Q, K, V) sharing one f32 activation vector
    /// `x` in one launch, two rows per 64-thread block: bit for bit three
    /// `q8_0_gemv` calls, eliminating tiny-grid K/V launches.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: three projections' planes, row counts and outputs (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(64)]
    #[launch_contract(
        domain = 1,
        block = (64, 1, 1),
        requires = (
            4 * qs0.len() >= n0 * k,
            32 * d0.len() >= n0 * k,
            4 * qs1.len() >= n1 * k,
            32 * d1.len() >= n1 * k,
            4 * qs2.len() >= n2 * k,
            32 * d2.len() >= n2 * k,
            x.len() >= k,
            y0.len() >= n0,
            y1.len() >= n1,
            y2.len() >= n2
        )
    )]
    pub fn q8_0_gemv_trio(
        qs0: &[u32],
        d0: &[u16],
        n0: u32,
        qs1: &[u32],
        d1: &[u16],
        n1: u32,
        qs2: &[u32],
        d2: &[u16],
        n2: u32,
        x: &[f32],
        k: u32,
        mut y0: DisjointSlice<f32>,
        mut y1: DisjointSlice<f32>,
        mut y2: DisjointSlice<f32>,
    ) {
        let row = thread::index_1d().get() / 32;
        let (n0, n1, n2) = (n0 as usize, n1 as usize, n2 as usize);
        let lane = warp::lane_id() as usize;
        if row < n0 {
            // SAFETY: row < n0 bounds qs0, d0 and y0 by the launch contract.
            let f = unsafe { q8_0_lane_partial_1col(qs0, d0, x, k, row, 0, lane) };
            let s = warp::reduce_sum_f32(f);
            if lane == 0 {
                // SAFETY: row < n0 <= y0.len() by the launch contract; lane 0 is sole writer.
                unsafe { *y0.get_unchecked_mut(row) = s };
            }
        } else if row < n0 + n1 {
            let r = row - n0;
            // SAFETY: r < n1 bounds qs1, d1 and y1 by the launch contract.
            let f = unsafe { q8_0_lane_partial_1col(qs1, d1, x, k, r, 0, lane) };
            let s = warp::reduce_sum_f32(f);
            if lane == 0 {
                // SAFETY: r < n1 <= y1.len() by the launch contract; lane 0 is sole writer.
                unsafe { *y1.get_unchecked_mut(r) = s };
            }
        } else if row < n0 + n1 + n2 {
            let r = row - n0 - n1;
            // SAFETY: r < n2 bounds qs2, d2 and y2 by the launch contract.
            let f = unsafe { q8_0_lane_partial_1col(qs2, d2, x, k, r, 0, lane) };
            let s = warp::reduce_sum_f32(f);
            if lane == 0 {
                // SAFETY: r < n2 <= y2.len() by the launch contract; lane 0 is sole writer.
                unsafe { *y2.get_unchecked_mut(r) = s };
            }
        }
    }

    /// Two Q8_0 projections of few rows (a grouped-query layer's K and V) over one f32 activation
    /// vector `x` in one launch, two rows per 64-thread block: bit for bit two `q8_0_gemv` calls.
    /// The rows are too few to hold the memory busy, so a warp's walk waits on its own loads: its
    /// row is asked of L2 first ([`q8_0_row_spans`]), up to [`PAIR_ASK`] code bytes and its scales.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: two projections' planes, row counts and outputs (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(64)]
    #[launch_contract(
        domain = 1,
        block = (64, 1, 1),
        requires = (
            4 * qs0.len() >= n0 * k,
            32 * d0.len() >= n0 * k,
            4 * qs1.len() >= n1 * k,
            32 * d1.len() >= n1 * k,
            x.len() >= k,
            y0.len() >= n0,
            y1.len() >= n1
        )
    )]
    pub fn q8_0_gemv_pair(
        qs0: &[u32],
        d0: &[u16],
        n0: u32,
        qs1: &[u32],
        d1: &[u16],
        n1: u32,
        x: &[f32],
        k: u32,
        mut y0: DisjointSlice<f32>,
        mut y1: DisjointSlice<f32>,
    ) {
        let at = thread::index_1d().get() / 32;
        let (n0, n1) = (n0 as usize, n1 as usize);
        let first = at < n0;
        let row = if first { at } else { at - n0 };
        if !first && row >= n1 {
            return;
        }
        let (qs, d) = if first { (qs0, d0) } else { (qs1, d1) };
        let lane = warp::lane_id() as usize;
        let [(q0, qn), (s0, sn)] = q8_0_row_spans(row, k as usize);
        l2_prefetch(qs, q0, qn.min(PAIR_ASK), lane);
        l2_prefetch(d, s0, sn, lane);
        // SAFETY: row is below the picked matrix's row count (n0 where `first`, else n1), which
        // bounds its planes by the launch contract, and x.len() >= k is the one column read.
        let f = unsafe { q8_0_lane_partial_1col(qs, d, x, k, row, 0, lane) };
        let s = warp::reduce_sum_f32(f);
        if lane == 0 {
            // SAFETY: row < n0 <= y0.len() where `first`, else row < n1 <= y1.len(), by the launch
            // contract; lane 0 of the row's warp is the slot's sole writer.
            unsafe {
                if first {
                    *y0.get_unchecked_mut(row) = s;
                } else {
                    *y1.get_unchecked_mut(row) = s;
                }
            }
        }
    }

    /// `y[r] = res[r] + (W · x)[r]` for a Q8_0 weight at one column, two rows
    /// per 64-thread block: bit for bit `q8_0_gemv` followed by `elem::add`.
    #[kernel]
    #[launch_bounds(64)]
    #[launch_contract(
        domain = 1,
        block = (64, 1, 1),
        requires = (
            4 * qs.len() >= n_rows * k,
            32 * d.len() >= n_rows * k,
            x.len() >= k,
            res.len() >= n_rows,
            y.len() >= n_rows
        )
    )]
    pub fn q8_0_gemv_add(
        qs: &[u32],
        d: &[u16],
        x: &[f32],
        res: &[f32],
        n_rows: u32,
        k: u32,
        mut y: DisjointSlice<f32>,
    ) {
        let row = thread::index_1d().get() / 32;
        if row >= n_rows as usize {
            return;
        }
        let lane = warp::lane_id() as usize;
        // SAFETY: row < n_rows bounds qs, d, res and y by the launch contract.
        let f = unsafe { q8_0_lane_partial_1col(qs, d, x, k, row, 0, lane) };
        let s = warp::reduce_sum_f32(f);
        if lane == 0 {
            // SAFETY: row < n_rows <= res.len() and y.len() by the launch contract.
            unsafe { *y.get_unchecked_mut(row) = add_rn_f32(*res.get_unchecked(row), s) };
        }
    }

    /// Q8_0 weights against `m` (`1..=16`) pre-packed BF16 activation columns `xb`
    /// (`k` a multiple of 128) on the BF16 tensor cores, token-major (`y[c * n_rows + r]`):
    /// 16 rows per 256-thread block, 8 warps split along K, coalesced `U32x4` loads across
    /// `t = 0..4` (128 contiguous bytes per row per half-block) and zero-`i2f` BF16 dequant.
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
            qs.len() >= n_rows * 8 * n_blk,
            d.len() >= n_rows * n_blk,
            xb.len() >= m * 16 * n_blk,
            y.len() >= m * n_rows,
            m >= 1,
            m <= 16
        )
    )]
    pub fn q8_0_w8a16(
        qs: &[u32],
        d: &[u16],
        xb: &[f32],
        n_rows: u32,
        m: u32,
        n_blk: u32,
        mut y: DisjointSlice<f32>,
    ) {
        const W8_ROWS: usize = 16;
        const W8_PART: usize = 8 * 2 * 32 * 4;
        static mut PART: SharedArray<f32, W8_PART> = SharedArray::UNINIT;

        crate::cores::next_may_start();
        crate::cores::still_written(xb);
        // SAFETY: PART is this block's own shared array of W8_PART floats.
        let part = unsafe { SharedArray::as_raw_mut_ptr(&raw mut PART) };
        // SAFETY: u32 and f32 have identical size and alignment and every bit pattern is a u32.
        let xb_u32 = unsafe { core::slice::from_raw_parts(xb.as_ptr().cast::<u32>(), xb.len()) };
        let (Some(qv), Some(xv)) = (as_vectors::<U32x4>(qs), as_vectors::<U32x4>(xb_u32)) else {
            crate::cores::wait_for_last();
            return;
        };
        let (n_rows, m, n_blk) = (n_rows as usize, m as usize, n_blk as usize);
        let row0 = thread::blockIdx_x() as usize * W8_ROWS;
        let tid = thread::threadIdx_x() as usize;
        let (w, lane) = (tid / 32, tid % 32);
        let (g, t) = (lane >> 2, lane & 3);
        let tiles = if m > 8 { 2 } else { 1 };
        let (ra, rb) = (row0 + g, row0 + g + 8);
        let ra = if ra < n_rows { ra } else { row0 };
        let rb = if rb < n_rows { rb } else { row0 };
        let (c0, c1) = (if g < m { g } else { 0 }, if g + 8 < m { g + 8 } else { 0 });

        // SAFETY: ra, rb < n_rows, c0, c1 < m and the launch contract's lengths are the walk's;
        // every lane of the warp calls it.
        let (acc0, acc1) = unsafe {
            let (planes, at) = ((qv, d, xv), (n_blk, t));
            if tiles > 1 {
                w8a16_walk::<true, 2, true>(planes, (ra, rb), (c0, c1), at, (w, at.0 / 4, 8))
            } else {
                w8a16_walk::<false, 2, true>(planes, (ra, rb), (c0, c1), at, (w, at.0 / 4, 8))
            }
        };
        // SAFETY: PART holds W8_PART = 2048 floats; warp w, tile nt, lane and value index a
        // distinct slot, one writer each.
        unsafe {
            let at = part.add((w * 2 * 32 + lane) * 4);
            *at = acc0[0];
            *at.add(1) = acc0[1];
            *at.add(2) = acc0[2];
            *at.add(3) = acc0[3];
            if tiles > 1 {
                let at = part.add(((w * 2 + 1) * 32 + lane) * 4);
                *at = acc1[0];
                *at.add(1) = acc1[1];
                *at.add(2) = acc1[2];
                *at.add(3) = acc1[3];
            }
        }
        thread::sync_threads();
        let (nt, i) = (tid >> 7, tid & 3);
        let (fg, ft) = ((tid >> 4) & 7, (tid >> 2) & 3);
        let (r, c) = (row0 + fg + 8 * (i >> 1), 8 * nt + 2 * ft + (i & 1));
        if nt < tiles && c < m && r < n_rows {
            let mut sum = 0.0f32;
            let mut v = 0;
            while v < 8 {
                // SAFETY: (v * 2 + nt) * 128 + (tid & 127) < W8_PART, written before the barrier.
                sum += unsafe { *part.add((v * 2 + nt) * 128 + (tid & 127)) };
                v += 1;
            }
            // SAFETY: c < m and r < n_rows => c * n_rows + r < m * n_rows <= y.len(); this
            // thread is the sole writer for cell (r, c).
            unsafe { *y.get_unchecked_mut(c * n_rows + r) = sum };
        }
    }

    /// `y[r] = relu((W · x)[r])²` for a Q8_0 weight at one column, eight rows
    /// per 256-thread block: bit for bit `q8_0_gemv` followed by `elem::relu_sqr`.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            4 * qs.len() >= n_rows * k,
            32 * d.len() >= n_rows * k,
            x.len() >= k,
            y.len() >= n_rows
        )
    )]
    pub fn q8_0_gemv_relu_sqr(
        qs: &[u32],
        d: &[u16],
        x: &[f32],
        n_rows: u32,
        k: u32,
        mut y: DisjointSlice<f32>,
    ) {
        let row = thread::index_1d().get() / 32;
        if row >= n_rows as usize {
            return;
        }
        let lane = warp::lane_id() as usize;
        // SAFETY: row < n_rows bounds qs, d and y by the launch contract.
        let f = unsafe { q8_0_lane_partial_1col(qs, d, x, k, row, 0, lane) };
        let s = warp::reduce_sum_f32(f);
        if lane == 0 {
            let out = if !s.is_finite() {
                s
            } else {
                let r = if s > 0.0 { s } else { 0.0 };
                r * r
            };
            // SAFETY: row < n_rows <= y.len().
            unsafe { *y.get_unchecked_mut(row) = out };
        }
    }

    /// Q8_0 gemv against f32 activations, `m_cols` in 1..=8, in the
    /// single-column lane order ([`q8_0_lane_partials_mcol`]): column c of
    /// `y` is bit for bit `q8_0_gemv`'s `m = 1` output on column c, and each
    /// weight word is read once for every column. Skeleton as `q8_0_gemv`:
    /// one warp per row, 8 rows per 256-thread block. Row r's column c lands
    /// at `y[r·y_row + c·y_col]` — `q8_0_gemv`'s `y[r·m + c]` with `(m, 1)`,
    /// token-major `y[c·n_rows + r]` with `(1, n_rows)`; the host picks one
    /// of the two, so every slot has one writer.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            4 * qs.len() >= n_rows * k,
            32 * d.len() >= n_rows * k,
            x.len() >= m_cols * k,
            y.len() >= (n_rows - 1) * y_row + (m_cols - 1) * y_col + 1
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the flat arguments (rust-quality R8)"
    )]
    pub fn q8_0_gemv_mcol(
        qs: &[u32],
        d: &[u16],
        x: &[f32],
        n_rows: u32,
        k: u32,
        m_cols: u32,
        y_row: u32,
        y_col: u32,
        mut y: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get() % 256;
        let row = (thread::index_1d().get() / 256) * 8 + t / 32;
        if row >= n_rows as usize {
            return;
        }
        let lane = warp::lane_id() as usize;
        // SAFETY: row < n_rows puts the row's words and scales inside qs and
        // d (the contract's 4·qs.len() and 32·d.len() bounds), and column c
        // at c*k with x.len() >= m_cols*k = (m_cols-1)*k + k.
        let Some(f) = (unsafe {
            blocks_lane_partials_m::<Q8_0Bytes>(qs, d, x, k, row, 0, k as usize, m_cols, lane)
        }) else {
            return;
        };
        let sums = gemv_lane_sums(f, m_cols);
        if lane == 0 {
            // SAFETY: the slots row*y_row + c*y_col, c < m_cols <= 8, lie at
            // or below (n_rows-1)*y_row + (m_cols-1)*y_col < y.len(), and
            // the host's layout gives each to this row's lane 0 alone.
            unsafe {
                store_sums(
                    &mut y,
                    row * y_row as usize,
                    y_col as usize,
                    m_cols as usize,
                    &sums,
                );
            }
        }
    }

    /// Coalesced 128-bit (`U32x4`) single-column BF16 gemv for `k` a positive multiple of 256.
    /// Zero shared memory, zero barriers, 4 warps (4 rows) per block for high SM utilization.
    /// An activation with no 16-byte vector view raises [`FaultSite::VectorView`] and stores NaN
    /// in every row.
    #[kernel]
    #[launch_bounds(128)]
    #[launch_contract(
        domain = 1,
        block = (128, 1, 1),
        requires = (
            2 * w.len() >= n_rows * k,
            x.len() >= k,
            y.len() >= n_rows
        )
    )]
    pub fn bf16_gemv_1col_vec(
        w: &[u32],
        x: &[f32],
        n_rows: u32,
        k: u32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
    ) {
        let tid = thread::threadIdx_x() as usize;
        let row = thread::blockIdx_x() as usize * 4 + (tid >> 5);
        if row >= n_rows as usize {
            return;
        }
        let lane = warp::lane_id() as usize;
        let k = k as usize;
        let steps = k / BF16_VEC_STEP;
        // SAFETY: x.len() >= k by launch contract.
        let xs = unsafe { x.get_unchecked(0..k) };
        let Some(xq) = as_vectors::<F32x4>(xs) else {
            if lane == 0 {
                fault.raise(VEC_VIEW_FAULT);
                // SAFETY: row < n_rows <= y.len() by launch contract.
                unsafe { *y.get_unchecked_mut(row) = f32::NAN };
            }
            return;
        };
        let w_row = row * (k >> 1) + 4 * lane;
        let mut acc = 0.0f32;
        let mut s = 0usize;
        while s < steps {
            // SAFETY: row < n_rows, s < steps, w is 16-byte aligned and w_row + s*128 is 4-word aligned.
            let ww = unsafe { (*w.as_ptr().add(w_row + s * 128).cast::<U32x4>()).0 };
            let xb = s * 64 + 2 * lane;
            // SAFETY: xb + 1 < k / 4 = xq.len().
            let xa = unsafe { xq.get_unchecked(xb).0 };
            // SAFETY: xb + 1 < k / 4 = xq.len().
            let xb_v = unsafe { xq.get_unchecked(xb + 1).0 };
            acc = bf16_lo(ww[0]).mul_add(xa[0], acc);
            acc = bf16_hi(ww[0]).mul_add(xa[1], acc);
            acc = bf16_lo(ww[1]).mul_add(xa[2], acc);
            acc = bf16_hi(ww[1]).mul_add(xa[3], acc);
            acc = bf16_lo(ww[2]).mul_add(xb_v[0], acc);
            acc = bf16_hi(ww[2]).mul_add(xb_v[1], acc);
            acc = bf16_lo(ww[3]).mul_add(xb_v[2], acc);
            acc = bf16_hi(ww[3]).mul_add(xb_v[3], acc);
            s += 1;
        }
        let sum = warp::reduce_sum_f32(acc);
        if lane == 0 {
            // SAFETY: row < n_rows <= y.len() by launch contract.
            unsafe { *y.get_unchecked_mut(row) = sum };
        }
    }

    /// Coalesced 128-bit (`U32x4`) zero-SMEM, zero-barrier multi-column BF16 gemv for `m`
    /// in 2..=8 and `k` a positive multiple of 256, reading L1-cached `F32x4` activations directly.
    /// An activation with no 16-byte vector view raises [`FaultSite::VectorView`] and stores NaN
    /// in every output.
    #[kernel]
    #[launch_bounds(128)]
    #[launch_contract(
        domain = 1,
        block = (128, 1, 1),
        requires = (
            2 * w.len() >= n_rows * k,
            m >= 2,
            m <= 8,
            x.len() >= m * k,
            y.len() >= n_rows * m
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the flat arguments (rust-quality R8)"
    )]
    pub fn bf16_gemv_mcol_vec(
        w: &[u32],
        x: &[f32],
        n_rows: u32,
        k: u32,
        m: u32,
        y_row: u32,
        y_col: u32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
    ) {
        crate::cores::next_may_start();
        crate::cores::still_written(x);
        let tid = thread::threadIdx_x() as usize;
        let row = thread::blockIdx_x() as usize * 4 + (tid >> 5);
        if row >= n_rows as usize {
            return;
        }
        let lane = warp::lane_id() as usize;
        let k = k as usize;
        let m = m as usize;
        let steps = k / BF16_VEC_STEP;
        let k_quads = k >> 2;
        // SAFETY: x.len() >= m * k by launch contract.
        let xs = unsafe { x.get_unchecked(0..m * k) };
        let Some(xq) = as_vectors::<F32x4>(xs) else {
            // What the grid before still reads may lie where the NaN goes.
            crate::cores::wait_for_last();
            if lane == 0 {
                fault.raise(VEC_VIEW_FAULT);
                let nan = [f32::NAN; 8];
                // SAFETY: the slots row*y_row + c*y_col, c < m <= 8, are the ones the walk's
                // store below writes, inside y by the launch contract; only lane 0 writes them.
                unsafe { store_sums(&mut y, row * y_row as usize, y_col as usize, m, &nan) };
            }
            return;
        };

        let w_row = row * (k >> 1) + 4 * lane;
        let mut f = [0.0f32; 8];
        let mut s = 0usize;
        while s < steps {
            // SAFETY: row < n_rows, s < steps, w is 16-byte aligned and w_row + s*128 is 4-word aligned.
            let ww = unsafe { (*w.as_ptr().add(w_row + s * 128).cast::<U32x4>()).0 };
            if s == 0 {
                // The load above is of the weight, which no launch writes.
                crate::cores::wait_for_last();
            }
            let xb = s * 64 + 2 * lane;
            let (v0, v1, v2, v3) = (
                bf16_lo(ww[0]),
                bf16_hi(ww[0]),
                bf16_lo(ww[1]),
                bf16_hi(ww[1]),
            );
            macro_rules! bf_half {
                ($off:expr, $a:expr, $b:expr, $c:expr, $d:expr) => {
                    macro_rules! bf_col {
                        ($ci:literal) => {
                            if m > $ci {
                                // SAFETY: $ci < m, $off < k_quads.
                                let xv = unsafe { (*xq.get_unchecked($ci * k_quads + $off)).0 };
                                let mut acc = f[$ci];
                                acc = $a.mul_add(xv[0], acc);
                                acc = $b.mul_add(xv[1], acc);
                                acc = $c.mul_add(xv[2], acc);
                                acc = $d.mul_add(xv[3], acc);
                                f[$ci] = acc;
                            }
                        };
                    }
                    bf_col!(0);
                    bf_col!(1);
                    bf_col!(2);
                    bf_col!(3);
                    bf_col!(4);
                    bf_col!(5);
                    bf_col!(6);
                    bf_col!(7);
                };
            }
            bf_half!(xb, v0, v1, v2, v3);
            let (v4, v5, v6, v7) = (
                bf16_lo(ww[2]),
                bf16_hi(ww[2]),
                bf16_lo(ww[3]),
                bf16_hi(ww[3]),
            );
            bf_half!(xb + 1, v4, v5, v6, v7);
            s += 1;
        }

        let sums = gemv_lane_sums(f, m as u32);
        if lane == 0 {
            // SAFETY: row < n_rows, host strides keep every row's m outputs disjoint within y.
            unsafe { store_sums(&mut y, row * y_row as usize, y_col as usize, m, &sums) };
        }
    }

    /// `q8_0_gemv_mcol` for [`STAGED_COLS`] columns and `k` a multiple of 512,
    /// each step's activations read once a block into shared memory
    /// ([`blocks_gemv_mcol_staged`]): column c of `y` is bit for bit
    /// `q8_0_gemv`'s `m = 1` output on column c, row r's column c at
    /// `y[r*y_row + c*y_col]`.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            4 * qs.len() >= n_rows * k,
            32 * d.len() >= n_rows * k,
            x.len() >= 4 * k,
            y.len() >= n_rows * 4
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the flat arguments (rust-quality R8)"
    )]
    pub fn q8_0_gemv_mcol_staged(
        qs: &[u32],
        d: &[u16],
        x: &[f32],
        n_rows: u32,
        k: u32,
        y_row: u32,
        y_col: u32,
        mut y: DisjointSlice<f32>,
    ) {
        static mut STAGE: SharedArray<f32, { staged_shared(STAGED_COLS) }, 16> =
            SharedArray::UNINIT;
        // SAFETY: STAGE is this block's own shared allocation of
        // staged_shared(STAGED_COLS) values, 16-byte aligned; the raw form
        // reaches the `static mut` without a reference.
        let sh = unsafe { SharedArray::as_raw_mut_ptr(&raw mut STAGE) }.cast::<F32x4>();
        // SAFETY: every thread of the 256-wide block calls it converged over
        // the launcher's ceil(n_rows / 8) blocks; the launch contract bounds
        // qs, d, x and y at STAGED_COLS columns; the launcher passes x from a
        // 16-byte aligned base and k a multiple of 512, and its row-major or
        // token-major strides keep every row's slots apart.
        unsafe {
            blocks_gemv_mcol_staged::<Q8_0Bytes, STAGED_COLS>(
                qs,
                d,
                x,
                n_rows,
                k,
                STAGED_COLS,
                y_row,
                y_col,
                &mut y,
                sh,
            )
        };
    }

    /// `q8_0_gemv_mcol_staged` for `m` columns, more than [`STAGED_COLS`] and
    /// at most [`STAGED_MAX_COLS`], over a stage of [`STAGED_MAX_COLS`]
    /// columns: column c of `y` is bit for bit `q8_0_gemv`'s `m = 1` output on
    /// column c, row r's column c at `y[r*y_row + c*y_col]`.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            4 * qs.len() >= n_rows * k,
            32 * d.len() >= n_rows * k,
            m > 4,
            m <= 8,
            x.len() >= m * k,
            y.len() >= n_rows * m
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the flat arguments (rust-quality R8)"
    )]
    pub fn q8_0_gemv_mcol_staged_wide(
        qs: &[u32],
        d: &[u16],
        x: &[f32],
        n_rows: u32,
        k: u32,
        m: u32,
        y_row: u32,
        y_col: u32,
        mut y: DisjointSlice<f32>,
    ) {
        static mut STAGE: SharedArray<f32, { staged_shared(STAGED_MAX_COLS) }, 16> =
            SharedArray::UNINIT;
        // SAFETY: STAGE is this block's own shared allocation of
        // staged_shared(STAGED_MAX_COLS) values, 16-byte aligned; the raw form
        // reaches the `static mut` without a reference.
        let sh = unsafe { SharedArray::as_raw_mut_ptr(&raw mut STAGE) }.cast::<F32x4>();
        // SAFETY: every thread of the 256-wide block calls it converged over
        // the launcher's ceil(n_rows / 8) blocks with the same m, 4 < m <=
        // STAGED_MAX_COLS; the launch contract bounds qs, d, x and y at m
        // columns; the launcher passes x from a 16-byte aligned base and k a
        // multiple of 512, and its row-major or token-major strides keep every
        // row's slots apart.
        unsafe {
            blocks_gemv_mcol_staged::<Q8_0Bytes, STAGED_MAX_COLS>(
                qs, d, x, n_rows, k, m as usize, y_row, y_col, &mut y, sh,
            )
        };
    }

    /// `q8_0_gemv` for an MXFP8 weight in its two planes (module doc): the
    /// same skeleton and lane walk under [`Mxfp8Bytes`], one f32 activation
    /// column. `k` a multiple of 32 (host-validated), a row's scales
    /// `ceil(k / 128)` whole `e` words ([`Mxfp8Bytes::row_blocks`]). Row `r`
    /// reads `x` from `(r / rows_per_head) · x_head_stride`, the block
    /// diagonal of `n_heads` groups; one group (`rows_per_head = n_rows`,
    /// stride 0) is the plain gemv.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            4 * qs.len() >= n_rows * k,
            e.len() >= n_rows * e_cols,
            128 * e_cols >= k,
            128 * e_cols <= k + 127,
            rows_per_head >= 1,
            n_heads >= 1,
            x.len() >= (n_heads - 1) * x_head_stride + k,
            y.len() >= n_rows
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the flat arguments (rust-quality R8)"
    )]
    pub fn mxfp8_gemv(
        qs: &[u32],
        e: &[u32],
        x: &[f32],
        n_rows: u32,
        k: u32,
        e_cols: u32,
        rows_per_head: u32,
        n_heads: u32,
        x_head_stride: u32,
        mut y: DisjointSlice<f32>,
    ) {
        // e_cols only bounds e in the launch contract (ceil(k / 128) words a row).
        let _ = e_cols;
        let t = thread::index_1d().get() % 256;
        let row = (thread::index_1d().get() / 256) * 8 + t / 32;
        if row >= n_rows as usize {
            return;
        }
        let h = row / rows_per_head as usize;
        // The contract cannot bind n_rows to n_heads·rows_per_head (no
        // division in its grammar); this guard keeps the x window inside x.
        if h >= n_heads as usize {
            return;
        }
        let lane = warp::lane_id() as usize;
        let x0 = h * x_head_stride as usize;
        // SAFETY: row < n_rows puts the row's words and its blocks' scales
        // inside qs and e (the contract's 4·qs.len() bound, and its e_cols =
        // ceil(k/128) words a row over n_rows rows: block b's scale is in
        // word row·e_cols + b/4, `Mxfp8Bytes::row_blocks`), and h < n_heads
        // puts the window x0 = h·x_head_stride .. x0 + k inside x.
        let f = unsafe { blocks_lane_partial_1col::<Mxfp8Bytes>(qs, e, x, k, row, x0, lane) };
        let s = warp::reduce_sum_f32(f);
        if lane == 0 {
            // SAFETY: row < n_rows <= y.len() by the launch contract, and only
            // lane 0 of the row's warp writes slot row.
            unsafe { *y.get_unchecked_mut(row) = s };
        }
    }

    /// `q8_0_gemv_mcol` for an MXFP8 weight in its two planes: column c of
    /// `y` is bit for bit `mxfp8_gemv`'s `m = 1` output on column c, row r's
    /// column c at `y[c*n_rows+r]`. `k` a multiple of 32.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            4 * qs.len() >= n_rows * k,
            e.len() >= n_rows * e_cols,
            128 * e_cols >= k,
            128 * e_cols <= k + 127,
            x.len() >= m_cols * k,
            y.len() >= n_rows * m_cols
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the flat arguments (rust-quality R8)"
    )]
    pub fn mxfp8_gemv_mcol(
        qs: &[u32],
        e: &[u32],
        x: &[f32],
        n_rows: u32,
        k: u32,
        e_cols: u32,
        m_cols: u32,
        y_row: u32,
        y_col: u32,
        mut y: DisjointSlice<f32>,
    ) {
        // e_cols only bounds e in the launch contract (ceil(k / 128) words a row).
        let _ = e_cols;
        let t = thread::index_1d().get() % 256;
        let row = (thread::index_1d().get() / 256) * 8 + t / 32;
        if row >= n_rows as usize {
            return;
        }
        let lane = warp::lane_id() as usize;
        // SAFETY: row < n_rows puts this row's words and scales inside qs
        // and e (the contract's e_cols = ceil(k/128) scale words a row);
        // x.len() >= m_cols*k covers every input column.
        let Some(f) = (unsafe {
            blocks_lane_partials_m::<Mxfp8Bytes>(qs, e, x, k, row, 0, k as usize, m_cols, lane)
        }) else {
            return;
        };
        let sums = gemv_lane_sums(f, m_cols);
        if lane == 0 {
            // SAFETY: the launcher selects row-major or token-major strides within y;
            // this row's lane 0 alone writes these slots.
            unsafe {
                store_sums(
                    &mut y,
                    row * y_row as usize,
                    y_col as usize,
                    m_cols as usize,
                    &sums,
                );
            }
        }
    }

    /// `mxfp8_gemv_mcol` for [`STAGED_COLS`] columns and `k` a multiple of
    /// 512, each step's activations read once a block into shared memory
    /// ([`blocks_gemv_mcol_staged`]): column c of `y` is bit for bit
    /// `mxfp8_gemv`'s `m = 1` output on column c, row r's column c at
    /// `y[r*y_row + c*y_col]`.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            4 * qs.len() >= n_rows * k,
            e.len() >= n_rows * e_cols,
            128 * e_cols >= k,
            128 * e_cols <= k + 127,
            x.len() >= 4 * k,
            y.len() >= n_rows * 4
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the flat arguments (rust-quality R8)"
    )]
    pub fn mxfp8_gemv_mcol_staged(
        qs: &[u32],
        e: &[u32],
        x: &[f32],
        n_rows: u32,
        k: u32,
        e_cols: u32,
        y_row: u32,
        y_col: u32,
        mut y: DisjointSlice<f32>,
    ) {
        // e_cols only bounds e in the launch contract (ceil(k / 128) words a row).
        let _ = e_cols;
        static mut STAGE: SharedArray<f32, { staged_shared(STAGED_COLS) }, 16> =
            SharedArray::UNINIT;
        // SAFETY: STAGE is this block's own shared allocation of
        // staged_shared(STAGED_COLS) values, 16-byte aligned; the raw form
        // reaches the `static mut` without a reference.
        let sh = unsafe { SharedArray::as_raw_mut_ptr(&raw mut STAGE) }.cast::<F32x4>();
        // SAFETY: every thread of the 256-wide block calls it converged over
        // the launcher's ceil(n_rows / 8) blocks; the launch contract bounds
        // qs, e, x and y at STAGED_COLS columns; the launcher passes x from
        // a 16-byte aligned base and k a multiple of 512, and its row-major
        // or token-major strides keep every row's slots apart.
        unsafe {
            blocks_gemv_mcol_staged::<Mxfp8Bytes, STAGED_COLS>(
                qs,
                e,
                x,
                n_rows,
                k,
                STAGED_COLS,
                y_row,
                y_col,
                &mut y,
                sh,
            )
        };
    }

    /// `mxfp8_gemv_mcol_staged` for `m` columns, more than [`STAGED_COLS`]
    /// and at most [`STAGED_MAX_COLS`], over a stage of [`STAGED_MAX_COLS`]
    /// columns: column c of `y` is bit for bit `mxfp8_gemv`'s `m = 1` output
    /// on column c, row r's column c at `y[r*y_row + c*y_col]`.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            4 * qs.len() >= n_rows * k,
            e.len() >= n_rows * e_cols,
            128 * e_cols >= k,
            128 * e_cols <= k + 127,
            m > 4,
            m <= 8,
            x.len() >= m * k,
            y.len() >= n_rows * m
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the flat arguments (rust-quality R8)"
    )]
    pub fn mxfp8_gemv_mcol_staged_wide(
        qs: &[u32],
        e: &[u32],
        x: &[f32],
        n_rows: u32,
        k: u32,
        e_cols: u32,
        m: u32,
        y_row: u32,
        y_col: u32,
        mut y: DisjointSlice<f32>,
    ) {
        // e_cols only bounds e in the launch contract (ceil(k / 128) words a row).
        let _ = e_cols;
        static mut STAGE: SharedArray<f32, { staged_shared(STAGED_MAX_COLS) }, 16> =
            SharedArray::UNINIT;
        // SAFETY: STAGE is this block's own shared allocation of
        // staged_shared(STAGED_MAX_COLS) values, 16-byte aligned; the raw
        // form reaches the `static mut` without a reference.
        let sh = unsafe { SharedArray::as_raw_mut_ptr(&raw mut STAGE) }.cast::<F32x4>();
        // SAFETY: every thread of the 256-wide block calls it converged over
        // the launcher's ceil(n_rows / 8) blocks with the same m, 4 < m <=
        // STAGED_MAX_COLS; the launch contract bounds qs, e, x and y at m
        // columns; the launcher passes x from a 16-byte aligned base and k a
        // multiple of 512, and its row-major or token-major strides keep
        // every row's slots apart.
        unsafe {
            blocks_gemv_mcol_staged::<Mxfp8Bytes, STAGED_MAX_COLS>(
                qs, e, x, n_rows, k, m as usize, y_row, y_col, &mut y, sh,
            )
        };
    }

    /// `mxfp8_gemv` for an FP8_B128 weight in its two planes (module doc):
    /// the same skeleton and lane walk under [`Fp8B128Bytes`]. `k` a multiple
    /// of 128.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            4 * qs.len() >= n_rows * k,
            128 * e.len() >= n_rows * k,
            x.len() >= k,
            y.len() >= n_rows
        )
    )]
    pub fn fp8_b128_gemv(
        qs: &[u32],
        e: &[u32],
        x: &[f32],
        n_rows: u32,
        k: u32,
        mut y: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get() % 256;
        let row = (thread::index_1d().get() / 256) * 8 + t / 32;
        if row >= n_rows as usize {
            return;
        }
        let lane = warp::lane_id() as usize;
        // SAFETY: row < n_rows puts the row's words and its blocks' scales
        // inside qs and e (the contract's 4·qs.len() and 128·e.len() bounds:
        // block b's scale is in word b/4), and x.len() >= k is the one column
        // the body reads from x0 = 0.
        let f = unsafe { blocks_lane_partial_1col::<Fp8B128Bytes>(qs, e, x, k, row, 0, lane) };
        let s = warp::reduce_sum_f32(f);
        if lane == 0 {
            // SAFETY: row < n_rows <= y.len() by the launch contract, and only
            // lane 0 of the row's warp writes slot row.
            unsafe { *y.get_unchecked_mut(row) = s };
        }
    }

    /// `mxfp8_gemv_mcol` for an FP8_B128 weight in its two planes: column c
    /// of `y` is bit for bit `fp8_b128_gemv`'s `m = 1` output on column c,
    /// row r's column c at `y[c*n_rows+r]`. `k` a multiple of 128.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            4 * qs.len() >= n_rows * k,
            128 * e.len() >= n_rows * k,
            x.len() >= m_cols * k,
            y.len() >= n_rows * m_cols
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the flat arguments (rust-quality R8)"
    )]
    pub fn fp8_b128_gemv_mcol(
        qs: &[u32],
        e: &[u32],
        x: &[f32],
        n_rows: u32,
        k: u32,
        m_cols: u32,
        y_row: u32,
        y_col: u32,
        mut y: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get() % 256;
        let row = (thread::index_1d().get() / 256) * 8 + t / 32;
        if row >= n_rows as usize {
            return;
        }
        let lane = warp::lane_id() as usize;
        // SAFETY: row < n_rows puts this row's words and scales inside
        // qs and e; x.len() >= m_cols*k covers every input column.
        let Some(f) = (unsafe {
            blocks_lane_partials_m::<Fp8B128Bytes>(qs, e, x, k, row, 0, k as usize, m_cols, lane)
        }) else {
            return;
        };
        let sums = gemv_lane_sums(f, m_cols);
        if lane == 0 {
            // SAFETY: the launcher selects row-major or token-major strides within y;
            // this row's lane 0 alone writes these slots.
            unsafe {
                store_sums(
                    &mut y,
                    row * y_row as usize,
                    y_col as usize,
                    m_cols as usize,
                    &sums,
                );
            }
        }
    }

    /// [`q8_0_gemv_mcol`] over per-head activation windows: launch row `r`
    /// belongs to head `h = r / rows_per_head` and dots weight row `r`
    /// against column c's window `x[c·x_col_stride + h·x_head_stride .. +k]`,
    /// lane 0 storing column c's sum at `y[c·y_col_stride + h·y_head_stride +
    /// y_off + r % rows_per_head]`. At `m_cols = 1` it is
    /// `q8_0_gemv_heads` bit for bit, and column c of an `m_cols` launch is
    /// the `m_cols = 1` launch of that column. `n_rows` must be `n_heads *
    /// rows_per_head`; stores are disjoint when heads and columns do not
    /// overlap in `y` (host-validated).
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            4 * qs.len() >= n_rows * k,
            32 * d.len() >= n_rows * k,
            x.len() >= (m_cols - 1) * x_col_stride + (n_heads - 1) * x_head_stride + k,
            y.len() >= (m_cols - 1) * y_col_stride + (n_heads - 1) * y_head_stride + y_off + rows_per_head
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the flat arguments (rust-quality R8)"
    )]
    pub fn q8_0_gemv_heads_mcol(
        qs: &[u32],
        d: &[u16],
        x: &[f32],
        n_rows: u32,
        k: u32,
        n_heads: u32,
        rows_per_head: u32,
        x_head_stride: u32,
        y_head_stride: u32,
        y_off: u32,
        m_cols: u32,
        x_col_stride: u32,
        y_col_stride: u32,
        mut y: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get() % 256;
        let row = (thread::index_1d().get() / 256) * 8 + t / 32;
        if row >= n_rows as usize {
            return;
        }
        let h = row / rows_per_head as usize;
        // As `q8_0_gemv_heads`: the contract cannot bind n_rows to
        // n_heads*rows_per_head, so a violated divisibility stops here.
        if h >= n_heads as usize {
            return;
        }
        let j = row % rows_per_head as usize;
        let lane = warp::lane_id() as usize;
        // SAFETY: row < n_rows bounds the row's words and scales by the
        // contract; h < n_heads and c < m_cols bound every column window,
        // x0 + c*x_col_stride + k <= (m_cols-1)*x_col_stride +
        // (n_heads-1)*x_head_stride + k <= x.len().
        let Some(f) = (unsafe {
            blocks_lane_partials_m::<Q8_0Bytes>(
                qs,
                d,
                x,
                k,
                row,
                h * x_head_stride as usize,
                x_col_stride as usize,
                m_cols,
                lane,
            )
        }) else {
            return;
        };
        let sums = gemv_lane_sums(f, m_cols);
        if lane == 0 {
            let base = h * y_head_stride as usize + y_off as usize + j;
            // SAFETY: every slot base + c*y_col_stride, c < m_cols, is inside
            // y by the launch contract, and the host-validated strides give
            // each (column, head, slot) its own address, owned by this row.
            unsafe { store_sums(&mut y, base, y_col_stride as usize, m_cols as usize, &sums) };
        }
    }

    /// Q8_0 expert-select gemv against f32 activations (module doc): thread
    /// row `n = slot · rows_per_expert + r` dots weight row `sel[slot] ·
    /// rows_per_expert + r` of the stack with activation column `slot /
    /// slots_per_col` through [`q8_0_lane_partial_1col`] and the butterfly,
    /// and lane 0 stores `y[n]`. One warp a row, eight rows a 256-thread
    /// block, as `q8_0_gemv`. The id load and its refusal are warp-uniform
    /// (a warp's lanes share `row`): an id at or past `n_experts` raises
    /// [`FaultSite::ExpertId`], reads no weight word and stores NaN.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            4 * qs.len() >= n_experts * rows_per_expert * k,
            32 * d.len() >= n_experts * rows_per_expert * k,
            slots_per_col >= 1,
            n_slots <= m_cols * slots_per_col,
            x.len() >= m_cols * k,
            sel.len() >= n_slots,
            y.len() >= n_slots * rows_per_expert
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the flat arguments (rust-quality R8)"
    )]
    pub fn q8_0_gemv_sel_f32(
        qs: &[u32],
        d: &[u16],
        x: &[f32],
        sel: &[u32],
        n_experts: u32,
        rows_per_expert: u32,
        n_slots: u32,
        m_cols: u32,
        slots_per_col: u32,
        k: u32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
    ) {
        // m_cols only bounds the activation in the launch contract.
        let _ = m_cols;
        let t = thread::index_1d().get() % 256;
        let row = (thread::index_1d().get() / 256) * 8 + t / 32;
        if row >= n_slots as usize * rows_per_expert as usize {
            return;
        }
        // SAFETY: the launch contract is the body's (the 32·d.len() bound
        // covers the scales; the host passes k a positive multiple of
        // 32), and row < n_slots · rows_per_expert is this warp's row.
        unsafe {
            blocks_gemv_sel_body::<Q8_0Bytes>(
                qs,
                d,
                x,
                sel,
                n_experts,
                rows_per_expert,
                slots_per_col,
                k,
                fault,
                row,
                &mut y,
            );
        }
    }

    /// NVFP4 selected rows over unquantized activations, with one tensor scale
    /// per expert: a warp a row, each lane's share of it
    /// [`nvfp4_lane_partial_1col`]'s whole code words, then the butterfly and
    /// the expert's scale.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            8 * qs.len() >= n_experts * rows_per_expert * k,
            64 * e.len() >= n_experts * rows_per_expert * k,
            scales.len() >= n_experts,
            slots_per_col >= 1,
            n_slots <= m_cols * slots_per_col,
            x.len() >= m_cols * k,
            sel.len() >= n_slots,
            y.len() >= n_slots * rows_per_expert
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the flat arguments (rust-quality R8)"
    )]
    pub fn nvfp4_gemv_sel_f32(
        qs: &[u32],
        e: &[u32],
        scales: &[f32],
        x: &[f32],
        sel: &[u32],
        n_experts: u32,
        rows_per_expert: u32,
        n_slots: u32,
        m_cols: u32,
        slots_per_col: u32,
        k: u32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
    ) {
        let _ = m_cols;
        let t = thread::index_1d().get() % 256;
        let row = (thread::index_1d().get() / 256) * 8 + t / 32;
        if row >= n_slots as usize * rows_per_expert as usize {
            return;
        }
        let slot = row / rows_per_expert as usize;
        // SAFETY: slot < n_slots <= sel.len() by the launch contract.
        let id = unsafe { *sel.get_unchecked(slot) };
        let lane = warp::lane_id() as usize;
        let mut sum = f32::NAN;
        if id < n_experts {
            let row_abs = id as usize * rows_per_expert as usize + row % rows_per_expert as usize;
            let col = slot / slots_per_col as usize;
            // SAFETY: col < m_cols, whose k-value columns the launch contract covers.
            let x = unsafe { x.get_unchecked(col * k as usize..) };
            // SAFETY: the launch contract covers the selected row and activation column.
            let partial = unsafe { nvfp4_lane_partial_1col(qs, e, x, k, row_abs, lane) };
            sum = warp::reduce_sum_f32(partial);
            // SAFETY: id < n_experts <= scales.len().
            let scale = unsafe { *scales.get_unchecked(id as usize) };
            sum *= scale;
            if !sum.is_finite() && lane == 0 {
                fault.raise(FaultSite::F32Product);
                sum = f32::NAN;
            }
        } else if lane == 0 {
            fault.raise(FaultSite::ExpertId);
        }
        if lane == 0 {
            // SAFETY: row < n_slots * rows_per_expert <= y.len(), with one writer per row.
            unsafe { *y.get_unchecked_mut(row) = sum };
        }
    }

    /// `q8_0_gemv_sel_f32` over an FP8_B128 stack in its two planes: thread
    /// row `n = slot · rows_per_expert + r` dots weight row `sel[slot] ·
    /// rows_per_expert + r` with activation column `slot / slots_per_col`
    /// through the walk under [`Fp8B128Bytes`] and the butterfly, so a slot's
    /// rows are bit for bit `fp8_b128_gemv`'s of that expert's rows on that
    /// column. An id at or past `n_experts` raises [`FaultSite::ExpertId`],
    /// reads no weight word and stores NaN.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            4 * qs.len() >= n_experts * rows_per_expert * k,
            128 * e.len() >= n_experts * rows_per_expert * k,
            slots_per_col >= 1,
            n_slots <= m_cols * slots_per_col,
            x.len() >= m_cols * k,
            sel.len() >= n_slots,
            y.len() >= n_slots * rows_per_expert
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the flat arguments (rust-quality R8)"
    )]
    pub fn fp8_b128_gemv_sel_f32(
        qs: &[u32],
        e: &[u32],
        x: &[f32],
        sel: &[u32],
        n_experts: u32,
        rows_per_expert: u32,
        n_slots: u32,
        m_cols: u32,
        slots_per_col: u32,
        k: u32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
    ) {
        // m_cols only bounds the activation in the launch contract.
        let _ = m_cols;
        let t = thread::index_1d().get() % 256;
        let row = (thread::index_1d().get() / 256) * 8 + t / 32;
        if row >= n_slots as usize * rows_per_expert as usize {
            return;
        }
        // SAFETY: the launch contract is the body's (the 128·e.len() bound
        // covers the scales; the host passes k a positive multiple of
        // 128), and row < n_slots · rows_per_expert is this warp's row.
        unsafe {
            blocks_gemv_sel_body::<Fp8B128Bytes>(
                qs,
                e,
                x,
                sel,
                n_experts,
                rows_per_expert,
                slots_per_col,
                k,
                fault,
                row,
                &mut y,
            );
        }
    }

    /// Q8_0 gemv over a row list of one matrix against one f32 activation
    /// column (module doc), the decode shape: launch row `i` dots the
    /// matrix's row `ids[i]` with `x` through [`q8_0_lane_partial_1col`] and
    /// the butterfly, and lane 0 stores `y[i]` — `q8_0_gemv`'s output row
    /// `ids[i]`, bit for bit. One warp a row, eight rows a 256-thread block,
    /// as `q8_0_gemv`. The id load and its refusal are warp-uniform: an id at
    /// or past `n_matrix` raises [`FaultSite::TokenId`], reads no weight word
    /// and stores NaN.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            4 * qs.len() >= n_matrix * k,
            32 * d.len() >= n_matrix * k,
            ids.len() >= n_rows,
            x.len() >= k,
            y.len() >= n_rows
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the flat arguments (rust-quality R8)"
    )]
    pub fn q8_0_gemv_ids(
        qs: &[u32],
        d: &[u16],
        x: &[f32],
        ids: &[u32],
        n_rows: u32,
        n_matrix: u32,
        k: u32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get() % 256;
        let row = (thread::index_1d().get() / 256) * 8 + t / 32;
        if row >= n_rows as usize {
            return;
        }
        // SAFETY: row < n_rows <= ids.len() by the launch contract.
        let id = unsafe { *ids.get_unchecked(row) };
        let lane = warp::lane_id() as usize;
        if id >= n_matrix {
            if lane == 0 {
                fault.raise(FaultSite::TokenId);
                // SAFETY: row < n_rows <= y.len() by the launch contract; lane
                // 0 of the row's warp alone writes y[row].
                unsafe { *y.get_unchecked_mut(row) = f32::NAN };
            }
            return;
        }
        // SAFETY: id < n_matrix puts the matrix row's words and scales inside
        // qs and d (the contract's 4·qs.len() and 32·d.len() bounds), and
        // x.len() >= k is the one column the body reads from x0 = 0; the host
        // passes k a positive multiple of 32.
        let f = unsafe { q8_0_lane_partial_1col(qs, d, x, k, id as usize, 0, lane) };
        let s = warp::reduce_sum_f32(f);
        if lane == 0 {
            // SAFETY: row < n_rows <= y.len() by the launch contract, and only
            // lane 0 of the row's warp writes slot row.
            unsafe { *y.get_unchecked_mut(row) = s };
        }
    }

    /// Q8_0 gemv over a row list of one matrix (module doc): launch row `i`
    /// dots the matrix's row `ids[i]` against `m_cols` f32 activation
    /// columns in [`q8_0_lane_partials_mcol`]'s order, and lane 0 stores
    /// column c at `y[i·m_cols + c]` — `q8_0_gemv_mcol`'s row-major output of
    /// a matrix whose row `i` is that row, bit for bit. One warp a row, eight
    /// rows a 256-thread block, as `q8_0_gemv`. The id load and its refusal
    /// are warp-uniform (a warp's lanes share `row`): an id at or past
    /// `n_matrix` raises [`FaultSite::TokenId`], reads no weight word and
    /// stores NaN in the row's columns.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            4 * qs.len() >= n_matrix * k,
            32 * d.len() >= n_matrix * k,
            ids.len() >= n_rows,
            x.len() >= m_cols * k,
            y.len() >= n_rows * m_cols
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the flat arguments (rust-quality R8)"
    )]
    pub fn q8_0_gemv_ids_mcol(
        qs: &[u32],
        d: &[u16],
        x: &[f32],
        ids: &[u32],
        n_rows: u32,
        n_matrix: u32,
        k: u32,
        m_cols: u32,
        fault: FaultSink,
        y: DisjointSlice<f32>,
    ) {
        // SAFETY: the launch contract bounds each buffer; the host checks k and m.
        unsafe {
            blocks_gemv_ids::<Q8_0Bytes>((qs, d), x, (ids, n_rows, n_matrix), (k, m_cols), fault, y)
        };
    }

    /// Selected MXFP8 rows, with row-major output and checked vocabulary IDs.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            4 * qs.len() >= n_matrix * k,
            e.len() >= n_matrix * e_cols,
            128 * e_cols >= k,
            128 * e_cols <= k + 127,
            ids.len() >= n_rows,
            x.len() >= m_cols * k,
            y.len() >= n_rows * m_cols
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the flat arguments (rust-quality R8)"
    )]
    pub fn mxfp8_gemv_ids(
        qs: &[u32],
        e: &[u32],
        x: &[f32],
        ids: &[u32],
        n_rows: u32,
        n_matrix: u32,
        k: u32,
        e_cols: u32,
        m_cols: u32,
        fault: FaultSink,
        y: DisjointSlice<f32>,
    ) {
        // e_cols only bounds e in the launch contract (ceil(k / 128) words a row).
        let _ = e_cols;
        // SAFETY: the launch contract bounds each buffer, e at e_cols =
        // ceil(k/128) words a matrix row; the host checks k and m.
        unsafe {
            blocks_gemv_ids::<Mxfp8Bytes>(
                (qs, e),
                x,
                (ids, n_rows, n_matrix),
                (k, m_cols),
                fault,
                y,
            )
        };
    }
}

/// The loaded P3 device module: `f32_gemv`, `q8_0_gemv` and the two
/// m-column Q8_0 entries. Owns no context and no stream — the caller passes
/// the engine stream (`Gpu::stream()`) per enqueue, so launches order with
/// the rest of the step and are capturable.
pub struct Q8F32Kernels {
    module: q8f32_kernels::LoadedModule,
    /// The gemvs over MXFP6 planes, of the same bundle module.
    six: Mxfp6Kernels,
    pub(crate) dense_mma: bool,
    /// The card's load-time picks ([`crate::autotune`]), installed once;
    /// unset, every launch takes today's rule.
    picks: OnceLock<Picks>,
    /// The fault word of the `Gpu` that owns the context: what the BF16 vector gemvs
    /// (`bf16_gemv_1col_vec`, `bf16_gemv_mcol_vec`) raise into, unlabelled.
    fault: Arc<DeviceBuffer<u32>>,
    /// [`crate::row_prefetch`] of the context's device: the one-column Q8_0 gemvs launch their
    /// `_prefetch` entries.
    row_prefetch: bool,
}

impl Q8F32Kernels {
    /// Load this file's device bundle into `ctx`, raising into `word`, the fault word of the
    /// `Gpu` that owns `ctx` ([`crate::Gpu::fault_word`]); a word of another context is refused.
    /// Load-time only.
    pub fn load(
        ctx: &Arc<CudaContext>,
        word: &Arc<DeviceBuffer<u32>>,
    ) -> Result<Q8F32Kernels, GpuError> {
        let fault = crate::module_fault_word(ctx, word, "Q8F32Kernels::load")?;
        // SAFETY: this package owns the embedded device bundle produced for
        // the module above; the launcher checks its launch contract.
        let module = unsafe { crate::shared_module!(q8f32_kernels, ctx)? };
        Ok(Q8F32Kernels {
            module,
            six: Mxfp6Kernels::load(ctx)?,
            dense_mma: crate::dense_mma(ctx)?,
            picks: OnceLock::new(),
            fault,
            row_prefetch: crate::row_prefetch(ctx)?,
        })
    }

    /// Install `picks` for every later launch: once, before any capture
    /// reads them; a second install is refused by name.
    pub(crate) fn install(&self, picks: Picks) -> Result<(), GpuError> {
        self.picks.set(picks).map_err(|_| {
            GpuError::protocol("Q8F32Kernels::install", "the card holds picks already")
        })
    }

    /// Enqueue `y = W · x` for an F32 weight of `w.rows()` rows × `w.cols()`
    /// (= k) values, against `m` f32 activation columns of k values each.
    /// `y` holds `rows * m` f32, row-major with m outputs per row.
    /// Asynchronous, allocation-free, capturable.
    pub fn enqueue_f32_gemv(
        &self,
        stream: &CudaStream,
        w: &DeviceTensor<f32>,
        x: &DeviceBuffer<f32>,
        m: usize,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let (n_rows, k) = (w.rows(), w.cols());
        check_gemv_geometry("enqueue_f32_gemv", n_rows, k, x.len(), m, y.len())?;
        let what = "enqueue_f32_gemv";
        let n_rows = launch_u32(what, "n_rows", n_rows)?;
        let k = launch_u32(what, "k", k)?;
        let m = launch_u32(what, "m", m)?;
        let prep = self
            .module
            .prepare_f32_gemv(LaunchConfig1D::new(n_rows.div_ceil(8), 256, 0))?;
        self.module
            .f32_gemv(stream, &prep, w.buf(), x, n_rows, k, m, y)?;
        Ok(())
    }

    /// Enqueue [`Self::enqueue_f32_gemv`]'s product in `out`'s layout through
    /// `f32_gemv_mcol`, at any `m` in 1..=8 and `k` a positive multiple of 32;
    /// every output bit for bit `enqueue_f32_gemv`'s, and the F32 tile's
    /// (`Gemm32Kernels::enqueue_f32_tile`). Another geometry is a named `Shape`
    /// error. Asynchronous, allocation-free, capturable.
    pub fn enqueue_f32_gemv_mcol(
        &self,
        stream: &CudaStream,
        a: F32GemvMcolArgs<'_>,
    ) -> Result<(), GpuError> {
        let F32GemvMcolArgs { w, x, m, out, y } = a;
        let what = "enqueue_f32_gemv_mcol";
        let (n_rows, k) = (w.rows(), w.cols());
        check_gemv_geometry(what, n_rows, k, x.len(), m, y.len())?;
        if w.buf().len() < n_rows * k {
            return Err(GpuError::shape(
                what,
                format!("w.len() {} < rows*k = {n_rows}*{k}", w.buf().len()),
            ));
        }
        let n_rows = launch_u32(what, "n_rows", n_rows)?;
        let k = launch_u32(what, "k", k)?;
        let m = launch_u32(what, "m", m)?;
        let (y_row, y_col) = match out {
            GemvOut::RowMajor => (m, 1),
            GemvOut::TokenMajor => (1, n_rows),
        };
        let prep =
            self.module
                .prepare_f32_gemv_mcol(LaunchConfig1D::new(n_rows.div_ceil(8), 256, 0))?;
        self.module
            .f32_gemv_mcol(stream, &prep, w.buf(), x, n_rows, k, m, y_row, y_col, y)?;
        Ok(())
    }

    /// Enqueue [`Self::enqueue_f32_gemv`]'s product for a BF16 weight in its
    /// words (`w` rows × k/2): `y` row-major with `m` outputs a row, each bit
    /// for bit `f32_gemv`'s over the widened rows where [`bf16_vec_walk`] does
    /// not hold; where it does (`k` a multiple of 256, the words 16-byte
    /// aligned) the vector walk adds a row's values in its own order
    /// ([`bf16_vec_lane_partials`]), within rounding of `f32_gemv`'s and
    /// the same bits as the fused entries that fold this gemv
    /// (`norm_proj_bf16`) and as its row list ([`Self::enqueue_bf16_gemv_ids`]).
    /// `k` a positive multiple of 32 and `m` in 1..=8;
    /// another is a named `Shape` error. The vector entries raise
    /// [`FaultSite::VectorView`] (unlabelled) for an activation with no 16-byte view, which this
    /// dispatch never hands them. Asynchronous, allocation-free,
    /// capturable.
    pub fn enqueue_bf16_gemv(
        &self,
        stream: &CudaStream,
        w: &DeviceTensor<u32>,
        x: &DeviceBuffer<f32>,
        m: usize,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        self.enqueue_bf16_gemv_mcol(
            stream,
            Bf16GemvMcolArgs {
                w,
                x,
                m,
                out: GemvOut::RowMajor,
                y,
            },
        )
    }

    /// [`Self::enqueue_bf16_gemv`]'s product in `out`'s layout, with the same
    /// geometry and bit contract. Asynchronous, allocation-free, capturable.
    pub(crate) fn enqueue_bf16_gemv_mcol(
        &self,
        stream: &CudaStream,
        a: Bf16GemvMcolArgs<'_>,
    ) -> Result<(), GpuError> {
        let Bf16GemvMcolArgs { w, x, m, out, y } = a;
        let what = "enqueue_bf16_gemv";
        let (n_rows, k) = (w.rows(), 2 * w.cols());
        check_gemv_geometry(what, n_rows, k, x.len(), m, y.len())?;
        let cols = m;
        let n_rows = launch_u32(what, "n_rows", n_rows)?;
        let k_u32 = launch_u32(what, "k", k)?;
        let m = launch_u32(what, "m", m)?;
        let cfg = LaunchConfig1D::new(n_rows.div_ceil(8), 256, 0);
        let cfg4 = LaunchConfig1D::new(n_rows.div_ceil(4), 128, 0);
        let (y_row, y_col) = match out {
            GemvOut::RowMajor => (m, 1),
            GemvOut::TokenMajor => (1, n_rows),
        };
        let vec_ok = bf16_vec_walk(k, w.buf().cu_deviceptr(), x.cu_deviceptr());
        let fault = crate::sink_over(&self.fault, LAYER_NONE);
        if vec_ok && cols == 1 {
            let prep = self.module.prepare_bf16_gemv_1col_vec(cfg4)?;
            self.module
                .bf16_gemv_1col_vec(stream, &prep, w.buf(), x, n_rows, k_u32, fault, y)?;
        } else if vec_ok && cols >= 2 {
            let prep = self.module.prepare_bf16_gemv_mcol_vec(cfg4)?;
            self.module.bf16_gemv_mcol_vec(
                stream,
                &prep,
                w.buf(),
                x,
                n_rows,
                k_u32,
                m,
                y_row,
                y_col,
                fault,
                y,
            )?;
        } else {
            let prep = self.module.prepare_bf16_gemv(cfg)?;
            self.module
                .bf16_gemv(stream, &prep, w.buf(), x, n_rows, k_u32, m, y_row, y_col, y)?;
        }
        Ok(())
    }

    /// Enqueue `y = W[ids] · x` for a BF16 weight in its words: rows
    /// `ids[..rows]` of the matrix against `m` (1..=8) f32 activation
    /// columns, `y` row-major with m outputs per row, row `i` bit for bit
    /// [`Self::enqueue_bf16_gemv`]'s output row `ids[i]`: the row walk or, where
    /// `bf16_vec_walk` holds, the vector walk, the same choice the gemv makes.
    /// An id at or past the matrix's rows raises [`FaultSite::TokenId`] on the
    /// device and writes its row NaN. Asynchronous, allocation-free, capturable.
    pub fn enqueue_bf16_gemv_ids(
        &self,
        stream: &CudaStream,
        a: Bf16GemvIdsArgs<'_>,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        let what = "enqueue_bf16_gemv_ids";
        let Bf16GemvIdsArgs {
            w,
            ids,
            rows,
            x,
            m,
            y,
        } = a;
        let (n_matrix, k) = (w.rows(), 2 * w.cols());
        if rows > ids.len() || rows > n_matrix {
            return Err(GpuError::shape(
                what,
                format!(
                    "{rows} listed rows: at most the map's {} ids and the matrix's {n_matrix} rows",
                    ids.len()
                ),
            ));
        }
        check_gemv_geometry(what, rows, k, x.len(), m, y.len())?;
        let vec_walk = bf16_vec_walk(k, w.buf().cu_deviceptr(), x.cu_deviceptr());
        let n_rows = launch_u32(what, "rows", rows)?;
        let n_matrix = launch_u32(what, "n_matrix", n_matrix)?;
        let k = launch_u32(what, "k", k)?;
        let m = launch_u32(what, "m", m)?;
        if vec_walk {
            let prep = self.module.prepare_bf16_gemv_ids_vec(LaunchConfig1D::new(
                n_rows.div_ceil(4),
                128,
                0,
            ))?;
            self.module.bf16_gemv_ids_vec(
                stream,
                &prep,
                w.buf(),
                x,
                ids,
                n_rows,
                n_matrix,
                k,
                m,
                fault,
                y,
            )?;
        } else {
            let prep = self.module.prepare_bf16_gemv_ids(LaunchConfig1D::new(
                n_rows.div_ceil(8),
                256,
                0,
            ))?;
            self.module.bf16_gemv_ids(
                stream,
                &prep,
                w.buf(),
                x,
                ids,
                n_rows,
                n_matrix,
                k,
                m,
                fault,
                y,
            )?;
        }
        Ok(())
    }

    /// Enqueue `y[c · rows + r] = Σ_k w[r·k + k'] · x[c·k + k']` for the
    /// first `n` columns of `x`, `w` a BF16 weight of `rows × k` values in its
    /// words (`k = 2 · w.cols()`): the F32 tile (`Gemm32Kernels::enqueue_f32_tile`)
    /// with the values widened as they are staged, every output bit for bit
    /// `f32_gemv`'s over the widened row (the F32 order), which is
    /// [`Self::enqueue_bf16_gemv`]'s for its row and column where
    /// `bf16_vec_walk` does not hold. `k` must be a
    /// positive multiple of the staged line (`crate::gemm::F32_TILE_LINE`)
    /// and `x` 16-byte aligned; another is a named `Shape` error. Asynchronous, allocation-free, capturable.
    pub fn enqueue_bf16_tile(
        &self,
        stream: &CudaStream,
        w: &DeviceTensor<u32>,
        x: &DeviceBuffer<f32>,
        n: usize,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "Q8F32Kernels::enqueue_bf16_tile";
        let t = tile_launch(what, w.rows(), 2 * w.cols(), x, n, y)?;
        let prep =
            self.module
                .prepare_bf16_tile_gemm(LaunchConfig1D::new(t.grid, F32T_THREADS_U32, 0))?;
        self.module
            .bf16_tile_gemm(stream, &prep, w.buf(), x, t.rows, t.k, t.n, y)?;
        Ok(())
    }

    /// Dense prompt product, using BF16 tensor cores on a compute capability 12
    /// device and the exact F32-activation tile on other devices.
    pub fn enqueue_bf16_prompt(
        &self,
        stream: &CudaStream,
        w: &DeviceTensor<u32>,
        x: &DeviceBuffer<f32>,
        n: usize,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        if self.dense_mma {
            self.enqueue_bf16_mma(stream, w, x, n, y)
        } else {
            self.enqueue_bf16_tile(stream, w, x, n, y)
        }
    }

    /// Dense BF16 prompt product with BF16 activations and F32 accumulation.
    /// The weight stays in its stored BF16 words, 16-byte aligned
    /// ([`bf16_mma_launch`]). The cells whose row or column holds an
    /// out-of-range operand replay on the exact owner; every other cell keeps
    /// its MMA value whatever its neighbours hold.
    pub fn enqueue_bf16_mma(
        &self,
        stream: &CudaStream,
        w: &DeviceTensor<u32>,
        x: &DeviceBuffer<f32>,
        n: usize,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let t = bf16_mma_launch("Q8F32Kernels::enqueue_bf16_mma", w, x, n, y)?;
        let prep =
            self.module
                .prepare_bf16_mma_gemm(LaunchConfig1D::new(t.grid, MMA_THREADS, 0))?;
        self.module
            .bf16_mma_gemm(stream, &prep, w.buf(), x, t.rows, t.k, t.n, y)?;
        Ok(())
    }

    /// Enqueue `y = W · x` for a Q8_0 weight in the module doc's device
    /// layout: `qs` `rows × k/4` u32 words and `d` `rows × k/32` f16 scale
    /// bits — against `m` f32 activation columns of `k = d.cols() * 32` values
    /// each (the scale buffer's width fixes k; `qs.cols()` must equal
    /// `d.cols() * 8`). Output layout as `enqueue_f32_gemv`. `m = 1` runs
    /// `q8_0_gemv`, the decode shape; `m > 1` runs `q8_0_gemv_mcol`, so column
    /// c of the output is the `m = 1` launch of column c bit for bit.
    /// Asynchronous, allocation-free, capturable.
    pub fn enqueue_q8_0_gemv(
        &self,
        stream: &CudaStream,
        qs: &DeviceTensor<u32>,
        d: &DeviceTensor<u16>,
        x: &DeviceBuffer<f32>,
        m: usize,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        if m > 1 {
            return self.enqueue_q8_0_gemv_mcol(
                stream,
                Q8_0GemvMcolArgs {
                    qs,
                    d,
                    x,
                    m,
                    out: GemvOut::RowMajor,
                    y,
                },
            );
        }
        let (n_rows, k) = q8_0_launch_dims("enqueue_q8_0_gemv", qs, d, x.len(), m, y.len())?;
        let (m, qs, d) = (&self.module, qs.buf(), d.buf());
        let narrow = LaunchConfig1D::new(n_rows.div_ceil(2), 64, 0);
        let wide = LaunchConfig1D::new(n_rows.div_ceil(8), 256, 0);
        match (n_rows <= 3072, self.row_prefetch) {
            (true, false) => {
                m.q8_0_gemv_w2(
                    stream,
                    &m.prepare_q8_0_gemv_w2(narrow)?,
                    qs,
                    d,
                    x,
                    n_rows,
                    k,
                    y,
                )?;
            }
            (true, true) => {
                let prep = m.prepare_q8_0_gemv_w2_prefetch(narrow)?;
                m.q8_0_gemv_w2_prefetch(stream, &prep, qs, d, x, n_rows, k, y)?;
            }
            (false, false) => {
                m.q8_0_gemv(stream, &m.prepare_q8_0_gemv(wide)?, qs, d, x, n_rows, k, y)?;
            }
            (false, true) => {
                let prep = m.prepare_q8_0_gemv_prefetch(wide)?;
                m.q8_0_gemv_prefetch(stream, &prep, qs, d, x, n_rows, k, y)?;
            }
        }
        Ok(())
    }

    /// Enqueue three Q8_0 one-column gemvs sharing `x` in one launch
    /// (`q8_0_gemv_trio`): bit for bit three `enqueue_q8_0_gemv(..., 1, ...)`
    /// calls. Asynchronous, allocation-free, capturable.
    pub fn enqueue_q8_0_gemv_trio(
        &self,
        stream: &CudaStream,
        w: [(&DeviceTensor<u32>, &DeviceTensor<u16>); 3],
        x: &DeviceBuffer<f32>,
        ys: [&mut DeviceBuffer<f32>; 3],
    ) -> Result<(), GpuError> {
        let what = "enqueue_q8_0_gemv_trio";
        let (n0, k0) = q8_0_launch_dims(what, w[0].0, w[0].1, x.len(), 1, ys[0].len())?;
        let (n1, k1) = q8_0_launch_dims(what, w[1].0, w[1].1, x.len(), 1, ys[1].len())?;
        let (n2, k2) = q8_0_launch_dims(what, w[2].0, w[2].1, x.len(), 1, ys[2].len())?;
        if k0 != k1 || k0 != k2 {
            return Err(GpuError::shape(
                what,
                format!("trio widths differ: {k0}, {k1}, {k2}"),
            ));
        }
        let total = (n0 as usize + n1 as usize + n2 as usize).div_ceil(2);
        let grid = launch_u32(what, "grid", total)?;
        let prep = self
            .module
            .prepare_q8_0_gemv_trio(LaunchConfig1D::new(grid, 64, 0))?;
        let [y0, y1, y2] = ys;
        self.module.q8_0_gemv_trio(
            stream,
            &prep,
            w[0].0.buf(),
            w[0].1.buf(),
            n0,
            w[1].0.buf(),
            w[1].1.buf(),
            n1,
            w[2].0.buf(),
            w[2].1.buf(),
            n2,
            x,
            k0,
            y0,
            y1,
            y2,
        )?;
        Ok(())
    }

    /// Enqueue two Q8_0 one-column gemvs sharing `x` in one launch (`q8_0_gemv_pair`): bit for bit
    /// two `enqueue_q8_0_gemv(..., 1, ...)` calls, for projections of few rows. Weights of two
    /// widths are refused by name. Asynchronous, allocation-free, capturable.
    pub fn enqueue_q8_0_gemv_pair(
        &self,
        stream: &CudaStream,
        w: [(&DeviceTensor<u32>, &DeviceTensor<u16>); 2],
        x: &DeviceBuffer<f32>,
        ys: [&mut DeviceBuffer<f32>; 2],
    ) -> Result<(), GpuError> {
        let what = "enqueue_q8_0_gemv_pair";
        let [y0, y1] = ys;
        let (n0, k0) = q8_0_launch_dims(what, w[0].0, w[0].1, x.len(), 1, y0.len())?;
        let (n1, k1) = q8_0_launch_dims(what, w[1].0, w[1].1, x.len(), 1, y1.len())?;
        if k0 != k1 {
            return Err(GpuError::shape(
                what,
                format!("pair widths differ: {k0}, {k1}"),
            ));
        }
        let grid = launch_u32(what, "grid", (n0 as usize + n1 as usize).div_ceil(2))?;
        let prep = self
            .module
            .prepare_q8_0_gemv_pair(LaunchConfig1D::new(grid, 64, 0))?;
        self.module.q8_0_gemv_pair(
            stream,
            &prep,
            w[0].0.buf(),
            w[0].1.buf(),
            n0,
            w[1].0.buf(),
            w[1].1.buf(),
            n1,
            x,
            k0,
            y0,
            y1,
        )?;
        Ok(())
    }

    /// Enqueue `y = res + W · x` for a Q8_0 weight at one column
    /// (`q8_0_gemv_add`): bit for bit `enqueue_q8_0_gemv` followed by
    /// `elem::add`. Asynchronous, allocation-free, capturable.
    pub fn enqueue_q8_0_gemv_add(
        &self,
        stream: &CudaStream,
        qs: &DeviceTensor<u32>,
        d: &DeviceTensor<u16>,
        x: &DeviceBuffer<f32>,
        res: &DeviceBuffer<f32>,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "enqueue_q8_0_gemv_add";
        let (n_rows, k) = q8_0_launch_dims(what, qs, d, x.len(), 1, y.len())?;
        if res.len() < n_rows as usize {
            return Err(GpuError::shape(
                what,
                format!("res.len() {} < n_rows {n_rows}", res.len()),
            ));
        }
        let prep =
            self.module
                .prepare_q8_0_gemv_add(LaunchConfig1D::new(n_rows.div_ceil(2), 64, 0))?;
        self.module
            .q8_0_gemv_add(stream, &prep, qs.buf(), d.buf(), x, res, n_rows, k, y)?;
        Ok(())
    }

    /// Enqueue `y = relu(W · x)²` for a Q8_0 weight at one column
    /// (`q8_0_gemv_relu_sqr`): bit for bit `enqueue_q8_0_gemv` followed by
    /// `elem::relu_sqr`. Asynchronous, allocation-free, capturable.
    pub fn enqueue_q8_0_gemv_relu_sqr(
        &self,
        stream: &CudaStream,
        qs: &DeviceTensor<u32>,
        d: &DeviceTensor<u16>,
        x: &DeviceBuffer<f32>,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "enqueue_q8_0_gemv_relu_sqr";
        let (n_rows, k) = q8_0_launch_dims(what, qs, d, x.len(), 1, y.len())?;
        let prep = self.module.prepare_q8_0_gemv_relu_sqr(LaunchConfig1D::new(
            n_rows.div_ceil(8),
            256,
            0,
        ))?;
        self.module
            .q8_0_gemv_relu_sqr(stream, &prep, qs.buf(), d.buf(), x, n_rows, k, y)?;
        Ok(())
    }

    /// Enqueue `y = W · xb` for a Q8_0 weight over `m` (`1..=16`) pre-packed BF16
    /// activation columns `xb` (`k` a multiple of 128), token-major (`q8_0_w8a16`).
    /// Asynchronous, allocation-free, capturable.
    pub fn enqueue_q8_0_w8a16(
        &self,
        stream: &CudaStream,
        (qs, d): (&DeviceTensor<u32>, &DeviceTensor<u16>),
        xb: &DeviceBuffer<f32>,
        m: usize,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "enqueue_q8_0_w8a16";
        crate::tensor::check_alignment::<U32x4, _>(what, "qs", qs.buf())?;
        crate::tensor::check_alignment::<U32x4, _>(what, "xb", xb)?;
        let rows = d.rows();
        let n_blk = d.cols();
        let k = n_blk * 32;
        if rows == 0
            || n_blk == 0
            || !k.is_multiple_of(128)
            || qs.rows() != rows
            || qs.cols() != 8 * n_blk
        {
            return Err(GpuError::shape(
                what,
                format!(
                    "Q8_0 planes at K={k} (a multiple of 128) need {rows}x{} codes and \
                     {rows}x{n_blk} scales; got {}x{}",
                    8 * n_blk,
                    qs.rows(),
                    qs.cols()
                ),
            ));
        }
        if !(1..=16).contains(&m) || xb.len() < m * (k / 2) || y.len() < m * rows {
            return Err(GpuError::shape(
                what,
                format!(
                    "1 <= m <= 16, xb >= {}, y >= {}; got m={m}, xb={}, y={}",
                    m * (k / 2),
                    m * rows,
                    xb.len(),
                    y.len()
                ),
            ));
        }
        let grid = launch_u32(what, "grid", rows.div_ceil(16))?;
        let prep = self
            .module
            .prepare_q8_0_w8a16(LaunchConfig1D::new(grid, 256, 0))?;
        self.module.q8_0_w8a16(
            stream,
            &prep,
            qs.buf(),
            d.buf(),
            xb,
            launch_u32(what, "n_rows", rows)?,
            launch_u32(what, "m", m)?,
            launch_u32(what, "n_blk", n_blk)?,
            y,
        )?;
        Ok(())
    }

    /// Enqueue [`Self::enqueue_q8_0_gemv`]'s product through
    /// `q8_0_gemv_mcol` at any `m` in 1..=8 — at `m = 1` too, where the
    /// engine launches `q8_0_gemv` instead and the two agree bit for bit —
    /// writing `y` in `out`'s layout. Asynchronous, allocation-free,
    /// capturable.
    pub fn enqueue_q8_0_gemv_mcol(
        &self,
        stream: &CudaStream,
        a: Q8_0GemvMcolArgs<'_>,
    ) -> Result<(), GpuError> {
        let Q8_0GemvMcolArgs {
            qs,
            d,
            x,
            m,
            out,
            y,
        } = a;
        let what = "enqueue_q8_0_gemv_mcol";
        let (n_rows, k) = q8_0_launch_dims(what, qs, d, x.len(), m, y.len())?;
        let (y_row, y_col) = match out {
            GemvOut::RowMajor => (launch_u32(what, "m", m)?, 1),
            GemvOut::TokenMajor => (1, n_rows),
        };
        self.q8_0_mcol_launch(stream, (qs, d, x), (n_rows, k, m), (y_row, y_col), y)
    }

    /// [`Self::enqueue_q8_0_gemv_mcol`] at any `m` in 1..=[`WIDE_COLS`]: up to 8 columns one
    /// launch, more as launches of 8 columns and the rest, each reading the whole weight, every
    /// column's outputs at the place one launch of `m` columns would write them. A column is the
    /// one-launch column bit for bit: the launches of fewer columns sum each column alike.
    /// Asynchronous, allocation-free, capturable.
    pub fn enqueue_q8_0_gemv_wide(
        &self,
        stream: &CudaStream,
        a: Q8_0GemvMcolArgs<'_>,
    ) -> Result<(), GpuError> {
        let Q8_0GemvMcolArgs {
            qs,
            d,
            x,
            m,
            out,
            y,
        } = a;
        if m <= STAGED_MAX_COLS {
            return self.enqueue_q8_0_gemv_mcol(
                stream,
                Q8_0GemvMcolArgs {
                    qs,
                    d,
                    x,
                    m,
                    out,
                    y,
                },
            );
        }
        let what = "enqueue_q8_0_gemv_wide";
        if m > WIDE_COLS {
            return Err(GpuError::shape(
                what,
                format!("{m} columns; the wide entry takes 1..={WIDE_COLS}"),
            ));
        }
        // The weight's own geometry; the columns' spans are checked below.
        let (n_rows, k) = q8_0_launch_dims(what, qs, d, d.cols() * 32, 1, d.rows())?;
        let (rows, kk) = (n_rows as usize, k as usize);
        let need = m * kk;
        let y_need = rows * m;
        if x.len() < need || y.len() < y_need {
            return Err(GpuError::shape(
                what,
                format!(
                    "x holds {} values and y {}; {m} columns of {kk} need {need} and {y_need}",
                    x.len(),
                    y.len()
                ),
            ));
        }
        let m_u = launch_u32(what, "m", m)?;
        for c0 in (0..m).step_by(STAGED_MAX_COLS) {
            let cols = (m - c0).min(STAGED_MAX_COLS);
            let (at, y_row, y_col) = match out {
                GemvOut::RowMajor => (c0, m_u, 1),
                GemvOut::TokenMajor => (c0 * rows, 1, n_rows),
            };
            let xw = Window::<f32>::of(x, c0 * kk * size_of::<f32>(), cols * kk)?;
            let mut yw = WindowMut::<f32>::of_mut(y, at * size_of::<f32>(), y.len() - at)?;
            self.q8_0_mcol_launch(
                stream,
                (qs, d, &xw),
                (n_rows, k, cols),
                (y_row, y_col),
                &mut yw,
            )?;
        }
        Ok(())
    }

    /// One `q8_0_gemv_mcol` launch of `cols` (1..=8) columns, output `r` of column `c` at
    /// `y[r · y_row + c · y_col]`: the staged entries where `k` and `x` take them.
    fn q8_0_mcol_launch(
        &self,
        stream: &CudaStream,
        (qs, d, x): (&DeviceTensor<u32>, &DeviceTensor<u16>, &DeviceBuffer<f32>),
        (n_rows, k, cols): (u32, u32, usize),
        (y_row, y_col): (u32, u32),
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let m = launch_u32("q8_0_mcol_launch", "m", cols)?;
        let cfg = LaunchConfig1D::new(n_rows.div_ceil(8), 256, 0);
        let staged = (k as usize).is_multiple_of(STAGED_K) && x.cu_deviceptr().is_multiple_of(16);
        if staged && cols == STAGED_COLS {
            let prep = self.module.prepare_q8_0_gemv_mcol_staged(cfg)?;
            self.module.q8_0_gemv_mcol_staged(
                stream,
                &prep,
                qs.buf(),
                d.buf(),
                x,
                n_rows,
                k,
                y_row,
                y_col,
                y,
            )?;
        } else if staged && cols > STAGED_COLS {
            let prep = self.module.prepare_q8_0_gemv_mcol_staged_wide(cfg)?;
            self.module.q8_0_gemv_mcol_staged_wide(
                stream,
                &prep,
                qs.buf(),
                d.buf(),
                x,
                n_rows,
                k,
                m,
                y_row,
                y_col,
                y,
            )?;
        } else {
            let prep = self.module.prepare_q8_0_gemv_mcol(cfg)?;
            self.module.q8_0_gemv_mcol(
                stream,
                &prep,
                qs.buf(),
                d.buf(),
                x,
                n_rows,
                k,
                m,
                y_row,
                y_col,
                y,
            )?;
        }
        Ok(())
    }

    /// An MXFP6 weight's codes at the front of `out` as MXFP8's plane holds them, a byte a value.
    pub fn enqueue_mxfp6_unpack(
        &self,
        stream: &CudaStream,
        w: E4m3Weight<'_>,
        out: &mut DeviceBuffer<u32>,
    ) -> Result<(), GpuError> {
        self.six.enqueue_unpack(stream, w, out)
    }

    /// Project selected MXFP8 or MXFP6 rows with the same layout and ID faults as Q8_0.
    pub fn enqueue_mxfp8_gemv_ids(
        &self,
        stream: &CudaStream,
        a: Mxfp8GemvIdsArgs<'_>,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        let what = "enqueue_mxfp8_gemv_ids";
        let Mxfp8GemvIdsArgs {
            w,
            ids,
            rows,
            x,
            m,
            y,
        } = a;
        let (n_matrix, k) = w.dimensions(what)?;
        if rows > ids.len() || rows > n_matrix {
            return Err(GpuError::shape(
                what,
                format!(
                    "{rows} listed rows: at most {} map IDs and {n_matrix} matrix rows",
                    ids.len()
                ),
            ));
        }
        check_gemv_geometry(what, rows, k, x.len(), m, y.len())?;
        let rows = launch_u32(what, "rows", rows)?;
        let cfg = LaunchConfig1D::new(rows.div_ceil(8), 256, 0);
        let (qs, e) = (w.qs.buf(), w.e.buf());
        let n_matrix = launch_u32(what, "n_matrix", n_matrix)?;
        let (k, m) = (launch_u32(what, "k", k)?, launch_u32(what, "m", m)?);
        match w.scales {
            E4m3Scales::Mxfp8 => {
                let e_cols = launch_u32(what, "e_cols", w.e.cols())?;
                let prep = self.module.prepare_mxfp8_gemv_ids(cfg)?;
                self.module.mxfp8_gemv_ids(
                    stream, &prep, qs, e, x, ids, rows, n_matrix, k, e_cols, m, fault, y,
                )?;
            }
            E4m3Scales::Mxfp6 => {
                let shape = (rows, n_matrix, k, m);
                self.six
                    .gemv_ids(stream, cfg, (qs, e), (x, ids), shape, fault, y)?;
            }
            E4m3Scales::Fp8B128 | E4m3Scales::Fp8Rows => {
                return Err(GpuError::shape(
                    what,
                    format!("a weight of {:?} scales: no entry lists its rows", w.scales),
                ));
            }
        }
        Ok(())
    }

    /// Enqueue `y = W · x` for an E4M3 weight in its two planes (module doc,
    /// [`E4m3Weight`]) against `m` (1..=8) f32 activation columns of `k =
    /// 4 · qs.cols()` values each, with the layout selected by `out`.
    /// `m = 1` runs `mxfp8_gemv` or `fp8_b128_gemv` as
    /// its scales say, `m > 1` the `_mcol` entry, whose column c is the
    /// `m = 1` launch of column c bit for bit; an MXFP8 weight at `m >=`
    /// [`STAGED_COLS`] with `k` a multiple of 512 and `x` from a 16-byte
    /// aligned base runs `mxfp8_gemv_mcol_staged` (`m =` [`STAGED_COLS`]) or
    /// `mxfp8_gemv_mcol_staged_wide`, the same bits, unless the card's
    /// picks name another way for the weight's rows, `k` and `m`
    /// ([`crate::autotune::Mcol`], the same bits). An MXFP6 weight runs its
    /// own entries by the same rule, no pick asked
    /// (`mxfp6::Mxfp6Kernels::enqueue_gemv`). `k` must be
    /// a multiple of the format's block (MXFP8 32, MXFP6 512, FP8_B128 128) and `e`
    /// `ceil(k / 128)` words a row over the same rows
    /// ([`E4m3Weight::dimensions`]); another geometry is a named error. Asynchronous, allocation-free, capturable.
    pub fn enqueue_e4m3_gemv(
        &self,
        stream: &CudaStream,
        a: E4m3GemvArgs<'_>,
    ) -> Result<(), GpuError> {
        self.e4m3_gemv(stream, a, None)
    }

    /// [`Self::enqueue_e4m3_gemv`] by `way` whatever the card picked: what
    /// the picker times. A launch the staged entries cannot take (an
    /// FP8_B128 weight, `k` no multiple of 512, `x` off 16 bytes) runs
    /// the rule's entry under every way.
    pub fn enqueue_e4m3_gemv_way(
        &self,
        stream: &CudaStream,
        a: E4m3GemvArgs<'_>,
        way: Mcol,
    ) -> Result<(), GpuError> {
        self.e4m3_gemv(stream, a, Some(way))
    }

    fn e4m3_gemv(
        &self,
        stream: &CudaStream,
        a: E4m3GemvArgs<'_>,
        way: Option<Mcol>,
    ) -> Result<(), GpuError> {
        let E4m3GemvArgs { w, x, m, out, y } = a;
        let what = "enqueue_e4m3_gemv";
        let (rows, k_len) = w.dimensions(what)?;
        check_gemv_geometry(what, rows, k_len, x.len(), m, y.len())?;
        let n_rows = launch_u32(what, "n_rows", rows)?;
        let k = launch_u32(what, "k", k_len)?;
        let cfg = LaunchConfig1D::new(n_rows.div_ceil(8), 256, 0);
        let (qs, e) = (w.qs.buf(), w.e.buf());
        let module = &self.module;
        if m == 1 {
            match w.scales {
                E4m3Scales::Mxfp8 => {
                    let prep = module.prepare_mxfp8_gemv(cfg)?;
                    let e_cols = launch_u32(what, "e_cols", w.e.cols())?;
                    module
                        .mxfp8_gemv(stream, &prep, qs, e, x, n_rows, k, e_cols, n_rows, 1, 0, y)?;
                }
                E4m3Scales::Mxfp6 => {
                    let a = E4m3GemvArgs { w, x, m, out, y };
                    self.six.enqueue_gemv(stream, a)?;
                }
                E4m3Scales::Fp8B128 | E4m3Scales::Fp8Rows => {
                    let prep = module.prepare_fp8_b128_gemv(cfg)?;
                    module.fp8_b128_gemv(stream, &prep, qs, e, x, n_rows, k, y)?;
                }
            }
            return Ok(());
        }
        let cols = m;
        let m = launch_u32(what, "m", m)?;
        let (y_row, y_col) = match out {
            GemvOut::RowMajor => (m, 1),
            GemvOut::TokenMajor => (1, n_rows),
        };
        let staged = k_len.is_multiple_of(STAGED_K) && x.cu_deviceptr().is_multiple_of(16);
        match w.scales {
            E4m3Scales::Mxfp8 => {
                let l = Mxfp8Cols {
                    qs,
                    e,
                    n_rows,
                    k,
                    e_cols: launch_u32(what, "e_cols", w.e.cols())?,
                    y_strides: (y_row, y_col),
                    cfg,
                };
                let sig = McolSig {
                    rows,
                    k: k_len,
                    m: cols,
                };
                let way =
                    way.unwrap_or_else(|| self.picks.get().map_or(Mcol::Rule, |p| p.mcol(sig)));
                match way {
                    Mcol::Split if staged && cols > STAGED_COLS => {
                        self.mxfp8_cols(stream, &l, x, (STAGED_COLS, true), y)?;
                        let rest = cols - STAGED_COLS;
                        let x_rest = Window::<f32>::of(
                            x,
                            size_of::<f32>() * STAGED_COLS * sig.k,
                            rest * sig.k,
                        )?;
                        let at = match out {
                            GemvOut::RowMajor => STAGED_COLS,
                            GemvOut::TokenMajor => STAGED_COLS * sig.rows,
                        };
                        let mut y_rest =
                            WindowMut::<f32>::of_mut(y, size_of::<f32>() * at, y.len() - at)?;
                        let rest_staged = rest == STAGED_COLS;
                        self.mxfp8_cols(stream, &l, &x_rest, (rest, rest_staged), &mut y_rest)?;
                    }
                    Mcol::Plain => self.mxfp8_cols(stream, &l, x, (cols, false), y)?,
                    _ => self.mxfp8_cols(stream, &l, x, (cols, staged), y)?,
                }
            }
            E4m3Scales::Mxfp6 => {
                let m = cols;
                let a = E4m3GemvArgs { w, x, m, out, y };
                self.six.enqueue_gemv(stream, a)?;
            }
            E4m3Scales::Fp8B128 | E4m3Scales::Fp8Rows => {
                let prep = module.prepare_fp8_b128_gemv_mcol(cfg)?;
                module
                    .fp8_b128_gemv_mcol(stream, &prep, qs, e, x, n_rows, k, m, y_row, y_col, y)?;
            }
        }
        Ok(())
    }

    /// `n` columns of `l`'s weight from `x` into `y` at `l`'s strides: the
    /// staged entry at [`STAGED_COLS`] and the wide stage past it when
    /// `staged`, else `_mcol`.
    fn mxfp8_cols(
        &self,
        stream: &CudaStream,
        l: &Mxfp8Cols<'_>,
        x: &DeviceBuffer<f32>,
        (n, staged): (usize, bool),
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let Mxfp8Cols {
            qs,
            e,
            n_rows,
            k,
            e_cols,
            y_strides: (y_row, y_col),
            cfg,
        } = *l;
        let module = &self.module;
        let m = launch_u32("enqueue_e4m3_gemv", "m", n)?;
        if staged && n == STAGED_COLS {
            let prep = module.prepare_mxfp8_gemv_mcol_staged(cfg)?;
            module.mxfp8_gemv_mcol_staged(
                stream, &prep, qs, e, x, n_rows, k, e_cols, y_row, y_col, y,
            )?;
        } else if staged && n > STAGED_COLS {
            let prep = module.prepare_mxfp8_gemv_mcol_staged_wide(cfg)?;
            module.mxfp8_gemv_mcol_staged_wide(
                stream, &prep, qs, e, x, n_rows, k, e_cols, m, y_row, y_col, y,
            )?;
        } else {
            let prep = module.prepare_mxfp8_gemv_mcol(cfg)?;
            module.mxfp8_gemv_mcol(
                stream, &prep, qs, e, x, n_rows, k, e_cols, m, y_row, y_col, y,
            )?;
        }
        Ok(())
    }

    /// Enqueue the block diagonal of MXFP8 weight `w` at one f32 input: row
    /// `r` against the weight's `k` values of `x` from `(r / rows_per_head) ·
    /// x_head_stride`, the `w.rows() / rows_per_head` groups covering every
    /// row, one f32 a row in `y`. Each is `mxfp8_gemv`'s row on that window,
    /// bit for bit. Another scale format, rows that are not whole groups or
    /// short buffers are named errors. Asynchronous, allocation-free,
    /// capturable.
    pub fn enqueue_mxfp8_gemv_heads(
        &self,
        stream: &CudaStream,
        w: E4m3Weight<'_>,
        x: &DeviceBuffer<f32>,
        (rows_per_head, x_head_stride): (usize, usize),
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "enqueue_mxfp8_gemv_heads";
        if w.scales != E4m3Scales::Mxfp8 {
            return Err(GpuError::shape(
                what,
                "the block diagonal reads MXFP8 planes",
            ));
        }
        let (n_rows, k) = w.dimensions(what)?;
        if rows_per_head == 0 || !n_rows.is_multiple_of(rows_per_head) {
            return Err(GpuError::shape(
                what,
                format!("{n_rows} rows are not whole groups of {rows_per_head}"),
            ));
        }
        let n_heads = n_rows / rows_per_head;
        let need_x = (n_heads - 1)
            .checked_mul(x_head_stride)
            .and_then(|v| v.checked_add(k));
        if need_x.is_none_or(|n| x.len() < n) || y.len() < n_rows {
            return Err(GpuError::shape(
                what,
                format!(
                    "{n_heads} groups of {rows_per_head} rows of {k} values at stride \
                     {x_head_stride}: x.len() {} or y.len() {} is short",
                    x.len(),
                    y.len()
                ),
            ));
        }
        let cfg = LaunchConfig1D::new(launch_u32(what, "n_rows", n_rows)?.div_ceil(8), 256, 0);
        let prep = self.module.prepare_mxfp8_gemv(cfg)?;
        self.module.mxfp8_gemv(
            stream,
            &prep,
            w.qs.buf(),
            w.e.buf(),
            x,
            launch_u32(what, "n_rows", n_rows)?,
            launch_u32(what, "k", k)?,
            launch_u32(what, "e_cols", w.e.cols())?,
            launch_u32(what, "rows_per_head", rows_per_head)?,
            launch_u32(what, "n_heads", n_heads)?,
            launch_u32(what, "x_head_stride", x_head_stride)?,
            y,
        )?;
        Ok(())
    }

    /// Enqueue the per-head Q8_0 gemv over `m` activation columns — the
    /// `m`-column form of `StepKernels::enqueue_q8_0_gemv_heads`, the same
    /// weight planes, head layout and checks, with column c's head `h`
    /// reading `x[c*x_col_stride + h*x_head_stride .. +k]` and writing
    /// `y[c*y_col_stride + h*y_head_stride + y_off + j]` for weight row
    /// `h*rows_per_head + j`. Column c is the `m = 1` launch of that column
    /// bit for bit, and each weight word is read once for all columns. Both
    /// column strides must be multiples of 4 (every window starts 16-byte
    /// aligned), and `y_col_stride` at least one column's span of heads,
    /// `(n_heads-1)*y_head_stride + rows_per_head`, so no two columns share a
    /// slot. Asynchronous, allocation-free, capturable.
    pub fn enqueue_q8_0_gemv_heads_mcol(
        &self,
        stream: &CudaStream,
        a: Q8_0GemvHeadsMcolArgs<'_>,
    ) -> Result<(), GpuError> {
        let what = "enqueue_q8_0_gemv_heads_mcol";
        let Q8_0GemvHeadsMcolArgs {
            qs,
            d,
            x,
            rows_per_head,
            x_head_stride,
            y_head_stride,
            y_off,
            m,
            x_col_stride,
            y_col_stride,
            y,
        } = a;
        let n_rows = d.rows();
        let k = d.cols() * 32;
        let refuse = |detail: String| Err(GpuError::shape(what, detail));
        if n_rows == 0 || k == 0 {
            return refuse(format!(
                "need a non-empty weight, d is {}x{}",
                d.rows(),
                d.cols()
            ));
        }
        if qs.rows() != n_rows || qs.cols() != d.cols() * 8 {
            return refuse(format!(
                "qs is {}x{}, want {}x{} (k/4 words per row, k = d.cols()*32 = {k})",
                qs.rows(),
                qs.cols(),
                n_rows,
                d.cols() * 8
            ));
        }
        if !(1..=8).contains(&m) {
            return refuse(format!("need 1 <= m <= 8, got m={m}"));
        }
        if rows_per_head == 0 || !n_rows.is_multiple_of(rows_per_head) {
            return refuse(format!(
                "n_rows={n_rows} is not a positive multiple of rows_per_head={rows_per_head}"
            ));
        }
        // Off the quad grid the row body takes its scalar walk: the same sums
        // at a quarter of the load width, which the launcher refuses.
        if !x_head_stride.is_multiple_of(4) || !x_col_stride.is_multiple_of(4) {
            return refuse(format!(
                "x_head_stride={x_head_stride} and x_col_stride={x_col_stride} must be multiples \
                 of 4: every window starts 16-byte aligned"
            ));
        }
        let n_heads = n_rows / rows_per_head;
        let heads_span = (n_heads - 1) * y_head_stride + rows_per_head;
        if m > 1 && y_col_stride < heads_span {
            return refuse(format!(
                "y_col_stride={y_col_stride} < (n_heads-1)*y_head_stride + rows_per_head = \
                 {heads_span}: two columns would share a slot"
            ));
        }
        let x_need = (m - 1) * x_col_stride + (n_heads - 1) * x_head_stride + k;
        if x.len() < x_need {
            return refuse(format!(
                "x.len() {} < (m-1)*x_col_stride + (n_heads-1)*x_head_stride + k = {x_need}",
                x.len()
            ));
        }
        let y_need = (m - 1) * y_col_stride + y_off + heads_span;
        if y.len() < y_need {
            return refuse(format!(
                "y.len() {} < (m-1)*y_col_stride + y_off + (n_heads-1)*y_head_stride + \
                 rows_per_head = {y_need}",
                y.len()
            ));
        }
        let n_rows = launch_u32(what, "n_rows", n_rows)?;
        let prep = self
            .module
            .prepare_q8_0_gemv_heads_mcol(LaunchConfig1D::new(n_rows.div_ceil(8), 256, 0))?;
        self.module.q8_0_gemv_heads_mcol(
            stream,
            &prep,
            qs.buf(),
            d.buf(),
            x,
            n_rows,
            launch_u32(what, "k", k)?,
            launch_u32(what, "n_heads", n_heads)?,
            launch_u32(what, "rows_per_head", rows_per_head)?,
            launch_u32(what, "x_head_stride", x_head_stride)?,
            launch_u32(what, "y_head_stride", y_head_stride)?,
            launch_u32(what, "y_off", y_off)?,
            launch_u32(what, "m", m)?,
            launch_u32(what, "x_col_stride", x_col_stride)?,
            launch_u32(what, "y_col_stride", y_col_stride)?,
            y,
        )?;
        Ok(())
    }

    /// Enqueue the Q8_0 expert-select gemv (the module doc's
    /// `q8_0_gemv_sel_f32`) over the stack in the planes `qs` and `d`: slot
    /// `s` writes `y[s · rows_per_expert ..][..rows_per_expert]` as the rows
    /// of expert `sel[s]` dotted with activation column `s / slots_per_col`
    /// ([`SelArgs`]), `k = d.cols() · 32` values a column. An id past the
    /// stack raises on `fault` and writes its slot NaN. Asynchronous,
    /// allocation-free, capturable.
    pub fn enqueue_q8_0_gemv_sel_f32(
        &self,
        stream: &CudaStream,
        (qs, d): (&DeviceTensor<u32>, &DeviceTensor<u16>),
        a: &SelArgs<'_>,
        fault: FaultSink,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "enqueue_q8_0_gemv_sel_f32";
        let (rows, k) = (d.rows(), d.cols() * 32);
        if k == 0 || qs.rows() != rows || qs.cols() != d.cols() * 8 {
            return Err(GpuError::shape(
                what,
                format!(
                    "Q8_0 planes qs {}x{} and d {}x{}: equal rows, 8 words a scale, k >= 32",
                    qs.rows(),
                    qs.cols(),
                    d.rows(),
                    d.cols()
                ),
            ));
        }
        let l = sel_launch(what, rows, k, a, y.len())?;
        let prep = self
            .module
            .prepare_q8_0_gemv_sel_f32(LaunchConfig1D::new(l.grid, 256, 0))?;
        self.module.q8_0_gemv_sel_f32(
            stream,
            &prep,
            qs.buf(),
            d.buf(),
            a.x,
            a.sel,
            l.n_experts,
            l.rpe,
            l.n_slots,
            l.m_cols,
            l.spc,
            l.k,
            fault,
            y,
        )?;
        Ok(())
    }

    /// Selected NVFP4 rows over f32 activations, without an activation quantization pass.
    pub fn enqueue_nvfp4_gemv_sel_f32(
        &self,
        stream: &CudaStream,
        w: crate::mxfp4_sel::Nvfp4Stack<'_>,
        a: &SelArgs<'_>,
        fault: FaultSink,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "enqueue_nvfp4_gemv_sel_f32";
        let k =
            w.qs.cols()
                .checked_mul(8)
                .ok_or_else(|| GpuError::shape(what, "NVFP4 width overflows"))?;
        w.experts(what, k, a.rows_per_expert)?;
        let l = sel_launch(what, w.qs.rows(), k, a, y.len())?;
        let prep = self
            .module
            .prepare_nvfp4_gemv_sel_f32(LaunchConfig1D::new(l.grid, 256, 0))?;
        self.module.nvfp4_gemv_sel_f32(
            stream,
            &prep,
            w.qs.buf(),
            w.e.buf(),
            w.scales.buf(),
            a.x,
            a.sel,
            l.n_experts,
            l.rpe,
            l.n_slots,
            l.m_cols,
            l.spc,
            l.k,
            fault,
            y,
        )?;
        Ok(())
    }

    /// [`Self::enqueue_q8_0_gemv_sel_f32`] over an E4M3 stack in its two
    /// planes (`k = 4 · w.qs.cols()`, a multiple of 128): FP8_B128's
    /// `fp8_b128_gemv_sel_f32`. An MXFP8 stack has no expert-select entry
    /// and is refused by name. Asynchronous, allocation-free, capturable.
    pub fn enqueue_e4m3_gemv_sel_f32(
        &self,
        stream: &CudaStream,
        w: E4m3Weight<'_>,
        a: &SelArgs<'_>,
        fault: FaultSink,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "enqueue_e4m3_gemv_sel_f32";
        let (rows, k) = w.dimensions(what)?;
        if w.scales.ggml() != GgmlType::FP8_B128 {
            return Err(GpuError::shape(
                what,
                format!("a {} stack has no expert-select entry", w.scales.ggml()),
            ));
        }
        let l = sel_launch(what, rows, k, a, y.len())?;
        let prep = self
            .module
            .prepare_fp8_b128_gemv_sel_f32(LaunchConfig1D::new(l.grid, 256, 0))?;
        self.module.fp8_b128_gemv_sel_f32(
            stream,
            &prep,
            w.qs.buf(),
            w.e.buf(),
            a.x,
            a.sel,
            l.n_experts,
            l.rpe,
            l.n_slots,
            l.m_cols,
            l.spc,
            l.k,
            fault,
            y,
        )?;
        Ok(())
    }

    /// Enqueue `y = W[ids] · x`: rows `ids[..rows]` of a Q8_0 matrix in the
    /// module doc's device layout, read in place, against `m` f32 activation
    /// columns of `k = d.cols() * 32` values each — `m = 1` through
    /// `q8_0_gemv_ids`, the decode shape, `m > 1` through
    /// `q8_0_gemv_ids_mcol`, as [`Self::enqueue_q8_0_gemv`] splits them.
    /// `y` holds `rows * m` f32, row-major with m outputs per row, row `i`
    /// bit for bit [`Self::enqueue_q8_0_gemv`]'s output row `ids[i]`. An id
    /// at or past the matrix's rows raises [`FaultSite::TokenId`] on the
    /// device and writes its row NaN. Asynchronous, allocation-free,
    /// capturable.
    pub fn enqueue_q8_0_gemv_ids(
        &self,
        stream: &CudaStream,
        a: Q8_0GemvIdsArgs<'_>,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        let what = "enqueue_q8_0_gemv_ids";
        let Q8_0GemvIdsArgs {
            qs,
            d,
            ids,
            rows,
            x,
            m,
            y,
        } = a;
        let (n_matrix, k) = (d.rows(), d.cols() * 32);
        if qs.rows() != n_matrix || qs.cols() != d.cols() * 8 {
            return Err(GpuError::shape(
                what,
                format!(
                    "qs is {}x{}, want {}x{} (k/4 words per row, k = d.cols()*32 = {k})",
                    qs.rows(),
                    qs.cols(),
                    n_matrix,
                    d.cols() * 8
                ),
            ));
        }
        if rows > ids.len() || rows > n_matrix {
            return Err(GpuError::shape(
                what,
                format!(
                    "{rows} listed rows: at most the map's {} ids and the matrix's {n_matrix} rows",
                    ids.len()
                ),
            ));
        }
        check_gemv_geometry(what, rows, k, x.len(), m, y.len())?;
        let n_rows = launch_u32(what, "rows", rows)?;
        let n_matrix = launch_u32(what, "n_matrix", n_matrix)?;
        let k = launch_u32(what, "k", k)?;
        let grid = LaunchConfig1D::new(n_rows.div_ceil(8), 256, 0);
        if m == 1 {
            let prep = self.module.prepare_q8_0_gemv_ids(grid)?;
            self.module.q8_0_gemv_ids(
                stream,
                &prep,
                qs.buf(),
                d.buf(),
                x,
                ids,
                n_rows,
                n_matrix,
                k,
                fault,
                y,
            )?;
            return Ok(());
        }
        let prep = self.module.prepare_q8_0_gemv_ids_mcol(grid)?;
        self.module.q8_0_gemv_ids_mcol(
            stream,
            &prep,
            qs.buf(),
            d.buf(),
            x,
            ids,
            n_rows,
            n_matrix,
            k,
            launch_u32(what, "m", m)?,
            fault,
            y,
        )?;
        Ok(())
    }
}

/// [`Q8F32Kernels::enqueue_bf16_gemv_ids`]'s arguments: the BF16 words of
/// the whole matrix, the row → matrix row map and how many of its rows the
/// launch reads, `m` activation columns (1..=8), and the output.
pub struct Bf16GemvIdsArgs<'a> {
    pub w: &'a DeviceTensor<u32>,
    pub ids: &'a DeviceBuffer<u32>,
    pub rows: usize,
    pub x: &'a DeviceBuffer<f32>,
    pub m: usize,
    pub y: &'a mut DeviceBuffer<f32>,
}

/// Selected rows of an MXFP8 or MXFP6 matrix, read in place, with row-major output.
pub struct Mxfp8GemvIdsArgs<'a> {
    pub w: E4m3Weight<'a>,
    pub ids: &'a DeviceBuffer<u32>,
    pub rows: usize,
    pub x: &'a DeviceBuffer<f32>,
    pub m: usize,
    pub y: &'a mut DeviceBuffer<f32>,
}

/// [`Q8F32Kernels::enqueue_q8_0_gemv_ids`]'s arguments: the Q8_0 planes of
/// the whole matrix as [`Q8F32Kernels::enqueue_q8_0_gemv`] takes them, the
/// row → matrix row map and how many of its rows the launch reads, `m`
/// activation columns (1..=8), and the output.
pub struct Q8_0GemvIdsArgs<'a> {
    pub qs: &'a DeviceTensor<u32>,
    pub d: &'a DeviceTensor<u16>,
    pub ids: &'a DeviceBuffer<u32>,
    pub rows: usize,
    pub x: &'a DeviceBuffer<f32>,
    pub m: usize,
    pub y: &'a mut DeviceBuffer<f32>,
}

/// The expert-select gemvs' arguments beside the stack
/// ([`Q8F32Kernels::enqueue_q8_0_gemv_sel_f32`],
/// [`Q8F32Kernels::enqueue_e4m3_gemv_sel_f32`]): the f32 activation columns,
/// an id a slot (read on the device at each launch), the slots, the stack's
/// rows an expert, and how many consecutive slots read one column (a token's
/// routed slots for a gate or an up; 1 for a down, which reads its slot's
/// own column).
pub struct SelArgs<'a> {
    pub x: &'a DeviceBuffer<f32>,
    pub sel: &'a DeviceBuffer<u32>,
    pub n_slots: usize,
    pub rows_per_expert: usize,
    pub slots_per_col: usize,
}

/// An expert-select launch's grid and `u32` arguments.
struct SelLaunch {
    grid: u32,
    n_experts: u32,
    rpe: u32,
    n_slots: u32,
    m_cols: u32,
    spc: u32,
    k: u32,
}

/// The checks both expert-select launchers share, over a stack of `rows`
/// rows of `k` values: the rows a positive multiple of the rows an expert, at
/// least one slot and one slot a column, `sel` an id a slot, `x` the columns
/// the slots read and `y` a row a slot's row; each failure a named `Shape`
/// error as `what`'s.
fn sel_launch(
    what: &'static str,
    rows: usize,
    k: usize,
    a: &SelArgs<'_>,
    y_len: usize,
) -> Result<SelLaunch, GpuError> {
    let (n_slots, rpe, spc) = (a.n_slots, a.rows_per_expert, a.slots_per_col);
    if rpe == 0 || rows == 0 || !rows.is_multiple_of(rpe) {
        return Err(GpuError::shape(
            what,
            format!("{rows} stack rows are not a positive multiple of {rpe} rows an expert"),
        ));
    }
    let m_cols = n_slots.div_ceil(spc.max(1));
    let (Some(x_len), Some(out)) = (m_cols.checked_mul(k), n_slots.checked_mul(rpe)) else {
        return Err(GpuError::shape(
            what,
            format!("{n_slots} slots of {rpe} rows or {m_cols} columns of {k} overflow"),
        ));
    };
    if n_slots == 0 || spc == 0 || a.sel.len() < n_slots || a.x.len() < x_len || y_len < out {
        return Err(GpuError::shape(
            what,
            format!(
                "{n_slots} slots (at least one) at {spc} a column (at least one): sel.len() {} \
                 >= {n_slots}, x.len() {} >= {m_cols} columns of {k}, y.len() {y_len} >= {out}",
                a.sel.len(),
                a.x.len(),
            ),
        ));
    }
    Ok(SelLaunch {
        grid: launch_u32(what, "grid", out.div_ceil(8))?,
        n_experts: launch_u32(what, "n_experts", rows / rpe)?,
        rpe: launch_u32(what, "rows_per_expert", rpe)?,
        n_slots: launch_u32(what, "n_slots", n_slots)?,
        m_cols: launch_u32(what, "m_cols", m_cols)?,
        spc: launch_u32(what, "slots_per_col", spc)?,
        k: launch_u32(what, "k", k)?,
    })
}

/// Where an m-column gemv writes row r's column c.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GemvOut {
    /// `y[r·m + c]`: every gemv's layout, `m` outputs per row.
    RowMajor,
    /// `y[c·rows + r]`: column c's `rows` outputs together — the token-major
    /// order the step's element ops read.
    TokenMajor,
}

/// [`Q8F32Kernels::enqueue_bf16_gemv_mcol`]'s arguments: the BF16 words,
/// `m` activation columns (1..=8), and the output layout.
pub(crate) struct Bf16GemvMcolArgs<'a> {
    pub w: &'a DeviceTensor<u32>,
    pub x: &'a DeviceBuffer<f32>,
    pub m: usize,
    pub out: GemvOut,
    pub y: &'a mut DeviceBuffer<f32>,
}

/// [`Q8F32Kernels::enqueue_q8_0_gemv_mcol`]'s arguments: the Q8_0 planes as
/// [`Q8F32Kernels::enqueue_q8_0_gemv`] takes them, `m` activation columns
/// (1..=8), and the output layout.
pub struct Q8_0GemvMcolArgs<'a> {
    pub qs: &'a DeviceTensor<u32>,
    pub d: &'a DeviceTensor<u16>,
    pub x: &'a DeviceBuffer<f32>,
    pub m: usize,
    pub out: GemvOut,
    pub y: &'a mut DeviceBuffer<f32>,
}

/// [`Q8F32Kernels::enqueue_f32_gemv_mcol`]'s arguments: an F32 weight of
/// `w.rows()` rows of `w.cols()` (= k) values, `m` activation columns
/// (1..=8) and the output layout.
pub struct F32GemvMcolArgs<'a> {
    pub w: &'a DeviceTensor<f32>,
    pub x: &'a DeviceBuffer<f32>,
    pub m: usize,
    pub out: GemvOut,
    pub y: &'a mut DeviceBuffer<f32>,
}

/// The block scales an E4M3 weight's `e` plane holds, which name its file
/// type and the entries that read it (module doc).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum E4m3Scales {
    /// MXFP8 (`GgmlType::MXFP8`): a 32-value block's E8M0 byte, four to a
    /// word ([`Mxfp8Bytes`]).
    Mxfp8,
    /// MXFP6 (`GgmlType::MXFP6`): [`E4m3Scales::Mxfp8`]'s, over codes of six
    /// bits ([`crate::mxfp6`]).
    Mxfp6,
    /// FP8_B128 (`GgmlType::FP8_B128`): a 128-value block's f32 scale, one a
    /// word ([`Fp8B128Bytes`]).
    Fp8B128,
    /// [`E4m3Scales::Fp8B128`]'s planes where every row holds one scale in
    /// all its blocks, as a file with one scale a tensor or a row gives.
    Fp8Rows,
}

impl E4m3Scales {
    /// The file type a weight of these scales comes from.
    #[must_use]
    pub fn ggml(self) -> GgmlType {
        match self {
            E4m3Scales::Mxfp8 => GgmlType::MXFP8,
            E4m3Scales::Mxfp6 => GgmlType::MXFP6,
            E4m3Scales::Fp8B128 | E4m3Scales::Fp8Rows => GgmlType::FP8_B128,
        }
    }

    /// The file's record.
    pub(crate) fn planes(self) -> Format {
        match self {
            E4m3Scales::Mxfp8 => Format::Mxfp8,
            E4m3Scales::Mxfp6 => Format::Mxfp6,
            E4m3Scales::Fp8B128 | E4m3Scales::Fp8Rows => Format::Fp8B128,
        }
    }

    /// The values of a record, which a row holds whole numbers of.
    pub(crate) fn block(self) -> usize {
        match self {
            E4m3Scales::Mxfp6 => mxfp6::GROUP,
            // A record's code bytes are its values, one byte each.
            E4m3Scales::Mxfp8 | E4m3Scales::Fp8B128 | E4m3Scales::Fp8Rows => {
                self.planes().code_bytes()
            }
        }
    }

    /// The words of a row of `k` values, whole records, in the `qs` plane.
    pub(crate) fn code_cols(self, k: usize) -> usize {
        k / self.block() * (self.planes().code_bytes() / 4)
    }

    /// The values of a row of `cols` words of the `qs` plane, `None` where
    /// they are not whole code words or overflow.
    fn values(self, cols: usize) -> Option<usize> {
        match self {
            E4m3Scales::Mxfp6 if !cols.is_multiple_of(mxfp6::GROUP_WORDS) => None,
            E4m3Scales::Mxfp6 => (cols / mxfp6::GROUP_WORDS).checked_mul(mxfp6::GROUP),
            E4m3Scales::Mxfp8 | E4m3Scales::Fp8B128 | E4m3Scales::Fp8Rows => cols.checked_mul(4),
        }
    }

    /// The scales of FP8_B128 planes whose rows do, or do not, each hold one.
    pub(crate) fn fp8(one_a_row: bool) -> E4m3Scales {
        if one_a_row {
            E4m3Scales::Fp8Rows
        } else {
            E4m3Scales::Fp8B128
        }
    }

    /// Whether the native W8A8 tile takes the scales: a block's own power of
    /// two, or one scale a row.
    pub(crate) fn native(self) -> bool {
        match self {
            E4m3Scales::Mxfp8 | E4m3Scales::Mxfp6 | E4m3Scales::Fp8Rows => true,
            E4m3Scales::Fp8B128 => false,
        }
    }

    /// The `e` plane's words a row of `k` values (a whole number of the
    /// format's blocks) in either format: `ceil(k / 128)`, MXFP8's last word
    /// holding the blocks of a row's tail and zero past them.
    #[must_use]
    pub fn e_cols(k: usize) -> usize {
        k.div_ceil(128)
    }
}

/// An E4M3 weight resident in its two planes ([`e4m3_planes`]): `qs` rows
/// × `k / 4` words of value bytes (MXFP6's `3k / 16` of its codes), `e` rows ×
/// `ceil(k / 128)` words of the block scales `scales` names
/// ([`E4m3Scales::e_cols`]).
#[derive(Clone, Copy)]
pub struct E4m3Weight<'a> {
    pub qs: &'a DeviceTensor<u32>,
    pub e: &'a DeviceTensor<u32>,
    pub scales: E4m3Scales,
}

impl E4m3Weight<'_> {
    /// Check plane alignment and matching shapes; return rows and k: `k` a
    /// positive multiple of the format's block (MXFP8 32, MXFP6 512, FP8_B128
    /// 128) and `e` [`E4m3Scales::e_cols`] words a row.
    pub(crate) fn dimensions(self, what: &'static str) -> Result<(usize, usize), GpuError> {
        let rows = self.qs.rows();
        let k = self.scales.values(self.qs.cols()).ok_or_else(|| {
            GpuError::shape(
                what,
                format!(
                    "E4M3 planes: {} words a row are no k of {:?} codes",
                    self.qs.cols(),
                    self.scales
                ),
            )
        })?;
        let (block, e_cols) = (self.scales.block(), E4m3Scales::e_cols(k));
        if rows == 0
            || k == 0
            || !k.is_multiple_of(block)
            || self.e.rows() != rows
            || self.e.cols() != e_cols
        {
            return Err(GpuError::shape(
                what,
                format!(
                    "E4M3 planes: rows={rows} must be positive, k={k} a positive multiple of {block} and e {rows}x{e_cols}; got {}x{}",
                    self.e.rows(),
                    self.e.cols()
                ),
            ));
        }
        Ok((rows, k))
    }

    /// [`E4m3Weight::dimensions`] for an entry that walks whole 128-value
    /// records (the wide tiles): a `k` off 128 is refused by name.
    pub(crate) fn records(self, what: &'static str) -> Result<(usize, usize), GpuError> {
        let (rows, k) = self.dimensions(what)?;
        if !k.is_multiple_of(128) {
            return Err(GpuError::shape(
                what,
                format!("E4M3 planes of k={k}: this entry reads whole 128-value records"),
            ));
        }
        Ok((rows, k))
    }
}

/// An MXFP8 m-column launch's fixed parts: the planes, the geometry, row
/// r's column c at `y[r·y_strides.0 + c·y_strides.1]`, and the grid.
#[derive(Clone, Copy)]
struct Mxfp8Cols<'a> {
    qs: &'a DeviceBuffer<u32>,
    e: &'a DeviceBuffer<u32>,
    n_rows: u32,
    k: u32,
    e_cols: u32,
    y_strides: (u32, u32),
    cfg: LaunchConfig1D,
}

/// [`Q8F32Kernels::enqueue_e4m3_gemv`]'s arguments: the weight, `m`
/// activation columns (1..=8) of `x`, and the token-major output.
pub struct E4m3GemvArgs<'a> {
    pub w: E4m3Weight<'a>,
    pub x: &'a DeviceBuffer<f32>,
    pub m: usize,
    pub out: GemvOut,
    pub y: &'a mut DeviceBuffer<f32>,
}

/// The two planes of `rows` rows of `k` values of an E4M3 file type
/// (`scales.ggml()`, `bytes` exactly the rows'): `qs` the code bytes in row
/// order as little-endian words, `k / 4` a row (MXFP6 `3k / 16`), and `e` one word a 128
/// values, `ceil(k / 128)` a row: MXFP8's four scale bytes of those values
/// in block order (a row's last word zero past its blocks), or FP8_B128's
/// block scale. `k` must be a positive multiple of the type's block (MXFP8
/// 32, MXFP6 512, FP8_B128 128); a block the type's check refuses
/// (`gguf::quant::check_mxfp8`, `check_mxfp6`, `check_fp8_b128`) is refused by
/// name with its row.
pub fn e4m3_planes(
    scales: E4m3Scales,
    bytes: &[u8],
    rows: usize,
    k: usize,
) -> Result<(Vec<u32>, Vec<u32>), GpuError> {
    let what = "q8f32::e4m3_planes";
    let (ty, format) = (scales.ggml(), scales.planes());
    let block = scales.block();
    if rows == 0 || k == 0 || !k.is_multiple_of(block) {
        return Err(GpuError::shape(
            what,
            format!("rows {rows} must be positive and k {k} a positive multiple of {block}"),
        ));
    }
    let row_bytes = (k / block)
        .checked_mul(format.record_bytes())
        .ok_or_else(|| GpuError::shape(what, format!("{ty} row byte count overflows")))?;
    let Some(want) = rows.checked_mul(row_bytes) else {
        return Err(GpuError::shape(
            what,
            format!("{rows} rows of {k} {ty} values: the byte count overflows"),
        ));
    };
    if bytes.len() != want {
        return Err(GpuError::shape(
            what,
            format!(
                "{} bytes for {rows} rows of {k} {ty} values, want {want}",
                bytes.len()
            ),
        ));
    }
    planes::split_vecs(what, format, k / block, rows, bytes)
}

/// [`Q8F32Kernels::enqueue_q8_0_gemv_heads_mcol`]'s arguments. The strides
/// and the offset count f32 elements, `rows_per_head` weight rows; `m` is
/// the column count, 1..=8.
pub struct Q8_0GemvHeadsMcolArgs<'a> {
    pub qs: &'a DeviceTensor<u32>,
    pub d: &'a DeviceTensor<u16>,
    pub x: &'a DeviceBuffer<f32>,
    pub rows_per_head: usize,
    pub x_head_stride: usize,
    pub y_head_stride: usize,
    pub y_off: usize,
    pub m: usize,
    pub x_col_stride: usize,
    pub y_col_stride: usize,
    pub y: &'a mut DeviceBuffer<f32>,
}

/// The two Q8_0 gemv launchers' shared checks: geometry as
/// [`check_gemv_geometry`] with `k = d.cols() * 32`, and `qs` the matching
/// word plane. Returns `(n_rows, k)` as the launch's `u32`s; `m` is checked
/// here but converted only by the launcher that passes it on.
fn q8_0_launch_dims(
    what: &'static str,
    qs: &DeviceTensor<u32>,
    d: &DeviceTensor<u16>,
    x_len: usize,
    m: usize,
    y_len: usize,
) -> Result<(u32, u32), GpuError> {
    let n_rows = d.rows();
    let k = d.cols() * 32;
    check_gemv_geometry(what, n_rows, k, x_len, m, y_len)?;
    if qs.rows() != n_rows || qs.cols() != d.cols() * 8 {
        return Err(GpuError::shape(
            what,
            format!(
                "qs is {}x{}, want {}x{} (k/4 words per row, k = d.cols()*32 = {k})",
                qs.rows(),
                qs.cols(),
                n_rows,
                d.cols() * 8
            ),
        ));
    }
    Ok((
        launch_u32(what, "n_rows", n_rows)?,
        launch_u32(what, "k", k)?,
    ))
}

/// Reject geometry the gemvs' launch contracts do not cover: every body
/// walks the row in 32-value blocks, so k must be a positive multiple of 32,
/// rows >= 1, and all support 1..=8 columns.
pub(crate) fn check_gemv_geometry(
    what: &'static str,
    n_rows: usize,
    k: usize,
    x_len: usize,
    m: usize,
    y_len: usize,
) -> Result<(), GpuError> {
    if n_rows == 0 || k == 0 || !k.is_multiple_of(32) {
        return Err(GpuError::shape(
            what,
            format!("need n_rows >= 1 and k a positive multiple of 32, got n_rows={n_rows} k={k}"),
        ));
    }
    if !(1..=8).contains(&m) {
        return Err(GpuError::shape(
            what,
            format!("need 1 <= m <= 8, got m={m}"),
        ));
    }
    let (Some(x_need), Some(y_need)) = (m.checked_mul(k), n_rows.checked_mul(m)) else {
        return Err(GpuError::shape(
            what,
            format!("m*k = {m}*{k} or n_rows*m = {n_rows}*{m} overflows"),
        ));
    };
    if x_len < x_need {
        return Err(GpuError::shape(
            what,
            format!("x.len() {x_len} < m*k = {x_need}"),
        ));
    }
    if y_len < y_need {
        return Err(GpuError::shape(
            what,
            format!("y.len() {y_len} < n_rows*m = {y_need}"),
        ));
    }
    Ok(())
}

/// Quantize BF16 rows to E4M3 with one upward-rounded E8M0 scale per 32 values.
pub(crate) fn bf16_mxfp8_planes(
    src: &[u8],
    rows: usize,
    k: usize,
) -> Result<(Vec<u32>, Vec<u32>), GpuError> {
    const WHAT: &str = "bf16_mxfp8_planes";
    let count = rows
        .checked_mul(k)
        .ok_or_else(|| GpuError::shape(WHAT, "value count passes usize"))?;
    if rows == 0 || k == 0 || !k.is_multiple_of(32) || count.checked_mul(2) != Some(src.len()) {
        return Err(GpuError::shape(
            WHAT,
            format!("{rows} rows of {k} do not match {} BF16 bytes", src.len()),
        ));
    }
    let (row_blocks, e_cols) = (k / 32, E4m3Scales::e_cols(k));
    pack_planes(
        WHAT,
        src,
        (rows, 2 * k),
        [k / 4, e_cols],
        |first, src, qs, scales| {
            for (local, bytes) in src.as_chunks::<64>().0.iter().enumerate() {
                let block = first * row_blocks + local;
                // The block's scale byte: byte b % 4 of word b / 4 of its row's words.
                let (row, b) = (local / row_blocks, local % row_blocks);
                let values: [f32; 32] = std::array::from_fn(|i| {
                    f32::from_bits(
                        u32::from(u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]])) << 16,
                    )
                });
                if !values.iter().all(|v| v.is_finite()) {
                    return Err(format!("block {block} has a non-finite value"));
                }
                let amax = values.iter().fold(f32::MIN_POSITIVE, |a, v| a.max(v.abs()));
                let exponent = ((amax / 448.0).log2().ceil() as i32).clamp(-127, 127);
                scales[row * e_cols + b / 4] |= ((exponent + 127) as u32) << (8 * (b % 4));
                let scale = 2.0f32.powi(exponent);
                let inverse = 2.0f32.powi(-exponent);
                for (i, value) in values.into_iter().enumerate() {
                    let magnitude = (value * inverse).abs();
                    let code = if magnitude < 1.0 / 64.0 {
                        (magnitude * 512.0).round_ties_even() as u32
                    } else {
                        let bits = magnitude.to_bits() - (120 << 23);
                        let kept = bits >> 20;
                        let tail = bits & 0x000f_ffff;
                        (kept
                            + u32::from(
                                tail > 0x0008_0000 || (tail == 0x0008_0000 && kept & 1 != 0),
                            ))
                        .min(126)
                    };
                    if !(Mxfp8Bytes::value(code) * scale).is_finite() {
                        return Err(format!("block {block} rounds a value past f32's range"));
                    }
                    let signed = code | ((value.to_bits() >> 24) & 0x80);
                    let at = local * 32 + i;
                    qs[at / 4] |= signed << (8 * (at % 4));
                }
            }
            Ok(())
        },
    )
}

#[cfg(test)]
mod tests {
    use super::{
        Bf16Words, ByteBlocks, DeviceBuffer, E4m3Scales, FaultSite, Fp8B128Bytes, LAYER_NONE,
        LaunchConfig1D, Mxfp8Bytes, Window, bf16_mxfp8_planes, bf16_vec_walk, check_gemv_geometry,
        e4m3_planes, f32_lane_partial_1col_w32, f32_lane_partials, f32_lane_partials_view,
        q8_0_lane_partial_1col, q8_0_lane_partials_mcol, q8_0_row_spans,
    };
    use gguf::quant::{GgmlType, dequant_row};

    /// The width arm of the walk choice: a row of a positive multiple of 256 values takes the
    /// vector walk and every other width the row walk, both bases on a 16-byte line.
    #[test]
    fn the_bf16_walk_choice_refuses_a_width_off_the_256_step() {
        for k in (0..=4096).step_by(32) {
            let want = k > 0 && k % 256 == 0;
            assert_eq!(bf16_vec_walk(k, 0, 0), want, "k={k}");
            assert_eq!(
                bf16_vec_walk(k, 4096, 16),
                want,
                "k={k} on other aligned bases"
            );
        }
        for k in [1, 255, 257, 320, 2272] {
            assert!(!bf16_vec_walk(k, 0, 0), "k={k}");
        }
    }

    /// The words arm: a base off a 16-byte line takes the row walk at a width the vector walk
    /// takes (`bf16_vec_walk(256, 8, 0)` is false, 256 and 16 at the same width are true).
    #[test]
    fn the_bf16_walk_choice_refuses_words_off_a_16_byte_line() {
        assert!(bf16_vec_walk(256, 0, 0) && bf16_vec_walk(256, 16, 0) && bf16_vec_walk(256, 48, 0));
        for w_addr in [1, 2, 4, 8, 12, 20, 24, 40, 52] {
            assert!(!bf16_vec_walk(256, w_addr, 0), "w={w_addr}");
            assert!(!bf16_vec_walk(2560, w_addr, 16), "w={w_addr}");
        }
    }

    /// The activation arm: a base off a 16-byte line has no `F32x4` view, so the launch takes the
    /// row walk (`norm_proj_bf16` passes the shared array's base, 0, which is on the line).
    #[test]
    fn the_bf16_walk_choice_refuses_an_activation_off_a_16_byte_line() {
        assert!(bf16_vec_walk(256, 0, 0) && bf16_vec_walk(256, 0, 16) && bf16_vec_walk(256, 0, 48));
        for x_addr in [1, 2, 4, 8, 12, 20, 24, 40, 52] {
            assert!(!bf16_vec_walk(256, 0, x_addr), "x={x_addr}");
            assert!(!bf16_vec_walk(2560, 16, x_addr), "x={x_addr}");
        }
    }

    /// Every lane of [`f32_lane_partials_view`] at `M` columns against the plain loop, one chunk
    /// of 32 values at a time in increasing order: row `row` of `k` values, the columns `x_col`
    /// apart from `x0`. The F32 row and its BF16 words both, bit for bit, and 0.0 past column `M`.
    fn view_walk_is_the_plain_loop<const M: usize>(
        (bits, x): (&[u16], &[f32]),
        (k, row): (usize, usize),
        (x0, x_col): (usize, usize),
    ) {
        let values: Vec<f32> = bits
            .iter()
            .map(|&b| f32::from_bits(u32::from(b) << 16))
            .collect();
        let words: Vec<u32> = bits
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[low, high]| u32::from(low) | u32::from(high) << 16)
            .collect();
        assert!(values.len() >= (row + 1) * k && x.len() >= x0 + (M - 1) * x_col + k);
        for lane in 0..32 {
            let mut want = [0.0f32; 8];
            for (c, f) in want.iter_mut().enumerate().take(M) {
                for i in (lane..k).step_by(32) {
                    *f = values[row * k + i].mul_add(x[x0 + c * x_col + i], *f);
                }
            }
            // SAFETY: the spans are asserted above, and the callers' k is a multiple of 256.
            let (f32s, bf16) = unsafe {
                (
                    f32_lane_partials_view::<_, M>(&values[..], x, (k, row), (x0, x_col), lane),
                    f32_lane_partials_view::<_, M>(
                        Bf16Words(&words),
                        x,
                        (k, row),
                        (x0, x_col),
                        lane,
                    ),
                )
            };
            for (name, got) in [("f32", f32s), ("bf16", bf16)] {
                assert_eq!(
                    got.map(f32::to_bits),
                    want.map(f32::to_bits),
                    "{name} k={k} row={row} m={M} lane={lane}"
                );
            }
        }
    }

    #[test]
    fn the_view_walk_adds_a_columns_chunks_in_order() {
        // Values over five binades of both signs, so a sum taken in another order rounds
        // differently.
        let mut state = 0x9e37_79b9u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state >> 8
        };
        for k in [256, 768, 2560] {
            let bits: Vec<u16> = (0..3 * k)
                .map(|_| {
                    let r = next();
                    ((r & 1) << 15 | (125 + (r >> 1) % 5) << 7 | (r >> 8) & 127) as u16
                })
                .collect();
            let (x0, x_col) = (k, 2 * k);
            let x: Vec<f32> = (0..x0 + 8 * x_col)
                .map(|_| {
                    let r = next();
                    f32::from_bits((r & 1) << 31 | (125 + (r >> 1) % 5) << 23 | next() >> 1)
                })
                .collect();
            let (w, r, at) = ((&bits[..], &x[..]), (k, 2), (x0, x_col));
            view_walk_is_the_plain_loop::<1>(w, r, at);
            view_walk_is_the_plain_loop::<2>(w, r, at);
            view_walk_is_the_plain_loop::<3>(w, r, at);
            view_walk_is_the_plain_loop::<4>(w, r, at);
            view_walk_is_the_plain_loop::<5>(w, r, at);
            view_walk_is_the_plain_loop::<6>(w, r, at);
            view_walk_is_the_plain_loop::<7>(w, r, at);
            view_walk_is_the_plain_loop::<8>(w, r, at);
        }
    }

    #[test]
    fn bf16_head_encoding_refuses_bad_shapes_and_non_finite_values() {
        // PIN(2026-11-03): a row of 32 values is a whole MXFP8 block now (`ceil(k / 128)` scale
        // words a row); the refused width off the block is 48, where it was 32.
        for (rows, k, len) in [
            (0, 128, 0),
            (1, 0, 0),
            (1, 48, 96),
            (1, 128, 255),
            (usize::MAX, 128, 0),
        ] {
            assert!(bf16_mxfp8_planes(&vec![0; len], rows, k).is_err());
        }
        for (bits, reason) in [
            (0x7f80u16, "non-finite"),
            (0xff80, "non-finite"),
            (0x7fc0, "non-finite"),
            (0x7f7f, "f32's range"),
            (0xff7f, "f32's range"),
        ] {
            let mut bytes = vec![0; 256];
            bytes[..2].copy_from_slice(&bits.to_le_bytes());
            let error = bf16_mxfp8_planes(&bytes, 1, 128).unwrap_err();
            assert!(error.to_string().contains(reason), "{error}");
        }
        let mut bytes = [0; 256];
        bytes[..2].copy_from_slice(&0x7f70u16.to_le_bytes());
        let (codes, scales) = bf16_mxfp8_planes(&bytes, 1, 128).unwrap();
        assert_eq!(codes[0], 0x77);
        assert_eq!(scales[0], 247);
        let (codes, scales) = bf16_mxfp8_planes(&[0; 256], 1, 128).unwrap();
        assert_eq!(codes, vec![0; 32]);
        assert_eq!(scales, [0]); // Two rows of 576 values (18 blocks, five scale words a row): block g's
        // amax 448·2^(g − 20) gives scale byte 107 + g at byte b % 4 of word
        // 5r + b / 4, and the last word's two bytes past a row's blocks stay 0.
        let (rows, k) = (2, 576);
        let mut bytes = vec![0u8; 2 * rows * k];
        for g in 0..rows * k / 32 {
            let amax = 448.0f32 * 2.0f32.powi(g as i32 - 20);
            bytes[64 * g..][..2].copy_from_slice(&((amax.to_bits() >> 16) as u16).to_le_bytes());
        }
        let (_, scales) = bf16_mxfp8_planes(&bytes, rows, k).unwrap();
        let mut want = vec![0u32; rows * 5];
        for (r, b) in (0..rows).flat_map(|r| (0..18).map(move |b| (r, b))) {
            want[5 * r + b / 4] |= (107 + 18 * r as u32 + b as u32) << (8 * (b % 4));
        }
        assert_eq!(scales, want);
    }

    #[test]
    fn gemv_geometry_refuses_wrapped_buffer_spans() {
        for (rows, k, x, m, y) in [
            (1, usize::MAX / 2 + 1, 0, 2, 2),
            (usize::MAX / 2 + 1, 32, 64, 2, 0),
        ] {
            let e = check_gemv_geometry("gemv-span", rows, k, x, m, y)
                .expect_err("wrapped buffer spans")
                .to_string();
            assert!(e.contains("gemv-span") && e.contains("overflows"), "{e}");
        }
    }

    /// The card's MXFP8 decode is the host's: blocks of every scale byte
    /// below 0xFF and every value byte that holds a value, through
    /// [`e4m3_planes`] and the walk's two reads (`Mxfp8Bytes::value` on a
    /// `qs` word, `Mxfp8Bytes::scale` on the `e` plane), give
    /// `gguf::quant::dequant_row`'s values bit for bit, subnormal products
    /// and the sign of zero included. The planes refuse a NaN byte, and a
    /// scale a value of its block leaves f32's range at, naming the row.
    #[test]
    fn mxfp8_card_decode_is_the_hosts() {
        let ty = GgmlType::MXFP8;
        let values: Vec<u8> = (0..=u8::MAX).filter(|b| b & 0x7F != 0x7F).collect();
        let (rows, k) = (16, 512);
        let mut bytes = Vec::new();
        for b in 0..rows * k / 32 {
            let scale = u8::try_from(b).unwrap_or(127).min(254);
            // The values whose product with the scale is a finite f32.
            let held: Vec<u8> = values
                .iter()
                .copied()
                .filter(|&v| {
                    (Mxfp8Bytes::value(u32::from(v)) * Mxfp8Bytes::scale(u32::from(scale), 0))
                        .is_finite()
                })
                .collect();
            bytes.push(scale);
            for j in 0..32 {
                bytes.push(held[(32 * b + j) % held.len()]);
            }
        }
        let (qs, e) =
            e4m3_planes(E4m3Scales::Mxfp8, &bytes, rows, k).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!((qs.len(), e.len()), (rows * k / 4, rows * k / 128));
        let mut want = vec![0.0f32; rows * k];
        dequant_row(ty, &bytes, &mut want).unwrap_or_else(|e| panic!("{e}"));
        for (v, w) in want.iter().enumerate() {
            // SAFETY: block v / 32 < rows * k / 32, whose scales e holds.
            let d = Mxfp8Bytes::scale(unsafe { Mxfp8Bytes::scale_at(&e, v / 32) }, v / 32);
            let got = Mxfp8Bytes::value(qs[v / 4] >> (8 * (v % 4))) * d;
            assert_eq!(got.to_bits(), w.to_bits(), "value {v}");
        }
        bytes[528 + 33 + 3] = 0xFF;
        match e4m3_planes(E4m3Scales::Mxfp8, &bytes, rows, k) {
            Err(err) => {
                let err = err.to_string();
                assert!(err.contains("row 1") && err.contains("value 34"), "{err}");
            }
            Ok(_) => panic!("a NaN value byte repacked"),
        }
        bytes[528 + 33 + 3] = 0x01;
        bytes[528 + 33] = 254;
        bytes[528 + 33 + 4] = 0x40;
        match e4m3_planes(E4m3Scales::Mxfp8, &bytes, rows, k) {
            Err(err) => {
                let err = err.to_string();
                assert!(
                    err.contains("row 1") && err.contains("f32's range"),
                    "{err}"
                );
            }
            Ok(_) => panic!("2 · 2^127 repacked"),
        }
        // 2^62 rows of 132 bytes are 2^64 · 33 bytes: a product that wraps
        // to the empty input's length.
        match e4m3_planes(E4m3Scales::Mxfp8, &[], 1 << 62, 128) {
            Err(err) => assert!(err.to_string().contains("overflows"), "{err}"),
            Ok(_) => panic!("2^62 rows sized from an empty input"),
        }
        let err = e4m3_planes(E4m3Scales::Mxfp8, &[0; 116], 1, 17_887_751_829_051_686_528)
            .expect_err("an overflowing MXFP8 row width");
        assert!(err.to_string().contains("overflows"), "{err}");
    }

    /// The card's FP8_B128 decode is the host's: blocks of every value byte
    /// that holds a value, at scales with a full f32 significand, negative,
    /// zero and subnormal, through [`e4m3_planes`] and the walk's two reads
    /// (`Fp8B128Bytes::value` on a `qs` word, `Fp8B128Bytes::scale` on the
    /// word `scale_at` gives each 32-value block), give
    /// `gguf::quant::dequant_row`'s values bit for bit. The planes refuse a
    /// NaN byte, a scale that is not finite and one a value of its block
    /// leaves f32's range at, naming the row.
    #[test]
    fn fp8_b128_card_decode_is_the_hosts() {
        let ty = GgmlType::FP8_B128;
        let values: Vec<u8> = (0..=u8::MAX).filter(|b| b & 0x7F != 0x7F).collect();
        let (rows, k) = (8, 512);
        let scales = [1.0f32 / 3.0, -2.5e-4, 0.0, f32::from_bits(3), 1.7e30];
        let mut bytes = Vec::new();
        for b in 0..rows * k / 128 {
            bytes.extend(scales[b % scales.len()].to_le_bytes());
            bytes.extend((0..128).map(|j| values[(128 * b + j) % values.len()]));
        }
        let (qs, e) =
            e4m3_planes(E4m3Scales::Fp8B128, &bytes, rows, k).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!((qs.len(), e.len()), (rows * k / 4, rows * k / 128));
        let mut want = vec![0.0f32; rows * k];
        dequant_row(ty, &bytes, &mut want).unwrap_or_else(|e| panic!("{e}"));
        for (v, w) in want.iter().enumerate() {
            // SAFETY: 32-value block v / 32 < rows * k / 32, whose scales e
            // holds a word a four.
            let d = Fp8B128Bytes::scale(unsafe { Fp8B128Bytes::scale_at(&e, v / 32) }, v / 32);
            let got = Fp8B128Bytes::value(qs[v / 4] >> (8 * (v % 4))) * d;
            assert_eq!(got.to_bits(), w.to_bits(), "value {v}");
        }
        let row = k / 128 * 132;
        for (at, byte, want) in [
            (row + 132 + 4 + 2, 0xFF, "value 130"),
            (row + 132 + 3, 0x7F, "not finite"),
        ] {
            let mut bad = bytes.clone();
            bad[at] = byte;
            match e4m3_planes(E4m3Scales::Fp8B128, &bad, rows, k) {
                Err(err) => {
                    let err = err.to_string();
                    assert!(err.contains("row 1") && err.contains(want), "{err}");
                }
                Ok(_) => panic!("byte {byte:#04x} at {at} repacked"),
            }
        }
        let mut big = bytes.clone();
        big[row..row + 4].copy_from_slice(&f32::MAX.to_le_bytes());
        match e4m3_planes(E4m3Scales::Fp8B128, &big, rows, k) {
            Err(err) => {
                let err = err.to_string();
                assert!(
                    err.contains("row 1") && err.contains("f32's range"),
                    "{err}"
                );
            }
            Ok(_) => panic!("a scale of f32::MAX repacked over values above 1"),
        }
    }

    /// The single-column Q8_0 body sums every value of the row exactly once,
    /// for every k the launchers accept (a positive multiple of 32) up to two
    /// hoisted trips — every combination of trips, pair, single and partial
    /// word, and the one-word rows of at most 128 values — on the quad path
    /// and on the unaligned scalar path. The codes, scales (f16 bits of 1, 2
    /// and 3) and activations are small integers, so every lane sum and the
    /// total are exact in f32 whatever the order: a skipped or doubled value
    /// shows as a different integer.
    #[test]
    fn q8_0_1col_sums_each_value_once() {
        let code = |r: usize, v: usize| ((r * 131 + v * 37) % 255) as i32 - 127;
        // Block b's scale, and its f16 bits: 1.0, 2.0 and 3.0.
        let scale = |b: usize| (b % 3 + 1) as i64;
        const F16_1_2_3: [u16; 3] = [0x3c00, 0x4000, 0x4200];
        for k in (32..=1024).step_by(32) {
            let rows = 3;
            let words = k / 4;
            let mut qs = vec![0u32; rows * words];
            for r in 0..rows {
                for v in 0..k {
                    qs[r * words + v / 4] |= u32::from(code(r, v) as u8) << (8 * (v % 4));
                }
            }
            let d: Vec<u16> = (0..rows * k / 32).map(|b| F16_1_2_3[b % 3]).collect();
            let x: Vec<f32> = (0..k + 8).map(|i| ((i * 7) % 17) as f32 - 8.0).collect();
            // The first element offset at which x is 16-byte aligned takes the
            // quad path; one past it, the scalar path.
            let aligned = (16 - x.as_ptr() as usize % 16) % 16 / 4;
            for x0 in [aligned, aligned + 1] {
                for r in 0..rows {
                    let want: i64 = (0..k)
                        .map(|v| {
                            i64::from(code(r, v)) * scale(r * k / 32 + v / 32) * x[x0 + v] as i64
                        })
                        .sum();
                    let got: f32 = (0..32)
                        .map(|lane| {
                            // SAFETY: qs and d hold `rows` whole rows of k
                            // values, x holds k + 8 >= x0 + k (x0 <= 4), k is
                            // a multiple of 32 and lane < 32: the body's
                            // contract for r < rows.
                            unsafe { q8_0_lane_partial_1col(&qs, &d, &x, k as u32, r, x0, lane) }
                        })
                        .sum();
                    assert_eq!(got, want as f32, "k={k} row={r} x0={x0}");
                }
            }
        }
    }

    /// Column c of the m-column body is the single-column body on column c,
    /// bit for bit, lane by lane — for every column count, every k the
    /// launchers accept up to two hoisted trips (each tail the walk can end
    /// in), a column stride equal to k and one past it, on the quad path and
    /// on the unaligned scalar path. The values are not small integers: the
    /// sums round, so a term out of order shows as different bits.
    #[test]
    fn q8_0_mcol_column_is_1col() {
        let mut state = 0x2545_f491_u32;
        let mut next = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state
        };
        for k in (32..=1024).step_by(32) {
            let rows = 2;
            let words = k / 4;
            let qs: Vec<u32> = (0..rows * words).map(|_| next()).collect();
            // f16 bits of scales in [2^-8, 2^1): exponent 7..=15, any mantissa.
            let d: Vec<u16> = (0..rows * k / 32)
                .map(|_| {
                    let r = next();
                    (((7 + (r >> 16) % 9) << 10) | (r & 0x3ff)) as u16
                })
                .collect();
            for x_col in [k, k + 4] {
                let len = 7 * x_col + k + 8;
                let x: Vec<f32> = (0..len)
                    .map(|_| (next() >> 8) as f32 / (1u32 << 23) as f32 - 1.0)
                    .collect();
                let aligned = (16 - x.as_ptr() as usize % 16) % 16 / 4;
                for x0 in [aligned, aligned + 1] {
                    for r in 0..rows {
                        for lane in 0..32 {
                            // SAFETY: qs and d hold `rows` rows of k values,
                            // x holds x0 + 7*x_col + k (x0 <= 4 < 8), k is a
                            // multiple of 32 and lane < 32: both bodies'
                            // contracts for every column count up to 8.
                            let got: [[f32; 8]; 8] = unsafe {
                                [
                                    q8_0_lane_partials_mcol::<1>(
                                        &qs, &d, &x, k as u32, r, x0, x_col, lane,
                                    ),
                                    q8_0_lane_partials_mcol::<2>(
                                        &qs, &d, &x, k as u32, r, x0, x_col, lane,
                                    ),
                                    q8_0_lane_partials_mcol::<3>(
                                        &qs, &d, &x, k as u32, r, x0, x_col, lane,
                                    ),
                                    q8_0_lane_partials_mcol::<4>(
                                        &qs, &d, &x, k as u32, r, x0, x_col, lane,
                                    ),
                                    q8_0_lane_partials_mcol::<5>(
                                        &qs, &d, &x, k as u32, r, x0, x_col, lane,
                                    ),
                                    q8_0_lane_partials_mcol::<6>(
                                        &qs, &d, &x, k as u32, r, x0, x_col, lane,
                                    ),
                                    q8_0_lane_partials_mcol::<7>(
                                        &qs, &d, &x, k as u32, r, x0, x_col, lane,
                                    ),
                                    q8_0_lane_partials_mcol::<8>(
                                        &qs, &d, &x, k as u32, r, x0, x_col, lane,
                                    ),
                                ]
                            };
                            for (mi, cols) in got.iter().enumerate() {
                                for (c, &v) in cols.iter().enumerate() {
                                    let want = if c <= mi {
                                        // SAFETY: as above, column c's base
                                        // x0 + c*x_col leaves k values in x.
                                        unsafe {
                                            q8_0_lane_partial_1col(
                                                &qs,
                                                &d,
                                                &x,
                                                k as u32,
                                                r,
                                                x0 + c * x_col,
                                                lane,
                                            )
                                        }
                                    } else {
                                        0.0
                                    };
                                    assert_eq!(
                                        v.to_bits(),
                                        want.to_bits(),
                                        "k={k} x_col={x_col} x0={x0} row={r} lane={lane} m={} col={c}",
                                        mi + 1
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Column c of the F32 body is a scalar walk of `fma` over column c's
    /// chunks in increasing order, bit for bit, lane by lane: for every
    /// column count 1..=8 (1 is the single-column body, which the 32-chunk
    /// single-column body matches too) and every k up to 1536 (each width's
    /// unrolled trips and each tail the walks can end in). The values round,
    /// so a chunk added out of order shows as other bits.
    #[test]
    fn f32_walks_are_the_scalar_walk() {
        let mut state = 0x9e37_79b9_u32;
        let mut next = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 23) as f32 - 1.0
        };
        for k in (32..=1536).step_by(32) {
            let rows = 2;
            let w: Vec<f32> = (0..rows * k).map(|_| next()).collect();
            let x: Vec<f32> = (0..8 * k).map(|_| next()).collect();
            for m in 1..=8u32 {
                for r in 0..rows {
                    for lane in 0..32 {
                        // SAFETY: w holds `rows` rows of k values, x holds
                        // 8·k >= m·k, k is a multiple of 32, m <= 8 and
                        // lane < 32.
                        let got =
                            unsafe { f32_lane_partials(w.as_slice(), &x, k as u32, r, m, lane) };
                        for (c, &v) in got.iter().enumerate() {
                            let want = if c < m as usize {
                                (0..k / 32).fold(0.0f32, |acc, it| {
                                    f32::mul_add(
                                        w[r * k + 32 * it + lane],
                                        x[c * k + 32 * it + lane],
                                        acc,
                                    )
                                })
                            } else {
                                0.0
                            };
                            assert_eq!(
                                v.to_bits(),
                                want.to_bits(),
                                "k={k} m={m} row={r} lane={lane} col={c}"
                            );
                        }
                        if m == 1 {
                            // SAFETY: w covers row r and x covers k values;
                            // k is a positive multiple of 32 and lane < 32.
                            let w32 = unsafe {
                                f32_lane_partial_1col_w32(w.as_slice(), &x, k as u32, r, lane)
                            };
                            assert_eq!(
                                w32.to_bits(),
                                got[0].to_bits(),
                                "w32 k={k} row={r} lane={lane}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// The three BF16 vector-walk entries launched past their launcher's alignment check, on an
    /// activation whose base is 4 bytes into a 16-byte line (a window at byte 4 of a buffer:
    /// aligned for f32, no `F32x4` view): each raises `FaultSite::VectorView`, unlabelled, and
    /// stores NaN in every output over a 0.0 sentinel. The same launches on the buffer's own
    /// base read the vector walk: no fault and the exact dot, 256 (a row of ones against ones).
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it"]
    fn hw_bf16_vec_entries_raise_on_an_activation_with_no_vector_view() {
        use crate::fault::Fault;
        use crate::{DeviceTensor, Gpu};
        const ROWS: usize = 8;
        const K: usize = 256;
        const COLS: usize = 3;
        const IDS: [u32; 4] = [3, 0, 7, 3];
        const IDS_COLS: usize = 2;
        let gpu = Gpu::new().expect("card");
        let stream = gpu.stream();
        let kernels = gpu.q8f32();
        let words = DeviceTensor::upload(stream, &[0x3f80_3f80u32; ROWS * K / 2], ROWS, K / 2)
            .expect("words");
        let parent = DeviceBuffer::from_host(stream, &[1.0f32; COLS * K + 4]).expect("x");
        let aligned = Window::<f32>::of(&parent, 0, COLS * K).expect("aligned window");
        let skewed = Window::<f32>::of(&parent, 4, COLS * K).expect("skewed window");
        let ids = DeviceBuffer::from_host(stream, &IDS).expect("ids");
        let sink = gpu.unlabelled_sink();
        let want_fault = Some(Fault::at(LAYER_NONE, FaultSite::VectorView));
        let (n_rows, k) = (ROWS as u32, K as u32);
        let cfg = LaunchConfig1D::new(n_rows.div_ceil(4), 128, 0);
        let mut failures = Vec::new();
        let w_addr = words.buf().cu_deviceptr();
        for (what, view, clean) in [("skewed", &skewed, false), ("aligned", &aligned, true)] {
            let x: &DeviceBuffer<f32> = view;
            let taken = bf16_vec_walk(K, w_addr, x.cu_deviceptr());
            if taken != clean {
                failures.push(format!(
                    "{what}: the launcher's walk choice is {taken}, the case wants {clean}"
                ));
            }
            for entry in [
                "bf16_gemv_1col_vec",
                "bf16_gemv_mcol_vec",
                "bf16_gemv_ids_vec",
            ] {
                let outputs = match entry {
                    "bf16_gemv_1col_vec" => ROWS,
                    "bf16_gemv_mcol_vec" => ROWS * COLS,
                    _ => IDS.len() * IDS_COLS,
                };
                let mut y = DeviceBuffer::from_host(stream, &vec![0.0f32; outputs]).expect("y");
                let launched = match entry {
                    "bf16_gemv_1col_vec" => {
                        let prep = kernels
                            .module
                            .prepare_bf16_gemv_1col_vec(cfg)
                            .expect("prepare");
                        kernels.module.bf16_gemv_1col_vec(
                            stream,
                            &prep,
                            words.buf(),
                            x,
                            n_rows,
                            k,
                            sink,
                            &mut y,
                        )
                    }
                    "bf16_gemv_mcol_vec" => {
                        let prep = kernels
                            .module
                            .prepare_bf16_gemv_mcol_vec(cfg)
                            .expect("prepare");
                        let m = COLS as u32;
                        kernels.module.bf16_gemv_mcol_vec(
                            stream,
                            &prep,
                            words.buf(),
                            x,
                            n_rows,
                            k,
                            m,
                            m,
                            1,
                            sink,
                            &mut y,
                        )
                    }
                    _ => {
                        let rows = IDS.len() as u32;
                        let prep = kernels
                            .module
                            .prepare_bf16_gemv_ids_vec(LaunchConfig1D::new(
                                rows.div_ceil(4),
                                128,
                                0,
                            ))
                            .expect("prepare");
                        kernels.module.bf16_gemv_ids_vec(
                            stream,
                            &prep,
                            words.buf(),
                            x,
                            &ids,
                            rows,
                            n_rows,
                            k,
                            IDS_COLS as u32,
                            sink,
                            &mut y,
                        )
                    }
                };
                launched.expect("launch");
                stream.synchronize().expect("sync");
                let got = y.to_host_vec(stream).expect("outputs");
                let fault = gpu.take_fault().expect("the fault word");
                let (raised, want) = if clean {
                    (fault.is_none(), "no fault")
                } else {
                    (fault == want_fault, "VectorView raised, unlabelled")
                };
                if !raised {
                    failures.push(format!("{what} {entry}: fault {fault:?}, wanted {want}"));
                }
                let bad = got
                    .iter()
                    .filter(|v| if clean { **v != K as f32 } else { !v.is_nan() })
                    .count();
                if bad != 0 {
                    failures.push(format!(
                        "{what} {entry}: {bad} of {} outputs are not {}: {got:?}",
                        got.len(),
                        if clean { "the exact dot 256" } else { "NaN" }
                    ));
                }
            }
        }
        println!(
            "bf16 vec entries: {} failures; first: {:?}",
            failures.len(),
            failures.first()
        );
        assert!(failures.is_empty(), "\n{}", failures.join("\n"));
    }

    /// The zero-`i2f` BF16 bit-trick `((b & 0x7f) | 0x4300) + ((b & 0x80) | 0xc300)`
    /// produces the exact BF16 representation of `b as i8 as f32` for all 256 byte values.
    #[test]
    fn q8_bf16_bit_trick_is_exact_for_all_256_i8_values() {
        for b in 0u16..=255 {
            let a = f32::from_bits(u32::from((b & 0x7f) | 0x4300) << 16);
            let c = f32::from_bits(u32::from((b & 0x80) | 0xc300) << 16);
            let got = a + c;
            let want = f32::from(b as u8 as i8);
            assert_eq!(got.to_bits(), want.to_bits(), "byte {b:#04x}");
            assert_eq!(got.to_bits() & 0xffff, 0, "byte {b:#04x} exact in bf16");
        }
    }

    /// `q8_0_w8a16` matches the f64 dequantized Q8_0 reference over BF16 columns
    /// across multiple row counts, widths and column counts (`1..=16`).
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_q8_0_w8a16_is_the_f64_product_of_the_bf16_columns() {
        let gpu = crate::Gpu::with_device(0).expect("a Gpu on device 0");
        let stream = gpu.stream();
        let mut rng = crate::test_gguf::Rng(0x8816_b001);
        let bf16 = |v: f32| {
            let b = v.to_bits();
            f32::from_bits(b.wrapping_add(0x7fff + ((b >> 16) & 1)) & 0xffff_0000)
        };
        for (rows, k) in [(250, 6656), (37, 256), (16, 512)] {
            let n_blk = k / 32;
            let mut qs_h = vec![0u32; rows * 8 * n_blk];
            let mut d_h = vec![0u16; rows * n_blk];
            for w in &mut qs_h {
                *w = (rng.below(256) as u32)
                    | ((rng.below(256) as u32) << 8)
                    | ((rng.below(256) as u32) << 16)
                    | ((rng.below(256) as u32) << 24);
            }
            for s in &mut d_h {
                *s = crate::flash::f32_to_f16_bits(rng.uni(0.01, 0.25));
            }
            let qs = crate::DeviceTensor::upload(stream, &qs_h, rows, 8 * n_blk).expect("qs");
            let d = crate::DeviceTensor::upload(stream, &d_h, rows, n_blk).expect("d");
            for m in [1, 2, 8, 9, 13, 16] {
                let x: Vec<f32> = (0..m * k).map(|_| rng.uni(-3.0, 3.0)).collect();
                let xd = DeviceBuffer::from_host(stream, &x).expect("x");
                let mut xb = DeviceBuffer::<f32>::zeroed(stream, m * k / 2).expect("xb");
                gpu.elem()
                    .enqueue_to_bf16_pairs(stream, &xd, m * k, gpu.unlabelled_sink(), &mut xb)
                    .expect("to_bf16_pairs");
                let mut y = DeviceBuffer::from_host(stream, &vec![f32::NAN; m * rows]).expect("y");
                gpu.q8f32()
                    .enqueue_q8_0_w8a16(stream, (&qs, &d), &xb, m, &mut y)
                    .expect("q8_0_w8a16");
                let y = y.to_host_vec(stream).expect("read y");
                let (mut err, mut norm) = (0.0f64, 0.0f64);
                for (c, col) in x.chunks_exact(k).enumerate() {
                    for r in 0..rows {
                        let mut want = 0.0f64;
                        for b in 0..n_blk {
                            let sc = f64::from(gguf::quant::half_to_f32(d_h[r * n_blk + b]));
                            for wi in 0..8 {
                                let word = qs_h[(r * n_blk + b) * 8 + wi];
                                for bi in 0..4 {
                                    let q = ((word >> (8 * bi)) as u8 as i8) as f64;
                                    let idx = b * 32 + wi * 4 + bi;
                                    want += (q * sc) * f64::from(bf16(col[idx]));
                                }
                            }
                        }
                        err += (f64::from(y[c * rows + r]) - want).powi(2);
                        norm += want * want;
                    }
                }
                let rel = (err / norm).sqrt();
                println!("q8_0_w8a16 {rows}x{k} m={m}: rel_rms {rel:.3e}");
                assert!(rel <= 4e-3, "{rows}x{k} m={m}: rel_rms {rel:.3e}");
            }
        }
    }

    /// The prefetch span of a Q8_0 row ([`q8_0_row_spans`]) covers exactly the
    /// code words and the scales the row's walk reads, for every width the
    /// walk's trip structure distinguishes (one word a lane, a hoisted pair,
    /// a partial word, the Cascade-3 and Qwen widths): flipping one word of
    /// the codes or one scale of the plane changes the row's sum iff the span
    /// names it, in the host walk the device entries run.
    #[test]
    fn q8_0_row_spans_are_the_walks_read_set() {
        use crate::span_test::{FLIP, Lcg, check_read_set};
        let mut rng = Lcg(0x5eed_0001);
        for k in [32, 96, 128, 160, 288, 1056, 2688, 3712, 4096] {
            let (rows, words, blocks) = (7, k / 4, k / 32);
            let qs: Vec<u32> = (0..rows * words).map(|_| rng.word_before_flip()).collect();
            let d: Vec<u16> = (0..rows * blocks).map(|_| rng.f16_scale_bits()).collect();
            let x: Vec<f32> = (0..k + 8).map(|_| rng.half_to_one_and_a_half()).collect();
            let sums = |qs: &[u32], d: &[u16]| -> Vec<f32> {
                (0..rows)
                    .map(|r| {
                        (0..32)
                            .map(|lane| {
                                // SAFETY: qs and d hold `rows` whole rows of k
                                // values, x holds k + 8 >= 0 + k, k is a multiple
                                // of 32 and lane < 32: the body's contract.
                                unsafe { q8_0_lane_partial_1col(qs, d, &x, k as u32, r, 0, lane) }
                            })
                            .sum()
                    })
                    .collect()
            };
            check_read_set(
                &format!("q8_0 codes, k={k}"),
                (rows, words),
                |r| {
                    let (b, n) = q8_0_row_spans(r, k)[0];
                    (b / 4, (b + n).div_ceil(4))
                },
                |flips| {
                    let mut qs = qs.clone();
                    for &i in flips {
                        qs[i] ^= FLIP;
                    }
                    sums(&qs, &d)
                },
            );
            check_read_set(
                &format!("q8_0 scales, k={k}"),
                (rows, blocks),
                |r| {
                    let (b, n) = q8_0_row_spans(r, k)[1];
                    (b / 2, (b + n).div_ceil(2))
                },
                |flips| {
                    let mut d = d.clone();
                    for &i in flips {
                        d[i] ^= FLIP as u16;
                    }
                    sums(&qs, &d)
                },
            );
        }
    }

    /// The two `_prefetch` gemvs and `q8_0_gemv_w2`, each launched by name, are `q8_0_gemv` bit for bit, on the widths the walk ends differently
    /// in (one word a lane, a hoisted pair, a single step, a partial word), row counts that fill no
    /// block and fewer rows than one: the prefetch moves no value. The outputs start as a sentinel, so
    /// a row a twin skips shows.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it"]
    fn hw_q8_0_prefetch_gemvs_are_the_plain_entry_bit_for_bit() {
        use crate::Gpu;
        use crate::span_test::Lcg;
        let gpu = Gpu::new().expect("card");
        let (stream, m) = (gpu.stream(), &gpu.q8f32().module);
        let mut rng = Lcg(0x5eed_0002);
        let mut failures = Vec::new();
        for (k, n_rows) in [
            (32usize, 21usize),
            (96, 13),
            (128, 8),
            (160, 5),
            (288, 77),
            (1056, 21),
            (3072, 301),
            (8192, 95),
        ] {
            let qs: Vec<u32> = (0..n_rows * k / 4).map(|_| rng.next_u32()).collect();
            let d: Vec<u16> = (0..n_rows * k / 32).map(|_| rng.f16_scale_bits()).collect();
            let x: Vec<f32> = (0..k).map(|_| rng.half_to_one_and_a_half() - 1.0).collect();
            let qs = DeviceBuffer::from_host(stream, &qs).expect("qs");
            let d = DeviceBuffer::from_host(stream, &d).expect("d");
            let x = DeviceBuffer::from_host(stream, &x).expect("x");
            let (rows, kk) = (n_rows as u32, k as u32);
            let wide = LaunchConfig1D::new(rows.div_ceil(8), 256, 0);
            let narrow = LaunchConfig1D::new(rows.div_ceil(2), 64, 0);
            let run = |entry: usize| -> Vec<f32> {
                let mut y = DeviceBuffer::from_host(stream, &vec![7.5f32; n_rows]).expect("y");
                match entry {
                    0 => {
                        let prep = m.prepare_q8_0_gemv(wide).expect("prepare");
                        m.q8_0_gemv(stream, &prep, &qs, &d, &x, rows, kk, &mut y)
                    }
                    3 => {
                        let prep = m.prepare_q8_0_gemv_w2(narrow).expect("prepare");
                        m.q8_0_gemv_w2(stream, &prep, &qs, &d, &x, rows, kk, &mut y)
                    }
                    1 => {
                        let prep = m.prepare_q8_0_gemv_prefetch(wide).expect("prepare");
                        m.q8_0_gemv_prefetch(stream, &prep, &qs, &d, &x, rows, kk, &mut y)
                    }
                    _ => {
                        let prep = m.prepare_q8_0_gemv_w2_prefetch(narrow).expect("prepare");
                        m.q8_0_gemv_w2_prefetch(stream, &prep, &qs, &d, &x, rows, kk, &mut y)
                    }
                }
                .expect("launch");
                stream.synchronize().expect("sync");
                y.to_host_vec(stream).expect("outputs")
            };
            let plain = run(0);
            for (name, entry) in [
                ("q8_0_gemv_prefetch", 1),
                ("q8_0_gemv_w2_prefetch", 2),
                ("q8_0_gemv_w2", 3),
            ] {
                let got = run(entry);
                let bad = (0..n_rows)
                    .filter(|&r| plain[r].to_bits() != got[r].to_bits() || plain[r] == 7.5)
                    .count();
                println!("{name} k={k} rows={n_rows}: {bad} rows differ or untouched");
                if bad != 0 {
                    failures.push(format!("{name} k={k} rows={n_rows}: {bad} rows"));
                }
            }
        }
        assert!(failures.is_empty(), "\n{}", failures.join("\n"));
    }

    /// `q8_0_gemv_pair` is `q8_0_gemv` over each of its two matrices bit for bit, on odd row counts (a
    /// block of a row from each, a last block of one row), a second matrix of other rows than the
    /// first and widths past the bytes a row asks L2 for. The outputs start as a sentinel, so a row
    /// the pair skips shows. Mutant: the second matrix's row not taken from its own start.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it"]
    fn hw_q8_0_gemv_pair_is_two_gemvs_bit_for_bit() {
        use crate::Gpu;
        use crate::span_test::Lcg;
        let gpu = Gpu::new().expect("card");
        let (stream, q) = (gpu.stream(), gpu.q8f32());
        let mut rng = Lcg(0x5eed_0003);
        for (k, rows) in [
            (32usize, [1usize, 1usize]),
            (288, [21, 8]),
            (6656, [256, 256]),
            (super::PAIR_ASK + 1024, [13, 64]),
        ] {
            let x: Vec<f32> = (0..k).map(|_| rng.half_to_one_and_a_half() - 1.0).collect();
            let x = DeviceBuffer::from_host(stream, &x).expect("x");
            let w = rows.map(|n| {
                let qs: Vec<u32> = (0..n * k / 4).map(|_| rng.next_u32()).collect();
                let d: Vec<u16> = (0..n * k / 32).map(|_| rng.f16_scale_bits()).collect();
                (
                    crate::DeviceTensor::upload(stream, &qs, n, k / 4).expect("qs"),
                    crate::DeviceTensor::upload(stream, &d, n, k / 32).expect("d"),
                )
            });
            let sentinel = |n: usize| DeviceBuffer::from_host(stream, &vec![7.5f32; n]).expect("y");
            let (mut y0, mut y1) = (sentinel(rows[0]), sentinel(rows[1]));
            q.enqueue_q8_0_gemv_pair(
                stream,
                [(&w[0].0, &w[0].1), (&w[1].0, &w[1].1)],
                &x,
                [&mut y0, &mut y1],
            )
            .expect("the pair");
            for (i, (got, (qs, d))) in [y0, y1].iter().zip(&w).enumerate() {
                let mut y = sentinel(rows[i]);
                q.enqueue_q8_0_gemv(stream, qs, d, &x, 1, &mut y)
                    .expect("one");
                stream.synchronize().expect("sync");
                let bits = |b: &DeviceBuffer<f32>| -> Vec<u32> {
                    let v = b.to_host_vec(stream).expect("outputs");
                    v.into_iter().map(f32::to_bits).collect()
                };
                let (got, want) = (bits(got), bits(&y));
                assert!(want.iter().all(|&b| b != 7.5f32.to_bits()));
                assert_eq!(got, want, "k={k} rows={rows:?}: matrix {i}");
            }
        }
    }
}
