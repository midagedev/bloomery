//! The grouped GEMM: one block per (tile, [`GEMM_BM`]-row slab) of a route
//! table, its entries' device code — the per-type decode, the staging,
//! the step walk and the block — and [`GemmKernels::enqueue_gemm`], which
//! launches them. The entries are declared in `kernels.rs`.
//!
//! Numeric contract. The weights are the file's super-blocks, decoded to the
//! integers ggml's `dequantize_row_*` multiplies: Q4_K and Q5_K codes `q`
//! (0..15, 0..31) with a 6-bit scale `sc` and min `m` per 32 values, the
//! value `d·sc·q − dmin·m`; Q2_K codes `q` (0..3) with a 4-bit scale and min
//! per 16 values, the same value; Q6_K `q − 32` with an int8 scale per 16 values,
//! `d·sc·(q − 32)`; Q3_K `q` in −4..3 with a 6-bit scale per 16 values
//! stored +32, `d·(sc − 32)·q`; IQ2_XXS the signed `iq2xxs_grid` values its
//! index bytes name (magnitudes up to 43), each 32-value sub-block scaled by
//! the integer `2s + 1` of its aux word, `d·(2s + 1)/8·q`; IQ3_XXS the
//! signed `iq3xxs_grid` values its index bytes name (magnitudes up to 62),
//! each 32-value sub-block scaled by
//! the integer `2s + 1` of its aux word, `d·(2s + 1)/4·q`; IQ3_S the signed
//! `iq3s_grid` values its 9-bit indices name (an index byte plus a bit of the
//! sub-block's `qh` byte; magnitudes up to 15), each negated by its raw sign
//! bit and each 32-value sub-block scaled by the integer `2s + 1` of its
//! 4-bit scale, `d·(2s + 1)·q`; IQ2_XS and IQ2_S the signed `iq2xs_grid` and
//! `iq2s_grid` values their 9- and 10-bit indices name (magnitudes up to 43;
//! IQ2_S's signs and top index bits are raw bytes), each 16-value half of a
//! sub-block scaled by the integer `2s + 1` of one nibble of its scale byte,
//! `d·(2s + 1)/8·q`; IQ1_S the int8 weight `8·g ± 1` (`g` ∈ {−1, 0, 1} of
//! `iq1s_grid`, the `±` its `qh` halfword's delta bit) with the integer `2s + 1`
//! of three bits of that halfword per 32 values, and IQ1_M the same with the
//! scale per 16 values and the delta bit per 8 and its f16 `d` spread over the
//! top nibbles of the block's four scale halfwords, `d·(2s + 1)/8·q` (ggml's
//! `d·(2s + 1)·(g ± 1/8)`); Q1_0 `d·q`, `q = ±1` a bit of its code bytes, a
//! super-block two of its 128-value blocks with a `d` each; IQ4_XS the
//! `kvalues_iq4nl` entry of each code nibble (|kv| ≤ 127) with a signed
//! 6-bit scale `ls − 32` per sub-block, `d·(ls − 32)·q`. The activations are
//! the quantizer's blocks: int8 codes `a`, one scale `d8` per 128 values,
//! and the code sums `s8` per 32. Inside one 128-value block every product
//! is an integer. The tensor cores multiply codes (`m16n8k32` per 32-value
//! sub-block for Q4_K, Q5_K, IQ2_XXS, IQ3_XXS, IQ3_S, IQ1_S, Q1_0 and IQ4_XS; two `m16n8k16` per
//! 32 values, one per 16-value scale, for Q6_K, Q3_K, IQ2_XS, IQ2_S and IQ1_M; for Q2_K two
//! `m16n8k32`, over the bytes `sc·q` (at most 45) and over the bytes `m`, whose results are its
//! `isum` and `imin` terms themselves), each i32 result is
//! multiplied by its sub-block scale into `isum = Σ sc·(q·a)`, and for Q4_K
//! and Q5_K the min term is `imin = Σ m·s8`; every one of these is exact in
//! i32 — `|isum|` over a block's four sub-blocks is at most
//! `4·31·32·43·127 < 2^31` for IQ2_XXS, IQ2_XS and IQ2_S, `4·31·32·62·127 < 2^31`
//! for IQ3_XXS, `4·31·32·15·127 < 2^31` for IQ3_S, `4·15·32·9·127 < 2^31` for
//! IQ1_S and IQ1_M, `4·32·127` for Q1_0 (no sub-block scale) and `4·32·32·127·127 < 2^31` for IQ4_XS. The block then enters the f32 accumulator in this order, which is
//! the gate: `acc = fma(d8, fma(−dmin, f32(imin), d·f32(isum)), acc)` for
//! Q4_K, Q5_K and Q2_K, `acc = fma(d8, d·f32(isum), acc)` for Q6_K, Q3_K, IQ3_S, Q1_0 and
//! IQ4_XS, `acc = fma(d8, (d/4)·f32(isum), acc)` for IQ3_XXS (`d/4` exact in
//! f32), `acc = fma(d8, (d/8)·f32(isum), acc)` for IQ2_XXS, IQ2_XS, IQ2_S,
//! IQ1_S and IQ1_M (`d/8` exact in f32), blocks in increasing k. Intermediate products outside the F32
//! normal range retain F64 range until the activation scale is applied
//! ([`scaled_sum`]).
//!
//! Range. A block first walks with [`sum32`]'s F32 rounding alone, marking
//! any activation block scale [`scale_off`] names, and checks that every
//! output ends finite. When neither shows, no step left the F32 normal
//! range, so these are [`scaled_sum`]'s bits: a finite weight-side factor
//! (`d`, `−dmin`, `d/4`, `d/8`, and `gemm32.rs`'s f16 and UE4M3 scales) is a
//! multiple of 2^-27 and every code sum an integer, so a block's inner sum
//! is zero or at least 2^-27 in magnitude; its product with an activation
//! scale of zero or at least 2^-64, and every rounded sum of such products,
//! is a multiple of 2^-114, so zero or normal; a sum that cancels is +0
//! under both rules; and a non-finite intermediate leaves the output
//! non-finite, since F32 sums keep it. Otherwise the block walks again with
//! [`scaled_sum`] at every step, one n-tile at a time (so the walk holds four
//! accumulators, not the tile's), and stores that walk's outputs.
//!
//! Geometry. A block is [`GEMM_THREADS`] threads, eight warps over
//! [`GEMM_BM`] rows, sixteen rows per warp, every warp over all of the
//! tile's columns in n-tiles of eight. The tile's activation codes, `s8` and
//! `d8` are staged into shared memory with `cp.async`, double-buffered one
//! 128-value block at a time, and read by every warp. A Q4_K block stages its
//! slab's weight words with them, in the same copy group — per row the
//! super-block's header at its first half and the half's sixteen qs words —
//! and each warp reads its own rows' words from there, the header once per
//! super-block; a Q5_K, Q6_K, Q3_K, Q2_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M, Q1_0, IQ3_XXS, IQ3_S or IQ4_XS warp reads
//! its own rows' weight bytes from global memory straight into its `mma`
//! fragments at the head of each step — the IQ2_XXS and IQ3_XXS decodes read
//! their grid entries from `iq.rs`'s `GRID2XXS` and `GRID3` device globals (one
//! L1 load a fragment word) and sign
//! them with `iq.rs`'s computed `ksigns` rule (IQ2_XS reads its `GRID2` with it),
//! IQ3_S reads `GRID3S` the same way and signs from its file's raw sign bytes
//! (IQ2_S reads `GRID2S` with them), IQ1_S and IQ1_M read the `iq1s_grid` through
//! `iq.rs`'s byte-select tables into `8·g ± 1` words, Q1_0 spreads four code bits to
//! a `±1` word with no table, IQ4_XS decodes its code words
//! through `iq.rs`'s register table. The fragment k-mapping is the
//! instruction's own (lane
//! `4g + t` holds values `4t..4t+3` and `16+4t..16+4t+3` of each 32), and in
//! the quantizer's q6 permutation those two words of a column are one u64 —
//! the staging copies that permutation verbatim, 16 bytes at a time.

use super::route::gemm_max_tiles;
use super::wide::{DenseForm, WideKernels};
use super::{GEMM_BN, Gemm32Kernels, GemmAct, GemmAct32, GemmKernels, GemmRoute, SwigluSlots};
use crate::fault::FaultSink;
use crate::iq::{
    GRID3, GRID3S, iq1_group_half, iq2s_grid_half, iq2xs_grid_half, iq2xxs_grid_half, sign_mask4,
    signed4, signs_of, unit_signs4,
};
use crate::tensor::DeviceTensor;
use crate::{GpuError, launch_u32};
use cuda_core::{CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::float::{fma_rn_f32, mul_rn_f32};
use model::placement::kernels::{self, GemmEntry};

/// `a[0]·b[0]` and `fma(a[1], b[1], a[0]·b[0])` in F32: a block's inner sum.
#[inline(always)]
fn inner32(a: [f32; 2], b: [f32; 2]) -> (f32, f32) {
    let first = mul_rn_f32(a[0], b[0]);
    (first, fma_rn_f32(a[1], b[1], first))
}

/// One block folded into an F32 accumulator in the walk's order,
/// `fma(scale, fma(a[1], b[1], a[0]·b[0]), acc)`: [`scaled_sum`] while no
/// intermediate leaves the F32 normal range (module doc, "Range").
#[inline(always)]
pub(super) fn sum32(a: [f32; 2], b: [f32; 2], scale: f32, acc: f32) -> f32 {
    fma_rn_f32(scale, inner32(a, b).1, acc)
}

/// [`sum32`] of a block whose second factors are zero: the bits are the same, since that term adds a
/// `+0` to the first, and a sum that starts at `+0` never holds a `−0` for the sign of a zero product
/// to show in.
#[inline(always)]
pub(super) fn sum32_one(a: f32, b: f32, scale: f32, acc: f32) -> f32 {
    fma_rn_f32(scale, mul_rn_f32(a, b), acc)
}

/// The smallest activation block scale magnitude, other than zero, that the
/// F32 walk takes: 2^-64.
const SCALE_FLOOR: f32 = f32::from_bits(0x1f80_0000);

/// Whether an activation block scale is one the F32 walk does not take:
/// nonzero and under [`SCALE_FLOOR`] in magnitude. A NaN or infinite scale
/// leaves the output non-finite, which the walk's check sees.
#[inline(always)]
pub(super) fn scale_off(scale: f32) -> bool {
    scale != 0.0 && scale.abs() < SCALE_FLOOR
}

/// Keep the F32 reduction's rounding while retaining exceptional intermediate range.
#[inline(always)]
pub(super) fn scaled_sum(a: [f64; 2], b: [f32; 2], scale: f32, acc: f64) -> f64 {
    let (first, inner) = inner32([a[0] as f32, a[1] as f32], b);
    let result = fma_rn_f32(scale, inner, acc as f32);
    let inner_in_range = f64::from(a[0] as f32) == a[0]
        && f64::from(a[1] as f32) == a[1]
        && (first.abs() >= f32::MIN_POSITIVE || a[0] == 0.0 || b[0] == 0.0)
        && first.is_finite()
        && (inner.abs() >= f32::MIN_POSITIVE || inner == 0.0)
        && inner.is_finite();
    if inner_in_range
        && f64::from(acc as f32) == acc
        && (result.abs() >= f32::MIN_POSITIVE || (inner == 0.0 && acc == 0.0) || scale == 0.0)
        && result.is_finite()
    {
        f64::from(result)
    } else {
        let inner = if inner_in_range
            && result.is_finite()
            && (result.abs() >= f32::MIN_POSITIVE
                || f64::from(inner) * f64::from(scale) + acc == 0.0)
        {
            f64::from(inner)
        } else {
            a[0] * f64::from(b[0]) + a[1] * f64::from(b[1])
        };
        inner * f64::from(scale) + acc
    }
}

/// Rows one GEMM block covers: eight warps of sixteen.
pub(super) const GEMM_BM: usize = 128;
/// Threads per GEMM block. The entries declare two resident blocks per SM
/// (`launch_bounds(256, 2)`), which caps them at 128 registers a thread. The
/// four warps a scheduler then holds do not hide one warp's dependency chain,
/// so a step lasts as long as its instructions take to issue along it: the
/// Q4_K entries' weight words (and `gemm_q5k_raster`'s) arrive one step ahead with the activations,
/// while the other entries' loads at a step's head sit on the chain.
pub(super) const GEMM_THREADS: usize = 256;
/// [`GEMM_THREADS`] as the block width a launch takes.
pub(super) const GEMM_THREADS_U32: u32 = GEMM_THREADS as u32;
/// n-tiles of eight columns in a full tile.
pub(super) const GEMM_NT: usize = GEMM_BN / 8;
/// u32 words one staged column of one 128-value block takes: four runs of
/// the q6 permutation, eight words each, and four words of pad. The stride
/// is 9 mod 8 in 16-byte units, so the eight lanes of a quarter-warp —
/// two columns, four runs — hit eight distinct 16-byte bank groups.
pub(super) const B_COL_W: usize = 36;
/// u32 words one stage of the staged activation codes takes.
pub(super) const B_STAGE_W: usize = GEMM_BN * B_COL_W;
/// i32 words one stage of the staged `s8` takes: four per column.
pub(super) const S8_STAGE: usize = GEMM_BN * 4;
/// u32 words one staged Q4_K row takes: the super-block's four header words,
/// then the half's sixteen qs words. The pitch is 4 mod 8, so a warp's eight
/// row groups start in eight distinct bank quads: its four-lane qs reads hit
/// 32 distinct banks and its 16-byte header reads eight distinct bank groups.
pub(super) const WT_ROW_W: usize = 20;
/// u32 words one stage of the staged Q4_K slab takes: the block's rows.
pub(super) const WT_STAGE_W: usize = GEMM_BM * WT_ROW_W;

/// u32 words one staged Q5_K row takes at a super-block's first half: its four header words, its eight
/// qh words, then the half's sixteen qs words. At the second half, whose warps hold the first's header and
/// qh words in registers, a row is a [`WT_ROW_W`] one with nothing in its first four words. Both pitches are 4
/// mod 8, for the banks a warp's reads fall in.
pub(super) const WT5_ROW_W: usize = 28;
/// u32 words of the two stages of a Q5_K slab, the first half's and then the second's.
pub(super) const WT5_W: usize = GEMM_BM * (WT5_ROW_W + WT_ROW_W);

const _: () = assert!(GEMM_BM == 16 * (GEMM_THREADS / 32));
const _: () = assert!(WT5_ROW_W % 8 == 4 && WT5_ROW_W == 4 + 8 + 16);
const _: () = assert!(GEMM_BN.is_multiple_of(8) && GEMM_BN <= 64);
// The SwiGLU epilogue stages its rounds in BT (`swiglu32.rs`).
const _: () = assert!(super::swiglu32::SW_STAGE <= 2 * B_STAGE_W);
const _: () = assert!(GEMM_THREADS_U32 as usize == GEMM_THREADS);
// The entries' launch bounds and launch contracts spell the block out.
const _: () = assert!(GEMM_THREADS == 256);
const _: () = assert!((B_COL_W / 4) % 8 == 1 && B_COL_W >= 32 && B_COL_W.is_multiple_of(4));
// A tile's staged codes are at most the same count of chunks for every thread.
const _: () = assert!((GEMM_BN * 8).is_multiple_of(GEMM_THREADS));
// The Q4_K staging's chunk map: thread `tid` copies qs chunk `tid % 4` of
// slab rows `tid / 4` and `tid / 4 + GEMM_BM / 2`, and a thread below
// GEMM_BM the header of row `tid` — every chunk of a step once.
const _: () = assert!(WT_ROW_W % 8 == 4 && WT_ROW_W == 4 + 16 && GEMM_THREADS == 2 * GEMM_BM);

// Bytes of one 256-value super-block of each type, as the file stores it
// (ggml's `block_q2_K` .. `block_q6_K`, `block_iq2_xxs`, `block_iq2_xs`,
// `block_iq2_s`, `block_iq1_s`, `block_iq1_m`, `block_iq3_xxs`, `block_iq3_s`,
// `block_iq4_xs`; Q1_0's is two `block_q1_0` of 128 values).
pub(super) const Q2K_SB_BYTES: usize = 84;
pub(super) const Q3K_SB_BYTES: usize = 110;
pub(super) const Q4K_SB_BYTES: usize = 144;
pub(super) const Q5K_SB_BYTES: usize = 176;
pub(super) const Q6K_SB_BYTES: usize = 210;
pub(super) const IQ2XXS_SB_BYTES: usize = 66;
pub(super) const IQ2XS_SB_BYTES: usize = 74;
pub(super) const IQ2S_SB_BYTES: usize = 82;
pub(super) const IQ1S_SB_BYTES: usize = 50;
pub(super) const IQ1M_SB_BYTES: usize = 56;
pub(super) const Q1_0_SB_BYTES: usize = 2 * crate::iq_sel::Q1_0_BLOCK_BYTES;
pub(super) const IQ3XXS_SB_BYTES: usize = 98;
pub(super) const IQ3S_SB_BYTES: usize = 110;
// An IQ3_XXS super-block in bytes (the Q6_K/Q3_K unit) and an IQ4_XS one in
// words (the Q4_K/Q5_K unit): 136 is a whole number of words, so an IQ4_XS
// row of whole super-blocks never straddles a word.
pub(super) const IQ4XS_SB_WORDS: usize = 34;
// A Q4_K or Q5_K super-block in words, the unit its entry addresses the
// stack in (`sb_units`); the Q6_K and Q3_K entries address bytes.
pub(super) const Q4K_SB_WORDS: usize = Q4K_SB_BYTES / 4;
pub(super) const Q5K_SB_WORDS: usize = Q5K_SB_BYTES / 4;
// A Q2_K one in words too: 84 bytes are whole words.
pub(super) const Q2K_SB_WORDS: usize = Q2K_SB_BYTES / 4;
const _: () = assert!(4 * Q2K_SB_WORDS == Q2K_SB_BYTES);
const _: () = assert!(4 * Q4K_SB_WORDS == Q4K_SB_BYTES && 4 * Q5K_SB_WORDS == Q5K_SB_BYTES);
const _: () = assert!(4 * IQ4XS_SB_WORDS == 136);
// The entries' launch contracts spell these out as literals: `requires`
// takes integer literals and parameter names only.
const _: () = assert!(
    Q4K_SB_WORDS == 36
        && Q5K_SB_WORDS == 44
        && Q2K_SB_WORDS == 21
        && Q6K_SB_BYTES == 210
        && Q3K_SB_BYTES == 110
        && IQ2XXS_SB_BYTES == 66
        && IQ2XS_SB_BYTES == 74
        && IQ2S_SB_BYTES == 82
        && IQ1S_SB_BYTES == 50
        && IQ1M_SB_BYTES == 56
        && Q1_0_SB_BYTES == 36
        && IQ3XXS_SB_BYTES == 98
        && IQ3S_SB_BYTES == 110
);

// Byte offsets inside a Q6_K super-block (ggml's `block_q6_K`): the low
// nibbles `ql` (128 bytes), the high bit pairs `qh` (64), the sixteen int8
// scales, then the f16 `d`.
const Q6K_QL: usize = 0;
pub(super) const Q6K_QH: usize = 128;
pub(super) const Q6K_SCALES: usize = 192;
pub(super) const Q6K_D: usize = 208;
const _: () = assert!(
    Q6K_QH == Q6K_QL + 128
        && Q6K_SCALES == Q6K_QH + 64
        && Q6K_D == Q6K_SCALES + 16
        && Q6K_D + 2 == Q6K_SB_BYTES
);

// Byte offsets inside a Q3_K super-block (ggml's `block_q3_K`): the high
// bits `hmask` (32 bytes), the 2-bit codes `qs` (64), the twelve packed
// 6-bit scales, then the f16 `d`.
const Q3K_HMASK: usize = 0;
pub(super) const Q3K_QS: usize = 32;
pub(super) const Q3K_SCALES: usize = 96;
pub(super) const Q3K_D: usize = 108;
const _: () = assert!(
    Q3K_QS == Q3K_HMASK + 32
        && Q3K_SCALES == Q3K_QS + 64
        && Q3K_D == Q3K_SCALES + 12
        && Q3K_D + 2 == Q3K_SB_BYTES
);

// Byte offsets inside an IQ3_S super-block (ggml's `block_iq3_s`): the f16 `d`,
// the 64 index bytes `qs` (eight a 32-value sub-block), the eight high-bit
// bytes `qh` (one a sub-block), the 32 sign bytes (four a sub-block) and the
// four scale bytes (a nibble a sub-block).
pub(super) const IQ3S_QS: usize = 2;
pub(super) const IQ3S_QH: usize = 66;
pub(super) const IQ3S_SIGNS: usize = 74;
pub(super) const IQ3S_SCALES: usize = 106;
const _: () = assert!(
    IQ3S_QH == IQ3S_QS + 64
        && IQ3S_SIGNS == IQ3S_QH + 8
        && IQ3S_SCALES == IQ3S_SIGNS + 32
        && IQ3S_SCALES + 4 == IQ3S_SB_BYTES
);

/// The K-quant and i-quant weight types the GEMM decodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GemmWeight {
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Iq2Xxs,
    Iq2Xs,
    Iq2S,
    Iq1S,
    Iq1M,
    Q1_0,
    Iq3Xxs,
    Iq3S,
    Iq4Xs,
}

impl GemmWeight {
    /// The GEMM's type for a file tensor of type `ty`: the kernel table's GEMM
    /// entry for it (`kernels::gemm`), where that entry is this GEMM's; any
    /// other type is a `Shape` error that names it.
    pub fn from_ggml(ty: gguf::quant::GgmlType) -> Result<GemmWeight, GpuError> {
        kernels::gemm(ty)
            .and_then(GemmWeight::of_entry)
            .ok_or_else(|| {
                GpuError::shape(
                    "GemmWeight::from_ggml",
                    format!(
                        "{ty:?} is not a type the grouped GEMM decodes (the kernel table's \
                         grouped GEMM entries)"
                    ),
                )
            })
    }

    /// The type of the kernel table's GEMM entry `entry` when it is this
    /// GEMM's; `None` for the 32-value GEMM's entries (`Gemm32Weight`).
    pub(crate) const fn of_entry(entry: GemmEntry) -> Option<GemmWeight> {
        match entry {
            GemmEntry::Q2k => Some(GemmWeight::Q2K),
            GemmEntry::Q3k => Some(GemmWeight::Q3K),
            GemmEntry::Q4k => Some(GemmWeight::Q4K),
            GemmEntry::Q5k => Some(GemmWeight::Q5K),
            GemmEntry::Q6k => Some(GemmWeight::Q6K),
            GemmEntry::Iq2xxs => Some(GemmWeight::Iq2Xxs),
            GemmEntry::Iq2xs => Some(GemmWeight::Iq2Xs),
            GemmEntry::Iq2s => Some(GemmWeight::Iq2S),
            GemmEntry::Iq1s => Some(GemmWeight::Iq1S),
            GemmEntry::Iq1m => Some(GemmWeight::Iq1M),
            GemmEntry::Q1_0 => Some(GemmWeight::Q1_0),
            GemmEntry::Iq3xxs => Some(GemmWeight::Iq3Xxs),
            GemmEntry::Iq3s => Some(GemmWeight::Iq3S),
            GemmEntry::Iq4xs => Some(GemmWeight::Iq4Xs),
            GemmEntry::Q8_0
            | GemmEntry::Q5_0
            | GemmEntry::Q5_1
            | GemmEntry::Iq4nl
            | GemmEntry::Q2_0
            | GemmEntry::Nvfp4
            | GemmEntry::Mxfp8 => None,
        }
    }

    /// Bytes of one 256-value super-block.
    #[must_use]
    pub const fn block_bytes(self) -> usize {
        match self {
            GemmWeight::Q2K => Q2K_SB_BYTES,
            GemmWeight::Q3K => Q3K_SB_BYTES,
            GemmWeight::Q4K => Q4K_SB_BYTES,
            GemmWeight::Q5K => Q5K_SB_BYTES,
            GemmWeight::Q6K => Q6K_SB_BYTES,
            GemmWeight::Iq2Xxs => IQ2XXS_SB_BYTES,
            GemmWeight::Iq2Xs => IQ2XS_SB_BYTES,
            GemmWeight::Iq2S => IQ2S_SB_BYTES,
            GemmWeight::Iq1S => IQ1S_SB_BYTES,
            GemmWeight::Iq1M => IQ1M_SB_BYTES,
            GemmWeight::Q1_0 => Q1_0_SB_BYTES,
            GemmWeight::Iq3Xxs => IQ3XXS_SB_BYTES,
            GemmWeight::Iq3S => IQ3S_SB_BYTES,
            GemmWeight::Iq4Xs => 4 * IQ4XS_SB_WORDS,
        }
    }

    /// Whether the type has a BF16 store ([`GemmKernels::enqueue_gemm_bf16`]).
    #[must_use]
    pub const fn stores_bf16(self) -> bool {
        match self {
            GemmWeight::Q3K
            | GemmWeight::Q4K
            | GemmWeight::Q5K
            | GemmWeight::Q6K
            | GemmWeight::Iq4Xs => true,
            GemmWeight::Q2K
            | GemmWeight::Iq2Xxs
            | GemmWeight::Iq2Xs
            | GemmWeight::Iq2S
            | GemmWeight::Iq1S
            | GemmWeight::Iq1M
            | GemmWeight::Q1_0
            | GemmWeight::Iq3Xxs
            | GemmWeight::Iq3S => false,
        }
    }
}

/// Which activation column a slot reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GemmInput {
    /// Slot `s` reads column `s / top_k`: every slot of a token shares the
    /// token's input (gate and up).
    Shared { top_k: usize },
    /// Slot `s` reads column `s` (down: each slot's own SwiGLU output).
    PerSlot,
}

/// Raw words of one row's super-block `sb`, half `hh` (one 128-value q8_1
/// block), for the Q4_K decode: the super-block's four header words (`d`
/// and `dmin`, then the twelve scale bytes), then for its two 64-value
/// pairs `p = 2·hh, 2·hh + 1` the qs words `8p + t` and `8p + 4 + t` —
/// values `4t..4t+3` and `16+4t..16+4t+3` of both sub-blocks of the pair,
/// low nibbles the even one. `@load` takes the header from `hdr` and the qs
/// words from the row's staged copy at `row` ([`WT_ROW_W`] words: the header,
/// then the half's sixteen qs words in file order).
macro_rules! q4k_dec {
    (@load $hdr:expr, $row:expr, $t:expr) => {{
        let hdr: [u32; 4] = $hdr;
        let row: *mut u32 = $row;
        let t: usize = $t;
        // SAFETY: `row` is a staged row of this step's stage, which the
        // barrier after the stage's wait has published; words `4 + t` to
        // `16 + t` are inside its twenty.
        unsafe {
            [
                hdr[0],
                hdr[1],
                hdr[2],
                hdr[3],
                *row.add(4 + t),
                *row.add(8 + t),
                *row.add(12 + t),
                *row.add(16 + t),
            ]
        }
    }};
    (@frag $r0:ident, $r1:ident, $pp:expr, $hh:expr) => {{
        let m = 0x0f0f_0f0fu32;
        let (i0, i1) = (4 + 2 * $pp, 5 + 2 * $pp);
        let even = [$r0[i0] & m, $r1[i0] & m, $r0[i1] & m, $r1[i1] & m];
        let odd = [
            ($r0[i0] >> 4) & m,
            ($r1[i0] >> 4) & m,
            ($r0[i1] >> 4) & m,
            ($r1[i1] >> 4) & m,
        ];
        let j = 4 * $hh + 2 * $pp;
        let sc = [
            q4k_scale_min(j, $r0[1], $r0[2], $r0[3]).0,
            q4k_scale_min(j, $r1[1], $r1[2], $r1[3]).0,
            q4k_scale_min(j + 1, $r0[1], $r0[2], $r0[3]).0,
            q4k_scale_min(j + 1, $r1[1], $r1[2], $r1[3]).0,
        ];
        (even, odd, sc)
    }};
    (@mma $a:expr, $b0:expr, $b1:expr, $sc:ident, $par:expr, $isum:ident, $first:expr) => {{
        // SAFETY: every lane of the warp reaches this `mma.sync` (the branch
        // around it is on the warp's rows and the block's tile, both uniform)
        // with its fragments in the instruction's layout.
        let d = unsafe { mma_m16n8k32_s32_s8([0; 4], $a, [$b0, $b1]) };
        isum_add!($isum, 0, $sc[2 * $par] * d[0], $first);
        isum_add!($isum, 1, $sc[2 * $par] * d[1], $first);
        isum_add!($isum, 2, $sc[2 * $par + 1] * d[2], $first);
        isum_add!($isum, 3, $sc[2 * $par + 1] * d[3], $first);
    }};
    (@rows $r0:ident, $r1:ident, $hh:expr) => {
        qk_min_rows!($r0, $r1, $hh)
    };
    (@epi $rw:ident, $s8st:ident, $n0:expr, $dcol:ident, $isum:ident, $fold:tt) => {
        qk_min_epi!($rw, $s8st, $n0, $dcol, $isum, $fold)
    };
}

/// The Q5_K decode: as Q4_K with the fifth bit from `qh` — the header, the
/// qh words `4 + t` and `8 + t` (bit `j` of each byte is sub-block `j`'s
/// fifth bit), then the qs words of the two pairs.
macro_rules! q5k_dec {
    (@load $w:ident, $wb:expr, $hh:expr, $t:expr) => {{
        let wb: usize = $wb;
        let q = wb + 12 + 16 * $hh + $t;
        // SAFETY: `wb` is a super-block's first word and every index is below
        // `wb + Q5K_SB_WORDS`, inside the stack by the launch contract.
        unsafe {
            [
                *$w.get_unchecked(wb),
                *$w.get_unchecked(wb + 1),
                *$w.get_unchecked(wb + 2),
                *$w.get_unchecked(wb + 3),
                *$w.get_unchecked(wb + 4 + $t),
                *$w.get_unchecked(wb + 8 + $t),
                *$w.get_unchecked(q),
                *$w.get_unchecked(q + 4),
                *$w.get_unchecked(q + 8),
                *$w.get_unchecked(q + 12),
            ]
        }
    }};
    (@frag $r0:ident, $r1:ident, $pp:expr, $hh:expr) => {{
        let j = 4 * $hh + 2 * $pp;
        let jb = j as u32;
        let (i0, i1) = (6 + 2 * $pp, 7 + 2 * $pp);
        let even = [
            q5k_code($r0[i0], $r0[4], 0, jb),
            q5k_code($r1[i0], $r1[4], 0, jb),
            q5k_code($r0[i1], $r0[5], 0, jb),
            q5k_code($r1[i1], $r1[5], 0, jb),
        ];
        let odd = [
            q5k_code($r0[i0], $r0[4], 4, jb + 1),
            q5k_code($r1[i0], $r1[4], 4, jb + 1),
            q5k_code($r0[i1], $r0[5], 4, jb + 1),
            q5k_code($r1[i1], $r1[5], 4, jb + 1),
        ];
        let sc = [
            q4k_scale_min(j, $r0[1], $r0[2], $r0[3]).0,
            q4k_scale_min(j, $r1[1], $r1[2], $r1[3]).0,
            q4k_scale_min(j + 1, $r0[1], $r0[2], $r0[3]).0,
            q4k_scale_min(j + 1, $r1[1], $r1[2], $r1[3]).0,
        ];
        (even, odd, sc)
    }};
    (@mma $a:expr, $b0:expr, $b1:expr, $sc:ident, $par:expr, $isum:ident, $first:expr) => {
        q4k_dec!(@mma $a, $b0, $b1, $sc, $par, $isum, $first)
    };
    (@rows $r0:ident, $r1:ident, $hh:expr) => {
        qk_min_rows!($r0, $r1, $hh)
    };
    (@epi $rw:ident, $s8st:ident, $n0:expr, $dcol:ident, $isum:ident, $fold:tt) => {
        qk_min_epi!($rw, $s8st, $n0, $dcol, $isum, $fold)
    };
}

/// One product into an `isum` word: its first of the n-tile's step (`first`,
/// a constant after unrolling) writes the word, every later one adds — so
/// each n-tile's `isum` starts from the exact integer 0 without a reset.
macro_rules! isum_add {
    ($isum:ident, $i:expr, $v:expr, $first:expr) => {
        if $first {
            $isum[$i] = $v;
        } else {
            $isum[$i] += $v;
        }
    };
}

/// Q4_K/Q5_K per-step row constants for the epilogue: each row's `d`,
/// `−dmin` and the mins `m_j` of the block's four sub-blocks `j = 4·hh + c`.
macro_rules! qk_min_rows {
    ($r0:ident, $r1:ident, $hh:expr) => {{
        let j = 4 * $hh;
        (
            [
                half_bits_to_f32(($r0[0] & 0xffff) as u16),
                half_bits_to_f32(($r1[0] & 0xffff) as u16),
            ],
            [
                -half_bits_to_f32(($r0[0] >> 16) as u16),
                -half_bits_to_f32(($r1[0] >> 16) as u16),
            ],
            [
                q4k_scale_min(j, $r0[1], $r0[2], $r0[3]).1,
                q4k_scale_min(j + 1, $r0[1], $r0[2], $r0[3]).1,
                q4k_scale_min(j + 2, $r0[1], $r0[2], $r0[3]).1,
                q4k_scale_min(j + 3, $r0[1], $r0[2], $r0[3]).1,
            ],
            [
                q4k_scale_min(j, $r1[1], $r1[2], $r1[3]).1,
                q4k_scale_min(j + 1, $r1[1], $r1[2], $r1[3]).1,
                q4k_scale_min(j + 2, $r1[1], $r1[2], $r1[3]).1,
                q4k_scale_min(j + 3, $r1[1], $r1[2], $r1[3]).1,
            ],
        )
    }};
}

/// An n-tile's four cells folded into `acc[j0..j0 + 4]`: cell `i` takes row
/// `i / 2`'s factors `a`, its own code sums `b` and column `i & 1`'s scale.
/// `fast` folds with [`sum32`] and sets `off` when a column's scale is one
/// [`scale_off`] names; `exact` folds with [`scaled_sum`] into F32 or F64
/// accumulators (module doc, "Range"). `one` is `fast` for a block with no second factors
/// ([`sum32_one`]) whose walk has marked its scales itself.
macro_rules! fold4 {
    (
        @cells $a:expr, $b:expr, $scale:expr, |$i:ident, $ai:ident, $bi:ident, $si:ident|
        $fold:expr
    ) => {{
        let (a, b, scale): ([[f32; 2]; 2], [[f32; 2]; 4], [f32; 2]) = ($a, $b, $scale);
        let mut $i = 0usize;
        while $i < 4 {
            ::cuda_device::thread::__unroll_config::<{ 0 }>();
            let ($ai, $bi, $si) = (a[$i / 2], b[$i], scale[$i & 1]);
            $fold;
            $i += 1;
        }
    }};
    ((fast, $acc:ident, $j0:expr, $off:ident), $a:expr, $b:expr, $scale:expr) => {{
        let scale: [f32; 2] = $scale;
        $off |= $crate::gemm::grouped::scale_off(scale[0])
            | $crate::gemm::grouped::scale_off(scale[1]);
        fold4!(@cells $a, $b, scale, |i, a, b, s| {
            $acc[$j0 + i] = $crate::gemm::grouped::sum32(a, b, s, $acc[$j0 + i])
        })
    }};
    ((one, $acc:ident, $j0:expr, $off:ident), $a:expr, $b:expr, $scale:expr) => {
        fold4!(@cells $a, $b, $scale, |i, a, b, s| {
            $acc[$j0 + i] = $crate::gemm::grouped::sum32_one(a[0], b[0], s, $acc[$j0 + i])
        })
    };
    ((exact, $acc:ident, $j0:expr, $off:ident), $a:expr, $b:expr, $scale:expr) => {
        fold4!(@cells $a, $b, $scale, |i, a, b, s| {
            $acc[$j0 + i] = $crate::gemm::grouped::scaled_sum(
                [f64::from(a[0]), f64::from(a[1])],
                b,
                s,
                f64::from($acc[$j0 + i]),
            ) as _
        })
    };
}

/// Q4_K/Q5_K epilogue of n-tile `nt` for one 128-value block, `isum` its
/// four sums: `imin = Σ_c m_c · s8_c` per (row, column), then the
/// contract's order, `acc = fma(d8, fma(−dmin, f32(imin), d·f32(isum)), acc)`,
/// by [`fold4`]'s `fold`.
macro_rules! qk_min_epi {
    ($rw:ident, $s8st:ident, $n0:expr, $dcol:ident, $isum:ident, $fold:tt) => {{
        let (dr, ndr, m0, m1) = $rw;
        // SAFETY: columns `n0` and `n0 + 1` are below GEMM_BN, so both
        // 16-byte reads are inside this stage's s8, which the barrier after
        // the stage's wait has published.
        let (sa, sb) = unsafe {
            (
                *($s8st.add(4 * $n0) as *const U32x4),
                *($s8st.add(4 * ($n0 + 1)) as *const U32x4),
            )
        };
        let (sa, sb) = (sa.0, sb.0);
        let imin = [
            m0[0] * sa[0] as i32
                + m0[1] * sa[1] as i32
                + m0[2] * sa[2] as i32
                + m0[3] * sa[3] as i32,
            m0[0] * sb[0] as i32
                + m0[1] * sb[1] as i32
                + m0[2] * sb[2] as i32
                + m0[3] * sb[3] as i32,
            m1[0] * sa[0] as i32
                + m1[1] * sa[1] as i32
                + m1[2] * sa[2] as i32
                + m1[3] * sa[3] as i32,
            m1[0] * sb[0] as i32
                + m1[1] * sb[1] as i32
                + m1[2] * sb[2] as i32
                + m1[3] * sb[3] as i32,
        ];
        fold4!(
            $fold,
            [[dr[0], ndr[0]], [dr[1], ndr[1]]],
            [
                [$isum[0] as f32, imin[0] as f32],
                [$isum[1] as f32, imin[1] as f32],
                [$isum[2] as f32, imin[2] as f32],
                [$isum[3] as f32, imin[3] as f32],
            ],
            $dcol
        )
    }};
}

/// Q6_K/Q3_K per-scale-pair `mma`: one `m16n8k16` per 16-value half of the
/// 32 values, each scaled by its own sub-block scale. `sc` holds, per
/// chunk parity, (row g low, row g high, row g+8 low, row g+8 high).
macro_rules! k16_mma {
    ($a:expr, $b0:expr, $b1:expr, $sc:ident, $par:expr, $isum:ident, $first:expr) => {{
        let a: [u32; 4] = $a;
        // SAFETY: as the k32 form — the whole warp issues both `mma.sync`
        // with fragments in the layout; the low half of a k32 A fragment is
        // the k16 fragment of values 0..15, the high half of 16..31.
        let (dl, dh) = unsafe {
            (
                mma_m16n8k16_s32_s8([0; 4], [a[0], a[1]], $b0),
                mma_m16n8k16_s32_s8([0; 4], [a[2], a[3]], $b1),
            )
        };
        let s = 4 * $par;
        isum_add!($isum, 0, $sc[s] * dl[0] + $sc[s + 1] * dh[0], $first);
        isum_add!($isum, 1, $sc[s] * dl[1] + $sc[s + 1] * dh[1], $first);
        isum_add!($isum, 2, $sc[s + 2] * dl[2] + $sc[s + 3] * dh[2], $first);
        isum_add!($isum, 3, $sc[s + 2] * dl[3] + $sc[s + 3] * dh[3], $first);
    }};
}

/// Q6_K/Q3_K epilogue of n-tile `nt`, `isum` its four sums: `acc = fma(d8,
/// d·f32(isum), acc)`, by [`fold4`]'s `fold`.
macro_rules! k16_epi {
    ($rw:ident, $dcol:ident, $isum:ident, $fold:tt) => {{
        let dr = $rw;
        fold4!(
            $fold,
            [[dr[0], 0.0], [dr[1], 0.0]],
            [
                [$isum[0] as f32, 0.0],
                [$isum[1] as f32, 0.0],
                [$isum[2] as f32, 0.0],
                [$isum[3] as f32, 0.0],
            ],
            $dcol
        )
    }};
}

/// The Q6_K decode of one row's half `hh` of a super-block at byte `x`: the
/// four ql windows (`64·hh + 4t` plus 0, 16, 32, 48 — values of chunk
/// parity `c & 1` and half `e` at `32·(c & 1) + 16·e`), the two qh windows
/// (`128 + 32·hh + 4t + 16·e`), the half's eight int8 scales (two words,
/// chunk pair `pp`'s four in word `pp`), and the word holding `d`.
macro_rules! q6k_dec {
    (@load $w:ident, $x:expr, $hh:expr, $t:expr) => {{
        let x: usize = $x;
        let l = 4 * $t;
        let lq = x + 64 * $hh + l;
        let lh = x + Q6K_QH + 32 * $hh + l;
        let ls = x + Q6K_SCALES + 8 * $hh;
        let dx = x + Q6K_D;
        // SAFETY: every window starts at an even byte of the super-block at
        // or below `x + Q6K_SCALES + 12`, and the word holding `d` is the one
        // covering bytes `x + Q6K_D, x + Q6K_D + 1`; with the stack's byte
        // stream padded to whole words these reads stay inside it (launch
        // contract).
        unsafe {
            [
                win($w, lq),
                win($w, lq + 16),
                win($w, lq + 32),
                win($w, lq + 48),
                win($w, lh),
                win($w, lh + 16),
                win($w, ls),
                win($w, ls + 4),
                *$w.get_unchecked(dx / 4) >> (8 * (dx & 2) as u32),
            ]
        }
    }};
    (@frag $r0:ident, $r1:ident, $pp:expr, $hh:expr) => {{
        let nib = 4 * $pp as u32;
        let even = [
            q6k_dequant($r0[0], $r0[4], nib, nib),
            q6k_dequant($r1[0], $r1[4], nib, nib),
            q6k_dequant($r0[1], $r0[5], nib, nib),
            q6k_dequant($r1[1], $r1[5], nib, nib),
        ];
        let odd = [
            q6k_dequant($r0[2], $r0[4], nib, nib + 2),
            q6k_dequant($r1[2], $r1[4], nib, nib + 2),
            q6k_dequant($r0[3], $r0[5], nib, nib + 2),
            q6k_dequant($r1[3], $r1[5], nib, nib + 2),
        ];
        let (s0, s1) = ($r0[6 + $pp], $r1[6 + $pp]);
        let sc = [
            sbyte(s0, 0),
            sbyte(s0, 1),
            sbyte(s1, 0),
            sbyte(s1, 1),
            sbyte(s0, 2),
            sbyte(s0, 3),
            sbyte(s1, 2),
            sbyte(s1, 3),
        ];
        (even, odd, sc)
    }};
    (@mma $a:expr, $b0:expr, $b1:expr, $sc:ident, $par:expr, $isum:ident, $first:expr) => {
        k16_mma!($a, $b0, $b1, $sc, $par, $isum, $first)
    };
    (@rows $r0:ident, $r1:ident, $hh:expr) => {
        [
            half_bits_to_f32(($r0[8] & 0xffff) as u16),
            half_bits_to_f32(($r1[8] & 0xffff) as u16),
        ]
    };
    (@epi $rw:ident, $s8st:ident, $n0:expr, $dcol:ident, $isum:ident, $fold:tt) => {{
        let _ = ($s8st, $n0);
        k16_epi!($rw, $dcol, $isum, $fold)
    }};
}

/// The Q3_K decode of one row's half `hh` of a super-block at byte `x`: the
/// two hmask windows (`4t + 16·e`, bit `4·hh + j` of each byte is chunk
/// `j`'s high bit), the two qs windows (`32 + 32·hh + 4t + 16·e`, field `j`
/// at bit `2j`), the three scale words, and the word holding `d`.
macro_rules! q3k_dec {
    (@load $w:ident, $x:expr, $hh:expr, $t:expr) => {{
        let x: usize = $x;
        let l = 4 * $t;
        let lq = x + Q3K_QS + 32 * $hh + l;
        let dx = x + Q3K_D;
        // SAFETY: every window starts at an even byte of the super-block at
        // or below `x + Q3K_SCALES + 8`, and the word holding `d` covers bytes
        // `x + Q3K_D, x + Q3K_D + 1`; with the stack's byte stream padded to
        // whole words these reads stay inside it (launch contract).
        unsafe {
            [
                win($w, x + l),
                win($w, x + l + 16),
                win($w, lq),
                win($w, lq + 16),
                win($w, x + Q3K_SCALES),
                win($w, x + Q3K_SCALES + 4),
                win($w, x + Q3K_SCALES + 8),
                *$w.get_unchecked(dx / 4) >> (8 * (dx & 2) as u32),
            ]
        }
    }};
    (@frag $r0:ident, $r1:ident, $pp:expr, $hh:expr) => {{
        let j = 2 * $pp as u32;
        let hb = 4 * $hh as u32 + j;
        let even = [
            q3k_code($r0[2], $r0[0], j, hb),
            q3k_code($r1[2], $r1[0], j, hb),
            q3k_code($r0[3], $r0[1], j, hb),
            q3k_code($r1[3], $r1[1], j, hb),
        ];
        let odd = [
            q3k_code($r0[2], $r0[0], j + 1, hb + 1),
            q3k_code($r1[2], $r1[0], j + 1, hb + 1),
            q3k_code($r0[3], $r0[1], j + 1, hb + 1),
            q3k_code($r1[3], $r1[1], j + 1, hb + 1),
        ];
        let s0 = q3k_scale_word($r0[4], $r0[5], $r0[6], $hh, $pp);
        let s1 = q3k_scale_word($r1[4], $r1[5], $r1[6], $hh, $pp);
        let sc = [
            ubyte(s0, 0) - 32,
            ubyte(s0, 1) - 32,
            ubyte(s1, 0) - 32,
            ubyte(s1, 1) - 32,
            ubyte(s0, 2) - 32,
            ubyte(s0, 3) - 32,
            ubyte(s1, 2) - 32,
            ubyte(s1, 3) - 32,
        ];
        (even, odd, sc)
    }};
    (@mma $a:expr, $b0:expr, $b1:expr, $sc:ident, $par:expr, $isum:ident, $first:expr) => {
        k16_mma!($a, $b0, $b1, $sc, $par, $isum, $first)
    };
    (@rows $r0:ident, $r1:ident, $hh:expr) => {
        [
            half_bits_to_f32(($r0[7] & 0xffff) as u16),
            half_bits_to_f32(($r1[7] & 0xffff) as u16),
        ]
    };
    (@epi $rw:ident, $s8st:ident, $n0:expr, $dcol:ident, $isum:ident, $fold:tt) => {{
        let _ = ($s8st, $n0);
        k16_epi!($rw, $dcol, $isum, $fold)
    }};
}

/// The IQ2_XXS decode of one row's half `hh` of a super-block at byte `x`:
/// per sub-block `s = 4·hh .. 4·hh + 3` the lane's two signed-grid fragment
/// words and integer scale ([`iq2xxs_lane`]; the sub-block's group-index and
/// aux words at `2 + 32·hh + 8s` and `2 + 32·hh + 8s + 4`), then the word
/// holding `d`. `@frag` only selects per pair; `@rows` scales by `d/8`,
/// exact in f32.
macro_rules! iq2xxs_dec {
    (@load $w:ident, $x:expr, $hh:expr, $t:expr) => {{
        let x: usize = $x;
        let t: u32 = $t as u32;
        let iq = x + 2 + 32 * $hh;
        // SAFETY: every window starts at an even byte of the super-block, at
        // or below `x + 2 + 32·hh + 28`, and the word holding `d` covers
        // bytes `x, x + 1`; with the stack's byte stream padded to whole
        // words these reads stay inside it (launch contract).
        unsafe {
            let (a0, a1, s0) = iq2xxs_lane(win($w, iq), win($w, iq + 4), t);
            let (b0, b1, s1) = iq2xxs_lane(win($w, iq + 8), win($w, iq + 12), t);
            let (c0, c1, s2) = iq2xxs_lane(win($w, iq + 16), win($w, iq + 20), t);
            let (d0, d1, s3) = iq2xxs_lane(win($w, iq + 24), win($w, iq + 28), t);
            [
                a0, a1, s0, b0, b1, s1, c0, c1, s2, d0, d1, s3,
                *$w.get_unchecked(x / 4) >> (8 * (x & 2) as u32),
            ]
        }
    }};
    (@frag $r0:ident, $r1:ident, $pp:expr, $hh:expr) => {
        iq3xxs_dec!(@frag $r0, $r1, $pp, $hh)
    };
    (@mma $a:expr, $b0:expr, $b1:expr, $sc:ident, $par:expr, $isum:ident, $first:expr) => {
        q4k_dec!(@mma $a, $b0, $b1, $sc, $par, $isum, $first)
    };
    (@rows $r0:ident, $r1:ident, $hh:expr) => {
        [
            half_bits_to_f32(($r0[12] & 0xffff) as u16) * 0.125,
            half_bits_to_f32(($r1[12] & 0xffff) as u16) * 0.125,
        ]
    };
    (@epi $rw:ident, $s8st:ident, $n0:expr, $dcol:ident, $isum:ident, $fold:tt) => {{
        let _ = ($s8st, $n0);
        k16_epi!($rw, $dcol, $isum, $fold)
    }};
}

/// The IQ3_XXS decode of one row's half `hh` of a super-block at byte `x`:
/// per sub-block `s = 4·hh .. 4·hh + 3` the lane's two signed-grid fragment
/// words and integer scale ([`iq3xxs_lane`]; the sub-block's index bytes at
/// `2 + 32·hh + 8s`, its aux word at `66 + 16·hh + 4s`), then the word
/// holding `d`. `@frag` only selects per pair; `@rows` scales by `d/4`,
/// exact in f32.
macro_rules! iq3xxs_dec {
    (@load $w:ident, $x:expr, $hh:expr, $t:expr) => {{
        let x: usize = $x;
        let t: u32 = $t as u32;
        let iq = x + 2 + 32 * $hh;
        let ia = x + 66 + 16 * $hh;
        let sh = 8 * t;
        // SAFETY: every window starts at an even byte of the super-block, at
        // or below `x + 66 + 16·hh + 12`, and the word holding `d` covers
        // bytes `x, x + 1`; with the stack's byte stream padded to whole
        // words these reads stay inside it (launch contract).
        unsafe {
            let (a0, a1, s0) = iq3xxs_lane(win($w, iq) >> sh, win($w, iq + 4) >> sh, win($w, ia), t);
            let (b0, b1, s1) =
                iq3xxs_lane(win($w, iq + 8) >> sh, win($w, iq + 12) >> sh, win($w, ia + 4), t);
            let (c0, c1, s2) =
                iq3xxs_lane(win($w, iq + 16) >> sh, win($w, iq + 20) >> sh, win($w, ia + 8), t);
            let (d0, d1, s3) =
                iq3xxs_lane(win($w, iq + 24) >> sh, win($w, iq + 28) >> sh, win($w, ia + 12), t);
            [
                a0, a1, s0, b0, b1, s1, c0, c1, s2, d0, d1, s3,
                *$w.get_unchecked(x / 4) >> (8 * (x & 2) as u32),
            ]
        }
    }};
    (@frag $r0:ident, $r1:ident, $pp:expr, $hh:expr) => {{
        let (e, o) = (6 * $pp, 6 * $pp + 3);
        (
            [$r0[e], $r1[e], $r0[e + 1], $r1[e + 1]],
            [$r0[o], $r1[o], $r0[o + 1], $r1[o + 1]],
            [
                $r0[e + 2] as i32,
                $r1[e + 2] as i32,
                $r0[o + 2] as i32,
                $r1[o + 2] as i32,
            ],
        )
    }};
    (@mma $a:expr, $b0:expr, $b1:expr, $sc:ident, $par:expr, $isum:ident, $first:expr) => {
        q4k_dec!(@mma $a, $b0, $b1, $sc, $par, $isum, $first)
    };
    (@rows $r0:ident, $r1:ident, $hh:expr) => {
        [
            half_bits_to_f32(($r0[12] & 0xffff) as u16) * 0.25,
            half_bits_to_f32(($r1[12] & 0xffff) as u16) * 0.25,
        ]
    };
    (@epi $rw:ident, $s8st:ident, $n0:expr, $dcol:ident, $isum:ident, $fold:tt) => {{
        let _ = ($s8st, $n0);
        k16_epi!($rw, $dcol, $isum, $fold)
    }};
}

/// The IQ3_S decode of one row's half `hh` of a super-block at byte `x`: per
/// sub-block `s = 4·hh .. 4·hh + 3` the lane's two signed-grid fragment words
/// and integer scale ([`iq3s_lane`]; the sub-block's index bytes at
/// `2 + 32·hh + 8s`, its sign bytes at `74 + 16·hh + 4s`, its `qh` byte from
/// the half's four-byte window at `66 + 4·hh` and its scale nibble from the
/// half's two scale bytes at `106 + 2·hh`), then the word holding `d`. `@frag`
/// only selects per pair, as IQ3_XXS's; `@rows` is `d` itself, the grid being
/// unscaled.
macro_rules! iq3s_dec {
    (@load $w:ident, $x:expr, $hh:expr, $t:expr) => {{
        let x: usize = $x;
        let t: u32 = $t as u32;
        let iq = x + IQ3S_QS + 32 * $hh;
        let ig = x + IQ3S_SIGNS + 16 * $hh;
        let sa = x + IQ3S_SCALES + 2 * $hh;
        let sh = 8 * t;
        // SAFETY: every window starts at an even byte of the super-block, at
        // or below `x + 74 + 16·hh + 12`, and ends inside it; the scale
        // halfword at `sa` (even) lies in one word, and the word holding `d`
        // covers bytes `x, x + 1`; with the stack's byte stream padded to
        // whole words these reads stay inside it (launch contract).
        unsafe {
            let qh = win($w, x + IQ3S_QH + 4 * $hh);
            let sc = *$w.get_unchecked(sa / 4) >> (8 * (sa & 2) as u32);
            let (a0, a1, s0) =
                iq3s_lane(win($w, iq) >> sh, win($w, iq + 4) >> sh, qh, win($w, ig), sc, t);
            let (b0, b1, s1) = iq3s_lane(
                win($w, iq + 8) >> sh,
                win($w, iq + 12) >> sh,
                qh >> 8,
                win($w, ig + 4),
                sc >> 4,
                t,
            );
            let (c0, c1, s2) = iq3s_lane(
                win($w, iq + 16) >> sh,
                win($w, iq + 20) >> sh,
                qh >> 16,
                win($w, ig + 8),
                sc >> 8,
                t,
            );
            let (d0, d1, s3) = iq3s_lane(
                win($w, iq + 24) >> sh,
                win($w, iq + 28) >> sh,
                qh >> 24,
                win($w, ig + 12),
                sc >> 12,
                t,
            );
            [
                a0, a1, s0, b0, b1, s1, c0, c1, s2, d0, d1, s3,
                *$w.get_unchecked(x / 4) >> (8 * (x & 2) as u32),
            ]
        }
    }};
    (@frag $r0:ident, $r1:ident, $pp:expr, $hh:expr) => {
        iq3xxs_dec!(@frag $r0, $r1, $pp, $hh)
    };
    (@mma $a:expr, $b0:expr, $b1:expr, $sc:ident, $par:expr, $isum:ident, $first:expr) => {
        q4k_dec!(@mma $a, $b0, $b1, $sc, $par, $isum, $first)
    };
    (@rows $r0:ident, $r1:ident, $hh:expr) => {
        [
            half_bits_to_f32(($r0[12] & 0xffff) as u16),
            half_bits_to_f32(($r1[12] & 0xffff) as u16),
        ]
    };
    (@epi $rw:ident, $s8st:ident, $n0:expr, $dcol:ident, $isum:ident, $fold:tt) => {{
        let _ = ($s8st, $n0);
        k16_epi!($rw, $dcol, $isum, $fold)
    }};
}

/// The `@frag` of the decodes with two scales a sub-block (IQ2_XS, IQ2_S,
/// IQ1_M): the third word of each sub-block's triple packs the factors of its
/// values 0..15 and 16..31 in bytes 0 and 1, and the scales go to
/// [`k16_mma`] as one pair a row, a row's pair for the even sub-block of the
/// pair first.
macro_rules! k16_iq_frag {
    ($r0:ident, $r1:ident, $pp:expr) => {{
        let (e, o) = (6 * $pp, 6 * $pp + 3);
        (
            [$r0[e], $r1[e], $r0[e + 1], $r1[e + 1]],
            [$r0[o], $r1[o], $r0[o + 1], $r1[o + 1]],
            [
                ubyte($r0[e + 2], 0),
                ubyte($r0[e + 2], 1),
                ubyte($r1[e + 2], 0),
                ubyte($r1[e + 2], 1),
                ubyte($r0[o + 2], 0),
                ubyte($r0[o + 2], 1),
                ubyte($r1[o + 2], 0),
                ubyte($r1[o + 2], 1),
            ],
        )
    }};
}

/// The IQ2_XS decode of one row's half `hh` of a super-block at byte `x`:
/// per sub-block `s = 4·hh .. 4·hh + 3` the lane's two signed-grid fragment
/// words and its two integer scales ([`iq2xs_lane`]; the sub-block's four
/// codes at `2 + 32·hh + 8s`, its scale byte from the half's four-byte window
/// at `66 + 4·hh`), then the word holding `d`. The scales are per 16 values,
/// so the products are [`k16_mma`]'s; `@rows` scales by `d/8`, exact in f32.
macro_rules! iq2xs_dec {
    (@load $w:ident, $x:expr, $hh:expr, $t:expr) => {{
        let x: usize = $x;
        let t: u32 = $t as u32;
        let iq = x + 2 + 32 * $hh;
        // SAFETY: every window starts at an even byte of the super-block, at
        // or below `x + 2 + 32·hh + 28`, and ends inside it; the scale window
        // at `66 + 4·hh` ends at byte `x + 73`; the word holding `d` covers
        // bytes `x, x + 1`; with the stack's byte stream padded to whole words
        // these reads stay inside it (launch contract).
        unsafe {
            let sc = win($w, x + 66 + 4 * $hh);
            let (a0, a1, s0) = iq2xs_lane(win($w, iq), win($w, iq + 4), sc, t);
            let (b0, b1, s1) = iq2xs_lane(win($w, iq + 8), win($w, iq + 12), sc >> 8, t);
            let (c0, c1, s2) = iq2xs_lane(win($w, iq + 16), win($w, iq + 20), sc >> 16, t);
            let (d0, d1, s3) = iq2xs_lane(win($w, iq + 24), win($w, iq + 28), sc >> 24, t);
            [
                a0,
                a1,
                s0,
                b0,
                b1,
                s1,
                c0,
                c1,
                s2,
                d0,
                d1,
                s3,
                *$w.get_unchecked(x / 4) >> (8 * (x & 2) as u32),
            ]
        }
    }};
    (@frag $r0:ident, $r1:ident, $pp:expr, $hh:expr) => {
        k16_iq_frag!($r0, $r1, $pp)
    };
    (@mma $a:expr, $b0:expr, $b1:expr, $sc:ident, $par:expr, $isum:ident, $first:expr) => {
        k16_mma!($a, $b0, $b1, $sc, $par, $isum, $first)
    };
    (@rows $r0:ident, $r1:ident, $hh:expr) => {
        [
            half_bits_to_f32(($r0[12] & 0xffff) as u16) * 0.125,
            half_bits_to_f32(($r1[12] & 0xffff) as u16) * 0.125,
        ]
    };
    (@epi $rw:ident, $s8st:ident, $n0:expr, $dcol:ident, $isum:ident, $fold:tt) => {{
        let _ = ($s8st, $n0);
        k16_epi!($rw, $dcol, $isum, $fold)
    }};
}

/// The IQ2_S decode of one row's half `hh` of a super-block at byte `x`: per
/// sub-block `s = 4·hh .. 4·hh + 3` the lane's two signed-grid fragment words
/// and its two integer scales ([`iq2s_lane`]; the sub-block's index bytes at
/// `2 + 16·hh + 4s`, its sign bytes at `34 + 16·hh + 4s`, its `qh` byte from
/// the half's four-byte window at `66 + 4·hh` and its scale byte from the one
/// at `74 + 4·hh`), then the word holding `d`. `@frag`, `@mma`, `@rows` and
/// `@epi` are IQ2_XS's.
macro_rules! iq2s_dec {
    (@load $w:ident, $x:expr, $hh:expr, $t:expr) => {{
        let x: usize = $x;
        let t: u32 = $t as u32;
        let iq = x + 2 + 16 * $hh;
        let ig = x + 34 + 16 * $hh;
        // SAFETY: every window starts at an even byte of the super-block, at
        // or below `x + 34 + 16·hh + 12`, and ends inside it; the `qh` and
        // scale windows at `66 + 4·hh` and `74 + 4·hh` end at byte `x + 81`;
        // the word holding `d` covers bytes `x, x + 1`; with the stack's byte
        // stream padded to whole words these reads stay inside it (launch
        // contract).
        unsafe {
            let qh = win($w, x + 66 + 4 * $hh);
            let sc = win($w, x + 74 + 4 * $hh);
            let (a0, a1, s0) = iq2s_lane(win($w, iq), win($w, ig), qh, sc, t);
            let (b0, b1, s1) = iq2s_lane(win($w, iq + 4), win($w, ig + 4), qh >> 8, sc >> 8, t);
            let (c0, c1, s2) = iq2s_lane(win($w, iq + 8), win($w, ig + 8), qh >> 16, sc >> 16, t);
            let (d0, d1, s3) =
                iq2s_lane(win($w, iq + 12), win($w, ig + 12), qh >> 24, sc >> 24, t);
            [
                a0, a1, s0, b0, b1, s1, c0, c1, s2, d0, d1, s3,
                *$w.get_unchecked(x / 4) >> (8 * (x & 2) as u32),
            ]
        }
    }};
    (@frag $r0:ident, $r1:ident, $pp:expr, $hh:expr) => {
        k16_iq_frag!($r0, $r1, $pp)
    };
    (@mma $a:expr, $b0:expr, $b1:expr, $sc:ident, $par:expr, $isum:ident, $first:expr) => {
        k16_mma!($a, $b0, $b1, $sc, $par, $isum, $first)
    };
    (@rows $r0:ident, $r1:ident, $hh:expr) => {
        iq2xs_dec!(@rows $r0, $r1, $hh)
    };
    (@epi $rw:ident, $s8st:ident, $n0:expr, $dcol:ident, $isum:ident, $fold:tt) => {{
        let _ = ($s8st, $n0);
        k16_epi!($rw, $dcol, $isum, $fold)
    }};
}

/// The IQ1_S decode of one row's half `hh` of a super-block at byte `x`: per
/// sub-block `s = 4·hh .. 4·hh + 3` the lane's two int8-weight fragment words
/// and integer scale ([`iq1s_lane`]; the sub-block's index bytes at `2 + 16·hh
/// + 4s`, its `qh` halfword from the half's two four-byte windows at `34 + 8·hh`
/// and `38 + 8·hh`), then the word holding `d`. One scale per 32 values, so
/// `@frag` and `@mma` are IQ3_XXS's and the products `m16n8k32`; `@rows`
/// scales by `d/8`, exact in f32, the weights being `8g ± 1`.
macro_rules! iq1s_dec {
    (@load $w:ident, $x:expr, $hh:expr, $t:expr) => {{
        let x: usize = $x;
        let t: u32 = $t as u32;
        let iq = x + 2 + 16 * $hh;
        // SAFETY: every window starts at an even byte of the super-block, at
        // or below `x + 2 + 16·hh + 12` and `x + 38 + 8·hh`, and ends inside
        // it; the word holding `d` covers bytes `x, x + 1`; with the stack's
        // byte stream padded to whole words these reads stay inside it
        // (launch contract).
        unsafe {
            let (qa, qb) = (win($w, x + 34 + 8 * $hh), win($w, x + 38 + 8 * $hh));
            let (a0, a1, s0) = iq1s_lane(win($w, iq), qa, t);
            let (b0, b1, s1) = iq1s_lane(win($w, iq + 4), qa >> 16, t);
            let (c0, c1, s2) = iq1s_lane(win($w, iq + 8), qb, t);
            let (d0, d1, s3) = iq1s_lane(win($w, iq + 12), qb >> 16, t);
            [
                a0, a1, s0, b0, b1, s1, c0, c1, s2, d0, d1, s3,
                *$w.get_unchecked(x / 4) >> (8 * (x & 2) as u32),
            ]
        }
    }};
    (@frag $r0:ident, $r1:ident, $pp:expr, $hh:expr) => {
        iq3xxs_dec!(@frag $r0, $r1, $pp, $hh)
    };
    (@mma $a:expr, $b0:expr, $b1:expr, $sc:ident, $par:expr, $isum:ident, $first:expr) => {
        q4k_dec!(@mma $a, $b0, $b1, $sc, $par, $isum, $first)
    };
    (@rows $r0:ident, $r1:ident, $hh:expr) => {
        iq2xs_dec!(@rows $r0, $r1, $hh)
    };
    (@epi $rw:ident, $s8st:ident, $n0:expr, $dcol:ident, $isum:ident, $fold:tt) => {{
        let _ = ($s8st, $n0);
        k16_epi!($rw, $dcol, $isum, $fold)
    }};
}

/// The IQ1_M decode of one row's half `hh` of a super-block at byte `x` (a
/// multiple of 56, so word `x/4`): per sub-block `s = 4·hh .. 4·hh + 3` the
/// lane's two int8-weight fragment words and its two integer scales
/// ([`iq1m_lane`]; the sub-block's index bytes are word `x/4 + 4·hh + s`, its
/// `qh` halfword half of word `x/4 + 8 + 2·hh + s/2`, its two 3-bit scales
/// bits `6·(s & 1)` of halfword `s/2` of the half's scale word `x/4 + 12 +
/// hh`), then `d`, whose f16 is built from the top nibbles of the block's four
/// scale halfwords. `@frag`, `@mma`, `@rows` and `@epi` are IQ2_XS's.
macro_rules! iq1m_dec {
    (@load $w:ident, $x:expr, $hh:expr, $t:expr) => {{
        let x: usize = $x;
        let t: u32 = $t as u32;
        let wb = x / 4;
        // SAFETY: wb is a word of a 14-word super-block that lies inside the
        // stack by the launch contract, and every index below is under
        // `wb + 14`.
        unsafe {
            let (qa, qb) = (
                *$w.get_unchecked(wb + 8 + 2 * $hh),
                *$w.get_unchecked(wb + 9 + 2 * $hh),
            );
            let (s01, s23) = (*$w.get_unchecked(wb + 12), *$w.get_unchecked(wb + 13));
            let sw = if $hh == 0 { s01 } else { s23 };
            let (a0, a1, s0) = iq1m_lane(*$w.get_unchecked(wb + 4 * $hh), qa, sw, t);
            let (b0, b1, s1) =
                iq1m_lane(*$w.get_unchecked(wb + 4 * $hh + 1), qa >> 16, sw >> 6, t);
            let (c0, c1, s2) =
                iq1m_lane(*$w.get_unchecked(wb + 4 * $hh + 2), qb, sw >> 16, t);
            let (d0, d1, s3) =
                iq1m_lane(*$w.get_unchecked(wb + 4 * $hh + 3), qb >> 16, sw >> 22, t);
            [
                a0, a1, s0, b0, b1, s1, c0, c1, s2, d0, d1, s3,
                u32::from(iq1m_scale_bits([
                    s01 as u16,
                    (s01 >> 16) as u16,
                    s23 as u16,
                    (s23 >> 16) as u16,
                ])),
            ]
        }
    }};
    (@frag $r0:ident, $r1:ident, $pp:expr, $hh:expr) => {
        k16_iq_frag!($r0, $r1, $pp)
    };
    (@mma $a:expr, $b0:expr, $b1:expr, $sc:ident, $par:expr, $isum:ident, $first:expr) => {
        k16_mma!($a, $b0, $b1, $sc, $par, $isum, $first)
    };
    (@rows $r0:ident, $r1:ident, $hh:expr) => {
        iq2xs_dec!(@rows $r0, $r1, $hh)
    };
    (@epi $rw:ident, $s8st:ident, $n0:expr, $dcol:ident, $isum:ident, $fold:tt) => {{
        let _ = ($s8st, $n0);
        k16_epi!($rw, $dcol, $isum, $fold)
    }};
}

/// The Q1_0 decode of one row's half `hh` of a super-block at byte `x` (a
/// multiple of 36, so word `x/4`): the half is one 128-value block, in the five
/// words from `x/4 + 4·hh`, its `d` half `hh` of the first and sub-block `s`'s
/// four code bytes the word pair `s, s + 1` shifted by `16 + 16·hh` bits. Per
/// sub-block the lane's two fragment words of `±1` weights ([`q1_0_lane`]), then
/// `d`. The products are `m16n8k32` and take no integer scale; `@epi` is IQ2_XS's.
macro_rules! q1_0_dec {
    (@load $w:ident, $x:expr, $hh:expr, $t:expr) => {{
        let wb: usize = $x / 4 + 4 * $hh;
        let t: u32 = $t as u32;
        // SAFETY: `x/4` is the first word of a 9-word super-block that lies
        // inside the stack by the launch contract, and wb + 4 <= x/4 + 8.
        unsafe {
            let v = [
                *$w.get_unchecked(wb),
                *$w.get_unchecked(wb + 1),
                *$w.get_unchecked(wb + 2),
                *$w.get_unchecked(wb + 3),
                *$w.get_unchecked(wb + 4),
            ];
            let sh = 16 + 16 * $hh as u32;
            let (a0, a1) = q1_0_lane(q8_0_code(v[0], v[1], sh), t);
            let (b0, b1) = q1_0_lane(q8_0_code(v[1], v[2], sh), t);
            let (c0, c1) = q1_0_lane(q8_0_code(v[2], v[3], sh), t);
            let (d0, d1) = q1_0_lane(q8_0_code(v[3], v[4], sh), t);
            [a0, a1, b0, b1, c0, c1, d0, d1, v[0] >> (16 * $hh as u32)]
        }
    }};
    (@frag $r0:ident, $r1:ident, $pp:expr, $hh:expr) => {{
        let (e, o) = (4 * $pp, 4 * $pp + 2);
        (
            [$r0[e], $r1[e], $r0[e + 1], $r1[e + 1]],
            [$r0[o], $r1[o], $r0[o + 1], $r1[o + 1]],
            (),
        )
    }};
    (@mma $a:expr, $b0:expr, $b1:expr, $sc:ident, $par:expr, $isum:ident, $first:expr) => {{
        let () = $sc;
        // SAFETY: every lane of the warp reaches this `mma.sync` (the branch
        // around it is on the warp's rows and the block's tile, both uniform)
        // with its fragments in the instruction's layout.
        let d = unsafe { mma_m16n8k32_s32_s8([0; 4], $a, [$b0, $b1]) };
        isum_add!($isum, 0, d[0], $first);
        isum_add!($isum, 1, d[1], $first);
        isum_add!($isum, 2, d[2], $first);
        isum_add!($isum, 3, d[3], $first);
    }};
    (@rows $r0:ident, $r1:ident, $hh:expr) => {
        [
            half_bits_to_f32(($r0[8] & 0xffff) as u16),
            half_bits_to_f32(($r1[8] & 0xffff) as u16),
        ]
    };
    (@epi $rw:ident, $s8st:ident, $n0:expr, $dcol:ident, $isum:ident, $fold:tt) => {{
        let _ = ($s8st, $n0);
        k16_epi!($rw, $dcol, $isum, $fold)
    }};
}

/// The IQ4_XS decode of one row's half `hh` of a super-block at word `wb`:
/// the super-block's first two words (`d | scales_h << 16`, then `scales_l`),
/// then code word `t` of each of the half's four sub-blocks (sub-block `c`'s
/// 16 code bytes at `8 + 16·c`: word `t`'s low nibbles are values `4t..4t+3`
/// and its high nibbles `16+4t..`). `@frag` decodes each code word through
/// `iq.rs`'s register table and reads its scale from the header words.
macro_rules! iq4xs_dec {
    (@load $w:ident, $wb:expr, $hh:expr, $t:expr) => {{
        let wb: usize = $wb;
        let q = wb + 2 + 16 * $hh + $t;
        // SAFETY: `wb` is a super-block's first word and every index is below
        // `wb + IQ4XS_SB_WORDS`, inside the stack by the launch contract.
        unsafe {
            [
                *$w.get_unchecked(wb),
                *$w.get_unchecked(wb + 1),
                *$w.get_unchecked(q),
                *$w.get_unchecked(q + 4),
                *$w.get_unchecked(q + 8),
                *$w.get_unchecked(q + 12),
            ]
        }
    }};
    (@frag $r0:ident, $r1:ident, $pp:expr, $hh:expr) => {{
        let (e, o) = (2 + 2 * $pp, 3 + 2 * $pp);
        let c = 4 * $hh as u32 + 2 * $pp as u32;
        let (le0, hi0) = iq4_word($r0[e]);
        let (le1, hi1) = iq4_word($r1[e]);
        let (lo0, ho0) = iq4_word($r0[o]);
        let (lo1, ho1) = iq4_word($r1[o]);
        (
            [le0, le1, hi0, hi1],
            [lo0, lo1, ho0, ho1],
            [
                iq4xs_scale($r0[0], $r0[1], c),
                iq4xs_scale($r1[0], $r1[1], c),
                iq4xs_scale($r0[0], $r0[1], c + 1),
                iq4xs_scale($r1[0], $r1[1], c + 1),
            ],
        )
    }};
    (@mma $a:expr, $b0:expr, $b1:expr, $sc:ident, $par:expr, $isum:ident, $first:expr) => {
        q4k_dec!(@mma $a, $b0, $b1, $sc, $par, $isum, $first)
    };
    (@rows $r0:ident, $r1:ident, $hh:expr) => {
        [
            half_bits_to_f32(($r0[0] & 0xffff) as u16),
            half_bits_to_f32(($r1[0] & 0xffff) as u16),
        ]
    };
    (@epi $rw:ident, $s8st:ident, $n0:expr, $dcol:ident, $isum:ident, $fold:tt) => {{
        let _ = ($s8st, $n0);
        k16_epi!($rw, $dcol, $isum, $fold)
    }};
}

/// The Q2_K decode of one row's half `hh` of a super-block at word `wb`: the
/// half's eight scale bytes (two words, sub-block `4·hh + c`'s pair in halfword
/// `c & 1` of word `c / 2`), its code words `t` and `4 + t` (values `4t..4t+3`
/// and `16+4t..`, sub-block `c`'s at bits `2c` of every byte), then `d | dmin <<
/// 16`. A scale byte is one 16-value half's scale (low nibble) and min (high):
/// `@frag` multiplies the codes by the scale in place — four bytes of at most
/// 3 · 15 = 45, so no byte carries — and spreads the min over a fragment of its
/// own, so one `m16n8k32` gives `isum`'s term and one `imin`'s.
macro_rules! q2k_dec {
    (@load $w:ident, $wb:expr, $hh:expr, $t:expr) => {{
        let wb: usize = $wb;
        let q = wb + 4 + 8 * $hh + $t;
        // SAFETY: `wb` is a super-block's first word and every index is below
        // `wb + Q2K_SB_WORDS`, inside the stack by the launch contract.
        unsafe {
            [
                *$w.get_unchecked(wb + 2 * $hh),
                *$w.get_unchecked(wb + 2 * $hh + 1),
                *$w.get_unchecked(q),
                *$w.get_unchecked(q + 4),
                *$w.get_unchecked(wb + 20),
            ]
        }
    }};
    (@frag $r0:ident, $r1:ident, $pp:expr, $hh:expr) => {{
        let f = 4 * $pp as u32;
        let (s0, s1) = ($r0[$pp], $r1[$pp]);
        (
            [
                q2k_scaled($r0[2] >> f, s0),
                q2k_scaled($r1[2] >> f, s1),
                q2k_scaled($r0[3] >> f, s0 >> 8),
                q2k_scaled($r1[3] >> f, s1 >> 8),
            ],
            [
                q2k_scaled($r0[2] >> (f + 2), s0 >> 16),
                q2k_scaled($r1[2] >> (f + 2), s1 >> 16),
                q2k_scaled($r0[3] >> (f + 2), s0 >> 24),
                q2k_scaled($r1[3] >> (f + 2), s1 >> 24),
            ],
            [
                [
                    q2k_mins(s0),
                    q2k_mins(s1),
                    q2k_mins(s0 >> 8),
                    q2k_mins(s1 >> 8),
                ],
                [
                    q2k_mins(s0 >> 16),
                    q2k_mins(s1 >> 16),
                    q2k_mins(s0 >> 24),
                    q2k_mins(s1 >> 24),
                ],
            ],
        )
    }};
    (@mma $a:expr, $b0:expr, $b1:expr, $sc:ident, $par:expr, $isum:ident, $first:expr) => {{
        // SAFETY: every lane of the warp reaches both `mma.sync` (the branch
        // around them is on the warp's rows and the block's tile, both
        // uniform) with its fragments in the instruction's layout.
        let (d, m) = unsafe {
            (
                mma_m16n8k32_s32_s8([0; 4], $a, [$b0, $b1]),
                mma_m16n8k32_s32_s8([0; 4], $sc[$par], [$b0, $b1]),
            )
        };
        isum_add!($isum, 0, d[0], $first);
        isum_add!($isum, 1, d[1], $first);
        isum_add!($isum, 2, d[2], $first);
        isum_add!($isum, 3, d[3], $first);
        isum_add!($isum, 4, m[0], $first);
        isum_add!($isum, 5, m[1], $first);
        isum_add!($isum, 6, m[2], $first);
        isum_add!($isum, 7, m[3], $first);
    }};
    (@rows $r0:ident, $r1:ident, $hh:expr) => {
        [
            [
                half_bits_to_f32(($r0[4] & 0xffff) as u16),
                -half_bits_to_f32(($r0[4] >> 16) as u16),
            ],
            [
                half_bits_to_f32(($r1[4] & 0xffff) as u16),
                -half_bits_to_f32(($r1[4] >> 16) as u16),
            ],
        ]
    };
    (@epi $rw:ident, $s8st:ident, $n0:expr, $dcol:ident, $isum:ident, $fold:tt) => {{
        let _ = ($s8st, $n0);
        fold4!(
            $fold,
            $rw,
            [
                [$isum[0] as f32, $isum[4] as f32],
                [$isum[1] as f32, $isum[5] as f32],
                [$isum[2] as f32, $isum[6] as f32],
                [$isum[3] as f32, $isum[7] as f32],
            ],
            $dcol
        )
    }};
}

/// The integer sums an n-tile's step holds for the decode named: its four
/// `isum` words, and for Q2_K the four `imin` words after them, which the other
/// decodes with a min read off the staged `s8`.
macro_rules! step_sums {
    (q2k_dec) => {
        [0i32; 8]
    };
    ($dec:ident) => {
        [0i32; 4]
    };
}

/// Stage block `h`'s codes, s8 and d8 into stage `st` of the GEMM block's
/// shared tiles: per column the four runs of the q6 permutation at this
/// block's eight positions (two 16-byte copies each), the four s8 of its four
/// sub-blocks (one 16-byte copy) and its d8 (one 4-byte copy). Only the live
/// columns `n < ncols` are copied; a full tile (`full`, a literal) tests none.
/// The code chunks are at most two a thread, each thread's at `tid` and
/// `tid + GEMM_THREADS`.
macro_rules! gemm_stage {
    (
        $h:expr, $st:expr, $full:literal, $tid:ident, $ncols:ident, $n_sb:ident,
        $col_words:ident, $q6:ident, $s8:ident, $d8:ident, $bt:ident, $s8t:ident, $d8t:ident,
        $acol_sh:ident
    ) => {{
        let h: usize = $h;
        let st: usize = $st;
        let ncols: usize = if $full { GEMM_BN } else { $ncols };
        let sb = h / 2;
        let off = 128 * (sb / 2) + 16 * (sb & 1) + 8 * (h & 1);
        let mut k = 0usize;
        while k < GEMM_BN * 8 / GEMM_THREADS {
            ::cuda_device::thread::__unroll_config::<{ 0 }>();
            // tid < GEMM_THREADS, the launch's block width, so u < GEMM_BN · 8.
            let u = $tid + k * GEMM_THREADS;
            if $full || u < ncols * 8 {
                let n = u / 8;
                let i = (u / 2) & 3;
                let q = u & 1;
                // SAFETY: n < ncols <= GEMM_BN; the column index is an
                // activation column below act_cols, so the source's 16 bytes
                // (inside that column's 128*half_it words, 16-byte aligned:
                // every term is a multiple of four words) are inside q6; the
                // destination is inside stage `st` and 16-byte aligned.
                unsafe {
                    let c = *$acol_sh.add(n) as usize;
                    cp_async_cg_16(
                        $bt.add(st * B_STAGE_W + n * B_COL_W + 8 * i + 4 * q),
                        $q6.as_ptr().add(c * $col_words + off + 32 * i + 4 * q),
                    );
                }
            }
            k += 1;
        }
        if $tid < ncols {
            // SAFETY: tid < ncols <= GEMM_BN. The s8 source is groups
            // 4h..4h+3 of the column (16 bytes, aligned: 8*n_sb words per
            // column, 4h words in), the d8 source its block h.
            unsafe {
                let c = *$acol_sh.add($tid) as usize;
                cp_async_cg_16(
                    $s8t.add(st * S8_STAGE + 4 * $tid).cast::<u32>(),
                    $s8.as_ptr().add(c * 8 * $n_sb + 4 * h).cast::<u32>(),
                );
                cp_async_ca_4(
                    $d8t.add(st * GEMM_BN + $tid).cast::<u32>(),
                    $d8.as_ptr().add(c * 2 * $n_sb + h).cast::<u32>(),
                );
            }
        }
    }};
}

/// Weight words of the direct entries (every type but Q4_K, and Q5_K outside
/// its raster entry): each warp reads its two rows' raw words from global memory at the head of every step, before
/// the step's barrier. `@decl` is the rows' first units, `@head` the loads and
/// `@after` hands them on; there is nothing to stage.
macro_rules! wst_direct {
    (@decl [] $ws:ident, $hdr:ident; $w:ident, $e:ident, $rows_n:ident, $rt:ident,
     $row0:ident, $g:ident, $tid:ident, $wid:ident, $n_sb:ident, $rows32:ident, $n_sb32:ident,
     $sb_units:expr) => {
        let r0 = $e * $rows_n + $row0 + $g;
        let $ws = (r0 * $n_sb * $sb_units, (r0 + 8) * $n_sb * $sb_units);
        let $hdr = ();
    };
    (@stage [] $ws:ident; $w:ident, $sb:expr, $hh:expr, $st:expr, $tid:ident, $sb_units:expr) => {};
    (@head [] $dec:ident, $w:ident, $ws:ident, $active:ident, $sb:ident, $hh:ident, $t:ident,
     $sb_units:expr) => {
        if $active {
            (
                $dec!(@load $w, $ws.0 + $sb * $sb_units, $hh, $t),
                $dec!(@load $w, $ws.1 + $sb * $sb_units, $hh, $t),
            )
        } else {
            Default::default()
        }
    };
    (@after [] $ws:ident, $hdr:ident; $st:ident, $hh:ident, $t:ident, $raw:ident) => {{
        let () = $hdr;
        $raw
    }};
}

/// Weight words of the Q4_K entry, staged: step `h`'s slab — per row the
/// super-block's header at its first half, and the half's sixteen qs words —
/// is copied into stage `h & 1` of `wt` one step ahead, in the activations'
/// copy group (`@stage`), and after the barrier each active warp reads its two
/// rows from there (`@after`), the header at a super-block's first half,
/// carried in registers into its second. `@tile` declares `wt`'s two stages
/// and is its pointer.
///
/// A thread's chunks are the same at every step (the map at [`WT_ROW_W`]), so
/// `@decl` fixes their offsets into the stack at step 0 — bytes, in 32 bits,
/// so each is one register the step's 64-bit add extends with zero — and into
/// stage 0 once, and a step adds its own offset in the row. A row past the
/// slab's live rows copies the slab's last live row instead: every source
/// stays inside the stack, and those rows belong to warps that stage and wait
/// but read nothing.
macro_rules! wst_q4k {
    (@tile $wt:ident) => {{
        static mut WT: SharedArray<u32, { 2 * WT_STAGE_W }, 16> = SharedArray::UNINIT;
        SharedArray::as_raw_mut_ptr(&raw mut WT)
    }};
    (@decl [$wt:ident] $ws:ident, $hdr:ident; $w:ident, $e:ident, $rows_n:ident, $rt:ident,
     $row0:ident, $g:ident, $tid:ident, $wid:ident, $n_sb:ident, $rows32:ident, $n_sb32:ident,
     $sb_units:expr) => {
        // The host refuses a stack of 2^32 bytes or more, so no offset wraps.
        let $ws = {
            let slab = $rt as u32 * GEMM_BM as u32;
            let last = ($rows32 - slab).min(GEMM_BM as u32) - 1;
            let row_bytes = 4 * $n_sb32 * ($sb_units as u32);
            let wrow0 = $e as u32 * $rows32 + slab;
            let tid = $tid as u32;
            let (ra, c) = (tid / 4, tid % 4);
            let rb = ra + GEMM_BM as u32 / 2;
            let rh = tid.min(GEMM_BM as u32 - 1);
            (
                (wrow0 + ra.min(last)) * row_bytes + 16 + 16 * c,
                (wrow0 + rb.min(last)) * row_bytes + 16 + 16 * c,
                (wrow0 + rh.min(last)) * row_bytes,
                ra as usize * WT_ROW_W + 4 + 4 * c as usize,
                rh as usize * WT_ROW_W,
                (16 * $wid + $g) * WT_ROW_W,
            )
        };
        let mut $hdr = [[0u32; 4]; 2];
    };
    (@stage [$wt:ident] $ws:ident; $w:ident, $sb:expr, $hh:expr, $st:expr, $tid:ident,
     $sb_units:expr) => {{
        let hh: usize = $hh;
        // SAFETY: each source is 16 bytes at a chunk's offset in its row at
        // step 0, moved `sb · sb_units + 16 · hh` words on: inside that row's
        // super-block `sb` (the launch contract holds the rows), 16-byte
        // aligned — every term is a multiple of sixteen bytes over a stack
        // enqueue_gemm checked 16-byte aligned. Each destination is that
        // chunk's place in stage `st`, 16-byte aligned.
        unsafe {
            let src = $w.as_ptr().add($sb * $sb_units + 16 * hh);
            let dst = $wt.add($st * WT_STAGE_W);
            cp_async_cg_16(dst.add($ws.3), src.byte_add($ws.0 as usize));
            cp_async_cg_16(dst.add($ws.3 + GEMM_BM / 2 * WT_ROW_W), src.byte_add($ws.1 as usize));
            if hh == 0 && $tid < GEMM_BM {
                cp_async_cg_16(dst.add($ws.4), src.byte_add($ws.2 as usize));
            }
        }
    }};
    // Nothing is read at a step's head: the step's words arrived with its
    // copy group.
    (@head [$wt:ident] $dec:ident, $w:ident, $ws:ident, $active:ident, $sb:ident, $hh:ident,
     $t:ident, $sb_units:expr) => {{
        let _ = $sb;
    }};
    (@after [$wt:ident] $ws:ident, $hdr:ident; $st:ident, $hh:ident, $t:ident, $raw:ident) => {{
        let () = $raw;
        // SAFETY: rows 16·wid + g and 16·wid + g + 8 of the slab are this
        // active warp's, so both are rows of stage `st`.
        let (p0, p1) = unsafe {
            let p0 = $wt.add($st * WT_STAGE_W).add($ws.5);
            (p0, p0.add(8 * WT_ROW_W))
        };
        if $hh == 0 {
            // SAFETY: a row's first four words are its super-block's header,
            // staged at the super-block's first half, 16-byte aligned, and
            // published by the barrier after the stage's wait.
            unsafe {
                $hdr = [(*(p0 as *const U32x4)).0, (*(p1 as *const U32x4)).0];
            }
        }
        (q4k_dec!(@load $hdr[0], p0, $t), q4k_dec!(@load $hdr[1], p1, $t))
    }};
}

/// Weight words of the Q5_K entry of a dense product (`gemm_q5k_raster`), staged as [`wst_q4k`] stages a Q4_K slab: step `h`'s slab one step
/// ahead, in the activations' copy group. A super-block's first half brings its header and its qh words
/// too ([`WT5_ROW_W`]); the warps carry them in registers into the second, so that stage holds qs
/// words alone and a block's shared memory stays under the static limit.
macro_rules! wst_q5k {
    (@tile $wt:ident) => {{
        static mut WT: SharedArray<u32, WT5_W, 16> = SharedArray::UNINIT;
        SharedArray::as_raw_mut_ptr(&raw mut WT)
    }};
    // A half's row pitch, its stage's first word and its qs words' place in a row.
    (@half $hh:expr) => {
        if $hh == 0 {
            (WT5_ROW_W, 0usize, 12usize)
        } else {
            (WT_ROW_W, GEMM_BM * WT5_ROW_W, 4usize)
        }
    };
    (@decl [$wt:ident] $ws:ident, $hdr:ident; $w:ident, $e:ident, $rows_n:ident, $rt:ident,
     $row0:ident, $g:ident, $tid:ident, $wid:ident, $n_sb:ident, $rows32:ident, $n_sb32:ident,
     $sb_units:expr) => {
        // The host refuses a stack of 2^32 bytes or more, so no offset wraps.
        let $ws = {
            let slab = $rt as u32 * GEMM_BM as u32;
            let last = ($rows32 - slab).min(GEMM_BM as u32) - 1;
            let row_bytes = 4 * $n_sb32 * ($sb_units as u32);
            let wrow0 = $e as u32 * $rows32 + slab;
            let tid = $tid as u32;
            let (ra, c) = (tid / 4, tid % 4);
            let rb = ra + GEMM_BM as u32 / 2;
            let rh = tid.min(GEMM_BM as u32 - 1);
            (
                (wrow0 + ra.min(last)) * row_bytes + 48 + 16 * c,
                (wrow0 + rb.min(last)) * row_bytes + 48 + 16 * c,
                (wrow0 + rh.min(last)) * row_bytes,
                (wrow0 + (tid / 2).min(last)) * row_bytes + 16 + 16 * (tid % 2),
                16 * $wid + $g,
            )
        };
        let mut $hdr = [[0u32; 6]; 2];
    };
    (@stage [$wt:ident] $ws:ident; $w:ident, $sb:expr, $hh:expr, $st:expr, $tid:ident,
     $sb_units:expr) => {{
        let hh: usize = $hh;
        let (pitch, at, qs) = wst_q5k!(@half hh);
        // SAFETY: each source is 16 bytes at a chunk's offset in its row at step 0, moved
        // `sb · sb_units` words on, and the qs chunks `16 · hh` more: inside that row's super-block `sb` (the launch
        // contract holds the rows), 16-byte aligned — every term is a multiple of sixteen bytes over
        // a stack enqueue_gemm checked 16-byte aligned. Each destination is that chunk's place in the
        // half's stage, 16-byte aligned: rows below GEMM_BM of `pitch` words.
        unsafe {
            let sb = $w.as_ptr().add($sb * $sb_units);
            let (src, dst) = (sb.add(16 * hh), $wt.add(at));
            let q = $tid / 4 * pitch + qs + 4 * ($tid % 4);
            cp_async_cg_16(dst.add(q), src.byte_add($ws.0 as usize));
            cp_async_cg_16(dst.add(q + GEMM_BM / 2 * pitch), src.byte_add($ws.1 as usize));
            if hh == 0 {
                cp_async_cg_16(
                    dst.add($tid / 2 * pitch + 4 + 4 * ($tid % 2)),
                    sb.byte_add($ws.3 as usize),
                );
                if $tid < GEMM_BM {
                    cp_async_cg_16(dst.add($tid * pitch), sb.byte_add($ws.2 as usize));
                }
            }
        }
    }};
    // Nothing is read at a step's head: the step's words arrived with its
    // copy group.
    (@head [$wt:ident] $dec:ident, $w:ident, $ws:ident, $active:ident, $sb:ident, $hh:ident,
     $t:ident, $sb_units:expr) => {{
        let _ = $sb;
    }};
    (@after [$wt:ident] $ws:ident, $hdr:ident; $st:ident, $hh:ident, $t:ident, $raw:ident) => {{
        let () = $raw;
        let (pitch, at, qs) = wst_q5k!(@half $hh);
        // SAFETY: rows 16·wid + g and 16·wid + g + 8 of the slab are this
        // active warp's, so both are rows of the half's stage.
        let (p0, p1) = unsafe {
            let p0 = $wt.add(at + $ws.4 * pitch);
            (p0, p0.add(8 * pitch))
        };
        if $hh == 0 {
            let head = |p: *mut u32| {
                // SAFETY: a row's first four words are its super-block's header and the eight after them
                // its qh words, staged at the first half, the header 16-byte aligned, and
                // published by the barrier after the stage's wait.
                let (h, qh) = unsafe {
                    ((*(p as *const U32x4)).0, [*p.add(4 + $t), *p.add(8 + $t)])
                };
                [h[0], h[1], h[2], h[3], qh[0], qh[1]]
            };
            $hdr = [head(p0), head(p1)];
        }
        let row = |h: [u32; 6], p: *mut u32| {
            // SAFETY: words `qs + t` to `qs + 12 + t` are inside a staged row of this step's stage, which
            // the barrier after the stage's wait has published.
            let q = unsafe {
                let p = p.add(qs + $t);
                [*p, *p.add(4), *p.add(8), *p.add(12)]
            };
            [h[0], h[1], h[2], h[3], h[4], h[5], q[0], q[1], q[2], q[3]]
        };
        (row($hdr[0], p0), row($hdr[1], p1))
    }};
}

/// The walks an entry takes: `split` runs a full tile and a partial one
/// through their own [`gemm_walk`] (the choice is block-uniform), `plain`
/// through [`gemm_walk_plain`]. An `exact` walk (module doc, "Range") takes
/// one n-tile, so `split` runs it as a partial tile.
macro_rules! gemm_walks {
    (split, fast, $nt_live:ident, $n_sb:ident, $args:tt) => {
        if $nt_live == GEMM_NT {
            gemm_walk!(true, $n_sb, $args);
        } else {
            gemm_walk!(false, $n_sb, $args);
        }
    };
    (split, exact, $nt_live:ident, $n_sb:ident, $args:tt) => {
        gemm_walk!(false, $n_sb, $args)
    };
    (plain, $mode:ident, $nt_live:ident, $n_sb:ident, $args:tt) => {
        gemm_walk_plain!($n_sb, $args)
    };
}

/// The n-tiles a walk folds: `fast` every live one (all of a full tile),
/// with its cells at `acc[4·nt..]`; `exact` n-tile `nx` alone, at `acc[0..4]`.
/// `body` runs with `nt` and `j0` bound to the n-tile and its first cell.
macro_rules! gemm_nts {
    (fast, $nx:expr, $full:literal, $nt_live:ident, |$nt:ident, $j0:ident| $body:block) => {{
        let mut $nt = 0usize;
        while $nt < GEMM_NT {
            ::cuda_device::thread::__unroll_config::<{ 0 }>();
            if $full || $nt < $nt_live {
                let $j0 = 4 * $nt;
                $body
            }
            $nt += 1;
        }
    }};
    (exact, $nx:expr, $full:literal, $nt_live:ident, |$nt:ident, $j0:ident| $body:block) => {{
        let ($nt, $j0): (usize, usize) = ($nx, 0);
        $body
    }};
}

/// The step walk of [`gemm_block`]: super-block by super-block, each one's
/// two 128-value halves as two expansions of [`gemm_step`], so a half's stage,
/// its weight offsets and its decode's scale arm are constants. `full` (a
/// literal) is whether the tile is full.
macro_rules! gemm_walk {
    ($full:literal, $n_sb:ident, $args:tt) => {{
        let mut sb = 0usize;
        while sb < $n_sb {
            gemm_step!(0usize, $full, sb, $n_sb, $args);
            gemm_step!(1usize, $full, sb, $n_sb, $args);
            sb += 1;
        }
    }};
}

/// The step walk of Q5_K, Q3_K, Q2_K and the i-quants: one expansion of
/// [`gemm_step`], the half `hh` a runtime value and every n-tile tested
/// against the tile's length. The split walk doubles a loop's code.
macro_rules! gemm_walk_plain {
    ($n_sb:ident, $args:tt) => {{
        let mut h = 0usize;
        while h < 2 * $n_sb {
            let sb = h / 2;
            gemm_step!(h & 1, false, sb, $n_sb, $args);
            h += 1;
        }
    }};
}

/// One step of [`gemm_block`]: half `hh` of super-block `sb` (128-value block
/// `h = 2·sb + hh`). It loads a direct entry's weight words, stages step
/// `h + 1` into the other stage (this super-block's second half, or the next
/// super-block's first while there is one), waits for step `h`'s copies,
/// decodes both 64-value pairs, then per n-tile multiplies and folds — so
/// an n-tile's four `isum` words are all the sums a warp holds. A full tile
/// (`full`) runs every n-tile with no test against the tile's length.
macro_rules! gemm_step {
    ($hh:expr, $full:literal, $sb:ident, $n_sb:ident, (
        $dec:ident, $wst:ident($($wsa:ident),*), $sb_units:expr, $w:ident, $ws:ident, $hdr:ident,
        $q6:ident, $s8:ident, $d8:ident, $bt:ident, $s8t:ident, $d8t:ident, $acol_sh:ident,
        $tid:ident, $ncols:ident, $col_words:ident,
        $active:ident, $t:ident, $g:ident, $nt_live:ident, $acc:ident, $mode:ident, $nx:expr,
        $off:ident
    )) => {{
        let hh: usize = $hh;
        let st = hh;
        let raw = $wst!(@head [$($wsa),*] $dec, $w, $ws, $active, $sb, hh, $t, $sb_units);
        let (nsb, nhh) = ($sb + hh, 1 - hh);
        if hh == 0 || nsb < $n_sb {
            gemm_stage!(2 * nsb + nhh, nhh, $full, $tid, $ncols, $n_sb, $col_words,
                $q6, $s8, $d8, $bt, $s8t, $d8t, $acol_sh);
            $wst!(@stage [$($wsa),*] $ws; $w, nsb, nhh, nhh, $tid, $sb_units);
        }
        // SAFETY: one group per step (possibly empty), so waiting for all
        // but the newest leaves step h's copies complete; the barrier then
        // publishes every thread's copies of it.
        unsafe {
            cp_async_commit_group();
            cp_async_wait_group(1);
        }
        thread::sync_threads();

        if $active {
            let (raw0, raw1) = $wst!(@after [$($wsa),*] $ws, $hdr; st, hh, $t, raw);
            // SAFETY: stage `st` is inside each shared array.
            let (bst, s8st, d8st) = unsafe {
                (
                    $bt.add(st * B_STAGE_W),
                    $s8t.add(st * S8_STAGE),
                    $d8t.add(st * GEMM_BN),
                )
            };
            let (even0, odd0, sc0) = $dec!(@frag raw0, raw1, 0usize, hh);
            let (even1, odd1, sc1) = $dec!(@frag raw0, raw1, 1usize, hh);
            let rw = $dec!(@rows raw0, raw1, hh);
            let mut isum = step_sums!($dec);
            gemm_nts!($mode, $nx, $full, $nt_live, |nt, j0| {
                // SAFETY: column 8*nt + g < ncols and words 8t .. 8t + 7
                // < 32 of its block: inside this stage, 16-byte aligned,
                // published above.
                let (bw0, bw1) = unsafe {
                    let p = bst.add((8 * nt + $g) * B_COL_W + 8 * $t);
                    ((*(p as *const U32x4)).0, (*(p.add(4) as *const U32x4)).0)
                };
                $dec!(@mma even0, bw0[0], bw0[1], sc0, 0, isum, true);
                $dec!(@mma odd0, bw0[2], bw0[3], sc0, 1, isum, false);
                $dec!(@mma even1, bw1[0], bw1[1], sc1, 0, isum, false);
                $dec!(@mma odd1, bw1[2], bw1[3], sc1, 1, isum, false);
                let n0 = 8 * nt + 2 * $t;
                // SAFETY: n0 is even and n0 + 1 < GEMM_BN: one 8-byte
                // read inside this stage's d8.
                let dcol = unsafe { *(d8st.add(n0) as *const F32x2) }.0;
                $dec!(@epi rw, s8st, n0, dcol, isum, ($mode, $acc, j0, $off));
            });
        }
        // Every warp is done with stage `st` before step h + 1 stages step
        // h + 2 into it.
        thread::sync_threads();
    }};
}

/// The GEMM block: one tile's columns against one 128-row slab of that
/// tile's expert. A macro, not a function, for the reason
/// `mma_segment_walk` is one: the four entries share the walk and differ
/// only in the decode `dec` names, and a function boundary would move the
/// accumulators out of registers.
///
/// `sb_units` is one super-block in the unit the weight words are addressed
/// in: words for Q4_K and Q5_K ([`Q4K_SB_WORDS`], [`Q5K_SB_WORDS`]), bytes
/// for Q6_K and Q3_K ([`Q6K_SB_BYTES`], [`Q3K_SB_BYTES`]). `wst` names how the
/// weight words reach the warps ([`wst_direct`], or the staged [`wst_q4k`] and [`wst_q5k`])
/// with the names of its own shared tiles, `walk` the step walk
/// ([`gemm_walks`]). `params` is the entry's parameter list in its order —
/// the four entries share one signature, and each is this expansion alone.
/// The expansion's `unsafe` blocks rest on the entry's launch contract and on
/// the route table the host guarantees was built for this stack and slot
/// count.
///
/// `order: raster` is the entry of a handle that takes large stacks in groups of tiles
/// ([`GemmKernels::load_in_groups`]): the blocks of a matrix larger than the L2 then go group by group, slab by
/// slab ([`raster32`]).
///
/// The expansion declares the block's shared tiles — the staged activation
/// codes, `s8` and `d8` in two stages, the tile's slots and their activation
/// columns, and the weight path's own (`@tile`) — then the walk.
///
/// The blocks of tile index 0 — there is one per slab whatever the table
/// holds — first write NaN over their slab's rows of every slot the route
/// refused (`n_tiles[1]` of them, the last entries of `cols`).
macro_rules! gemm_block {
    (
        dec: $dec:ident,
        wst: $wst:ident($($wsa:ident),*),
        walk: $walk:ident,
        sb_units: $sb_units:expr,
        $(order: $order:ident,)?
        params: (
            $w:ident, $q6:ident, $s8:ident, $d8:ident, $cols:ident, $tiles:ident, $n_tiles:ident,
            $n_experts:ident, $rows:ident, $n_sb:ident, $half_it:ident, $act_cols:ident,
            $n_slots:ident, $max_tiles:ident, $slot_div:ident, $row_tiles:ident, $y:tt $(,)?
        ) $(,)?
    ) => {{
        static mut BT: SharedArray<u32, { 2 * B_STAGE_W }, 16> = SharedArray::UNINIT;
        static mut S8T: SharedArray<i32, { 2 * S8_STAGE }, 16> = SharedArray::UNINIT;
        static mut D8T: SharedArray<f32, { 2 * GEMM_BN }, 16> = SharedArray::UNINIT;
        static mut SLOT: SharedArray<u32, GEMM_BN> = SharedArray::UNINIT;
        static mut ACOL: SharedArray<u32, GEMM_BN> = SharedArray::UNINIT;
        static mut VOTES: SharedArray<u32, VOTE_WORDS> = SharedArray::UNINIT;
        // SAFETY: each `static mut` is this block's own shared allocation,
        // reached raw; the block walk bounds every index and orders every
        // cross-thread read behind a barrier.
        let (bt, s8t, d8t, slot_sh, acol_sh, votes, $($wsa,)*) = unsafe {
            (
                SharedArray::as_raw_mut_ptr(&raw mut BT),
                SharedArray::as_raw_mut_ptr(&raw mut S8T),
                SharedArray::as_raw_mut_ptr(&raw mut D8T),
                SharedArray::as_raw_mut_ptr(&raw mut SLOT),
                SharedArray::as_raw_mut_ptr(&raw mut ACOL),
                SharedArray::as_raw_mut_ptr(&raw mut VOTES),
                $($wst!(@tile $wsa),)*
            )
        };
        // Read by the launch contract only.
        let _ = ($n_experts, $act_cols, $max_tiles);

        let b = thread::blockIdx_x() as usize;
        let rt_n = $row_tiles as usize;
        let (tile, rt) = gemm_block!(@place [$($order)?], b, rt_n, $n_tiles, $rows, $n_sb);
        if tile == 0 {
            // SAFETY: n_tiles.len() >= 2 by the launch contract.
            let refused = unsafe { *$n_tiles.get_unchecked(1) } as usize;
            // Block-uniform: every thread read the same word.
            if refused > 0 {
                let rows_n = $rows as usize;
                let first = $n_slots as usize - refused;
                let r0 = rt * GEMM_BM;
                let mut u = thread::threadIdx_x() as usize;
                while u < refused * GEMM_BM {
                    let r = r0 + u % GEMM_BM;
                    if r < rows_n {
                        // SAFETY: the route wrote `refused` slots below
                        // n_slots at cols[first..n_slots], inside cols.
                        let slot = unsafe { *$cols.get_unchecked(first + u / GEMM_BM) } as usize;
                        gemm_block!(@refused $y, slot, r, rows_n);
                    }
                    u += GEMM_THREADS;
                }
            }
        }
        // SAFETY: n_tiles.len() >= 2 by the launch contract.
        if tile >= unsafe { *$n_tiles.get_unchecked(0) } as usize {
            return; // block-uniform: the grid's bound is the table's worst case
        }
        // SAFETY: tile < n_tiles <= max_tiles, and tiles.len() >= 2*max_tiles.
        let (e, packed) = unsafe {
            (
                *$tiles.get_unchecked(2 * tile) as usize,
                *$tiles.get_unchecked(2 * tile + 1),
            )
        };
        let (start, len) = tile_parts(packed);
        let (start, len) = (start as usize, len as usize);
        let tid = thread::threadIdx_x() as usize;
        let lane = warp::lane_id() as usize;
        let wid = tid / 32;
        let g = lane / 4;
        let t = lane & 3;

        // The tile's slots and their activation columns; a column past the
        // tile's length repeats column 0, so the last n-tile's padding
        // stages real codes and its results are simply not stored.
        if tid < GEMM_BN {
            let n = if tid < len { tid } else { 0 };
            // SAFETY: start + n < start + len <= n_slots <= cols.len() (the
            // route wrote every tile inside the slot list).
            let slot = unsafe { *$cols.get_unchecked(start + n) };
            // SAFETY: tid < GEMM_BN bounds both shared slots.
            unsafe {
                *slot_sh.add(tid) = slot;
                *acol_sh.add(tid) = slot / $slot_div;
            }
        }
        thread::sync_threads();

        let nt_live = len.div_ceil(8);
        let ncols = 8 * nt_live;
        let rows_n = $rows as usize;
        let row0 = rt * GEMM_BM + 16 * wid;
        // Warp-uniform: a warp past the expert's rows stages and waits with
        // the block but loads, multiplies and stores nothing.
        let active = row0 < rows_n;
        let n_sb = $n_sb as usize;
        let col_words = 128 * $half_it as usize;
        $wst!(@decl [$($wsa),*] ws, hdr; $w, e, rows_n, rt, row0, g, tid, wid, n_sb, $rows, $n_sb,
            $sb_units);

        range_walks!(
            gemm_block!($walk, $dec, $wst($($wsa),*), $sb_units, ($w, ws, hdr, $q6, $s8, $d8, bt,
                s8t, d8t, acol_sh, tid, ncols, n_sb, col_words, active, t, g, nt_live)),
            gemm_block!(($y, nt_live, active, t, row0, g, len, slot_sh, rows_n, bt, rt)),
            [0.0f32; 4],
            active,
            nt_live,
            votes
        );
        gemm_block!(@then $y, (len, slot_sh, rt, wid));
    }};
    // Block `b`'s tile and slab: tile by tile, or, for an entry whose stack may be one matrix larger than
    // the L2, in groups of tiles ([`raster_group`], by the size of a Q4_K stack: a wider type's is more).
    (@place [], $b:ident, $rt_n:ident, $n_tiles:ident, $rows:ident, $n_sb:ident) => {{
        let tile = $b / $rt_n;
        (tile, $b - tile * $rt_n)
    }};
    (@place [raster], $b:ident, $rt_n:ident, $n_tiles:ident, $rows:ident, $n_sb:ident) => {{
        let n_sb = $n_sb as usize;
        match raster_group($rows as usize * n_sb * Q4K_SB_BYTES, 256 * n_sb) {
            1 => gemm_block!(@place [], $b, $rt_n, $n_tiles, $rows, $n_sb),
            group => {
                // SAFETY: n_tiles.len() >= 2 by the launch contract.
                let live = unsafe { *$n_tiles.get_unchecked(0) } as usize;
                // Block-uniform: a block past the live tiles' (tile 0's when the table holds none)
                // returns at once.
                let Some(p) = raster32($b, $rt_n, live.max(1), group) else {
                    return;
                };
                p
            }
        }
    }};
    // What a sink does once the walks are done: a gate and up's rounding (`gate_up.rs`), nothing for
    // any other.
    (@then [gate_up($held:ident, $rule:tt, $out:tt)], $cx:tt) => {
        gate_up!(@round $held, $out, $cx)
    };
    (@then $y:tt, $cx:tt) => {};
    (
        @store $mode:ident, $nx:expr, $acc:ident, (
            [gate_up($held:ident, $rule:tt, $out:tt)], $nt_live:ident, $active:ident, $t:ident,
            $row0:ident, $g:ident, $len:ident, $slot_sh:ident, $rows_n:ident, $bt:ident, $rt:ident
        )
    ) => {
        gate_up!(@store $mode, $nx, $acc, $held, $rule, ($nt_live, $t, $row0, $g, $len, $rt))
    };
    (@refused [gate_up($held:ident, $rule:tt, $out:tt)], $slot:expr, $r:expr, $rows_n:expr) => {{
        let _ = $rows_n;
        gate_up!(@refused $out, $slot, $r);
    }};
    (
        @walk $mode:ident, $nx:expr, $acc:ident, $off:ident, $walk:ident, $dec:ident,
        $wst:ident($($wsa:ident),*), $sb_units:expr, (
            $w:ident, $ws:ident, $hdr:ident, $q6:ident, $s8:ident, $d8:ident, $bt:ident,
            $s8t:ident, $d8t:ident, $acol_sh:ident, $tid:ident, $ncols:ident, $n_sb:ident,
            $col_words:ident, $active:ident, $t:ident, $g:ident, $nt_live:ident
        )
    ) => {{
        gemm_stage!(0usize, 0usize, false, $tid, $ncols, $n_sb, $col_words,
            $q6, $s8, $d8, $bt, $s8t, $d8t, $acol_sh);
        $wst!(@stage [$($wsa),*] $ws; $w, 0usize, 0usize, 0usize, $tid, $sb_units);
        // SAFETY: commits this thread's copies above as one group.
        unsafe { cp_async_commit_group() };
        gemm_walks!($walk, $mode, $nt_live, $n_sb, ($dec, $wst($($wsa),*), $sb_units, $w, $ws,
            $hdr, $q6, $s8, $d8, $bt, $s8t, $d8t, $acol_sh, $tid, $ncols, $col_words,
            $active, $t, $g, $nt_live, $acc, $mode, $nx, $off));
    }};
    (
        @store $mode:ident, $nx:expr, $acc:ident, (
            [swiglu($($sw:tt)+)], $nt_live:ident, $active:ident, $t:ident, $row0:ident,
            $g:ident, $len:ident, $slot_sh:ident, $rows_n:ident, $bt:ident, $rt:ident
        )
    ) => {{
        swiglu32!(@store $mode, $nx, $acc, |v| v, [$($sw)+],
            ($t, $active, $nt_live, $len, $row0, $g, $rows_n, $slot_sh, $bt, $rt));
    }};
    (
        @store $mode:ident, $nx:expr, $acc:ident, (
            $y:ident, $nt_live:ident, $active:ident, $t:ident, $row0:ident, $g:ident,
            $len:ident, $slot_sh:ident, $rows_n:ident, $bt:ident, $rt:ident
        )
    ) => {{
        let _ = ($bt, $rt);
        if $active {
            gemm_nts!($mode, $nx, false, $nt_live, |nt, j0| {
                let mut i = 0usize;
                while i < 4 {
                    ::cuda_device::thread::__unroll_config::<{ 0 }>();
                    let n = 8 * nt + 2 * $t + (i & 1);
                    if n < $len {
                        let r = $row0 + $g + 8 * (i / 2);
                        // SAFETY: n < GEMM_BN bounds the shared read; the
                        // slot is below n_slots and r below rows, so the
                        // store is inside y (launch contract), and one
                        // lane of one block writes each (slot, row).
                        unsafe {
                            let slot = *$slot_sh.add(n) as usize;
                            *$y.get_unchecked_mut(slot * $rows_n + r) =
                                $crate::gemm::f32tile::ProductCell::of($acc[j0 + i]);
                        }
                    }
                    i += 1;
                }
            });
        }
    }};
    (@refused [swiglu($($sw:tt)+)], $slot:expr, $r:expr, $rows_n:expr) => {{
        let _ = $rows_n;
        swiglu32!(@refused [$($sw)+], $slot, $r);
    }};
    (@refused $y:ident, $slot:expr, $r:expr, $rows_n:expr) => {{
        // SAFETY: slot < n_slots and r < rows put the output below
        // n_slots · rows <= y.len() (launch contract). No tile lists a
        // refused slot, so no other block writes it, and each (slot, row) is
        // one thread's.
        unsafe {
            *$y.get_unchecked_mut($slot * $rows_n + $r) =
                $crate::gemm::f32tile::ProductCell::of(f32::NAN)
        };
    }};
}

/// A block's walks (module doc, "Range"): `walk`'s `@walk` arm in F32 into
/// the tile's accumulators, then, when [`exact_vote`] says so, exactly into
/// `exact` (one n-tile's accumulators) for each live n-tile in turn, each
/// stored by `store`'s `@store` arm. Each arm takes the walk's mode, its
/// n-tile, its accumulators and the mark [`fold4`] sets, then the tokens
/// given here.
macro_rules! range_walks {
    (
        $walk:ident!($($wa:tt)*), $store:ident!($($sa:tt)*), $exact:expr, $active:ident,
        $nt_live:ident, $votes:ident
    ) => {{
        let mut acc = [0.0f32; 4 * GEMM_NT];
        let mut off = false;
        $walk!(@walk fast, 0usize, acc, off, $($wa)*);
        if exact_vote!($active, acc, off, $votes) {
            let mut ntx = 0usize;
            while ntx < $nt_live {
                // Every warp is done with the walk before, whose last steps
                // read the stages this walk's first steps fill.
                thread::sync_threads();
                let mut one = $exact;
                $walk!(@walk exact, ntx, one, off, $($wa)*);
                $store!(@store exact, ntx, one, $($sa)*);
                ntx += 1;
            }
        } else {
            $store!(@store fast, 0usize, acc, $($sa)*);
        }
    }};
}

/// Shared words of a block's [`exact_vote`]: one a warp.
pub(super) const VOTE_WORDS: usize = GEMM_THREADS / 32;

/// Whether the block walks again exactly (module doc, "Range"): each warp
/// writes whether any active lane's F32 walk marked a scale or ended a cell
/// non-finite into its own word of `votes`, and after the barrier every
/// thread reads all of them, so the answer is block-uniform. The barrier also
/// tells that every warp is done with both stages.
macro_rules! exact_vote {
    ($active:ident, $acc:ident, $off:ident, $votes:ident) => {{
        let mut off = $off;
        if $active {
            let mut j = 0usize;
            while j < $acc.len() {
                ::cuda_device::thread::__unroll_config::<{ 0 }>();
                off |= !$acc[j].is_finite();
                j += 1;
            }
        }
        let any = warp::any(off);
        if warp::lane_id() == 0 {
            // SAFETY: each warp writes its own word, read only after the
            // barrier below.
            unsafe { *$votes.add(thread::threadIdx_x() as usize / 32) = u32::from(any) };
        }
        thread::sync_threads();
        let mut exact = false;
        let mut i = 0usize;
        while i < VOTE_WORDS {
            // SAFETY: the barrier above published every warp's word.
            exact |= unsafe { *$votes.add(i) } != 0;
            i += 1;
        }
        exact
    }};
}

/// The u32 at even byte `byte` of the word stream `w`, assembled from the two
/// aligned words that cover it.
///
/// # Safety
///
/// Words `byte / 4` and `byte / 4 + 1` are inside `w`.
#[allow(
    clippy::manual_div_ceil,
    reason = "the kernel keeps the add-and-shift form; div_ceil's remainder test would move its PTX"
)]
#[inline(always)]
pub(super) unsafe fn win(w: &[u32], byte: usize) -> u32 {
    let a = byte / 4;
    // SAFETY: word `a` is inside `w` by this fn's contract; the second word,
    // the one holding the window's last byte, only when the window is
    // unaligned — an aligned window at the stream's end must not read the
    // word past it.
    unsafe {
        let (lo, hi) = (*w.get_unchecked(a), *w.get_unchecked((byte + 3) / 4));
        (((u64::from(hi) << 32u64) | u64::from(lo)) >> (8 * (byte & 3))) as u32
    }
}

/// Byte `b` of `w`, sign-extended.
#[inline(always)]
pub(super) fn sbyte(w: u32, b: u32) -> i32 {
    i32::from((w >> (8 * b)) as u8 as i8)
}

/// Byte `b` of `w`, zero-extended.
#[inline(always)]
pub(super) fn ubyte(w: u32, b: u32) -> i32 {
    ((w >> (8 * b)) & 0xff) as i32
}

/// Four Q5_K codes: the nibbles at `nib` of the qs word with bit `j` of
/// each qh byte as the fifth bit.
#[inline(always)]
pub(super) fn q5k_code(qs: u32, qh: u32, nib: u32, j: u32) -> u32 {
    ((qs >> nib) & 0x0f0f_0f0f) | (((qh >> j) & 0x0101_0101) << 4)
}

/// Four Q3_K values `q − 4·(1 − hbit)` as signed bytes: field `j` of the qs
/// word, high bit `hb` of each hmask byte; the `| 0x80`/`^ 0x80` bias makes
/// the per-byte subtract borrow-free.
#[inline(always)]
pub(super) fn q3k_code(qs: u32, hm: u32, j: u32, hb: u32) -> u32 {
    ((((qs >> (2 * j)) & 0x0303_0303) | 0x8080_8080).wrapping_sub(((!hm >> hb) & 0x0101_0101) << 2))
        ^ 0x8080_8080
}

/// One IQ2_XXS sub-block's lane-`t` decode: its two A-fragment words — the
/// `iq2xxs_grid` entries its group-index bytes `t/2` and `2 + t/2` name, the
/// nibble `t & 1` half of each (values `4t..4t+3` and `16+4t..16+4t+3`),
/// signed by sign groups `t/2` and `2 + t/2` at nibble `t&1` (`iq.rs`'s
/// computed `ksigns` rule) — and the sub-block's integer scale `2·(aux >> 28)
/// + 1` as the third word. `idx` holds the sub-block's four group indices,
/// `aux` its aux word.
#[inline(always)]
pub(super) fn iq2xxs_lane(idx: u32, aux: u32, t: u32) -> (u32, u32, u32) {
    let sgn = |g: u32| sign_mask4(signs_of((aux >> (7 * g)) & 127) >> (4 * (t & 1)));
    (
        signed4(iq2xxs_grid_half(idx >> (8 * (t / 2)), t & 1), sgn(t / 2)),
        signed4(
            iq2xxs_grid_half(idx >> (8 * (2 + t / 2)), t & 1),
            sgn(2 + t / 2),
        ),
        ((aux >> 28) << 1) | 1,
    )
}

/// One IQ3_XXS sub-block's lane-`t` decode: its two A-fragment words — the
/// `GRID3` entries its index bytes `t` and `4 + t` name, values `4t..4t+3`
/// and `16+4t..16+4t+3`, signed by sign groups `t/2` and `2 + t/2` at nibble
/// `t&1` (`iq.rs`'s computed `ksigns` rule) — and the sub-block's integer
/// scale `2·(aux >> 28) + 1` as the third word. `q_lo`/`q_hi` hold index
/// byte `t` of the sub-block in their byte 0.
#[inline(always)]
pub(super) fn iq3xxs_lane(q_lo: u32, q_hi: u32, aux: u32, t: u32) -> (u32, u32, u32) {
    let sgn = |g: u32| sign_mask4(signs_of((aux >> (7 * g)) & 127) >> (4 * (t & 1)));
    // SAFETY: both grid indices are bytes, inside GRID3's 256 entries.
    unsafe {
        (
            signed4(*GRID3.get_unchecked((q_lo & 255) as usize), sgn(t / 2)),
            signed4(*GRID3.get_unchecked((q_hi & 255) as usize), sgn(2 + t / 2)),
            ((aux >> 28) << 1) | 1,
        )
    }
}

/// One IQ3_S sub-block's lane-`t` decode: its two A-fragment words — the
/// `GRID3S` entries its 9-bit indices `t` and `4 + t` name (index byte `t` of
/// `q_lo` and of `q_hi`, each with bit `t` and `4 + t` of the sub-block's `qh`
/// byte as bit 8), values `4t..4t+3` and `16+4t..16+4t+3`, negated where the
/// sub-block's raw sign bytes `sg` say (sign byte `t/2` and `2 + t/2` at nibble
/// `t&1`) — and the sub-block's integer scale `2·(sc & 15) + 1` as the third
/// word. `q_lo`/`q_hi` hold the index byte in their byte 0, `qh` the sub-block's
/// `qh` byte in its byte 0 and `sc` its scale nibble in its low four bits.
/// `iq.rs`'s `iq3s_group` takes the eight values of two neighbouring indices;
/// a fragment lane holds one index of each half, so it reads the grid table and
/// the sign primitives directly.
#[inline(always)]
pub(super) fn iq3s_lane(
    q_lo: u32,
    q_hi: u32,
    qh: u32,
    sg: u32,
    sc: u32,
    t: u32,
) -> (u32, u32, u32) {
    let idx = |q: u32, bit: u32| (q & 255) | (((qh >> bit) & 1) << 8);
    // SAFETY: both grid indices are below 512, GRID3S's length.
    unsafe {
        (
            signed4(
                *GRID3S.get_unchecked(idx(q_lo, t) as usize),
                sign_mask4(sg >> (4 * t)),
            ),
            signed4(
                *GRID3S.get_unchecked(idx(q_hi, 4 + t) as usize),
                sign_mask4(sg >> (4 * t + 16)),
            ),
            ((sc & 15) << 1) | 1,
        )
    }
}

/// One IQ2_XS sub-block's lane-`t` decode: its two A-fragment words — the
/// `GRID2` entries of codes `t/2` and `2 + t/2` (halfword `t/2` of `c_lo`, the
/// sub-block's codes 0 and 1, and of `c_hi`, its codes 2 and 3; values
/// `4t..4t+3` and `16+4t..16+4t+3`), signed by the codes' 7-bit sign indices
/// at nibble `t&1` (`iq.rs`'s computed `ksigns` rule) — and the sub-block's
/// two integer scales `2·(s & 15) + 1` (values 0..15) and `2·(s >> 4) + 1`
/// (16..31), packed in bytes 0 and 1 of the third word. `s` holds the
/// sub-block's scale byte in its low eight bits.
#[inline(always)]
pub(super) fn iq2xs_lane(c_lo: u32, c_hi: u32, s: u32, t: u32) -> (u32, u32, u32) {
    let code = |w: u32| (w >> (16 * (t / 2))) & 0xffff;
    let sgn = |c: u32| sign_mask4(signs_of(c >> 9) >> (4 * (t & 1)));
    let (c0, c1) = (code(c_lo), code(c_hi));
    (
        signed4(iq2xs_grid_half(c0, t & 1), sgn(c0)),
        signed4(iq2xs_grid_half(c1, t & 1), sgn(c1)),
        (2 * (s & 15) + 1) | ((2 * ((s >> 4) & 15) + 1) << 8),
    )
}

/// One IQ2_S sub-block's lane-`t` decode, [`iq2xs_lane`]'s over the
/// `GRID2S` entries its ten-bit indices name (index byte `t/2` and `2 + t/2`
/// of `qs`, each with bits `2g ..` of the sub-block's `qh` byte as bits 8 and
/// 9), negated where the sub-block's raw sign bytes `sg` say (sign byte `g` at
/// nibble `t&1`, as IQ3_S's). `qs` and `sg` hold the sub-block's four index
/// and four sign bytes, `qh` its `qh` byte in byte 0, `s` its scale byte in
/// its low eight bits.
#[inline(always)]
pub(super) fn iq2s_lane(qs: u32, sg: u32, qh: u32, s: u32, t: u32) -> (u32, u32, u32) {
    let idx = |g: u32| ((qs >> (8 * g)) & 255) | ((qh << (8 - 2 * g)) & 0x300);
    let sgn = |g: u32| sign_mask4(sg >> (8 * g + 4 * (t & 1)));
    let (g0, g1) = (t / 2, 2 + t / 2);
    (
        signed4(iq2s_grid_half(idx(g0), t & 1), sgn(g0)),
        signed4(iq2s_grid_half(idx(g1), t & 1), sgn(g1)),
        (2 * (s & 15) + 1) | ((2 * ((s >> 4) & 15) + 1) << 8),
    )
}

/// The low two bits of each byte of `codes` times the scale in the low nibble of
/// `s`, byte by byte: 3 · 15 = 45 carries out of no byte.
#[inline(always)]
pub(super) fn q2k_scaled(codes: u32, s: u32) -> u32 {
    (codes & 0x0303_0303) * (s & 15)
}

/// The min in the high nibble of the low byte of `s`, in every byte of a word.
#[inline(always)]
pub(super) fn q2k_mins(s: u32) -> u32 {
    ((s >> 4) & 15) * 0x0101_0101
}

/// One IQ1_S sub-block's lane-`t` decode: its two A-fragment words — the int8
/// weights `8g ± 1` of the `IQ1S_GRID` entries its eleven-bit indices name
/// (index byte `t/2` and `2 + t/2` of `qs`, each with bits `3g ..` of the
/// halfword `h` as bits 8..10; values `4t..4t+3` and `16+4t..16+4t+3`), the
/// delta sign being `h` bit 15 — and the sub-block's integer scale `2·((h >>
/// 12) & 7) + 1` as the third word. `h` holds the sub-block's `qh` halfword in
/// its low sixteen bits; bits above are not read.
#[inline(always)]
pub(super) fn iq1s_lane(qs: u32, h: u32, t: u32) -> (u32, u32, u32) {
    let neg = h & 0x8000 != 0;
    let idx = |g: u32| ((qs >> (8 * g)) & 255) | (((h >> (3 * g)) & 7) << 8);
    (
        iq1_group_half(idx(t / 2), neg, t & 1),
        iq1_group_half(idx(2 + t / 2), neg, t & 1),
        2 * ((h >> 12) & 7) + 1,
    )
}

/// One IQ1_M sub-block's lane-`t` decode, [`iq1s_lane`]'s with a delta sign
/// per group: group `g`'s nibble of `hq` (the sub-block's sixteen `qh` bits)
/// is its three high index bits and, in bit 3, its delta sign. The third word
/// packs the two integer scales (values 0..15 and 16..31) in bytes 0 and 1:
/// `2·s + 1` of the 3-bit fields at bits 0 and 3 of `three`, which holds the
/// sub-block's two scales in its low six bits.
#[inline(always)]
pub(super) fn iq1m_lane(qs: u32, hq: u32, three: u32, t: u32) -> (u32, u32, u32) {
    let group = |g: u32| {
        let nib = (hq >> (4 * g)) & 15;
        iq1_group_half(
            ((qs >> (8 * g)) & 255) | ((nib & 7) << 8),
            nib & 8 != 0,
            t & 1,
        )
    };
    (
        group(t / 2),
        group(2 + t / 2),
        (2 * (three & 7) + 1) | ((2 * ((three >> 3) & 7) + 1) << 8),
    )
}

/// One Q1_0 sub-block's lane-`t` decode from its 32 code bits: its two
/// A-fragment words, the weights `±1` of values `4t..4t+3` and `16+4t..16+4t+3`.
#[inline(always)]
pub(super) fn q1_0_lane(bits: u32, t: u32) -> (u32, u32) {
    (
        unit_signs4(bits >> (4 * t)),
        unit_signs4(bits >> (16 + 4 * t)),
    )
}

/// Sub-block `c`'s signed IQ4_XS scale `ls − 32`: the 6-bit `ls` is nibble
/// `c & 1` of `scales_l[c/2]` with bits `2c .. 2c + 2` of `scales_h` (the
/// high word of `m0`) as its high pair.
#[inline(always)]
pub(super) fn iq4xs_scale(m0: u32, m1: u32, c: u32) -> i32 {
    (((m1 >> (8 * (c >> 1) + 4 * (c & 1))) & 15) | (((m0 >> (16 + 2 * c)) & 3) << 4)) as i32 - 32
}

/// The four +32 scale bytes of Q3_K sub-blocks `8·hh + 4·pp .. + 3` — the
/// chunk pair `pp` of half `hh` — from the three scale words, ggml's aux
/// shuffle ([`crate::cores::q3k_aux_scales`]) with the word picked by select.
#[inline(always)]
pub(super) fn q3k_scale_word(a0: u32, a1: u32, a2: u32, hh: usize, pp: usize) -> u32 {
    let t = crate::cores::q3k_aux_scales(a0, a1, a2);
    match (hh, pp) {
        (0, 0) => t[2],
        (0, _) => t[3],
        (_, 0) => t[0],
        _ => t[1],
    }
}

/// [`GemmKernels::enqueue_gemm`]'s arguments: `w` is a `ty` stack of
/// `route.n_experts() · rows_per_expert` rows in the card's K-quant format
/// (the file's byte stream as u32 words, zero-padded at its end to a whole
/// number of words per row), K = `act.k()`; `route` is the table its last
/// fill left; `input` picks each slot's activation column; `y` holds
/// `n_slots · rows_per_expert` f32, slot-major.
pub struct GemmArgs<'a, Y = f32> {
    pub ty: GemmWeight,
    pub w: &'a DeviceTensor<u32>,
    pub rows_per_expert: usize,
    pub act: &'a GemmAct,
    pub route: &'a GemmRoute,
    pub input: GemmInput,
    pub y: &'a mut DeviceBuffer<Y>,
}

/// [`GemmArgs`] without the output: a stack, its columns and its table.
pub(super) struct GemmStack<'a> {
    pub(super) ty: GemmWeight,
    pub(super) w: &'a DeviceTensor<u32>,
    pub(super) rows_per_expert: usize,
    pub(super) act: &'a GemmAct,
    pub(super) route: &'a GemmRoute,
    pub(super) input: GemmInput,
}

/// A GEMM launch's checked shape, as the entries take it.
pub(super) struct GemmLaunch {
    pub(super) grid: u32,
    pub(super) n_experts: u32,
    pub(super) rows: u32,
    pub(super) n_sb: u32,
    pub(super) half_it: u32,
    pub(super) act_cols: u32,
    pub(super) n_slots: u32,
    pub(super) max_tiles: u32,
    pub(super) slot_div: u32,
    pub(super) row_tiles: u32,
}

impl GemmLaunch {
    /// Err unless `a` is a launchable GEMM ([`GemmArgs`]), in this order: a
    /// filled route table, rows a positive multiple of 16 that make the
    /// table's experts, `ty` rows at the activations' K, a Q4_K stack 16-byte
    /// aligned and under 2^30 words (its staging copies), whole tokens of
    /// `top_k`, and room in `act` and `y` for every slot; then every launch
    /// argument in `u32`.
    fn check<Y: cuda_core::DeviceCopy>(
        what: &'static str,
        a: &GemmArgs<'_, Y>,
    ) -> Result<GemmLaunch, GpuError> {
        let l = GemmLaunch::check_stack(
            what,
            &GemmStack {
                ty: a.ty,
                w: a.w,
                rows_per_expert: a.rows_per_expert,
                act: a.act,
                route: a.route,
                input: a.input,
            },
        )?;
        let (n_slots, rows) = (l.n_slots as usize, a.rows_per_expert);
        if a.y.len() < n_slots * rows {
            return Err(GpuError::shape(
                what,
                format!(
                    "y.len() {} < n_slots*rows_per_expert = {n_slots}*{rows}",
                    a.y.len()
                ),
            ));
        }
        Ok(l)
    }

    /// [`GemmLaunch::check`] without its output rows.
    pub(super) fn check_stack(
        what: &'static str,
        a: &GemmStack<'_>,
    ) -> Result<GemmLaunch, GpuError> {
        let &GemmStack {
            ty,
            w,
            rows_per_expert,
            act,
            route,
            input,
        } = a;
        let n_slots = route
            .filled
            .ok_or_else(|| GpuError::state(what, "a filled route table (enqueue_route first)"))?;
        let n_sb = act.n_sb();
        let tile = kernels::GEMM_ROWS;
        if rows_per_expert == 0 || !rows_per_expert.is_multiple_of(tile) {
            return Err(GpuError::shape(
                what,
                format!(
                    "rows_per_expert must be a positive multiple of {tile}, got {rows_per_expert}"
                ),
            ));
        }
        if w.rows() != route.n_experts * rows_per_expert {
            return Err(GpuError::shape(
                what,
                format!(
                    "the stack has {} rows, the route {} experts of {rows_per_expert} rows",
                    w.rows(),
                    route.n_experts
                ),
            ));
        }
        let bpb = ty.block_bytes();
        let words = (w.rows() * bpb * n_sb).div_ceil(4).div_ceil(w.rows());
        if w.cols() != words || 4 * w.buf().len() < w.rows() * bpb * n_sb {
            return Err(GpuError::shape(
                what,
                format!(
                    "{ty:?} rows at K = {} are {words} words, got {} words over {} bytes",
                    act.k(),
                    w.cols(),
                    4 * w.buf().len()
                ),
            ));
        }
        if ty == GemmWeight::Q4K && !staged_in_copies(w) {
            return Err(GpuError::shape(
                what,
                format!(
                    "a Q4_K stack is staged in 16-byte copies from 32-bit byte offsets: it must \
                     start 16-byte aligned and hold fewer than 2^30 words; this one starts at \
                     device address {:#x} and holds {} words",
                    w.buf().cu_deviceptr(),
                    w.buf().len()
                ),
            ));
        }
        let slot_div = match input {
            GemmInput::Shared { top_k } => {
                if top_k == 0 || !n_slots.is_multiple_of(top_k) {
                    return Err(GpuError::shape(
                        what,
                        format!("{n_slots} slots are not whole tokens of top_k {top_k}"),
                    ));
                }
                top_k
            }
            GemmInput::PerSlot => 1,
        };
        if act.cols() < n_slots / slot_div {
            return Err(GpuError::shape(
                what,
                format!(
                    "{n_slots} slots read {} activation columns, act holds {}",
                    n_slots / slot_div,
                    act.cols()
                ),
            ));
        }
        let max_tiles = gemm_max_tiles(n_slots, route.n_experts);
        let row_tiles = rows_per_expert.div_ceil(GEMM_BM);
        Ok(GemmLaunch {
            grid: launch_u32(what, "grid", row_tiles * max_tiles)?,
            n_experts: launch_u32(what, "n_experts", route.n_experts)?,
            rows: launch_u32(what, "rows_per_expert", rows_per_expert)?,
            n_sb: launch_u32(what, "n_sb", n_sb)?,
            half_it: launch_u32(what, "half_it", n_sb.div_ceil(2))?,
            act_cols: launch_u32(what, "act_cols", act.cols())?,
            n_slots: launch_u32(what, "n_slots", n_slots)?,
            max_tiles: launch_u32(what, "max_tiles", max_tiles)?,
            slot_div: launch_u32(what, "slot_div", slot_div)?,
            row_tiles: launch_u32(what, "row_tiles", row_tiles)?,
        })
    }
}

/// One grouped GEMM entry's launch over `a`'s operands and checked shape `g`.
macro_rules! launch_gemm {
    ($k:ident, $stream:ident, $cfg:ident, $g:ident, $a:ident, $prepare:ident, $entry:ident) => {{
        let prep = $k.module.$prepare($cfg)?;
        $k.module.$entry(
            $stream,
            &prep,
            $a.w.buf(),
            &$a.act.q6,
            &$a.act.s8,
            &$a.act.d8,
            &$a.route.cols,
            &$a.route.tiles,
            &$a.route.n_tiles,
            $g.n_experts,
            $g.rows,
            $g.n_sb,
            $g.half_it,
            $g.act_cols,
            $g.n_slots,
            $g.max_tiles,
            $g.slot_div,
            $g.row_tiles,
            $a.y,
        )?;
    }};
}

/// Whether an entry that stages its weight words in 16-byte copies from 32-bit byte offsets may read `w`.
fn staged_in_copies(w: &DeviceTensor<u32>) -> bool {
    w.buf().cu_deviceptr().is_multiple_of(16) && w.buf().len() <= (u32::MAX / 4) as usize
}

impl GemmKernels {
    /// Whether the launch `g` over the stack `w` is `wide.rs`'s ([`WideKernels::takes`]), unless the handle
    /// keeps every launch in tiles ([`DenseForm::Tiles`]).
    fn runs_wide(&self, g: &GemmLaunch, w: &DeviceTensor<u32>) -> bool {
        self.dense != DenseForm::Tiles && WideKernels::takes(g, w.buf().len())
    }

    /// Enqueue `y[s][r] = Σ_k w[e(s)][r][k] · x[c(s)][k]` for every slot of
    /// the last fill of the route table ([`GemmArgs`] names each operand).
    /// Asynchronous, allocation-free, capturable. A slot the route refused
    /// (an expert id past the stack) gets NaN in every row, and the fault
    /// word says so.
    pub fn enqueue_gemm(&self, stream: &CudaStream, a: GemmArgs<'_>) -> Result<(), GpuError> {
        let what = "GemmKernels::enqueue_gemm";
        let g = GemmLaunch::check(what, &a)?;
        if self.runs_wide(&g, a.w) {
            return self
                .wide
                .enqueue(stream, what, a, &g, (self.dense, self.groups));
        }
        let cfg = LaunchConfig1D::new(g.grid, GEMM_THREADS_U32, 0);
        match a.ty {
            GemmWeight::Q3K => launch_gemm!(self, stream, cfg, g, a, prepare_gemm_q3k, gemm_q3k),
            GemmWeight::Q4K if self.groups => {
                launch_gemm!(
                    self,
                    stream,
                    cfg,
                    g,
                    a,
                    prepare_gemm_q4k_raster,
                    gemm_q4k_raster
                );
            }
            // A stack the staged entry cannot address takes the entry that reads its words in place.
            GemmWeight::Q5K if self.groups && staged_in_copies(a.w) => {
                launch_gemm!(
                    self,
                    stream,
                    cfg,
                    g,
                    a,
                    prepare_gemm_q5k_raster,
                    gemm_q5k_raster
                );
            }
            GemmWeight::Q6K if self.groups => {
                launch_gemm!(
                    self,
                    stream,
                    cfg,
                    g,
                    a,
                    prepare_gemm_q6k_raster,
                    gemm_q6k_raster
                );
            }
            GemmWeight::Q2K => launch_gemm!(self, stream, cfg, g, a, prepare_gemm_q2k, gemm_q2k),
            GemmWeight::Q4K => launch_gemm!(self, stream, cfg, g, a, prepare_gemm_q4k, gemm_q4k),
            GemmWeight::Q5K => launch_gemm!(self, stream, cfg, g, a, prepare_gemm_q5k, gemm_q5k),
            GemmWeight::Q6K => launch_gemm!(self, stream, cfg, g, a, prepare_gemm_q6k, gemm_q6k),
            GemmWeight::Iq2Xxs => {
                launch_gemm!(self, stream, cfg, g, a, prepare_gemm_iq2xxs, gemm_iq2xxs);
            }
            GemmWeight::Iq2Xs => {
                launch_gemm!(self, stream, cfg, g, a, prepare_gemm_iq2xs, gemm_iq2xs);
            }
            GemmWeight::Iq2S => launch_gemm!(self, stream, cfg, g, a, prepare_gemm_iq2s, gemm_iq2s),
            GemmWeight::Iq1S => launch_gemm!(self, stream, cfg, g, a, prepare_gemm_iq1s, gemm_iq1s),
            GemmWeight::Iq1M => launch_gemm!(self, stream, cfg, g, a, prepare_gemm_iq1m, gemm_iq1m),
            GemmWeight::Q1_0 => launch_gemm!(self, stream, cfg, g, a, prepare_gemm_q1_0, gemm_q1_0),
            GemmWeight::Iq3Xxs => {
                launch_gemm!(self, stream, cfg, g, a, prepare_gemm_iq3xxs, gemm_iq3xxs);
            }
            GemmWeight::Iq3S => launch_gemm!(self, stream, cfg, g, a, prepare_gemm_iq3s, gemm_iq3s),
            GemmWeight::Iq4Xs => {
                launch_gemm!(self, stream, cfg, g, a, prepare_gemm_iq4xs, gemm_iq4xs);
            }
        }
        Ok(())
    }

    /// [`GemmKernels::enqueue_gemm`] storing each output as its BF16 bits,
    /// the F32 output rounded to nearest even, for the types a dense site
    /// reads (Q3_K, Q4_K, Q5_K, Q6_K and IQ4_XS: `site::gemm`'s); another
    /// type is refused by name.
    pub fn enqueue_gemm_bf16(
        &self,
        stream: &CudaStream,
        a: GemmArgs<'_, u16>,
    ) -> Result<(), GpuError> {
        let what = "GemmKernels::enqueue_gemm_bf16";
        let g = GemmLaunch::check(what, &a)?;
        if self.runs_wide(&g, a.w) {
            return self
                .wide
                .enqueue_bf16(stream, what, a, &g, (self.dense, self.groups));
        }
        let cfg = LaunchConfig1D::new(g.grid, GEMM_THREADS_U32, 0);
        match a.ty {
            GemmWeight::Q3K => {
                launch_gemm!(
                    self,
                    stream,
                    cfg,
                    g,
                    a,
                    prepare_gemm_q3k_bf16,
                    gemm_q3k_bf16
                );
            }
            GemmWeight::Q4K => {
                launch_gemm!(
                    self,
                    stream,
                    cfg,
                    g,
                    a,
                    prepare_gemm_q4k_bf16,
                    gemm_q4k_bf16
                );
            }
            GemmWeight::Q5K => {
                launch_gemm!(
                    self,
                    stream,
                    cfg,
                    g,
                    a,
                    prepare_gemm_q5k_bf16,
                    gemm_q5k_bf16
                );
            }
            GemmWeight::Q6K => {
                launch_gemm!(
                    self,
                    stream,
                    cfg,
                    g,
                    a,
                    prepare_gemm_q6k_bf16,
                    gemm_q6k_bf16
                );
            }
            GemmWeight::Iq4Xs => {
                launch_gemm!(
                    self,
                    stream,
                    cfg,
                    g,
                    a,
                    prepare_gemm_iq4xs_bf16,
                    gemm_iq4xs_bf16
                );
            }
            ty => {
                return Err(GpuError::shape(
                    what,
                    format!("{ty:?} has no BF16 store; a dense site's K-quant does"),
                ));
            }
        }
        Ok(())
    }

    /// Enqueue `act = q8_1_32(silu(g) · u)` over `slots` of the last fill of
    /// `up.route`, `u` the up GEMM `up` (its `y` the up rows' scratch,
    /// `rows_per_expert` the down activations' K): the bytes and faults of
    /// [`GemmKernels::enqueue_gemm`] into `up.y`, then `g32`'s
    /// `enqueue_swiglu_quant32` ([`SwigluSlots::All`]) or
    /// `enqueue_swiglu_quant32_sel` ([`SwigluSlots::Card`]) over the route's
    /// slots. A type and slot set with an entry of the SwiGLU epilogue
    /// (`swiglu32.rs`) runs as one launch that never writes `up.y` and never
    /// reads `u` back: Q4_K over card slots (`gemm_q4k_swiglu`). Every other
    /// runs the two, as does an `act` in the native FP4 form. Asynchronous,
    /// allocation-free, capturable; `act`'s filled count is the route's slot
    /// count.
    #[allow(
        clippy::too_many_arguments,
        reason = "host launcher: the two kernel sets, the up GEMM, the gate rows, the slots, the output and the sink (rust-quality R8)"
    )]
    pub fn enqueue_up_swiglu32(
        &self,
        g32: &Gemm32Kernels,
        stream: &CudaStream,
        up: GemmArgs<'_>,
        g: &DeviceBuffer<f32>,
        slots: SwigluSlots<'_>,
        act: &mut GemmAct32,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        let what = "GemmKernels::enqueue_up_swiglu32";
        let l = GemmLaunch::check(what, &up)?;
        let n_slots = l.n_slots as usize;
        let (oblocks, osteps) = act.swiglu_launch(what, n_slots, up.rows_per_expert, g)?;
        #[cfg(bloomery_nvfp4_mma)]
        let act_native = act.native.is_some();
        #[cfg(not(bloomery_nvfp4_mma))]
        let act_native = false;
        match (up.ty, slots) {
            (GemmWeight::Q4K, SwigluSlots::Card { sel, n_card }) if !act_native => {
                if sel.len() < n_slots {
                    return Err(GpuError::shape(
                        what,
                        format!("sel.len() {} < {n_slots} slots", sel.len()),
                    ));
                }
                let n_card = launch_u32(what, "n_card", n_card)?;
                let prep = self.module.prepare_gemm_q4k_swiglu(LaunchConfig1D::new(
                    l.grid,
                    GEMM_THREADS_U32,
                    0,
                ))?;
                self.module.gemm_q4k_swiglu(
                    stream,
                    &prep,
                    up.w.buf(),
                    &up.act.q6,
                    &up.act.s8,
                    &up.act.d8,
                    &up.route.cols,
                    &up.route.tiles,
                    &up.route.n_tiles,
                    l.n_experts,
                    l.rows,
                    l.n_sb,
                    l.half_it,
                    l.act_cols,
                    l.n_slots,
                    l.max_tiles,
                    l.slot_div,
                    l.row_tiles,
                    g,
                    sel,
                    n_card,
                    oblocks,
                    osteps,
                    &mut act.q,
                    &mut act.d,
                    &mut act.s,
                    fault,
                )?;
                act.fill(n_slots);
                Ok(())
            }
            _ => {
                let GemmArgs {
                    ty,
                    w,
                    rows_per_expert,
                    act: x,
                    route,
                    input,
                    y: u,
                } = up;
                self.enqueue_gemm(
                    stream,
                    GemmArgs {
                        ty,
                        w,
                        rows_per_expert,
                        act: x,
                        route,
                        input,
                        y: &mut *u,
                    },
                )?;
                match slots {
                    SwigluSlots::All => {
                        g32.enqueue_swiglu_quant32(stream, g, u, n_slots, act, fault)
                    }
                    SwigluSlots::Card { sel, n_card } => g32
                        .enqueue_swiglu_quant32_sel(stream, g, u, sel, n_card, n_slots, act, fault),
                }
            }
        }
    }
}
