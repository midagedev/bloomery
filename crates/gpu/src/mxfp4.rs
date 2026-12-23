//! FP4 weights against q8_1 activations — MXFP4 and NVFP4, one owner: the
//! card layout of each, one lane's share of a row's dot (device-callable),
//! the same rule on the host, and NVFP4's dense gemv ([`Nvfp4Kernels`]).
//!
//! The two formats share their codes: a nibble is an E2M1 value, doubled
//! (`KVALUES_MXFP4`, mainline's `kvalues_fp4`), decoded on the card by the
//! one nibble-table decode ([`crate::cores::table16_word`]) and on the host
//! by `gguf::quant::fp4_pair`. They differ in the scale and in which values a
//! code byte holds:
//! - MXFP4 (ggml's `block_mxfp4`): 17 bytes per 32 values, byte 0 the E8M0
//!   scale `E`, bytes 1..17 the codes; value `j < 16` is the low nibble of
//!   code byte `j` and value `j + 16` its high nibble; code `c` means
//!   `KVALUES_MXFP4[c] · 2^(E − 128)` (`gguf::quant::e8m0_to_f32_half`).
//! - NVFP4 (mainline's `block_nvfp4`, ggml-common.h:221-227): 36 bytes per 64
//!   values, bytes 0..4 the UE4M3 scales of the four 16-value sub-blocks,
//!   bytes 4..36 the codes; sub-block `s`'s value `j < 8` is the low nibble
//!   of code byte `8s + j` and value `j + 8` its high nibble; code `c` means
//!   `KVALUES_MXFP4[c] · ue4m3(d[s]) / 2` (`gguf::quant::ue4m3_to_f32_half`).
//!   The tensor's F32 `<name>.scale` multiplies the product
//!   (llama-graph.cpp `build_lora_mm`: `ggml_mul(res, w_s)`).
//!
//! The card layout ([`repack`]) splits a tensor into two word planes, the
//! file's bytes moved and none added: `qs`, the code bytes in row order as
//! little-endian words, so 32-value unit `g` of the stack (row `r`, unit `u`:
//! `g = r · n_units + u`) is the 16-byte vector `g` — an MXFP4 block, or
//! one half of an NVFP4 block (its sub-blocks `2(g & 1)`, `2(g & 1) + 1`);
//! and `e`, the scale bytes in the same order packed four to a word (an
//! MXFP4 block's one byte, an NVFP4 block's four: one word a block). A
//! warp's lanes take consecutive units, so each lane's code load is one
//! 16-byte vector and the warp's 32 loads are 512 contiguous bytes; the
//! scale loads are lane-consecutive words. The repack refuses a scale byte
//! the card rule does not take: an MXFP4 byte outside [`E_MIN`]..=[`E_MAX`],
//! so the kernel's scale is a normal f32 power of two; an NVFP4 byte that is
//! no UE4M3 scale (0x7F or bit 7 set, `ue4m3_to_f32_half`'s refusals).
//!
//! The MXFP4 file layout is also read as it is ([`lane_partial_file`]): a
//! block `g` of a stream of whole rows starts at byte `17g` and is read
//! through the five words that cover it, so the stack stays the file's
//! blocks (`CardFormat::KQuant`). That path takes every scale byte by ggml's
//! half rule ([`scale_half`]); the planes path takes the normal range only.
//!
//! Activations are the q8_1 quantizer's (`q8_1_quant_block`): per 128-value
//! block a scale `d_x` and int8 codes, stored in the Q4_K gemv's permutation,
//! where value-order word `v` of a column sits at slot `256·(v >> 8) +
//! 32·(v & 7) + 8·((v >> 6) & 3) + ((v >> 3) & 7)`. Word `i` of 32-value
//! unit `u` (`v = 8u + i`) is then at `256·(u >> 5) + 32·i + (u & 31)`: a
//! lane that owns unit `32g + L` reads its eight words lane-consecutive.
//!
//! The rule, one row against one column, both sides ([`Fp4`]):
//! - lane `L` of the row's warp takes units `u = L, L + 32, …` ascending;
//! - MXFP4: unit sum `s_u = Σ_j KVALUES_MXFP4[c_j] · q_j` over the 32 values,
//!   an exact i32 (`|s_u| ≤ 32 · 12 · 127`), by `dp4a`; then
//!   `f = fma(d_w · d_x, s_u as f32, f)`, `d_w = 2^(E − 128)`;
//! - NVFP4: per sub-block `s` of the unit in order, the exact i32 `s_s` over
//!   its 16 values (`|s_s| ≤ 16 · 12 · 127`), then `f = fma(d_s · s_s, d_x,
//!   f)` with `d_s = ue4m3(d[s]) / 2` — a 4-bit significand times a 15-bit
//!   integer, so `d_s · s_s` is exact and each sub-block rounds once;
//! - `f` starts at 0, `d_x` is the scale of the 128-value block holding the
//!   unit (of the unit's own 32 values in the 32-value form,
//!   `crate::q5::Q8Blocks32`), and the caller sums the 32 lane values with the warp butterfly
//!   (`warp::reduce_sum_f32`); NVFP4's gemv then multiplies by the tensor's
//!   scale.
//!
//! Mainline's NVFP4 dot (`vec_dot_nvfp4_q8_1`, ggml-cuda/vecdotq.cuh:334-362
//! at cd0a5b6a1) is the same per-sub-block rule — an exact `dp4a` sum over
//! 16 values, scaled by `ue4m3(d[s]) · d_x` — against its 32-value q8_1
//! blocks, and `mul_mat_vec_q` multiplies the reduced row by the tensor's
//! scale (mmvq.cu:811-818); here the activation is the engine's 128-value
//! q8_1, and the sub-block product `d_s · s_s` is formed exactly before the
//! one rounding.
//!
//! One column has its own entries, the same rule with the loads moved: `nvfp4_gemv1` issues the weight
//! loads of four units together before folding them (the order of the folds is the rule's), holds no
//! column loop and fits five blocks an SM, and `nvfp4_gate_up_silu` is two such products of one input
//! and the SwiGLU join in one launch. Each value is the column-loop entry's, bit for bit.

use crate::cores::{
    MMA_TILE_PITCH, MMA_TILE_ROWS, mma_s8_16x8x32, q4k_scale_min, table16, table16_word,
};
use crate::elem::silu_mul;
use crate::fault::{FaultSink, FaultSite};
use crate::flash::half_bits_to_f32;
use crate::kquant::q8_0::q8_0_code;
use crate::planes::{self, Format};
use crate::tensor::Q8Act;
use crate::{DeviceTensor, GpuError, launch_u32};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::bf16x2::fma_bf16x2;
use cuda_device::convert::cvt_bf16x2_f32;
use cuda_device::dotprod::dp4a_s32;
use cuda_device::float::{add_rn_f32, fma_rn_f32, mul_rn_f32};
use cuda_device::prmt::prmt;
use cuda_device::vector::{U32x4, as_vectors};
use cuda_device::wmma::mma_m16n8k16_f32_bf16;
use cuda_device::{
    DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, thread, warp,
};
use cuda_host::cuda_module;
use gguf::quant::{KVALUES_MXFP4, e8m0_to_f32_half, fp4_pair, ue4m3_to_f32_half};
use std::sync::Arc;

/// Values per MXFP4 block.
pub const BLOCK_VALUES: usize = 32;
/// File bytes per MXFP4 block: the scale byte and 16 code bytes.
pub const BLOCK_BYTES: usize = 17;
/// Code words per 32-value unit in the card layout's `qs` plane: one vector.
pub const QS_WORDS: usize = 4;
/// The smallest scale byte the card layout takes: `E = 0` and `1` are the
/// subnormal scales of ggml's half rule.
pub const E_MIN: u8 = 2;
/// The largest: `E = 255` is NaN in the OCP MX format (ggml decodes it as
/// `2^127`).
pub const E_MAX: u8 = 254;

/// Values per NVFP4 block.
pub const NV_BLOCK_VALUES: usize = 64;
/// File bytes per NVFP4 block: four UE4M3 scale bytes and 32 code bytes.
pub const NV_BLOCK_BYTES: usize = 36;

/// Values per lane unit, both formats: one `qs` vector, one 32-value block
/// of the q8_1 activation.
pub const UNIT_VALUES: usize = 32;

/// `KVALUES_MXFP4` as the shared nibble decode's table words.
pub(crate) const E2M1: [u32; 4] = table16(&KVALUES_MXFP4);

/// The eight codes of one `qs` word decoded to int8 values through the E2M1
/// table: the low nibbles of its four bytes, then the high nibbles, each as
/// four bytes in byte order ([`table16_word`]).
#[inline(always)]
fn decode_word(qs: u32) -> (u32, u32) {
    table16_word(qs, E2M1)
}

/// `2^(E − 128)` for a scale byte `E` in [`E_MIN`]..=[`E_MAX`]: the f32 whose
/// exponent field is `E − 1` — ggml's half rule on its normal range.
#[inline(always)]
fn scale_of(e: u32) -> f32 {
    f32::from_bits((e - 1) << 23)
}

/// `2^(E − 128)` for any scale byte `E`: ggml's half rule
/// (`gguf::quant::e8m0_to_f32_half`), `E >= 2` the f32 whose exponent field
/// is `E − 1` (255 is `2^127`), and `E = 0`, `1` the subnormals
/// `2^-129`, `2^-128`.
#[inline(always)]
pub(crate) fn scale_half(e: u32) -> f32 {
    f32::from_bits(if e >= 2 {
        (e - 1) << 23
    } else {
        0x0020_0000 << e
    })
}

/// The eight int8 words one block's four `qs` words decode to, in value
/// order: the low-nibble words of `qs[0..4]`, then their high-nibble words
/// ([`decode_word`]). The first half of the block rule.
#[inline(always)]
pub fn decode_block(qs: [u32; 4]) -> [u32; 8] {
    let (l0, h0) = decode_word(qs[0]);
    let (l1, h1) = decode_word(qs[1]);
    let (l2, h2) = decode_word(qs[2]);
    let (l3, h3) = decode_word(qs[3]);
    [l0, l1, l2, l3, h0, h1, h2, h3]
}

/// The second half of the block rule, one block against one column: the
/// exact i32 block sum of the decoded words `dec` ([`decode_block`]) with the
/// column's eight activation words `x` (value order), by eight `dp4a`, then
/// `fma(d_w · d_x, s, f)`.
#[inline(always)]
pub fn block_fma(dec: &[u32; 8], x: &[u32; 8], dw: f32, dx: f32, f: f32) -> f32 {
    let s = dp4a_s32(dec[0], x[0], 0);
    let s = dp4a_s32(dec[1], x[1], s);
    let s = dp4a_s32(dec[2], x[2], s);
    let s = dp4a_s32(dec[3], x[3], s);
    let s = dp4a_s32(dec[4], x[4], s);
    let s = dp4a_s32(dec[5], x[5], s);
    let s = dp4a_s32(dec[6], x[6], s);
    let s = dp4a_s32(dec[7], x[7], s);
    (dw * dx).mul_add(s as f32, f)
}

/// `ue4m3(b) / 2` for a UE4M3 scale byte `b` the repack took (`b <= 0x7E`):
/// `gguf::quant::ue4m3_to_f32_half` on its defined domain. Exponent 0 is the
/// subnormal `m · 2^-9`, halved: `m · 2^-10`, exact from the integer. Any
/// other byte, `(1 + m/8) · 2^(e − 7)` halved, is the f32 whose exponent
/// field is `e + 119` and whose top three mantissa bits are `m`: the byte
/// shifted to bit 20 plus `119 << 23`.
#[inline(always)]
pub fn ue4m3_half(b: u32) -> f32 {
    let sub = (b as f32) * (1.0 / 1024.0);
    let normal = f32::from_bits((b << 20) + (119 << 23));
    if b < 8 { sub } else { normal }
}

/// One FP4 format's rule over a 32-value lane unit (module doc): where the
/// unit's scale bytes sit in the `e` plane, how its codes and scales decode,
/// how the decoded unit meets one activation column, and the same on the
/// host over the file's bytes. [`Mxfp4`] and [`Nvfp4`] are the two; the lane
/// loop ([`lane_partials`]), the repack ([`repack`]) and the host rule
/// ([`lane_partial_host`]) are each one function over both.
pub trait Fp4 {
    /// The format's name in a refusal.
    const NAME: &'static str;
    /// The `what` of the repack's refusals.
    const REPACK: &'static str;
    /// The file record the planes are split from ([`planes`]).
    const PLANES: Format;
    /// Values per file block.
    const BLOCK_VALUES: usize;
    /// File bytes per block: the scale bytes, then the code bytes.
    const BLOCK_BYTES: usize;
    /// Scale bytes at the head of a block.
    const SCALE_BYTES: usize;
    /// The planes' row width is a positive multiple of this: whole `e` words
    /// a row.
    const K_STEP: usize;
    /// A unit decoded: its eight value-order int8 words and its scales.
    type Dec;

    /// Why scale byte `byte` is no scale the card rule takes, or `Ok`.
    ///
    /// # Errors
    ///
    /// The reason, for the repack's refusal.
    fn scale_ok(byte: u8) -> Result<(), String>;

    /// The `e` word holding the scale bytes of unit `g` of the stack.
    fn scale_word(g: usize) -> usize;

    /// Unit `u` of a row (the row's first unit an `e`-word boundary, which
    /// [`Fp4::K_STEP`] keeps) from its `qs` vector and its `e` word.
    fn decode(qs: [u32; 4], ew: u32, u: usize) -> Self::Dec;

    /// The decoded unit against one column's eight activation words `x`
    /// (value order) of block scale `dx`, into `f`.
    fn fma(dec: &Self::Dec, x: &[u32; 8], dx: f32, f: f32) -> f32;

    /// [`Fp4::decode`] then [`Fp4::fma`] on the host: unit `u` of a row of
    /// file bytes `row` against its 32 activation codes `xq` of scale `dx`,
    /// into `f`. A scale byte the repack refuses panics by name.
    fn unit_host(row: &[u8], u: usize, xq: &[i8], dx: f32, f: f32) -> f32;
}

/// MXFP4: a unit is a block, one E8M0 scale byte (module doc).
pub struct Mxfp4;

impl Fp4 for Mxfp4 {
    const NAME: &'static str = "MXFP4";
    const REPACK: &'static str = "mxfp4::repack";
    const PLANES: Format = Format::Mxfp4;
    const BLOCK_VALUES: usize = BLOCK_VALUES;
    const BLOCK_BYTES: usize = BLOCK_BYTES;
    const SCALE_BYTES: usize = 1;
    const K_STEP: usize = 128;
    type Dec = ([u32; 8], f32);

    fn scale_ok(byte: u8) -> Result<(), String> {
        if (E_MIN..=E_MAX).contains(&byte) {
            Ok(())
        } else {
            Err(format!("{byte} is outside {E_MIN}..={E_MAX}"))
        }
    }

    #[inline(always)]
    fn scale_word(g: usize) -> usize {
        g >> 2
    }

    #[inline(always)]
    fn decode(qs: [u32; 4], ew: u32, u: usize) -> ([u32; 8], f32) {
        let dw = scale_of((ew >> (8 * (u & 3))) & 0xff);
        (decode_block(qs), dw)
    }

    #[inline(always)]
    fn fma(dec: &([u32; 8], f32), x: &[u32; 8], dx: f32, f: f32) -> f32 {
        block_fma(&dec.0, x, dec.1, dx, f)
    }

    fn unit_host(row: &[u8], u: usize, xq: &[i8], dx: f32, f: f32) -> f32 {
        let blk: &[u8; BLOCK_BYTES] = row[BLOCK_BYTES * u..][..BLOCK_BYTES]
            .try_into()
            .unwrap_or_else(|_| panic!("mxfp4 unit {u}: a 17-byte block"));
        let xq: &[i8; BLOCK_VALUES] = xq[..BLOCK_VALUES]
            .try_into()
            .unwrap_or_else(|_| panic!("mxfp4 unit {u}: 32 activation codes"));
        let dw = e8m0_to_f32_half(blk[0]);
        (dw * dx).mul_add(block_sum_host(blk, xq) as f32, f)
    }
}

/// NVFP4: a unit is half a block, its two 16-value sub-blocks, each with its
/// UE4M3 scale byte (module doc).
pub struct Nvfp4;

impl Fp4 for Nvfp4 {
    const NAME: &'static str = "NVFP4";
    const REPACK: &'static str = "nvfp4::repack";
    const PLANES: Format = Format::Nvfp4;
    const BLOCK_VALUES: usize = NV_BLOCK_VALUES;
    const BLOCK_BYTES: usize = NV_BLOCK_BYTES;
    const SCALE_BYTES: usize = 4;
    const K_STEP: usize = NV_BLOCK_VALUES;
    type Dec = ([u32; 8], f32, f32);

    fn scale_ok(byte: u8) -> Result<(), String> {
        ue4m3_to_f32_half(byte)
            .map(|_| ())
            .map_err(|e| e.to_string())
    }

    #[inline(always)]
    fn scale_word(g: usize) -> usize {
        g >> 1
    }

    /// The unit's code words are its sub-blocks' two words each; a word's
    /// low nibbles are its sub-block's values `0..8` (four a word), its high
    /// nibbles `8..16`. The value order is the low words, then the high
    /// words, of each sub-block in turn. Its scales are bytes `2(u & 1)` and
    /// `2(u & 1) + 1` of the block's word.
    #[inline(always)]
    fn decode(qs: [u32; 4], ew: u32, u: usize) -> ([u32; 8], f32, f32) {
        let (l0, h0) = decode_word(qs[0]);
        let (l1, h1) = decode_word(qs[1]);
        let (l2, h2) = decode_word(qs[2]);
        let (l3, h3) = decode_word(qs[3]);
        let sh = 16 * (u & 1) as u32;
        (
            [l0, l1, h0, h1, l2, l3, h2, h3],
            ue4m3_half((ew >> sh) & 0xff),
            ue4m3_half((ew >> (sh + 8)) & 0xff),
        )
    }

    /// Each sub-block's exact sum by four `dp4a`, scaled exactly by its
    /// `d_s`, then one fused multiply-add by `d_x`: the first sub-block, then
    /// the second. This order is the gate.
    #[inline(always)]
    fn fma(dec: &([u32; 8], f32, f32), x: &[u32; 8], dx: f32, f: f32) -> f32 {
        let (w, d0, d1) = dec;
        let s0 = dp4a_s32(w[0], x[0], 0);
        let s0 = dp4a_s32(w[1], x[1], s0);
        let s0 = dp4a_s32(w[2], x[2], s0);
        let s0 = dp4a_s32(w[3], x[3], s0);
        let s1 = dp4a_s32(w[4], x[4], 0);
        let s1 = dp4a_s32(w[5], x[5], s1);
        let s1 = dp4a_s32(w[6], x[6], s1);
        let s1 = dp4a_s32(w[7], x[7], s1);
        let f = (d0 * s0 as f32).mul_add(dx, f);
        (d1 * s1 as f32).mul_add(dx, f)
    }

    fn unit_host(row: &[u8], u: usize, xq: &[i8], dx: f32, f: f32) -> f32 {
        let blk = &row[NV_BLOCK_BYTES * (u / 2)..][..NV_BLOCK_BYTES];
        let mut f = f;
        for half in 0..2 {
            let sub = 2 * (u & 1) + half;
            let dw = ue4m3_to_f32_half(blk[sub])
                .unwrap_or_else(|why| panic!("nvfp4 unit {u} sub-block {sub}: {why}"));
            let mut s = 0i32;
            for (j, &byte) in blk[4 + 8 * sub..][..8].iter().enumerate() {
                let [lo, hi] = fp4_pair(byte);
                s += i32::from(lo) * i32::from(xq[16 * half + j])
                    + i32::from(hi) * i32::from(xq[16 * half + 8 + j]);
            }
            f = (dw * s as f32).mul_add(dx, f);
        }
        f
    }
}

/// Block `g` of a file-layout stream (the rows' 17-byte blocks back to back as
/// little-endian words): its scale by [`scale_half`] and its four `qs` words.
///
/// The block starts at byte `17g`, word `17g >> 2`, `17g & 3 = g & 3` bytes
/// in, and its last byte is in the fifth word from there for every `g`, so
/// five words cover it and none lies past the block's own last byte. The
/// scale is byte `g & 3` of the first word; code word `i` is the
/// little-endian pair of words `i`, `i + 1` shifted right by `8 · (g & 3) + 8`
/// ([`q8_0_code`], whose shift reaches 32 for `g & 3 = 3`).
///
/// The caller keeps `w` holding the stream's word of block `g`'s last byte,
/// `(17g + 16) >> 2` (rust-quality R28: a crate-internal fn over unchecked
/// reads under a caller-kept boundary).
#[inline(always)]
pub(crate) fn file_block(w: &[u32], g: usize) -> (f32, [u32; 4]) {
    let at = BLOCK_BYTES * g;
    let i = at >> 2;
    let o = (at & 3) as u32;
    // SAFETY: words i .. i + 4 end at (17g + 16) >> 2, inside `w` by this
    // fn's contract.
    let v = unsafe {
        [
            *w.get_unchecked(i),
            *w.get_unchecked(i + 1),
            *w.get_unchecked(i + 2),
            *w.get_unchecked(i + 3),
            *w.get_unchecked(i + 4),
        ]
    };
    let sh = 8 * o + 8;
    (
        scale_half((v[0] >> (8 * o)) & 0xff),
        [
            q8_0_code(v[0], v[1], sh),
            q8_0_code(v[1], v[2], sh),
            q8_0_code(v[2], v[3], sh),
            q8_0_code(v[3], v[4], sh),
        ],
    )
}

/// Lane `lane`'s partial of one row of a file-layout stream against one
/// q8_1 column, the module doc's rule: row `row`'s block `b` is block `row ·
/// n_blk + b` of the stream ([`file_block`]), the column's words are read as
/// in [`lane_partials`] from `q0` and its scales from `d0`, block `b`'s at `d0
/// + (b >> d_shift)`: `d_shift` 2 for a `Q8Act` column (one scale a 128-value
/// block), 0 for a `crate::q5::Q8Blocks32` column (one a block).
///
/// The caller keeps `d_shift` 0 or 2 and `n_blk` a multiple of `1 << d_shift`,
/// `w` holding the stream through the last block of row `row`
/// ([`file_block`]'s boundary), `q.len() >= q0 + 256 · ceil(n_blk / 32)`,
/// `d8.len() >= d0 + (n_blk >> d_shift)` and `lane < 32` (rust-quality R28).
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
)]
#[inline(always)]
pub(crate) fn lane_partial_file(
    w: &[u32],
    row: usize,
    n_blk: usize,
    q: &[u32],
    d8: &[f32],
    q0: usize,
    d0: usize,
    d_shift: usize,
    lane: usize,
) -> f32 {
    let g0 = row * n_blk;
    let mut f = 0.0f32;
    let mut b = lane;
    while b < n_blk {
        // b < n_blk, so block g0 + b is inside the row, inside `w` by this
        // fn's contract.
        let (dw, qs) = file_block(w, g0 + b);
        let dec = decode_block(qs);
        let qb = q0 + 256 * (b >> 5) + (b & 31);
        // SAFETY: qb + 224 < q0 + 256·ceil(n_blk/32) for b < n_blk, so the
        // eight words qb + 32i are inside the column, and scale d0 + (b >>
        // d_shift) inside its scales, both by this fn's contract.
        let (x, dx) = unsafe {
            (
                [
                    *q.get_unchecked(qb),
                    *q.get_unchecked(qb + 32),
                    *q.get_unchecked(qb + 64),
                    *q.get_unchecked(qb + 96),
                    *q.get_unchecked(qb + 128),
                    *q.get_unchecked(qb + 160),
                    *q.get_unchecked(qb + 192),
                    *q.get_unchecked(qb + 224),
                ],
                *d8.get_unchecked(d0 + (b >> d_shift)),
            )
        };
        f = block_fma(&dec, &x, dw, dx, f);
        b += 32;
    }
    f
}

/// Lane `lane`'s partial sums of one row of format `F` in the card layout
/// against `M` q8 columns, the module doc's rule: each unit's codes and
/// scales are loaded and decoded once and dotted with every column whose bit
/// is set in `mask`. Column `c` reads its q8 words from `q0 + c · q_col`
/// and its scales from `d0 + c · d_col`, unit `u`'s at `u >> D_SHIFT`: 2 for
/// a `Q8Act` column (one scale a 128-value block), 0 for a
/// `crate::q5::Q8Blocks32` column (one a unit); both lay a unit's eight
/// words at `256 · (u >> 5) + 32 · i + (u & 31)`. Columns `M..8` and columns
/// outside `mask` stay 0.0.
///
/// # Safety
///
/// `n_units` is the row's 32-value units, a multiple of `1 << D_SHIFT` and of
/// the units an `e` word covers; `qs` holds at least `(row + 1) · n_units`
/// vectors and `e` at least the word `F::scale_word((row + 1) · n_units −
/// 1)`; for every column `c < M`, `q.len() >= q0 + c · q_col + 256 ·
/// ceil(n_units / 32)` and `d8.len() >= d0 + c · d_col + (n_units >>
/// D_SHIFT)`; `lane < 32`; every scale byte of the row passes `F::scale_ok`
/// (the repack's check).
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
)]
#[inline(always)]
pub unsafe fn lane_partials<const M: usize, F: Fp4, const D_SHIFT: usize>(
    qs: &[U32x4],
    e: &[u32],
    row: usize,
    n_units: usize,
    q: &[u32],
    d8: &[f32],
    q0: usize,
    q_col: usize,
    d0: usize,
    d_col: usize,
    mask: u32,
    lane: usize,
) -> [f32; 8] {
    const {
        assert!(M > 0);
        assert!(M <= 8);
        assert!(D_SHIFT == 0 || D_SHIFT == 2);
    };
    let mut f = [0.0f32; 8];
    let blk0 = row * n_units;
    let mut b = lane;
    while b < n_units {
        // SAFETY: b < n_units, so vector blk0 + b and its scale word are
        // inside the row, inside qs and e by this fn's contract.
        let (v, ew) = unsafe {
            (
                *qs.get_unchecked(blk0 + b),
                *e.get_unchecked(F::scale_word(blk0 + b)),
            )
        };
        let dec = F::decode(v.0, ew, b);
        let slot = 256 * (b >> 5) + (b & 31);
        macro_rules! col {
            ($c:literal) => {
                if M > $c && (mask >> $c) & 1 != 0 {
                    let qb = q0 + $c * q_col + slot;
                    // SAFETY: slot + 224 < 256·ceil(n_units/32) for b <
                    // n_units, so the eight words qb + 32i are inside column
                    // $c's words, and scale d0 + $c·d_col + (b >> D_SHIFT)
                    // inside its scales, both inside q and d8 by this fn's
                    // contract.
                    let (x, dx) = unsafe {
                        (
                            [
                                *q.get_unchecked(qb),
                                *q.get_unchecked(qb + 32),
                                *q.get_unchecked(qb + 64),
                                *q.get_unchecked(qb + 96),
                                *q.get_unchecked(qb + 128),
                                *q.get_unchecked(qb + 160),
                                *q.get_unchecked(qb + 192),
                                *q.get_unchecked(qb + 224),
                            ],
                            *d8.get_unchecked(d0 + $c * d_col + (b >> D_SHIFT)),
                        )
                    };
                    f[$c] = F::fma(&dec, &x, dx, f[$c]);
                }
            };
        }
        col!(0);
        col!(1);
        col!(2);
        col!(3);
        col!(4);
        col!(5);
        col!(6);
        col!(7);
        b += 32;
    }
    f
}

/// Units a lane of [`lane_partial_1col`] reads before it folds any: the weight loads of one batch are
/// the memory round trip of the batch, and a row of `n` units takes `ceil(n / 32 / 4)` of them.
pub const ONE_COL_BATCH: usize = 4;

/// Lane `lane`'s partial of one row of format `F` against one q8_1 column (`q`, `d8` from their word
/// 0): the sum [`lane_partials`] gives at one column, bit for bit — the lane's units ascending, each
/// folded by [`Fp4::decode`] and [`Fp4::fma`] in the module doc's order — with the weight loads of
/// [`ONE_COL_BATCH`] units issued together before the first of them is folded, and no column mask.
/// The entry that holds it has no column count to carry: its registers are its walk's alone.
///
/// # Safety
///
/// As [`lane_partials`] at `M = 1`, `q0 = d0 = 0`: `n_units` the row's 32-value units, a multiple of
/// `1 << D_SHIFT` and of the units an `e` word covers; `qs` holds at least `(row + 1) · n_units`
/// vectors and `e` at least the word `F::scale_word((row + 1) · n_units − 1)`; `q.len() >= 256 ·
/// ceil(n_units / 32)` and `d8.len() >= n_units >> D_SHIFT`; `lane < 32`; every scale byte of the row
/// passes `F::scale_ok`.
#[inline(always)]
pub unsafe fn lane_partial_1col<F: Fp4, const D_SHIFT: usize>(
    qs: &[U32x4],
    e: &[u32],
    row: usize,
    n_units: usize,
    q: &[u32],
    d8: &[f32],
    lane: usize,
) -> f32 {
    const {
        assert!(D_SHIFT == 0 || D_SHIFT == 2);
        assert!(ONE_COL_BATCH == 4);
    };
    let blk0 = row * n_units;
    // Unit `b` of the row against the column, folded into `$f`.
    macro_rules! fold {
        ($f:ident, $v:expr, $ew:expr, $b:expr) => {{
            let b: usize = $b;
            let dec = F::decode($v.0, $ew, b);
            let qb = 256 * (b >> 5) + (b & 31);
            // SAFETY: b < n_units, so slot qb + 224 < 256·ceil(n_units/32) and the
            // eight words qb + 32i are inside the column, and its scale b >> D_SHIFT
            // inside the scales, both by this fn's contract.
            let (x, dx) = unsafe {
                (
                    [
                        *q.get_unchecked(qb),
                        *q.get_unchecked(qb + 32),
                        *q.get_unchecked(qb + 64),
                        *q.get_unchecked(qb + 96),
                        *q.get_unchecked(qb + 128),
                        *q.get_unchecked(qb + 160),
                        *q.get_unchecked(qb + 192),
                        *q.get_unchecked(qb + 224),
                    ],
                    *d8.get_unchecked(b >> D_SHIFT),
                )
            };
            $f = F::fma(&dec, &x, dx, $f);
        }};
    }
    let mut f = 0.0f32;
    let mut b = lane;
    while b + 3 * 32 < n_units {
        // SAFETY: b + 96 < n_units, so the vectors blk0 + b + 32i and their scale words
        // (i < 4) are inside the row, inside qs and e by this fn's contract.
        let (v0, v1, v2, v3, e0, e1, e2, e3) = unsafe {
            (
                *qs.get_unchecked(blk0 + b),
                *qs.get_unchecked(blk0 + b + 32),
                *qs.get_unchecked(blk0 + b + 64),
                *qs.get_unchecked(blk0 + b + 96),
                *e.get_unchecked(F::scale_word(blk0 + b)),
                *e.get_unchecked(F::scale_word(blk0 + b + 32)),
                *e.get_unchecked(F::scale_word(blk0 + b + 64)),
                *e.get_unchecked(F::scale_word(blk0 + b + 96)),
            )
        };
        fold!(f, v0, e0, b);
        fold!(f, v1, e1, b + 32);
        fold!(f, v2, e2, b + 64);
        fold!(f, v3, e3, b + 96);
        b += 4 * 32;
    }
    while b < n_units {
        // SAFETY: b < n_units, so vector blk0 + b and its scale word are inside the row,
        // inside qs and e by this fn's contract.
        let (v, ew) = unsafe {
            (
                *qs.get_unchecked(blk0 + b),
                *e.get_unchecked(F::scale_word(blk0 + b)),
            )
        };
        fold!(f, v, ew, b);
        b += 32;
    }
    f
}

// ------------------------------------------------------------------ host

/// The MXFP4 block sum on the host: the 32 codes of a file block
/// (`blk[1..17]`, the scale byte ignored) against 32 int8 activation codes
/// in value order.
#[must_use]
pub fn block_sum_host(blk: &[u8; BLOCK_BYTES], xq: &[i8; BLOCK_VALUES]) -> i32 {
    let mut s = 0i32;
    for (j, &byte) in blk[1..].iter().enumerate() {
        let [lo, hi] = fp4_pair(byte);
        s += i32::from(lo) * i32::from(xq[j]) + i32::from(hi) * i32::from(xq[j + 16]);
    }
    s
}

/// Lane `lane`'s partial of one row of format `F` on the host, the module
/// doc's rule ([`Fp4::unit_host`] per unit) and [`lane_partials`]' column:
/// `row` the row's file bytes, `xq` the column's int8 codes in value order
/// (the row's values), `d8` its scales, unit `u`'s at `u >> D_SHIFT`.
#[must_use]
pub fn lane_partial_host<F: Fp4, const D_SHIFT: usize>(
    row: &[u8],
    xq: &[i8],
    d8: &[f32],
    lane: usize,
) -> f32 {
    let n_units = row.len() / F::BLOCK_BYTES * (F::BLOCK_VALUES / UNIT_VALUES);
    let mut f = 0.0f32;
    let mut u = lane;
    while u < n_units {
        f = F::unit_host(row, u, &xq[UNIT_VALUES * u..], d8[u >> D_SHIFT], f);
        u += 32;
    }
    f
}

/// An FP4 tensor in the card layout (the module doc): `qs` holds `k / 8`
/// words per row (`4 · n_units`), `e` the row's scale bytes four to a word
/// (MXFP4 `k / 128`, NVFP4 `k / 64` words per row).
pub struct Planes {
    pub qs: Vec<u32>,
    pub e: Vec<u32>,
}

/// The card layout of `rows` rows of format `F` of `k` values from their
/// file bytes. `k` must be a positive multiple of `F::K_STEP` (whole scale
/// words per row) and `bytes` exactly the rows' file bytes; a scale byte
/// `F::scale_ok` refuses is refused, naming its row, block and byte.
pub fn repack<F: Fp4>(bytes: &[u8], rows: usize, k: usize) -> Result<Planes, GpuError> {
    let what = F::REPACK;
    if k == 0 || !k.is_multiple_of(F::K_STEP) {
        return Err(GpuError::shape(
            what,
            format!("k {k} is not a positive multiple of {}", F::K_STEP),
        ));
    }
    let n_blk = k / F::BLOCK_VALUES;
    if bytes.len() != rows * n_blk * F::BLOCK_BYTES {
        return Err(GpuError::shape(
            what,
            format!(
                "{} bytes for {rows} rows of {k} {} values, want {}",
                bytes.len(),
                F::NAME,
                rows * n_blk * F::BLOCK_BYTES
            ),
        ));
    }
    let (qs, e) = planes::split_vecs(what, F::PLANES, n_blk, rows, bytes)?;
    Ok(Planes { qs, e })
}

// ------------------------------------------------------- NVFP4 dense gemv

/// Threads per block of the NVFP4 gemv: eight warps, a row each.
const NV_BLOCK: u32 = 256;
/// Rows a block computes: one per warp.
const NV_ROWS_PER_BLOCK: usize = NV_BLOCK as usize / 32;
/// Row pairs a block of the gate·up entry computes: four gate rows and the four up rows of the same
/// indices.
const NV_GATE_UP_ROWS: usize = NV_ROWS_PER_BLOCK / 2;

/// Rows a block of the tensor-core entries computes: one m16n8k32 tile ([`mma_tile`]).
const MMA_ROWS: usize = MMA_TILE_ROWS;
/// Warps a block of the tensor-core entries runs: warp `w` holds the gemv's lanes `4w .. 4w + 4`.
const MMA_WARPS: usize = NV_BLOCK as usize / 32;
/// The gemv's lanes each warp of [`mma_tile`] holds.
const MMA_LANES: usize = 32 / MMA_WARPS;
/// A lane's partials in [`mma_tile`]'s shared array (the shared tile's pitch).
const MMA_PITCH: usize = MMA_TILE_PITCH;
const _: () = assert!(MMA_WARPS * MMA_LANES == 32);

/// Rows a block of the W4A16 entries computes: one m16n8k16 tile a warp, the block's eight warps over
/// the K steps of its rows ([`w4a16_tile`]).
const W4_ROWS: usize = 16;
/// Values of K a warp of [`w4a16_tile`] takes a step: four 32-value units, one a lane of a quad.
const W4_STEP: usize = 128;
/// Columns a W4A16 launch takes: two n8 tiles.
pub const W4A16_COLS: usize = 16;
/// The W4A16 entries' partials in shared memory: eight warps, two n8 tiles, 32 lanes, four values.
const W4_PART: usize = 8 * 2 * 32 * 4;
/// What the W4A16 tile's weight values carry beyond their own: the code's BF16 form is its value times
/// 2^-126 (its three magnitude bits placed under the BF16 exponent), the scale's its UE4M3 value times
/// 2^118 (the most that keeps 448 inside BF16), so each product is the weight times 2^-8, which the
/// epilogue's multiply by `scale · 2^8` returns. [`ue4m3_half`] is half the scale, so it is lifted by
/// 2^119.
const W4_SCALE_LIFT: f32 = f32::from_bits((127 + 119) << 23);
/// The epilogue's lift: 2^8.
const W4_OUT_LIFT: f32 = 256.0;
/// A BF16 pair of negative zeros: a product plus it is the product, rounded once (`fma.rn.bf16x2` is
/// the BF16 pair multiply of every card from sm_80; `mul.rn.bf16x2` asks sm_90).
const W4_NEG_ZERO: u32 = 0x8000_8000;

// The entry's launch attributes spell the block as a literal.
const _: () = assert!(NV_BLOCK == 256);
// The gate·up entry pairs each gate warp with the up warp NV_GATE_UP_ROWS above it.
const _: () = assert!(NV_ROWS_PER_BLOCK == 2 * NV_GATE_UP_ROWS);

#[cuda_module]
mod nvfp4_kernels {
    use super::*;

    /// `y[c · n_rows + r] = scale · Σ` row `r` of an NVFP4 tensor in the card
    /// layout against q8_1 column `c < m` (token-major): one warp per row,
    /// eight rows per block, the lanes' partials ([`lane_partials`] under
    /// [`Nvfp4`]) summed by the warp butterfly, then one multiply by the
    /// tensor's scale. Every row below `n_rows` writes every column below
    /// `m`.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            qs.len() >= n_rows * 32 * n_sb,
            e.len() >= n_rows * 4 * n_sb,
            q.len() >= m * 256 * iters,
            d8.len() >= m * 2 * n_sb,
            4 * iters >= n_sb,
            m >= 1,
            m <= 8,
            y.len() >= m * n_rows
        )
    )]
    pub fn nvfp4_gemv(
        qs: &[u32],
        e: &[u32],
        q: &[u32],
        d8: &[f32],
        n_rows: u32,
        m: u32,
        n_sb: u32,
        iters: u32,
        scale: f32,
        mut y: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get() % NV_BLOCK as usize;
        let row = (thread::index_1d().get() / NV_BLOCK as usize) * NV_ROWS_PER_BLOCK + t / 32;
        let n_rows = n_rows as usize;
        if row >= n_rows {
            return;
        }
        // The launcher hands a plane of whole vectors (`k / 8` words a row,
        // a multiple of 32), so the view exists; the return is grid-uniform.
        let Some(qv) = as_vectors::<U32x4>(qs) else {
            return;
        };
        let lane = warp::lane_id() as usize;
        let (m, n_sb) = (m as usize, n_sb as usize);
        let mask = (1u32 << m) - 1;
        // SAFETY: n_units = 8·n_sb is a multiple of 4; row < n_rows, so the
        // row's 8·n_sb vectors and its 4·n_sb scale words (one a block, word
        // g >> 1 for unit g) are inside qs and e (the first two bounds); each
        // column c < m <= 8 has 256·iters >= 256·ceil(n_units/32) q words at
        // c·256·iters and 2·n_sb = n_units/4 scales at c·2·n_sb (the q, d8
        // and iters bounds); lane < 32; the repack took every scale byte.
        let f = unsafe {
            lane_partials::<8, Nvfp4, 2>(
                qv,
                e,
                row,
                8 * n_sb,
                q,
                d8,
                0,
                256 * iters as usize,
                0,
                2 * n_sb,
                mask,
                lane,
            )
        };
        macro_rules! col {
            ($c:literal) => {
                if $c < m {
                    let s = warp::reduce_sum_f32(f[$c]);
                    if lane == 0 {
                        // SAFETY: $c·n_rows + row < m·n_rows <= y.len() by
                        // the launch contract; lane 0 of the row's warp is
                        // its only writer.
                        unsafe { *y.get_unchecked_mut($c * n_rows + row) = s * scale };
                    }
                }
            };
        }
        col!(0);
        col!(1);
        col!(2);
        col!(3);
        col!(4);
        col!(5);
        col!(6);
        col!(7);
    }

    /// [`nvfp4_gemv`] at one column: `y[r] = scale · Σ` row `r` against q8_1 column 0, one warp per
    /// row, eight rows per block, the lane's units ascending ([`lane_partial_1col`], the weight
    /// loads of four units issued together) and the warp butterfly: every row's value is
    /// [`nvfp4_gemv`]'s at `m = 1`, bit for bit. The entry holds no column loop and no mask, so its
    /// registers are its one walk's and five blocks stay resident on an SM.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256, 5)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            qs.len() >= n_rows * 32 * n_sb,
            e.len() >= n_rows * 4 * n_sb,
            q.len() >= 256 * iters,
            d8.len() >= 2 * n_sb,
            4 * iters >= n_sb,
            y.len() >= n_rows
        )
    )]
    pub fn nvfp4_gemv1(
        qs: &[u32],
        e: &[u32],
        q: &[u32],
        d8: &[f32],
        n_rows: u32,
        n_sb: u32,
        iters: u32,
        scale: f32,
        mut y: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get() % NV_BLOCK as usize;
        let row = (thread::index_1d().get() / NV_BLOCK as usize) * NV_ROWS_PER_BLOCK + t / 32;
        let n_rows = n_rows as usize;
        if row >= n_rows {
            return;
        }
        // The launcher hands a plane of whole vectors (`k / 8` words a row,
        // a multiple of 32), so the view exists; the return is grid-uniform.
        let Some(qv) = as_vectors::<U32x4>(qs) else {
            return;
        };
        let _ = iters;
        // SAFETY: n_units = 8·n_sb is a multiple of 4; row < n_rows, so the row's 8·n_sb
        // vectors and its 4·n_sb scale words (one a block, word g >> 1 for unit g) are inside
        // qs and e (the first two bounds); the column has 256·iters >= 256·ceil(n_units/32) q
        // words (the iters bound) and 2·n_sb = n_units/4 scales (the d8 bound); lane < 32; the
        // repack took every scale byte.
        let f = unsafe {
            lane_partial_1col::<Nvfp4, 2>(
                qv,
                e,
                row,
                8 * n_sb as usize,
                q,
                d8,
                warp::lane_id() as usize,
            )
        };
        let s = warp::reduce_sum_f32(f);
        if warp::lane_id() == 0 {
            // SAFETY: row < n_rows <= y.len() by the launch contract; lane 0 of the row's warp
            // is its only writer.
            unsafe { *y.get_unchecked_mut(row) = s * scale };
        }
    }

    /// The dense feed-forward's first half at one column: `y[r] = silu(g_r) · u_r`, `g_r` and `u_r`
    /// the rows `r` of two NVFP4 tensors of one shape against q8_1 column 0, each a row's value
    /// [`nvfp4_gemv1`]'s (times its tensor's scale, one rounding), joined by `silu_mul` the way
    /// the `swiglu` entry joins two buffers. A block is eight warps: four gate rows and the four up
    /// rows of the same indices, so the two matrices stream in one launch and the products meet in
    /// shared memory.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256, 5)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            gqs.len() >= n_rows * 32 * n_sb,
            ge.len() >= n_rows * 4 * n_sb,
            uqs.len() >= n_rows * 32 * n_sb,
            ue.len() >= n_rows * 4 * n_sb,
            q.len() >= 256 * iters,
            d8.len() >= 2 * n_sb,
            4 * iters >= n_sb,
            y.len() >= n_rows
        )
    )]
    pub fn nvfp4_gate_up_silu(
        gqs: &[u32],
        ge: &[u32],
        uqs: &[u32],
        ue: &[u32],
        q: &[u32],
        d8: &[f32],
        n_rows: u32,
        n_sb: u32,
        iters: u32,
        gate_scale: f32,
        up_scale: f32,
        mut y: DisjointSlice<f32>,
    ) {
        static mut PAIR: SharedArray<f32, NV_ROWS_PER_BLOCK> = SharedArray::UNINIT;

        let tid = thread::threadIdx_x() as usize;
        let warp_id = tid / 32;
        let lane = warp::lane_id() as usize;
        let n_rows = n_rows as usize;
        let row = thread::blockIdx_x() as usize * NV_GATE_UP_ROWS + (warp_id % NV_GATE_UP_ROWS);
        let up = warp_id >= NV_GATE_UP_ROWS;
        // The planes are whole vectors by the launcher's check; the view is grid-uniform.
        let (Some(gv), Some(uv)) = (as_vectors::<U32x4>(gqs), as_vectors::<U32x4>(uqs)) else {
            return;
        };
        let (qv, ew, scale) = if up {
            (uv, ue, up_scale)
        } else {
            (gv, ge, gate_scale)
        };
        let _ = iters;
        // A row past `n_rows` contributes an exact zero and its value is never written.
        let f = if row < n_rows {
            // SAFETY: as `nvfp4_gemv1`'s, the warp's plane pair chosen by `up` (both bounded alike
            // by the launch contract) and row < n_rows checked here.
            unsafe { lane_partial_1col::<Nvfp4, 2>(qv, ew, row, 8 * n_sb as usize, q, d8, lane) }
        } else {
            0.0
        };
        let s = warp::reduce_sum_f32(f);
        // SAFETY: PAIR is this block's own shared allocation; the raw form is the only way to
        // reach it without a reference to a `static mut`. Slot warp_id < NV_ROWS_PER_BLOCK, one lane a
        // warp writes it, and the barrier orders it before the reads.
        let pair = unsafe { SharedArray::as_raw_mut_ptr(&raw mut PAIR) };
        if lane == 0 {
            // SAFETY: warp_id < NV_ROWS_PER_BLOCK is inside the array.
            unsafe { *pair.add(warp_id) = mul_rn_f32(s, scale) };
        }
        thread::sync_threads();
        if tid < NV_GATE_UP_ROWS {
            let r = thread::blockIdx_x() as usize * NV_GATE_UP_ROWS + tid;
            if r < n_rows {
                // SAFETY: slots tid and tid + NV_GATE_UP_ROWS are below NV_ROWS_PER_BLOCK and were written before the
                // barrier; r < n_rows <= y.len() by the launch contract, and thread tid of this
                // block is its row's only writer.
                unsafe {
                    *y.get_unchecked_mut(r) =
                        silu_mul(*pair.add(tid), *pair.add(tid + NV_GATE_UP_ROWS));
                }
            }
        }
    }

    /// Four NVFP4 tensors of one input width against one q8_1 column, in one launch: the blocks
    /// `[0, ceil(n0/8))` run tensor 0's rows, the next `ceil(n1/8)` tensor 1's, and so on, each warp
    /// one row exactly as [`nvfp4_gemv1`] runs it ([`lane_partial_1col`], the butterfly, one multiply
    /// by that tensor's scale): every row of every tensor is [`nvfp4_gemv1`]'s value, bit for bit.
    /// The four share the column, so the activation is read once a block and the small tensors'
    /// blocks ride in the big ones' waves instead of paying a launch's ramp and tail of their own.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256, 5)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            qs0.len() >= n0 * 32 * n_sb,
            e0.len() >= n0 * 4 * n_sb,
            y0.len() >= n0,
            qs1.len() >= n1 * 32 * n_sb,
            e1.len() >= n1 * 4 * n_sb,
            y1.len() >= n1,
            qs2.len() >= n2 * 32 * n_sb,
            e2.len() >= n2 * 4 * n_sb,
            y2.len() >= n2,
            qs3.len() >= n3 * 32 * n_sb,
            e3.len() >= n3 * 4 * n_sb,
            y3.len() >= n3,
            q.len() >= 256 * iters,
            d8.len() >= 2 * n_sb,
            4 * iters >= n_sb
        )
    )]
    pub fn nvfp4_gemv1_quad(
        qs0: &[u32],
        e0: &[u32],
        qs1: &[u32],
        e1: &[u32],
        qs2: &[u32],
        e2: &[u32],
        qs3: &[u32],
        e3: &[u32],
        q: &[u32],
        d8: &[f32],
        n0: u32,
        n1: u32,
        n2: u32,
        n3: u32,
        n_sb: u32,
        iters: u32,
        s0: f32,
        s1: f32,
        s2: f32,
        s3: f32,
        mut y0: DisjointSlice<f32>,
        mut y1: DisjointSlice<f32>,
        mut y2: DisjointSlice<f32>,
        mut y3: DisjointSlice<f32>,
    ) {
        let tid = thread::threadIdx_x() as usize;
        let (n0, n1, n2, n3) = (n0 as usize, n1 as usize, n2 as usize, n3 as usize);
        let (b0, b1, b2) = (
            n0.div_ceil(NV_ROWS_PER_BLOCK),
            n1.div_ceil(NV_ROWS_PER_BLOCK),
            n2.div_ceil(NV_ROWS_PER_BLOCK),
        );
        let block = thread::blockIdx_x() as usize;
        // The tensor this block runs and the block's index inside it: grid-uniform.
        let (which, rb) = if block < b0 {
            (0u32, block)
        } else if block < b0 + b1 {
            (1, block - b0)
        } else if block < b0 + b1 + b2 {
            (2, block - b0 - b1)
        } else {
            (3, block - b0 - b1 - b2)
        };
        let row = rb * NV_ROWS_PER_BLOCK + tid / 32;
        let n_rows = match which {
            0 => n0,
            1 => n1,
            2 => n2,
            _ => n3,
        };
        if row >= n_rows {
            return;
        }
        // The planes are whole vectors by the launcher's check; the views are grid-uniform.
        let (Some(v0), Some(v1), Some(v2), Some(v3)) = (
            as_vectors::<U32x4>(qs0),
            as_vectors::<U32x4>(qs1),
            as_vectors::<U32x4>(qs2),
            as_vectors::<U32x4>(qs3),
        ) else {
            return;
        };
        let (qv, ew) = match which {
            0 => (v0, e0),
            1 => (v1, e1),
            2 => (v2, e2),
            _ => (v3, e3),
        };
        let _ = iters;
        // SAFETY: as `nvfp4_gemv1`'s, the plane pair chosen by `which` (each bounded by the
        // launch contract at its own row count) and row < that count checked above.
        let f = unsafe {
            lane_partial_1col::<Nvfp4, 2>(
                qv,
                ew,
                row,
                8 * n_sb as usize,
                q,
                d8,
                warp::lane_id() as usize,
            )
        };
        let s = warp::reduce_sum_f32(f);
        if warp::lane_id() == 0 {
            // SAFETY: row < the tensor's row count <= its y's length by the launch contract;
            // lane 0 of the row's warp is its only writer.
            unsafe {
                match which {
                    0 => *y0.get_unchecked_mut(row) = s * s0,
                    1 => *y1.get_unchecked_mut(row) = s * s1,
                    2 => *y2.get_unchecked_mut(row) = s * s2,
                    _ => *y3.get_unchecked_mut(row) = s * s3,
                }
            }
        }
    }

    /// Rows `row0 .. row0 + 16` of one NVFP4 tensor against the `m` (1..=8) q8_1 columns on the tensor
    /// cores, each value [`nvfp4_gemv`]'s bit for bit, written token-major (`y[c · n_rows + r]`).
    ///
    /// The gemv's lane `L` folds units `L, L + 32, …` of a row, each sub-block's exact i32 sum
    /// scaled by its `d_s` and folded by one fused multiply-add with `d_x` ([`Nvfp4::fma`]), and the
    /// warp butterfly sums the 32 lanes. Here warp `w` of the block folds the units of lanes `4w ..
    /// 4w + 4` in the same order, one partial a (lane, row, column), with the exact sums from the
    /// tensor cores: a unit is one m16n8k32 product of its 32 values — lane `(g, t)` of the fragment
    /// holds code word `t` of rows `g` and `g + 8`, its low nibbles at `k = 4t ..`, its high at `k = 16
    /// + 4t ..`, and the column words those values meet — run twice, once with the second
    /// sub-block's words (lanes `t >= 2`) zeroed and once with the first's, so each product is one
    /// sub-block's sum, exact (`|s| <= 16 · 12 · 127`). The partials meet in shared memory, and a
    /// warp's 32 lanes take one value's 32 partials through the same butterfly, lane 0 writing it
    /// times `scale`.
    ///
    /// # Safety
    ///
    /// `part` is this block's shared array of `32 · MMA_PITCH` values, and every thread of the block
    /// calls this with the same `row0`; `n_sb` is the rows' 256-value blocks, `qs` holds `n_rows · 32
    /// · n_sb` words and `e` `n_rows · 4 · n_sb`; every column `c < m <= 8` has `256 · iters >= 256 ·
    /// ceil(8 n_sb / 32)` words of `q` at `c · 256 · iters` and `2 n_sb` scales of `d8` at `c · 2 ·
    /// n_sb`; `y` holds `m · n_rows` values, of which this block writes those of its rows; the repack
    /// took every scale byte.
    #[allow(
        clippy::too_many_arguments,
        reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
    )]
    #[inline(always)]
    unsafe fn mma_tile(
        (qs, e, n_rows, row0): (&[u32], &[u32], usize, usize),
        q: &[u32],
        d8: &[f32],
        (m, n_sb, iters): (usize, usize, usize),
        scale: f32,
        part: *mut f32,
        y: &mut DisjointSlice<f32>,
    ) {
        let tid = thread::threadIdx_x() as usize;
        let (w, lane) = (tid / 32, tid % 32);
        let (g, t) = (lane >> 2, lane & 3);
        let n_units = 8 * n_sb;
        let (q_col, d_col) = (256 * iters, 2 * n_sb);
        let (ra, rb) = (row0 + g, row0 + g + 8);
        let (oka, okb) = (ra < n_rows, rb < n_rows);
        // The fragment's columns of this lane; the column fragment's column is `g`.
        let (c0, c1) = (2 * t, 2 * t + 1);
        // Code word `t` of a unit holds value-order words `w_lo` (its low nibbles) and `w_lo + 2` (its
        // high): 0 and 2, 1 and 3, 4 and 6, 5 and 7; words 0 and 1 are the first sub-block's.
        let w_lo = (t & 1) + 4 * (t >> 1);
        let first = t < 2;
        let zero = [0u32; 4];
        let (mut acc0, mut acc1, mut acc2, mut acc3) =
            ([0.0f32; 4], [0.0f32; 4], [0.0f32; 4], [0.0f32; 4]);
        // Rows past n_rows read row0's words (their products are never written).
        let (ra_l, rb_l) = (if oka { ra } else { row0 }, if okb { rb } else { row0 });
        // A step's weight words: code word `t` of units u0 .. u0 + 4 of rows g and g + 8, and their
        // two scale words a row (units u0, u0 + 1 share one, u0 + 2, u0 + 3 the next).
        let load = |u0: usize| -> ([u32; 4], [u32; 4], [u32; 2], [u32; 2]) {
            if u0 >= n_units {
                return ([0; 4], [0; 4], [0; 2], [0; 2]);
            }
            let (ia, ib) = (ra_l * n_units + u0, rb_l * n_units + u0);
            // SAFETY: rows ra_l, rb_l < n_rows and u0 + 3 < n_units (n_units a multiple of 8, u0 of
            // 4), so words 4 (i + 3) + t < 4 · n_rows · n_units <= qs.len() and scale words (i + 2)
            // >> 1 inside e (this fn's contract).
            unsafe {
                (
                    [
                        *qs.get_unchecked(4 * ia + t),
                        *qs.get_unchecked(4 * (ia + 1) + t),
                        *qs.get_unchecked(4 * (ia + 2) + t),
                        *qs.get_unchecked(4 * (ia + 3) + t),
                    ],
                    [
                        *qs.get_unchecked(4 * ib + t),
                        *qs.get_unchecked(4 * (ib + 1) + t),
                        *qs.get_unchecked(4 * (ib + 2) + t),
                        *qs.get_unchecked(4 * (ib + 3) + t),
                    ],
                    [*e.get_unchecked(ia >> 1), *e.get_unchecked((ia + 2) >> 1)],
                    [*e.get_unchecked(ib >> 1), *e.get_unchecked((ib + 2) >> 1)],
                )
            }
        };
        let mut u0 = MMA_LANES * w;
        // The step's weight words are loaded one step ahead, so a warp keeps the next step's words in
        // flight while its tensor cores take this one's.
        let mut cur = load(u0);
        // n_units is a multiple of 8 and u0 of 4: a step's four units are inside the row or past it.
        while u0 < n_units {
            let nxt = load(u0 + 32);
            let (wa4, wb4, ea2, eb2) = cur;
            let blk = u0 >> 2;
            let slot0 = 256 * (u0 >> 5) + (u0 & 31);
            // SAFETY: c < m columns have 2 n_sb scales at c · d_col, blk < 2 n_sb; column g < m has
            // the units' words slot + 32 i (i < 8) inside its 256 · iters words (this fn's contract).
            let (dx0, dx1, bq) = unsafe {
                (
                    if c0 < m {
                        *d8.get_unchecked(c0 * d_col + blk)
                    } else {
                        0.0
                    },
                    if c1 < m {
                        *d8.get_unchecked(c1 * d_col + blk)
                    } else {
                        0.0
                    },
                    if g < m {
                        let at = g * q_col + slot0;
                        [
                            *q.get_unchecked(at + 32 * w_lo),
                            *q.get_unchecked(at + 32 * (w_lo + 2)),
                            *q.get_unchecked(at + 1 + 32 * w_lo),
                            *q.get_unchecked(at + 1 + 32 * (w_lo + 2)),
                            *q.get_unchecked(at + 2 + 32 * w_lo),
                            *q.get_unchecked(at + 2 + 32 * (w_lo + 2)),
                            *q.get_unchecked(at + 3 + 32 * w_lo),
                            *q.get_unchecked(at + 3 + 32 * (w_lo + 2)),
                        ]
                    } else {
                        [0; 8]
                    },
                )
            };
            macro_rules! unit {
                ($qi:literal, $acc:ident) => {{
                    let (wa, wb) = (wa4[$qi], wb4[$qi]);
                    let (ea, eb) = (ea2[$qi >> 1], eb2[$qi >> 1]);
                    let (b0, b1) = (bq[2 * $qi], bq[2 * $qi + 1]);
                    let (la, ha) = table16_word(wa, E2M1);
                    let (lb, hb) = table16_word(wb, E2M1);
                    let frag = [la, lb, ha, hb];
                    let s0 = mma_s8_16x8x32(if first { frag } else { zero }, [b0, b1]);
                    let s1 = mma_s8_16x8x32(if first { zero } else { frag }, [b0, b1]);
                    let sh = 16 * ($qi & 1) as u32;
                    let (da0, da1) = (
                        ue4m3_half((ea >> sh) & 0xff),
                        ue4m3_half((ea >> (sh + 8)) & 0xff),
                    );
                    let (db0, db1) = (
                        ue4m3_half((eb >> sh) & 0xff),
                        ue4m3_half((eb >> (sh + 8)) & 0xff),
                    );
                    $acc[0] = (da0 * s0[0] as f32).mul_add(dx0, $acc[0]);
                    $acc[1] = (da0 * s0[1] as f32).mul_add(dx1, $acc[1]);
                    $acc[2] = (db0 * s0[2] as f32).mul_add(dx0, $acc[2]);
                    $acc[3] = (db0 * s0[3] as f32).mul_add(dx1, $acc[3]);
                    $acc[0] = (da1 * s1[0] as f32).mul_add(dx0, $acc[0]);
                    $acc[1] = (da1 * s1[1] as f32).mul_add(dx1, $acc[1]);
                    $acc[2] = (db1 * s1[2] as f32).mul_add(dx0, $acc[2]);
                    $acc[3] = (db1 * s1[3] as f32).mul_add(dx1, $acc[3]);
                }};
            }
            unit!(0, acc0);
            unit!(1, acc1);
            unit!(2, acc2);
            unit!(3, acc3);
            cur = nxt;
            u0 += 32;
        }
        // SAFETY: part holds 32 · MMA_PITCH values (this fn's contract); lane l = 4w + i writes its
        // row's values g · 8 + c and (g + 8) · 8 + c, c < 8, inside its MMA_PITCH, one writer each.
        unsafe {
            macro_rules! store {
                ($qi:literal, $acc:ident) => {{
                    let at = part.add((MMA_LANES * w + $qi) * MMA_PITCH);
                    *at.add(g * 8 + c0) = $acc[0];
                    *at.add(g * 8 + c1) = $acc[1];
                    *at.add((g + 8) * 8 + c0) = $acc[2];
                    *at.add((g + 8) * 8 + c1) = $acc[3];
                }};
            }
            store!(0, acc0);
            store!(1, acc1);
            store!(2, acc2);
            store!(3, acc3);
        }
        thread::sync_threads();
        // Warp w sums the tile's values w · 16 .. w · 16 + 16 (row v / 8, column v % 8).
        let per = MMA_ROWS * 8 / MMA_WARPS;
        let mut i = 0;
        while i < per {
            let v = w * per + i;
            let (r, c) = (v / 8, v % 8);
            // SAFETY: lane < 32 and v < MMA_ROWS · 8 < MMA_PITCH, written before the barrier.
            let s = warp::reduce_sum_f32(unsafe { *part.add(lane * MMA_PITCH + v) });
            if lane == 0 && c < m && row0 + r < n_rows {
                // SAFETY: c < m and row0 + r < n_rows, so c · n_rows + row0 + r < m · n_rows <= y.len();
                // lane 0 of this warp is the value's only writer.
                unsafe { *y.get_unchecked_mut(c * n_rows + row0 + r) = s * scale };
            }
            i += 1;
        }
    }

    /// [`nvfp4_gemv`] on the tensor cores: 16 rows a block ([`mma_tile`]), every value bit for bit,
    /// at 1 to 8 columns. The weight is read once for every column, and the columns' words once for
    /// the block's 16 rows, where the column-loop entry has each of its eight rows' lanes reload them.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            qs.len() >= n_rows * 32 * n_sb,
            e.len() >= n_rows * 4 * n_sb,
            q.len() >= m * 256 * iters,
            d8.len() >= m * 2 * n_sb,
            4 * iters >= n_sb,
            m >= 1,
            m <= 8,
            y.len() >= m * n_rows
        )
    )]
    pub fn nvfp4_gemv_mma(
        qs: &[u32],
        e: &[u32],
        q: &[u32],
        d8: &[f32],
        n_rows: u32,
        m: u32,
        n_sb: u32,
        iters: u32,
        scale: f32,
        mut y: DisjointSlice<f32>,
    ) {
        static mut PART: SharedArray<f32, { 32 * MMA_PITCH }> = SharedArray::UNINIT;
        // SAFETY: PART is this block's own shared allocation; the raw form reaches it without a
        // reference to a `static mut`.
        let part = unsafe { SharedArray::as_raw_mut_ptr(&raw mut PART) };
        let row0 = thread::blockIdx_x() as usize * MMA_ROWS;
        // SAFETY: the launch contract is mma_tile's for one tensor; every thread of the block
        // calls it with the block's row0.
        unsafe {
            mma_tile(
                (qs, e, n_rows as usize, row0),
                q,
                d8,
                (m as usize, n_sb as usize, iters as usize),
                scale,
                part,
                &mut y,
            );
        }
    }

    /// [`nvfp4_gemv_mma`] over four tensors of one input width in one launch, as
    /// [`nvfp4_gemv1_quad`] lays them: the blocks `[0, ceil(n0/16))` run tensor 0's rows, the next
    /// `ceil(n1/16)` tensor 1's, and so on; every value of every tensor is [`nvfp4_gemv`]'s at the
    /// same columns, bit for bit.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            qs0.len() >= n0 * 32 * n_sb,
            e0.len() >= n0 * 4 * n_sb,
            y0.len() >= m * n0,
            qs1.len() >= n1 * 32 * n_sb,
            e1.len() >= n1 * 4 * n_sb,
            y1.len() >= m * n1,
            qs2.len() >= n2 * 32 * n_sb,
            e2.len() >= n2 * 4 * n_sb,
            y2.len() >= m * n2,
            qs3.len() >= n3 * 32 * n_sb,
            e3.len() >= n3 * 4 * n_sb,
            y3.len() >= m * n3,
            q.len() >= m * 256 * iters,
            d8.len() >= m * 2 * n_sb,
            4 * iters >= n_sb,
            m >= 1,
            m <= 8
        )
    )]
    pub fn nvfp4_gemv_mma_quad(
        qs0: &[u32],
        e0: &[u32],
        qs1: &[u32],
        e1: &[u32],
        qs2: &[u32],
        e2: &[u32],
        qs3: &[u32],
        e3: &[u32],
        q: &[u32],
        d8: &[f32],
        n0: u32,
        n1: u32,
        n2: u32,
        n3: u32,
        m: u32,
        n_sb: u32,
        iters: u32,
        s0: f32,
        s1: f32,
        s2: f32,
        s3: f32,
        mut y0: DisjointSlice<f32>,
        mut y1: DisjointSlice<f32>,
        mut y2: DisjointSlice<f32>,
        mut y3: DisjointSlice<f32>,
    ) {
        static mut PART: SharedArray<f32, { 32 * MMA_PITCH }> = SharedArray::UNINIT;
        // SAFETY: as nvfp4_gemv_mma's.
        let part = unsafe { SharedArray::as_raw_mut_ptr(&raw mut PART) };
        let (n0, n1, n2, n3) = (n0 as usize, n1 as usize, n2 as usize, n3 as usize);
        let (b0, b1, b2) = (
            n0.div_ceil(MMA_ROWS),
            n1.div_ceil(MMA_ROWS),
            n2.div_ceil(MMA_ROWS),
        );
        let block = thread::blockIdx_x() as usize;
        let cols = (m as usize, n_sb as usize, iters as usize);
        // The tensor this block runs and its first row: block-uniform.
        // SAFETY: the launch contract is mma_tile's for the tensor each arm names; every thread of
        // the block takes the same arm with the same row0.
        unsafe {
            if block < b0 {
                mma_tile(
                    (qs0, e0, n0, block * MMA_ROWS),
                    q,
                    d8,
                    cols,
                    s0,
                    part,
                    &mut y0,
                );
            } else if block < b0 + b1 {
                mma_tile(
                    (qs1, e1, n1, (block - b0) * MMA_ROWS),
                    q,
                    d8,
                    cols,
                    s1,
                    part,
                    &mut y1,
                );
            } else if block < b0 + b1 + b2 {
                mma_tile(
                    (qs2, e2, n2, (block - b0 - b1) * MMA_ROWS),
                    q,
                    d8,
                    cols,
                    s2,
                    part,
                    &mut y2,
                );
            } else {
                mma_tile(
                    (qs3, e3, n3, (block - b0 - b1 - b2) * MMA_ROWS),
                    q,
                    d8,
                    cols,
                    s3,
                    part,
                    &mut y3,
                );
            }
        }
    }

    /// The words of BF16 pairs [`bf16_pairs`] wrote into f32 storage.
    #[inline(always)]
    fn bf16_words(xb: &[f32]) -> &[u32] {
        // SAFETY: u32 and f32 have one size and alignment, and every bit pattern is a u32.
        unsafe { core::slice::from_raw_parts(xb.as_ptr().cast::<u32>(), xb.len()) }
    }

    /// The two BF16 pairs of halfword `h` of code word `word`: its low byte holds values `b` and `b + 8`
    /// of a sub-block (low nibble first), its high byte `b + 1` and `b + 9`, and the pairs are `(b, b +
    /// 1)` and `(b + 8, b + 9)`, each value its E2M1 code times 2^-126 ([`W4_SCALE_LIFT`]): the sign
    /// to bit 15 and the three magnitude bits under the exponent, which for the code 1 (0.5) is BF16's
    /// smallest subnormal times 2^126 as well.
    #[inline(always)]
    fn w4_pairs(word: u32, h: u32) -> (u32, u32) {
        // Byte 2h to byte 0, byte 2h + 1 to byte 2, zeros between (selector nibble 4 is `b`'s byte 0).
        let v = prmt(word, 0, 0x4140 + 0x0202 * h);
        (
            ((v & 0x0007_0007) << 6) | ((v & 0x0008_0008) << 12),
            ((v & 0x0070_0070) << 2) | ((v & 0x0080_0080) << 8),
        )
    }

    /// The BF16 pair of a UE4M3 scale byte lifted by 2^118 ([`W4_SCALE_LIFT`]), exact.
    #[inline(always)]
    fn w4_scale(byte: u32) -> u32 {
        let s = ue4m3_half(byte) * W4_SCALE_LIFT;
        cvt_bf16x2_f32(s, s)
    }

    /// Rows `row0 .. row0 + 16` of one NVFP4 tensor against the `m` (1..=16) BF16 columns `xb`
    /// (W4A16): each weight value decoded exactly to BF16 (its code and its sub-block's scale), the
    /// products on the BF16 tensor cores into f32, `y[c · n_rows + r]` (token-major) the sum times
    /// `scale`. Not the gemv's rule: a served arm, its rounding the columns' BF16 and the tensor
    /// cores' order.
    ///
    /// Warp `w` takes K steps `w, w + 8, …` of [`W4_STEP`] values. Lane `(g, t)` of a step loads
    /// unit `4s + t` (its four code words, 32 values) of rows `g` and `g + 8` and the same unit of
    /// column `g` (and `g + 8`), and its eight m16n8k16 products each take one halfword of a code
    /// word: the K slots `2t, 2t + 1, 2t + 8, 2t + 9` of a product are values `b, b + 1, b + 8, b +
    /// 9` of one sub-block of the lane's own unit, for the weight's rows and the column's alike, so
    /// every lane's slots meet the same K and each value of K is taken once. A product's weight
    /// fragment is decoded once and serves both column tiles; the columns are read a sub-block (two
    /// vectors) at a time. The warps' partials meet in shared memory and every thread sums one
    /// value's eight in warp order.
    ///
    /// # Safety
    ///
    /// `part` is this block's shared array of [`W4_PART`] values and every thread of the block calls
    /// this with the same `row0`; `qs` holds `n_rows · n_units` vectors (one 32-value unit each) and
    /// `e` `n_rows · n_units / 2` words, `n_units` a multiple of 4; `xb` holds `m` columns of
    /// `n_units · 4` vectors (eight BF16 values each); `y` holds `m · n_rows` values, of which this
    /// Reduce the warp partials of `w4a16_accum` for one NVFP4 matrix in shared memory `part`,
    /// returning thread `tid`'s scaled cell `(row0 + rl, c)` (0.0 for threads outside the active
    /// tile). `sync_threads()` completes before reading `part`; the caller must synchronize again
    /// before reusing `part`.
    ///
    /// # Safety
    ///
    /// `part` is this block's shared array of [`W4_PART`] floats and every thread of the block
    /// calls this with the same `row0`; `qs` holds `n_rows · n_units` vectors and `e` holds
    /// `n_rows · n_units / 2` words (`n_units` a multiple of 4); `xb` holds `m` (`1..=16`) columns
    /// of `4 · n_units` vectors.
    #[inline(always)]
    unsafe fn w4a16_reduce(
        (qs, e, n_rows, row0): (&[U32x4], &[u32], usize, usize),
        xb: &[U32x4],
        (m, n_units): (usize, usize),
        scale: f32,
        part: *mut f32,
    ) -> f32 {
        let tid = thread::threadIdx_x() as usize;
        let (w, lane) = (tid / 32, tid % 32);
        let (g, t) = (lane >> 2, lane & 3);
        let steps = n_units / 4;
        let col_vecs = 4 * n_units;
        let tiles = if m > 8 { 2 } else { 1 };
        // Rows past n_rows read row0's words, columns past m column 0's (never written).
        let (ra, rb) = (row0 + g, row0 + g + 8);
        let ra = if ra < n_rows { ra } else { row0 };
        let rb = if rb < n_rows { rb } else { row0 };
        let (c0, c1) = (if g < m { g } else { 0 }, if g + 8 < m { g + 8 } else { 0 });
        // The unit's scale bytes: 2 (u & 1) and 2 (u & 1) + 1 of its block's word, u & 1 = t & 1.
        let sh = 16 * (t & 1) as u32;
        let (mut acc0, mut acc1) = ([0.0f32; 4], [0.0f32; 4]);
        // The walk over the warp's steps, `$two` whether the second column tile runs.
        macro_rules! walk {
            ($two:literal) => {{
                let mut s = w;
                while s < steps {
                    let u = 4 * s + t;
                    let (ia, ib) = (ra * n_units + u, rb * n_units + u);
                    // SAFETY: ra, rb < n_rows and u < n_units, so ia, ib < qs.len() and ia >> 1,
                    // ib >> 1 < e.len() (this fn's contract).
                    let (wa, wb, ea, eb) = unsafe {
                        (
                            qs.get_unchecked(ia).0,
                            qs.get_unchecked(ib).0,
                            *e.get_unchecked(ia >> 1),
                            *e.get_unchecked(ib >> 1),
                        )
                    };
                    // Sub-block `$sub`'s four products: its scales, its two column vectors a tile.
                    macro_rules! sub {
                        ($sub:literal) => {{
                            let sa = w4_scale((ea >> (sh + 8 * $sub)) & 0xff);
                            let sb = w4_scale((eb >> (sh + 8 * $sub)) & 0xff);
                            let column = |c: usize| {
                                let at = c * col_vecs + 4 * u + 2 * $sub;
                                // SAFETY: the column is below m, of col_vecs vectors, and 4u + 3 <
                                // 4 n_units = col_vecs (this fn's contract).
                                unsafe { [xb.get_unchecked(at).0, xb.get_unchecked(at + 1).0] }
                            };
                            let x0 = column(c0);
                            let x1 = if $two { column(c1) } else { x0 };
                            macro_rules! product {
                                ($j:literal) => {{
                                    // Code word 2 $sub + $j / 2, its halfword $j % 2: values b (= 4
                                    // ($j / 2) + 2 h) and b + 1 of the sub-block, and b + 8, b + 9,
                                    // whose column words are $j of the sub-block's two vectors.
                                    const WORD: usize = 2 * $sub + $j / 2;
                                    const H: u32 = $j % 2;
                                    let (alo, ahi) = w4_pairs(wa[WORD], H);
                                    let (blo, bhi) = w4_pairs(wb[WORD], H);
                                    let a = [
                                        fma_bf16x2(alo, sa, W4_NEG_ZERO),
                                        fma_bf16x2(blo, sb, W4_NEG_ZERO),
                                        fma_bf16x2(ahi, sa, W4_NEG_ZERO),
                                        fma_bf16x2(bhi, sb, W4_NEG_ZERO),
                                    ];
                                    // SAFETY: every lane of the warp runs this product with its
                                    // own fragments.
                                    acc0 = unsafe {
                                        mma_m16n8k16_f32_bf16(acc0, a, [x0[0][$j], x0[1][$j]])
                                    };
                                    if $two {
                                        // SAFETY: every lane of the warp runs the second column
                                        // tile's product with its own fragments.
                                        acc1 = unsafe {
                                            mma_m16n8k16_f32_bf16(acc1, a, [x1[0][$j], x1[1][$j]])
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
                    sub!(0);
                    sub!(1);
                    s += 8;
                }
            }};
        }
        if tiles > 1 {
            walk!(true);
        } else {
            walk!(false);
        }
        // SAFETY: part holds W4_PART values (this fn's contract); warp w, tile nt, lane and value i
        // index a distinct slot, one writer each.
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
        // Thread (nt, lane, i) sums its value over the warps: row g + 8 (i >> 1), column 8 nt + 2 t
        // + (i & 1) of the fragment lane names.
        let (nt, i) = (tid >> 7, tid & 3);
        let (fg, ft) = ((tid >> 4) & 7, (tid >> 2) & 3);
        let (r, c) = (row0 + fg + 8 * (i >> 1), 8 * nt + 2 * ft + (i & 1));
        if nt < tiles && c < m && r < n_rows {
            let mut sum = 0.0f32;
            let mut v = 0;
            while v < 8 {
                // SAFETY: (v · 2 + nt) · 128 + (tid & 127) < W4_PART, written before the barrier.
                sum += unsafe { *part.add((v * 2 + nt) * 128 + (tid & 127)) };
                v += 1;
            }
            mul_rn_f32(sum, scale)
        } else {
            0.0f32
        }
    }

    /// Store thread `tid`'s reduced value into `y` (`ROW_MAJOR` = `y[r * m + c]`, else token-major
    /// `y[c * n_rows + r]`).
    ///
    /// # Safety
    ///
    /// `y.len() >= m * n_rows` and `1 <= m <= 16`.
    #[inline(always)]
    unsafe fn w4a16_store<const ROW_MAJOR: bool>(
        val: f32,
        (n_rows, row0, m): (usize, usize, usize),
        y: &mut DisjointSlice<f32>,
    ) {
        let tid = thread::threadIdx_x() as usize;
        let tiles = if m > 8 { 2 } else { 1 };
        let (nt, i) = (tid >> 7, tid & 3);
        let (fg, ft) = ((tid >> 4) & 7, (tid >> 2) & 3);
        let (r, c) = (row0 + fg + 8 * (i >> 1), 8 * nt + 2 * ft + (i & 1));
        if nt < tiles && c < m && r < n_rows {
            let dst = if ROW_MAJOR { r * m + c } else { c * n_rows + r };
            // SAFETY: c < m and r < n_rows, so dst < m · n_rows <= y.len() (this fn's contract);
            // each active thread owns a distinct (r, c) cell.
            unsafe { *y.get_unchecked_mut(dst) = val };
        }
    }

    /// Apply gated activation `act` to each thread's `(g_val, u_val)` pair for rows `row0..row0+16`,
    /// stage in shared `act_buf`, and pack adjacent even/odd rows into BF16 pairs in `out`
    /// (`out[c * (n_rows / 2) + (row0 / 2 + pair)]`).
    ///
    /// # Safety
    ///
    /// `act_buf` is this block's shared array of `W4_ROWS * W4A16_COLS` floats; `n_rows` is even;
    /// `row0` is a multiple of `W4_ROWS`; `1 <= m <= 16`; `out.len() >= m * (n_rows / 2)`.
    #[inline(always)]
    unsafe fn w4a16_gate_up_pack(
        (g_val, u_val): (f32, f32),
        (n_rows, row0, m): (usize, usize, usize),
        (act, limit, fault): (u32, f32, FaultSink),
        act_buf: *mut f32,
        out: &mut DisjointSlice<f32>,
    ) {
        let tid = thread::threadIdx_x() as usize;
        let tiles = if m > 8 { 2 } else { 1 };
        let (nt, i) = (tid >> 7, tid & 3);
        let (fg, ft) = ((tid >> 4) & 7, (tid >> 2) & 3);
        let rl = fg + 8 * (i >> 1);
        let c = 8 * nt + 2 * ft + (i & 1);
        if nt < tiles && c < m && row0 + rl < n_rows {
            let v = crate::kquant::act::apply_checked(act, limit, g_val, u_val, fault);
            // SAFETY: c < 16 and rl < 16 => c * W4_ROWS + rl < 256 = act_buf len; each active
            // thread owns a distinct (c, rl) slot.
            unsafe { *act_buf.add(c * W4_ROWS + rl) = v };
        }
        thread::sync_threads();
        if tid < (W4_ROWS * W4A16_COLS) / 2 {
            let c = tid >> 3;
            let pair = tid & 7;
            if c < m && row0 + 2 * pair + 1 < n_rows {
                // SAFETY: c < m <= 16 and 2*pair + 1 < W4_ROWS, so both act_buf reads are inside
                // the 256-slot array and were written before the barrier; n_rows is even and
                // row0 + 2*pair + 1 < n_rows => (row0 >> 1) + pair < n_rows / 2, so
                // c * (n_rows >> 1) + (row0 >> 1) + pair < m * (n_rows / 2) <= out.len().
                unsafe {
                    let a = *act_buf.add(c * W4_ROWS + 2 * pair);
                    let b = *act_buf.add(c * W4_ROWS + 2 * pair + 1);
                    let dst = c * (n_rows >> 1) + (row0 >> 1) + pair;
                    *out.get_unchecked_mut(dst) = f32::from_bits(cvt_bf16x2_f32(a, b));
                }
            }
        }
    }

    /// block writes those of its rows; `1 <= m <= 16`.
    #[inline(always)]
    unsafe fn w4a16_tile<const ROW_MAJOR: bool>(
        (qs, e, n_rows, row0): (&[U32x4], &[u32], usize, usize),
        xb: &[U32x4],
        (m, n_units): (usize, usize),
        scale: f32,
        part: *mut f32,
        y: &mut DisjointSlice<f32>,
    ) {
        // SAFETY: this function's contract satisfies w4a16_reduce's and w4a16_store's.
        unsafe {
            let val = w4a16_reduce((qs, e, n_rows, row0), xb, (m, n_units), scale, part);
            w4a16_store::<ROW_MAJOR>(val, (n_rows, row0, m), y);
        }
    }

    /// Extract two low nibbles from a `prmt(word, 0, ...)` byte pair as exact `bf16(16 + q)`.
    #[inline(always)]
    fn q4k_lo_p16(v: u32) -> u32 {
        ((v & 0x000f_000f) << 3) | 0x4180_4180
    }

    /// Extract two high nibbles from a `prmt(word, 0, ...)` byte pair as exact `bf16(16 + q)`.
    #[inline(always)]
    fn q4k_hi_p16(v: u32) -> u32 {
        ((v & 0x00f0_00f0) >> 1) | 0x4180_4180
    }

    /// Sum eight packed BF16 values (`4` u32 BF16x2 words) in f32.
    #[inline(always)]
    fn bf16_vec_sum(x: [u32; 4]) -> f32 {
        let pair = |w: u32| add_rn_f32(f32::from_bits(w << 16), f32::from_bits(w & 0xffff_0000));
        add_rn_f32(
            add_rn_f32(pair(x[0]), pair(x[1])),
            add_rn_f32(pair(x[2]), pair(x[3])),
        )
    }

    /// Reduce the warp partials for one Q4_K matrix (`36` u32 words = `9` `U32x4` vectors per
    /// 256-value super-block) against `m` (`1..=16`) BF16 columns `xb` on the BF16 tensor cores.
    ///
    /// Splits work across the 8 warps at **64-value group granularity** (`4 * n_sb` groups: zero
    /// warp imbalance for every even `n_sb` including `K = 4096, 6656, 19968`). Within each
    /// 32-value sub-block, all four `t`-lanes share the same `(d * sc, dmin * mi)` scale pair,
    /// feeding exact `bf16(16 + q)` directly into 2 `mma_m16n8k16_f32_bf16` ops (zero
    /// `fma_bf16x2` / `cvt_bf16x2_f32` in the inner loop) and applying `d*sc` and
    /// `-(16*d*sc + dmin*mi) * sum(x)` once in full FP32 after the 2 MMAs.
    ///
    /// # Safety
    ///
    /// `part` is this block's shared array of [`W4_PART`] floats and every thread calls this with
    /// the same `row0`; `w_u32` holds `n_rows * 36 * n_sb` words (`wv` its `U32x4` view of
    /// `n_rows * 9 * n_sb` vectors); `xb` holds `m` (`1..=16`) columns of `32 * n_sb` vectors.
    #[inline(always)]
    unsafe fn q4k_w4a16_reduce(
        (w_u32, wv, n_rows, row0): (&[u32], &[U32x4], usize, usize),
        xb: &[U32x4],
        (m, n_sb): (usize, usize),
        part: *mut f32,
    ) -> f32 {
        let tid = thread::threadIdx_x() as usize;
        let (w, lane) = (tid / 32, tid % 32);
        let (g, t) = (lane >> 2, lane & 3);
        let n_grp = 4 * n_sb;
        let col_vecs = 32 * n_sb;
        let tiles = if m > 8 { 2 } else { 1 };
        let (ra, rb) = (row0 + g, row0 + g + 8);
        let ra = if ra < n_rows { ra } else { row0 };
        let rb = if rb < n_rows { rb } else { row0 };
        let (c0, c1) = (if g < m { g } else { 0 }, if g + 8 < m { g + 8 } else { 0 });
        let (mut acc0, mut acc1) = ([0.0f32; 4], [0.0f32; 4]);
        let lane_s0 = (8 * t) as u32;
        let lane_s1 = (8 * t + 4) as u32;

        macro_rules! walk {
            ($two:literal) => {{
                let mut grp = w;
                while grp < n_grp {
                    let sb = grp >> 2;
                    let p = grp & 3;
                    let sa_idx = ra * n_sb + sb;
                    let sb_idx = rb * n_sb + sb;
                    let qa_base = sa_idx * 36 + 4 + 8 * p + 2 * t;
                    let qb_base = sb_idx * 36 + 4 + 8 * p + 2 * t;
                    // SAFETY: ra, rb < n_rows and sb < n_sb, so sa_idx*9 < wv.len(),
                    // p < 4 and t < 4 put qa_base + 1 <= sa_idx*36 + 35 < w_u32.len().
                    let (ha, hb, wa0, wa1, wb0, wb1) = unsafe {
                        (
                            wv.get_unchecked(sa_idx * 9).0,
                            wv.get_unchecked(sb_idx * 9).0,
                            *w_u32.get_unchecked(qa_base),
                            *w_u32.get_unchecked(qa_base + 1),
                            *w_u32.get_unchecked(qb_base),
                            *w_u32.get_unchecked(qb_base + 1),
                        )
                    };
                    let (da, dma) = (
                        half_bits_to_f32(ha[0] as u16),
                        half_bits_to_f32((ha[0] >> 16) as u16),
                    );
                    let (db, dmb) = (
                        half_bits_to_f32(hb[0] as u16),
                        half_bits_to_f32((hb[0] >> 16) as u16),
                    );
                    // One `prmt` per halfword feeds both the low-nibble and high-nibble sub-blocks.
                    let (va0_0, va0_1) = (prmt(wa0, 0, 0x4140), prmt(wa0, 0, 0x4342));
                    let (va1_0, va1_1) = (prmt(wa1, 0, 0x4140), prmt(wa1, 0, 0x4342));
                    let (vb0_0, vb0_1) = (prmt(wb0, 0, 0x4140), prmt(wb0, 0, 0x4342));
                    let (vb1_0, vb1_1) = (prmt(wb1, 0, 0x4140), prmt(wb1, 0, 0x4342));

                    macro_rules! subblock {
                        ($sub_idx:expr, $x_off:literal, $nib:ident) => {{
                            let x_at = 8 * grp + $x_off + t;
                            // SAFETY: c0, c1 < m and 8*grp + x_off + t < 32*n_sb = col_vecs
                            // (grp < 4*n_sb, x_off in {0, 4}, t < 4), inside xb by contract.
                            let x0 = unsafe { xb.get_unchecked(c0 * col_vecs + x_at).0 };
                            let x1 = if $two {
                                // SAFETY: same bound as x0 for column c1 < m.
                                unsafe { xb.get_unchecked(c1 * col_vecs + x_at).0 }
                            } else {
                                x0
                            };
                            let a0 = [$nib(va0_0), $nib(vb0_0), $nib(va1_0), $nib(vb1_0)];
                            let a1 = [$nib(va0_1), $nib(vb0_1), $nib(va1_1), $nib(vb1_1)];
                            // SAFETY: every lane of the warp executes these MMAs with matched
                            // `(16 + q_k, bf16(x_k))` fragments over the 32-value sub-block.
                            let tmp0 = unsafe {
                                let t0 = mma_m16n8k16_f32_bf16([0.0; 4], a0, [x0[0], x0[2]]);
                                mma_m16n8k16_f32_bf16(t0, a1, [x0[1], x0[3]])
                            };
                            let s0 = bf16_vec_sum(x0);
                            let s0 = add_rn_f32(s0, warp::shuffle_xor_f32(s0, 1));
                            let s0 = add_rn_f32(s0, warp::shuffle_xor_f32(s0, 2));
                            let sx0 = warp::shuffle_f32(s0, lane_s0);
                            let sx1 = warp::shuffle_f32(s0, lane_s1);

                            let (sca, mia) = q4k_scale_min($sub_idx, ha[1], ha[2], ha[3]);
                            let (scb, mib) = q4k_scale_min($sub_idx, hb[1], hb[2], hb[3]);
                            let dsa = mul_rn_f32(da, sca as f32);
                            let dsb = mul_rn_f32(db, scb as f32);
                            let nb_a = -fma_rn_f32(16.0, dsa, mul_rn_f32(dma, mia as f32));
                            let nb_b = -fma_rn_f32(16.0, dsb, mul_rn_f32(dmb, mib as f32));
                            acc0[0] = fma_rn_f32(dsa, tmp0[0], fma_rn_f32(nb_a, sx0, acc0[0]));
                            acc0[1] = fma_rn_f32(dsa, tmp0[1], fma_rn_f32(nb_a, sx1, acc0[1]));
                            acc0[2] = fma_rn_f32(dsb, tmp0[2], fma_rn_f32(nb_b, sx0, acc0[2]));
                            acc0[3] = fma_rn_f32(dsb, tmp0[3], fma_rn_f32(nb_b, sx1, acc0[3]));

                            if $two {
                                // SAFETY: every lane of the warp executes the second column tile's
                                // MMAs with matched fragments.
                                let tmp1 = unsafe {
                                    let t1 = mma_m16n8k16_f32_bf16([0.0; 4], a0, [x1[0], x1[2]]);
                                    mma_m16n8k16_f32_bf16(t1, a1, [x1[1], x1[3]])
                                };
                                let s1 = bf16_vec_sum(x1);
                                let s1 = add_rn_f32(s1, warp::shuffle_xor_f32(s1, 1));
                                let s1 = add_rn_f32(s1, warp::shuffle_xor_f32(s1, 2));
                                let sx2 = warp::shuffle_f32(s1, lane_s0);
                                let sx3 = warp::shuffle_f32(s1, lane_s1);
                                acc1[0] = fma_rn_f32(dsa, tmp1[0], fma_rn_f32(nb_a, sx2, acc1[0]));
                                acc1[1] = fma_rn_f32(dsa, tmp1[1], fma_rn_f32(nb_a, sx3, acc1[1]));
                                acc1[2] = fma_rn_f32(dsb, tmp1[2], fma_rn_f32(nb_b, sx2, acc1[2]));
                                acc1[3] = fma_rn_f32(dsb, tmp1[3], fma_rn_f32(nb_b, sx3, acc1[3]));
                            }
                        }};
                    }

                    subblock!(2 * p, 0, q4k_lo_p16);
                    subblock!(2 * p + 1, 4, q4k_hi_p16);
                    grp += 8;
                }
            }};
        }
        if tiles > 1 {
            walk!(true);
        } else {
            walk!(false);
        }
        // SAFETY: part holds W4_PART floats (this fn's contract); warp w, tile nt, lane and
        // value index a distinct slot, one writer each.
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
                // SAFETY: (v · 2 + nt) · 128 + (tid & 127) < W4_PART, written before the barrier.
                sum += unsafe { *part.add((v * 2 + nt) * 128 + (tid & 127)) };
                v += 1;
            }
            sum
        } else {
            0.0f32
        }
    }

    /// Rows `row0 .. row0 + 16` of one Q4_K tensor against `m` (`1..=16`) BF16 columns `xb`
    /// on the BF16 tensor cores, storing either row-major (`ROW_MAJOR = true`) or token-major.
    ///
    /// # Safety
    ///
    /// Same preconditions as [`q4k_w4a16_reduce`] plus `y.len() >= m * n_rows`.
    #[inline(always)]
    unsafe fn q4k_w4a16_tile<const ROW_MAJOR: bool>(
        (w_u32, wv, n_rows, row0): (&[u32], &[U32x4], usize, usize),
        xb: &[U32x4],
        (m, n_sb): (usize, usize),
        part: *mut f32,
        y: &mut DisjointSlice<f32>,
    ) {
        // SAFETY: this function's contract satisfies q4k_w4a16_reduce's and w4a16_store's.
        unsafe {
            let val = q4k_w4a16_reduce((w_u32, wv, n_rows, row0), xb, (m, n_sb), part);
            w4a16_store::<ROW_MAJOR>(val, (n_rows, row0, m), y);
        }
    }

    /// `y = scale · W · x` over `m` (1..=16) BF16 columns `xb` on the BF16 tensor cores (W4A16,
    /// [`w4a16_tile`]): 16 rows a block, token-major.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256, 3)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            qs.len() >= n_rows * 8 * n_blk,
            e.len() >= n_rows * n_blk,
            xb.len() >= m * 32 * n_blk,
            y.len() >= m * n_rows,
            m >= 1,
            m <= 16
        )
    )]
    pub fn nvfp4_w4a16(
        qs: &[u32],
        e: &[u32],
        xb: &[f32],
        n_rows: u32,
        m: u32,
        n_blk: u32,
        scale: f32,
        mut y: DisjointSlice<f32>,
    ) {
        static mut PART: SharedArray<f32, W4_PART> = SharedArray::UNINIT;
        // SAFETY: the block's own shared array, every thread's same pointer.
        let part = unsafe { SharedArray::as_raw_mut_ptr(&raw mut PART) };
        // The launcher hands whole vectors (k a multiple of 128), so the views exist; the return is
        // grid-uniform.
        let (Some(qv), Some(xv)) = (as_vectors::<U32x4>(qs), as_vectors::<U32x4>(bf16_words(xb)))
        else {
            return;
        };
        let n_rows = n_rows as usize;
        let row0 = thread::blockIdx_x() as usize * W4_ROWS;
        // SAFETY: n_units = 2 n_blk, a multiple of 4 (k a multiple of 128); the launch contract
        // bounds qs, e, xb and y as w4a16_tile's contract asks; every thread has the same row0.
        unsafe {
            w4a16_tile::<false>(
                (qv, e, n_rows, row0),
                xv,
                (m as usize, 2 * n_blk as usize),
                scale * W4_OUT_LIFT,
                part,
                &mut y,
            );
        }
    }

    /// [`nvfp4_w4a16`] storing row-major `y[r * m + c]` directly (for `Head` and `dspark::Head`
    /// argmax/selector without a `token_major` transpose launch).
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256, 3)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            qs.len() >= n_rows * 8 * n_blk,
            e.len() >= n_rows * n_blk,
            xb.len() >= m * 32 * n_blk,
            y.len() >= m * n_rows,
            m >= 1,
            m <= 16
        )
    )]
    pub fn nvfp4_w4a16_rm(
        qs: &[u32],
        e: &[u32],
        xb: &[f32],
        n_rows: u32,
        m: u32,
        n_blk: u32,
        scale: f32,
        mut y: DisjointSlice<f32>,
    ) {
        static mut PART: SharedArray<f32, W4_PART> = SharedArray::UNINIT;
        // SAFETY: PART is this block's own shared array of W4_PART floats.
        let part = unsafe { SharedArray::as_raw_mut_ptr(&raw mut PART) };
        let (Some(qv), Some(xv)) = (as_vectors::<U32x4>(qs), as_vectors::<U32x4>(bf16_words(xb)))
        else {
            return;
        };
        let n_rows = n_rows as usize;
        let row0 = thread::blockIdx_x() as usize * W4_ROWS;
        // SAFETY: the launch contract bounds qs, e, xb and y for n_units = 2 * n_blk (a multiple
        // of 4, k % 128 == 0 checked by host); every thread shares row0.
        unsafe {
            w4a16_tile::<true>(
                (qv, e, n_rows, row0),
                xv,
                (m as usize, 2 * n_blk as usize),
                scale * W4_OUT_LIFT,
                part,
                &mut y,
            );
        }
    }

    /// Fused NVFP4 W4A16 gate + up + gated activation + BF16 pair packing using two sequential
    /// K-loops (gate then up, keeping activation `xb` L1/L2-hot without dual-matrix register
    /// pressure or `lg_throttle`), writing `m * (n_rows / 2)` packed BF16 pairs directly into
    /// `out` for the W4A16 down projection (`n_rows` even).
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
            gqs.len() >= n_rows * 8 * n_blk,
            ge.len() >= n_rows * n_blk,
            uqs.len() >= n_rows * 8 * n_blk,
            ue.len() >= n_rows * n_blk,
            xb.len() >= m * 32 * n_blk,
            2 * out.len() >= m * n_rows,
            m >= 1,
            m <= 16
        )
    )]
    pub fn nvfp4_w4a16_gate_up_act_bf16(
        gqs: &[u32],
        ge: &[u32],
        uqs: &[u32],
        ue: &[u32],
        xb: &[f32],
        n_rows: u32,
        m: u32,
        n_blk: u32,
        gate_scale: f32,
        up_scale: f32,
        act: u32,
        limit: f32,
        fault: FaultSink,
        mut out: DisjointSlice<f32>,
    ) {
        static mut PART: SharedArray<f32, W4_PART> = SharedArray::UNINIT;
        static mut ACT: SharedArray<f32, { W4_ROWS * W4A16_COLS }> = SharedArray::UNINIT;
        // SAFETY: PART and ACT are this block's own shared allocations.
        let (part, act_buf) = unsafe {
            (
                SharedArray::as_raw_mut_ptr(&raw mut PART),
                SharedArray::as_raw_mut_ptr(&raw mut ACT),
            )
        };
        let (Some(gv), Some(uv), Some(xv)) = (
            as_vectors::<U32x4>(gqs),
            as_vectors::<U32x4>(uqs),
            as_vectors::<U32x4>(bf16_words(xb)),
        ) else {
            return;
        };
        let (n_rows, m, n_units) = (n_rows as usize, m as usize, 2 * n_blk as usize);
        let row0 = thread::blockIdx_x() as usize * W4_ROWS;
        // SAFETY: the launch contract bounds gqs, ge, uqs, ue, xb and out; n_rows is even
        // (host-checked); sync_threads orders reuse of PART between gate and up passes.
        unsafe {
            let g_val = w4a16_reduce(
                (gv, ge, n_rows, row0),
                xv,
                (m, n_units),
                gate_scale * W4_OUT_LIFT,
                part,
            );
            thread::sync_threads();
            let u_val = w4a16_reduce(
                (uv, ue, n_rows, row0),
                xv,
                (m, n_units),
                up_scale * W4_OUT_LIFT,
                part,
            );
            w4a16_gate_up_pack(
                (g_val, u_val),
                (n_rows, row0, m),
                (act, limit, fault),
                act_buf,
                &mut out,
            );
        }
    }

    /// `y = W · x` for a Q4_K weight over `m` (1..=16) BF16 columns `xb` on the BF16 tensor
    /// cores (`q4k_w4a16_tile`): 16 rows a block, token-major.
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
            w.len() >= n_rows * 36 * n_sb,
            xb.len() >= m * 128 * n_sb,
            y.len() >= m * n_rows,
            m >= 1,
            m <= 16
        )
    )]
    pub fn q4k_w4a16(
        w: &[u32],
        xb: &[f32],
        n_rows: u32,
        m: u32,
        n_sb: u32,
        mut y: DisjointSlice<f32>,
    ) {
        static mut PART: SharedArray<f32, W4_PART> = SharedArray::UNINIT;
        // SAFETY: PART is this block's own shared array of W4_PART floats.
        let part = unsafe { SharedArray::as_raw_mut_ptr(&raw mut PART) };
        let (Some(wv), Some(xv)) = (as_vectors::<U32x4>(w), as_vectors::<U32x4>(bf16_words(xb)))
        else {
            return;
        };
        let row0 = thread::blockIdx_x() as usize * W4_ROWS;
        // SAFETY: the launch contract bounds w (9 U32x4 per super-block), xb (32 U32x4 per
        // super-block per column) and y; every thread shares row0.
        unsafe {
            q4k_w4a16_tile::<false>(
                (w, wv, n_rows as usize, row0),
                xv,
                (m as usize, n_sb as usize),
                part,
                &mut y,
            );
        }
    }

    /// [`q4k_w4a16`] storing row-major `y[r * m + c]` directly (for `Head` and `dspark::Head`
    /// without a `token_major` transpose launch).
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
            w.len() >= n_rows * 36 * n_sb,
            xb.len() >= m * 128 * n_sb,
            y.len() >= m * n_rows,
            m >= 1,
            m <= 16
        )
    )]
    pub fn q4k_w4a16_rm(
        w: &[u32],
        xb: &[f32],
        n_rows: u32,
        m: u32,
        n_sb: u32,
        mut y: DisjointSlice<f32>,
    ) {
        static mut PART: SharedArray<f32, W4_PART> = SharedArray::UNINIT;
        // SAFETY: PART is this block's own shared array of W4_PART floats.
        let part = unsafe { SharedArray::as_raw_mut_ptr(&raw mut PART) };
        let (Some(wv), Some(xv)) = (as_vectors::<U32x4>(w), as_vectors::<U32x4>(bf16_words(xb)))
        else {
            return;
        };
        let row0 = thread::blockIdx_x() as usize * W4_ROWS;
        // SAFETY: the launch contract bounds w, xb and y for q4k_w4a16_tile; every thread shares row0.
        unsafe {
            q4k_w4a16_tile::<true>(
                (w, wv, n_rows as usize, row0),
                xv,
                (m as usize, n_sb as usize),
                part,
                &mut y,
            );
        }
    }

    /// [`q4k_w4a16`] over four Q4_K tensors sharing one BF16 input `xb` in a single launch
    /// (an attention layer's q, output gate, k and v).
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
            w0.len() >= n0 * 36 * n_sb,
            y0.len() >= m * n0,
            w1.len() >= n1 * 36 * n_sb,
            y1.len() >= m * n1,
            w2.len() >= n2 * 36 * n_sb,
            y2.len() >= m * n2,
            w3.len() >= n3 * 36 * n_sb,
            y3.len() >= m * n3,
            xb.len() >= m * 128 * n_sb,
            m >= 1,
            m <= 16
        )
    )]
    pub fn q4k_w4a16_quad(
        w0: &[u32],
        w1: &[u32],
        w2: &[u32],
        w3: &[u32],
        xb: &[f32],
        n0: u32,
        n1: u32,
        n2: u32,
        n3: u32,
        m: u32,
        n_sb: u32,
        mut y0: DisjointSlice<f32>,
        mut y1: DisjointSlice<f32>,
        mut y2: DisjointSlice<f32>,
        mut y3: DisjointSlice<f32>,
    ) {
        static mut PART: SharedArray<f32, W4_PART> = SharedArray::UNINIT;
        // SAFETY: PART is this block's own shared array of W4_PART floats.
        let part = unsafe { SharedArray::as_raw_mut_ptr(&raw mut PART) };
        let (n0, n1, n2, n3) = (n0 as usize, n1 as usize, n2 as usize, n3 as usize);
        let (b0, b1, b2) = (
            n0.div_ceil(W4_ROWS),
            n1.div_ceil(W4_ROWS),
            n2.div_ceil(W4_ROWS),
        );
        let block = thread::blockIdx_x() as usize;
        let (m, n_sb) = (m as usize, n_sb as usize);
        let Some(xv) = as_vectors::<U32x4>(bf16_words(xb)) else {
            return;
        };
        let (w, n, row0) = if block < b0 {
            (w0, n0, block * W4_ROWS)
        } else if block < b0 + b1 {
            (w1, n1, (block - b0) * W4_ROWS)
        } else if block < b0 + b1 + b2 {
            (w2, n2, (block - b0 - b1) * W4_ROWS)
        } else {
            (w3, n3, (block - b0 - b1 - b2) * W4_ROWS)
        };
        let Some(wv) = as_vectors::<U32x4>(w) else {
            return;
        };
        // SAFETY: the launch contract bounds each tensor's weight plane and output buffer;
        // `block` is block-uniform so every thread selects the same arm and row0.
        unsafe {
            let val = q4k_w4a16_reduce((w, wv, n, row0), xv, (m, n_sb), part);
            if block < b0 {
                w4a16_store::<false>(val, (n, row0, m), &mut y0);
            } else if block < b0 + b1 {
                w4a16_store::<false>(val, (n, row0, m), &mut y1);
            } else if block < b0 + b1 + b2 {
                w4a16_store::<false>(val, (n, row0, m), &mut y2);
            } else {
                w4a16_store::<false>(val, (n, row0, m), &mut y3);
            }
        }
    }

    /// Fused Q4_K W4A16 gate + up + gated activation + BF16 pair packing using two sequential
    /// K-loops (gate then up, keeping `xb` L1/L2-hot without dual-matrix register pressure),
    /// writing `m * (n_rows / 2)` packed BF16 pairs into `out` (`n_rows` even).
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
            gw.len() >= n_rows * 36 * n_sb,
            uw.len() >= n_rows * 36 * n_sb,
            xb.len() >= m * 128 * n_sb,
            2 * out.len() >= m * n_rows,
            m >= 1,
            m <= 16
        )
    )]
    pub fn q4k_w4a16_gate_up_act_bf16(
        gw: &[u32],
        uw: &[u32],
        xb: &[f32],
        n_rows: u32,
        m: u32,
        n_sb: u32,
        act: u32,
        limit: f32,
        fault: FaultSink,
        mut out: DisjointSlice<f32>,
    ) {
        static mut PART: SharedArray<f32, W4_PART> = SharedArray::UNINIT;
        static mut ACT: SharedArray<f32, { W4_ROWS * W4A16_COLS }> = SharedArray::UNINIT;
        // SAFETY: PART and ACT are this block's own shared allocations.
        let (part, act_buf) = unsafe {
            (
                SharedArray::as_raw_mut_ptr(&raw mut PART),
                SharedArray::as_raw_mut_ptr(&raw mut ACT),
            )
        };
        let (Some(gv), Some(uv), Some(xv)) = (
            as_vectors::<U32x4>(gw),
            as_vectors::<U32x4>(uw),
            as_vectors::<U32x4>(bf16_words(xb)),
        ) else {
            return;
        };
        let (n_rows, m, n_sb) = (n_rows as usize, m as usize, n_sb as usize);
        let row0 = thread::blockIdx_x() as usize * W4_ROWS;
        // SAFETY: the launch contract bounds gw, uw, xb and out; n_rows is even (host-checked);
        // sync_threads orders reuse of PART between gate and up passes.
        unsafe {
            let g_val = q4k_w4a16_reduce((gw, gv, n_rows, row0), xv, (m, n_sb), part);
            thread::sync_threads();
            let u_val = q4k_w4a16_reduce((uw, uv, n_rows, row0), xv, (m, n_sb), part);
            w4a16_gate_up_pack(
                (g_val, u_val),
                (n_rows, row0, m),
                (act, limit, fault),
                act_buf,
                &mut out,
            );
        }
    }

    /// [`nvfp4_w4a16`] over four tensors of one input in one launch (an attention layer's q,
    /// output gate, k and v): the blocks `[0, ceil(n0/16))` run tensor 0's rows, the next
    /// `ceil(n1/16)` tensor 1's, and so on.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256, 3)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            qs0.len() >= n0 * 8 * n_blk,
            e0.len() >= n0 * n_blk,
            y0.len() >= m * n0,
            qs1.len() >= n1 * 8 * n_blk,
            e1.len() >= n1 * n_blk,
            y1.len() >= m * n1,
            qs2.len() >= n2 * 8 * n_blk,
            e2.len() >= n2 * n_blk,
            y2.len() >= m * n2,
            qs3.len() >= n3 * 8 * n_blk,
            e3.len() >= n3 * n_blk,
            y3.len() >= m * n3,
            xb.len() >= m * 32 * n_blk,
            m >= 1,
            m <= 16
        )
    )]
    pub fn nvfp4_w4a16_quad(
        qs0: &[u32],
        e0: &[u32],
        qs1: &[u32],
        e1: &[u32],
        qs2: &[u32],
        e2: &[u32],
        qs3: &[u32],
        e3: &[u32],
        xb: &[f32],
        n0: u32,
        n1: u32,
        n2: u32,
        n3: u32,
        m: u32,
        n_blk: u32,
        s0: f32,
        s1: f32,
        s2: f32,
        s3: f32,
        mut y0: DisjointSlice<f32>,
        mut y1: DisjointSlice<f32>,
        mut y2: DisjointSlice<f32>,
        mut y3: DisjointSlice<f32>,
    ) {
        static mut PART: SharedArray<f32, W4_PART> = SharedArray::UNINIT;
        // SAFETY: as nvfp4_w4a16's.
        let part = unsafe { SharedArray::as_raw_mut_ptr(&raw mut PART) };
        let (n0, n1, n2, n3) = (n0 as usize, n1 as usize, n2 as usize, n3 as usize);
        let (b0, b1, b2) = (
            n0.div_ceil(W4_ROWS),
            n1.div_ceil(W4_ROWS),
            n2.div_ceil(W4_ROWS),
        );
        let block = thread::blockIdx_x() as usize;
        let cols = (m as usize, 2 * n_blk as usize);
        let Some(xv) = as_vectors::<U32x4>(bf16_words(xb)) else {
            return;
        };
        // The tensor this block runs and its first row: block-uniform. A plane the launcher hands is
        // whole vectors, so each view exists.
        // SAFETY: the launch contract is w4a16_tile's for the tensor each arm names; every thread
        // of the block takes the same arm with the same row0.
        unsafe {
            macro_rules! arm {
                ($qs:ident, $e:ident, $n:ident, $row0:expr, $s:ident, $y:ident) => {{
                    let Some(qv) = as_vectors::<U32x4>($qs) else {
                        return;
                    };
                    w4a16_tile::<false>(
                        (qv, $e, $n, $row0),
                        xv,
                        cols,
                        $s * W4_OUT_LIFT,
                        part,
                        &mut $y,
                    )
                }};
            }
            if block < b0 {
                arm!(qs0, e0, n0, block * W4_ROWS, s0, y0);
            } else if block < b0 + b1 {
                arm!(qs1, e1, n1, (block - b0) * W4_ROWS, s1, y1);
            } else if block < b0 + b1 + b2 {
                arm!(qs2, e2, n2, (block - b0 - b1) * W4_ROWS, s2, y2);
            } else {
                arm!(qs3, e3, n3, (block - b0 - b1 - b2) * W4_ROWS, s3, y3);
            }
        }
    }

    /// The BF16 columns the W4A16 entries read: word `i` of `out` holds values `2i` and `2i + 1` of
    /// `x` (the first in the low half), each rounded to nearest even, for `i < n`; `out` is f32
    /// storage that holds the pair's bits (a staging buffer the step already owns). A value that is
    /// not finite raises [`FaultSite::F32Product`] (and converts as it is).
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (x.len() >= 2 * n, out.len() >= n)
    )]
    pub fn bf16_pairs(x: &[f32], n: u32, fault: FaultSink, mut out: DisjointSlice<f32>) {
        let i = thread::index_1d().get();
        if i >= n as usize {
            return;
        }
        // SAFETY: i < n, so 2i + 1 < 2n <= x.len() and i < out.len() (launch contract); one
        // thread a word.
        unsafe {
            let (a, b) = (*x.get_unchecked(2 * i), *x.get_unchecked(2 * i + 1));
            if !(a.is_finite() && b.is_finite()) {
                fault.raise(FaultSite::F32Product);
            }
            *out.get_unchecked_mut(i) = f32::from_bits(cvt_bf16x2_f32(a, b));
        }
    }

    /// The BF16 columns a W4A16 down reads of a gated block's gate and up rows: word `i` of
    /// `out` holds rule `act` (`kquant::act::apply`, its `limit`) of gate and up values `2i` and
    /// `2i + 1`, each rounded to nearest even, the first in the low half, for `i < n`. A gate or up
    /// value that is not finite raises [`FaultSite::F32Product`] (and its value is NaN).
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (g.len() >= 2 * n, u.len() >= 2 * n, out.len() >= n)
    )]
    pub fn act_bf16_pairs(
        g: &[f32],
        u: &[f32],
        n: u32,
        act: u32,
        limit: f32,
        fault: FaultSink,
        mut out: DisjointSlice<f32>,
    ) {
        let i = thread::index_1d().get();
        if i >= n as usize {
            return;
        }
        // SAFETY: i < n, so 2i + 1 < 2n <= g.len(), u.len() and i < out.len() (launch
        // contract); one thread a word.
        unsafe {
            let a = crate::kquant::act::apply_checked(
                act,
                limit,
                *g.get_unchecked(2 * i),
                *u.get_unchecked(2 * i),
                fault,
            );
            let b = crate::kquant::act::apply_checked(
                act,
                limit,
                *g.get_unchecked(2 * i + 1),
                *u.get_unchecked(2 * i + 1),
                fault,
            );
            *out.get_unchecked_mut(i) = f32::from_bits(cvt_bf16x2_f32(a, b));
        }
    }
}

/// An NVFP4 weight resident in the card layout: the two planes of
/// [`repack`]`::<`[`Nvfp4`]`>` (`qs` `k / 8` words a row, `e` `k / 64`) and
/// the tensor's scale, read from the file at load.
#[derive(Clone, Copy)]
pub struct Nvfp4Weight<'a> {
    pub qs: &'a DeviceTensor<u32>,
    pub e: &'a DeviceTensor<u32>,
    pub scale: f32,
}

/// Arguments for [`Nvfp4Kernels::enqueue_w4a16_gate_up_act_bf16`] and
/// [`Nvfp4Kernels::enqueue_q4k_w4a16_gate_up_act_bf16`]: the gate and up
/// weights of one shape, packed BF16 input columns `xb`, `(m, k)`, activation
/// rule, fault sink, and output BF16-pair buffer `out` (`m * rows / 2` words).
pub struct W4a16GateUpArgs<'a, W> {
    pub gate: W,
    pub up: W,
    pub xb: &'a DeviceBuffer<f32>,
    pub m: usize,
    pub k: usize,
    pub act: crate::kquant::Act,
    pub fault: FaultSink,
    pub out: &'a mut DeviceBuffer<f32>,
}

/// The loaded NVFP4 dense gemv and its launcher. Owns no stream: every
/// enqueue takes the engine stream, so launches order with the step and are
/// capturable.
pub struct Nvfp4Kernels {
    module: nvfp4_kernels::LoadedModule,
}

impl Nvfp4Kernels {
    /// Load this module's device bundle into `ctx`. Load-time only.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Nvfp4Kernels, GpuError> {
        // SAFETY: this package owns the embedded device bundle produced for
        // the module above; the launcher checks its launch contract.
        let module = unsafe { crate::shared_module!(nvfp4_kernels, ctx)? };
        Ok(Nvfp4Kernels { module })
    }

    /// Enqueue `y = scale · W · act` over the `act.m()` (1..=8) columns of
    /// the q8_1 rows `act`, token-major (`y[c · rows + r]`), `W` the planes
    /// of `w` with `act.k()` values a row: one column runs the one-column
    /// entry, more the column-loop entry, each row's value the same bits
    /// either way ([`Self::enqueue_gemv_cols`]). The tensor-core entry
    /// ([`Self::enqueue_gemv_mma`]) is not the route here: [measured, RTX 5090,
    /// 8 columns] an output projection 28.1 us against the column loop's 25.6,
    /// the head 1.43 ms against 0.71. Another plane width, a row count the
    /// planes disagree on, more than eight columns or a short `y` is a named
    /// error. Asynchronous, allocation-free, capturable.
    pub fn enqueue_gemv(
        &self,
        stream: &CudaStream,
        w: Nvfp4Weight<'_>,
        act: &Q8Act,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "Nvfp4Kernels::enqueue_gemv";
        let rows = self.check_gemv(what, w, act, y)?;
        if act.m() == 1 {
            self.launch_gemv1(what, stream, w, act, rows, y)
        } else {
            self.launch_gemv_cols(what, stream, w, act, rows, y)
        }
    }

    /// [`Self::enqueue_gemv`] through the tensor-core entry (`nvfp4_gemv_mma`)
    /// at any column count, one included: each value the column-loop entry's
    /// bit for bit. The entry [`Self::enqueue_gemv_quad`]'s columns run.
    pub fn enqueue_gemv_mma(
        &self,
        stream: &CudaStream,
        w: Nvfp4Weight<'_>,
        act: &Q8Act,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "Nvfp4Kernels::enqueue_gemv_mma";
        let rows = self.check_gemv(what, w, act, y)?;
        self.launch_gemv_mma(what, stream, w, act, rows, y)
    }

    /// [`Self::enqueue_gemv`] through the column-loop entry at any column
    /// count, one included: the reference the one-column entry is held to
    /// bit for bit, and a bench arm.
    pub fn enqueue_gemv_cols(
        &self,
        stream: &CudaStream,
        w: Nvfp4Weight<'_>,
        act: &Q8Act,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "Nvfp4Kernels::enqueue_gemv_cols";
        let rows = self.check_gemv(what, w, act, y)?;
        self.launch_gemv_cols(what, stream, w, act, rows, y)
    }

    /// Enqueue `y[r] = silu(g_r) · u_r` over the rows of two NVFP4 tensors of one shape against the
    /// one-column q8_1 form `act`: `g_r` and `u_r` are `gate`'s and `up`'s row `r` as
    /// [`Self::enqueue_gemv`] gives it at one column, and the join is the `swiglu` entry's
    /// (`ElemKernels::enqueue_swiglu` over the two rows' buffers), bit for bit, in one launch.
    /// Two shapes, a second column, a plane width other than `act`'s or a short `y` is a named error.
    /// Asynchronous, allocation-free, capturable.
    pub fn enqueue_gate_up_silu(
        &self,
        stream: &CudaStream,
        (gate, up): (Nvfp4Weight<'_>, Nvfp4Weight<'_>),
        act: &Q8Act,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "Nvfp4Kernels::enqueue_gate_up_silu";
        let rows = self.check_gemv(what, gate, act, y)?;
        let up_rows = self.check_gemv(what, up, act, y)?;
        if act.m() != 1 || up_rows != rows {
            return Err(GpuError::shape(
                what,
                format!(
                    "one column over two tensors of one row count; got {} columns, {rows} and \
                     {up_rows} rows",
                    act.m()
                ),
            ));
        }
        let n_sb = act.n_sb();
        let grid = launch_u32(what, "grid", rows.div_ceil(NV_GATE_UP_ROWS))?;
        let prep = self
            .module
            .prepare_nvfp4_gate_up_silu(LaunchConfig1D::new(grid, NV_BLOCK, 0))?;
        self.module.nvfp4_gate_up_silu(
            stream,
            &prep,
            gate.qs.buf(),
            gate.e.buf(),
            up.qs.buf(),
            up.e.buf(),
            &act.q4,
            &act.d8,
            launch_u32(what, "n_rows", rows)?,
            launch_u32(what, "n_sb", n_sb)?,
            launch_u32(what, "iters", n_sb.div_ceil(4))?,
            gate.scale,
            up.scale,
            y,
        )?;
        Ok(())
    }

    /// Enqueue four projections of one input in one launch: `ys[i] = scale_i · W_i · act` over the
    /// `act.m()` (1..=8) columns of the q8_1 form `act`, token-major, each `W_i` of `parts[i]` with
    /// `act.k()` values a row, each value [`Self::enqueue_gemv`]'s bit for bit: one column runs the
    /// `nvfp4_gemv1_quad` entry ([`Self::enqueue_gemv`]'s one-column row walk over the four tensors'
    /// rows in one grid), more the `nvfp4_gemv_mma_quad` entry (the tensor-core walk over them). The
    /// shape of an attention layer's q, output gate, k and v. A plane width other than `act`'s, more
    /// than eight columns or a short output is a named error. Asynchronous, allocation-free,
    /// capturable.
    pub fn enqueue_gemv_quad(
        &self,
        stream: &CudaStream,
        parts: [Nvfp4Weight<'_>; 4],
        act: &Q8Act,
        [y0, y1, y2, y3]: [&mut DeviceBuffer<f32>; 4],
    ) -> Result<(), GpuError> {
        let what = "Nvfp4Kernels::enqueue_gemv_quad";
        let rows = [
            self.check_gemv(what, parts[0], act, y0)?,
            self.check_gemv(what, parts[1], act, y1)?,
            self.check_gemv(what, parts[2], act, y2)?,
            self.check_gemv(what, parts[3], act, y3)?,
        ];
        let n_sb = act.n_sb();
        if act.m() > 1 {
            let grid = launch_u32(
                what,
                "grid",
                rows.iter().map(|r| r.div_ceil(MMA_ROWS)).sum(),
            )?;
            let prep = self
                .module
                .prepare_nvfp4_gemv_mma_quad(LaunchConfig1D::new(grid, NV_BLOCK, 0))?;
            self.module.nvfp4_gemv_mma_quad(
                stream,
                &prep,
                parts[0].qs.buf(),
                parts[0].e.buf(),
                parts[1].qs.buf(),
                parts[1].e.buf(),
                parts[2].qs.buf(),
                parts[2].e.buf(),
                parts[3].qs.buf(),
                parts[3].e.buf(),
                &act.q4,
                &act.d8,
                launch_u32(what, "n_rows 0", rows[0])?,
                launch_u32(what, "n_rows 1", rows[1])?,
                launch_u32(what, "n_rows 2", rows[2])?,
                launch_u32(what, "n_rows 3", rows[3])?,
                launch_u32(what, "m", act.m())?,
                launch_u32(what, "n_sb", n_sb)?,
                launch_u32(what, "iters", n_sb.div_ceil(4))?,
                parts[0].scale,
                parts[1].scale,
                parts[2].scale,
                parts[3].scale,
                y0,
                y1,
                y2,
                y3,
            )?;
            return Ok(());
        }
        let grid = launch_u32(
            what,
            "grid",
            rows.iter().map(|r| r.div_ceil(NV_ROWS_PER_BLOCK)).sum(),
        )?;
        let prep = self
            .module
            .prepare_nvfp4_gemv1_quad(LaunchConfig1D::new(grid, NV_BLOCK, 0))?;
        self.module.nvfp4_gemv1_quad(
            stream,
            &prep,
            parts[0].qs.buf(),
            parts[0].e.buf(),
            parts[1].qs.buf(),
            parts[1].e.buf(),
            parts[2].qs.buf(),
            parts[2].e.buf(),
            parts[3].qs.buf(),
            parts[3].e.buf(),
            &act.q4,
            &act.d8,
            launch_u32(what, "n_rows 0", rows[0])?,
            launch_u32(what, "n_rows 1", rows[1])?,
            launch_u32(what, "n_rows 2", rows[2])?,
            launch_u32(what, "n_rows 3", rows[3])?,
            launch_u32(what, "n_sb", n_sb)?,
            launch_u32(what, "iters", n_sb.div_ceil(4))?,
            parts[0].scale,
            parts[1].scale,
            parts[2].scale,
            parts[3].scale,
            y0,
            y1,
            y2,
            y3,
        )?;
        Ok(())
    }

    /// Enqueue the BF16 columns the W4A16 entries read ([`Self::enqueue_w4a16`]): `out`'s first
    /// `n / 2` words hold `x`'s first `n` values as BF16 pairs (the first of each in the low half),
    /// in f32 storage. A value that is not finite raises [`FaultSite::F32Product`] into `fault`.
    /// An odd `n` or a short buffer is a named error. Asynchronous, allocation-free, capturable.
    pub fn enqueue_bf16_pairs(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<f32>,
        n: usize,
        fault: FaultSink,
        out: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "Nvfp4Kernels::enqueue_bf16_pairs";
        if !n.is_multiple_of(2) || x.len() < n || out.len() < n / 2 {
            return Err(GpuError::shape(
                what,
                format!(
                    "an even count of values within x and pairs within out; got {n} of {} and {} \
                     words",
                    x.len(),
                    out.len()
                ),
            ));
        }
        let pairs = launch_u32(what, "pairs", n / 2)?;
        let prep = self.module.prepare_bf16_pairs(LaunchConfig1D::new(
            pairs.div_ceil(NV_BLOCK),
            NV_BLOCK,
            0,
        ))?;
        self.module
            .bf16_pairs(stream, &prep, x, pairs, fault, out)?;
        Ok(())
    }

    /// Enqueue the BF16 pairs of rule `act` over the first `n` gate and up values
    /// (`act_bf16_pairs`): a gated block's rows as its W4A16 down reads them. An odd `n`, short
    /// buffers or an activation with no device code is a named error.
    pub fn enqueue_act_bf16_pairs(
        &self,
        stream: &CudaStream,
        (g, u): (&DeviceBuffer<f32>, &DeviceBuffer<f32>),
        n: usize,
        act: crate::kquant::Act,
        fault: FaultSink,
        out: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "Nvfp4Kernels::enqueue_act_bf16_pairs";
        if !n.is_multiple_of(2) || g.len() < n || u.len() < n || out.len() < n / 2 {
            return Err(GpuError::shape(
                what,
                format!(
                    "an even count of values within gate and up and pairs within out; got {n} of \
                     {}, {} and {} words",
                    g.len(),
                    u.len(),
                    out.len()
                ),
            ));
        }
        let (code, limit) = act.code(what)?;
        let pairs = launch_u32(what, "pairs", n / 2)?;
        let prep = self.module.prepare_act_bf16_pairs(LaunchConfig1D::new(
            pairs.div_ceil(NV_BLOCK),
            NV_BLOCK,
            0,
        ))?;
        self.module
            .act_bf16_pairs(stream, &prep, g, u, pairs, code, limit, fault, out)?;
        Ok(())
    }

    /// Enqueue `y = scale · W · x` over the `m` (1..=[`W4A16_COLS`]) BF16 columns `xb` of `k`
    /// values each ([`Self::enqueue_bf16_pairs`]), token-major (`y[c · rows + r]`), on the BF16
    /// tensor cores: each weight value decoded exactly to BF16, the products summed in f32 (W4A16,
    /// the `nvfp4_w4a16` entry). Not [`Self::enqueue_gemv`]'s rule: a served arm, its values the
    /// gemv's within the columns' BF16 rounding. `k` not a multiple of 128, planes of another
    /// width, a column count outside 1..=16 or a short buffer is a named error. Asynchronous,
    /// allocation-free, capturable.
    pub fn enqueue_w4a16(
        &self,
        stream: &CudaStream,
        w: Nvfp4Weight<'_>,
        xb: &DeviceBuffer<f32>,
        (m, k): (usize, usize),
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "Nvfp4Kernels::enqueue_w4a16";
        let rows = Self::check_w4a16(what, w, xb, (m, k), y)?;
        let grid = launch_u32(what, "grid", rows.div_ceil(W4_ROWS))?;
        let prep = self
            .module
            .prepare_nvfp4_w4a16(LaunchConfig1D::new(grid, NV_BLOCK, 0))?;
        self.module.nvfp4_w4a16(
            stream,
            &prep,
            w.qs.buf(),
            w.e.buf(),
            xb,
            launch_u32(what, "n_rows", rows)?,
            launch_u32(what, "m", m)?,
            launch_u32(what, "n_blk", k / NV_BLOCK_VALUES)?,
            w.scale,
            y,
        )?;
        Ok(())
    }

    /// [`Self::enqueue_w4a16`] writing row-major `y[r * m + c]` directly (`nvfp4_w4a16_rm`).
    pub fn enqueue_w4a16_rm(
        &self,
        stream: &CudaStream,
        w: Nvfp4Weight<'_>,
        xb: &DeviceBuffer<f32>,
        (m, k): (usize, usize),
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "Nvfp4Kernels::enqueue_w4a16_rm";
        let rows = Self::check_w4a16(what, w, xb, (m, k), y)?;
        let grid = launch_u32(what, "grid", rows.div_ceil(W4_ROWS))?;
        let prep = self
            .module
            .prepare_nvfp4_w4a16_rm(LaunchConfig1D::new(grid, NV_BLOCK, 0))?;
        self.module.nvfp4_w4a16_rm(
            stream,
            &prep,
            w.qs.buf(),
            w.e.buf(),
            xb,
            launch_u32(what, "n_rows", rows)?,
            launch_u32(what, "m", m)?,
            launch_u32(what, "n_blk", k / NV_BLOCK_VALUES)?,
            w.scale,
            y,
        )?;
        Ok(())
    }

    /// Fused NVFP4 W4A16 gate + up + activation + BF16 pair packing
    /// (`nvfp4_w4a16_gate_up_act_bf16`): writes `m * (rows / 2)` packed BF16
    /// pairs into `args.out` for the W4A16 down projection (`rows` even).
    pub fn enqueue_w4a16_gate_up_act_bf16(
        &self,
        stream: &CudaStream,
        args: W4a16GateUpArgs<'_, Nvfp4Weight<'_>>,
    ) -> Result<(), GpuError> {
        let what = "Nvfp4Kernels::enqueue_w4a16_gate_up_act_bf16";
        let W4a16GateUpArgs {
            gate,
            up,
            xb,
            m,
            k,
            act,
            fault,
            out,
        } = args;
        crate::tensor::check_alignment::<U32x4, _>(what, "gate.qs", gate.qs.buf())?;
        crate::tensor::check_alignment::<U32x4, _>(what, "up.qs", up.qs.buf())?;
        crate::tensor::check_alignment::<U32x4, _>(what, "xb", xb)?;
        let rows = gate.qs.rows();
        if rows == 0
            || !rows.is_multiple_of(2)
            || !k.is_multiple_of(W4_STEP)
            || gate.qs.cols() != k / 8
            || gate.e.cols() != k / NV_BLOCK_VALUES
            || gate.e.rows() != rows
            || up.qs.rows() != rows
            || up.qs.cols() != k / 8
            || up.e.rows() != rows
            || up.e.cols() != k / NV_BLOCK_VALUES
        {
            return Err(GpuError::shape(
                what,
                format!(
                    "even rows and matching NVFP4 planes at K={k} (a multiple of {W4_STEP}); \
                     got gate {rows}x{}/{}x{} and up {}x{}/{}x{}",
                    gate.qs.cols(),
                    gate.e.rows(),
                    gate.e.cols(),
                    up.qs.rows(),
                    up.qs.cols(),
                    up.e.rows(),
                    up.e.cols()
                ),
            ));
        }
        if !(1..=W4A16_COLS).contains(&m) || xb.len() < m * k / 2 || out.len() < m * (rows / 2) {
            return Err(GpuError::shape(
                what,
                format!(
                    "1 <= m <= {W4A16_COLS}, xb >= {}, out >= {}; got m={m}, xb={}, out={}",
                    m * k / 2,
                    m * (rows / 2),
                    xb.len(),
                    out.len()
                ),
            ));
        }
        let (code, limit) = act.code(what)?;
        let grid = launch_u32(what, "grid", rows.div_ceil(W4_ROWS))?;
        let prep = self
            .module
            .prepare_nvfp4_w4a16_gate_up_act_bf16(LaunchConfig1D::new(grid, NV_BLOCK, 0))?;
        self.module.nvfp4_w4a16_gate_up_act_bf16(
            stream,
            &prep,
            gate.qs.buf(),
            gate.e.buf(),
            up.qs.buf(),
            up.e.buf(),
            xb,
            launch_u32(what, "n_rows", rows)?,
            launch_u32(what, "m", m)?,
            launch_u32(what, "n_blk", k / NV_BLOCK_VALUES)?,
            gate.scale,
            up.scale,
            code,
            limit,
            fault,
            out,
        )?;
        Ok(())
    }

    /// Enqueue `y = W · x` for a Q4_K weight over `m` (1..=[`W4A16_COLS`]) BF16
    /// columns `xb` (`k` a multiple of 256), token-major (`q4k_w4a16`).
    pub fn enqueue_q4k_w4a16(
        &self,
        stream: &CudaStream,
        w: &DeviceTensor<u32>,
        xb: &DeviceBuffer<f32>,
        (m, k): (usize, usize),
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "Nvfp4Kernels::enqueue_q4k_w4a16";
        let rows = Self::check_q4k_w4a16(what, w, xb, (m, k), y)?;
        let grid = launch_u32(what, "grid", rows.div_ceil(W4_ROWS))?;
        let prep = self
            .module
            .prepare_q4k_w4a16(LaunchConfig1D::new(grid, NV_BLOCK, 0))?;
        self.module.q4k_w4a16(
            stream,
            &prep,
            w.buf(),
            xb,
            launch_u32(what, "n_rows", rows)?,
            launch_u32(what, "m", m)?,
            launch_u32(what, "n_sb", k / 256)?,
            y,
        )?;
        Ok(())
    }

    /// [`Self::enqueue_q4k_w4a16`] writing row-major `y[r * m + c]` directly (`q4k_w4a16_rm`).
    pub fn enqueue_q4k_w4a16_rm(
        &self,
        stream: &CudaStream,
        w: &DeviceTensor<u32>,
        xb: &DeviceBuffer<f32>,
        (m, k): (usize, usize),
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "Nvfp4Kernels::enqueue_q4k_w4a16_rm";
        let rows = Self::check_q4k_w4a16(what, w, xb, (m, k), y)?;
        let grid = launch_u32(what, "grid", rows.div_ceil(W4_ROWS))?;
        let prep = self
            .module
            .prepare_q4k_w4a16_rm(LaunchConfig1D::new(grid, NV_BLOCK, 0))?;
        self.module.q4k_w4a16_rm(
            stream,
            &prep,
            w.buf(),
            xb,
            launch_u32(what, "n_rows", rows)?,
            launch_u32(what, "m", m)?,
            launch_u32(what, "n_sb", k / 256)?,
            y,
        )?;
        Ok(())
    }

    /// [`Self::enqueue_q4k_w4a16`] over four Q4_K tensors sharing one BF16 input
    /// in one launch (`q4k_w4a16_quad`).
    pub fn enqueue_q4k_w4a16_quad(
        &self,
        stream: &CudaStream,
        parts: [&DeviceTensor<u32>; 4],
        xb: &DeviceBuffer<f32>,
        (m, k): (usize, usize),
        [y0, y1, y2, y3]: [&mut DeviceBuffer<f32>; 4],
    ) -> Result<(), GpuError> {
        let what = "Nvfp4Kernels::enqueue_q4k_w4a16_quad";
        let rows = [
            Self::check_q4k_w4a16(what, parts[0], xb, (m, k), y0)?,
            Self::check_q4k_w4a16(what, parts[1], xb, (m, k), y1)?,
            Self::check_q4k_w4a16(what, parts[2], xb, (m, k), y2)?,
            Self::check_q4k_w4a16(what, parts[3], xb, (m, k), y3)?,
        ];
        let grid = launch_u32(what, "grid", rows.iter().map(|r| r.div_ceil(W4_ROWS)).sum())?;
        let prep = self
            .module
            .prepare_q4k_w4a16_quad(LaunchConfig1D::new(grid, NV_BLOCK, 0))?;
        self.module.q4k_w4a16_quad(
            stream,
            &prep,
            parts[0].buf(),
            parts[1].buf(),
            parts[2].buf(),
            parts[3].buf(),
            xb,
            launch_u32(what, "n_rows 0", rows[0])?,
            launch_u32(what, "n_rows 1", rows[1])?,
            launch_u32(what, "n_rows 2", rows[2])?,
            launch_u32(what, "n_rows 3", rows[3])?,
            launch_u32(what, "m", m)?,
            launch_u32(what, "n_sb", k / 256)?,
            y0,
            y1,
            y2,
            y3,
        )?;
        Ok(())
    }

    /// Fused Q4_K W4A16 gate + up + activation + BF16 pair packing
    /// (`q4k_w4a16_gate_up_act_bf16`): writes `m * (rows / 2)` packed BF16 pairs
    /// into `args.out` for the W4A16 down projection (`rows` even, `k` a multiple of 256).
    pub fn enqueue_q4k_w4a16_gate_up_act_bf16(
        &self,
        stream: &CudaStream,
        args: W4a16GateUpArgs<'_, &DeviceTensor<u32>>,
    ) -> Result<(), GpuError> {
        let what = "Nvfp4Kernels::enqueue_q4k_w4a16_gate_up_act_bf16";
        let W4a16GateUpArgs {
            gate,
            up,
            xb,
            m,
            k,
            act,
            fault,
            out,
        } = args;
        crate::tensor::check_alignment::<U32x4, _>(what, "gate", gate.buf())?;
        crate::tensor::check_alignment::<U32x4, _>(what, "up", up.buf())?;
        crate::tensor::check_alignment::<U32x4, _>(what, "xb", xb)?;
        let rows = gate.rows();
        let sb_words = 36 * (k / 256);
        if rows == 0
            || !rows.is_multiple_of(2)
            || k == 0
            || !k.is_multiple_of(256)
            || gate.cols() != sb_words
            || up.rows() != rows
            || up.cols() != sb_words
        {
            return Err(GpuError::shape(
                what,
                format!(
                    "even rows and matching Q4_K planes at K={k} (a multiple of 256, {sb_words} \
                     words a row); got gate {rows}x{} and up {}x{}",
                    gate.cols(),
                    up.rows(),
                    up.cols()
                ),
            ));
        }
        if !(1..=W4A16_COLS).contains(&m) || xb.len() < m * k / 2 || out.len() < m * (rows / 2) {
            return Err(GpuError::shape(
                what,
                format!(
                    "1 <= m <= {W4A16_COLS}, xb >= {}, out >= {}; got m={m}, xb={}, out={}",
                    m * k / 2,
                    m * (rows / 2),
                    xb.len(),
                    out.len()
                ),
            ));
        }
        let (code, limit) = act.code(what)?;
        let grid = launch_u32(what, "grid", rows.div_ceil(W4_ROWS))?;
        let prep = self
            .module
            .prepare_q4k_w4a16_gate_up_act_bf16(LaunchConfig1D::new(grid, NV_BLOCK, 0))?;
        self.module.q4k_w4a16_gate_up_act_bf16(
            stream,
            &prep,
            gate.buf(),
            up.buf(),
            xb,
            launch_u32(what, "n_rows", rows)?,
            launch_u32(what, "m", m)?,
            launch_u32(what, "n_sb", k / 256)?,
            code,
            limit,
            fault,
            out,
        )?;
        Ok(())
    }

    fn check_q4k_w4a16(
        what: &'static str,
        w: &DeviceTensor<u32>,
        xb: &DeviceBuffer<f32>,
        (m, k): (usize, usize),
        y: &DeviceBuffer<f32>,
    ) -> Result<usize, GpuError> {
        crate::tensor::check_alignment::<U32x4, _>(what, "w", w.buf())?;
        crate::tensor::check_alignment::<U32x4, _>(what, "xb", xb)?;
        let rows = w.rows();
        let sb_words = 36 * (k / 256);
        if rows == 0 || k == 0 || !k.is_multiple_of(256) || w.cols() != sb_words {
            return Err(GpuError::shape(
                what,
                format!(
                    "Q4_K plane at K={k} (a multiple of 256) needs {sb_words} words a row; \
                     got {rows} x {}",
                    w.cols()
                ),
            ));
        }
        if !(1..=W4A16_COLS).contains(&m) || xb.len() < m * k / 2 || y.len() < m * rows {
            return Err(GpuError::shape(
                what,
                format!(
                    "1 <= m <= {W4A16_COLS} columns of {} words and m*rows outputs; got m = {m}, \
                     {} words, {} outputs for {rows} rows",
                    k / 2,
                    xb.len(),
                    y.len()
                ),
            ));
        }
        Ok(rows)
    }

    /// [`Self::enqueue_w4a16`] over four tensors of one input in one launch (`nvfp4_w4a16_quad`):
    /// an attention layer's q, output gate, k and v.
    pub fn enqueue_w4a16_quad(
        &self,
        stream: &CudaStream,
        parts: [Nvfp4Weight<'_>; 4],
        xb: &DeviceBuffer<f32>,
        (m, k): (usize, usize),
        [y0, y1, y2, y3]: [&mut DeviceBuffer<f32>; 4],
    ) -> Result<(), GpuError> {
        let what = "Nvfp4Kernels::enqueue_w4a16_quad";
        let rows = [
            Self::check_w4a16(what, parts[0], xb, (m, k), y0)?,
            Self::check_w4a16(what, parts[1], xb, (m, k), y1)?,
            Self::check_w4a16(what, parts[2], xb, (m, k), y2)?,
            Self::check_w4a16(what, parts[3], xb, (m, k), y3)?,
        ];
        let grid = launch_u32(what, "grid", rows.iter().map(|r| r.div_ceil(W4_ROWS)).sum())?;
        let prep = self
            .module
            .prepare_nvfp4_w4a16_quad(LaunchConfig1D::new(grid, NV_BLOCK, 0))?;
        self.module.nvfp4_w4a16_quad(
            stream,
            &prep,
            parts[0].qs.buf(),
            parts[0].e.buf(),
            parts[1].qs.buf(),
            parts[1].e.buf(),
            parts[2].qs.buf(),
            parts[2].e.buf(),
            parts[3].qs.buf(),
            parts[3].e.buf(),
            xb,
            launch_u32(what, "n_rows 0", rows[0])?,
            launch_u32(what, "n_rows 1", rows[1])?,
            launch_u32(what, "n_rows 2", rows[2])?,
            launch_u32(what, "n_rows 3", rows[3])?,
            launch_u32(what, "m", m)?,
            launch_u32(what, "n_blk", k / NV_BLOCK_VALUES)?,
            parts[0].scale,
            parts[1].scale,
            parts[2].scale,
            parts[3].scale,
            y0,
            y1,
            y2,
            y3,
        )?;
        Ok(())
    }

    /// The W4A16 launch checks: the code plane's and the columns' 16-byte alignment, `k` a
    /// multiple of [`W4_STEP`], the planes' widths at `k` over one row count, 1 to
    /// [`W4A16_COLS`] columns of `k / 2` words and an output of `m · rows` values. The row count.
    fn check_w4a16(
        what: &'static str,
        w: Nvfp4Weight<'_>,
        xb: &DeviceBuffer<f32>,
        (m, k): (usize, usize),
        y: &DeviceBuffer<f32>,
    ) -> Result<usize, GpuError> {
        crate::tensor::check_alignment::<U32x4, _>(what, "qs", w.qs.buf())?;
        crate::tensor::check_alignment::<U32x4, _>(what, "xb", xb)?;
        let rows = w.qs.rows();
        if !k.is_multiple_of(W4_STEP)
            || w.qs.cols() != k / 8
            || w.e.cols() != k / NV_BLOCK_VALUES
            || w.e.rows() != rows
        {
            return Err(GpuError::shape(
                what,
                format!(
                    "NVFP4 planes at K={k} (a multiple of {W4_STEP}) are {} and {} words a row \
                     over one row count; got {rows} x {} and {} x {}",
                    k / 8,
                    k / NV_BLOCK_VALUES,
                    w.qs.cols(),
                    w.e.rows(),
                    w.e.cols()
                ),
            ));
        }
        if !(1..=W4A16_COLS).contains(&m) || xb.len() < m * k / 2 || y.len() < m * rows {
            return Err(GpuError::shape(
                what,
                format!(
                    "1 <= m <= {W4A16_COLS} columns of {} words and m*rows outputs; got m = {m}, \
                     {} words, {} outputs for {rows} rows",
                    k / 2,
                    xb.len(),
                    y.len()
                ),
            ));
        }
        Ok(rows)
    }

    /// The launch checks every gemv entry shares: the code plane's 16-byte
    /// alignment, the planes' widths against `act`'s `K`, one row count, one
    /// to eight columns and an output of `m · rows` values. The row count.
    fn check_gemv(
        &self,
        what: &'static str,
        w: Nvfp4Weight<'_>,
        act: &Q8Act,
        y: &DeviceBuffer<f32>,
    ) -> Result<usize, GpuError> {
        crate::tensor::check_alignment::<U32x4, _>(what, "qs", w.qs.buf())?;
        let (k, m, rows) = (act.k(), act.m(), w.qs.rows());
        if w.qs.cols() != k / 8 || w.e.cols() != k / NV_BLOCK_VALUES || w.e.rows() != rows {
            return Err(GpuError::shape(
                what,
                format!(
                    "NVFP4 planes at K={k} are {} and {} words a row over one row count; got \
                     {rows} x {} and {} x {}",
                    k / 8,
                    k / NV_BLOCK_VALUES,
                    w.qs.cols(),
                    w.e.rows(),
                    w.e.cols()
                ),
            ));
        }
        if !(1..=8).contains(&m) || y.len() < m * rows {
            return Err(GpuError::shape(
                what,
                format!(
                    "1 <= m <= 8 columns, got {m}; y.len() {} >= m*rows = {}",
                    y.len(),
                    m * rows
                ),
            ));
        }
        Ok(rows)
    }

    fn launch_gemv1(
        &self,
        what: &'static str,
        stream: &CudaStream,
        w: Nvfp4Weight<'_>,
        act: &Q8Act,
        rows: usize,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let n_sb = act.n_sb();
        let grid = launch_u32(what, "grid", rows.div_ceil(NV_ROWS_PER_BLOCK))?;
        let prep = self
            .module
            .prepare_nvfp4_gemv1(LaunchConfig1D::new(grid, NV_BLOCK, 0))?;
        self.module.nvfp4_gemv1(
            stream,
            &prep,
            w.qs.buf(),
            w.e.buf(),
            &act.q4,
            &act.d8,
            launch_u32(what, "n_rows", rows)?,
            launch_u32(what, "n_sb", n_sb)?,
            launch_u32(what, "iters", n_sb.div_ceil(4))?,
            w.scale,
            y,
        )?;
        Ok(())
    }

    fn launch_gemv_mma(
        &self,
        what: &'static str,
        stream: &CudaStream,
        w: Nvfp4Weight<'_>,
        act: &Q8Act,
        rows: usize,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let n_sb = act.n_sb();
        let grid = launch_u32(what, "grid", rows.div_ceil(MMA_ROWS))?;
        let prep = self
            .module
            .prepare_nvfp4_gemv_mma(LaunchConfig1D::new(grid, NV_BLOCK, 0))?;
        self.module.nvfp4_gemv_mma(
            stream,
            &prep,
            w.qs.buf(),
            w.e.buf(),
            &act.q4,
            &act.d8,
            launch_u32(what, "n_rows", rows)?,
            launch_u32(what, "m", act.m())?,
            launch_u32(what, "n_sb", n_sb)?,
            launch_u32(what, "iters", n_sb.div_ceil(4))?,
            w.scale,
            y,
        )?;
        Ok(())
    }

    fn launch_gemv_cols(
        &self,
        what: &'static str,
        stream: &CudaStream,
        w: Nvfp4Weight<'_>,
        act: &Q8Act,
        rows: usize,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let n_sb = act.n_sb();
        let grid = launch_u32(what, "grid", rows.div_ceil(NV_ROWS_PER_BLOCK))?;
        let prep = self
            .module
            .prepare_nvfp4_gemv(LaunchConfig1D::new(grid, NV_BLOCK, 0))?;
        self.module.nvfp4_gemv(
            stream,
            &prep,
            w.qs.buf(),
            w.e.buf(),
            &act.q4,
            &act.d8,
            launch_u32(what, "n_rows", rows)?,
            launch_u32(what, "m", act.m())?,
            launch_u32(what, "n_sb", n_sb)?,
            launch_u32(what, "iters", n_sb.div_ceil(4))?,
            w.scale,
            y,
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{Fp4, Mxfp4, Nvfp4, Nvfp4Kernels, Nvfp4Weight, repack, ue4m3_half};
    use crate::tensor::{DeviceTensor, Q8Act};
    use cuda_core::DeviceBuffer;
    use gguf::quant::ue4m3_to_f32_half;

    #[test]
    #[ignore = "needs a CUDA device"]
    fn hw_nvfp4_refuses_an_unaligned_code_plane() {
        let (ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA stream");
        let kernels = Nvfp4Kernels::load(&ctx).expect("NVFP4 kernels");
        let parent = DeviceBuffer::from_host(&stream, &[0u32; 33]).expect("code parent");
        let qs = DeviceTensor::window_of(&parent, 4, 1, 32).expect("u32 window");
        let e = DeviceTensor::upload(&stream, &[0u32; 4], 1, 4).expect("scales");
        let act = Q8Act::with_k(&stream, 1, 256).expect("activation");
        let mut y = DeviceBuffer::from_host(&stream, &[123.0f32]).expect("output");
        let result = kernels.enqueue_gemv(
            &stream,
            Nvfp4Weight {
                qs: &qs,
                e: &e,
                scale: 1.0,
            },
            &act,
            &mut y,
        );
        let output = y.to_host_vec(&stream).expect("output read");
        println!("unaligned NVFP4: {result:?}, y={output:?}");
        let err = result
            .expect_err("unaligned codes must be refused")
            .to_string();
        assert!(err.contains("qs") && err.contains("16"), "{err}");
        assert_eq!(output, [123.0]);
        let qs = DeviceTensor::window_of(&parent, 0, 1, 32).expect("aligned window");
        kernels
            .enqueue_gemv(
                &stream,
                Nvfp4Weight {
                    qs: &qs,
                    e: &e,
                    scale: 1.0,
                },
                &act,
                &mut y,
            )
            .expect("aligned launch");
        assert_eq!(y.to_host_vec(&stream).expect("aligned output"), [0.0]);
    }

    /// The card's UE4M3 decode is the host's on every byte the repack takes,
    /// bit for bit, and the repack takes exactly the bytes the host defines.
    #[test]
    fn the_card_ue4m3_decode_is_the_hosts_on_every_defined_byte() {
        for b in 0..=u8::MAX {
            match ue4m3_to_f32_half(b) {
                Ok(want) => {
                    assert!(Nvfp4::scale_ok(b).is_ok(), "{b:#04x}");
                    assert_eq!(
                        ue4m3_half(u32::from(b)).to_bits(),
                        want.to_bits(),
                        "{b:#04x}"
                    );
                }
                Err(_) => assert!(Nvfp4::scale_ok(b).is_err(), "{b:#04x}"),
            }
        }
    }

    /// The NVFP4 repack moves the file's bytes into the planes — the four
    /// scale bytes of a block as one word, its 32 code bytes as eight — and
    /// refuses an undefined scale byte naming its row, block and sub-block.
    /// MXFP4's keeps its one byte a block and its range.
    #[test]
    fn the_repack_moves_the_bytes_and_refuses_an_undefined_scale_by_name() {
        let k = 128;
        let mut bytes: Vec<u8> = (0..2 * 2 * 36).map(|i| (i % 0x7F) as u8).collect();
        let p = repack::<Nvfp4>(&bytes, 2, k).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!((p.qs.len(), p.e.len()), (2 * k / 8, 2 * k / 64));
        for (blk, chunk) in bytes.as_chunks::<36>().0.iter().enumerate() {
            assert_eq!(p.e[blk].to_le_bytes(), chunk[..4], "block {blk}");
            for w in 0..8 {
                assert_eq!(
                    p.qs[8 * blk + w].to_le_bytes(),
                    chunk[4 + 4 * w..8 + 4 * w],
                    "block {blk} word {w}"
                );
            }
        }
        for byte in [0x7Fu8, 0x80, 0xFF] {
            bytes[3 * 36 + 2] = byte;
            match repack::<Nvfp4>(&bytes, 2, k) {
                Err(e) => {
                    let msg = e.to_string();
                    assert!(
                        msg.contains("row 1 block 1 sub-block 2") && msg.contains("UE4M3"),
                        "{msg}"
                    );
                }
                Ok(_) => panic!("scale byte {byte:#04x} repacked"),
            }
        }
        let mut mx = vec![100u8; 2 * 4 * 17];
        mx[17 * 5] = 255;
        match repack::<Mxfp4>(&mx, 2, 128) {
            Err(e) => assert!(e.to_string().contains("row 1 block 1"), "{e}"),
            Ok(_) => panic!("MXFP4 scale 255 repacked"),
        }
    }

    /// A random NVFP4 tensor of `rows` x `k` on the card (scales in an octave-wide band so a row's
    /// terms stay in f32's range) and its one-column q8_1 activation of a random f32 row.
    fn random_site(
        gpu: &crate::Gpu,
        (rows, k): (usize, usize),
        rng: &mut crate::test_gguf::Rng,
    ) -> (DeviceTensor<u32>, DeviceTensor<u32>, Q8Act) {
        let stream = gpu.stream();
        let bytes = crate::test_gguf::nvfp4_random_scales(rows, k, rng, 0x30..0x48);
        let planes = repack::<Nvfp4>(&bytes, rows, k).unwrap_or_else(|e| panic!("{e}"));
        let qs = DeviceTensor::upload(stream, &planes.qs, rows, k / 8).expect("code plane");
        let e = DeviceTensor::upload(stream, &planes.e, rows, k / 64).expect("scale plane");
        let x: Vec<f32> = (0..k).map(|_| rng.uni(-3.0, 3.0)).collect();
        let x = DeviceBuffer::from_host(stream, &x).expect("activation row");
        let mut act = Q8Act::with_k(stream, 1, k).expect("q8_1 form");
        gpu.enqueue_quantize_q8_1_on(stream, &x, &mut act, gpu.unlabelled_sink())
            .expect("quantize");
        (qs, e, act)
    }

    /// [`random_site`]'s tensor with an activation of `m` random columns.
    fn random_site_cols(
        gpu: &crate::Gpu,
        (rows, k, m): (usize, usize, usize),
        rng: &mut crate::test_gguf::Rng,
    ) -> (DeviceTensor<u32>, DeviceTensor<u32>, Q8Act) {
        let stream = gpu.stream();
        let bytes = crate::test_gguf::nvfp4_random_scales(rows, k, rng, 0x30..0x48);
        let planes = repack::<Nvfp4>(&bytes, rows, k).unwrap_or_else(|e| panic!("{e}"));
        let qs = DeviceTensor::upload(stream, &planes.qs, rows, k / 8).expect("code plane");
        let e = DeviceTensor::upload(stream, &planes.e, rows, k / 64).expect("scale plane");
        let x: Vec<f32> = (0..m * k).map(|_| rng.uni(-3.0, 3.0)).collect();
        let x = DeviceBuffer::from_host(stream, &x).expect("activation rows");
        let mut act = Q8Act::with_k(stream, m, k).expect("q8_1 form");
        gpu.enqueue_quantize_q8_1_on(stream, &x, &mut act, gpu.unlabelled_sink())
            .expect("quantize");
        (qs, e, act)
    }

    /// The tensor-core entry is the column-loop entry, every value's bits, at one to eight columns
    /// over [`ONE_COL_SHAPES`] (rows off the tile's sixteen, widths whose units end a warp's step
    /// part way through the 32 lanes) and the head's 202,048 rows (at a short width) at a verify's eight; the quad
    /// form over [`QUAD_SHAPES`] at three and eight columns. Mutants: the second sub-block's
    /// scale is the first's; a lane's high-nibble words meet the low ones' column words.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_nvfp4_mma_entry_is_the_column_loop_entry_bit_for_bit() {
        let gpu = crate::Gpu::with_device(0).expect("a Gpu on device 0");
        let stream = gpu.stream();
        let kernels = Nvfp4Kernels::load(gpu.context()).expect("NVFP4 kernels");
        let mut rng = crate::test_gguf::Rng(0x3a3a_0e0e_8c01_5eed);
        let same = |what: &str, got: &[f32], want: &[f32]| {
            assert_eq!(got.len(), want.len(), "{what}: lengths");
            assert!(got.iter().any(|v| *v != 0.0), "{what}: all zero");
            for (i, (a, b)) in got.iter().zip(want).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{what} value {i}: {a} against {b}"
                );
            }
        };
        let shapes = ONE_COL_SHAPES.iter().map(|&(r, k)| (r, k, [1, 2, 3, 8]));
        for (rows, k, ms) in shapes.chain([(202_048, 256, [8, 8, 8, 8])]) {
            for m in ms {
                let (qs, e, act) = random_site_cols(&gpu, (rows, k, m), &mut rng);
                let w = Nvfp4Weight {
                    qs: &qs,
                    e: &e,
                    scale: 0.013,
                };
                let mut got = DeviceBuffer::<f32>::zeroed(stream, m * rows).expect("mma output");
                let mut want = DeviceBuffer::<f32>::zeroed(stream, m * rows).expect("reference");
                kernels
                    .enqueue_gemv_mma(stream, w, &act, &mut got)
                    .expect("tensor-core entry");
                kernels
                    .enqueue_gemv_cols(stream, w, &act, &mut want)
                    .expect("column-loop entry");
                stream.synchronize().expect("synchronized");
                same(
                    &format!("{rows}x{k} at {m} columns"),
                    &got.to_host_vec(stream).expect("mma values"),
                    &want.to_host_vec(stream).expect("reference values"),
                );
                if rows > 100_000 {
                    break;
                }
            }
            eprintln!("mma entry {rows}x{k}: every column equal bit for bit");
        }
        for (rows, k) in QUAD_SHAPES {
            for m in [3, 8] {
                let (qs0, e0, act) = random_site_cols(&gpu, (rows[0], k, m), &mut rng);
                let mut sites = vec![(qs0, e0)];
                for &r in &rows[1..] {
                    let (qs, e, _) = random_site_cols(&gpu, (r, k, 1), &mut rng);
                    sites.push((qs, e));
                }
                let scales = [0.011f32, 0.017, 0.023, 0.029];
                let part = |i: usize| Nvfp4Weight {
                    qs: &sites[i].0,
                    e: &sites[i].1,
                    scale: scales[i],
                };
                let out = |n: usize| DeviceBuffer::<f32>::zeroed(stream, m * n).expect("output");
                let mut got = [out(rows[0]), out(rows[1]), out(rows[2]), out(rows[3])];
                let mut want = [out(rows[0]), out(rows[1]), out(rows[2]), out(rows[3])];
                for (i, w) in want.iter_mut().enumerate() {
                    kernels
                        .enqueue_gemv_cols(stream, part(i), &act, w)
                        .expect("column-loop entry");
                }
                let [g0, g1, g2, g3] = &mut got;
                kernels
                    .enqueue_gemv_quad(
                        stream,
                        [part(0), part(1), part(2), part(3)],
                        &act,
                        [g0, g1, g2, g3],
                    )
                    .expect("quad entry");
                stream.synchronize().expect("synchronized");
                for i in 0..4 {
                    same(
                        &format!("quad {rows:?}x{k} at {m} columns, tensor {i}"),
                        &got[i].to_host_vec(stream).expect("quad values"),
                        &want[i].to_host_vec(stream).expect("reference values"),
                    );
                }
            }
            eprintln!("mma quad {rows:?} x {k}: every column equal bit for bit");
        }
    }

    /// The shapes the one-column entries are held at: Glimmer's sites (k and v, q and the out gate,
    /// o, down, the head's width), and widths that end a lane's batch loop each way (a lane with
    /// no unit, only the single-unit tail, whole batches, batches and a tail), a row count off the
    /// block's eight and off the gate·up block's four.
    const ONE_COL_SHAPES: [(usize, usize); 9] = [
        (256, 6656),
        (4096, 6656),
        (6656, 4096),
        (800, 19968),
        (16, 256),
        (24, 1280),
        (40, 16384),
        (13, 3584),
        (7, 768),
    ];

    /// The one-column entry is the column-loop entry at one column, every value's bits, at every
    /// shape of [`ONE_COL_SHAPES`]. Mutant: the batch folds its second and third units swapped.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_nvfp4_one_column_entry_is_the_column_loop_entry_bit_for_bit() {
        let gpu = crate::Gpu::with_device(0).expect("a Gpu on device 0");
        let stream = gpu.stream();
        let kernels = Nvfp4Kernels::load(gpu.context()).expect("NVFP4 kernels");
        let mut rng = crate::test_gguf::Rng(0x1c01_c01c_01c0_1c01);
        for (rows, k) in ONE_COL_SHAPES {
            let (qs, e, act) = random_site(&gpu, (rows, k), &mut rng);
            let w = Nvfp4Weight {
                qs: &qs,
                e: &e,
                scale: 0.01,
            };
            let mut one = DeviceBuffer::<f32>::zeroed(stream, rows).expect("one-column output");
            let mut cols = DeviceBuffer::<f32>::zeroed(stream, rows).expect("column-loop output");
            kernels
                .enqueue_gemv(stream, w, &act, &mut one)
                .expect("one-column entry");
            kernels
                .enqueue_gemv_cols(stream, w, &act, &mut cols)
                .expect("column-loop entry");
            stream.synchronize().expect("synchronized");
            let (one, cols) = (
                one.to_host_vec(stream).expect("one-column values"),
                cols.to_host_vec(stream).expect("column-loop values"),
            );
            assert!(one.iter().any(|v| *v != 0.0), "{rows}x{k}: all zero");
            for (r, (a, b)) in one.iter().zip(&cols).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{rows}x{k} row {r}: {a} against {b}"
                );
            }
            eprintln!("one-column entry {rows}x{k}: {rows} rows equal bit for bit");
        }
    }

    /// The fused gate·up·SwiGLU entry is two column-loop gemvs and the `swiglu` entry's join, every
    /// value's bits, at [`ONE_COL_SHAPES`]. Mutant: the up tensor's scale is the gate's.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_nvfp4_gate_up_silu_is_two_gemvs_and_the_swiglu_bit_for_bit() {
        let gpu = crate::Gpu::with_device(0).expect("a Gpu on device 0");
        let stream = gpu.stream();
        let kernels = Nvfp4Kernels::load(gpu.context()).expect("NVFP4 kernels");
        let mut rng = crate::test_gguf::Rng(0x5a5a_c0de_f00d_0001);
        for (rows, k) in ONE_COL_SHAPES {
            let (gqs, ge, act) = random_site(&gpu, (rows, k), &mut rng);
            let (uqs, ue, _) = random_site(&gpu, (rows, k), &mut rng);
            let (gate, up) = (
                Nvfp4Weight {
                    qs: &gqs,
                    e: &ge,
                    scale: 0.02,
                },
                Nvfp4Weight {
                    qs: &uqs,
                    e: &ue,
                    scale: 0.015,
                },
            );
            let mut g = DeviceBuffer::<f32>::zeroed(stream, rows).expect("gate rows");
            let mut u = DeviceBuffer::<f32>::zeroed(stream, rows).expect("up rows");
            let mut want = DeviceBuffer::<f32>::zeroed(stream, rows).expect("reference");
            let mut got = DeviceBuffer::<f32>::zeroed(stream, rows).expect("fused");
            kernels
                .enqueue_gemv_cols(stream, gate, &act, &mut g)
                .expect("gate");
            kernels
                .enqueue_gemv_cols(stream, up, &act, &mut u)
                .expect("up");
            gpu.elem()
                .enqueue_swiglu(stream, &g, &u, rows, &mut want)
                .expect("swiglu");
            kernels
                .enqueue_gate_up_silu(stream, (gate, up), &act, &mut got)
                .expect("fused entry");
            stream.synchronize().expect("synchronized");
            let (want, got) = (
                want.to_host_vec(stream).expect("reference values"),
                got.to_host_vec(stream).expect("fused values"),
            );
            assert!(got.iter().any(|v| *v != 0.0), "{rows}x{k}: all zero");
            for (r, (a, b)) in got.iter().zip(&want).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{rows}x{k} row {r}: {a} against {b}"
                );
            }
            eprintln!("gate·up·silu {rows}x{k}: {rows} rows equal bit for bit");
        }
    }

    /// Row counts of the four tensors of a quad launch at one input width: Glimmer's q, out gate, k
    /// and v; tensors with a partial block (13, 5, 3), blocks that straddle the tensor boundaries and
    /// tensors of one row.
    const QUAD_SHAPES: [([usize; 4], usize); 5] = [
        ([4096, 4096, 256, 256], 6656),
        ([13, 7, 5, 3], 256),
        ([16, 8, 8, 8], 1280),
        ([40, 1, 9, 24], 3584),
        ([1, 1, 1, 17], 768),
    ];

    /// The quad entry is four one-column gemvs, every value's bits, at [`QUAD_SHAPES`] (the
    /// reference is the column-loop entry). Mutant: the third tensor's scale is the second's.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_nvfp4_quad_entry_is_four_column_loop_gemvs_bit_for_bit() {
        let gpu = crate::Gpu::with_device(0).expect("a Gpu on device 0");
        let stream = gpu.stream();
        let kernels = Nvfp4Kernels::load(gpu.context()).expect("NVFP4 kernels");
        let mut rng = crate::test_gguf::Rng(0x0a0d_4444_0000_0001);
        for (rows, k) in QUAD_SHAPES {
            let (qs0, e0, act) = random_site(&gpu, (rows[0], k), &mut rng);
            let sites = [
                (qs0, e0),
                {
                    let (qs, e, _) = random_site(&gpu, (rows[1], k), &mut rng);
                    (qs, e)
                },
                {
                    let (qs, e, _) = random_site(&gpu, (rows[2], k), &mut rng);
                    (qs, e)
                },
                {
                    let (qs, e, _) = random_site(&gpu, (rows[3], k), &mut rng);
                    (qs, e)
                },
            ];
            let scales = [0.011f32, 0.017, 0.023, 0.029];
            let part = |i: usize| Nvfp4Weight {
                qs: &sites[i].0,
                e: &sites[i].1,
                scale: scales[i],
            };
            let out = |n: usize| DeviceBuffer::<f32>::zeroed(stream, n).expect("output");
            let mut got = [out(rows[0]), out(rows[1]), out(rows[2]), out(rows[3])];
            let mut want = [out(rows[0]), out(rows[1]), out(rows[2]), out(rows[3])];
            for (i, w) in want.iter_mut().enumerate() {
                kernels
                    .enqueue_gemv_cols(stream, part(i), &act, w)
                    .expect("column-loop entry");
            }
            let [g0, g1, g2, g3] = &mut got;
            kernels
                .enqueue_gemv_quad(
                    stream,
                    [part(0), part(1), part(2), part(3)],
                    &act,
                    [g0, g1, g2, g3],
                )
                .expect("quad entry");
            stream.synchronize().expect("synchronized");
            for i in 0..4 {
                let (g, w) = (
                    got[i].to_host_vec(stream).expect("quad values"),
                    want[i].to_host_vec(stream).expect("column-loop values"),
                );
                for (r, (a, b)) in g.iter().zip(&w).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "{rows:?}x{k} tensor {i} row {r}: {a} against {b}"
                    );
                }
                assert!(
                    g.iter().any(|v| *v != 0.0),
                    "{rows:?}x{k} tensor {i}: all zero"
                );
            }
            eprintln!("quad {rows:?} x {k}: every row equal bit for bit");
        }
    }

    /// The W4A16 entry (each weight value decoded exactly to BF16, the columns rounded to BF16,
    /// the products on the tensor cores) is the f64 product of the rows as the file's rule
    /// dequantizes them and the columns' BF16 values, times the tensor scale: 250, 37, 16 and 5
    /// rows (tiles of 16 whole and not), widths of 52 and 3 steps of 128 values (a warp's last
    /// step part way through the block's eight, and fewer steps than warps), one to sixteen
    /// columns (inside the first n8 tile, at its end, inside the second and at its end), a
    /// subnormal UE4M3 scale in every 61st block, every output written; within 1e-5 relative RMS
    /// (f32 sums of up to 6,656 products: measured 1.8e-7). The quad entry over the four tensors
    /// is each one's single entry bit for bit. Mutants: a code word's halfwords swapped in the
    /// decode; the second sub-block read at the first's scale.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_w4a16_is_the_f64_product_of_the_bf16_columns() {
        const SCALE: f32 = 0.375;
        const ROWS: [usize; 4] = [250, 37, 16, 5];
        let gpu = crate::Gpu::with_device(0).expect("a Gpu on device 0");
        let stream = gpu.stream();
        let kernels = Nvfp4Kernels::load(gpu.context()).expect("NVFP4 kernels");
        let mut rng = crate::test_gguf::Rng(0x0f4a_16b0);
        let bf16 = |v: f32| {
            let b = v.to_bits();
            f32::from_bits(b.wrapping_add(0x7fff + ((b >> 16) & 1)) & 0xffff_0000)
        };
        for k in [6656, 384] {
            let tensors: Vec<_> = ROWS
                .iter()
                .map(|&rows| {
                    let mut bytes =
                        crate::test_gguf::nvfp4_random_scales(rows, k, &mut rng, 0x30..0x48);
                    for (b, block) in bytes.as_chunks_mut::<36>().0.iter_mut().enumerate() {
                        if b % 61 == 0 {
                            block[0] = 1 + rng.below(7) as u8;
                        }
                    }
                    let dec = crate::test_gguf::nvfp4_host_rows(&bytes, rows, k, 1.0);
                    let planes = repack::<Nvfp4>(&bytes, rows, k).unwrap_or_else(|e| panic!("{e}"));
                    let qs =
                        DeviceTensor::upload(stream, &planes.qs, rows, k / 8).expect("code plane");
                    let e =
                        DeviceTensor::upload(stream, &planes.e, rows, k / 64).expect("scale plane");
                    (dec, qs, e)
                })
                .collect();
            let weight = |i: usize| Nvfp4Weight {
                qs: &tensors[i].1,
                e: &tensors[i].2,
                scale: SCALE,
            };
            for m in [1, 2, 8, 9, 13, 16] {
                let x: Vec<f32> = (0..m * k).map(|_| rng.uni(-3.0, 3.0)).collect();
                let xd = DeviceBuffer::from_host(stream, &x).expect("columns");
                let mut xb = DeviceBuffer::<f32>::zeroed(stream, m * k / 2).expect("BF16 pairs");
                kernels
                    .enqueue_bf16_pairs(stream, &xd, m * k, gpu.unlabelled_sink(), &mut xb)
                    .expect("BF16 pairs launch");
                let mut single = Vec::new();
                for (i, (dec, ..)) in tensors.iter().enumerate() {
                    let rows = ROWS[i];
                    let mut y =
                        DeviceBuffer::from_host(stream, &vec![f32::NAN; m * rows]).expect("output");
                    kernels
                        .enqueue_w4a16(stream, weight(i), &xb, (m, k), &mut y)
                        .expect("W4A16 launch");
                    let y = y.to_host_vec(stream).expect("output read");
                    let (mut err, mut norm) = (0.0f64, 0.0f64);
                    for (c, col) in x.chunks_exact(k).enumerate() {
                        for (r, row) in dec.chunks_exact(k).enumerate() {
                            let want = row
                                .iter()
                                .zip(col)
                                .map(|(&a, &b)| f64::from(a) * f64::from(bf16(b)))
                                .sum::<f64>()
                                * f64::from(SCALE);
                            err += (f64::from(y[c * rows + r]) - want).powi(2);
                            norm += want * want;
                        }
                    }
                    let rel = (err / norm).sqrt();
                    println!("w4a16 k={k} m={m} rows={rows}: rel_rms {rel:.3e}");
                    assert!(rel <= 1e-5, "k={k} m={m} rows={rows}: rel_rms {rel:.3e}");
                    single.push(y);
                }
                let mut ys: Vec<DeviceBuffer<f32>> = ROWS
                    .iter()
                    .map(|&rows| {
                        DeviceBuffer::from_host(stream, &vec![f32::NAN; m * rows])
                            .expect("quad output")
                    })
                    .collect();
                let [y0, y1, y2, y3] = ys.as_mut_slice() else {
                    panic!("four quad outputs");
                };
                kernels
                    .enqueue_w4a16_quad(
                        stream,
                        [weight(0), weight(1), weight(2), weight(3)],
                        &xb,
                        (m, k),
                        [y0, y1, y2, y3],
                    )
                    .expect("quad launch");
                for (i, y) in ys.iter().enumerate() {
                    let got = y.to_host_vec(stream).expect("quad read");
                    assert!(
                        got.iter()
                            .zip(&single[i])
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "quad tensor {i} k={k} m={m}: not the single entry's bits"
                    );
                }
            }
        }
    }

    /// The Q4_K BF16 nibble trick `((q << 3) | 0x4180) - 16.0` produces exact
    /// BF16(q) for every 4-bit code `q in 0..=15` with zero cancellation.
    #[test]
    fn q4k_bf16_nibble_trick_is_exact_for_all_16_codes() {
        for q in 0u16..=15 {
            let p16 = f32::from_bits(u32::from((q << 3) | 0x4180) << 16);
            let got = p16 - 16.0;
            let want = f32::from(q);
            assert_eq!(got.to_bits(), want.to_bits(), "q={q}");
            assert_eq!(got.to_bits() & 0xffff, 0, "q={q} exact in bf16");
        }
    }

    /// `q4k_w4a16`, `q4k_w4a16_rm`, `q4k_w4a16_quad`, and `q4k_w4a16_gate_up_act_bf16`
    /// agree with the f64 dequantized Q4_K reference over BF16 columns across multiple
    /// row counts, widths and column counts (1..=16).
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_q4k_w4a16_is_the_f64_product_of_the_bf16_columns() {
        const ROWS: [usize; 4] = [250, 38, 16, 6];
        let gpu = crate::Gpu::with_device(0).expect("a Gpu on device 0");
        let stream = gpu.stream();
        let kernels = Nvfp4Kernels::load(gpu.context()).expect("NVFP4/Q4K W4A16 kernels");
        let mut rng = crate::test_gguf::Rng(0x9416_b001);
        let bf16 = |v: f32| {
            let b = v.to_bits();
            f32::from_bits(b.wrapping_add(0x7fff + ((b >> 16) & 1)) & 0xffff_0000)
        };
        let make_q4k = |rows: usize, k: usize, rng: &mut crate::test_gguf::Rng| {
            let n_sb = k / 256;
            let mut raw = vec![0u8; rows * n_sb * 144];
            for sb in raw.as_chunks_mut::<144>().0 {
                let d_bits = crate::flash::f32_to_f16_bits(rng.uni(0.01, 0.25));
                let dm_bits = crate::flash::f32_to_f16_bits(rng.uni(0.01, 0.25));
                sb[0..2].copy_from_slice(&d_bits.to_le_bytes());
                sb[2..4].copy_from_slice(&dm_bits.to_le_bytes());
                for b in &mut sb[4..144] {
                    *b = rng.below(256) as u8;
                }
            }
            let mut dec = vec![0.0f32; rows * k];
            for r in 0..rows {
                gguf::quant::dequant_row(
                    gguf::GgmlType::Q4_K,
                    &raw[r * n_sb * 144..(r + 1) * n_sb * 144],
                    &mut dec[r * k..(r + 1) * k],
                )
                .expect("dequant Q4_K row");
            }
            let words: Vec<u32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect();
            let dev = DeviceTensor::upload(stream, &words, rows, 36 * n_sb).expect("Q4_K tensor");
            (dec, dev)
        };
        for k in [6656, 512] {
            let tensors: Vec<_> = ROWS
                .iter()
                .map(|&rows| make_q4k(rows, k, &mut rng))
                .collect();
            for m in [1, 2, 8, 9, 13, 16] {
                let x: Vec<f32> = (0..m * k).map(|_| rng.uni(-3.0, 3.0)).collect();
                let xd = DeviceBuffer::from_host(stream, &x).expect("columns");
                let mut xb = DeviceBuffer::<f32>::zeroed(stream, m * k / 2).expect("BF16 pairs");
                kernels
                    .enqueue_bf16_pairs(stream, &xd, m * k, gpu.unlabelled_sink(), &mut xb)
                    .expect("BF16 pairs");
                let mut single = Vec::new();
                for (i, (dec, dev)) in tensors.iter().enumerate() {
                    let rows = ROWS[i];
                    let mut y =
                        DeviceBuffer::from_host(stream, &vec![f32::NAN; m * rows]).expect("y");
                    kernels
                        .enqueue_q4k_w4a16(stream, dev, &xb, (m, k), &mut y)
                        .expect("q4k_w4a16");
                    let y = y.to_host_vec(stream).expect("read y");
                    let mut y_rm =
                        DeviceBuffer::from_host(stream, &vec![f32::NAN; m * rows]).expect("y_rm");
                    kernels
                        .enqueue_q4k_w4a16_rm(stream, dev, &xb, (m, k), &mut y_rm)
                        .expect("q4k_w4a16_rm");
                    let y_rm = y_rm.to_host_vec(stream).expect("read y_rm");
                    let (mut err, mut norm) = (0.0f64, 0.0f64);
                    for (c, col) in x.chunks_exact(k).enumerate() {
                        for (r, row) in dec.chunks_exact(k).enumerate() {
                            assert_eq!(
                                y_rm[r * m + c].to_bits(),
                                y[c * rows + r].to_bits(),
                                "rm mismatch k={k} m={m} r={r} c={c}"
                            );
                            let want = row
                                .iter()
                                .zip(col)
                                .map(|(&a, &b)| f64::from(a) * f64::from(bf16(b)))
                                .sum::<f64>();
                            err += (f64::from(y[c * rows + r]) - want).powi(2);
                            norm += want * want;
                        }
                    }
                    let rel = (err / norm).sqrt();
                    println!("q4k_w4a16 k={k} m={m} rows={rows}: rel_rms {rel:.3e}");
                    // Exact FP32 scales & mins over BF16 columns: matches f64 reference within 1e-4!
                    assert!(rel <= 1e-4, "k={k} m={m} rows={rows}: rel_rms {rel:.3e}");
                    single.push(y);
                }
                let mut ys: Vec<DeviceBuffer<f32>> = ROWS
                    .iter()
                    .map(|&rows| {
                        DeviceBuffer::from_host(stream, &vec![f32::NAN; m * rows]).expect("quad y")
                    })
                    .collect();
                let [y0, y1, y2, y3] = ys.as_mut_slice() else {
                    panic!("four quad outputs");
                };
                kernels
                    .enqueue_q4k_w4a16_quad(
                        stream,
                        [&tensors[0].1, &tensors[1].1, &tensors[2].1, &tensors[3].1],
                        &xb,
                        (m, k),
                        [y0, y1, y2, y3],
                    )
                    .expect("q4k quad");
                for (i, y) in ys.iter().enumerate() {
                    let got = y.to_host_vec(stream).expect("read quad");
                    assert!(
                        got.iter()
                            .zip(&single[i])
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "q4k quad tensor {i} k={k} m={m} differs from single"
                    );
                }
                // Fused gate+up+silu+bf16 must match separate gate + up + act_bf16_pairs bit for bit.
                let (_, gdev) = make_q4k(ROWS[1], k, &mut rng);
                let (_, udev) = make_q4k(ROWS[1], k, &mut rng);
                let mut gbuf = DeviceBuffer::<f32>::zeroed(stream, m * ROWS[1]).expect("g");
                let mut ubuf = DeviceBuffer::<f32>::zeroed(stream, m * ROWS[1]).expect("u");
                let mut want =
                    DeviceBuffer::<f32>::zeroed(stream, m * ROWS[1] / 2).expect("want act");
                let mut got =
                    DeviceBuffer::<f32>::zeroed(stream, m * ROWS[1] / 2).expect("got act");
                kernels
                    .enqueue_q4k_w4a16(stream, &gdev, &xb, (m, k), &mut gbuf)
                    .expect("g");
                kernels
                    .enqueue_q4k_w4a16(stream, &udev, &xb, (m, k), &mut ubuf)
                    .expect("u");
                kernels
                    .enqueue_act_bf16_pairs(
                        stream,
                        (&gbuf, &ubuf),
                        m * ROWS[1],
                        crate::kquant::Act::SiluMul,
                        gpu.unlabelled_sink(),
                        &mut want,
                    )
                    .expect("act_bf16_pairs");
                kernels
                    .enqueue_q4k_w4a16_gate_up_act_bf16(
                        stream,
                        super::W4a16GateUpArgs {
                            gate: &gdev,
                            up: &udev,
                            xb: &xb,
                            m,
                            k,
                            act: crate::kquant::Act::SiluMul,
                            fault: gpu.unlabelled_sink(),
                            out: &mut got,
                        },
                    )
                    .expect("fused q4k gate_up");
                let want = want.to_host_vec(stream).expect("read want");
                let got = got.to_host_vec(stream).expect("read got");
                assert!(
                    got.iter()
                        .zip(&want)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "fused q4k gate_up_act_bf16 k={k} m={m} differs from separate"
                );
            }
        }
    }
}
