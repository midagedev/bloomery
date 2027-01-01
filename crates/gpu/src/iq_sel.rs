//! The i-quant expert-select entries over the file's own blocks, resident as
//! the KQuant word stream ([`crate::weights`]'s `DevWeight::KQuant`: the row
//! stream as little-endian u32 words, rows back to back, zero-padded at the
//! end) — the card leg of Qwen3.8 UD-Q3_K_XL's routed experts, where the
//! gate·up stacks are IQ3_XXS and the down stack IQ4_NL, and of GLM-5.3-Flash
//! UD-Q2_K_XL's, where gate·up and down are IQ2_XS, IQ3_XXS or IQ4_XS, of
//! unsloth's GLM-5.3-Flash UD-IQ4_XS, whose gate·up stacks are IQ3_S, of
//! Nemotron 3.5 Bolt's 24GB file, whose routed up and down stacks are IQ2_XXS
//! (experts without a gate, so both run as one-stack entries), of Muse
//! Spark's, whose gated gate·up and down stacks are IQ2_XXS, and of the
//! low-bit sets that mix IQ1_S, IQ1_M and IQ2_S (ISTA's DeepSeek-V4.1-Flash
//! 2.00 bpw set's IQ1_M experts, Unsloth's UD-IQ1_S and UD-IQ2_M):
//!
//! - `iq2_xxs_gate_up_sel`, `iq2_xs_gate_up_sel`, `iq2_s_gate_up_sel`,
//!   `iq1_s_gate_up_sel`, `iq1_m_gate_up_sel`, `iq3_xxs_gate_up_sel`,
//!   `iq3_s_gate_up_sel`, `iq4_xs_gate_up_sel`, `q1_0_gate_up_sel`,
//!   `q2_k_gate_up_sel`, `q2_0_gate_up_sel`: the
//!   [`crate::iq`] gate·up
//!   with its rule as a launch argument ([`crate::kquant::act`]), one warp a
//!   thread row, eight rows a 256-thread block; thread row `n = slot ·
//!   rows_per_expert + r` dots weight row `sel[slot] · rows_per_expert + r`
//!   of the gate stack and of the up stack with activation column `slot /
//!   slots_per_col` of a [`Q8Act`] and stores the checked activation
//!   ([`act::apply_checked`]) in `h[n]` from lane 0. Each row's dot is `iq.rs`'s rule exactly — the same
//!   lane split, grid words, integer factors and fused multiply-adds as the
//!   plane kernels — so a row's `g` equals `iq3_xxs_rows` /
//!   `iq4_xs_rows` over `IqFormat::repack` of the same row, bit for bit;
//!   only the reading differs (the raw-block windows below). IQ3_S, IQ2_S,
//!   IQ1_S, IQ1_M and Q1_0 have no plane kernels: their rows equal `iq.rs`'s host
//!   rule (`lane_partial_host`).
//!   IQ2_XXS's entry fills the block's shared table ([`Iq2XxsTab`]) as its
//!   `down_tab` entry does, ahead of any return.
//! - `iq2_xs_gemv_sel`, `iq2_s_gemv_sel`, `iq1_s_gemv_sel`, `iq1_m_gemv_sel`,
//!   `iq3_xxs_gemv_sel`, `iq3_s_gemv_sel`, `iq4_xs_gemv_sel`, `q1_0_gemv_sel`:
//!   the same
//!   per-row dot as a down — slot `s` dots the rows of expert `sel[s]` with
//!   column `s` of a [`Q8Act`] of at least `n_slots` columns (a
//!   [`crate::kquant::SelDown`]) and stores `y` from lane 0. Both callers
//!   share one decode and one dot ([`RawSb`]), so a down row is the gate·up's
//!   `g` for the same stack row and column.
//! - `q2_k_gemv_sel`, `q2_0_gemv_sel`: the same down over Q2_K's super-blocks
//!   (its row `q2_k_rows`' over `IqFormat::repack` of the same row, bit for
//!   bit) and over Q2_0's blocks, four a super-block. A dense matrix is one
//!   expert, slot `s` its column `s` (`site::kgemv`); Q2_0's routed down reads
//!   the 32-value activation instead (`q2_0_gemv_sel32`).
//! - `iq2_xxs_gemv_sel`: the down's body over IQ2_XXS with slot `s` reading
//!   column `s / slots_per_col` — a routed up (a token's slots share its
//!   column) and a down (`slots_per_col` 1) are the same entry
//!   ([`QuantSelKernels::enqueue_gemv_sel_cols`]). Its row equals
//!   `iq2_xxs_rows` over `IqFormat::repack` of the same row, bit for bit.
//! - `iq1_s_gemv_sel32`, `iq2_xxs_gemv_sel32`: the down's body over the
//!   32-value activation ([`down_sel32_body`]) — slot `s` dots the rows of
//!   expert `sel[s]` with column `s` of a [`Q8Blocks32`], each 32-value
//!   sub-block against its own block's scale (the words lie as a
//!   [`Q8Act`]'s, so the decode and the term are the downs' above): the
//!   relu² card leg's up and down over IQ1_S and IQ2_XXS (Amazon Ergo's
//!   1.8 bpw file, `kernels::relu2_iq_runs`). IQ2_XXS's fills its table as
//!   its other entries do.
//! - `iq4_nl_gemv_sel32`: [`crate::q8_0_sel32`]'s shape with IQ4_NL's
//!   18-byte blocks — slot `s` dots the rows of expert `sel[s]` with column
//!   `s` of a [`Q8Blocks32`], lane `b` owning block `b` of the row (warp
//!   stride) and adding `(A·d)·e` (`q8_0_row_dot32`'s term with this
//!   decoder).
//!
//! Raw-block windows. A super-block of absolute row `ra` (the expert's row
//! `sel[slot] · rows_per_expert + r`) starts at byte `ra · bb · n_sb + bb ·
//! hb`, `bb` the format's block bytes (IQ2_XXS 66, IQ2_XS 74, IQ2_S 82, IQ1_S 50, IQ1_M 56,
//! IQ3_XXS 98, IQ3_S 110, IQ4_XS 136, Q2_K 84, Q2_0 72: four blocks of 18, Q1_0 36: two
//! blocks of 18), and every field is
//! read through whole words:
//! - IQ2_XXS: `x` even; `d` as IQ3_XXS's, sub-block `ib`'s `idx` and `aux`
//!   words (`x + 2 + 8·ib`) two windows over the words that hold its eight
//!   bytes — the third word is the one holding the last byte, so no read
//!   leaves the sub-block (its bytes end the super-block at `ib` 7).
//! - IQ2_XS: `x` even; `d` as IQ3_XXS's, sub-block `ib`'s four u16 codes (`x +
//!   2 + 8·ib`) the same two windows over three words, its scale byte (`x + 66
//!   + ib`) one shifted word.
//! - IQ3_XXS: `x` even, so `d` (f16 at `x`) is one half of word `x >> 2`;
//!   sub-block `ib`'s eight index bytes (`x + 2 + 8·ib`) are two windows over
//!   three words, its `aux` word (`x + 66 + 4·ib`) one window over two —
//!   each `kquant::q8_0::q8_0_code(lo, hi, 8·(byte & 3))`, the parity-aware
//!   extraction `q8_0_sel32` reads `block_q8_0`'s fields with.
//! - IQ2_S: `x` even; `d` as IQ3_XXS's, sub-block `ib`'s four index bytes (`x +
//!   2 + 4·ib`) and four sign bytes (`x + 34 + 4·ib`) one window over two words
//!   each, its `qh` byte (`x + 66 + ib`) and scale byte (`x + 74 + ib`) one
//!   shifted word each. Group `l` is its index byte plus bits `2l ..` of `qh`
//!   as bits 8 and 9, signed by its raw sign byte; the factors `2(s & 15) + 1`
//!   (groups 0, 1) and `2(s >> 4) + 1` (groups 2, 3) and the scale `d/8`.
//! - IQ1_S: `x` even; `d` as IQ3_XXS's, sub-block `ib`'s four index bytes
//!   (`x + 2 + 4·ib`) one window over two words and its `qh` halfword (`x +
//!   34 + 2·ib`) half a word. The weights are int8 `8g ± 1` (the group's grid
//!   values and the halfword's delta sign), the factor `2s + 1` (`s` bits
//!   12..14) and the scale `d/8`: the integers ggml's `d·(2s + 1)·(g ± 1/8)`
//!   is made of.
//! - IQ1_M: 56-byte super-blocks are word-aligned; sub-block `ib`'s index
//!   bytes are word `x/4 + ib`, its `qh` halfword half of word `x/4 + 8 + ib/2`
//!   (a delta sign and three index bits a group, a nibble each), and the four
//!   scale halfwords words `x/4 + 12` and `x/4 + 13`, from whose top nibbles
//!   `d` is built; the two factors `2s + 1` are the 3-bit fields `6(ib & 1)`
//!   and `6(ib & 1) + 3` of halfword `ib/2`.
//! - IQ3_S: `x` even; `d` and the index bytes (`x + 2 + 8·ib`) as IQ3_XXS's;
//!   sub-block `ib`'s `qh` byte (`x + 66 + ib`) and scale byte (`x + 106 + ib/2`,
//!   nibble `ib & 1`) are one shifted word each, its four sign bytes (`x + 74 +
//!   4·ib`) one window over two words. Index `m` of the eight is its byte plus
//!   bit `m` of `qh`, signs bit `(4m + j) % 8` of sign byte `m / 2`, the
//!   factor `2s + 1` and the scale `d` itself.
//! - IQ4_XS: 136-byte super-blocks are word-aligned; `d | scales_h << 16` is
//!   word `x/4`, `scales_l` word `x/4 + 1`, sub-block `ib`'s code words
//!   `x/4 + 2 + 4·ib .. + 4`.
//! - Q2_K: 84-byte super-blocks are word-aligned; sub-block `ib`'s two scale
//!   bytes (low nibble the scale, high nibble the minimum of a 16-value half)
//!   are halfword `ib & 1` of word `x/4 + ib/2`, its codes bits `2(ib & 3) ..` of
//!   every byte of words `x/4 + 4 + 8·(ib/4) ..+ 8`, and `d | dmin << 16` word
//!   `x/4 + 20`.
//! - Q1_0: 36-byte super-blocks of two 18-byte blocks are word-aligned; block
//!   `h = ib/4` lies in the five words from `x/4 + 4h`, its `d` half `h` of the
//!   first and sub-block `ib`'s four code bytes the pair of words from `ib & 3`
//!   shifted by `16 + 16h` bits, a weight `±1` a bit.
//! - IQ4_NL: block `g` of the stream (`g = ra · k/32 + b`) starts at byte
//!   `18·g`; five words from word `9·g >> 1` cover it, `d` the half word `g`'s
//!   parity picks and code word `i < 4` the window `2 + 4i .. 2 + 4i + 4` of
//!   the block, `iq4_word`'s low- and high-nibble value words in `[lo0..lo3,
//!   hi0..hi3]` order (values `0..16` then `16..32`).
//! - Q2_0 over the 128-value activation: block `ib / 2` of the four at `x + 18·
//!   (ib/2)`, `d` one half of a word, the half's eight code bytes two windows as
//!   IQ2_XXS's, each byte's four codes the values `code − 1` of one dp4a word.
//! - Q2_0 (a plain 64-value block type) over the 32-value activation, beside
//!   IQ4_NL: block `g` of the stream (`g = ra · k/64 + b/2`) starts at
//!   byte `18·g`; the same five words cover it, and the 32-value half `b & 1`
//!   is the eight code bytes `2 + 8·(b & 1) ..` of the block, each byte
//!   spreading its four 2-bit codes to the four byte lanes of one dp4a word
//!   ([`spread2`]). The codes are `0..=3` for the values `code − 1`, so the
//!   block's integer dot is the chain's `A` minus the activation block's code
//!   sum `s`.
//!
//! Ids, as the K-quant family ([`crate::kquant::sel`]). [`HOST`] is a slot
//! the host tier serves: the slot's warps return before their first load,
//! write nothing and raise nothing. Any other id at or past the stack's
//! expert count raises [`FaultSite::ExpertId`] first (warp-uniform, before
//! the first weight load); the gate·up writes NaN into its rows of `h`, the
//! down leaves its rows of `y` as they were.
//!
//! A non-finite `d` poisons its row, never a finite value: a NaN `d` makes
//! every product of its block NaN, and an inf `d` makes the row's sums ±inf —
//! NaN once the row's terms cancel (both signs in one row) or through the
//! gate·up's rule (`silu(−inf)` is NaN in both of [`Act`]'s rules). The raw
//! bytes carry what the file wrote: unlike `IqFormat::repack`, which refuses
//! a non-finite scale at load, these entries read it and give the row to the
//! arithmetic.
//!
//! Activations. The gate·up's columns are a [`Q8Act`]'s q4 permutation and
//! the down's a [`Q8Blocks32`]'s 32-value blocks, both quantized by the
//! engine's own quantizers; a column a quantizer refused holds a NaN scale
//! and NaNs every row that reads it.
//!
//! The kernel wrappers are written by [`crate::quant_sel`]'s `quant_sel_module!`,
//! one line a format; this file holds the decoders ([`RawSb`]), the generic
//! bodies, the IQ4_NL and Q2_0 entries and the launchers.

use crate::cores::half_to_f32;
use crate::fault::{FaultSink, FaultSite};
use crate::flash::half_bits_to_f32;
use crate::hybrid::HOST;
use crate::iq::{
    ActCols, Iq2XxsTab, byte_sum_halves, dp4_all, dp4_halves, iq1_group, iq1m_scale_bits,
    iq2_group, iq2s_group, iq2xxs_sub, iq3_group, iq3s_group, iq4_word, unit_signs4, x_words,
};
use crate::kquant::SelDown;
use crate::kquant::act::{self, Act};
use crate::kquant::q8_0::q8_0_code;
use crate::q5::{Q8Blocks32, q5_a_chain};
use crate::quant_sel::{QuantSelKernels, RawType};
use crate::tensor::{DeviceTensor, Q8Act};
use crate::{GpuError, launch_u32};
use cuda_core::{CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::vector::U32x2;
use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread, warp};
use cuda_host::cuda_module;
use gguf::iq_tables::KVALUES_IQ4NL;
use gguf::quant::GgmlType;
use runtime::words::stream_words;

pub use crate::quant_sel::{ROWS_PER_BLOCK, THREADS};

/// Bytes of one `block_iq4_nl` (32 values).
pub const IQ4_NL_BLOCK_BYTES: usize = 18;

// ---------------------------------------------------------------- device

/// A format's raw super-block: its file bytes and one sub-block's decode into
/// the plane rule's inputs, for the gate·up and the down entries alike.
pub(crate) trait RawSb {
    /// File bytes per 256-value super-block.
    const BB: usize;
    /// The integer factors a sub-block's `dp4a` sums are scaled by: one for a
    /// 32-value sub-block (IQ3_XXS, IQ4_XS), one a 16-value half for IQ2_XS.
    type Fac: Copy;

    /// What the decode reads besides the stream: IQ2_XXS's block table
    /// ([`Iq2XxsTab`]), nothing (`()`) for the other formats.
    type Tab: Copy;

    /// The stream words that hold a sub-block, as read.
    type Raw: Copy;

    /// The words that hold sub-block `ib` of the super-block starting at byte `x`. The
    /// caller keeps `x` even (IQ2_XS, IQ3_XXS) or word-aligned (IQ4_XS) and the
    /// block's `Self::BB` bytes from `x` inside `w`'s stream (rust-quality R28:
    /// a crate-internal fn over unchecked reads under a caller-kept boundary).
    fn load(w: &[u32], x: usize, ib: usize) -> Self::Raw;

    /// [`RawSb::load`] of a stream that starts on 16 bytes: a format whose super-blocks keep a
    /// wider alignment than a word's reads its words in fewer loads.
    #[inline(always)]
    fn load_wide(w: &[u32], x: usize, ib: usize) -> Self::Raw {
        Self::load(w, x, ib)
    }

    /// Sub-block `ib` of the super-block starting at byte `x` out of its words `raw`
    /// ([`RawSb::load`] at the same `x` and `ib`): its eight
    /// weight words in value order, its factors and its scale `d` — the values
    /// `iq2_xs_lane_partials` / `iq3_xxs_lane_partials` / `iq4_xs_lane_partials`
    /// compute from the planes, so the fma that consumes them is theirs.
    fn decode(raw: Self::Raw, x: usize, ib: usize, tab: Self::Tab) -> ([u32; 8], Self::Fac, f32);

    /// [`RawSb::decode`] of [`RawSb::load`], under its contract.
    #[inline(always)]
    fn sub(w: &[u32], x: usize, ib: usize, tab: Self::Tab) -> ([u32; 8], Self::Fac, f32) {
        Self::decode(Self::load(w, x, ib), x, ib, tab)
    }

    /// The sub-block's integer sum `I` of the plane rule: the factors times
    /// the `dp4a` chains of the weight words `wv` against the activation words
    /// `xw`.
    fn dot(wv: &[u32; 8], fac: Self::Fac, xw: &[u32; 8]) -> i32;

    /// The lane's sum `f` with the sub-block's term: `fma(d·d_x, I, f)`, `(wv,
    /// fac, d)` what [`RawSb::sub`] gave and `(xw, dx)` the activation's words
    /// and scale. A format with a minimum folds its second term here.
    #[inline(always)]
    fn fold(f: f32, (wv, fac, d): (&[u32; 8], Self::Fac, f32), (xw, dx): (&[u32; 8], f32)) -> f32 {
        let i = Self::dot(wv, fac, xw);
        (d * dx).mul_add(i as f32, f)
    }
}

/// IQ2_XS's raw super-block ([`RawSb`]).
pub(crate) struct Iq2Xs;

impl RawSb for Iq2Xs {
    const BB: usize = 74;
    type Fac = (i32, i32);
    type Tab = ();
    type Raw = [u32; 5];

    #[inline(always)]
    fn load(w: &[u32], x: usize, ib: usize) -> Self::Raw {
        let at = x + 2 + 8 * ib;
        let (i0, sa) = (at >> 2, x + 66 + ib);
        // SAFETY: the whole super-block lies inside the stream by this fn's
        // contract, and every word read below holds one of its bytes: x is
        // even, so the f16 at x is one half of word x >> 2; bytes at .. at + 8
        // (the sub-block's four u16 codes) lie inside it, so the three words of
        // their window do; the scale byte x + 66 + ib is one more.
        unsafe {
            [
                *w.get_unchecked(x >> 2),
                *w.get_unchecked(i0),
                *w.get_unchecked(i0 + 1),
                *w.get_unchecked(i0 + 2),
                *w.get_unchecked(sa >> 2),
            ]
        }
    }

    #[inline(always)]
    fn decode(raw: [u32; 5], x: usize, ib: usize, _: ()) -> ([u32; 8], (i32, i32), f32) {
        let [dw, v0, v1, v2, sw] = raw;
        let sh = 8 * ((x + 2 + 8 * ib) & 3) as u32;
        let sa = x + 66 + ib;
        let d = half_bits_to_f32((dw >> (8 * (x & 2) as u32)) as u16) * 0.125;
        let (c0, c1) = (q8_0_code(v0, v1, sh), q8_0_code(v1, v2, sh));
        let s = (sw >> (8 * (sa & 3) as u32)) & 0xff;
        let (w0, w1) = iq2_group(c0 & 0xffff);
        let (w2, w3) = iq2_group(c0 >> 16);
        let (w4, w5) = iq2_group(c1 & 0xffff);
        let (w6, w7) = iq2_group(c1 >> 16);
        (
            [w0, w1, w2, w3, w4, w5, w6, w7],
            ((2 * (s & 15) + 1) as i32, (2 * (s >> 4) + 1) as i32),
            d,
        )
    }

    #[inline(always)]
    fn dot(wv: &[u32; 8], fac: (i32, i32), xw: &[u32; 8]) -> i32 {
        let (s0, s1) = dp4_halves(wv, xw);
        fac.0 * s0 + fac.1 * s1
    }
}

/// IQ2_XXS's raw super-block ([`RawSb`]), decoded through the block's
/// table ([`Iq2XxsTab`], which its entry fills).
pub(crate) struct Iq2Xxs;

impl RawSb for Iq2Xxs {
    const BB: usize = 66;
    type Fac = i32;
    type Tab = Iq2XxsTab;
    type Raw = [u32; 4];

    #[inline(always)]
    fn load(w: &[u32], x: usize, ib: usize) -> Self::Raw {
        let at = x + 2 + 8 * ib;
        let i0 = at >> 2;
        // SAFETY: the whole super-block lies inside the stream by this fn's
        // contract, and every word read below holds one of its bytes: x is
        // even, so the f16 at x is one half of word x >> 2; at is even, so
        // the sub-block's bytes at .. at + 8 start in word i0 and end in word
        // (at + 7) >> 2 (i0 + 1 when at is a word start, i0 + 2 otherwise).
        unsafe {
            [
                *w.get_unchecked(x >> 2),
                *w.get_unchecked(i0),
                *w.get_unchecked(i0 + 1),
                *w.get_unchecked((at + 7) >> 2),
            ]
        }
    }

    #[inline(always)]
    fn decode(raw: [u32; 4], x: usize, ib: usize, tab: Iq2XxsTab) -> ([u32; 8], i32, f32) {
        let [dw, v0, v1, v2] = raw;
        let sh = 8 * ((x + 2 + 8 * ib) & 3) as u32;
        let d = half_bits_to_f32((dw >> (8 * (x & 2) as u32)) as u16) * 0.125;
        let (wv, ai) = iq2xxs_sub(q8_0_code(v0, v1, sh), q8_0_code(v1, v2, sh), tab);
        (wv, ai, d)
    }

    #[inline(always)]
    fn dot(wv: &[u32; 8], fac: i32, xw: &[u32; 8]) -> i32 {
        fac * dp4_all(wv, xw)
    }
}

/// IQ2_S's raw super-block ([`RawSb`]).
pub(crate) struct Iq2S;

impl RawSb for Iq2S {
    const BB: usize = 82;
    type Fac = (i32, i32);
    type Tab = ();
    type Raw = [u32; 7];

    #[inline(always)]
    fn load(w: &[u32], x: usize, ib: usize) -> Self::Raw {
        let (at, sg, qa, sa) = (x + 2 + 4 * ib, x + 34 + 4 * ib, x + 66 + ib, x + 74 + ib);
        // SAFETY: the whole super-block lies inside the stream by this fn's
        // contract, and every word read below holds one of its bytes: x is
        // even, so the f16 at x is one half of word x >> 2; the sub-block's
        // four index bytes at .. at + 4 and four sign bytes sg .. sg + 4 lie
        // inside it, so the two words of each window do; so do the qh byte qa
        // and the scale byte sa.
        unsafe {
            [
                *w.get_unchecked(x >> 2),
                *w.get_unchecked(at >> 2),
                *w.get_unchecked((at >> 2) + 1),
                *w.get_unchecked(sg >> 2),
                *w.get_unchecked((sg >> 2) + 1),
                *w.get_unchecked(qa >> 2),
                *w.get_unchecked(sa >> 2),
            ]
        }
    }

    #[inline(always)]
    fn decode(raw: [u32; 7], x: usize, ib: usize, _: ()) -> ([u32; 8], (i32, i32), f32) {
        let [dw, i0, i1, s0, s1, qw, sw] = raw;
        let (at, sg, qa, sa) = (x + 2 + 4 * ib, x + 34 + 4 * ib, x + 66 + ib, x + 74 + ib);
        let d = half_bits_to_f32((dw >> (8 * (x & 2) as u32)) as u16) * 0.125;
        let c = q8_0_code(i0, i1, 8 * (at & 3) as u32);
        let sgn = q8_0_code(s0, s1, 8 * (sg & 3) as u32);
        let qh = (qw >> (8 * (qa & 3) as u32)) & 0xff;
        let s = (sw >> (8 * (sa & 3) as u32)) & 0xff;
        let idx = |l: u32| ((c >> (8 * l)) & 0xff) | ((qh << (8 - 2 * l)) & 0x300);
        let (w0, w1) = iq2s_group(idx(0), sgn);
        let (w2, w3) = iq2s_group(idx(1), sgn >> 8);
        let (w4, w5) = iq2s_group(idx(2), sgn >> 16);
        let (w6, w7) = iq2s_group(idx(3), sgn >> 24);
        (
            [w0, w1, w2, w3, w4, w5, w6, w7],
            ((2 * (s & 15) + 1) as i32, (2 * (s >> 4) + 1) as i32),
            d,
        )
    }

    #[inline(always)]
    fn dot(wv: &[u32; 8], fac: (i32, i32), xw: &[u32; 8]) -> i32 {
        let (s0, s1) = dp4_halves(wv, xw);
        fac.0 * s0 + fac.1 * s1
    }
}

/// IQ1_S's raw super-block ([`RawSb`]): int8 weights `8g ± 1` and the scale
/// `2s + 1`, so `d/8` is its f32 scale.
pub(crate) struct Iq1S;

impl RawSb for Iq1S {
    const BB: usize = 50;
    type Fac = i32;
    type Tab = ();
    type Raw = [u32; 4];

    #[inline(always)]
    fn load(w: &[u32], x: usize, ib: usize) -> Self::Raw {
        let (at, qa) = (x + 2 + 4 * ib, x + 34 + 2 * ib);
        // SAFETY: the whole super-block lies inside the stream by this fn's
        // contract, and every word read below holds one of its bytes: x is
        // even, so the f16 at x is one half of word x >> 2; the sub-block's
        // four index bytes at .. at + 4 lie inside it, so the two words of
        // their window do; qa is even, so the qh halfword at qa is one half
        // of word qa >> 2.
        unsafe {
            [
                *w.get_unchecked(x >> 2),
                *w.get_unchecked(at >> 2),
                *w.get_unchecked((at >> 2) + 1),
                *w.get_unchecked(qa >> 2),
            ]
        }
    }

    #[inline(always)]
    fn decode(raw: [u32; 4], x: usize, ib: usize, _: ()) -> ([u32; 8], i32, f32) {
        let [dw, i0, i1, qw] = raw;
        let (at, qa) = (x + 2 + 4 * ib, x + 34 + 2 * ib);
        let d = half_bits_to_f32((dw >> (8 * (x & 2) as u32)) as u16) * 0.125;
        let c = q8_0_code(i0, i1, 8 * (at & 3) as u32);
        let h = (qw >> (8 * (qa & 3) as u32)) & 0xffff;
        let neg = h & 0x8000 != 0;
        let idx = |l: u32| ((c >> (8 * l)) & 0xff) | (((h >> (3 * l)) & 7) << 8);
        let (w0, w1) = iq1_group(idx(0), neg);
        let (w2, w3) = iq1_group(idx(1), neg);
        let (w4, w5) = iq1_group(idx(2), neg);
        let (w6, w7) = iq1_group(idx(3), neg);
        (
            [w0, w1, w2, w3, w4, w5, w6, w7],
            (2 * ((h >> 12) & 7) + 1) as i32,
            d,
        )
    }

    #[inline(always)]
    fn dot(wv: &[u32; 8], fac: i32, xw: &[u32; 8]) -> i32 {
        fac * dp4_all(wv, xw)
    }
}

/// IQ1_M's raw super-block ([`RawSb`]): IQ1_S's weights with a delta sign per
/// group and two scales a sub-block, one a 16-value half. Its 56 bytes keep
/// every super-block word-aligned.
pub(crate) struct Iq1M;

impl RawSb for Iq1M {
    const BB: usize = 56;
    type Fac = (i32, i32);
    type Tab = ();
    type Raw = [u32; 4];

    #[inline(always)]
    fn load(w: &[u32], x: usize, ib: usize) -> Self::Raw {
        let wb = x >> 2;
        // SAFETY: x is a multiple of 56, so wb is a word of the stream and the
        // whole super-block (words wb .. wb + 14) lies inside it by this fn's
        // contract: word wb + ib holds the sub-block's four index bytes, word
        // wb + 8 + ib/2 its qh halfword, and words wb + 12 and wb + 13 the
        // four scale halfwords.
        unsafe {
            [
                *w.get_unchecked(wb + ib),
                *w.get_unchecked(wb + 8 + (ib >> 1)),
                *w.get_unchecked(wb + 12),
                *w.get_unchecked(wb + 13),
            ]
        }
    }

    #[inline(always)]
    fn decode(raw: [u32; 4], _: usize, ib: usize, _: ()) -> ([u32; 8], (i32, i32), f32) {
        let [c, qw, s01, s23] = raw;
        let hq = (qw >> (16 * (ib & 1) as u32)) & 0xffff;
        let sc: [u16; 4] = [
            s01 as u16,
            (s01 >> 16) as u16,
            s23 as u16,
            (s23 >> 16) as u16,
        ];
        let d = half_bits_to_f32(iq1m_scale_bits(sc)) * 0.125;
        // Halfword ib/2 by select, not by index: a runtime index into `sc`
        // would put it in local memory.
        let sw = if ib >= 4 { s23 } else { s01 };
        let three = ((sw >> (16 * ((ib >> 1) & 1) as u32)) & 0xffff) >> (6 * (ib & 1) as u32);
        let group = |l: u32| {
            let nib = (hq >> (4 * l)) & 15;
            iq1_group(((c >> (8 * l)) & 0xff) | ((nib & 7) << 8), nib & 8 != 0)
        };
        let (w0, w1) = group(0);
        let (w2, w3) = group(1);
        let (w4, w5) = group(2);
        let (w6, w7) = group(3);
        (
            [w0, w1, w2, w3, w4, w5, w6, w7],
            (
                (2 * (three & 7) + 1) as i32,
                (2 * ((three >> 3) & 7) + 1) as i32,
            ),
            d,
        )
    }

    #[inline(always)]
    fn dot(wv: &[u32; 8], fac: (i32, i32), xw: &[u32; 8]) -> i32 {
        let (s0, s1) = dp4_halves(wv, xw);
        fac.0 * s0 + fac.1 * s1
    }
}

/// The words holding the first and the last of the four bytes at `byte`: one
/// word twice when `byte` is a word start. A window that ends its block must
/// not name the word after it, which for a stack's last block lies past the
/// stream (`gemm`'s `win` has the same rule).
#[inline(always)]
fn window4(byte: usize) -> (usize, usize) {
    (byte >> 2, (byte + 3) >> 2)
}

/// IQ3_XXS's raw super-block ([`RawSb`]).
pub(crate) struct Iq3Xxs;

impl RawSb for Iq3Xxs {
    const BB: usize = 98;
    type Fac = i32;
    type Tab = ();
    type Raw = [u32; 6];

    #[inline(always)]
    fn load(w: &[u32], x: usize, ib: usize) -> Self::Raw {
        let i0 = (x + 2 + 8 * ib) >> 2;
        let (a0, a1) = window4(x + 66 + 4 * ib);
        // SAFETY: the whole super-block lies inside the stream by this fn's
        // contract, and every word read below holds one of its bytes: x is
        // even, so the f16 at x is one half of word x >> 2; the sub-block's
        // eight index bytes from x + 2 + 8 * ib lie inside it, so the three
        // words of their window do; so do the words holding the first and the
        // last of the aux word's four bytes.
        unsafe {
            [
                *w.get_unchecked(x >> 2),
                *w.get_unchecked(i0),
                *w.get_unchecked(i0 + 1),
                *w.get_unchecked(i0 + 2),
                *w.get_unchecked(a0),
                *w.get_unchecked(a1),
            ]
        }
    }

    #[inline(always)]
    fn decode(raw: [u32; 6], x: usize, ib: usize, _: ()) -> ([u32; 8], i32, f32) {
        let [dw, v0, v1, v2, a0, a1] = raw;
        let d = half_bits_to_f32((dw >> (8 * (x & 2) as u32)) as u16) * 0.25;
        let sh = 8 * ((x + 2 + 8 * ib) & 3) as u32;
        let (cw0, cw1) = (q8_0_code(v0, v1, sh), q8_0_code(v1, v2, sh));
        let ax = q8_0_code(a0, a1, 8 * ((x + 66 + 4 * ib) & 3) as u32);
        let ai = (2 * (ax >> 28) + 1) as i32;
        let (w0, w1) = iq3_group(cw0, cw0 >> 8, ax);
        let (w2, w3) = iq3_group(cw0 >> 16, cw0 >> 24, ax >> 7);
        let (w4, w5) = iq3_group(cw1, cw1 >> 8, ax >> 14);
        let (w6, w7) = iq3_group(cw1 >> 16, cw1 >> 24, ax >> 21);
        ([w0, w1, w2, w3, w4, w5, w6, w7], ai, d)
    }

    #[inline(always)]
    fn dot(wv: &[u32; 8], fac: i32, xw: &[u32; 8]) -> i32 {
        fac * dp4_all(wv, xw)
    }
}

/// IQ3_S's raw super-block ([`RawSb`]).
pub(crate) struct Iq3S;

impl RawSb for Iq3S {
    const BB: usize = 110;
    type Fac = i32;
    type Tab = ();
    type Raw = [u32; 8];

    #[inline(always)]
    fn load(w: &[u32], x: usize, ib: usize) -> Self::Raw {
        let at = x + 2 + 8 * ib;
        let i0 = at >> 2;
        let (qa, sa, ga) = (x + 66 + ib, x + 106 + (ib >> 1), x + 74 + 4 * ib);
        // SAFETY: the whole super-block lies inside the stream by this fn's
        // contract, and every word read below holds one of its bytes: x is
        // even, so the f16 at x is one half of word x >> 2; the sub-block's
        // eight index bytes at .. at + 8 lie inside it, so the three words of
        // their window do; so do the qh byte qa, the scale byte sa and the
        // four sign bytes ga .. ga + 4 (ga is even, a window over two words).
        unsafe {
            [
                *w.get_unchecked(x >> 2),
                *w.get_unchecked(i0),
                *w.get_unchecked(i0 + 1),
                *w.get_unchecked(i0 + 2),
                *w.get_unchecked(qa >> 2),
                *w.get_unchecked(sa >> 2),
                *w.get_unchecked(ga >> 2),
                *w.get_unchecked((ga >> 2) + 1),
            ]
        }
    }

    #[inline(always)]
    fn decode(raw: [u32; 8], x: usize, ib: usize, _: ()) -> ([u32; 8], i32, f32) {
        let [dw, v0, v1, v2, qw, sw, g0, g1] = raw;
        let sh = 8 * ((x + 2 + 8 * ib) & 3) as u32;
        let (qa, sa, ga) = (x + 66 + ib, x + 106 + (ib >> 1), x + 74 + 4 * ib);
        let d = half_bits_to_f32((dw >> (8 * (x & 2) as u32)) as u16);
        let (cw0, cw1) = (q8_0_code(v0, v1, sh), q8_0_code(v1, v2, sh));
        let sg = q8_0_code(g0, g1, 8 * (ga & 3) as u32);
        let qh = (qw >> (8 * (qa & 3) as u32)) & 0xff;
        let s = (sw >> (8 * (sa & 3) as u32 + 4 * (ib & 1) as u32)) & 15;
        let (w0, w1) = iq3s_group(cw0, qh, 0, sg);
        let (w2, w3) = iq3s_group(cw0, qh, 2, sg >> 8);
        let (w4, w5) = iq3s_group(cw1, qh, 4, sg >> 16);
        let (w6, w7) = iq3s_group(cw1, qh, 6, sg >> 24);
        ([w0, w1, w2, w3, w4, w5, w6, w7], (2 * s + 1) as i32, d)
    }

    #[inline(always)]
    fn dot(wv: &[u32; 8], fac: i32, xw: &[u32; 8]) -> i32 {
        fac * dp4_all(wv, xw)
    }
}

/// IQ4_XS's raw super-block ([`RawSb`]).
pub(crate) struct Iq4Xs;

impl RawSb for Iq4Xs {
    const BB: usize = 136;
    type Fac = i32;
    type Tab = ();
    type Raw = [u32; 6];

    #[inline(always)]
    fn load(w: &[u32], x: usize, ib: usize) -> Self::Raw {
        let w0 = x >> 2;
        let c = w0 + 2 + 4 * ib;
        // SAFETY: words w0 and w0 + 1 (d | scales_h << 16 and scales_l) and
        // c .. c + 3 (sub-block ib's sixteen code bytes) lie inside the
        // super-block, word w0 + 33 its last, by this fn's contract.
        unsafe {
            [
                *w.get_unchecked(w0),
                *w.get_unchecked(w0 + 1),
                *w.get_unchecked(c),
                *w.get_unchecked(c + 1),
                *w.get_unchecked(c + 2),
                *w.get_unchecked(c + 3),
            ]
        }
    }

    /// The header and each half of the code bytes in one load: 136-byte super-blocks keep every
    /// one of the three on 8 bytes.
    #[inline(always)]
    fn load_wide(w: &[u32], x: usize, ib: usize) -> Self::Raw {
        let w0 = x >> 2;
        let c = w0 + 2 + 4 * ib;
        // SAFETY: the words [`RawSb::load`] reads, inside the stream by its contract; x is a
        // multiple of 136 from a stream on 16 bytes, so words w0, c and c + 2 start on 8.
        let (h, l, r) = unsafe {
            (
                (*w.as_ptr().add(w0).cast::<U32x2>()).0,
                (*w.as_ptr().add(c).cast::<U32x2>()).0,
                (*w.as_ptr().add(c + 2).cast::<U32x2>()).0,
            )
        };
        [h[0], h[1], l[0], l[1], r[0], r[1]]
    }

    #[inline(always)]
    fn decode(raw: [u32; 6], _: usize, ib: usize, _: ()) -> ([u32; 8], i32, f32) {
        let [m0, sl, q0, q1, q2, q3] = raw;
        let d = half_bits_to_f32(m0 as u16);
        let s = ib as u32;
        let ls = ((sl >> (8 * (s >> 1) + 4 * (s & 1))) & 15) | (((m0 >> (16 + 2 * s)) & 3) << 4);
        let ai = ls as i32 - 32;
        let (l0, h0) = iq4_word(q0);
        let (l1, h1) = iq4_word(q1);
        let (l2, h2) = iq4_word(q2);
        let (l3, h3) = iq4_word(q3);
        ([l0, l1, l2, l3, h0, h1, h2, h3], ai, d)
    }

    #[inline(always)]
    fn dot(wv: &[u32; 8], fac: i32, xw: &[u32; 8]) -> i32 {
        fac * dp4_all(wv, xw)
    }
}

/// What a Q2_K sub-block's sums are scaled by: the scale and the minimum of
/// each 16-value half, and the super-block's `dmin`.
#[derive(Clone, Copy)]
pub(crate) struct Q2kFac {
    k: (i32, i32),
    m: (i32, i32),
    dmin: f32,
}

impl Q2kFac {
    /// The halves' scales, their minimums and `dmin`.
    #[inline(always)]
    pub(crate) fn parts(self) -> ((i32, i32), (i32, i32), f32) {
        (self.k, self.m, self.dmin)
    }
}

/// Q2_K's raw super-block ([`RawSb`]), its rule `iq::q2_k_lane_partials`':
/// `f = fma(d·d_x, SA, f)` then `f = fma(−(dmin·d_x), SM, f)`, `SA` the halves'
/// scales times their code sums and `SM` their minimums times the activation's
/// sums.
pub(crate) struct Q2k;

impl RawSb for Q2k {
    const BB: usize = 84;
    type Fac = Q2kFac;
    type Tab = ();
    type Raw = [u32; 10];

    #[inline(always)]
    fn load(w: &[u32], x: usize, ib: usize) -> Self::Raw {
        let w0 = x >> 2;
        let c = w0 + 4 + 8 * (ib >> 2);
        // SAFETY: the super-block is words w0 .. w0 + 21, inside the stream by
        // this fn's contract (84-byte super-blocks keep x word-aligned): the
        // scale halfword of ib < 8 in words w0 .. w0 + 4, the 128-value half's
        // eight code words c .. c + 8 in w0 + 4 .. w0 + 20, and d | dmin << 16
        // word w0 + 20.
        unsafe {
            [
                *w.get_unchecked(w0 + (ib >> 1)),
                *w.get_unchecked(w0 + 20),
                *w.get_unchecked(c),
                *w.get_unchecked(c + 1),
                *w.get_unchecked(c + 2),
                *w.get_unchecked(c + 3),
                *w.get_unchecked(c + 4),
                *w.get_unchecked(c + 5),
                *w.get_unchecked(c + 6),
                *w.get_unchecked(c + 7),
            ]
        }
    }

    #[inline(always)]
    fn decode(raw: [u32; 10], _: usize, ib: usize, _: ()) -> ([u32; 8], Q2kFac, f32) {
        let [sw, dw, v0, v1, v2, v3, v4, v5, v6, v7] = raw;
        let sc = sw >> (16 * (ib & 1) as u32);
        let fs = 2 * (ib & 3) as u32;
        let two = 0x0303_0303;
        (
            [
                (v0 >> fs) & two,
                (v1 >> fs) & two,
                (v2 >> fs) & two,
                (v3 >> fs) & two,
                (v4 >> fs) & two,
                (v5 >> fs) & two,
                (v6 >> fs) & two,
                (v7 >> fs) & two,
            ],
            Q2kFac {
                k: ((sc & 15) as i32, ((sc >> 8) & 15) as i32),
                m: (((sc >> 4) & 15) as i32, ((sc >> 12) & 15) as i32),
                dmin: half_bits_to_f32((dw >> 16) as u16),
            },
            half_bits_to_f32(dw as u16),
        )
    }

    #[inline(always)]
    fn dot(wv: &[u32; 8], fac: Q2kFac, xw: &[u32; 8]) -> i32 {
        let (q0, q1) = dp4_halves(wv, xw);
        fac.k.0 * q0 + fac.k.1 * q1
    }

    #[inline(always)]
    fn fold(f: f32, (wv, fac, d): (&[u32; 8], Q2kFac, f32), (xw, dx): (&[u32; 8], f32)) -> f32 {
        let sa = Self::dot(wv, fac, xw);
        let (b0, b1) = byte_sum_halves(xw);
        let sm = fac.m.0 * b0 + fac.m.1 * b1;
        let f = (d * dx).mul_add(sa as f32, f);
        (-(fac.dmin * dx)).mul_add(sm as f32, f)
    }
}

/// Q2_0's four blocks of 64 values as a super-block ([`RawSb`]): sub-block
/// `ib` is half `ib & 1` of block `ib >> 1`, and its weight bytes are the
/// values `code − 1` themselves, so the term takes no activation sum and no
/// factor.
pub(crate) struct Q2_0;

impl RawSb for Q2_0 {
    const BB: usize = 4 * Q2_0_BLOCK_BYTES;
    type Fac = ();
    type Tab = ();
    type Raw = [u32; 4];

    #[inline(always)]
    fn load(w: &[u32], x: usize, ib: usize) -> Self::Raw {
        let b = x + Q2_0_BLOCK_BYTES * (ib >> 1);
        let at = b + 2 + 8 * (ib & 1);
        let i0 = at >> 2;
        // SAFETY: the whole super-block lies inside the stream by this fn's
        // contract, and every word read below holds one of its bytes: b is
        // even, so the f16 at b is one half of word b >> 2; at is even, so
        // the half's code bytes at .. at + 8 start in word i0 and end in word
        // (at + 7) >> 2 (i0 + 1 when at is a word start, i0 + 2 otherwise).
        unsafe {
            [
                *w.get_unchecked(b >> 2),
                *w.get_unchecked(i0),
                *w.get_unchecked(i0 + 1),
                *w.get_unchecked((at + 7) >> 2),
            ]
        }
    }

    #[inline(always)]
    fn decode(raw: [u32; 4], x: usize, ib: usize, _: ()) -> ([u32; 8], (), f32) {
        let [dw, v0, v1, v2] = raw;
        let b = x + Q2_0_BLOCK_BYTES * (ib >> 1);
        let sh = 8 * ((b + 2 + 8 * (ib & 1)) & 3) as u32;
        let d = half_bits_to_f32((dw >> (8 * (b & 2) as u32)) as u16);
        let (c0, c1) = (q8_0_code(v0, v1, sh), q8_0_code(v1, v2, sh));
        (
            [
                q2_0_values(c0),
                q2_0_values(c0 >> 8),
                q2_0_values(c0 >> 16),
                q2_0_values(c0 >> 24),
                q2_0_values(c1),
                q2_0_values(c1 >> 8),
                q2_0_values(c1 >> 16),
                q2_0_values(c1 >> 24),
            ],
            (),
            d,
        )
    }

    #[inline(always)]
    fn dot(wv: &[u32; 8], _: (), xw: &[u32; 8]) -> i32 {
        dp4_all(wv, xw)
    }
}

/// Q1_0's two blocks of 128 values as a super-block ([`RawSb`]): sub-block
/// `ib` is four of block `ib >> 2`'s sixteen code bytes, a weight `±1` a bit
/// under the block's own `d`, so the term takes no factor.
pub(crate) struct Q1_0;

/// Bytes of one `block_q1_0` (128 values).
pub const Q1_0_BLOCK_BYTES: usize = 18;

impl RawSb for Q1_0 {
    const BB: usize = 2 * Q1_0_BLOCK_BYTES;
    type Fac = ();
    type Tab = ();
    type Raw = [u32; 3];

    #[inline(always)]
    fn load(w: &[u32], x: usize, ib: usize) -> Self::Raw {
        let wb = (x >> 2) + 4 * (ib >> 2);
        let c = wb + (ib & 3);
        // SAFETY: the super-block is words x/4 .. x/4 + 9, inside the stream by
        // this fn's contract (36-byte super-blocks keep x word-aligned): block
        // `ib >> 2` lies in the five words from wb, its d in one half of the first
        // and the sub-block's four code bytes across c and c + 1.
        unsafe {
            [
                *w.get_unchecked(wb),
                *w.get_unchecked(c),
                *w.get_unchecked(c + 1),
            ]
        }
    }

    #[inline(always)]
    fn decode(raw: Self::Raw, _: usize, ib: usize, _: ()) -> ([u32; 8], (), f32) {
        let [dw, lo, hi] = raw;
        let half = ib >> 2;
        let c = q8_0_code(lo, hi, 16 + 16 * half as u32);
        (
            [
                unit_signs4(c),
                unit_signs4(c >> 4),
                unit_signs4(c >> 8),
                unit_signs4(c >> 12),
                unit_signs4(c >> 16),
                unit_signs4(c >> 20),
                unit_signs4(c >> 24),
                unit_signs4(c >> 28),
            ],
            (),
            half_bits_to_f32((dw >> (16 * half as u32)) as u16),
        )
    }

    #[inline(always)]
    fn dot(wv: &[u32; 8], _: (), xw: &[u32; 8]) -> i32 {
        dp4_all(wv, xw)
    }
}

/// The body of a gate·up entry over a gate stack of raw format `G` and an up
/// stack of raw format `U` (module doc; one format in the `quant_sel` entries,
/// two in `gate_up_pair.rs`'s): thread row
/// `n = slot · rows_per_expert + r` dots weight row `sel[slot] ·
/// rows_per_expert + r` of both stacks with activation column `slot /
/// slots_per_col` — each dot `iq.rs`'s lane rule over the raw blocks — and
/// stores the checked activation ([`act::apply_checked`]) in `h[n]` from
/// lane 0.
///
/// The caller keeps the entry's launch contract over its `n_slots` slots:
/// the stacks hold `G::BB`- and `U::BB`-byte super-block streams of `n_experts ·
/// rows_per_expert` rows of `n_sb` super-blocks, `slots_per_col >= 1`,
/// `n_slots <= m_cols · slots_per_col`, the activation planes `m_cols`
/// columns of `256 · n_grp` q words and `2 · n_sb` scales (`n_grp =
/// ceil(n_sb / 4)`), `sel.len() >= n_slots`, `h.len() >= n_slots ·
/// rows_per_expert`; `row < n_slots · rows_per_expert` is the calling warp's
/// row (one warp a row), all 32 lanes of the warp here; `tabs` are `G`'s and
/// `U`'s tables, filled by the entry before any return
/// (rust-quality R28: a crate-internal fn over unchecked reads under a
/// caller-kept boundary).
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
)]
#[inline(always)]
pub(crate) fn gate_up_sel_body<G: RawSb, U: RawSb>(
    wg: &[u32],
    wu: &[u32],
    q: &[u32],
    d8: &[f32],
    sel: &[u32],
    n_experts: u32,
    rows_per_expert: u32,
    slots_per_col: u32,
    n_sb: u32,
    n_grp: u32,
    act: u32,
    limit: f32,
    fault: FaultSink,
    row: usize,
    h: &mut DisjointSlice<f32>,
    (tab_g, tab_u): (G::Tab, U::Tab),
) {
    // In u32: the launchers bound n_slots · rows_per_expert to u32, and a
    // usize division is a 64-bit emulation ahead of the first weight load.
    let (r, slot) = (
        row as u32 % rows_per_expert,
        (row as u32 / rows_per_expert) as usize,
    );
    // SAFETY: slot < n_slots <= sel.len() by this fn's contract; the load is
    // warp-uniform (the warp's lanes share `row`, hence `slot`), so the
    // returns below never diverge a warp.
    let id = unsafe { *sel.get_unchecked(slot) };
    let lane = warp::lane_id() as usize;
    if id >= n_experts {
        if id != HOST && lane == 0 {
            fault.raise(FaultSite::ExpertId);
            // SAFETY: row < n_slots · rows_per_expert <= h.len() by this fn's
            // contract; only lane 0 of the warp writes h[row].
            unsafe { *h.get_unchecked_mut(row) = f32::NAN };
        }
        return;
    }
    let row_abs = id as usize * rows_per_expert as usize + r as usize;
    let col = (slot as u32 / slots_per_col) as usize;
    let a = ActCols {
        q,
        d8,
        q0: col * 256 * n_grp as usize,
        q_col: 0,
        d0: col * 2 * n_sb as usize,
        d_col: 0,
    };
    let n_sub = 8 * n_sb as usize;
    let base_g = row_abs * G::BB * n_sb as usize;
    let base_u = row_abs * U::BB * n_sb as usize;
    let (mut fg, mut fu) = (0.0f32, 0.0f32);
    let mut b = lane;
    while b < n_sub {
        let xg = base_g + G::BB * (b >> 3);
        let xu = base_u + U::BB * (b >> 3);
        // SAFETY: b < n_sub, so super-block b >> 3 of row row_abs is inside
        // both stacks by this fn's contract; column col < m_cols because
        // slot < n_slots <= m_cols · slots_per_col; all 32 lanes of the warp
        // are here (both returns above are warp-uniform).
        let ((xw, dx), (wgw, gai, gd), (wuw, uai, ud)) = unsafe {
            (
                a.col(0, b),
                G::sub(wg, xg, b & 7, tab_g),
                U::sub(wu, xu, b & 7, tab_u),
            )
        };
        fg = G::fold(fg, (&wgw, gai, gd), (&xw, dx));
        fu = U::fold(fu, (&wuw, uai, ud), (&xw, dx));
        b += 32;
    }
    let g = warp::reduce_sum_f32(fg);
    let u = warp::reduce_sum_f32(fu);
    if lane == 0 {
        // SAFETY: row < n_slots · rows_per_expert <= h.len() by this fn's
        // contract; only lane 0 of the warp writes h[row].
        unsafe { *h.get_unchecked_mut(row) = act::apply_checked(act, limit, g, u, fault) };
    }
}

/// Rows a warp of a raw down takes. A row of two super-blocks is sixteen
/// sub-blocks, half a warp's lanes: a warp takes two such rows, a half each,
/// so that the launch holds half the warps and no lane idles. Every other row
/// is a warp's own. Both rows are one expert's, so an odd expert keeps one.
#[inline(always)]
pub(crate) fn down_warp_rows(n_sb: u32, rows_per_expert: u32) -> u32 {
    if n_sb == 2 && rows_per_expert & 1 == 0 {
        2
    } else {
        1
    }
}

/// The body of a down entry over raw format `D` (module doc): output row `n =
/// slot · rows_per_expert + r` is weight row `sel[slot] · rows_per_expert +
/// r` dotted with activation column `slot / slots_per_col` of a [`Q8Act`] — the
/// gate·up body's walk and term over one stack. Warp `at` takes the
/// [`down_warp_rows`] rows from `at` times that many, each on its own lanes,
/// and stores `y[n]` from the row's first lane: the same bits either way, the
/// second half of a lone row's lanes adding zeros. The downs pass
/// `slots_per_col` 1 (column `slot`).
///
/// The caller keeps the entry's launch contract over its `n_slots` slots: the
/// stack holds `D::BB`-byte super-block streams of `n_experts ·
/// rows_per_expert` rows of `n_sb` super-blocks, `slots_per_col >= 1`, the
/// activation planes at least `ceil(n_slots / slots_per_col)` columns of `256
/// · n_grp` q words and `2 · n_sb` scales (`n_grp = ceil(n_sb / 4)`),
/// `sel.len() >= n_slots`, `y.len() >= n_slots · rows_per_expert`; the rows of
/// warp `at` lie below `n_slots · rows_per_expert`, no two warps share an `at`, and
/// all 32 lanes of the warp are here; `tab` is `D`'s table, filled by the entry
/// before any return (rust-quality R28: a crate-internal fn over unchecked
/// reads under a caller-kept boundary).
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
)]
#[inline(always)]
pub(crate) fn down_sel_body<D: RawSb>(
    w: &[u32],
    q: &[u32],
    d8: &[f32],
    sel: &[u32],
    n_experts: u32,
    rows_per_expert: u32,
    slots_per_col: u32,
    n_sb: u32,
    n_grp: u32,
    fault: FaultSink,
    at: usize,
    y: &mut DisjointSlice<f32>,
    tab: D::Tab,
) {
    let lane = warp::lane_id() as usize;
    let two = down_warp_rows(n_sb, rows_per_expert) == 2;
    // The row's sub-block this lane starts at: its lane of the warp, or of its half.
    let (row, b0) = if two {
        (2 * at + (lane >> 4), lane & 15)
    } else {
        (at, lane)
    };
    // In u32: the launchers bound n_slots · rows_per_expert to u32, and a
    // usize division is a 64-bit emulation ahead of the first weight load.
    let (r, slot) = (
        row as u32 % rows_per_expert,
        (row as u32 / rows_per_expert) as usize,
    );
    // SAFETY: slot < n_slots <= sel.len() by this fn's contract; the load is
    // warp-uniform (the warp's rows are one expert's, hence one `slot`), so
    // the returns below never diverge a warp.
    let id = unsafe { *sel.get_unchecked(slot) };
    if id >= n_experts {
        if id != HOST && lane == 0 {
            fault.raise(FaultSite::ExpertId);
        }
        return;
    }
    let row_abs = id as usize * rows_per_expert as usize + r as usize;
    let col = (slot as u32 / slots_per_col) as usize;
    let a = ActCols {
        q,
        d8,
        q0: col * 256 * n_grp as usize,
        q_col: 0,
        d0: col * 2 * n_sb as usize,
        d_col: 0,
    };
    let n_sub = 8 * n_sb as usize;
    let base = row_abs * D::BB * n_sb as usize;
    let mut f = 0.0f32;
    let mut b = b0;
    while b < n_sub {
        let x = base + D::BB * (b >> 3);
        // SAFETY: b < n_sub, so super-block b >> 3 of row row_abs is inside
        // the stack by this fn's contract; column col < ceil(n_slots /
        // slots_per_col) of the activation.
        let ((xw, dx), (wv, fac, d)) = unsafe { (a.col(0, b), D::sub(w, x, b & 7, tab)) };
        f = D::fold(f, (&wv, fac, d), (&xw, dx));
        b += 32;
    }
    // `warp::reduce_sum_f32`'s butterfly, its first step only where the row has all 32 lanes.
    let mut sum = f;
    if !two {
        sum += warp::shuffle_xor_f32(sum, 16);
    }
    sum += warp::shuffle_xor_f32(sum, 8);
    sum += warp::shuffle_xor_f32(sum, 4);
    sum += warp::shuffle_xor_f32(sum, 2);
    sum += warp::shuffle_xor_f32(sum, 1);
    if b0 == 0 {
        // SAFETY: row < n_slots · rows_per_expert <= y.len() by this fn's
        // contract; of the lanes that share a row only its first writes y[row].
        unsafe { *y.get_unchecked_mut(row) = sum };
    }
}

/// The body of a down entry over raw format `D` and the 32-value activation
/// (module doc, `down32`): [`down_sel_body`]'s walk, decode and term with slot
/// `slot` reading column `slot` of a [`Q8Blocks32`], whose q8 words lie as a
/// [`Q8Act`]'s (sub-block `b`'s eight words at `256·(b >> 5) + (b & 31) +
/// 32·i` of the column) and whose scale is the sub-block's own (`8·n_sb` a
/// column) instead of a 128-value group's. Thread row `n = slot ·
/// rows_per_expert + r` dots weight row `sel[slot] · rows_per_expert + r`
/// and stores `y[n]` from lane 0. The relu² leg's up and down are both this
/// entry (the up's columns repeat the token's row once a slot).
///
/// The caller keeps the entry's launch contract over its `n_slots` slots: the
/// stack holds `D::BB`-byte super-block streams of `n_experts ·
/// rows_per_expert` rows of `n_sb` super-blocks, the activation planes at
/// least `n_slots` columns of `256 · n_grp` q words and `8 · n_sb` scales
/// (`n_grp = ceil(n_sb / 4)`, so `256 · n_grp` is the [`Q8Blocks32`]'s
/// `q_stride`), `sel.len() >= n_slots`, `y.len() >= n_slots ·
/// rows_per_expert`; `row < n_slots · rows_per_expert` is the calling warp's
/// row (one warp a row), all 32 lanes of the warp here; `tab` is `D`'s table,
/// filled by the entry before any return (rust-quality R28: a crate-internal
/// fn over unchecked reads under a caller-kept boundary).
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
)]
#[inline(always)]
pub(crate) fn down_sel32_body<D: RawSb>(
    w: &[u32],
    q: &[u32],
    d8: &[f32],
    sel: &[u32],
    n_experts: u32,
    rows_per_expert: u32,
    n_sb: u32,
    n_grp: u32,
    fault: FaultSink,
    row: usize,
    y: &mut DisjointSlice<f32>,
    tab: D::Tab,
) {
    // In u32: the launchers bound n_slots · rows_per_expert to u32, and a
    // usize division is a 64-bit emulation ahead of the first weight load.
    let (r, slot) = (
        row as u32 % rows_per_expert,
        (row as u32 / rows_per_expert) as usize,
    );
    // SAFETY: slot < n_slots <= sel.len() by this fn's contract; the load is
    // warp-uniform (the warp's lanes share `row`, hence `slot`), so the
    // returns below never diverge a warp.
    let id = unsafe { *sel.get_unchecked(slot) };
    let lane = warp::lane_id() as usize;
    if id >= n_experts {
        if id != HOST && lane == 0 {
            fault.raise(FaultSite::ExpertId);
        }
        return;
    }
    let row_abs = id as usize * rows_per_expert as usize + r as usize;
    let n_sub = 8 * n_sb as usize;
    let (q0, d0) = (slot * 256 * n_grp as usize, slot * n_sub);
    let base = row_abs * D::BB * n_sb as usize;
    let mut f = 0.0f32;
    let mut b = lane;
    while b < n_sub {
        let x = base + D::BB * (b >> 3);
        // SAFETY: b < n_sub, so super-block b >> 3 of row row_abs is inside
        // the stack by this fn's contract; column slot < n_slots of the
        // activation, whose words q0 + 256·(b >> 5) + (b & 31) + 224 stay
        // inside the column's 256 · n_grp (b < 8 · n_sb <= 32 · n_grp) and
        // whose scale d0 + b inside its 8 · n_sb; all 32 lanes of the warp
        // are here (the returns above are warp-uniform).
        let ((xw, dx), (wv, fac, d)) = unsafe {
            (
                x_words(q, d8, q0 + 256 * (b >> 5) + (b & 31), d0 + b),
                D::sub(w, x, b & 7, tab),
            )
        };
        f = D::fold(f, (&wv, fac, d), (&xw, dx));
        b += 32;
    }
    let sum = warp::reduce_sum_f32(f);
    if lane == 0 {
        // SAFETY: row < n_slots · rows_per_expert <= y.len() by this fn's
        // contract; only lane 0 of the warp writes y[row].
        unsafe { *y.get_unchecked_mut(row) = sum };
    }
}

/// One IQ4_NL row's dot with activation column `col`, lane `lane`'s partial
/// (the caller reduces over the warp): lane `b` takes blocks `b, b + 32, ..`
/// of row `row_abs` and adds each block's `(A·d)·e` (module doc).
///
/// The caller keeps `2 · w.len() >= 9 · (row_abs + 1) · k_blocks` (the
/// stream holds the row's last block, whose five words end inside it),
/// `q.len() >= (col + 1) · q_stride` with `q_stride >= 256 ·
/// ceil(k_blocks / 32)`, `d8.len() >= (col + 1) · k_blocks` (rust-quality
/// R28: a crate-internal fn over unchecked reads under a caller-kept
/// boundary).
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
)]
#[inline(always)]
pub(crate) fn iq4_nl_row_dot32(
    w: &[u32],
    q: &[u32],
    d8: &[f32],
    k_blocks: usize,
    q_stride: usize,
    row_abs: usize,
    col: usize,
    lane: usize,
) -> f32 {
    let g0 = row_abs * k_blocks;
    let q0 = col * q_stride;
    let d8b0 = col * k_blocks;
    let mut f0 = 0.0f32;
    let mut b = lane;
    while b < k_blocks {
        let g = g0 + b;
        let wb = (9 * g) >> 1;
        let odd = (g & 1) as u32;
        // SAFETY: block g's bytes are 18·g .. 18·g + 18, inside the stream's
        // words by this fn's contract (g < (row_abs + 1) · k_blocks); the
        // last of its five words, wb + 4, is the word of its last byte.
        let v = unsafe {
            [
                *w.get_unchecked(wb),
                *w.get_unchecked(wb + 1),
                *w.get_unchecked(wb + 2),
                *w.get_unchecked(wb + 3),
                *w.get_unchecked(wb + 4),
            ]
        };
        let d = half_to_f32((v[0] >> (16 * odd)) as u16);
        let sh = 16 + 16 * odd;
        let cw = [
            q8_0_code(v[0], v[1], sh),
            q8_0_code(v[1], v[2], sh),
            q8_0_code(v[2], v[3], sh),
            q8_0_code(v[3], v[4], sh),
        ];
        let (l0, h0) = iq4_word(cw[0]);
        let (l1, h1) = iq4_word(cw[1]);
        let (l2, h2) = iq4_word(cw[2]);
        let (l3, h3) = iq4_word(cw[3]);
        let wv = [l0, l1, l2, l3, h0, h1, h2, h3];
        // SAFETY: d8b0 + b < (col + 1) · k_blocks <= d8.len() by this fn's
        // contract.
        let e = unsafe { *d8.get_unchecked(d8b0 + b) };
        // SAFETY: q5_a_chain's window: q0 + 256·(b >> 5) + (b & 31) + 224 <
        // q0 + 256·((b >> 5) + 1) <= q0 + q_stride <= q.len(), by this fn's
        // `# Safety` and b < k_blocks.
        let a = unsafe { q5_a_chain(&wv, q, q0 + 256 * (b >> 5) + (b & 31)) };
        f0 += (a as f32 * d) * e;
        b += 32;
    }
    f0
}

/// Bytes of one `block_q2_0` (64 values): the f16 `d`, then 16 code bytes.
pub const Q2_0_BLOCK_BYTES: usize = 18;

/// The four 2-bit codes of the low byte of `x` as the four byte lanes of a
/// word, lane `k` holding code `(x >> 2k) & 3`.
#[inline(always)]
pub(crate) fn spread2(x: u32) -> u32 {
    let y = (x & 0xff) | ((x & 0xff) << 12);
    (y | (y << 6)) & 0x0303_0303
}

/// The four values `code − 1` (`-1..=2`) of the low byte of `x`, one a byte
/// lane: 1 taken off each code under a guard bit no borrow passes.
#[inline(always)]
pub(crate) fn q2_0_values(x: u32) -> u32 {
    ((spread2(x) | 0x8080_8080) - 0x0101_0101) ^ 0x8080_8080
}

/// One Q2_0 row's dot with activation column `col`, lane `lane`'s partial
/// (the caller reduces over the warp): lane `b` takes the 32-value blocks `b,
/// b + 32, ..` of row `row_abs` (block `b` is half `b & 1` of the row's 64-value
/// block `b >> 1`) and adds each block's `((A − s)·d)·e`, `A` the dp4a chain of
/// the half's eight code words (each of four codes `0..=3`, [`spread2`])
/// against the column's int8 words and `s` the column block's code sum, so
/// `A − s` is the exact integer dot of the values `code − 1` (`-1..=2`).
///
/// A block starts 0 or 2 mod 4 of the stream (18 bytes), so its five covering
/// words are read and the codes funnelled out of them.
///
/// # Safety
///
/// The caller keeps `k_blocks` even, `4 · w.len() >= 9 · (row_abs + 1) ·
/// k_blocks` (the stream holds the row's last block, whose five words end
/// inside it), `q.len() >= (col + 1) · q_stride` with `q_stride >= 256 ·
/// ceil(k_blocks / 32)`, `d8.len()` and `s8.len() >= (col + 1) · k_blocks`.
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
)]
#[inline(always)]
pub(crate) unsafe fn q2_0_row_dot32(
    w: &[u32],
    (q, d8, s8): (&[u32], &[f32], &[i32]),
    k_blocks: usize,
    q_stride: usize,
    row_abs: usize,
    col: usize,
    lane: usize,
) -> f32 {
    let g0 = row_abs * k_blocks;
    let q0 = col * q_stride;
    let d8b0 = col * k_blocks;
    let mut f0 = 0.0f32;
    let mut b = lane;
    while b < k_blocks {
        let blk = (g0 + b) >> 1;
        let wb = (9 * blk) >> 1;
        let odd = (blk & 1) as u32;
        // SAFETY: block `blk`'s bytes are 18·blk .. 18·blk + 18, inside the
        // stream's words by this fn's contract (blk < (row_abs + 1) ·
        // k_blocks / 2); the last of its five words, wb + 4, is the word of
        // its last byte.
        let v = unsafe {
            [
                *w.get_unchecked(wb),
                *w.get_unchecked(wb + 1),
                *w.get_unchecked(wb + 2),
                *w.get_unchecked(wb + 3),
                *w.get_unchecked(wb + 4),
            ]
        };
        let d = half_to_f32((v[0] >> (16 * odd)) as u16);
        let sh = 16 + 16 * odd;
        // The half's eight code bytes: bytes 0..8 of the block's codes for
        // the first half, 8..16 for the second.
        let (a0, a1, a2) = if b & 1 == 0 {
            (v[0], v[1], v[2])
        } else {
            (v[2], v[3], v[4])
        };
        let c0 = q8_0_code(a0, a1, sh);
        let c1 = q8_0_code(a1, a2, sh);
        let cw = [
            spread2(c0),
            spread2(c0 >> 8),
            spread2(c0 >> 16),
            spread2(c0 >> 24),
            spread2(c1),
            spread2(c1 >> 8),
            spread2(c1 >> 16),
            spread2(c1 >> 24),
        ];
        // SAFETY: d8b0 + b < (col + 1) · k_blocks <= d8.len(), s8.len() by
        // this fn's contract.
        let (e, sum) = unsafe { (*d8.get_unchecked(d8b0 + b), *s8.get_unchecked(d8b0 + b)) };
        // SAFETY: q5_a_chain's window: q0 + 256·(b >> 5) + (b & 31) + 224 <
        // q0 + 256·((b >> 5) + 1) <= q0 + q_stride <= q.len(), by this fn's
        // contract and b < k_blocks.
        let a = unsafe { q5_a_chain(&cw, q, q0 + 256 * (b >> 5) + (b & 31)) };
        f0 += ((a - sum) as f32 * d) * e;
        b += 32;
    }
    f0
}

#[cuda_module]
pub(crate) mod blk32_kernels {
    use super::*;

    /// The IQ4_NL down `_sel` of 32-value blocks ([`iq4_nl_row_dot32`]): one
    /// warp per output row, eight rows per 256-thread block; thread row `n =
    /// slot · rows_per_expert + r` stores `y[n]`, the dot of weight row
    /// `sel[slot] · rows_per_expert + r` with column `slot` of the 32-value
    /// q8_1 activation. Ids: module doc.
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
            2 * w.len() >= n_experts * rows_per_expert * 9 * k_blocks,
            q.len() >= n_slots * q_stride,
            d8.len() >= n_slots * k_blocks,
            sel.len() >= n_slots,
            y.len() >= n_slots * rows_per_expert
        )
    )]
    pub fn iq4_nl_gemv_sel32(
        w: &[u32],
        q: &[u32],
        d8: &[f32],
        sel: &[u32],
        k_blocks: u32,
        q_stride: u32,
        n_experts: u32,
        rows_per_expert: u32,
        n_slots: u32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get() % THREADS as usize;
        let row = (thread::index_1d().get() / THREADS as usize) * ROWS_PER_BLOCK + t / 32;
        if row >= n_slots as usize * rows_per_expert as usize {
            return;
        }
        // In u32: the launchers bound n_slots · rows_per_expert to u32, and a
        // usize division is a 64-bit emulation ahead of the first weight load.
        let (r, slot) = (
            row as u32 % rows_per_expert,
            (row as u32 / rows_per_expert) as usize,
        );
        // SAFETY: slot < n_slots <= sel.len() by the launch contract; the
        // load is warp-uniform (all 32 lanes of the warp share `row`, hence
        // `slot`), so the returns below never diverge a warp.
        let id = unsafe { *sel.get_unchecked(slot) };
        let lane = warp::lane_id() as usize;
        if id >= n_experts {
            if id != HOST && lane == 0 {
                fault.raise(FaultSite::ExpertId);
            }
            return;
        }
        let row_abs = id as usize * rows_per_expert as usize + r as usize;
        // row_abs < n_experts · rows_per_expert rows, so the stream holds
        // its last block by the launch contract; column slot < n_slots of
        // the activation, and the host passes the activation's own q_stride
        // (>= 256 · ceil(k_blocks/32)).
        let f0 = iq4_nl_row_dot32(
            w,
            q,
            d8,
            k_blocks as usize,
            q_stride as usize,
            row_abs,
            slot,
            lane,
        );
        let s0 = warp::reduce_sum_f32(f0);
        if lane == 0 {
            // SAFETY: row < n_slots · rows_per_expert <= y.len() by the
            // launch contract; only lane 0 of the warp writes y[row].
            unsafe {
                *y.get_unchecked_mut(row) = s0;
            }
        }
    }

    /// The Q2_0 down `_sel` of 32-value blocks ([`q2_0_row_dot32`]): one warp
    /// per output row, eight rows per 256-thread block, as
    /// `iq4_nl_gemv_sel32`. `k_blocks` is even (K a multiple of 64). Ids:
    /// module doc.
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
            4 * w.len() >= n_experts * rows_per_expert * 9 * k_blocks,
            q.len() >= n_slots * q_stride,
            d8.len() >= n_slots * k_blocks,
            s8.len() >= n_slots * k_blocks,
            sel.len() >= n_slots,
            y.len() >= n_slots * rows_per_expert
        )
    )]
    pub fn q2_0_gemv_sel32(
        w: &[u32],
        q: &[u32],
        d8: &[f32],
        s8: &[i32],
        sel: &[u32],
        k_blocks: u32,
        q_stride: u32,
        n_experts: u32,
        rows_per_expert: u32,
        n_slots: u32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get() % THREADS as usize;
        let row = (thread::index_1d().get() / THREADS as usize) * ROWS_PER_BLOCK + t / 32;
        if row >= n_slots as usize * rows_per_expert as usize {
            return;
        }
        // In u32, as the IQ4_NL entry: the launcher bounds n_slots ·
        // rows_per_expert to u32.
        let (r, slot) = (
            row as u32 % rows_per_expert,
            (row as u32 / rows_per_expert) as usize,
        );
        // SAFETY: slot < n_slots <= sel.len() by the launch contract; the
        // load is warp-uniform (all 32 lanes of the warp share `row`, hence
        // `slot`), so the returns below never diverge a warp.
        let id = unsafe { *sel.get_unchecked(slot) };
        let lane = warp::lane_id() as usize;
        if id >= n_experts {
            if id != HOST && lane == 0 {
                fault.raise(FaultSite::ExpertId);
            }
            return;
        }
        let row_abs = id as usize * rows_per_expert as usize + r as usize;
        // SAFETY: row_abs < n_experts · rows_per_expert rows, so the stream
        // holds its last block by the launch contract; column slot < n_slots
        // of the activation, and the host passes the activation's own
        // q_stride (>= 256 · ceil(k_blocks/32)).
        let f0 = unsafe {
            q2_0_row_dot32(
                w,
                (q, d8, s8),
                k_blocks as usize,
                q_stride as usize,
                row_abs,
                slot,
                lane,
            )
        };
        let s0 = warp::reduce_sum_f32(f0);
        if lane == 0 {
            // SAFETY: row < n_slots · rows_per_expert <= y.len() by the
            // launch contract; only lane 0 of the warp writes y[row].
            unsafe {
                *y.get_unchecked_mut(row) = s0;
            }
        }
    }
}

// ------------------------------------------------------------------ host

/// Lane `lane`'s partial of one IQ4_NL row on the host, [`iq4_nl_row_dot32`]'s
/// transcription: the same words, windows, block order and term arithmetic,
/// the nibbles read through `KVALUES_IQ4NL` instead of the register table
/// (the integer sums are exact either way, so the two agree bit for bit).
/// Past the first pass of a lane (more than 32 blocks a row) the device
/// folds `(a·d)·e` into the running sum with one fused multiply-add, so the
/// transcription does.
/// `xq` is the column's int8 codes in value order, `d8` its block scales.
#[allow(
    clippy::too_many_arguments,
    reason = "the device core's twin: one argument each (rust-quality R8)"
)]
#[must_use]
pub fn iq4_nl_row_dot32_host(
    w: &[u32],
    xq: &[i8],
    d8: &[f32],
    k_blocks: usize,
    row_abs: usize,
    lane: usize,
) -> f32 {
    let kv = |c: u8| i64::from(KVALUES_IQ4NL[usize::from(c & 15)]);
    let mut f0 = 0.0f32;
    let mut b = lane;
    while b < k_blocks {
        let g = row_abs * k_blocks + b;
        let wb = (9 * g) >> 1;
        let odd = (g & 1) as u32;
        let v = [w[wb], w[wb + 1], w[wb + 2], w[wb + 3], w[wb + 4]];
        let d = half_to_f32((v[0] >> (16 * odd)) as u16);
        let sh = 16 + 16 * odd;
        let mut a = 0i64;
        for i in 0..4 {
            let cwi = q8_0_code(v[i], v[i + 1], sh);
            for by in 0..4 {
                let byte = (cwi >> (8 * by)) as u8;
                a += kv(byte & 15) * i64::from(xq[32 * b + 4 * i + by]);
                a += kv(byte >> 4) * i64::from(xq[32 * b + 16 + 4 * i + by]);
            }
        }
        let e = d8[b];
        f0 = (a as f32 * d).mul_add(e, f0);
        b += 32;
    }
    f0
}

/// Lane `lane`'s partial of one Q2_0 row on the host, [`q2_0_row_dot32`]'s
/// transcription from the layout: the codes read bit by bit from the block's
/// bytes as `code − 1` and summed against the column's int8 codes (the device
/// sums `A − s` of the unsigned codes, the same integer), each block adding
/// `(a·d)·e` into the running sum with one fused multiply-add as the device's
/// contraction does. `xq` is the column's int8 codes in value order, `d8` its
/// block scales.
#[must_use]
pub fn q2_0_row_dot32_host(
    w: &[u32],
    xq: &[i8],
    d8: &[f32],
    k_blocks: usize,
    row_abs: usize,
    lane: usize,
) -> f32 {
    let byte = |i: usize| (w[i >> 2] >> (8 * (i & 3))) as u8;
    let mut f0 = 0.0f32;
    let mut b = lane;
    while b < k_blocks {
        let g = row_abs * k_blocks + b;
        let (blk, half) = (g >> 1, g & 1);
        let x = Q2_0_BLOCK_BYTES * blk;
        let d = half_to_f32(u16::from_le_bytes([byte(x), byte(x + 1)]));
        let mut a = 0i64;
        for i in 0..8 {
            let code_byte = byte(x + 2 + 8 * half + i);
            for k in 0..4 {
                let code = i64::from((code_byte >> (2 * k)) & 3) - 1;
                a += code * i64::from(xq[32 * b + 4 * i + k]);
            }
        }
        f0 = (a as f32 * d).mul_add(d8[b], f0);
        b += 32;
    }
    f0
}

// -------------------------------------------------------------- launcher

/// A gate·up launch ([`QuantSelKernels::enqueue_gate_up`]).
pub struct IqGateUp<'a> {
    /// The format of both stacks: IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M, IQ3_XXS, IQ3_S,
    /// IQ4_XS, Q1_0, Q2_K or Q2_0.
    pub ty: GgmlType,
    /// The gate stack: `n_experts · rows_per_expert` rows of the file's
    /// super-blocks as the KQuant word stream ([`stream_words`] words a
    /// row, `w.rows()` a positive multiple of `rows_per_expert`).
    pub wg: &'a DeviceTensor<u32>,
    /// The up stack, the same shape as `wg`.
    pub wu: &'a DeviceTensor<u32>,
    /// `act.m()` q8_1 columns; slot `s` reads column `s / slots_per_col`.
    pub act: &'a Q8Act,
    /// At least `n_slots` ids, read on the device at each launch.
    pub sel: &'a DeviceBuffer<u32>,
    pub n_slots: usize,
    pub rows_per_expert: usize,
    /// Slots a column: a token's run of slots.
    pub slots_per_col: usize,
    pub rule: Act,
}

/// A down `_sel` launch over the 32-value activation: IQ4_NL's
/// ([`QuantSelKernels::enqueue_down`]) and a raw i-quant's
/// ([`QuantSelKernels::enqueue_gemv_sel32`], its type beside the launch).
pub struct IqDown<'a> {
    /// The resident stack: `n_experts · rows_per_expert` rows of the file's
    /// blocks (IQ4_NL's `block_iq4_nl`, a raw i-quant's super-blocks) as the
    /// KQuant word stream ([`stream_words`] words a row, `w.rows()` a
    /// positive multiple of `rows_per_expert`).
    pub w: &'a DeviceTensor<u32>,
    /// At least `n_slots` 32-value q8_1 columns: column `s` is read for `s <
    /// n_slots` and the rest are not touched, so a cap-sized activation serves
    /// a smaller batch.
    pub act: &'a Q8Blocks32,
    /// At least `n_slots` ids, read on the device at each launch.
    pub sel: &'a DeviceBuffer<u32>,
    pub n_slots: usize,
    pub rows_per_expert: usize,
}

/// A Q2_0 down `_sel` launch ([`QuantSelKernels::enqueue_down_q2_0`]).
pub struct Q20Down<'a> {
    /// The resident stack: `n_experts · rows_per_expert` rows of the file's
    /// `block_q2_0` bytes as the KQuant word stream ([`stream_words`] words a
    /// row, `w.rows()` a positive multiple of `rows_per_expert`).
    pub w: &'a DeviceTensor<u32>,
    /// At least `n_slots` 32-value q8_1 columns: column `s` is read for `s <
    /// n_slots` and the rest are not touched.
    pub act: &'a Q8Blocks32,
    /// At least `n_slots` ids, read on the device at each launch.
    pub sel: &'a DeviceBuffer<u32>,
    pub n_slots: usize,
    pub rows_per_expert: usize,
}

/// The scalars and buffers a raw-block gate·up entry takes, as the entry
/// takes them ([`QuantSelKernels::launch_raw_gate_up`]).
pub(crate) struct RawGateUpLaunch<'a> {
    pub(crate) wg: &'a DeviceBuffer<u32>,
    pub(crate) wu: &'a DeviceBuffer<u32>,
    pub(crate) q: &'a DeviceBuffer<u32>,
    pub(crate) d8: &'a DeviceBuffer<f32>,
    pub(crate) sel: &'a DeviceBuffer<u32>,
    pub(crate) n_experts: u32,
    pub(crate) rows_per_expert: u32,
    pub(crate) n_slots: u32,
    pub(crate) m_cols: u32,
    pub(crate) slots_per_col: u32,
    pub(crate) n_sb: u32,
    pub(crate) n_grp: u32,
    pub(crate) act: u32,
    pub(crate) limit: f32,
}

/// The scalars and buffers a raw-block down entry takes
/// ([`QuantSelKernels::launch_raw_down`]); `m_cols` and `slots_per_col` are read by
/// the entries of a format with a shared table only.
pub(crate) struct RawDownLaunch<'a> {
    pub(crate) w: &'a DeviceBuffer<u32>,
    pub(crate) q: &'a DeviceBuffer<u32>,
    pub(crate) d8: &'a DeviceBuffer<f32>,
    pub(crate) sel: &'a DeviceBuffer<u32>,
    pub(crate) n_experts: u32,
    pub(crate) rows_per_expert: u32,
    pub(crate) n_slots: u32,
    pub(crate) m_cols: u32,
    pub(crate) slots_per_col: u32,
    pub(crate) n_sb: u32,
    pub(crate) n_grp: u32,
}

/// The scalars and buffers a raw-block down entry over the 32-value
/// activation takes, as the entry takes them
/// ([`QuantSelKernels::launch_raw_down32`]).
pub(crate) struct RawDown32Launch<'a> {
    pub(crate) w: &'a DeviceBuffer<u32>,
    pub(crate) q: &'a DeviceBuffer<u32>,
    pub(crate) d8: &'a DeviceBuffer<f32>,
    pub(crate) sel: &'a DeviceBuffer<u32>,
    pub(crate) n_experts: u32,
    pub(crate) rows_per_expert: u32,
    pub(crate) n_slots: u32,
    pub(crate) n_sb: u32,
    pub(crate) n_grp: u32,
}

/// The row of `ty` in the invocation if it has the entry `has` selects.
fn raw_row(ty: GgmlType, has: fn(&RawType) -> bool) -> Option<&'static RawType> {
    QuantSelKernels::RAW_TYPES
        .iter()
        .find(|t| t.ty == ty && has(t))
}

/// The names of the raw-block types that have the entry `has` selects, for a
/// refusal.
fn raw_names(has: fn(&RawType) -> bool) -> String {
    QuantSelKernels::RAW_TYPES
        .iter()
        .filter(|t| has(t))
        .map(|t| t.name)
        .collect::<Vec<_>>()
        .join(", ")
}

/// The checked scalars and buffers of `a` for a gate·up entry whose gate and up
/// are of the raw types named, `(name, file bytes a super-block)` each, and its
/// grid; the refusals are [`QuantSelKernels::enqueue_gate_up`]'s, in `what`'s
/// name. `h_len` is the output's length.
pub(crate) fn raw_gate_up_launch<'a>(
    what: &'static str,
    [(name, bb), (up_name, up_bb)]: [(&'static str, usize); 2],
    a: &IqGateUp<'a>,
    h_len: usize,
) -> Result<(RawGateUpLaunch<'a>, u32), GpuError> {
    let n_sb = a.act.n_sb();
    if !a.act.k().is_multiple_of(256) {
        return Err(GpuError::shape(
            what,
            format!("{name} needs k a multiple of 256, got {}", a.act.k()),
        ));
    }
    let n_experts = stack_experts(what, name, bb, a.wg, n_sb, a.rows_per_expert)?;
    let (n_slots, rpe, spc, m) = (a.n_slots, a.rows_per_expert, a.slots_per_col, a.act.m());
    if a.wu.rows() != a.wg.rows() || (bb == up_bb && a.wu.cols() != a.wg.cols()) {
        return Err(GpuError::shape(
            what,
            format!(
                "the up stack {} x {} must be the gate stack's {} x {}",
                a.wu.rows(),
                a.wu.cols(),
                a.wg.rows(),
                a.wg.cols()
            ),
        ));
    }
    let slot_rows =
        crate::kquant::sel::check_gate_up_slots(what, n_slots, rpe, m, spc, a.sel.len(), h_len)?;
    if up_bb != bb {
        stack_experts(what, up_name, up_bb, a.wu, n_sb, rpe)?;
    }
    let n_grp = n_sb.div_ceil(4);
    // The bodies divide thread rows in u32.
    launch_u32(what, "n_slots * rows_per_expert", slot_rows)?;
    let grid = launch_u32(what, "grid", slot_rows.div_ceil(ROWS_PER_BLOCK))?;
    let (act, limit) = a.rule.code(what)?;
    let launch = RawGateUpLaunch {
        wg: a.wg.buf(),
        wu: a.wu.buf(),
        q: &a.act.q4,
        d8: &a.act.d8,
        sel: a.sel,
        n_experts: launch_u32(what, "n_experts", n_experts)?,
        rows_per_expert: launch_u32(what, "rows_per_expert", rpe)?,
        n_slots: launch_u32(what, "n_slots", n_slots)?,
        m_cols: launch_u32(what, "m_cols", m)?,
        slots_per_col: launch_u32(what, "slots_per_col", spc)?,
        n_sb: launch_u32(what, "n_sb", n_sb)?,
        n_grp: launch_u32(what, "n_grp", n_grp)?,
        act,
        limit,
    };
    Ok((launch, grid))
}

/// The experts of a raw stack of `bb`-byte super-blocks — the words a row
/// the card upload's, `stream_words` over the rows' bytes — or the shape
/// error naming `what` and `name`.
pub(crate) fn stack_experts(
    what: &'static str,
    name: &'static str,
    bb: usize,
    w: &DeviceTensor<u32>,
    n_sb: usize,
    rows_per_expert: usize,
) -> Result<usize, GpuError> {
    if rows_per_expert == 0 || w.rows() == 0 || !w.rows().is_multiple_of(rows_per_expert) {
        return Err(GpuError::shape(
            what,
            format!(
                "{name} rows {} must be a positive multiple of rows_per_expert {rows_per_expert}",
                w.rows()
            ),
        ));
    }
    let rows = w.rows();
    let bytes = bb * n_sb * rows;
    let cols = stream_words(bytes as u64, rows as u64).map(|x| (x / rows as u64) as usize);
    if cols != Some(w.cols()) || 4 * w.buf().len() < bytes {
        return Err(GpuError::shape(
            what,
            format!(
                "{name} rows of k = {} (a multiple of 256) are {n_sb} super-blocks of {bb} \
                 bytes: {rows} rows take {cols:?} words a row over {bytes} bytes, got {} words a \
                 row over {} bytes",
                256 * n_sb,
                w.cols(),
                4 * w.buf().len()
            ),
        ));
    }
    Ok(rows / rows_per_expert)
}

impl QuantSelKernels {
    /// Enqueue the raw-block gate·up of `a.ty` (IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S,
    /// IQ1_M, IQ3_XXS, IQ3_S, IQ4_XS, Q1_0, Q2_K or Q2_0):
    /// slot `s` writes `h[s · rows_per_expert ..][..rows_per_expert]` as
    /// `a.rule` over the rows of expert `sel[s]` of both stacks dotted with
    /// column `s / slots_per_col` of `a.act` (module doc for [`HOST`] and ids
    /// past the stack, which raise on `fault` and write NaN). `a.act` may hold
    /// more columns than the slots read (a cap-sized activation serves a
    /// smaller run). Refused by name: a format the entries do not take, a
    /// stack whose row width is not the KQuant stream of the type, `k` not a
    /// multiple of 256, a non-dividing expert size, an up stack of another
    /// shape, and slots the activation, the ids or `h` do not cover.
    /// Asynchronous, allocation-free, capturable.
    pub fn enqueue_gate_up(
        &self,
        stream: &CudaStream,
        a: &IqGateUp<'_>,
        fault: FaultSink,
        h: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "QuantSelKernels::enqueue_gate_up";
        let Some(&RawType { name, bb, .. }) = raw_row(a.ty, |t| t.gate_up) else {
            return Err(GpuError::shape(
                what,
                format!(
                    "the gate·up takes {} stacks, got {:?}",
                    raw_names(|t| t.gate_up),
                    a.ty
                ),
            ));
        };
        let (launch, grid) = raw_gate_up_launch(what, [(name, bb); 2], a, h.len())?;
        self.launch_raw_gate_up(stream, a.ty, grid, &launch, fault, h)
    }

    /// Enqueue the raw-block down `_sel` of `ty` (IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M,
    /// IQ3_XXS, IQ3_S, IQ4_XS, Q1_0, Q2_K or Q2_0) over a [`Q8Act`]: slot `s` writes `y[s · rows_per_expert
    /// ..][..rows_per_expert]` as the rows of expert `sel[s]` dotted with
    /// column `s` of `a.act` (module doc for [`HOST`] and ids past the stack,
    /// which raise on `fault`). `a.act` may hold more columns than the slots
    /// read. Refused by name: a format the entries do not take, a stack whose
    /// row width is not the KQuant stream of the type at the activation's
    /// `k`, a non-dividing expert size, and slots the activation, the ids or
    /// `y` do not cover. Asynchronous, allocation-free, capturable.
    pub fn enqueue_gemv_sel(
        &self,
        stream: &CudaStream,
        ty: GgmlType,
        a: &SelDown<'_>,
        fault: FaultSink,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        self.gemv_sel(
            "QuantSelKernels::enqueue_gemv_sel",
            stream,
            ty,
            a,
            1,
            fault,
            y,
        )
    }

    /// [`QuantSelKernels::enqueue_gemv_sel`] with slot `s` reading column `s /
    /// slots_per_col` of `a.act`: the one-stack form of a routed expert
    /// without a gate, whose up reads one column a token's run of
    /// `slots_per_col` slots (and whose down is `slots_per_col` 1). `a.act`
    /// holds at least `ceil(n_slots / slots_per_col)` columns. Only IQ2_XXS's
    /// entry reads a column a run; the other formats' downs take
    /// `slots_per_col` 1, and any other is refused by name, as is 0.
    pub fn enqueue_gemv_sel_cols(
        &self,
        stream: &CudaStream,
        ty: GgmlType,
        a: &SelDown<'_>,
        slots_per_col: usize,
        fault: FaultSink,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "QuantSelKernels::enqueue_gemv_sel_cols";
        self.gemv_sel(what, stream, ty, a, slots_per_col, fault, y)
    }

    /// The two launchers' body, refusing under `what`.
    #[allow(
        clippy::too_many_arguments,
        reason = "the two public launchers' shared body: their arguments and the name it refuses under"
    )]
    fn gemv_sel(
        &self,
        what: &'static str,
        stream: &CudaStream,
        ty: GgmlType,
        a: &SelDown<'_>,
        spc: usize,
        fault: FaultSink,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let Some(&RawType {
            name,
            bb,
            down_cols,
            ..
        }) = raw_row(ty, |_| true)
        else {
            return Err(GpuError::shape(
                what,
                format!("the down takes {} stacks, got {ty:?}", raw_names(|_| true)),
            ));
        };
        if spc == 0 || (spc != 1 && !down_cols) {
            return Err(GpuError::shape(
                what,
                format!(
                    "{name} reads {spc} slots a column: an entry with a shared table takes a \
                     positive slots_per_col, every other format's down one column a slot (1)"
                ),
            ));
        }
        let n_sb = a.act.n_sb();
        let n_experts = stack_experts(what, name, bb, a.w, n_sb, a.rows_per_expert)?;
        let (n_slots, rpe, m) = (a.n_slots, a.rows_per_expert, a.act.m());
        if n_slots == 0 || m * spc < n_slots || a.sel.len() < n_slots || y.len() < n_slots * rpe {
            return Err(GpuError::shape(
                what,
                format!(
                    "{n_slots} slots (at least one) at {spc} a column: activation columns \
                     (act.m() {m}) for every slot, an id a slot (sel.len() {}), y.len() {} >= \
                     n_slots*rows_per_expert = {}",
                    a.sel.len(),
                    y.len(),
                    n_slots * rpe
                ),
            ));
        }
        let n_grp = n_sb.div_ceil(4);
        // The bodies divide thread rows in u32.
        launch_u32(what, "n_slots · rows_per_expert", n_slots * rpe)?;
        let (sbs, rows) = (
            launch_u32(what, "n_sb", n_sb)?,
            launch_u32(what, "rows_per_expert", rpe)?,
        );
        let block_rows = ROWS_PER_BLOCK * down_warp_rows(sbs, rows) as usize;
        let grid = launch_u32(what, "grid", (n_slots * rpe).div_ceil(block_rows))?;
        let launch = RawDownLaunch {
            w: a.w.buf(),
            q: &a.act.q4,
            d8: &a.act.d8,
            sel: a.sel,
            n_experts: launch_u32(what, "n_experts", n_experts)?,
            rows_per_expert: rows,
            n_slots: launch_u32(what, "n_slots", n_slots)?,
            m_cols: launch_u32(what, "m_cols", m)?,
            slots_per_col: launch_u32(what, "slots_per_col", spc)?,
            n_sb: sbs,
            n_grp: launch_u32(what, "n_grp", n_grp)?,
        };
        self.launch_raw_down(stream, ty, grid, &launch, fault, y)
    }

    /// Enqueue the i-quant down `_sel` of `ty` over the 32-value activation
    /// (the formats with a `down32` entry: IQ1_S and IQ2_XXS,
    /// `kernels::relu2_iq_runs`): slot `s` writes `y[s · rows_per_expert
    /// ..][..rows_per_expert]` as the rows of expert `sel[s]` dotted with
    /// column `s` of `a.act`, each 32-value sub-block against its own
    /// activation block (module doc for [`HOST`] and ids past the stack,
    /// which raise on `fault`). `a.act` may hold more columns than the slots
    /// read. The relu² leg runs its up and its down by it. Refused by name: a
    /// format with no such entry, `k` not a positive multiple of 256, an
    /// activation whose column stride is not the entry's, a stack whose row
    /// width is not the KQuant stream of the type at that `k`, a non-dividing
    /// expert size, and slots the activation, the ids or `y` do not cover.
    /// Asynchronous, allocation-free, capturable.
    pub fn enqueue_gemv_sel32(
        &self,
        stream: &CudaStream,
        ty: GgmlType,
        a: &IqDown<'_>,
        fault: FaultSink,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "QuantSelKernels::enqueue_gemv_sel32";
        let Some(&RawType { name, bb, .. }) = raw_row(ty, |t| t.down32) else {
            return Err(GpuError::shape(
                what,
                format!(
                    "the 32-value down takes {} stacks, got {ty:?}",
                    raw_names(|t| t.down32)
                ),
            ));
        };
        let k = a.act.k();
        if k == 0 || !k.is_multiple_of(256) {
            return Err(GpuError::shape(
                what,
                format!("{name} needs k a positive multiple of 256, got {k}"),
            ));
        }
        let n_sb = k / 256;
        let n_grp = n_sb.div_ceil(4);
        // The entry reads a column's words at a stride of 256 · n_grp, the
        // activation's own `q_stride` (`256 · ceil(k_blocks / 32)`) at a k of
        // whole super-blocks.
        if a.act.q_stride() != 256 * n_grp {
            return Err(GpuError::shape(
                what,
                format!(
                    "{name}: an activation of {} q words a column, the entry reads {} at k = {k}",
                    a.act.q_stride(),
                    256 * n_grp
                ),
            ));
        }
        let n_experts = stack_experts(what, name, bb, a.w, n_sb, a.rows_per_expert)?;
        let slot_rows = crate::kquant::sel::check_down_slots(
            what,
            a.n_slots,
            a.rows_per_expert,
            a.act.m(),
            a.sel.len(),
            y.len(),
        )?;
        // The body divides thread rows in u32.
        launch_u32(what, "n_slots * rows_per_expert", slot_rows)?;
        let grid = launch_u32(what, "grid", slot_rows.div_ceil(ROWS_PER_BLOCK))?;
        let launch = RawDown32Launch {
            w: a.w.buf(),
            q: &a.act.q,
            d8: &a.act.d8,
            sel: a.sel,
            n_experts: launch_u32(what, "n_experts", n_experts)?,
            rows_per_expert: launch_u32(what, "rows_per_expert", a.rows_per_expert)?,
            n_slots: launch_u32(what, "n_slots", a.n_slots)?,
            n_sb: launch_u32(what, "n_sb", n_sb)?,
            n_grp: launch_u32(what, "n_grp", n_grp)?,
        };
        self.launch_raw_down32(stream, ty, grid, &launch, fault, y)
    }

    /// Enqueue the IQ4_NL down `_sel`: slot `s` writes `y[s ·
    /// rows_per_expert ..][..rows_per_expert]` as the rows of expert
    /// `sel[s]` dotted with column `s` of `a.act` (module doc for [`HOST`]
    /// and ids past the stack, which raise on `fault`). Refused by name: a
    /// stack whose row width is not the KQuant stream of `block_iq4_nl`s
    /// (K itself a multiple of 32, as [`Q8Blocks32`] holds it), a
    /// non-dividing expert size, and slots the activation, the ids or `y` do
    /// not cover. Asynchronous, allocation-free, capturable.
    pub fn enqueue_down(
        &self,
        stream: &CudaStream,
        a: &IqDown<'_>,
        fault: FaultSink,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "QuantSelKernels::enqueue_down";
        let k = a.act.k();
        let k_blocks = k / 32;
        if k == 0 || !k.is_multiple_of(32) {
            return Err(GpuError::shape(
                what,
                format!("IQ4_NL needs k a positive multiple of 32, got {k}"),
            ));
        }
        let (n_slots, rpe) = (a.n_slots, a.rows_per_expert);
        if rpe == 0 || a.w.rows() == 0 || !a.w.rows().is_multiple_of(rpe) {
            return Err(GpuError::shape(
                what,
                format!(
                    "w.rows() {} must be a positive multiple of rows_per_expert {rpe}",
                    a.w.rows()
                ),
            ));
        }
        let rows = a.w.rows();
        let bytes = IQ4_NL_BLOCK_BYTES * k_blocks * rows;
        let cols = stream_words(bytes as u64, rows as u64).map(|x| (x / rows as u64) as usize);
        if cols != Some(a.w.cols()) || 4 * a.w.buf().len() < bytes {
            return Err(GpuError::shape(
                what,
                format!(
                    "IQ4_NL rows of k = {k} (a multiple of 32) are {k_blocks} blocks of {} \
                     bytes: {rows} rows take {cols:?} words a row over {bytes} bytes, got {} \
                     words a row over {} bytes",
                    IQ4_NL_BLOCK_BYTES,
                    a.w.cols(),
                    4 * a.w.buf().len()
                ),
            ));
        }
        let slot_rows = crate::kquant::sel::check_down_slots(
            what,
            n_slots,
            rpe,
            a.act.m(),
            a.sel.len(),
            y.len(),
        )?;
        // The body divides thread rows in u32.
        launch_u32(what, "n_slots * rows_per_expert", slot_rows)?;
        let grid = launch_u32(what, "grid", slot_rows.div_ceil(ROWS_PER_BLOCK))?;
        let prep = self
            .hand
            .prepare_iq4_nl_gemv_sel32(LaunchConfig1D::new(grid, THREADS, 0))?;
        self.hand.iq4_nl_gemv_sel32(
            stream,
            &prep,
            a.w.buf(),
            &a.act.q,
            &a.act.d8,
            a.sel,
            launch_u32(what, "k_blocks", k_blocks)?,
            launch_u32(what, "q_stride", a.act.q_stride())?,
            launch_u32(what, "n_experts", rows / rpe)?,
            launch_u32(what, "rows_per_expert", rpe)?,
            launch_u32(what, "n_slots", n_slots)?,
            fault,
            y,
        )?;
        Ok(())
    }

    /// Enqueue the Q2_0 down `_sel`: slot `s` writes `y[s · rows_per_expert
    /// ..][..rows_per_expert]` as the rows of expert `sel[s]` dotted with
    /// column `s` of `a.act` (module doc for [`HOST`] and ids past the stack,
    /// which raise on `fault`). Refused by name: a K that is not a positive
    /// multiple of 64 (a `block_q2_0` holds 64 values), a stack whose row
    /// width is not the KQuant stream of `block_q2_0`s, a non-dividing expert
    /// size, and slots the activation, the ids or `y` do not cover.
    /// Asynchronous, allocation-free, capturable.
    pub fn enqueue_down_q2_0(
        &self,
        stream: &CudaStream,
        a: &Q20Down<'_>,
        fault: FaultSink,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "QuantSelKernels::enqueue_down_q2_0";
        let k = a.act.k();
        if k == 0 || !k.is_multiple_of(64) {
            return Err(GpuError::shape(
                what,
                format!("Q2_0 needs k a positive multiple of 64, got {k}"),
            ));
        }
        let k_blocks = k / 32;
        let (n_slots, rpe) = (a.n_slots, a.rows_per_expert);
        if rpe == 0 || a.w.rows() == 0 || !a.w.rows().is_multiple_of(rpe) {
            return Err(GpuError::shape(
                what,
                format!(
                    "w.rows() {} must be a positive multiple of rows_per_expert {rpe}",
                    a.w.rows()
                ),
            ));
        }
        let rows = a.w.rows();
        let bytes = Q2_0_BLOCK_BYTES * (k_blocks / 2) * rows;
        let cols = stream_words(bytes as u64, rows as u64).map(|x| (x / rows as u64) as usize);
        if cols != Some(a.w.cols()) || 4 * a.w.buf().len() < bytes {
            return Err(GpuError::shape(
                what,
                format!(
                    "Q2_0 rows of k = {k} (a multiple of 64) are {} blocks of {} bytes: {rows} \
                     rows take {cols:?} words a row over {bytes} bytes, got {} words a row \
                     over {} bytes",
                    k / 64,
                    Q2_0_BLOCK_BYTES,
                    a.w.cols(),
                    4 * a.w.buf().len()
                ),
            ));
        }
        let slot_rows = crate::kquant::sel::check_down_slots(
            what,
            n_slots,
            rpe,
            a.act.m(),
            a.sel.len(),
            y.len(),
        )?;
        // The body divides thread rows in u32.
        launch_u32(what, "n_slots * rows_per_expert", slot_rows)?;
        let grid = launch_u32(what, "grid", slot_rows.div_ceil(ROWS_PER_BLOCK))?;
        let prep = self
            .hand
            .prepare_q2_0_gemv_sel32(LaunchConfig1D::new(grid, THREADS, 0))?;
        self.hand.q2_0_gemv_sel32(
            stream,
            &prep,
            a.w.buf(),
            &a.act.q,
            &a.act.d8,
            &a.act.s8,
            a.sel,
            launch_u32(what, "k_blocks", k_blocks)?,
            launch_u32(what, "q_stride", a.act.q_stride())?,
            launch_u32(what, "n_experts", rows / rpe)?,
            launch_u32(what, "rows_per_expert", rpe)?,
            launch_u32(what, "n_slots", n_slots)?,
            fault,
            y,
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{IQ4_NL_BLOCK_BYTES, Iq3Xxs, RawSb, spread2, window4};
    use gguf::quant::half_to_f32;

    /// Words of a byte stream as the card holds it: little-endian words,
    /// zero-padded to a whole number of words (`runtime::words::stream_words`
    /// over the whole stream).
    fn words_of(b: &[u8]) -> Vec<u32> {
        b.chunks(4)
            .map(|c| {
                let mut w = [0u8; 4];
                w[..c.len()].copy_from_slice(c);
                u32::from_le_bytes(w)
            })
            .collect()
    }

    /// The aux windows of a stack's last IQ3_XXS block stay inside the stream, at both
    /// word phases a block can start at.
    #[test]
    fn iq3_xxs_aux_windows_stay_inside_the_stream() {
        for blocks in 1..=4usize {
            let words = (blocks * Iq3Xxs::BB).div_ceil(4);
            let x = (blocks - 1) * Iq3Xxs::BB;
            for ib in 0..8 {
                let (lo, hi) = window4(x + 66 + 4 * ib);
                assert!(
                    lo <= hi && hi < words,
                    "{blocks} blocks, sub-block {ib}: word {hi} of {words}"
                );
            }
        }
    }

    /// The host twin's block decode at both parities: for seeded blocks, the
    /// `d` and every nibble value `iq4_nl_row_dot32_host` reads through its
    /// word windows equal the plain little-endian byte reading of the same
    /// block (so the parity window math cannot drift from the layout).
    #[test]
    fn iq4_nl_host_windows_match_the_bytes() {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        // Two rows of three blocks: block parities 0, 1, 0, 1, 0, 1 in the
        // stream (18 bytes a block).
        let mut bytes = Vec::new();
        for _ in 0..6 {
            let d = ((1 + (next() % 9)) as u16) << 10 | (next() & 0x3ff) as u16;
            bytes.extend_from_slice(&d.to_le_bytes());
            for _ in 0..16 {
                bytes.push((next() >> 32) as u8);
            }
        }
        let w = words_of(&bytes);
        let xq = [1i8; 32];
        let d8 = [1.0f32; 3];
        let kv = gguf::iq_tables::KVALUES_IQ4NL;
        for g in 0..6 {
            let blk = &bytes[g * IQ4_NL_BLOCK_BYTES..][..IQ4_NL_BLOCK_BYTES];
            let want_d = half_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            // The twin's per-block reading, spelled from its own windows.
            let wb = (9 * g) >> 1;
            let odd = (g & 1) as u32;
            let d = half_to_f32((w[wb] >> (16 * odd)) as u16);
            assert_eq!(d.to_bits(), want_d.to_bits(), "block {g} d");
            let sh = 16 + 16 * odd;
            for i in 0..4 {
                let cwi = (((u64::from(w[wb + i + 1]) << 32) | u64::from(w[wb + i])) >> sh) as u32;
                for by in 0..4 {
                    let byte = blk[2 + 4 * i + by];
                    assert_eq!((cwi >> (8 * by)) as u8, byte, "block {g} code byte");
                    assert_eq!(
                        kv[usize::from(byte & 15)],
                        kv[usize::from(((cwi >> (8 * by)) as u8) & 15)],
                        "block {g} low nibble"
                    );
                    assert_eq!(
                        kv[usize::from(byte >> 4)],
                        kv[usize::from(((cwi >> (8 * by)) as u8) >> 4)],
                        "block {g} high nibble"
                    );
                }
            }
        }
        // One lane's partial over a row of three blocks sums what the scalar
        // rule does, term for term, over the blocks the lane owns: lane 0
        // takes blocks 0, 32, 64, …, so of three blocks only block 0.
        let row = 1;
        let mut want = 0.0f32;
        for (b, &e) in d8.iter().enumerate().step_by(32) {
            let g = row * 3 + b;
            let blk = &bytes[g * IQ4_NL_BLOCK_BYTES..][..IQ4_NL_BLOCK_BYTES];
            let d = half_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let mut a = 0i64;
            for j in 0..16 {
                a += i64::from(kv[usize::from(blk[2 + j] & 15)]) * i64::from(xq[j]);
                a += i64::from(kv[usize::from(blk[2 + j] >> 4)]) * i64::from(xq[16 + j]);
            }
            want += (a as f32 * d) * e;
        }
        let got = super::iq4_nl_row_dot32_host(&w, &xq, &d8, 3, row, 0);
        assert_eq!(got.to_bits(), want.to_bits(), "row {row} lane 0 partial");
    }

    /// `spread2` of every byte is its four 2-bit codes, code `k` in byte lane
    /// `k`, and nothing in the upper bits of a lane or from the bits of `x`
    /// above the low byte.
    #[test]
    fn spread2_is_the_four_codes_of_a_byte() {
        for x in 0u32..256 {
            let want = (0..4).fold(0u32, |a, k| a | (((x >> (2 * k)) & 3) << (8 * k)));
            assert_eq!(spread2(x), want, "byte {x:#04x}");
            assert_eq!(
                spread2(x | 0xabcd_ef00),
                want,
                "byte {x:#04x} with high bits"
            );
        }
    }
}
