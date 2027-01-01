//! A dense matrix of Q4_K, Q5_K, Q6_K or raw i-quant, Q2_K or Q2_0 blocks against two to eight q8_1
//! columns whose values stand side by side, its weights asked for ahead of the dots.
//!
//! `q4k_gemv_mcol`, `q6k_gemv`, `quant_sel.rs`'s `kq_gemv_q5k_mcol` and `raw_cols.rs`'s entries read
//! each weight once too, over a [`Q8Act`], whose columns lie one after another: a stride of a row (32
//! sub-blocks, a lane each) waits for its weights and then for one column's words at a time, each
//! behind a test of the column count. Here
//!
//! - the columns are interleaved ([`Q8Cols`]): the four words of one place are one 16-byte load, so a
//!   stride's columns arrive in one trip, whatever their number, with no test;
//! - past four columns the others stand in a second bank of places: a stride's weights are read and
//!   decoded once, and its second four columns are one more trip into the registers of the first
//!   (the `*_cols8` entries);
//! - the quantizer writes that form itself (`quantize_q8_1_cols4`), one launch as before;
//! - a pass holds several strides' weights and reads them all before its first dot: four strides of a
//!   raw type and of Q6_K, whose stride is two super-blocks; two of Q4_K and of Q5_K, whose dots take
//!   eight registers of codes and forty of columns beside a stride's own twelve and twenty; of a pair
//!   of rows half as many, and one where the two rows' codes wait for the second bank;
//! - a large matrix's warp walks two rows ([`pairs`]), whose dots share each stride's columns;
//! - the first pass's weights, which no launch writes, are asked for before the launch waits for the
//!   quantizer ([`crate::overlap`]);
//! - the columns' rows leave token-major, with no copy behind the launch.
//!
//! Column `c` of a row is the one-column launch's value bit for bit: the same lane split, factors
//! and additions in the same order ([`Ahead`]).
//!
//! The interleaved columns, the quantizer that writes them and the weights staged ahead of the wait
//! are Strata's design (MIT, `native_mmvq_il_kernel` and its Q5_K rows).

use crate::cores::{
    next_may_start, q4_slot, q4k_acc, q4k_coeff, q4k_nibble, q4k_scale_min, q4k_sub_value, q6k_acc,
    q6k_chain, q6k_dequant, q8_quad, still_written, wait_for_last,
};
use crate::fault::{FaultSink, FaultSite};
use crate::flash::half_bits_to_f32;
use crate::iq::{IQ2XXS_TAB_WORDS, Iq2XxsTab, dp4_all};
use crate::iq_sel::{
    Iq1M, Iq1S, Iq2S, Iq2Xs, Iq2Xxs, Iq3S, Iq3Xxs, Iq4Xs, Q2_0, Q2k, RawSb, stack_experts,
};
use crate::kquant::Q5k;
use crate::kquant::q5k::{QH_WORD, QS_WORD, q5k_code, q5k_scales};
use crate::kquant::q8_0::q8_0_code;
use crate::kquant::walk::{Q4k, store_token_major};
use crate::quant_sel::{ROWS_PER_BLOCK, THREADS};
use crate::tensor::check_alignment;
use crate::{DeviceTensor, Gpu, GpuError, Q8Act, launch_u32};
use bloomery_levers::Cols8;
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D, sys};
use cuda_device::vector::{F32x4, U32x4};
use cuda_device::{
    DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, thread, warp,
};
use cuda_host::cuda_module;
use gguf::quant::GgmlType;
use model::placement::kernels::narrow;
use std::sync::Arc;

/// The columns a place of the form holds: a bank of places.
pub const COLS: usize = narrow::INTERLEAVED_COLS;

/// The most columns a form holds and a launch takes, in two banks.
pub const MOST_COLS: usize = narrow::COLS;

// The entries' launch contracts spell the columns and the banks as literals.
const _: () = assert!(COLS == 4 && MOST_COLS == 2 * COLS);

// An entry a type the rule sends here, and no other.
const _: () = {
    assert!(TYPES.len() == narrow::INTERLEAVED.len());
    let mut i = 0;
    while i < TYPES.len() {
        assert!(narrow::among(TYPES[i].0, &narrow::INTERLEAVED));
        i += 1;
    }
};

/// Up to [`MOST_COLS`] q8_1 columns of `k` values, interleaved by [`COLS`]: place `p` of column `c < 4` is
/// element `4p + c` of each plane. The places are a [`Q8Act`] column's: `q` its q4 plane's slots, `s8` the
/// 32-value sums, `d8` the 128-value scales. Columns 4 to 7 stand in a second bank, the places behind
/// whole groups of four super-blocks of the first ([`seat`]). A place's columns past the quantized ones
/// hold what they held.
pub struct Q8Cols {
    q: DeviceBuffer<u32>,
    s8: DeviceBuffer<i32>,
    d8: DeviceBuffer<f32>,
    /// The columns the last quantization wrote.
    m: usize,
    n_sb: usize,
    /// Its banks: one, or two.
    banks: usize,
}

impl Q8Cols {
    /// The planes for up to `cols` (1..=[`MOST_COLS`]) columns of `k` values, a multiple of 256.
    /// Load-time only.
    pub fn new(stream: &CudaStream, k: usize, cols: usize) -> Result<Q8Cols, GpuError> {
        if !(1..=MOST_COLS).contains(&cols) {
            return Err(GpuError::shape(
                "Q8Cols::new",
                format!("room for {cols} columns; the interleaved form holds 1..={MOST_COLS}"),
            ));
        }
        let banks = cols.div_ceil(COLS);
        Q8Cols::alloc(stream, k, banks, lens(k / 256, banks))
    }

    /// The planes for `m` (1..=[`MOST_COLS`]) columns of `k` values in the device bytes of a [`Q8Act`] of
    /// them, `None` where they do not fit in them: for an owner whose plan counts its quantized rows before it knows which of
    /// the two forms its card reads ([`runs`]). Load-time only.
    pub fn in_place_of(
        stream: &CudaStream,
        m: usize,
        k: usize,
    ) -> Result<Option<Q8Cols>, GpuError> {
        lens_in_place_of(m, k)
            .map(|lens| Q8Cols::alloc(stream, k, m.div_ceil(COLS), lens))
            .transpose()
    }

    fn alloc(
        stream: &CudaStream,
        k: usize,
        banks: usize,
        [q, s8, d8]: [usize; 3],
    ) -> Result<Q8Cols, GpuError> {
        const WHAT: &str = "Q8Cols::alloc";
        if k == 0 || !k.is_multiple_of(256) {
            return Err(GpuError::shape(
                WHAT,
                format!("k must be a positive multiple of 256, got {k}"),
            ));
        }
        let cols = Q8Cols {
            q: DeviceBuffer::zeroed(stream, q)?,
            s8: DeviceBuffer::zeroed(stream, s8)?,
            d8: DeviceBuffer::zeroed(stream, d8)?,
            m: 0,
            n_sb: k / 256,
            banks,
        };
        // The entries read each plane four elements a load.
        check_alignment::<U32x4, _>(WHAT, "q", &cols.q)?;
        check_alignment::<U32x4, _>(WHAT, "s8", &cols.s8)?;
        check_alignment::<F32x4, _>(WHAT, "d8", &cols.d8)?;
        Ok(cols)
    }

    /// Values of a column.
    #[must_use]
    pub fn k(&self) -> usize {
        256 * self.n_sb
    }

    /// The columns it has room for.
    #[must_use]
    pub(crate) fn room(&self) -> usize {
        COLS * self.banks
    }

    /// The planes `q`, `s8` and `d8` for a launch that writes columns `0 .. m` (1..=[`Q8Cols::room`])
    /// itself, by [`quantize_quads`] at their [`seat`]s, recorded as the form's columns; another `m` is
    /// refused by name as `what`'s.
    pub(crate) fn planes_mut(
        &mut self,
        what: &'static str,
        m: usize,
    ) -> Result<ColsPlanes<'_>, GpuError> {
        if !(1..=self.room()).contains(&m) {
            return Err(GpuError::shape(
                what,
                format!(
                    "{m} columns; the interleaved form holds 1..={}",
                    self.room()
                ),
            ));
        }
        self.m = m;
        Ok((&mut self.q, &mut self.s8, &mut self.d8))
    }

    /// The columns the last launch that filled the form wrote.
    #[must_use]
    pub(crate) fn cols(&self) -> usize {
        self.m
    }

    /// Device bytes of the planes.
    #[must_use]
    pub fn device_bytes(&self) -> usize {
        self.q.num_bytes() + self.s8.num_bytes() + self.d8.num_bytes()
    }
}

/// A [`Q8Cols`]' planes `q`, `s8` and `d8`, borrowed for writing.
pub(crate) type ColsPlanes<'a> = (
    &'a mut DeviceBuffer<u32>,
    &'a mut DeviceBuffer<i32>,
    &'a mut DeviceBuffer<f32>,
);

/// The elements, four bytes each, of the planes `q`, `s8` and `d8` for `banks` banks of columns of `n_sb`
/// super-blocks, each bank behind whole groups of four of the one before.
const fn lens(n_sb: usize, banks: usize) -> [usize; 3] {
    let n_grp = n_sb.div_ceil(4);
    let n_sb = 4 * n_grp * (banks - 1) + n_sb;
    [COLS * 256 * n_grp * banks, COLS * 8 * n_sb, COLS * 2 * n_sb]
}

/// Where a form of columns of `n_grp` (begun) groups of four super-blocks holds block `b` (128 values) of
/// column `col`: the column of a place, and the block its places are those of.
#[inline(always)]
pub(crate) fn seat((col, b): (usize, usize), n_grp: usize) -> (usize, usize) {
    (col % COLS, b + 8 * n_grp * (col / COLS))
}

/// [`lens`] for `m` columns of `k` values with `q` as long as the three planes need to hold the bytes of
/// a [`Q8Act`] of `m` columns; `None` where that is shorter than the form's own.
const fn lens_in_place_of(m: usize, k: usize) -> Option<[usize; 3]> {
    let [q, s8, d8] = lens(k / 256, m.div_ceil(COLS));
    match (Q8Act::bytes_at(m, k) / 4).checked_sub(s8 + d8) {
        Some(room) if room >= q => Some([room, s8, d8]),
        _ => None,
    }
}

/// Whether `gpu` projects a dense site of type `ty` over `m` columns through this form
/// ([`narrow::by_name`]). An integrated device keeps the entries that ask L2 for each row ahead
/// ([`Gpu::beside`]).
#[must_use]
pub fn runs(gpu: &Gpu, ty: GgmlType, m: usize) -> bool {
    matches!(
        narrow::by_name(ty, m, gpu.beside()),
        Some(narrow::Act::Interleaved(_))
    )
}

/// The warps of the entries a multiprocessor holds at once: two blocks, at up to 128 registers a
/// thread.
const HELD_WARPS: usize = 2 * ROWS_PER_BLOCK;

/// Whether a warp walks two of a matrix's `rows` on a card of `units` multiprocessors: where half as
/// many warps are still as many as the card holds at once, so that a pair takes nothing from the
/// weights in flight and halves the reads of the columns.
const fn pairs(rows: usize, units: usize) -> bool {
    rows >= 2 * HELD_WARPS * units
}

/// Whether a warp of a launch over `m` columns walks two of a matrix's `rows`: [`pairs`], unless the
/// columns are past one bank and `asked` names the form.
const fn walks_two((rows, m): (usize, usize), units: usize, asked: Option<bool>) -> bool {
    match asked {
        Some(two) if m > COLS => two,
        _ => pairs(rows, units),
    }
}

/// A stride's activation for one lane: its 32-value sub-block's eight words, sum and scale, each of
/// all four columns.
struct Places {
    q: [[u32; 4]; 8],
    s: [u32; 4],
    d: [f32; 4],
}

/// Sub-block `b`'s places, of 32 values.
///
/// # Safety
///
/// `q`, `s8` and `d8` are a [`Q8Cols`]' planes, 16-byte aligned, of more than `b / 8` super-blocks.
#[inline(always)]
unsafe fn places((q, s8, d8): (&[u32], &[i32], &[f32]), b: usize) -> Places {
    let slot = 256 * (b >> 5) + (b & 31);
    macro_rules! word {
        ($i:literal) => {
            // SAFETY: slot + 224 < 256 · ceil(n_sb / 4) places of four, aligned by this fn's contract.
            unsafe { (*q.as_ptr().add(4 * (slot + 32 * $i)).cast::<U32x4>()).0 }
        };
    }
    Places {
        q: [
            word!(0),
            word!(1),
            word!(2),
            word!(3),
            word!(4),
            word!(5),
            word!(6),
            word!(7),
        ],
        // SAFETY: b < 8 · n_sb places of four sums, aligned by this fn's contract.
        s: unsafe { (*s8.as_ptr().add(4 * b).cast::<U32x4>()).0 },
        // SAFETY: b / 4 < 2 · n_sb places of four scales, aligned by this fn's contract.
        d: unsafe { (*d8.as_ptr().add(4 * (b >> 2)).cast::<F32x4>()).0 },
    }
}

/// [`Places`] of a 16-value sub-block, whose terms take no sum.
struct Places16 {
    q: [[u32; 4]; 4],
    d: [f32; 4],
}

/// Sub-block `b`'s places, of 16 values: the words `4b ..` of each column.
///
/// # Safety
///
/// `q` and `d8` are a [`Q8Cols`]' planes, 16-byte aligned, of more than `b / 16` super-blocks.
#[inline(always)]
unsafe fn places16((q, d8): (&[u32], &[f32]), b: usize) -> Places16 {
    let slot = q4_slot((4 * b) as u32) as usize;
    macro_rules! word {
        ($i:literal) => {
            // SAFETY: words 4b .. 4b + 4 stand in one octet, a run of slots 32 apart, all below the
            // plane's 256 · ceil(n_sb / 4) places of four, aligned by this fn's contract.
            unsafe { (*q.as_ptr().add(4 * (slot + 32 * $i)).cast::<U32x4>()).0 }
        };
    }
    Places16 {
        q: [word!(0), word!(1), word!(2), word!(3)],
        // SAFETY: b / 8 < 2 · n_sb places of four scales, aligned by this fn's contract.
        d: unsafe { (*d8.as_ptr().add(4 * (b >> 3)).cast::<F32x4>()).0 },
    }
}

/// Column `$c`'s eight words of `$a`.
macro_rules! col {
    ($a:expr, $c:literal) => {
        [
            $a.q[0][$c],
            $a.q[1][$c],
            $a.q[2][$c],
            $a.q[3][$c],
            $a.q[4][$c],
            $a.q[5][$c],
            $a.q[6][$c],
            $a.q[7][$c],
        ]
    };
}

/// A weight type of the walk: a sub-block's words apart from their arithmetic, so that a pass can ask
/// for all of its weights first.
trait Ahead {
    /// Bytes of a 256-value super-block.
    const BYTES: usize;
    /// Sub-blocks of a super-block, a lane each: 8 of 32 values or 16 of 16, so that a stride is four
    /// super-blocks or two.
    const SUBS: usize;
    /// Whether a pass holds four strides of one row, or two of a pair; else two, or one.
    const DEEP: bool;
    /// A sub-block's words, as read.
    type Raw: Copy;
    /// What the decode reads besides them.
    type Tab: Copy;
    /// A sub-block's codes and factors.
    type Codes: Copy;
    /// A sub-block's activation, of a bank's four columns.
    type Act;

    /// The words of sub-block `ib` of the super-block at byte `x` of `w`.
    ///
    /// # Safety
    ///
    /// `w` starts on 16 bytes and holds the super-block, `x` a multiple of [`Ahead::BYTES`],
    /// `ib <` [`Ahead::SUBS`].
    unsafe fn ask(w: &[u32], x: usize, ib: usize) -> Self::Raw;

    /// The places of sub-block `b` of a bank's columns, the second bank's counted on behind the first's
    /// whole groups of four super-blocks ([`seat`]).
    ///
    /// # Safety
    ///
    /// `act` is a [`Q8Cols`]' planes that hold more than `b /` [`Ahead::SUBS`] super-blocks so counted.
    unsafe fn take(act: (&[u32], &[i32], &[f32]), b: usize) -> Self::Act;

    /// The codes of the sub-block at `at`, [`Ahead::ask`]'s `x` and `ib`, out of its words.
    fn decode(raw: Self::Raw, at: (usize, usize), tab: Self::Tab) -> Self::Codes;

    /// The lane's sums `f` with the term of the codes `v` against each column of `a`: the terms and the
    /// rounding of the type's one-column walk. `split` is `kquant::walk`'s: the stride is the first
    /// of a pair of whole ones.
    fn dot(f: [f32; 4], v: &Self::Codes, a: &Self::Act, split: bool) -> [f32; 4];
}

impl<D: RawSb> Ahead for D {
    const BYTES: usize = D::BB;
    const SUBS: usize = 8;
    const DEEP: bool = true;
    type Raw = <D as RawSb>::Raw;
    type Tab = <D as RawSb>::Tab;
    type Codes = ([u32; 8], <D as RawSb>::Fac, f32);
    type Act = Places;

    #[inline(always)]
    unsafe fn ask(w: &[u32], x: usize, ib: usize) -> Self::Raw {
        D::load_wide(w, x, ib)
    }

    #[inline(always)]
    unsafe fn take(act: (&[u32], &[i32], &[f32]), b: usize) -> Places {
        // SAFETY: this fn's contract, at eight sub-blocks a super-block.
        unsafe { places(act, b) }
    }

    #[inline(always)]
    fn decode(raw: Self::Raw, (x, ib): (usize, usize), tab: Self::Tab) -> Self::Codes {
        <D as RawSb>::decode(raw, x, ib, tab)
    }

    #[inline(always)]
    fn dot(f: [f32; 4], (wv, fac, d): &Self::Codes, a: &Places, _: bool) -> [f32; 4] {
        macro_rules! one {
            ($c:literal) => {
                <D as RawSb>::fold(f[$c], (wv, *fac, *d), (&col!(a, $c), a.d[$c]))
            };
        }
        [one!(0), one!(1), one!(2), one!(3)]
    }
}

/// The sums `f` with a 32-value sub-block's term against each column of `a`, its codes `v` and its
/// scale and offset `k` as Walk A folds them (`kquant::walk`).
#[inline(always)]
fn walk_a(f: [f32; 4], v: &[u32; 8], k: (f32, f32), a: &Places, split: bool) -> [f32; 4] {
    macro_rules! one {
        ($c:literal) => {{
            let x = q4k_sub_value(dp4_all(v, &col!(a, $c)), a.s[$c] as i32, k.0, k.1);
            q4k_acc(f[$c], x, a.d[$c], split)
        }};
    }
    [one!(0), one!(1), one!(2), one!(3)]
}

impl Ahead for Q4k {
    const BYTES: usize = 144;
    const SUBS: usize = 8;
    const DEEP: bool = false;
    /// The header and the two halves of the nibbles.
    type Raw = [[u32; 4]; 3];
    type Tab = ();
    type Codes = ([u32; 8], (f32, f32));
    type Act = Places;

    #[inline(always)]
    unsafe fn ask(w: &[u32], x: usize, ib: usize) -> [[u32; 4]; 3] {
        let sb = x >> 2;
        let qs = sb + 4 + 8 * (ib >> 1);
        macro_rules! quad {
            ($i:expr) => {
                // SAFETY: a super-block is 9 quads of words from a multiple of 144 bytes, so each of
                // these starts on 16 bytes and lies inside it, and so inside w, by this fn's contract.
                unsafe { (*w.as_ptr().add($i).cast::<U32x4>()).0 }
            };
        }
        [quad!(sb), quad!(qs), quad!(qs + 4)]
    }

    #[inline(always)]
    unsafe fn take(act: (&[u32], &[i32], &[f32]), b: usize) -> Places {
        // SAFETY: this fn's contract, at eight sub-blocks a super-block.
        unsafe { places(act, b) }
    }

    #[inline(always)]
    fn decode([h, n0, n1]: [[u32; 4]; 3], (_, ib): (usize, usize), (): ()) -> Self::Codes {
        let (d, dmin) = (
            half_bits_to_f32(h[0] as u16),
            half_bits_to_f32((h[0] >> 16) as u16),
        );
        let (sc, mi) = q4k_scale_min(ib, h[1], h[2], h[3]);
        let nib = (ib as u32 & 1) * 4;
        let v = [
            q4k_nibble(n0[0], nib),
            q4k_nibble(n0[1], nib),
            q4k_nibble(n0[2], nib),
            q4k_nibble(n0[3], nib),
            q4k_nibble(n1[0], nib),
            q4k_nibble(n1[1], nib),
            q4k_nibble(n1[2], nib),
            q4k_nibble(n1[3], nib),
        ];
        (v, q4k_coeff(d, dmin, sc, mi))
    }

    #[inline(always)]
    fn dot(f: [f32; 4], (v, k): &Self::Codes, a: &Places, split: bool) -> [f32; 4] {
        walk_a(f, v, *k, a, split)
    }
}

/// Q6_K (210 bytes: 128 of low nibbles, 64 of high bit pairs, 16 signed scales, `d`): a scale covers 16
/// values, a lane's in `q6k_gemv`'s walk too.
struct Q6k;

impl Ahead for Q6k {
    const BYTES: usize = 210;
    const SUBS: usize = 16;
    const DEEP: bool = true;
    /// The five words that hold the sub-block's sixteen bytes of nibbles, the five of its bit pairs,
    /// its scale's and `d`'s: a super-block starts on 2 bytes.
    type Raw = [u32; 12];
    type Tab = ();
    type Codes = ([u32; 4], (f32, i32));
    type Act = Places16;

    #[inline(always)]
    unsafe fn ask(w: &[u32], x: usize, ib: usize) -> [u32; 12] {
        let l = (x + 64 * (ib >> 3) + 16 * (ib & 3)) >> 2;
        let h = (x + 128 + 32 * (ib >> 3) + 16 * (ib & 1)) >> 2;
        macro_rules! word {
            ($i:expr) => {
                // SAFETY: x is even and ib < 16, so the nibbles' window ends at the latest in the word
                // of byte x + 128, the bit pairs' in that of x + 192, the scale's byte is x + 192 + ib
                // and d's two x + 208 ..: every word holds a byte of the super-block, which is inside w
                // by this fn's contract.
                unsafe { *w.get_unchecked($i) }
            };
        }
        [
            word!(l),
            word!(l + 1),
            word!(l + 2),
            word!(l + 3),
            word!(l + 4),
            word!(h),
            word!(h + 1),
            word!(h + 2),
            word!(h + 3),
            word!(h + 4),
            word!((x + 192 + ib) >> 2),
            word!((x + 208) >> 2),
        ]
    }

    #[inline(always)]
    unsafe fn take((q, _, d8): (&[u32], &[i32], &[f32]), b: usize) -> Places16 {
        // SAFETY: this fn's contract, at sixteen sub-blocks a super-block.
        unsafe { places16((q, d8), b) }
    }

    #[inline(always)]
    fn decode(
        [l0, l1, l2, l3, l4, h0, h1, h2, h3, h4, sw, dw]: [u32; 12],
        (x, ib): (usize, usize),
        (): (),
    ) -> Self::Codes {
        // The super-block starts a word or half a word in, and with it each of its windows.
        let sh = 8 * (x & 2) as u32;
        let (nib, pair) = (((ib >> 2) & 1) as u32 * 4, 2 * ((ib >> 1) & 3) as u32);
        macro_rules! code {
            ($l:ident $m:ident, $h:ident $i:ident) => {
                q6k_dequant(q8_0_code($l, $m, sh), q8_0_code($h, $i, sh), nib, pair)
            };
        }
        let v = [
            code!(l0 l1, h0 h1),
            code!(l1 l2, h1 h2),
            code!(l2 l3, h2 h3),
            code!(l3 l4, h3 h4),
        ];
        let sc = (sw >> (8 * ((x + ib) & 3) as u32)) as u8 as i8 as i32;
        (v, (half_bits_to_f32((dw >> sh) as u16), sc))
    }

    #[inline(always)]
    fn dot(f: [f32; 4], (v, k): &Self::Codes, a: &Places16, _: bool) -> [f32; 4] {
        macro_rules! one {
            ($c:literal) => {{
                let i = q6k_chain(v, &[a.q[0][$c], a.q[1][$c], a.q[2][$c], a.q[3][$c]]);
                q6k_acc(f[$c], i, a.d[$c], *k)
            }};
        }
        [one!(0), one!(1), one!(2), one!(3)]
    }
}

impl Ahead for Q5k {
    const BYTES: usize = 176;
    const SUBS: usize = 8;
    const DEEP: bool = false;
    /// The header, the two halves of the fifth bits and of the nibbles.
    type Raw = [[u32; 4]; 5];
    type Tab = ();
    type Codes = ([u32; 8], (f32, f32));
    type Act = Places;

    #[inline(always)]
    unsafe fn ask(w: &[u32], x: usize, ib: usize) -> [[u32; 4]; 5] {
        let sb = x >> 2;
        let qs = sb + QS_WORD + 8 * (ib >> 1);
        macro_rules! quad {
            ($i:expr) => {
                // SAFETY: a super-block is 11 quads of words from a multiple of 176 bytes, so each
                // of these starts on 16 bytes and lies inside it, and so inside w, by this fn's
                // contract.
                unsafe { (*w.as_ptr().add($i).cast::<U32x4>()).0 }
            };
        }
        [
            quad!(sb),
            quad!(sb + QH_WORD),
            quad!(sb + QH_WORD + 4),
            quad!(qs),
            quad!(qs + 4),
        ]
    }

    #[inline(always)]
    unsafe fn take(act: (&[u32], &[i32], &[f32]), b: usize) -> Places {
        // SAFETY: this fn's contract, at eight sub-blocks a super-block.
        unsafe { places(act, b) }
    }

    #[inline(always)]
    fn decode([h, b0, b1, n0, n1]: [[u32; 4]; 5], (_, ib): (usize, usize), (): ()) -> Self::Codes {
        let k = q5k_scales(h, ib);
        let (nib, bit) = ((ib as u32 & 1) * 4, ib as u32);
        let v = [
            q5k_code(n0[0], b0[0], nib, bit),
            q5k_code(n0[1], b0[1], nib, bit),
            q5k_code(n0[2], b0[2], nib, bit),
            q5k_code(n0[3], b0[3], nib, bit),
            q5k_code(n1[0], b1[0], nib, bit),
            q5k_code(n1[1], b1[1], nib, bit),
            q5k_code(n1[2], b1[2], nib, bit),
            q5k_code(n1[3], b1[3], nib, bit),
        ];
        (v, k)
    }

    #[inline(always)]
    fn dot(f: [f32; 4], (v, k): &Self::Codes, a: &Places, split: bool) -> [f32; 4] {
        walk_a(f, v, *k, a, split)
    }
}

/// A lane's partial sums of a row against a form's columns, a bank each.
type Sums = ([f32; 4], [f32; 4]);

/// Lane `lane`'s partial sums of the row at byte `at.0` of `w` against the four columns of `act`'s first
/// bank and, when `WIDE`, of its second, and of the row at `at.1` when `TWO`, the caller reducing each
/// over the warp. The first pass waits for the grids this one depends on between its weights and its
/// columns, which the caller handed to [`still_written`], so nothing a launch writes is read before.
///
/// # Safety
///
/// `w` starts on 16 bytes and holds `n_sb` super-blocks of [`Ahead::BYTES`] from each of `at`,
/// multiples of that; `act` is a [`Q8Cols`]' planes of `n_sb` super-blocks, of two banks when `WIDE`;
/// `n_grp = ceil(n_sb / 4)`; `lane < 32`; `tab` is `T`'s table, filled.
#[inline(always)]
unsafe fn walk<T: Ahead, const TWO: bool, const WIDE: bool>(
    w: &[u32],
    act: (&[u32], &[i32], &[f32]),
    at: (usize, usize),
    (n_sb, n_grp): (usize, usize),
    lane: usize,
    tab: T::Tab,
) -> (Sums, Sums) {
    // A stride's super-blocks, the whole strides of the row and all of them.
    let stride = 32 / T::SUBS;
    let full = n_sb / stride;
    let strides = if T::SUBS == 8 {
        n_grp
    } else {
        n_sb.div_ceil(stride)
    };
    let (sb, ib) = (lane / T::SUBS, lane % T::SUBS);
    // The sub-blocks the second bank stands behind the first ([`seat`]).
    let far = 4 * T::SUBS * n_grp;
    let (mut f, mut g) = ([0.0f32; 4], [0.0f32; 4]);
    let (mut f_far, mut g_far) = ([0.0f32; 4], [0.0f32; 4]);
    let mut it = 0usize;
    // Strides `it + p` for the listed p, each lane live in every one: their weights, the wait of the
    // first pass, then a stride's columns and its terms at a time, a bank after the other.
    macro_rules! pass {
        ($($p:literal $split:expr, $f:ident $g:ident;)*) => {{
            $(
                let x = T::BYTES * (stride * (it + $p) + sb);
                // SAFETY: super-block stride · (it + $p) + sb < n_sb of the row, inside w by this
                // fn's contract.
                let $f = unsafe { T::ask(w, at.0 + x, ib) };
                // SAFETY: as above, of the second row.
                let $g = if TWO { unsafe { T::ask(w, at.1 + x, ib) } } else { $f };
            )*
            if it == 0 {
                wait_for_last();
            }
            $(
                let x = T::BYTES * (stride * (it + $p) + sb);
                let b = 32 * (it + $p) + lane;
                // SAFETY: the lane's sub-block of that super-block, inside the planes by this fn's
                // contract.
                let a = unsafe { T::take(act, b) };
                let u = T::decode($f, (at.0 + x, ib), tab);
                if WIDE {
                    // Both rows' codes ahead of the dots: they stay for the second bank, their words,
                    // which are more, do not.
                    let v = if TWO { T::decode($g, (at.1 + x, ib), tab) } else { u };
                    f = T::dot(f, &u, &a, $split);
                    if TWO {
                        g = T::dot(g, &v, &a, $split);
                    }
                    // SAFETY: the same sub-block of the second bank, which the planes hold when `WIDE`.
                    let a = unsafe { T::take(act, far + b) };
                    f_far = T::dot(f_far, &u, &a, $split);
                    if TWO {
                        g_far = T::dot(g_far, &v, &a, $split);
                    }
                } else {
                    f = T::dot(f, &u, &a, $split);
                    if TWO {
                        g = T::dot(g, &T::decode($g, (at.1 + x, ib), tab), &a, $split);
                    }
                }
            )*
        }};
    }
    if T::DEEP && !TWO {
        while it + 4 <= full {
            pass!(0 true, f0 g0; 1 false, f1 g1; 2 true, f2 g2; 3 false, f3 g3;);
            it += 4;
        }
    }
    if !TWO || (T::DEEP && !WIDE) {
        while it + 2 <= full {
            pass!(0 true, f0 g0; 1 false, f1 g1;);
            it += 2;
        }
    }
    while it < strides {
        // A last stride of fewer super-blocks than a whole one leaves the lanes past them idle: they
        // read and write nothing, so they have nothing to wait for.
        if stride * it + sb < n_sb {
            let split = it & 1 == 0 && it + 2 <= full;
            pass!(0 split, f0 g0;);
        }
        it += 1;
    }
    ((f, f_far), (g, g_far))
}

/// Thread `at`'s part of an entry: `y[c · rows + r]` = row `r` of `w` against column `c < m` of `act`,
/// one row a warp, or two when `TWO`, over one bank of columns, or two when `WIDE`.
///
/// # Safety
///
/// `w` starts on 16 bytes and holds `rows` rows of `n_sb` super-blocks of [`Ahead::BYTES`] back to
/// back; `act`, `n_sb`, `n_grp` and `tab` as [`walk`]'s; `1 <= m <= 4`, or `<= 8` when `WIDE`;
/// `y.len() >= rows · m`; every thread of the 256-thread block calls it with its own global index.
#[inline(always)]
unsafe fn thread_rows<T: Ahead, const TWO: bool, const WIDE: bool>(
    w: &[u32],
    act: (&[u32], &[i32], &[f32]),
    at: usize,
    (rows, m): (usize, usize),
    (n_sb, n_grp): (usize, usize),
    tab: T::Tab,
    y: &mut DisjointSlice<f32>,
) {
    let row = (at / 32) * (1 + usize::from(TWO));
    let lane = at % 32;
    if row >= rows {
        return;
    }
    // A pair's second row past the last is the first again, and is not stored.
    let next = if TWO && row + 1 < rows { row + 1 } else { row };
    let bytes = T::BYTES * n_sb;
    // The columns past `m`, and what a place holds there, are not stored.
    let m = m.min(if WIDE { MOST_COLS } else { COLS });
    // The quantizer writes the planes while this grid asks for its weights.
    still_written(act.0);
    still_written(act.1);
    still_written(act.2);
    // SAFETY: row, next < rows, so their blocks lie inside w; the rest is this fn's contract.
    let (f, g) = unsafe {
        walk::<T, TWO, WIDE>(
            w,
            act,
            (row * bytes, next * bytes),
            (n_sb, n_grp),
            lane,
            tab,
        )
    };
    // SAFETY: row < rows, m <= 8 is launch-wide, y holds rows · m values, and row row's are this warp's
    // alone, whose 32 lanes are all here (the return above is warp-uniform).
    unsafe { store_token_major(&eight(f), m, (rows, row), lane, y) };
    if TWO && next != row {
        // SAFETY: as above, of row next, which this warp alone holds.
        unsafe { store_token_major(&eight(g), m, (rows, next), lane, y) };
    }
}

/// The sums a column each.
#[inline(always)]
fn eight((a, b): Sums) -> [f32; 8] {
    [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]
}

/// The module and its launcher: a type with `bb` its super-block bytes as the literal the launch
/// contract needs, then its entries, a line each: whether a warp walks two rows, and the banks of
/// columns it reads; `tab` the types that fill IQ2_XXS's table.
macro_rules! cols4_module {
    (
        plain { $( $D:ident $ggml:ident bb $bb:tt {
            $( $entry:ident $prep:ident two $two:tt banks $banks:tt; )*
        } )* }
        tab { $( $TD:ident $tggml:ident bb $tbb:tt {
            $( $tentry:ident $tprep:ident two $ttwo:tt banks $tbanks:tt; )*
        } )* }
    ) => {
        $( const _: () = assert!(<$D as Ahead>::BYTES == $bb); )*
        $( const _: () = assert!(<$TD as Ahead>::BYTES == $tbb); )*

        #[allow(
            dead_code,
            reason = "#[cuda_module] derives an `_unchecked` launcher per entry that no caller uses"
        )]
        #[cuda_module]
        mod cols4 {
            use super::*;

            /// The first `m_cols` columns of `x`, `256 · n_sb` values each back to back, as q8_1 in
            /// `banks` banks of a [`Q8Cols`]' planes: each value's code, each 32-value sum and each
            /// 128-value scale the one `q3k_quantize_q8_1` stores, a block with a non-finite value
            /// refused as it refuses it (a NaN scale over zero codes, [`FaultSite::QuantColumn`]
            /// raised). One warp a 128-value block. Its dependents may start while it runs.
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
                    x.len() >= m_cols * 256 * n_sb,
                    q.len() >= 4 * 256 * n_grp * banks,
                    s8.len() + 128 * n_grp >= 128 * n_grp * banks + 32 * n_sb,
                    d8.len() + 32 * n_grp >= 32 * n_grp * banks + 8 * n_sb,
                    m_cols >= 1,
                    m_cols <= 4 * banks
                )
            )]
            pub fn quantize_q8_1_cols4(
                x: &[f32],
                m_cols: u32,
                n_sb: u32,
                n_grp: u32,
                banks: u32,
                mut q: DisjointSlice<u32>,
                mut s8: DisjointSlice<i32>,
                mut d8: DisjointSlice<f32>,
                fault: FaultSink,
            ) {
                next_may_start();
                // It only bounds the lengths in the launch contract.
                let _ = banks;
                let blk = thread::index_1d().get() / 32;
                let blocks = 2 * n_sb as usize;
                if blk >= m_cols as usize * blocks {
                    return;
                }
                let (col, b) = (blk / blocks, blk % blocks);
                let lane = warp::lane_id() as usize;
                let size = (n_sb as usize, n_grp as usize);
                // SAFETY: col < m_cols <= 4 · banks and b < 2 · n_sb, so the contract bounds x and the
                // planes, n_grp the host's ceil(n_sb / 4); one warp a block, `lane` its lane.
                unsafe {
                    quantize_block(x, (col, b), size, lane, (&mut q, &mut s8, &mut d8), fault);
                }
            }

            $($(
                /// `y[c · n_rows + r]` = row `r` of the matrix against column `c < m_cols` of a form of
                /// the entry's banks, a row a warp, or two (module doc).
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
                        4 * w.len() >= n_rows * $bb * n_sb,
                        q.len() >= 4 * 256 * n_grp * $banks,
                        s8.len() + 128 * n_grp >= 128 * n_grp * $banks + 32 * n_sb,
                        d8.len() + 32 * n_grp >= 32 * n_grp * $banks + 8 * n_sb,
                        y.len() >= n_rows * m_cols,
                        m_cols >= 1,
                        m_cols <= 4 * $banks
                    )
                )]
                pub fn $entry(
                    w: &[u32],
                    q: &[u32],
                    s8: &[i32],
                    d8: &[f32],
                    n_rows: u32,
                    m_cols: u32,
                    n_sb: u32,
                    n_grp: u32,
                    mut y: DisjointSlice<f32>,
                ) {
                    next_may_start();
                    let at = thread::index_1d().get();
                    let (dims, sb) = ((n_rows as usize, m_cols as usize), (n_sb as usize, n_grp as usize));
                    // SAFETY: the launch contract, and the launcher's checks of the alignment and of
                    // n_grp = ceil(n_sb / 4).
                    unsafe {
                        thread_rows::<$D, $two, { $banks == 2 }>(w, (q, s8, d8), at, dims, sb, (), &mut y);
                    }
                }
            )*)*

            $($(
                /// `y[c · n_rows + r]` = row `r` of the matrix against column `c < m_cols` of a form of
                /// the entry's banks, a row a warp, or two (module doc).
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
                        4 * w.len() >= n_rows * $tbb * n_sb,
                        q.len() >= 4 * 256 * n_grp * $tbanks,
                        s8.len() + 128 * n_grp >= 128 * n_grp * $tbanks + 32 * n_sb,
                        d8.len() + 32 * n_grp >= 32 * n_grp * $tbanks + 8 * n_sb,
                        y.len() >= n_rows * m_cols,
                        m_cols >= 1,
                        m_cols <= 4 * $tbanks
                    )
                )]
                pub fn $tentry(
                    w: &[u32],
                    q: &[u32],
                    s8: &[i32],
                    d8: &[f32],
                    n_rows: u32,
                    m_cols: u32,
                    n_sb: u32,
                    n_grp: u32,
                    mut y: DisjointSlice<f32>,
                ) {
                    static mut TAB: SharedArray<u32, IQ2XXS_TAB_WORDS> = SharedArray::UNINIT;
                    next_may_start();
                    // SAFETY: TAB is this block's alone; every thread of the 256-thread block fills
                    // it here, before any return, out of a constant table.
                    let tab = unsafe { Iq2XxsTab::fill(SharedArray::as_raw_mut_ptr(&raw mut TAB)) };
                    let at = thread::index_1d().get();
                    let (dims, sb) = ((n_rows as usize, m_cols as usize), (n_sb as usize, n_grp as usize));
                    // SAFETY: the launch contract, and the launcher's checks of the alignment and of
                    // n_grp = ceil(n_sb / 4).
                    unsafe {
                        thread_rows::<$TD, $ttwo, { $tbanks == 2 }>(w, (q, s8, d8), at, dims, sb, tab, &mut y);
                    }
                }
            )*)*
        }

        /// The types an entry reads, in the table's order, each with its name and the bytes of a
        /// super-block.
        const TYPES: &[(GgmlType, &str, usize)] = &[
            $( (GgmlType::$ggml, stringify!($ggml), $bb), )*
            $( (GgmlType::$tggml, stringify!($tggml), $tbb), )*
        ];

        impl Cols4Kernels {
            /// `y = w · act` for a dense matrix `w` of blocks of type `ty` (rows of whole
            /// super-blocks) over the columns `act` was last quantized to, token-major: column
            /// `c`'s rows from `c · w.rows()`. A type no entry reads, and a form nothing was
            /// quantized into, are refused by name. Asynchronous, allocation-free, capturable.
            pub fn enqueue(
                &self,
                stream: &CudaStream,
                ty: GgmlType,
                (w, act): (&DeviceTensor<u32>, &Q8Cols),
                y: &mut DeviceBuffer<f32>,
            ) -> Result<(), GpuError> {
                let two = walks_two((w.rows(), act.m), self.units, self.asked);
                self.enqueue_rows(stream, ty, (w, act), two, y)
            }

            /// [`Cols4Kernels::enqueue`] at two rows a warp when `two`, else one: the same bits.
            pub fn enqueue_rows(
                &self,
                stream: &CudaStream,
                ty: GgmlType,
                (w, act): (&DeviceTensor<u32>, &Q8Cols),
                two: bool,
                y: &mut DeviceBuffer<f32>,
            ) -> Result<(), GpuError> {
                const WHAT: &str = "Cols4Kernels::enqueue";
                let (rows, m, n_sb) = (w.rows(), act.m, act.n_sb);
                let Some((_, name, bb)) = TYPES.iter().find(|(t, ..)| *t == ty) else {
                    return Err(GpuError::shape(
                        WHAT,
                        format!("no entry of interleaved columns reads blocks of {ty}"),
                    ));
                };
                stack_experts(WHAT, name, *bb, w, n_sb, rows)?;
                check_alignment::<U32x4, _>(WHAT, "w", w.buf())?;
                if m == 0 {
                    return Err(GpuError::state(WHAT, "columns quantized into the form"));
                }
                if y.len() < rows * m {
                    return Err(GpuError::shape(
                        WHAT,
                        format!("{rows} rows of {m} columns into {} values", y.len()),
                    ));
                }
                let blocks = rows.div_ceil(ROWS_PER_BLOCK * (1 + usize::from(two)));
                let cfg = LaunchConfig1D::new(launch_u32(WHAT, "blocks", blocks)?, THREADS, 0);
                let n_rows = launch_u32(WHAT, "n_rows", rows)?;
                let m = launch_u32(WHAT, "m", m)?;
                let n_sb = launch_u32(WHAT, "n_sb", n_sb)?;
                let n_grp = n_sb.div_ceil(4);
                let (q, s8, d8) = (&act.q, &act.s8, &act.d8);
                match (ty, two, act.m.div_ceil(COLS)) {
                    $($(
                        (GgmlType::$ggml, $two, $banks) => {
                            let prep = self.module.$prep(cfg)?;
                            self.module.$entry(
                                stream, &prep, w.buf(), q, s8, d8, n_rows, m, n_sb, n_grp, y,
                            )?;
                        }
                    )*)*
                    $($(
                        (GgmlType::$tggml, $ttwo, $tbanks) => {
                            let prep = self.module.$tprep(cfg)?;
                            self.module.$tentry(
                                stream, &prep, w.buf(), q, s8, d8, n_rows, m, n_sb, n_grp, y,
                            )?;
                        }
                    )*)*
                    _ => {
                        return Err(GpuError::state(WHAT, "a type of the table without its launch"));
                    }
                }
                Ok(())
            }
        }
    };
}

/// Lane `lane`'s part of 128-value block `b` of column `col` of `x` in interleaved q8_1
/// (`quantize_q8_1_cols4`), by [`crate::q8_1_quant_vals`]'s rule: the scale is the block's largest magnitude over 127, or 1
/// for a block of zeros, and a block with a non-finite value is refused whole.
///
/// # Safety
///
/// `x` holds columns `0 ..= col` of `256 · n_sb` values, the planes [`seat`]'s banks of `n_sb`
/// super-blocks up to `col`'s, `n_grp = ceil(n_sb / 4)`, `b < 2 · n_sb`; the 32 lanes of one warp call it
/// for a block, and no other warp for that block.
#[inline(always)]
unsafe fn quantize_block(
    x: &[f32],
    (col, b): (usize, usize),
    (n_sb, n_grp): (usize, usize),
    lane: usize,
    (q, s8, d8): (
        &mut DisjointSlice<u32>,
        &mut DisjointSlice<i32>,
        &mut DisjointSlice<f32>,
    ),
    fault: FaultSink,
) {
    let base = col * 256 * n_sb + 128 * b + 4 * lane;
    // SAFETY: base + 3 < (col + 1) · 256 · n_sb <= x.len() by this fn's contract.
    let v = unsafe {
        [
            *x.get_unchecked(base),
            *x.get_unchecked(base + 1),
            *x.get_unchecked(base + 2),
            *x.get_unchecked(base + 3),
        ]
    };
    // SAFETY: this fn's contract, `v` the lane's four values of the block.
    unsafe { quantize_quads(v, seat((col, b), n_grp), lane, (q, s8, d8), fault) }
}

/// [`quantize_block`] of values the warp holds: `v` is values `4 · lane ..` of the block whose [`seat`] is
/// column `col` of block `b`'s places.
///
/// # Safety
///
/// The planes hold the places of block `b`, `col < 4`; the 32 lanes of one warp
/// call it for a block, and no other warp for that block.
#[inline(always)]
pub(crate) unsafe fn quantize_quads(
    v: [f32; 4],
    (col, b): (usize, usize),
    lane: usize,
    (q, s8, d8): (
        &mut DisjointSlice<u32>,
        &mut DisjointSlice<i32>,
        &mut DisjointSlice<f32>,
    ),
    fault: FaultSink,
) {
    let refused = warp::ballot(!crate::fault::quad_finite(v)) != 0;
    let amax = warp::reduce_max_f32(v[0].abs().max(v[1].abs()).max(v[2].abs()).max(v[3].abs()));
    let d = if amax > 0.0 { amax / 127.0 } else { 1.0 };
    let (word, sum) = q8_quad(v, d);
    let (word, sum, d) = if refused {
        (0, 0, f32::NAN)
    } else {
        (word, sum, d)
    };
    let slot = q4_slot((32 * b + lane) as u32) as usize;
    // SAFETY: q4_slot permutes the words of each group of four super-blocks onto that group's 256
    // places, all there where one of its blocks is, and element col of a place is this column's alone.
    unsafe { *q.get_unchecked_mut(4 * slot + col) = word };
    // The octet's sum, on each of its lanes.
    let mut g = sum;
    g += warp::shuffle_xor(g as u32, 1) as i32;
    g += warp::shuffle_xor(g as u32, 2) as i32;
    g += warp::shuffle_xor(g as u32, 4) as i32;
    if lane & 7 == 0 {
        // SAFETY: 32-value group 4b + lane / 8 is one of block b's four, one lane a group.
        unsafe { *s8.get_unchecked_mut(4 * (4 * b + (lane >> 3)) + col) = g };
    }
    if lane == 0 {
        // SAFETY: block b's scale, one lane a block.
        unsafe { *d8.get_unchecked_mut(4 * b + col) = d };
        if refused {
            fault.raise(FaultSite::QuantColumn);
        }
    }
}

/// The entries' launchers.
pub struct Cols4Kernels {
    module: cols4::LoadedModule,
    /// Multiprocessors of the context's device ([`pairs`]).
    units: usize,
    /// Whether a warp walks two rows past one bank of columns, where `BLOOMERY_COLS8` names the form.
    asked: Option<bool>,
}

impl Cols4Kernels {
    /// Load the module into `ctx`. Load-time only.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Cols4Kernels, GpuError> {
        // SAFETY: this package owns cols4's embedded bundle; its launchers check their launch
        // contracts.
        let module = unsafe { crate::shared_module!(cols4, ctx)? };
        let units = crate::raw_device_attribute(
            ctx.cu_device(),
            sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
            "cuDeviceGetAttribute(MULTIPROCESSOR_COUNT)",
        )?;
        let units = usize::try_from(units).map_err(|_| {
            GpuError::shape("Cols4Kernels::load", format!("{units} multiprocessors"))
        })?;
        let cols8 =
            bloomery_levers::cols8().map_err(|e| GpuError::plan("Cols4Kernels::load", e))?;
        let asked = match cols8 {
            Cols8::OneRow => Some(false),
            Cols8::TwoRows => Some(true),
            Cols8::Ruled | Cols8::Off | Cols8::Never => None,
        };
        Ok(Cols4Kernels {
            module,
            units,
            asked,
        })
    }

    /// `act` = the first `m` (1..= its [`Q8Cols::room`]) columns of the f32 rows `x`, a block with a
    /// non-finite value raising into `fault`. Asynchronous, allocation-free, capturable.
    pub fn enqueue_quantize(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<f32>,
        m: usize,
        act: &mut Q8Cols,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "Cols4Kernels::enqueue_quantize";
        if !(1..=act.room()).contains(&m) || x.len() < m * act.k() {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{m} columns of {} values out of {}; the form holds 1..={}",
                    act.k(),
                    x.len(),
                    act.room()
                ),
            ));
        }
        let warps = launch_u32(WHAT, "warps", m * 2 * act.n_sb)?;
        let prep = self
            .module
            .prepare_quantize_q8_1_cols4(LaunchConfig1D::new(
                warps.div_ceil(ROWS_PER_BLOCK as u32),
                THREADS,
                0,
            ))?;
        let n_sb = launch_u32(WHAT, "n_sb", act.n_sb)?;
        self.module.quantize_q8_1_cols4(
            stream,
            &prep,
            x,
            launch_u32(WHAT, "m", m)?,
            n_sb,
            n_sb.div_ceil(4),
            launch_u32(WHAT, "banks", m.div_ceil(COLS))?,
            &mut act.q,
            &mut act.s8,
            &mut act.d8,
            fault,
        )?;
        act.m = m;
        Ok(())
    }
}

cols4_module! {
    plain {
        Iq1S IQ1_S bb 50 {
            iq1_s_cols4 prepare_iq1_s_cols4 two false banks 1;
            iq1_s_cols4_two prepare_iq1_s_cols4_two two true banks 1;
            iq1_s_cols8 prepare_iq1_s_cols8 two false banks 2;
            iq1_s_cols8_two prepare_iq1_s_cols8_two two true banks 2;
        }
        Iq1M IQ1_M bb 56 {
            iq1_m_cols4 prepare_iq1_m_cols4 two false banks 1;
            iq1_m_cols4_two prepare_iq1_m_cols4_two two true banks 1;
            iq1_m_cols8 prepare_iq1_m_cols8 two false banks 2;
            iq1_m_cols8_two prepare_iq1_m_cols8_two two true banks 2;
        }
        Iq2Xs IQ2_XS bb 74 {
            iq2_xs_cols4 prepare_iq2_xs_cols4 two false banks 1;
            iq2_xs_cols4_two prepare_iq2_xs_cols4_two two true banks 1;
            iq2_xs_cols8 prepare_iq2_xs_cols8 two false banks 2;
            iq2_xs_cols8_two prepare_iq2_xs_cols8_two two true banks 2;
        }
        Iq2S IQ2_S bb 82 {
            iq2_s_cols4 prepare_iq2_s_cols4 two false banks 1;
            iq2_s_cols4_two prepare_iq2_s_cols4_two two true banks 1;
            iq2_s_cols8 prepare_iq2_s_cols8 two false banks 2;
            iq2_s_cols8_two prepare_iq2_s_cols8_two two true banks 2;
        }
        Iq3Xxs IQ3_XXS bb 98 {
            iq3_xxs_cols4 prepare_iq3_xxs_cols4 two false banks 1;
            iq3_xxs_cols4_two prepare_iq3_xxs_cols4_two two true banks 1;
            iq3_xxs_cols8 prepare_iq3_xxs_cols8 two false banks 2;
            iq3_xxs_cols8_two prepare_iq3_xxs_cols8_two two true banks 2;
        }
        Iq3S IQ3_S bb 110 {
            iq3_s_cols4 prepare_iq3_s_cols4 two false banks 1;
            iq3_s_cols4_two prepare_iq3_s_cols4_two two true banks 1;
            iq3_s_cols8 prepare_iq3_s_cols8 two false banks 2;
            iq3_s_cols8_two prepare_iq3_s_cols8_two two true banks 2;
        }
        Iq4Xs IQ4_XS bb 136 {
            iq4_xs_cols4 prepare_iq4_xs_cols4 two false banks 1;
            iq4_xs_cols4_two prepare_iq4_xs_cols4_two two true banks 1;
            iq4_xs_cols8 prepare_iq4_xs_cols8 two false banks 2;
            iq4_xs_cols8_two prepare_iq4_xs_cols8_two two true banks 2;
        }
        Q2k Q2_K bb 84 {
            q2_k_cols4 prepare_q2_k_cols4 two false banks 1;
            q2_k_cols4_two prepare_q2_k_cols4_two two true banks 1;
            q2_k_cols8 prepare_q2_k_cols8 two false banks 2;
            q2_k_cols8_two prepare_q2_k_cols8_two two true banks 2;
        }
        Q2_0 Q2_0 bb 72 {
            q2_0_cols4 prepare_q2_0_cols4 two false banks 1;
            q2_0_cols4_two prepare_q2_0_cols4_two two true banks 1;
            q2_0_cols8 prepare_q2_0_cols8 two false banks 2;
            q2_0_cols8_two prepare_q2_0_cols8_two two true banks 2;
        }
        Q4k Q4_K bb 144 {
            q4_k_cols4 prepare_q4_k_cols4 two false banks 1;
            q4_k_cols4_two prepare_q4_k_cols4_two two true banks 1;
            q4_k_cols8 prepare_q4_k_cols8 two false banks 2;
            q4_k_cols8_two prepare_q4_k_cols8_two two true banks 2;
        }
        Q5k Q5_K bb 176 {
            q5_k_cols4 prepare_q5_k_cols4 two false banks 1;
            q5_k_cols4_two prepare_q5_k_cols4_two two true banks 1;
            q5_k_cols8 prepare_q5_k_cols8 two false banks 2;
            q5_k_cols8_two prepare_q5_k_cols8_two two true banks 2;
        }
        Q6k Q6_K bb 210 {
            q6_k_cols4 prepare_q6_k_cols4 two false banks 1;
            q6_k_cols4_two prepare_q6_k_cols4_two two true banks 1;
            q6_k_cols8 prepare_q6_k_cols8 two false banks 2;
            q6_k_cols8_two prepare_q6_k_cols8_two two true banks 2;
        }
    }
    tab {
        Iq2Xxs IQ2_XXS bb 66 {
            iq2_xxs_cols4 prepare_iq2_xxs_cols4 two false banks 1;
            iq2_xxs_cols4_two prepare_iq2_xxs_cols4_two two true banks 1;
            iq2_xxs_cols8 prepare_iq2_xxs_cols8 two false banks 2;
            iq2_xxs_cols8_two prepare_iq2_xxs_cols8_two two true banks 2;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        COLS, Cols4Kernels, HELD_WARPS, MOST_COLS, Q8Cols, TYPES, lens, lens_in_place_of, pairs,
        seat, walks_two,
    };
    use crate::fault::FaultSink;
    use crate::graph::Graph;
    use crate::linear::norm_gate::{GdnGate, NormGateArgs, NormGateKernels, NormOut};
    use crate::overlap::tests::{HANDED, Slow, bits, compiled};
    use crate::q6k_sel::Q6kSelKernels;
    use crate::quant_sel::QuantSelKernels;
    use crate::raw_cols::tests::matrix;
    use crate::span_test::Lcg;
    use crate::{DeviceBufferRaw, DeviceTensor, Gpu, Q8Act};
    use cuda_core::{CudaStream, DeviceBuffer};
    use gguf::quant::{GgmlType, dequant_row};
    use model::placement::heads::{HeadForm, HeadReads, head_part};
    use std::cell::RefCell;

    /// The columns and the rows a warp of a type's four entries.
    const WALKS: [(usize, bool); 4] = [
        (COLS, false),
        (COLS, true),
        (MOST_COLS, false),
        (MOST_COLS, true),
    ];

    /// The words of `rows` rows of `bytes`, padded to whole words a row.
    fn words(bytes: &[u8], rows: usize) -> Vec<u32> {
        let mut padded = bytes.to_vec();
        padded.resize(bytes.len().next_multiple_of(4 * rows), 0);
        let quads = padded.as_chunks::<4>().0;
        quads.iter().map(|b| u32::from_le_bytes(*b)).collect()
    }

    /// Two rows a warp from the row count whose pairs still fill the card. Mutant: `pairs` without
    /// its factor 2.
    #[test]
    fn a_warp_walks_two_rows_only_where_the_pairs_fill_the_card() {
        assert_eq!(HELD_WARPS, 16);
        for (rows, units, want) in [
            (8192, 170, true),
            (5440, 170, true),
            (5439, 170, false),
            (4096, 170, false),
            (2048, 170, false),
            (4096, 82, true),
        ] {
            assert_eq!(pairs(rows, units), want, "{rows} rows on {units}");
        }
    }

    /// A form asked for by name is every matrix's past four columns, and no launch's up to them. Mutant:
    /// `walks_two` without `m > COLS` (2,048 rows at four columns walk two).
    #[test]
    fn a_named_form_is_the_wide_launches_alone() {
        for rows in [2048, 4096, 8192] {
            for m in 1..=MOST_COLS {
                let ruled = pairs(rows, 170);
                assert_eq!(walks_two((rows, m), 170, None), ruled, "{rows} x {m}");
                for two in [false, true] {
                    let want = if m > 4 { two } else { ruled };
                    assert_eq!(walks_two((rows, m), 170, Some(two)), want, "{rows} x {m}");
                }
            }
        }
    }

    /// A one-expert head's quantized rows take the bytes its plan counts in either form: the plan is
    /// drawn before the card, which picks the form, is known. The interleaved form fits in them but at two
    /// columns of 512 values or fewer, where the head keeps the other. Mutant: `lens_in_place_of` with the
    /// form's own `lens` (4,576 B, not the planned 6,384, at two rows of 768 values).
    #[test]
    fn a_heads_rows_take_their_planned_bytes_in_either_form() {
        const VOCAB: usize = 1_000;
        for (m, n_sb) in (2..=MOST_COLS).flat_map(|m| (1..=64).map(move |n_sb| (m, n_sb))) {
            let k = 256 * n_sb;
            let part = |reads| {
                let form = HeadForm {
                    vocab: VOCAB,
                    k,
                    normed: true,
                    reads,
                };
                head_part("h", form, m).bytes()
            };
            // Past the f32 rows' buffers: an id a row, the token-major logits and the quantized rows.
            let ids_and_logits = (4 * (m + m * VOCAB)) as u64;
            let planned = part(HeadReads::OneExpertSel) - part(HeadReads::F32) - ids_and_logits;
            let what = format!("{m} rows of {k} values");
            assert_eq!(Q8Act::bytes_at(m, k) as u64, planned, "{what}");
            let held = lens_in_place_of(m, k).map(|lens| 4 * lens.iter().sum::<usize>() as u64);
            assert_eq!(held, (m > 2 || n_sb > 2).then_some(planned), "{what}");
        }
    }

    /// The blocks of a form's columns have places of their own inside its planes, those of the second bank
    /// behind all of the first's, at whole and begun groups of four super-blocks; a form's planes end with
    /// its last block's. Mutant: `seat` with `8 * (n_grp - 1)` a bank (column 4's first block on column
    /// 0's).
    #[test]
    fn a_columns_blocks_have_places_of_their_own() {
        for (n_sb, cols) in (1..=9).flat_map(|n| (1..=MOST_COLS).map(move |c| (n, c))) {
            let [q, s8, d8] = lens(n_sb, cols.div_ceil(COLS));
            let mut seen = std::collections::HashSet::new();
            let (mut groups, mut last) = (0, 0);
            for (c, b) in (0..cols).flat_map(|c| (0..2 * n_sb).map(move |b| (c, b))) {
                let (col, b) = seat((c, b), n_sb.div_ceil(4));
                assert!(col < COLS && seen.insert((col, b)), "{n_sb}: column {c}");
                (groups, last) = (groups.max(b / 8 + 1), last.max(b + 1));
            }
            let want = [4 * 256 * groups, 4 * 4 * last, 4 * last];
            assert_eq!([q, s8, d8], want, "{cols} columns of {n_sb} super-blocks");
        }
    }

    /// Every type over two to eight columns, a row and two rows a warp: column `c`'s rows are the
    /// one-column launch's on that column bit for bit, over widths of every pass (four strides, two,
    /// one, a partial last one) and an odd row count that does not fill the last block, nothing past the
    /// columns written; the values are the row's own dequantization's within the rounding of the
    /// columns' eight bits. The form is quantized to eight columns first, so a launch over fewer reads
    /// places whose other columns hold values.
    ///
    /// Mutants: `places` with `4 * (slot + 32 * $i)` one place on (another lane's codes); its scales
    /// at `4 * (b >> 3)`; `quantize_block`'s sums at `4 * (4 * b) + col` (Q4_K and Q5_K part); `split`
    /// false in the two-stride pass (Q4_K and Q5_K alone part); `thread_rows` storing `f` for the
    /// pair's second row; `Q6k`'s `sh` 0 (Q6_K alone parts, at two super-blocks and past them);
    /// `places16`'s scales at `4 * (b >> 2)` (Q6_K alone); `walk`'s `far` 0 (column 4 is column 0);
    /// its `far` by 32 for `4 * T::SUBS` (Q6_K alone parts, from column 4 on); `g_far` of `u` for `v`
    /// (two rows a warp, from column 4 on); `thread_rows`'s `m.min(COLS)` at either width (column 4
    /// holds the sentinel).
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it"]
    fn hw_a_gemv_of_interleaved_columns_is_each_column_alone() {
        const ROWS: usize = 61;
        const SENT: f32 = 7.5;
        let gpu = Gpu::new().expect("card");
        let stream = gpu.stream();
        let alone_k = QuantSelKernels::load(gpu.context(), gpu.fault_word()).expect("module");
        let alone_6 = Q6kSelKernels::load(gpu.context(), gpu.fault_word()).expect("module");
        let kernels = Cols4Kernels::load(gpu.context()).expect("module");
        let one = DeviceBuffer::from_host(stream, &[0u32; 1]).expect("ids");
        let sink = || gpu.unlabelled_sink();
        let mut rng = Lcg(0x5eed_0052);
        for &(ty, name, bb) in TYPES {
            for n_sb in [1usize, 3, 4, 5, 8, 11, 16, 24, 30] {
                let k = 256 * n_sb;
                let bytes = matrix(ty, bb, ROWS, n_sb, &mut rng);
                let words = words(&bytes, ROWS);
                let w =
                    DeviceTensor::upload(stream, &words, ROWS, words.len() / ROWS).expect("matrix");
                let x: Vec<f32> = (0..MOST_COLS * k)
                    .map(|_| rng.half_to_one_and_a_half() - 1.0)
                    .collect();
                let alone: Vec<Vec<f32>> = (0..MOST_COLS)
                    .map(|c| {
                        let x = DeviceBuffer::from_host(stream, &x[c * k..(c + 1) * k]).expect("x");
                        let mut act = Q8Act::with_slots(stream, 1, k).expect("act");
                        gpu.enqueue_quantize_q8_1(&x, &mut act).expect("quantize");
                        let mut y = DeviceBuffer::<f32>::zeroed(stream, ROWS).expect("y");
                        // The launch a site of the type makes at one column (`site::kgemv_on`).
                        match ty {
                            GgmlType::Q4_K => gpu.enqueue_gemv_q4k_on(stream, &w, &act, &mut y),
                            GgmlType::Q6_K if n_sb.is_multiple_of(2) => {
                                gpu.enqueue_gemv_q6k_on(stream, &w, &act, &mut y)
                            }
                            GgmlType::Q6_K => alone_6
                                .enqueue_gemv_q6k_sel(stream, &w, &act, &one, 1, ROWS, &mut y),
                            _ => alone_k.enqueue_gemv_one_expert(
                                stream,
                                ty,
                                (&w, &act, &one),
                                sink(),
                                &mut y,
                            ),
                        }
                        .expect("launch");
                        y.to_host_vec(stream).expect("rows")
                    })
                    .collect();
                for c in 1..MOST_COLS {
                    assert!(
                        !alone[..c].contains(&alone[c]),
                        "{name} {n_sb}: two columns of one value"
                    );
                }
                let mut wv = vec![0.0f32; k];
                for r in 0..ROWS {
                    let rb = bb * n_sb;
                    dequant_row(ty, &bytes[r * rb..(r + 1) * rb], &mut wv).expect("dequant");
                    let mass: f64 = wv.iter().map(|&a| f64::from(a).abs()).sum();
                    let bound = mass * (0.5 / 254.0) * 1.01;
                    for (c, col) in alone.iter().enumerate() {
                        let xc = &x[c * k..(c + 1) * k];
                        let terms = wv.iter().zip(xc);
                        let dot: f64 = terms.map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
                        let err = (f64::from(col[r]) - dot).abs();
                        assert!(
                            err <= bound,
                            "{name} {n_sb} row {r} column {c}: {err} > {bound}"
                        );
                    }
                }
                let xb = DeviceBuffer::from_host(stream, &x).expect("x");
                let mut act = Q8Cols::new(stream, k, MOST_COLS).expect("the form");
                for m in (2..=MOST_COLS).rev() {
                    kernels
                        .enqueue_quantize(stream, &xb, m, &mut act, sink())
                        .expect("quantize");
                    for two in [false, true] {
                        let host = vec![SENT; (m + 1) * ROWS];
                        let mut y = DeviceBuffer::from_host(stream, &host).expect("y");
                        kernels
                            .enqueue_rows(stream, ty, (&w, &act), two, &mut y)
                            .expect("launch");
                        let y = y.to_host_vec(stream).expect("rows");
                        assert!(
                            y[m * ROWS..].iter().all(|&v| v == SENT),
                            "{name} {n_sb} m={m} two={two}: a value past the columns"
                        );
                        for (c, want) in alone.iter().take(m).enumerate() {
                            let got = &y[c * ROWS..(c + 1) * ROWS];
                            let off = got
                                .iter()
                                .zip(want)
                                .filter(|(g, w)| g.to_bits() != w.to_bits());
                            assert_eq!(
                                off.count(),
                                0,
                                "{name} {n_sb} m={m} two={two}: column {c} is not its own launch"
                            );
                        }
                    }
                }
            }
        }
        assert!(gpu.take_fault().expect("fault word").is_none(), "a fault");
    }

    /// A block with a non-finite value is refused as the other quantizer refuses it: the fault is
    /// raised, every row of its column is NaN, and the columns beside it keep their bits. Mutant: the
    /// `refused` arm of `quantize_block` taken out.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it"]
    fn hw_a_non_finite_value_refuses_its_block_of_interleaved_columns() {
        const ROWS: usize = 24;
        let gpu = Gpu::new().expect("card");
        let stream = gpu.stream();
        let kernels = Cols4Kernels::load(gpu.context()).expect("module");
        let mut rng = Lcg(0x5eed_0053);
        let k = 2048;
        let words = words(&matrix(GgmlType::Q5_K, 176, ROWS, 8, &mut rng), ROWS);
        let w = DeviceTensor::upload(stream, &words, ROWS, words.len() / ROWS).expect("matrix");
        // A column of either bank, each with others beside it.
        let (m, refused) = (7, [1, 5]);
        let mut x: Vec<f32> = (0..m * k)
            .map(|_| rng.half_to_one_and_a_half() - 1.0)
            .collect();
        let mut act = Q8Cols::new(stream, k, MOST_COLS).expect("the form");
        let mut run = |x: &[f32]| {
            let x = DeviceBuffer::from_host(stream, x).expect("x");
            let mut y = DeviceBuffer::<f32>::zeroed(stream, m * ROWS).expect("y");
            let sink = gpu.unlabelled_sink();
            kernels
                .enqueue_quantize(stream, &x, m, &mut act, sink)
                .expect("quantize");
            kernels
                .enqueue(stream, GgmlType::Q5_K, (&w, &act), &mut y)
                .expect("launch");
            y.to_host_vec(stream).expect("rows")
        };
        let clean = run(&x);
        assert!(gpu.take_fault().expect("fault word").is_none(), "a fault");
        for c in refused {
            x[c * k + 700] = f32::INFINITY;
        }
        let got = run(&x);
        assert!(gpu.take_fault().expect("fault word").is_some(), "no fault");
        for (c, (got, clean)) in got.chunks(ROWS).zip(clean.chunks(ROWS)).enumerate() {
            if refused.contains(&c) {
                assert!(
                    got.iter().all(|v| v.is_nan()),
                    "column {c}: a plausible row"
                );
            } else {
                assert_eq!(got, clean, "column {c}");
            }
        }
    }

    /// The product set up while its quantizer runs reads what that one wrote: the pair captured and
    /// replayed over a form cleared before each replay leaves the eager pair's bits, a row and two rows
    /// a warp, over a bank of columns and two. Mutant: `walk`'s wait moved behind its first pass.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it"]
    fn hw_the_product_waits_for_its_quantizer() {
        const K: usize = 6144;
        const ROWS: usize = 512;
        let gpu = Gpu::new().expect("card");
        let stream = gpu.stream();
        let kernels = Cols4Kernels::load(gpu.context()).expect("module");
        let mut rng = Lcg(0x5eed_0054);
        let x: Vec<f32> = (0..MOST_COLS * K)
            .map(|_| rng.half_to_one_and_a_half() - 1.0)
            .collect();
        let x = DeviceBuffer::from_host(stream, &x).expect("x");
        let types = [
            (GgmlType::Q5_K, 176),
            (GgmlType::Q6_K, 210),
            (GgmlType::IQ4_XS, 136),
        ];
        for (ty, bb) in types {
            let words = words(&matrix(ty, bb, ROWS, K / 256, &mut rng), ROWS);
            let w = DeviceTensor::upload(stream, &words, ROWS, words.len() / ROWS).expect("matrix");
            for (m, two) in WALKS {
                let act = RefCell::new(Q8Cols::new(stream, K, m).expect("the form"));
                let y = RefCell::new(DeviceBuffer::<f32>::zeroed(stream, m * ROWS).expect("y"));
                let pair = |s: &CudaStream| {
                    let act = &mut act.borrow_mut();
                    kernels.enqueue_quantize(s, &x, m, act, gpu.unlabelled_sink())?;
                    kernels.enqueue_rows(s, ty, (&w, act), two, &mut y.borrow_mut())
                };
                pair(stream).expect("the eager pair");
                stream.synchronize().expect("its end");
                let want = bits(stream, &y.borrow());
                assert!(want.iter().filter(|v| **v << 1 == 0).count() < want.len() / 8);
                let graph = Graph::capture(stream, pair).expect("the capture");
                assert_eq!(graph.node_count(), 2);
                let early = usize::from(cfg!(bloomery_grid_wait));
                assert_eq!(
                    graph.overlapped(),
                    early,
                    "{ty} m={m} two={two}: set up early"
                );
                for r in 0..20 {
                    {
                        let act = &mut act.borrow_mut();
                        act.q.zero_raw(stream).expect("zeros");
                        act.s8.zero_raw(stream).expect("zeros");
                        act.d8.zero_raw(stream).expect("zeros");
                    }
                    graph.launch(stream).expect("a replay");
                    stream.synchronize().expect("the replay's end");
                    let got = bits(stream, &y.borrow());
                    let off = got.iter().zip(&want).filter(|(g, w)| g != w).count();
                    assert_eq!(off, 0, "{ty} m={m} two={two} replay {r}: {off} values part");
                }
            }
        }
    }

    /// The gated norm that writes its rows' form leaves the rows, the planes and the fault of the norm and
    /// then the form's quantizer, interleaved at two to eight rows and as the by-name gemv's form at one and
    /// three, under both gates; a head with a NaN is refused alike. Set up while that norm runs, the product
    /// over the interleaved form leaves the bits it leaves behind the ended norm. Mutants:
    /// `gdn_norm_gate_cols4` handing `seat` block `wi` for `wi % n_v`; the same without `seat` (the planes
    /// part at five rows); `walk`'s wait moved behind its first pass.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it"]
    fn hw_the_gated_norm_fills_the_form_its_quantizer_does() {
        const N_V: usize = 32;
        const K: usize = 128 * N_V;
        const ROWS: usize = 256;
        type Rows = DeviceBuffer<f32>;
        fn args<'a>(
            (o, z, w): (&'a Rows, &'a Rows, &'a Rows),
            (gate, m): (GdnGate, usize),
            fault: FaultSink,
            y: &'a mut Rows,
        ) -> NormGateArgs<'a> {
            NormGateArgs {
                o,
                z,
                w,
                gate,
                eps: 1e-6,
                n_v: N_V,
                m,
                fault,
                y,
            }
        }
        let gpu = Gpu::new().expect("card");
        let (stream, sink) = (gpu.stream(), gpu.unlabelled_sink());
        let kernels = Cols4Kernels::load(gpu.context()).expect("module");
        let norm = NormGateKernels::load(gpu.context()).expect("the norm");
        let mut rng = Lcg(0x5eed_0056);
        let mut values =
            |n: usize| -> Vec<f32> { (0..n).map(|_| rng.half_to_one_and_a_half() - 1.0).collect() };
        let (rows, z, gain) = (values(MOST_COLS * K), values(MOST_COLS * K), values(128));
        let z = DeviceBuffer::from_host(stream, &z).expect("z");
        let gain = DeviceBuffer::from_host(stream, &gain).expect("the gain");
        let planes = |a: &Q8Cols| {
            (
                a.q.to_host_vec(stream).expect("q"),
                a.s8.to_host_vec(stream).expect("s8"),
                bits(stream, &a.d8),
            )
        };
        let act_planes = |a: &Q8Act| {
            (
                a.q3.to_host_vec(stream).expect("q3"),
                a.q4.to_host_vec(stream).expect("q4"),
                a.q6.to_host_vec(stream).expect("q6"),
                a.s8.to_host_vec(stream).expect("s8"),
                bits(stream, &a.d8),
            )
        };
        for gate in [GdnGate::Silu, GdnGate::Sigmoid] {
            for (m, nan) in [
                (1, false),
                (2, false),
                (3, false),
                (3, true),
                (4, false),
                (5, false),
                (8, true),
                (8, false),
            ] {
                let what = format!("{gate:?} m={m} nan={nan}");
                let mut o = rows.clone();
                if nan {
                    o[K + 3 * 128 + 5] = f32::NAN;
                }
                let o = DeviceBuffer::from_host(stream, &o).expect("o");
                let fault = || gpu.take_fault().expect("fault word").is_some();
                let zeros = || DeviceBuffer::<f32>::zeroed(stream, MOST_COLS * K).expect("y");
                let (mut y, mut y_into) = (zeros(), zeros());
                norm.enqueue_norm_gate(stream, args((&o, &z, &gain), (gate, m), sink, &mut y))
                    .expect("the norm");
                assert_eq!(fault(), nan, "{what}: the norm's fault");
                if m > 1 {
                    let form = || Q8Cols::new(stream, K, m).expect("the form");
                    let (mut want, mut got) = (form(), form());
                    kernels
                        .enqueue_quantize(stream, &y, m, &mut want, sink)
                        .expect("the quantizer");
                    assert_eq!(fault(), nan, "{what}: the quantizer's fault");
                    norm.enqueue_norm_gate_into(
                        stream,
                        args((&o, &z, &gain), (gate, m), sink, &mut y_into),
                        NormOut::Cols4(&mut got),
                    )
                    .expect("the fused norm");
                    assert_eq!(fault(), nan, "{what}: the fused norm's fault");
                    assert_eq!(got.cols(), m, "{what}: the form's columns");
                    assert!(planes(&got) == planes(&want), "{what}: the planes part");
                    assert_eq!(bits(stream, &y_into), bits(stream, &y), "{what}: the rows");
                }
                if m == 1 || m == 3 {
                    let form = || Q8Act::with_slots(stream, m, K).expect("the form");
                    let (mut want, mut got) = (form(), form());
                    gpu.enqueue_quantize_q8_1_on(stream, &y, &mut want, sink)
                        .expect("the quantizer");
                    assert_eq!(fault(), nan, "{what}: the quantizer's fault");
                    norm.enqueue_norm_gate_into(
                        stream,
                        args((&o, &z, &gain), (gate, m), sink, &mut y_into),
                        NormOut::Q8(&mut got),
                    )
                    .expect("the fused norm");
                    assert_eq!(fault(), nan, "{what}: the fused norm's fault");
                    assert!(act_planes(&got) == act_planes(&want), "{what}: q8_1 parts");
                    assert_eq!(bits(stream, &y_into), bits(stream, &y), "{what}: the rows");
                }
            }
        }
        let words = words(&matrix(GgmlType::Q5_K, 176, ROWS, K / 256, &mut rng), ROWS);
        let w = DeviceTensor::upload(stream, &words, ROWS, words.len() / ROWS).expect("matrix");
        let o = DeviceBuffer::from_host(stream, &rows).expect("o");
        let act = RefCell::new(Q8Cols::new(stream, K, MOST_COLS).expect("the form"));
        let normed = RefCell::new(DeviceBuffer::<f32>::zeroed(stream, MOST_COLS * K).expect("y"));
        let out = RefCell::new(DeviceBuffer::<f32>::zeroed(stream, MOST_COLS * ROWS).expect("out"));
        let pair = |s: &CudaStream| {
            let act = &mut act.borrow_mut();
            let y = &mut normed.borrow_mut();
            let args = args((&o, &z, &gain), (GdnGate::Sigmoid, MOST_COLS), sink, y);
            norm.enqueue_norm_gate_into(s, args, NormOut::Cols4(act))?;
            kernels.enqueue_rows(s, GgmlType::Q5_K, (&w, act), false, &mut out.borrow_mut())
        };
        pair(stream).expect("the eager pair");
        stream.synchronize().expect("its end");
        let want = bits(stream, &out.borrow());
        let graph = Graph::capture(stream, pair).expect("the capture");
        assert_eq!(graph.node_count(), 2);
        let early = usize::from(cfg!(bloomery_grid_wait));
        assert_eq!(graph.overlapped(), early, "the product is set up early");
        for r in 0..20 {
            {
                let act = &mut act.borrow_mut();
                act.q.zero_raw(stream).expect("zeros");
                act.s8.zero_raw(stream).expect("zeros");
                act.d8.zero_raw(stream).expect("zeros");
            }
            graph.launch(stream).expect("a replay");
            stream.synchronize().expect("the replay's end");
            assert_eq!(bits(stream, &out.borrow()), want, "replay {r}");
        }
    }

    /// The product set up while a slow launch writes the scales it reads: captured behind it and replayed
    /// over scales cleared before each replay, it leaves the bits it leaves when that launch has ended,
    /// by each of a type's entries. The quantizer ends too soon to hold the product at its wait each time;
    /// this writer runs far longer than a launch takes to set up. Mutants: `walk` without its
    /// `still_written(act.2)`, so that the scales are loaded ahead of the wait whatever the order in the
    /// source; its wait moved behind its first pass.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it"]
    fn hw_the_product_waits_for_a_slow_writer_of_its_columns() {
        const K: usize = 6144;
        const ROWS: usize = 512;
        let gpu = Gpu::new().expect("card");
        let stream = gpu.stream();
        let kernels = Cols4Kernels::load(gpu.context()).expect("module");
        let slow = Slow::new(stream);
        let mut rng = Lcg(0x5eed_0055);
        let x: Vec<f32> = (0..MOST_COLS * K)
            .map(|_| rng.half_to_one_and_a_half() - 1.0)
            .collect();
        let x = DeviceBuffer::from_host(stream, &x).expect("x");
        let mut act = Q8Cols::new(stream, K, MOST_COLS).expect("the form");
        kernels
            .enqueue_quantize(stream, &x, MOST_COLS, &mut act, gpu.unlabelled_sink())
            .expect("quantize");
        act.d8 = DeviceBuffer::zeroed(stream, HANDED).expect("room for all the slow launch writes");
        let act = RefCell::new(act);
        for &(ty, name, bb) in TYPES {
            let words = words(&matrix(ty, bb, ROWS, K / 256, &mut rng), ROWS);
            let w = DeviceTensor::upload(stream, &words, ROWS, words.len() / ROWS).expect("matrix");
            for (m, two) in WALKS {
                // The first `m` of the form's columns.
                act.borrow_mut().m = m;
                let y = RefCell::new(DeviceBuffer::<f32>::zeroed(stream, m * ROWS).expect("y"));
                let product = |s: &CudaStream| {
                    kernels.enqueue_rows(s, ty, (&w, &act.borrow()), two, &mut y.borrow_mut())
                };
                let scales = |s: &CudaStream| slow.launch(&gpu, s, &mut act.borrow_mut().d8);
                scales(stream).expect("the scales");
                stream.synchronize().expect("their end");
                product(stream).expect("the product");
                let want = bits(stream, &y.borrow());
                assert!(want.iter().filter(|v| **v << 1 == 0).count() < want.len() / 8);
                let graph = Graph::capture(stream, |s| {
                    scales(s)?;
                    product(s)
                })
                .expect("the capture");
                assert_eq!(graph.node_count(), 2);
                let early = usize::from(cfg!(bloomery_grid_wait));
                assert_eq!(
                    graph.overlapped(),
                    early,
                    "{name} m={m} two={two}: set up early"
                );
                for r in 0..20 {
                    act.borrow_mut().d8.zero_raw(stream).expect("zeros");
                    graph.launch(stream).expect("a replay");
                    let got = bits(stream, &y.borrow());
                    let off = got.iter().zip(&want).filter(|(g, w)| g != w).count();
                    assert_eq!(
                        off, 0,
                        "{name} m={m} two={two} replay {r}: {off} values part"
                    );
                }
            }
        }
    }

    /// In the compiled entries a pass's weights stand first: ahead of the first wait there is at least
    /// one stride's reads of weights and no dot, and ahead of the first dot at least that and the first
    /// stride's eight places. Mutant: `pass!` asking for each stride's weights beside its fold.
    #[test]
    fn the_compiled_entries_ask_for_weights_before_the_first_dot() {
        // The fewest loads that hold a sub-block's words: IQ4_XS's three.
        const LEAST: usize = 3;
        let entries = compiled();
        for (_, name, _) in TYPES {
            for (suffix, least) in [
                ("cols4", LEAST),
                ("cols4_two", 2 * LEAST),
                ("cols8", LEAST),
                ("cols8_two", 2 * LEAST),
            ] {
                let name = format!("{}_{suffix}", name.to_lowercase());
                let entry = entries.iter().find(|e| e.0 == name);
                let (_, body) = entry.unwrap_or_else(|| panic!("no entry {name}"));
                let dot = body.find("dp4a").expect("a dot");
                let elsewhere = ["ld.param", "ld.shared", "ld.local"];
                let reads = |s: &str| {
                    let lines = s.lines().map(str::trim_start);
                    lines
                        .filter(|l| {
                            l.starts_with("ld.") && !elsewhere.iter().any(|e| l.starts_with(e))
                        })
                        .count()
                };
                assert!(
                    reads(&body[..dot]) >= least + 8,
                    "{name}: reads ahead of the first dot"
                );
                if cfg!(bloomery_grid_wait) {
                    let wait = body.find("griddepcontrol.wait").expect("a wait");
                    assert!(wait < dot, "{name}: a dot ahead of the wait");
                    assert!(
                        reads(&body[..wait]) >= least,
                        "{name}: the wait ahead of the weights"
                    );
                }
            }
        }
    }
}
