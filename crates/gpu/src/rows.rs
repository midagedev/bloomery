//! A row table's rows on the card: the one owner of reading a call's rows of
//! a table held on the host or the NVMe tier, uploading them as read and
//! decoding them there, whatever the table's row format. A model's code
//! names the rows (its hash, its history) and gives the decoded values their
//! meaning; this module neither knows nor cares which model asks.
//!
//! [`RowFormat`] names a row's encoding: IQ4_NL blocks (an f16 scale and 16
//! code bytes a 32 values, `kvalues_iq4nl`), Q8_0 blocks (an f16 scale and
//! 32 i8 codes), Q5_0 blocks (an f16 scale, a u32 of fifth bits and 16 code
//! bytes a 32 values), Q5_1 blocks (an f16 scale, an f16 offset, a u32 of fifth
//! bits and 16 code bytes a 32 values), BF16 values (a u16 a value),
//! bloomery's F8 rows (one E4M3 byte a value at the tensor's scale) or its
//! NVFP4 rows (a UE4M3 scale byte and 8 code bytes a 16 values at the
//! tensor's scale). Rows arrive [`Laid::Rows`], as the file holds them, or,
//! for NVFP4 rows a split table stores apart, [`Laid::Planes`]: every code
//! byte of the read, then every scale byte. The host decode
//! ([`RowFormat::decode`]) and the card's ([`RowKernels::enqueue`]) give
//! the same bits: each value is one exact product of the code's value and
//! the block scale (IQ4_NL: the f16 scale and the code; F8: the doubled
//! UE4M3 half and the sign; NVFP4: the UE4M3 half and the doubled E2M1 code)
//! times the tensor scale where there is one, rounded once; a Q8_0 value is
//! its i8 code as f32 times the block's f16 scale widened to f32, one
//! product rounded once; a Q5_0 value is `(code - 16)` times the block's f16
//! scale, one product rounded once; a Q5_1 value is the 5-bit code times the block's
//! f16 scale plus the block's f16 offset, one rounding (`fma`, the host's
//! `mul_add`: a 5-bit code by an f16 is exact in f32, so the sum alone
//! rounds); a BF16 value is its 16 bits as the high half of an f32, exact.
//! A span the format leaves undefined (an E4M3 NaN, a UE4M3 byte that is no
//! scale, a scaled value outside f32's range, a BF16 NaN or infinity) is
//! refused by name on the host before anything is enqueued; IQ4_NL, Q8_0,
//! Q5_0 and Q5_1 define every block.
//!
//! [`RowRead`] is the NVMe tier's reader: engram's prefetcher over the table,
//! whose helper advises and copies a call's rows off the calling thread, in
//! parts over the worker pool's threads ([`HelperOptions::spread`]). It holds
//! a prompt call's later reads ahead, each keyed by its first position, its
//! positions and its row ids, so a fill takes only the read that is its own
//! and drains a stale one before it reads.

use crate::GpuError;
use crate::launch_u32;
use crate::q8f32::{ByteBlocks, Mxfp8Bytes};
use crate::tensor::{PinnedStage, Window, WindowMut};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::float::{fma_rn_f32, mul_rn_f32};
use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread};
use cuda_host::cuda_module;
use engram::RowTables;
use engram::prefetch::{FillMode, HelperOptions, Prefetcher};
use engram::rows::{PageAdvice, RunTable, SplitTable};
use gguf::quant::{E4m3Rows, Nvfp4Rows, QuantError, dequant_row};
use gguf::{GgmlType, Split};
use model::part::StoredRows;
use std::collections::VecDeque;
use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;

const WHAT: &str = "row table";

/// Threads a block of the decode launches.
const BLOCK: u32 = 256;

/// How a table's rows encode their values.
pub enum RowFormat {
    /// GGML's IQ4_NL blocks.
    Iq4Nl,
    /// GGML's Q8_0 blocks ([`GgmlType::Q8_0`]): an f16 scale, then 32 i8 codes.
    Q8_0,
    /// GGML's Q5_0 blocks ([`GgmlType::Q5_0`]): an f16 scale, the codes'
    /// fifth bits as a u32, then 16 code bytes (Qwen4-35B-A3B's PLE table).
    Q5_0,
    /// GGML's Q5_1 blocks ([`GgmlType::Q5_1`]): an f16 scale, an f16 offset,
    /// the codes' fifth bits as a u32, then 16 code bytes.
    Q5_1,
    /// GGML's BF16 values ([`GgmlType::BF16`]), a u16 a value.
    Bf16,
    /// E4M3 bytes: bloomery's F8 rows ([`GgmlType::F8E4M3_ROWS`]) at the table's scale, or a table
    /// of a type that has none ([`GgmlType::F8E4M3`]) at 1.
    F8(Box<E4m3Rows>),
    /// bloomery's NVFP4 rows ([`GgmlType::NVFP4_ROWS`]) at the table's scale.
    Nvfp4(Box<Nvfp4Rows>),
}

/// How a read's bytes lie: whole rows one after another, or the two planes
/// of NVFP4 rows a split table stores (every code byte, then every scale
/// byte).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Laid {
    Rows,
    Planes,
}

impl RowFormat {
    /// The format of a table of type `ty`, `scale` its tensor scale where
    /// the type has one; `None` for a type no row decode takes.
    pub fn of(
        ty: GgmlType,
        scale: impl FnOnce() -> Result<f32, GpuError>,
    ) -> Result<Option<RowFormat>, GpuError> {
        Ok(match ty {
            GgmlType::IQ4_NL => Some(RowFormat::Iq4Nl),
            GgmlType::Q8_0 => Some(RowFormat::Q8_0),
            GgmlType::Q5_0 => Some(RowFormat::Q5_0),
            GgmlType::Q5_1 => Some(RowFormat::Q5_1),
            GgmlType::BF16 => Some(RowFormat::Bf16),
            GgmlType::F8E4M3 => Some(RowFormat::F8(Box::new(E4m3Rows::new(1.0)))),
            GgmlType::F8E4M3_ROWS => Some(RowFormat::F8(Box::new(E4m3Rows::new(scale()?)))),
            GgmlType::NVFP4_ROWS => Some(RowFormat::Nvfp4(Box::new(Nvfp4Rows::new(scale()?)))),
            _ => None,
        })
    }

    /// One unit of the format: its bytes and its values.
    fn unit(&self) -> (usize, usize) {
        let row = match self {
            RowFormat::Iq4Nl => GgmlType::IQ4_NL,
            RowFormat::Q8_0 => GgmlType::Q8_0,
            RowFormat::Q5_0 => GgmlType::Q5_0,
            RowFormat::Q5_1 => GgmlType::Q5_1,
            RowFormat::Bf16 => GgmlType::BF16,
            RowFormat::F8(_) => GgmlType::F8E4M3_ROWS,
            RowFormat::Nvfp4(_) => GgmlType::NVFP4_ROWS,
        }
        .row()
        .expect("every row format has a registered GGML type");
        (
            usize::try_from(row.bytes).expect("registered block byte counts fit usize"),
            usize::try_from(row.blck).expect("registered block value counts fit usize"),
        )
    }

    /// The values `bytes` bytes laid as `laid` hold: whole units, and planes
    /// of NVFP4 rows alone; anything else refused by name.
    fn values(&self, laid: Laid, bytes: usize) -> Result<usize, GpuError> {
        let (unit, values) = self.unit();
        if laid == Laid::Planes && !matches!(self, RowFormat::Nvfp4(_)) {
            return Err(GpuError::shape(
                WHAT,
                "two planes of rows other than NVFP4 rows",
            ));
        }
        if !bytes.is_multiple_of(unit) {
            return Err(GpuError::shape(
                WHAT,
                format!("{bytes} B of rows of {unit}-byte units"),
            ));
        }
        Ok(bytes / unit * values)
    }

    /// `raw`, rows laid as `laid`, decoded into `e`, one value each.
    pub fn decode(&self, raw: &[u8], laid: Laid, e: &mut [f32]) -> Result<(), GpuError> {
        let values = self.values(laid, raw.len())?;
        let held = e.len();
        let e = e
            .get_mut(..values)
            .ok_or_else(|| GpuError::shape(WHAT, format!("{values} values into {held} decoded")))?;
        // A BF16 NaN or infinity is refused before any value is written.
        if matches!(self, RowFormat::Bf16) {
            check_bf16(raw)?;
        }
        match (self, laid) {
            (RowFormat::Iq4Nl, _) => dequant_row(GgmlType::IQ4_NL, raw, e),
            (RowFormat::Q8_0, _) => dequant_row(GgmlType::Q8_0, raw, e),
            (RowFormat::Q5_0, _) => dequant_row(GgmlType::Q5_0, raw, e),
            (RowFormat::Q5_1, _) => dequant_row(GgmlType::Q5_1, raw, e),
            (RowFormat::Bf16, _) => dequant_row(GgmlType::BF16, raw, e),
            (RowFormat::F8(f8), _) => f8.decode(raw, e),
            (RowFormat::Nvfp4(fp4), Laid::Rows) => fp4.decode(raw, e),
            (RowFormat::Nvfp4(fp4), Laid::Planes) => {
                let (codes, scales) = raw.split_at(values / 2);
                fp4.decode_planes(codes, scales, e)
            }
        }
        .map_err(|err| GpuError::from(model::ModelError::from(err)))
    }

    /// [`RowFormat::decode`]'s refusals of `raw` alone, by the same names.
    fn check(&self, raw: &[u8], laid: Laid) -> Result<(), GpuError> {
        let values = self.values(laid, raw.len())?;
        let named = |err: QuantError| GpuError::shape(WHAT, err.to_string());
        match (self, laid) {
            (RowFormat::Iq4Nl, _)
            | (RowFormat::Q8_0, _)
            | (RowFormat::Q5_0, _)
            | (RowFormat::Q5_1, _) => Ok(()),
            (RowFormat::Bf16, _) => check_bf16(raw),
            (RowFormat::F8(f8), _) => f8.check(raw).map_err(named),
            (RowFormat::Nvfp4(fp4), Laid::Rows) => fp4.check(raw, values).map_err(named),
            (RowFormat::Nvfp4(fp4), Laid::Planes) => {
                let (codes, scales) = raw.split_at(values / 2);
                fp4.check_planes(codes, scales, values).map_err(named)
            }
        }
    }
}

/// `raw`'s BF16 values ([`RowFormat::Bf16`], whole values by
/// [`RowFormat::values`]) all finite: the first with an exponent of all ones,
/// a NaN or an infinity, is refused by its index and bits, as
/// [`E4m3Rows::check`] refuses E4M3's NaN; a decode of the span writes no
/// value before it.
fn check_bf16(raw: &[u8]) -> Result<(), GpuError> {
    for (at, c) in raw.as_chunks::<2>().0.iter().enumerate() {
        let bits = u16::from_le_bytes(*c);
        if bits & 0x7F80 == 0x7F80 {
            return Err(GpuError::shape(
                WHAT,
                format!("bf16 value {at} is bits {bits:#06x}, a NaN or an infinity"),
            ));
        }
    }
    Ok(())
}

/// The value of FP4 code byte `q`'s low nibble then its high under half scale
/// `half`: `(half·v)·scale`, `v` the doubled E2M1 value through the shared
/// nibble decode ([`crate::cores::table16_word`] over
/// [`crate::mxfp4::E2M1`]).
#[inline(always)]
fn fp4_pair(q: u8, half: f32, scale: f32) -> [f32; 2] {
    let (lo, hi) = crate::cores::table16_word(u32::from(q), crate::mxfp4::E2M1);
    let v = |c: u32| mul_rn_f32(mul_rn_f32(half, f32::from(c as u8 as i8)), scale);
    [v(lo), v(hi)]
}

#[cuda_module]
mod row_kernels {
    use super::*;

    /// Group `g` of NVFP4 rows held as two planes in `planes` (the
    /// `groups·8` code bytes, then the `groups` scale bytes) decoded into
    /// `e[at + 16g ..]` as `gguf::quant::Nvfp4Rows` decodes it: value `2i`
    /// the low nibble of code byte `i` and `2i + 1` its high, each
    /// `(h·v)·scale`, `h` half the UE4M3 scale byte and `v` the doubled E2M1
    /// code, `h·v` exact and its product with the tensor scale the one
    /// rounding. The host refused the planes' undefined scales and values
    /// first ([`RowKernels::enqueue`]).
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (planes.len() >= 9 * groups, e.len() >= at + 16 * groups)
    )]
    pub fn rows_nvfp4_planes(
        planes: &[u8],
        groups: u32,
        scale: f32,
        at: u32,
        mut e: DisjointSlice<f32>,
    ) {
        let g = thread::index_1d().get();
        if g >= groups as usize {
            return;
        }
        let base = at as usize + 16 * g;
        // SAFETY: g < groups, so the scale byte 8·groups + g < 9·groups lies
        // in planes by the launch contract.
        let byte = unsafe { *planes.get_unchecked(8 * groups as usize + g) };
        let half = crate::mxfp4::ue4m3_half(u32::from(byte));
        for i in 0..8 {
            ::cuda_device::thread::__unroll_config::<0>();
            // SAFETY: code byte 8g + i < 8·groups lies in planes by the launch
            // contract.
            let q = unsafe { *planes.get_unchecked(8 * g + i) };
            let [lo, hi] = fp4_pair(q, half, scale);
            // SAFETY: value at + 16g + 2i < at + 16·groups lies in e by the
            // launch contract; thread g alone writes its group's 16 values.
            unsafe { *e.get_unchecked_mut(base + 2 * i) = lo };
            // SAFETY: value at + 16g + 2i + 1 < at + 16·groups, likewise.
            unsafe { *e.get_unchecked_mut(base + 2 * i + 1) = hi };
        }
    }

    /// Group `g` of NVFP4 rows as the file holds them (9 bytes a group: the
    /// UE4M3 scale byte, then 8 code bytes) decoded into `e[at + 16g ..]`
    /// as [`rows_nvfp4_planes`] decodes its planes.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (raw.len() >= 9 * groups, e.len() >= at + 16 * groups)
    )]
    pub fn rows_nvfp4(raw: &[u8], groups: u32, scale: f32, at: u32, mut e: DisjointSlice<f32>) {
        let g = thread::index_1d().get();
        if g >= groups as usize {
            return;
        }
        let base = at as usize + 16 * g;
        // SAFETY: g < groups, so byte 9g < 9·groups lies in raw by the launch
        // contract.
        let half = crate::mxfp4::ue4m3_half(u32::from(unsafe { *raw.get_unchecked(9 * g) }));
        for i in 0..8 {
            ::cuda_device::thread::__unroll_config::<0>();
            // SAFETY: byte 9g + 1 + i < 9·groups lies in raw by the launch
            // contract.
            let q = unsafe { *raw.get_unchecked(9 * g + 1 + i) };
            let [lo, hi] = fp4_pair(q, half, scale);
            // SAFETY: value at + 16g + 2i < at + 16·groups lies in e by the
            // launch contract; thread g alone writes its group's 16 values.
            unsafe { *e.get_unchecked_mut(base + 2 * i) = lo };
            // SAFETY: value at + 16g + 2i + 1 < at + 16·groups, likewise.
            unsafe { *e.get_unchecked_mut(base + 2 * i + 1) = hi };
        }
    }

    /// Block `b` of IQ4_NL rows (18 bytes: the f16 scale `d`, then 16 code
    /// bytes) decoded into `e[at + 32b ..]` as `gguf::quant::dequant_row`
    /// decodes it: value `j` the low nibble of code byte `j` and `16 + j` its
    /// high, each `d·kvalues_iq4nl[code]` rounded once.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (raw.len() >= 18 * blocks, e.len() >= at + 32 * blocks)
    )]
    pub fn rows_iq4nl(raw: &[u8], blocks: u32, at: u32, mut e: DisjointSlice<f32>) {
        let b = thread::index_1d().get();
        if b >= blocks as usize {
            return;
        }
        let (src, base) = (18 * b, at as usize + 32 * b);
        // SAFETY: bytes 18b .. 18b + 18 lie in raw (18·blocks bytes) by the
        // launch contract.
        let byte = |i: usize| u32::from(unsafe { *raw.get_unchecked(src + i) });
        let d = crate::cores::half_to_f32((byte(0) | (byte(1) << 8)) as u16);
        for w in 0..4 {
            ::cuda_device::thread::__unroll_config::<0>();
            let at = 2 + 4 * w;
            let word = byte(at) | (byte(at + 1) << 8) | (byte(at + 2) << 16) | (byte(at + 3) << 24);
            let (lo, hi) = crate::iq::iq4_word(word);
            for k in 0..4 {
                ::cuda_device::thread::__unroll_config::<0>();
                let v = |c: u32| mul_rn_f32(d, f32::from((c >> (8 * k)) as u8 as i8));
                // SAFETY: value at + 32b + 4w + k lies below at + 32·blocks
                // in e by the launch contract; thread b alone writes its
                // block's 32 values.
                unsafe { *e.get_unchecked_mut(base + 4 * w + k) = v(lo) };
                // SAFETY: value at + 32b + 16 + 4w + k, likewise.
                unsafe { *e.get_unchecked_mut(base + 16 + 4 * w + k) = v(hi) };
            }
        }
    }

    /// Block `b` of Q8_0 rows (34 bytes: the f16 scale `d`, then 32 i8
    /// codes) decoded into `e[at + 32b ..]` as `gguf::quant::dequant_row`
    /// decodes it: value `i` the code `q` as f32 times `d` widened to f32,
    /// the product rounded once.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (raw.len() >= 34 * blocks, e.len() >= at + 32 * blocks)
    )]
    pub fn rows_q8_0(raw: &[u8], blocks: u32, at: u32, mut e: DisjointSlice<f32>) {
        let b = thread::index_1d().get();
        if b >= blocks as usize {
            return;
        }
        let (src, base) = (34 * b, at as usize + 32 * b);
        // SAFETY: bytes 34b .. 34b + 34 lie in raw (34·blocks bytes) by the
        // launch contract.
        let byte = |i: usize| u32::from(unsafe { *raw.get_unchecked(src + i) });
        let d = crate::cores::half_to_f32((byte(0) | (byte(1) << 8)) as u16);
        for i in 0..32 {
            ::cuda_device::thread::__unroll_config::<0>();
            // SAFETY: code byte 34b + 2 + i < 34·blocks lies in raw by the
            // launch contract.
            let q = unsafe { *raw.get_unchecked(src + 2 + i) };
            // SAFETY: value at + 32b + i lies below at + 32·blocks in e by
            // the launch contract; thread b alone writes its block's 32
            // values.
            unsafe { *e.get_unchecked_mut(base + i) = mul_rn_f32(f32::from(q as i8), d) };
        }
    }

    /// Block `b` of Q5_0 rows (22 bytes: the f16 scale `d`, the u32 `qh` of
    /// the codes' fifth bits, then 16 code bytes) decoded into
    /// `e[at + 32b ..]` as `gguf::quant::dequant_row` decodes it: value `j`
    /// the low nibble of code byte `j` with bit `j` of `qh` as its fifth bit,
    /// value `16 + j` the high nibble with bit `16 + j`, each `(code − 16)`
    /// times `d`, one rounding.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (raw.len() >= 22 * blocks, e.len() >= at + 32 * blocks)
    )]
    pub fn rows_q5_0(raw: &[u8], blocks: u32, at: u32, mut e: DisjointSlice<f32>) {
        let b = thread::index_1d().get();
        if b >= blocks as usize {
            return;
        }
        let (src, base) = (22 * b, at as usize + 32 * b);
        // SAFETY: bytes 22b .. 22b + 6 lie in raw (22·blocks bytes) by the
        // launch contract.
        let byte = |i: usize| u32::from(unsafe { *raw.get_unchecked(src + i) });
        let d = crate::cores::half_to_f32((byte(0) | (byte(1) << 8)) as u16);
        let qh = byte(2) | (byte(3) << 8) | (byte(4) << 16) | (byte(5) << 24);
        for j in 0..16 {
            ::cuda_device::thread::__unroll_config::<0>();
            // SAFETY: code byte 22b + 6 + j < 22·blocks lies in raw by the
            // launch contract.
            let q = unsafe { *raw.get_unchecked(src + 6 + j) };
            let lo = (u32::from(q & 0x0f) | (((qh >> j) << 4) & 0x10)) as i32 - 16;
            let hi = (u32::from(q >> 4) | ((qh >> (j + 12)) & 0x10)) as i32 - 16;
            // SAFETY: value at + 32b + j lies below at + 32·blocks in e by
            // the launch contract; thread b alone writes its block's 32
            // values.
            unsafe { *e.get_unchecked_mut(base + j) = mul_rn_f32(lo as f32, d) };
            // SAFETY: value at + 32b + 16 + j, likewise.
            unsafe { *e.get_unchecked_mut(base + 16 + j) = mul_rn_f32(hi as f32, d) };
        }
    }

    /// Block `b` of Q5_1 rows (24 bytes: the f16 scale `d`, the f16 offset
    /// `m`, the u32 `qh` of the codes' fifth bits, then 16 code bytes)
    /// decoded into `e[at + 32b ..]` as `gguf::quant::dequant_row` decodes
    /// it: value `j` the low nibble of code byte `j` with bit `j` of `qh` as
    /// its fifth bit, value `16 + j` the high nibble with bit `16 + j`, each
    /// `fma(code, d, m)`: code times scale plus offset, one rounding, as the
    /// host's `mul_add` (the product is exact, so the sum alone rounds).
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (raw.len() >= 24 * blocks, e.len() >= at + 32 * blocks)
    )]
    pub fn rows_q5_1(raw: &[u8], blocks: u32, at: u32, mut e: DisjointSlice<f32>) {
        let b = thread::index_1d().get();
        if b >= blocks as usize {
            return;
        }
        let (src, base) = (24 * b, at as usize + 32 * b);
        // SAFETY: bytes 24b .. 24b + 8 lie in raw (24·blocks bytes) by the
        // launch contract.
        let byte = |i: usize| u32::from(unsafe { *raw.get_unchecked(src + i) });
        let d = crate::cores::half_to_f32((byte(0) | (byte(1) << 8)) as u16);
        let m = crate::cores::half_to_f32((byte(2) | (byte(3) << 8)) as u16);
        let qh = byte(4) | (byte(5) << 8) | (byte(6) << 16) | (byte(7) << 24);
        for j in 0..16 {
            ::cuda_device::thread::__unroll_config::<0>();
            // SAFETY: code byte 24b + 8 + j < 24·blocks lies in raw by the
            // launch contract.
            let q = unsafe { *raw.get_unchecked(src + 8 + j) };
            let lo = u32::from(q & 0x0f) | (((qh >> j) << 4) & 0x10);
            let hi = u32::from(q >> 4) | ((qh >> (j + 12)) & 0x10);
            // SAFETY: value at + 32b + j lies below at + 32·blocks in e by
            // the launch contract; thread b alone writes its block's 32
            // values.
            unsafe { *e.get_unchecked_mut(base + j) = fma_rn_f32(lo as f32, d, m) };
            // SAFETY: value at + 32b + 16 + j, likewise.
            unsafe { *e.get_unchecked_mut(base + 16 + j) = fma_rn_f32(hi as f32, d, m) };
        }
    }

    /// Value `i` of F8 rows (one E4M3FN byte a value) decoded into `e[at + i]`
    /// as `gguf::quant::E4m3Rows` decodes it: the byte's value (MXFP8's byte
    /// rule, [`Mxfp8Bytes::value`], exact) times the tensor scale, rounded
    /// once. The host refused the NaN bytes and the
    /// values outside f32's range first ([`RowKernels::enqueue`]).
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (raw.len() >= n, e.len() >= at + n)
    )]
    pub fn rows_f8(raw: &[u8], n: u32, scale: f32, at: u32, mut e: DisjointSlice<f32>) {
        let i = thread::index_1d().get();
        if i >= n as usize {
            return;
        }
        // SAFETY: i < n lies in raw by the launch contract.
        let b = u32::from(unsafe { *raw.get_unchecked(i) });
        let v = mul_rn_f32(Mxfp8Bytes::value(b), scale);
        // SAFETY: at + i < at + n lies in e by the launch contract; thread i
        // alone writes it.
        unsafe { *e.get_unchecked_mut(at as usize + i) = v };
    }

    /// Value `i` of BF16 rows (a u16 a value, little-endian) decoded into
    /// `e[at + i]` as `gguf::quant::dequant_row` decodes it: the 16 bits as
    /// the high half of an f32, exact. The host refused the NaNs and
    /// infinities first ([`RowKernels::enqueue`]).
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (raw.len() >= 2 * n, e.len() >= at + n)
    )]
    pub fn rows_bf16(raw: &[u8], n: u32, at: u32, mut e: DisjointSlice<f32>) {
        let i = thread::index_1d().get();
        if i >= n as usize {
            return;
        }
        // SAFETY: bytes 2i and 2i + 1 lie in raw (2·n bytes) by the launch
        // contract.
        let byte = |k: usize| u32::from(unsafe { *raw.get_unchecked(k) });
        let bits = (byte(2 * i) | (byte(2 * i + 1) << 8)) as u16;
        // SAFETY: at + i < at + n lies in e by the launch contract; thread i
        // alone writes it.
        unsafe { *e.get_unchecked_mut(at as usize + i) = f32::from_bits(u32::from(bits) << 16) };
    }
}

/// The loaded row decode module. Owns no stream: each enqueue takes the
/// caller's, so its copies and launches order with the rest of its walk.
pub struct RowKernels {
    module: row_kernels::LoadedModule,
}

impl RowKernels {
    /// Load this file's device bundle into `ctx`. Load-time only.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<RowKernels, GpuError> {
        // SAFETY: this crate owns the embedded device bundle produced for the
        // module above; the launchers check its launch contracts.
        let module = unsafe { crate::shared_module!(row_kernels, ctx)? };
        Ok(RowKernels { module })
    }

    /// `raw`, a read's rows of `format` laid as `laid`, decoded into the
    /// values of `e` from value `at` on, through `staging`, which receives
    /// the bytes as read: one copy and one launch (a thread a unit: an
    /// NVFP4 group, an IQ4_NL, Q8_0, Q5_0 or Q5_1 block, an F8 or BF16 value) for
    /// the read, or, for rows past `staging`, one of each for every part of
    /// whole units it holds, in order on `stream`. Planes are one copy:
    /// planes past `staging` are refused. The rows' refusals
    /// ([`RowFormat::decode`]'s) are made before anything is enqueued. The
    /// copies are from pageable memory: `raw` is free once this returns.
    pub fn enqueue(
        &self,
        stream: &CudaStream,
        (format, laid, raw): (&RowFormat, Laid, &[u8]),
        staging: &mut DeviceBuffer<u8>,
        e: &mut DeviceBuffer<f32>,
        at: usize,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "rows enqueue";
        let values = format.values(laid, raw.len())?;
        if at.checked_add(values).is_none_or(|end| end > e.len()) {
            return Err(GpuError::shape(
                WHAT,
                format!("{values} values from {at} into {} decoded", e.len()),
            ));
        }
        format.check(raw, laid)?;
        if raw.is_empty() {
            return Ok(());
        }
        let (unit, per) = format.unit();
        let step = match laid {
            Laid::Planes if raw.len() > staging.len() => {
                return Err(GpuError::shape(
                    WHAT,
                    format!("{} B of planes into {} B staged", raw.len(), staging.len()),
                ));
            }
            Laid::Planes => raw.len(),
            Laid::Rows => staging.len() / unit * unit,
        };
        if step == 0 {
            return Err(GpuError::shape(
                WHAT,
                format!("{unit}-byte units into {} B staged", staging.len()),
            ));
        }
        for (k, part) in raw.chunks(step).enumerate() {
            let from = launch_u32(WHAT, "at", at + k * step / unit * per)?;
            WindowMut::<u8>::of_mut(staging, 0, part.len())?.copy_from_host(stream, part)?;
            self.launch(stream, (format, laid, part.len() / unit), staging, from, e)?;
        }
        Ok(())
    }

    /// The decode of `units` whole units of `format` laid as `laid` at the front of `raw`, on the
    /// card, into `e` from value `from` on: one launch behind what `stream` holds. The caller made
    /// the refusals ([`RowFormat::check`], the values inside `e`).
    fn launch(
        &self,
        stream: &CudaStream,
        (format, laid, units): (&RowFormat, Laid, usize),
        raw: &DeviceBuffer<u8>,
        from: u32,
        e: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "rows enqueue";
        let grid = launch_u32(WHAT, "grid", units.div_ceil(BLOCK as usize))?;
        let n = launch_u32(WHAT, "units", units)?;
        let cfg = LaunchConfig1D::new(grid, BLOCK, 0);
        match (format, laid) {
            (RowFormat::Nvfp4(fp4), Laid::Planes) => {
                let prep = self.module.prepare_rows_nvfp4_planes(cfg)?;
                self.module
                    .rows_nvfp4_planes(stream, &prep, raw, n, fp4.scale(), from, e)?;
            }
            (RowFormat::Nvfp4(fp4), Laid::Rows) => {
                let prep = self.module.prepare_rows_nvfp4(cfg)?;
                self.module
                    .rows_nvfp4(stream, &prep, raw, n, fp4.scale(), from, e)?;
            }
            (RowFormat::Iq4Nl, _) => {
                let prep = self.module.prepare_rows_iq4nl(cfg)?;
                self.module.rows_iq4nl(stream, &prep, raw, n, from, e)?;
            }
            (RowFormat::Q8_0, _) => {
                let prep = self.module.prepare_rows_q8_0(cfg)?;
                self.module.rows_q8_0(stream, &prep, raw, n, from, e)?;
            }
            (RowFormat::Q5_0, _) => {
                let prep = self.module.prepare_rows_q5_0(cfg)?;
                self.module.rows_q5_0(stream, &prep, raw, n, from, e)?;
            }
            (RowFormat::Q5_1, _) => {
                let prep = self.module.prepare_rows_q5_1(cfg)?;
                self.module.rows_q5_1(stream, &prep, raw, n, from, e)?;
            }
            (RowFormat::Bf16, _) => {
                let prep = self.module.prepare_rows_bf16(cfg)?;
                self.module.rows_bf16(stream, &prep, raw, n, from, e)?;
            }
            (RowFormat::F8(f8), _) => {
                let prep = self.module.prepare_rows_f8(cfg)?;
                self.module
                    .rows_f8(stream, &prep, raw, n, f8.scale(), from, e)?;
            }
        }
        Ok(())
    }
}

/// Rows on their way to the card behind the work it already holds: page-locked bytes the caller
/// fills and a card buffer they land in, for a decode launched on the same stream. Nothing here
/// waits for the stream's work: [`RowStage::host_mut`] waits only until the card has taken the
/// bytes landed last, so a walk's rows are staged while the card runs the walk before it.
/// Load-time buffers, held for the load's life.
pub struct RowStage {
    host: PinnedStage<u8>,
    raw: DeviceBuffer<u8>,
}

impl RowStage {
    /// A stage of `bytes` bytes, on the host and on the card. Load-time only.
    pub fn new(stream: &CudaStream, bytes: usize) -> Result<RowStage, GpuError> {
        Ok(RowStage {
            host: PinnedStage::new(stream.context(), bytes)?,
            raw: DeviceBuffer::zeroed(stream, bytes)?,
        })
    }

    /// The bytes a stage holds on the card.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.raw.len()
    }

    /// The page-locked bytes a stage holds on the host.
    #[must_use]
    pub fn host_bytes(&self) -> usize {
        self.host.len()
    }

    /// The host bytes to fill, once the card has taken what was landed from them last.
    pub fn host_mut(&mut self) -> Result<&mut [u8], GpuError> {
        self.host.host_mut()
    }

    /// The bytes `at` of the stage, whole rows of `format`, decoded into `e` from value `to` on: one
    /// copy and one launch behind what `stream` holds. Refused by name before anything is enqueued:
    /// bytes past the stage, values past `e`, what [`RowFormat::decode`] refuses. The host bytes
    /// stay as they are until the next [`RowStage::host_mut`].
    pub fn land(
        &mut self,
        stream: &CudaStream,
        kernels: &RowKernels,
        (format, at): (&RowFormat, Range<usize>),
        e: &mut DeviceBuffer<f32>,
        to: usize,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "rows land";
        let bytes = at.len();
        let past = || {
            GpuError::shape(
                WHAT,
                format!("bytes {at:?} of a stage of {}", self.raw.len()),
            )
        };
        let raw = self.host.as_slice().get(at.clone()).ok_or_else(past)?;
        let values = format.values(Laid::Rows, bytes)?;
        if to.checked_add(values).is_none_or(|end| end > e.len()) {
            return Err(GpuError::shape(
                WHAT,
                format!("{values} values from {to} into {} decoded", e.len()),
            ));
        }
        format.check(raw, Laid::Rows)?;
        if bytes == 0 {
            return Ok(());
        }
        let from = launch_u32(WHAT, "at", to)?;
        self.host
            .upload_range(stream, at.start, &mut self.raw, at.start, bytes)?;
        let raw = Window::<u8>::of(&self.raw, at.start, bytes)?;
        let units = bytes / format.unit().0;
        kernels.launch(stream, (format, Laid::Rows, units), &raw, from, e)
    }
}

/// A row table's reads from the NVMe tier: engram's prefetcher over the
/// table, whose helper advises a read's rows and copies them, so the calling
/// thread takes neither the advice nor a fault; a large read in parts over
/// the worker pool's threads ([`HelperOptions::spread`]). A prompt call's
/// later reads wait in order ([`RowRead::read_ahead`]); each fill hands the
/// helper the next while its own rows are decoded and computed. A fill that
/// waits for its rows at once and finds none read ahead reads them with
/// [`Prefetcher::read_now`]: on the calling thread when the helper would
/// read them alone, so no thread wakes for them.
pub struct RowRead {
    rows: Prefetcher,
    laid: Laid,
    /// A prompt call's reads not yet filled, in order; while `flight` holds,
    /// the front's rows are on the helper.
    pub(crate) ahead: VecDeque<RowBatch>,
    /// The row ids of the batch last taken off `ahead`, the storage the next
    /// read ahead fills first: a decode step's read ahead allocates nothing.
    pub(crate) spare_ids: Vec<u32>,
    pub(crate) flight: bool,
    /// The started fill's rows already copied ([`RowRead::read_now`]).
    read: bool,
}

/// One read of a prompt call as [`RowRead::read_ahead`] holds it: its first
/// position, its positions and its row ids.
pub(crate) struct RowBatch {
    pos: u32,
    n: usize,
    pub(crate) ids: Vec<u32>,
}

impl RowRead {
    /// The reader of `file`'s table `name` (`rows` rows), or of its rows
    /// where `stored` holds them (a checkpoint folder's value plane and
    /// optional block-scale plane, [`RunTable`]), for reads of up to
    /// `max_rows` rows, `step_rows` a one-position read; its helper floats,
    /// so a prompt's large read spreads over the pool's cpus (a new row costs
    /// its thread a page fault; on one pinned cpu 65,536 of them took 200 ms).
    /// The calling thread's waits for rows go to [`crate::waits::ple`].
    pub fn open(
        file: &Arc<Split>,
        stored: Option<&StoredRows>,
        name: &str,
        (max_rows, step_rows, rows): (usize, usize, usize),
    ) -> Result<RowRead, GpuError> {
        let table: Arc<dyn RowTables> = match stored {
            None => Arc::new(
                SplitTable::open(Arc::clone(file), name).map_err(|e| GpuError::plan(WHAT, e))?,
            ),
            Some(s) => {
                let open = |p: &model::part::StoredPlane| {
                    let table = RunTable::open(name, p.row_bytes, &p.runs, PageAdvice::Random)
                        .map_err(|e| GpuError::plan(WHAT, e))?;
                    if table.rows() != rows as u64 {
                        return Err(GpuError::shape(
                            WHAT,
                            format!(
                                "{name}: source plane has {} rows, the table {rows}",
                                table.rows()
                            ),
                        ));
                    }
                    Ok(table)
                };
                let values = open(&s.values)?;
                match &s.block_scales {
                    None => Arc::new(values),
                    Some(scales) => Arc::new(vec![values, open(scales)?]),
                }
            }
        };
        RowRead::over(table, (max_rows, step_rows))
    }

    /// [`RowRead::open`] of `file`'s own table under the advice of the drive its shard lies on
    /// ([`PageAdvice::for_rows_on`]), and that choice as a load line's words.
    pub fn open_by_drive(
        file: &Arc<Split>,
        name: &str,
        (max_rows, step_rows): (usize, usize),
    ) -> Result<(RowRead, String), GpuError> {
        let drive = file
            .find(name)
            .and_then(|(shard, _)| file.shard_path(shard))
            .map_or(os::Drive::Unknown, os::Drive::of);
        let advice = PageAdvice::for_rows_on(drive);
        let table = SplitTable::open_with(Arc::clone(file), name, advice)
            .map_err(|e| GpuError::plan(WHAT, e))?;
        let read = RowRead::over(Arc::new(table), (max_rows, step_rows))?;
        let words = format!("drive={} advice={}", drive.name(), advice.name());
        Ok((read, words))
    }

    /// The reader over `table`: its helper, and no read in flight.
    fn over(
        table: Arc<dyn RowTables>,
        (max_rows, step_rows): (usize, usize),
    ) -> Result<RowRead, GpuError> {
        let laid = match table.count() {
            1 => Laid::Rows,
            _ => Laid::Planes,
        };
        let planes = table.count();
        let reader = Prefetcher::over(
            table,
            &[max_rows; 2][..planes],
            HelperOptions::spread(FillMode::Touch, None, false),
        )
        .map_err(|e| GpuError::plan(WHAT, e))?;
        Ok(RowRead {
            rows: reader,
            laid,
            ahead: VecDeque::with_capacity(1),
            spare_ids: Vec::with_capacity(step_rows),
            flight: false,
            read: false,
        })
    }

    /// How the reader's copies lay the rows.
    #[must_use]
    pub(crate) fn laid(&self) -> Laid {
        self.laid
    }

    /// The planes a read asks for: one id list a plane.
    fn planes(&self) -> usize {
        match self.laid {
            Laid::Rows => 1,
            Laid::Planes => 2,
        }
    }

    /// The helper's read taken back, the calling thread's wait timed.
    fn wait(&mut self) -> Result<(), GpuError> {
        let t = Instant::now();
        let r = self.rows.wait();
        crate::waits::ple(t.elapsed());
        r.map_err(|e| GpuError::plan(WHAT, e))
    }

    /// The batch on the helper taken back unread: a call that stopped
    /// before its fills took it, or a new prompt call.
    fn drain(&mut self) -> Result<(), GpuError> {
        if std::mem::take(&mut self.flight) {
            self.wait()?;
        }
        Ok(())
    }

    /// The front batch off `ahead`, its row-id storage kept for the next
    /// read ahead.
    fn recycle_front(&mut self) {
        if let Some(batch) = self.ahead.pop_front() {
            self.spare_ids = batch.ids;
        }
    }

    /// Every read held ahead dropped, the one on the helper waited out: a new prompt call's reads
    /// start from none, whatever stopped the call before it. The rows of a dropped read are taken by
    /// nobody, so a read of them that failed is not this call's to refuse: a call that names those
    /// rows reads them itself and is refused then.
    pub fn restart(&mut self) {
        let _dropped = self.drain();
        self.recycle_front();
        self.ahead.clear();
    }

    /// The reads held ahead, one on the helper among them: none between two prompt calls, and none
    /// after a [`RowRead::restart`].
    #[must_use]
    pub fn held(&self) -> usize {
        self.ahead.len().max(usize::from(self.flight))
    }

    /// A read held ahead, `n` positions at `pos`, its row ids written by
    /// `name` into storage of `len` ids (the spare kept from the last read
    /// when there is one). A read `name` refuses drops every read held ahead:
    /// its fill names it again and refuses it by name.
    pub fn read_ahead(
        &mut self,
        (pos, n, len): (u32, usize, usize),
        name: impl FnOnce(&mut [u32]) -> bool,
    ) -> bool {
        let mut ids = std::mem::take(&mut self.spare_ids);
        ids.resize(len, 0);
        if !name(&mut ids) {
            self.ahead.clear();
            return false;
        }
        self.ahead.push_back(RowBatch { pos, n, ids });
        true
    }

    /// The front read held ahead on the helper, when there is one.
    pub fn start_front(&mut self) -> Result<(), GpuError> {
        if let Some(next) = self.ahead.front() {
            self.rows
                .submit(std::iter::repeat_n(next.ids.as_slice(), self.planes()))
                .map_err(|e| GpuError::plan(WHAT, e))?;
            self.flight = true;
        }
        Ok(())
    }

    /// The fill of `n` positions at `pos` naming `ids` taken in: the read
    /// held ahead when it is this fill's, else every read held ahead
    /// dropped. Whether the fill's rows are then on the helper.
    fn take_in(&mut self, pos: u32, n: usize, ids: &[u32]) -> bool {
        self.read = false;
        let own = self
            .ahead
            .front()
            .is_some_and(|b| b.pos == pos && b.n == n && b.ids == ids);
        if own {
            self.recycle_front();
        } else {
            self.restart();
        }
        self.flight
    }

    /// `ids`, the rows of the fill of `n` positions at `pos`, on the helper:
    /// the read held ahead when it is this fill's, else submitted now.
    /// [`RowRead::finish`] takes them.
    pub fn start(&mut self, pos: u32, n: usize, ids: &[u32]) -> Result<(), GpuError> {
        if !self.take_in(pos, n, ids) {
            self.rows
                .submit(std::iter::repeat_n(ids, self.planes()))
                .map_err(|e| GpuError::plan(WHAT, e))?;
            self.flight = true;
        }
        Ok(())
    }

    /// [`RowRead::start`] for a fill that waits for its rows at once: the
    /// read held ahead when it is this fill's, else the rows read now
    /// ([`Prefetcher::read_now`]). [`RowRead::finish`] takes them.
    pub fn read_now(&mut self, pos: u32, n: usize, ids: &[u32]) -> Result<(), GpuError> {
        if !self.take_in(pos, n, ids) {
            let planes = self.planes();
            let t = Instant::now();
            let r = self.rows.read_now(std::iter::repeat_n(ids, planes));
            crate::waits::ple(t.elapsed());
            r.map_err(|e| GpuError::plan(WHAT, e))?;
            self.read = true;
        }
        Ok(())
    }

    /// The started fill's rows ([`RowRead::start`], [`RowRead::read_now`])
    /// copied, returned as read; then the next read held ahead goes to the
    /// helper, to run while this one is decoded and computed. The bytes stay
    /// until the next read is taken.
    pub fn finish(&mut self) -> Result<&[u8], GpuError> {
        let (helper, read) = (
            std::mem::take(&mut self.flight),
            std::mem::take(&mut self.read),
        );
        if helper {
            self.wait()?;
        } else if !read {
            return Err(GpuError::state(
                WHAT,
                "a row read finished before it started",
            ));
        }
        self.start_front()?;
        Ok(self.rows.filled())
    }
}

#[cfg(test)]
mod tests {
    use super::RowRead;
    use engram::{EngramError, RowTable};
    use std::sync::Arc;

    /// A table of [`Table::ROWS`] rows of 4 bytes, each its id's; a row past them fails its read as
    /// a drive's error does.
    struct Table;

    impl Table {
        const ROWS: u32 = 64;

        fn bytes(ids: &[u32]) -> Vec<u8> {
            ids.iter()
                .flat_map(|id| (id * 0x0101_0101).to_le_bytes())
                .collect()
        }
    }

    impl RowTable for Table {
        fn row_bytes(&self) -> u64 {
            4
        }
        fn prefetch(&self, _: &[u32]) -> Result<(), EngramError> {
            Ok(())
        }
        fn populate(&self, _: &[u32]) -> Result<(), EngramError> {
            Ok(())
        }
        fn resident_rows(&self, _: &[u32]) -> Result<u64, EngramError> {
            Ok(0)
        }
        fn copy_rows(&self, ids: &[u32], out: &mut [u8]) -> Result<(), EngramError> {
            if ids.iter().any(|&id| id >= Table::ROWS) {
                return Err(EngramError::Prefetch("the drive gave no such row"));
            }
            out.copy_from_slice(&Table::bytes(ids));
            Ok(())
        }
    }

    fn reader() -> RowRead {
        RowRead::over(Arc::new(vec![Table]), (8, 2)).expect("a reader of 8 rows")
    }

    /// Hold the reads `calls` (each at its position, one position a row) and start the first.
    fn hold(r: &mut RowRead, calls: &[(u32, &[u32])]) {
        for &(pos, ids) in calls {
            assert!(r.read_ahead((pos, ids.len(), ids.len()), |out| {
                out.copy_from_slice(ids);
                true
            }));
        }
        r.start_front().expect("the front read starts");
    }

    fn take(r: &mut RowRead, pos: u32, ids: &[u32]) -> Result<Vec<u8>, String> {
        r.read_now(pos, ids.len(), ids).map_err(|e| e.to_string())?;
        r.finish().map(<[u8]>::to_vec).map_err(|e| e.to_string())
    }

    /// A prompt call takes the reads held ahead for it in order, each read's bytes its own ids'.
    #[test]
    fn a_calls_reads_come_in_order() {
        let mut r = reader();
        hold(&mut r, &[(0, &[3, 1]), (0, &[9, 9]), (2, &[63])]);
        assert_eq!(take(&mut r, 0, &[3, 1]).unwrap(), Table::bytes(&[3, 1]));
        assert_eq!(take(&mut r, 0, &[9, 9]).unwrap(), Table::bytes(&[9, 9]));
        assert_eq!(take(&mut r, 2, &[63]).unwrap(), Table::bytes(&[63]));
        assert!(r.ahead.is_empty() && !r.flight);
    }

    /// A call stopped with reads held ahead leaves none of them to the next one, at the same
    /// position and of the same length or not, dropped first or not.
    #[test]
    fn a_stopped_calls_rows_are_not_the_next_calls() {
        for restarted in [false, true] {
            let mut r = reader();
            hold(&mut r, &[(0, &[3, 1]), (0, &[5, 6])]);
            if restarted {
                assert_eq!(r.held(), 2);
                r.restart();
                assert_eq!(r.held(), 0);
            }
            assert_eq!(take(&mut r, 0, &[7, 2]).unwrap(), Table::bytes(&[7, 2]));
            assert!(r.ahead.is_empty() && !r.flight, "restarted {restarted}");
            assert_eq!(take(&mut r, 0, &[5, 6]).unwrap(), Table::bytes(&[5, 6]));
        }
    }

    /// A stopped call's read that failed on the helper is dropped with its call: the next call's rows
    /// come, and a call that names the failing row is itself refused. FAIL-first: a restart that hands
    /// the dropped read's error on refuses the next call for a row it never named.
    #[test]
    fn a_stopped_calls_failed_read_is_not_the_next_calls_error() {
        let mut r = reader();
        hold(&mut r, &[(0, &[3, 99]), (0, &[5, 6])]);
        assert_eq!(take(&mut r, 0, &[7, 2]), Ok(Table::bytes(&[7, 2])));
        assert!(r.ahead.is_empty() && !r.flight);
        let named = take(&mut r, 0, &[3, 99]).unwrap_err();
        assert!(named.contains("no such row"), "{named}");
    }

    /// A read held ahead that failed ends its own fill by name, never with bytes: none are handed
    /// out, and the fill after it reads its own.
    #[test]
    fn a_failed_read_is_a_named_error_and_no_bytes() {
        let mut r = reader();
        hold(&mut r, &[(0, &[3, 1]), (0, &[64])]);
        assert_eq!(take(&mut r, 0, &[3, 1]).unwrap(), Table::bytes(&[3, 1]));
        let named = take(&mut r, 0, &[64]).unwrap_err();
        assert!(named.contains("no such row"), "{named}");
        assert!(r.rows.filled().is_empty());
        assert!(r.finish().is_err(), "a fill that was never started");
        assert_eq!(take(&mut r, 1, &[8]).unwrap(), Table::bytes(&[8]));
    }
}
