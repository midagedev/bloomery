//! Native block-scaled tensor-core products (sm_120a, sm_121a): FP4 over
//! routed NVFP4 planes, and the dense MXFP8 W8A8 product over the
//! activations' MXFP8 form on the shared MMA tile (`f32tile.rs`).

use super::act32::ColsForm;
use super::f32tile::{
    Bf16Cols, Bf16Rows, ByteRows, F32Rows, HcUpMixArgs, MMA_THREADS, MmaCols, MmaRows, OutForm,
    ProductCell, ProductOut, STAGE_FLOATS, STAGES as MMA_STAGES, TileLaunch, TileRows,
    bf16_mma_body, bf16_mma_norm_gate_body, bf16_mma_tile, form_col, mma_fits, mma_tile_store,
    refuse_or, store_refused,
};
use super::{BlockOrder, GemmAct32, GemmRoute};
use crate::DeviceBufferRaw;
use crate::GpuError;
use crate::elem::{RMS_THREADS, RMS_WARPS, gated_value, rms_scale_checked, rms_warp_tree};
use crate::host::bulk::Rooms;
use crate::linear::norm_gate::{NormGateTail, gate_act};
use crate::mxfp6::{self, Mxfp6Bytes};
use crate::q8f32::{E4m3Scales, E4m3Weight, Fp8B128Bytes, Mxfp8Bytes};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::shared::cvta_generic_to_shared_u32;
use cuda_device::vector::{F32x4, U32x4};
use cuda_device::wmma::ldmatrix_x4_shared_u32;
use cuda_device::{
    DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, ptx_asm, thread, warp,
};
use cuda_host::cuda_module;
use std::sync::Arc;

const TILE_ROWS: usize = 128;
const TILE_THREADS: u32 = 256;
/// Rows of the gate and of the up one `gate_up_nvfp4_mma` block computes:
/// half of [`TILE_ROWS`] each, two 32-value blocks of the SwiGLU's column.
pub(super) const PAIR_ROWS: usize = TILE_ROWS / 2;
/// The SwiGLU tile's column pitch in shared memory: [`PAIR_ROWS`] values and
/// four of padding, so the epilogue's stores and the quantizer's aligned
/// four-value reads meet no bank twice.
pub(super) const PAIR_PITCH: usize = PAIR_ROWS + 4;

pub(super) struct Act {
    pub(super) q: DeviceBuffer<u32>,
    pub(super) e: DeviceBuffer<u32>,
    pub(super) scale: DeviceBuffer<f32>,
    /// The fused gate and up launch's frames and tile arrivals
    /// ([`Act::for_gate_up`]); `None` on any other scratch.
    pub(super) gate_up: Option<GateUpFrames>,
}

/// What [`native::gate_up_nvfp4_mma`] keeps beside the FP4 planes it
/// writes: each (column, 64-value step)'s frame, the largest scale exponent
/// of its four sub-blocks ([`FRAME_NONE`] for none, [`FRAME_REFUSED`] for a
/// refused block), and per route tile the count of its blocks that stored
/// their steps, which the last one returns to 0.
pub(super) struct GateUpFrames {
    pub(super) frames: DeviceBuffer<i32>,
    pub(super) arrivals: DeviceBuffer<u32>,
}

impl Act {
    pub(super) fn new(stream: &CudaStream, cols: usize, k: usize) -> Result<Self, GpuError> {
        Ok(Self {
            q: DeviceBuffer::zeroed(stream, cols * k / 8)?,
            e: DeviceBuffer::zeroed(stream, cols * k / 64)?,
            scale: DeviceBuffer::zeroed(stream, cols)?,
            gate_up: None,
        })
    }

    /// [`Act::new`]'s planes as views of `room`.
    pub(super) fn cut(room: &mut Rooms, cols: usize, k: usize) -> Result<Self, GpuError> {
        Ok(Self {
            q: room.take(cols * k / 8)?,
            e: room.take(cols * k / 64)?,
            scale: room.take(cols)?,
            gate_up: None,
        })
    }

    /// These planes with the frames and arrivals the fused gate and up
    /// launch writes them through: a frame per 64-value step (a block scale
    /// word's) and an arrival word per column, a route tile holding at least
    /// one.
    pub(super) fn for_gate_up(self, stream: &CudaStream) -> Result<Self, GpuError> {
        Ok(Self {
            gate_up: Some(GateUpFrames {
                frames: DeviceBuffer::zeroed(stream, self.e.len())?,
                arrivals: DeviceBuffer::zeroed(stream, self.scale.len())?,
            }),
            ..self
        })
    }

    /// [`Act::cut`] with [`Act::for_gate_up`]'s frames and arrivals, views of `room` too. The arrivals hold
    /// what lay there: [`Act::clear_arrivals`] goes ahead of the first launch.
    pub(super) fn cut_gate_up(room: &mut Rooms, cols: usize, k: usize) -> Result<Self, GpuError> {
        let act = Self::cut(room, cols, k)?;
        Ok(Self {
            gate_up: Some(GateUpFrames {
                frames: room.take(act.e.len())?,
                arrivals: room.take(act.scale.len())?,
            }),
            ..act
        })
    }

    /// Every tile's arrivals at 0 on `stream`, which a launch counts up from and returns to. Nothing on a
    /// scratch without them.
    pub(super) fn clear_arrivals(&mut self, stream: &CudaStream) -> Result<(), GpuError> {
        match &mut self.gate_up {
            Some(f) => Ok(f.arrivals.zero_raw(stream)?),
            None => Ok(()),
        }
    }

    pub(super) fn bytes(&self) -> usize {
        self.q.num_bytes()
            + self.e.num_bytes()
            + self.scale.num_bytes()
            + self
                .gate_up
                .as_ref()
                .map_or(0, |f| f.frames.num_bytes() + f.arrivals.num_bytes())
    }

    /// Whether the fused gate and up launch writes this scratch
    /// ([`Act::for_gate_up`]).
    pub(super) fn takes_gate_up(&self) -> bool {
        self.gate_up.is_some()
    }

    /// The codes (`k / 8` words a column), the block scale words (`k / 64`
    /// a column) and the column scales.
    pub(super) fn planes(&self) -> (&DeviceBuffer<u32>, &DeviceBuffer<u32>, &DeviceBuffer<f32>) {
        (&self.q, &self.e, &self.scale)
    }
}

#[cuda_device::device]
// PIN(2026-10-24): indexed FP4 packing loops preserve cuda-oxide unrolling and avoid a local depot.
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
fn nvfp4_pack_q8(words: [u32; 4], d: f32, gs: f32) -> ([u32; 2], u32) {
    let mut values = [0.0f32; 16];
    #[unroll]
    for i in 0..16 {
        values[i] = ((words[i / 4] >> (8 * (i % 4))) as i8) as f32 * d;
    }
    let mut largest = 0.0f32;
    #[unroll]
    for i in 0..16 {
        largest = largest.max(values[i].abs());
    }
    let mut scale = if gs.is_finite() {
        let x = largest / (6.0 * gs);
        u32::from(cuda_device::convert::cvt_rn_satfinite_e4m3x2_f32(x, x)) & 255
    } else {
        0
    };
    let decoded = crate::mxfp4::ue4m3_half(scale) * 2.0 * gs;
    let mut inv = if decoded > 0.0 { 1.0 / decoded } else { 0.0 };
    if !largest.is_finite()
        || !(6.0 * gs).is_finite()
        || decoded < f32::MIN_POSITIVE
        || !inv.is_finite()
    {
        let nonzero = words[0] | words[1] | words[2] | words[3];
        let ratio = if gs > 0.0 && nonzero != 0 {
            d / gs
        } else {
            0.0
        };
        largest = 0.0;
        #[unroll]
        for i in 0..16 {
            values[i] = ((words[i / 4] >> (8 * (i % 4))) as i8) as f32 * ratio;
            largest = largest.max(values[i].abs());
        }
        let x = largest / 6.0;
        scale = if gs.is_finite() {
            u32::from(cuda_device::convert::cvt_rn_satfinite_e4m3x2_f32(x, x)) & 255
        } else {
            0
        };
        let decoded = crate::mxfp4::ue4m3_half(scale) * 2.0;
        inv = if decoded > 0.0 { 1.0 / decoded } else { 0.0 };
    }
    // Byte i holds values i and i + 8, the order a weight stores its 16-value
    // block in ([`nvfp4_walk`]).
    let mut packed = [0u32; 2];
    #[unroll]
    for i in 0..8 {
        let byte: u32;
        // SAFETY: this conversion only reads and writes registers.
        unsafe {
            ptx_asm!(
                "{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, %2, %1; cvt.u32.u8 %0, b; }",
                out("=r") byte, in("f") values[i] * inv, in("f") values[i + 8] * inv,
            );
        }
        packed[i / 4] |= byte << (8 * (i & 3));
    }
    (packed, scale)
}

/// A step frame ([`GateUpFrames`]) of four zero sub-blocks.
pub(super) const FRAME_NONE: i32 = i32::MIN;
/// A step frame of a step that holds a refused block.
pub(super) const FRAME_REFUSED: i32 = i32::MAX;
/// The smallest sub-block scale exponent of the fused gate and up launch's
/// FP4: the column scale `2^(e - 7)` of a column whose largest sub-block
/// scale has exponent `e` stays an f32 down to `e = -142`.
const FP4_MIN_EXP: i32 = -142;
/// The UE4M3 field the largest sub-block scale of a column takes in the
/// fused launch's FP4: `(8 + m) · 2^(e - 3)` is stored as field 14, at most
/// 240, times the column scale `2^(e - 7)`.
const FP4_TOP_FIELD: i32 = 14;

/// The fused gate and up launch's FP4 of one 16-value sub-block of Q8 codes
/// `words` (value order, four a word) at block scale `d`: the two code
/// words (byte `i` holds values `i` and `i + 8`, low nibble first) and the
/// sub-block's scale `s = (8 + m) · 2^(e - 3)`, `amax / 6` rounded to three
/// mantissa bits (ties to even), as `(e, m)`, where `amax / 6` is
/// `big · d / 6` in f32, or in f64 rounded once to f32 where `d` is above
/// `f32::MAX / 128` and `big · d` could overflow; each code is the E2M1 level
/// nearest `code · (d / s)` (ties to even, saturating). A sub-block whose
/// codes are all zero or whose `e` is below [`FP4_MIN_EXP`] is zero, `e`
/// [`FRAME_NONE`]. No other sub-block moves it: the column's scale is a
/// power of two ([`scale_byte`]), so a block that holds part of a column
/// packs its part alone.
#[cuda_device::device]
#[allow(
    clippy::needless_range_loop,
    reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
)]
pub(super) fn fp4_sub(words: [u32; 4], d: f32) -> ([u32; 2], i32, u32) {
    let mut big = 0u32;
    #[unroll]
    for i in 0..16 {
        big = big.max(u32::from(
            ((words[i / 4] >> (8 * (i % 4))) as i8).unsigned_abs(),
        ));
    }
    let t = if d > f32::MAX / 128.0 {
        (f64::from(big) * f64::from(d) / 6.0) as f32
    } else {
        big as f32 * d / 6.0
    };
    // A subnormal t is scaled to a normal one, exactly, before its exponent is read.
    let (bits, off) = if t < f32::MIN_POSITIVE {
        ((t * 18_446_744_073_709_551_616.0).to_bits(), -64)
    } else {
        (t.to_bits(), 0)
    };
    let rounded = bits + 0x7_ffff + ((bits >> 20) & 1);
    let e = (rounded >> 23) as i32 - 127 + off;
    let m = (rounded >> 20) & 7;
    if t == 0.0 || e < FP4_MIN_EXP {
        return ([0, 0], FRAME_NONE, 0);
    }
    let s = if e >= -126 {
        f32::from_bits((((e + 127) as u32) << 23) | (m << 20))
    } else {
        f32::from_bits((8 + m) << (e + 146) as u32)
    };
    let ratio = d / s;
    let mut packed = [0u32; 2];
    #[unroll]
    for i in 0..8 {
        let lo = f32::from((words[i / 4] >> (8 * (i % 4))) as i8) * ratio;
        let hi = f32::from((words[i / 4 + 2] >> (8 * (i % 4))) as i8) * ratio;
        let byte: u32;
        // SAFETY: this conversion only reads and writes registers.
        unsafe {
            ptx_asm!(
                "{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, %2, %1; cvt.u32.u8 %0, b; }",
                out("=r") byte, in("f") lo, in("f") hi,
            );
        }
        packed[i / 4] |= byte << (8 * (i & 3));
    }
    (packed, e, m)
}

/// The UE4M3 byte of a sub-block scale `(e, m)` ([`fp4_sub`]) in a frame
/// whose largest exponent is `frame`: field `e - frame + 14`, 0 below field
/// 1, and 0 for a zero sub-block or in a refused frame.
#[inline(always)]
pub(super) fn scale_byte(e: i32, m: u32, frame: i32) -> u32 {
    if e == FRAME_NONE || frame == FRAME_REFUSED {
        return 0;
    }
    let field = e - frame + FP4_TOP_FIELD;
    if field >= 1 {
        ((field as u32) << 3) | m
    } else {
        0
    }
}

/// A step's four scale bytes of a frame `by` exponents below its column's
/// moved into the column's frame ([`scale_byte`] there).
#[inline(always)]
fn shift_scales(word: u32, by: i32) -> u32 {
    let mut out = 0;
    let mut j = 0;
    while j < 4 {
        let byte = (word >> (8 * j)) & 255;
        let field = (byte >> 3) as i32 - by;
        if byte != 0 && field >= 1 {
            out |= (((field as u32) << 3) | (byte & 7)) << (8 * j);
        }
        j += 1;
    }
    out
}

/// The column scale of a column whose largest sub-block scale exponent is
/// `top`: `2^(top - 7)`, NaN for a refused column and 1 for a zero one.
#[inline(always)]
pub(super) fn column_scale(top: i32) -> f32 {
    if top == FRAME_REFUSED {
        f32::NAN
    } else if top == FRAME_NONE {
        1.0
    } else if top - 7 >= -126 {
        f32::from_bits(((top - 7 + 127) as u32) << 23)
    } else {
        f32::from_bits(1 << (top - 7 + 149) as u32)
    }
}

/// The u32 at `p` in global memory as the GPU sees it now (`ld.relaxed.gpu`,
/// past this SM's L1).
///
/// # Safety
/// `p` addresses a live u32 of a global allocation.
#[inline(always)]
unsafe fn load_gpu(p: *const u32) -> u32 {
    let v: u32;
    // SAFETY: the caller's live global word; the generic-to-global conversion is exact.
    unsafe {
        ptx_asm!(
            "{ .reg .b64 g; cvta.to.global.u64 g, %1; ld.relaxed.gpu.global.b32 %0, [g]; }",
            out("=r") v, in("l") p as u64, clobber("memory")
        );
    }
    v
}

/// The four u32 at `p` in global memory as the GPU sees them now
/// ([`load_gpu`], one access each).
///
/// # Safety
/// `p` addresses four live u32 of a global allocation, 16-byte aligned.
#[inline(always)]
unsafe fn load_gpu_x4(p: *const u32) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    // SAFETY: the caller's live, aligned global quad.
    unsafe {
        ptx_asm!(
            "ld.relaxed.gpu.global.v4.b32 {%0, %1, %2, %3}, [%4];",
            out("=r") a, out("=r") b, out("=r") c, out("=r") d,
            in("l") crate::cores::global_addr(p), clobber("memory")
        );
    }
    [a, b, c, d]
}

/// Makes the i32 at `p` in this block's shared memory the larger of itself
/// and `v`.
///
/// # Safety
/// `p` addresses a live, aligned i32 of this block's shared memory.
#[inline(always)]
unsafe fn shared_max(p: *mut i32, v: i32) {
    // SAFETY: p is in this block's shared window (this fn's contract).
    let at = unsafe { cuda_device::shared::cvta_generic_to_shared_u32(p.cast_const().cast()) };
    // SAFETY: a reduction on the caller's live shared word.
    unsafe {
        ptx_asm!("red.shared.max.s32 [%0], %1;", in("r") at, in("r") v, clobber("memory"));
    }
}

/// Adds 1 to the u32 at `p` in global memory, acquiring and releasing at
/// GPU scope, and returns the value before.
///
/// # Safety
/// `p` addresses a live u32 of a global allocation that is accessed only
/// through this and plain stores ordered after it.
#[inline(always)]
pub(super) unsafe fn arrive(p: *mut u32) -> u32 {
    let v: u32;
    // SAFETY: the caller's live global word; the generic-to-global conversion is exact.
    unsafe {
        ptx_asm!(
            "{ .reg .b64 g; cvta.to.global.u64 g, %1; atom.acq_rel.gpu.global.add.u32 %0, [g], 1; }",
            out("=r") v, in("l") p as u64, clobber("memory")
        );
    }
    v
}

/// Dynamic shared bytes of `fused_swiglu` for a K-wide column: its Q8 words,
/// block scales and the warp maxima of the widest block (24 warps).
const fn act_shared_bytes(k: u32) -> u32 {
    (k / 4 + k / 32 + 24) * 4
}
// `#[launch_contract(dynamic_shared_range = ...)]` takes literals: the SwiGLU kernel entries
// spell out the cap's byte count, and this is the four agreeing.
// PIN(2026-12-19): 38_112 = (33_792 / 4 + 33_792 / 32 + 24) * 4 = (8_448 + 1_056 + 24) * 4 (min 168
// at K = 64), widened from 8 warps (`+ 8`, 104..=38_048) to the 24 warps of the 768-thread entry
// (`+ 24`); still well inside the 48 KiB default, so no opt-in. 768 threads cap a thread at 85 registers (ptxas allocates in steps of 8, so 80 in practice): the entry needs 70,
// and 1024 threads (cap 64) spilled 24 B for 0.4 us of the unit.
const _: () = assert!(
    act_shared_bytes(64) == 168 && act_shared_bytes(crate::tensor::Q8ACT_MAX_K as u32) == 38_112
);

/// Columns up to which the SwiGLU/quantize glue runs one 768-thread block a column (`swiglu_nvfp4_32_wide`): a decode or verify batch
/// has so few columns that a 256-thread block's loop over the column's K is the launch's whole wall; past it the 256-thread entry
/// keeps six blocks resident an SM to hide the barriers.
const WIDE_SWIGLU_COLS: u32 = 64;

/// # Safety
/// The input spans contain four values at `base`. SwiGLU inputs are
/// 16-byte aligned; an identity input (`code == u32::MAX`) needs only f32 alignment.
#[inline(always)]
unsafe fn act_quad(g: &[f32], u: &[f32], base: usize, code: u32, limit: f32) -> [f32; 4] {
    // SAFETY: the quad is in bounds. Identity inputs permit unaligned vector reads;
    // a SwiGLU input has the caller's checked 16-byte alignment.
    let g = unsafe {
        let p = g.as_ptr().add(base).cast::<cuda_device::vector::F32x4>();
        if code == u32::MAX {
            p.read_unaligned().0
        } else {
            (*p).0
        }
    };
    if code == u32::MAX {
        return g;
    }
    // SAFETY: the caller supplies an aligned, in-bounds up quad.
    let u = unsafe { (*u.as_ptr().add(base).cast::<cuda_device::vector::F32x4>()).0 };
    if crate::fault::quad_finite(g) & crate::fault::quad_finite(u) {
        [
            crate::kquant::act::apply(code, limit, g[0], u[0]),
            crate::kquant::act::apply(code, limit, g[1], u[1]),
            crate::kquant::act::apply(code, limit, g[2], u[2]),
            crate::kquant::act::apply(code, limit, g[3], u[3]),
        ]
    } else {
        [f32::NAN; 4]
    }
}

// PIN(2026-10-24): native FP4 generated device wrappers require flat CUDA ABI arguments (R8 kernel exemption).
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed the SwiGLU kernel entries' flat arguments, and the device macro's same-name wrapper repeats them (rust-quality R8)"
)]
mod swiglu {
    use super::*;

    /// Where [`quant_column`] reads a column's values and keeps its Q8 codes and block scales in shared memory.
    pub(super) trait ColumnStage: Copy {
        /// Values `at .. at + 4` of the column.
        ///
        /// # Safety
        /// `at` is a multiple of four below the column's K, and no code of its 32-value block is written yet.
        unsafe fn quad(self, at: usize) -> [f32; 4];
        /// The shared word of code word `i` (of eight) of 32-value block `block`.
        ///
        /// # Safety
        /// `block` is one of the column's.
        unsafe fn word(self, block: usize, i: usize) -> *mut u32;
        /// The shared word of `block`'s scale.
        ///
        /// # Safety
        /// As [`ColumnStage::word`]'s.
        unsafe fn scale(self, block: usize) -> *mut u32;
        /// The four adjacent code words of 16-value sub-block `sub`.
        ///
        /// # Safety
        /// `sub` is one of the column's.
        unsafe fn sub(self, sub: usize) -> *const cuda_device::vector::U32x4;
        /// The shared word of warp `w`'s largest scale.
        ///
        /// # Safety
        /// `w` is a warp of the block.
        unsafe fn top(self, w: usize) -> *mut u32;
    }

    /// Column `col` of `k` values of a SwiGLU's `g` and `u` (or of the f32 row `g`), its codes packed in a shared array of
    /// their own: the `words` code words, then a scale a block, then a largest scale a warp.
    #[derive(Clone, Copy)]
    struct ActColumn<'a> {
        g: &'a [f32],
        u: &'a [f32],
        code: u32,
        limit: f32,
        col: usize,
        k: usize,
        cache: *mut u32,
    }

    impl ColumnStage for ActColumn<'_> {
        #[inline(always)]
        unsafe fn quad(self, at: usize) -> [f32; 4] {
            // SAFETY: K divides 64; this quad is in the checked column, and SwiGLU inputs are aligned.
            unsafe {
                act_quad(
                    self.g,
                    self.u,
                    self.col * self.k + at,
                    self.code,
                    self.limit,
                )
            }
        }
        #[inline(always)]
        unsafe fn word(self, block: usize, i: usize) -> *mut u32 {
            // SAFETY: the launch's shared bytes hold the column's code words (this fn's contract).
            unsafe { self.cache.add(8 * block + i) }
        }
        #[inline(always)]
        unsafe fn scale(self, block: usize) -> *mut u32 {
            // SAFETY: the launch's shared bytes hold a scale a block after the code words (this fn's contract).
            unsafe { self.cache.add(self.k / 4 + block) }
        }
        #[inline(always)]
        unsafe fn sub(self, sub: usize) -> *const cuda_device::vector::U32x4 {
            // SAFETY: the launch's shared bytes hold the column's code words (this fn's contract).
            unsafe { self.cache.add(sub * 4).cast() }
        }
        #[inline(always)]
        unsafe fn top(self, w: usize) -> *mut u32 {
            // SAFETY: the launch's shared bytes end with a word a warp (this fn's contract).
            unsafe { self.cache.add(self.k / 4 + self.k / 32 + w) }
        }
    }

    /// A joined row held in shared memory, its values normed by `root` and `gain` as they are read; each block's codes and
    /// scale take the first nine words of the block's own 32 values, which the octet that writes them has read.
    #[derive(Clone, Copy)]
    pub(super) struct NormColumn<'a> {
        pub row: *mut f32,
        pub gain: &'a [f32],
        pub root: f32,
        pub tops: *mut u32,
    }

    impl ColumnStage for NormColumn<'_> {
        #[inline(always)]
        unsafe fn quad(self, at: usize) -> [f32; 4] {
            // SAFETY: the shared row and the checked gain row hold K values from 16-byte aligned addresses (this fn's
            // contract).
            let (v, g) = unsafe {
                (
                    (*self.row.add(at).cast::<F32x4>()).0,
                    (*self.gain.as_ptr().add(at).cast::<F32x4>()).0,
                )
            };
            // `rms_norm`'s product of a value.
            let n = |i: usize| (self.root * g[i]) * v[i];
            [n(0), n(1), n(2), n(3)]
        }
        #[inline(always)]
        unsafe fn word(self, block: usize, i: usize) -> *mut u32 {
            // SAFETY: the block's 32 values are in the shared row (this fn's contract).
            unsafe { self.row.cast::<u32>().add(32 * block + i) }
        }
        #[inline(always)]
        unsafe fn scale(self, block: usize) -> *mut u32 {
            // SAFETY: this fn's contract is `word`'s.
            unsafe { self.word(block, 8) }
        }
        #[inline(always)]
        unsafe fn sub(self, sub: usize) -> *const cuda_device::vector::U32x4 {
            // SAFETY: sub-block `sub` is half of a block of the column (this fn's contract).
            unsafe { self.word(sub / 2, 4 * (sub & 1)).cast_const().cast() }
        }
        #[inline(always)]
        unsafe fn top(self, w: usize) -> *mut u32 {
            // SAFETY: `tops` holds a word a warp (this fn's contract).
            unsafe { self.tops.add(w) }
        }
    }

    /// One column a block of `warps` warps (8 or 24: the entries' block widths over 32).
    #[cuda_device::device]
    pub(super) fn fused_swiglu(
        g: &[f32],
        u: &[f32],
        code: u32,
        limit: f32,
        k: u32,
        write_q8: bool,
        warps: usize,
        mut q: DisjointSlice<u32>,
        mut d: DisjointSlice<f32>,
        mut sums: DisjointSlice<i32>,
        mut out: DisjointSlice<u32>,
        mut scales: DisjointSlice<u32>,
        mut global: DisjointSlice<f32>,
        fault: crate::fault::FaultSink,
    ) {
        let col = thread::blockIdx_x() as usize;
        let k = k as usize;
        let stage = ActColumn {
            g,
            u,
            code,
            limit,
            col,
            k,
            cache: cuda_device::DynamicSharedArray::<u32>::get(),
        };
        // SAFETY: the entries' blocks are `warps` warps wide, `stage` is the block's own shared array and the planes are the
        // host's checked ones.
        unsafe {
            quant_column(
                stage,
                (col, k),
                (write_q8, warps),
                (&mut q, &mut d, &mut sums),
                (&mut out, &mut scales, &mut global),
                fault,
            );
        }
    }

    /// Column `col` of K = `k` values off `stage`: the Q8 blocks of 32 ([`crate::gemm::act32::quant32_lane`]), stored in `q8`
    /// where `write_q8`, then their FP4 rounding ([`nvfp4_pack_q8`]) into `fp4`'s codes, scale words and column scale.
    ///
    /// # Safety
    /// Every thread of a block of `warps` warps calls it once; `k` is a multiple of 64; `stage`'s shared words are the
    /// block's; the planes hold column `col`.
    #[allow(
        clippy::type_complexity,
        reason = "device body: the two plane sets as tuples (rust-quality R8)"
    )]
    #[inline(always)]
    pub(super) unsafe fn quant_column<S: ColumnStage>(
        stage: S,
        (col, k): (usize, usize),
        (write_q8, warps): (bool, usize),
        (q, d, sums): (
            &mut DisjointSlice<u32>,
            &mut DisjointSlice<f32>,
            &mut DisjointSlice<i32>,
        ),
        (out, scales, global): (
            &mut DisjointSlice<u32>,
            &mut DisjointSlice<u32>,
            &mut DisjointSlice<f32>,
        ),
        fault: crate::fault::FaultSink,
    ) {
        let tid = thread::threadIdx_x() as usize;
        let lane = warp::lane_id() as usize;
        let blocks = k / 32;
        let steps = k / 64;
        let words = k / 4;
        let mut largest = 0.0f32;
        let mut group = tid / 32;
        while group < blocks.div_ceil(4) {
            let block = 4 * group + (lane >> 3);
            let source = block.min(blocks - 1);
            let at = 32 * source + 4 * (lane & 7);
            // SAFETY: at < k, a multiple of four; the warp's shuffles below order every lane's read before its block's
            // codes are written.
            let v = unsafe { stage.quad(at) };
            let (word, sum, dv, refused) = crate::gemm::act32::quant32_lane(v, lane);
            if block < blocks {
                let at = 8 * block + (lane & 7);
                // SAFETY: this lane owns one word in the column's shared Q8 cache.
                unsafe { *stage.word(block, lane & 7) = word };
                if lane & 7 == 0 {
                    // SAFETY: this octet owns its block's scale word.
                    unsafe { *stage.scale(block) = dv.to_bits() };
                    if refused {
                        fault.raise(crate::FaultSite::QuantColumn);
                    }
                }
                if write_q8 {
                    // SAFETY: the checked column's Q8 planes; this lane owns its word.
                    unsafe { *q.get_unchecked_mut(col * words + at) = word };
                    if lane & 7 == 0 {
                        // SAFETY: the octet owns this checked column's block scale.
                        unsafe { *d.get_unchecked_mut(col * blocks + block) = dv };
                        // SAFETY: the octet owns this checked column's block code sum.
                        unsafe { *sums.get_unchecked_mut(col * blocks + block) = sum };
                    }
                }
                largest = if refused {
                    f32::INFINITY
                } else if word != 0 {
                    largest.max(dv)
                } else {
                    largest
                };
            }
            group += warps;
        }
        let mut delta = 16;
        while delta > 0 {
            largest = largest.max(warp::shuffle_xor_f32(largest, delta));
            delta /= 2;
        }
        if lane == 0 {
            // SAFETY: each warp owns one of the shared reduction words (8 or 24, one per warp) after the cached prefix.
            unsafe {
                *stage.top(tid / 32) = largest.to_bits();
            }
        }
        thread::sync_threads();
        let mut largest = 0.0f32;
        let mut w = 0usize;
        while w < warps {
            // SAFETY: the block's warps published these adjacent reduction words after the cached prefix.
            largest = largest.max(f32::from_bits(unsafe { *stage.top(w) }));
            w += 1;
        }
        let gs = if !largest.is_finite() {
            f32::NAN
        } else if largest > 0.0 {
            largest * (127.0 / 6.0)
        } else {
            1.0
        };
        if tid == 0 {
            // SAFETY: this block owns the live column's global scale.
            unsafe {
                *global.get_unchecked_mut(col) = gs;
            }
        }
        let mut block = tid;
        while block - lane < k / 16 {
            let source = block.min(k / 16 - 1);
            // SAFETY: this aligned four-word block is in the column's published shared cache.
            let q8 = unsafe { (*stage.sub(source)).0 };
            // SAFETY: the block barrier published the cached scale of this 32-value block.
            let dx = f32::from_bits(unsafe { *stage.scale(source / 2) });
            let (packed, scale) = nvfp4_pack_q8(q8, dx, gs);
            if block < k / 16 {
                // SAFETY: this lane owns the first word of the live 16-value sub-block.
                unsafe {
                    *out.get_unchecked_mut(col * k / 8 + 2 * block) = packed[0];
                }
                // SAFETY: this lane owns the second word of the live 16-value sub-block.
                unsafe {
                    *out.get_unchecked_mut(col * k / 8 + 2 * block + 1) = packed[1];
                }
            }
            let mut word = scale << (8 * (lane & 3));
            word |= warp::shuffle_xor(word, 1);
            word |= warp::shuffle_xor(word, 2);
            if block < k / 16 && lane & 3 == 0 {
                // SAFETY: one lane per quad owns these four packed scales.
                unsafe {
                    *scales.get_unchecked_mut(col * steps + block / 4) = word;
                }
            }
            block += 32 * warps;
        }
    }
}
use swiglu::{NormColumn, fused_swiglu, quant_column};

/// K-steps of one prefetch burst: every `L2_BURST` steps each thread asks L2 for its 128-byte line of the next burst's 512 bytes of each
/// of its two weight rows, and half a burst later one line of the row's scale words. Measured on the RTX 5090 at the Glimmer arms
/// (m = 16): a longer burst (1 or 2 KB) or one bulk request a row is no faster, a lead of 16 or 32 steps loses part of the gain.
const L2_BURST: usize = 8;
/// Words a row's code plane advances over [`L2_BURST`] steps, and the scale plane over half of them.
const L2_WORDS: usize = HALVES * 8 * L2_BURST;
const L2_SCALE_WORDS: usize = HALVES * L2_BURST / 2;

/// A hint that the 128-byte line holding `p` is wanted in L2: it reads nothing into registers and changes no value.
///
/// # Safety
/// `p` addresses a byte of a live global allocation.
#[inline(always)]
unsafe fn l2_line(p: *const u32) {
    // SAFETY: a prefetch hint at a mapped global address (this fn's contract); it writes no register.
    unsafe {
        ptx_asm!("prefetch.global.L2 [%0];", in("l") crate::cores::global_addr(p));
    }
}

#[inline(always)]
fn mma(c: [f32; 4], a: [u32; 4], b: [u32; 2], sa: u32, sb: u32) -> [f32; 4] {
    let (d0, d1, d2, d3): (f32, f32, f32, f32);
    // SAFETY: the caller executes this register-only instruction in every lane of its warp.
    unsafe {
        ptx_asm!(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, %14, {0,0}, %15, {0,0};",
            out("=f") d0, out("=f") d1, out("=f") d2, out("=f") d3,
            in("r") a[0], in("r") a[1], in("r") a[2], in("r") a[3],
            in("r") b[0], in("r") b[1],
            in("f") c[0], in("f") c[1], in("f") c[2], in("f") c[3],
            in("r") sa, in("r") sb,
        );
    }
    [d0, d1, d2, d3]
}

/// 64-value halves of one K-walk step: each takes one MMA per fragment, so a
/// step's barrier and copies serve two.
pub(super) const HALVES: usize = 2;
/// u32 words of one K-walk stage row: each half's eight code words.
pub(super) const ROW_W: usize = HALVES * 8;
/// u32 words of one stage's [`TILE_ROWS`] weight rows.
const W_STAGE: usize = TILE_ROWS * ROW_W;
/// u32 words of one stage's 64 activation rows, the weight rows' pitch.
const B_STAGE: usize = 64 * ROW_W;
/// u32 words of one half's scale words: the weight rows', then the
/// activation rows' in [`col_scale`] order.
const S_HALF: usize = TILE_ROWS + 64;
const S_STAGE: usize = HALVES * S_HALF;
/// The K walk's shared stages: a step's planes land two steps ahead.
const STAGES: usize = 3;

/// Where activation column `c < 64` keeps its scale word among a half's
/// activation scale words: column `8n + g`, fragment `n`'s column of lane
/// group `g`, at `8g + n`, so a lane's scales of fragments `4q .. 4q + 4`
/// are one aligned quad ([`scale_quad`]).
#[inline(always)]
const fn col_scale(c: usize) -> usize {
    8 * (c % 8) + c / 8
}
const _: () = {
    let mut seen = 0u64;
    let mut c = 0;
    while c < 64 {
        seen |= 1 << col_scale(c);
        c += 1;
    }
    assert!(seen == u64::MAX && TILE_ROWS.is_multiple_of(4) && S_HALF.is_multiple_of(4));
};

/// Lane group `g`'s activation scales of fragments `4q .. 4q + 4`, from a
/// half's scale words `sp`.
///
/// # Safety
/// `sp` is a half's [`S_HALF`] scale words in shared memory, 16-byte
/// aligned, after the barrier that publishes them; `g < 8`, `q < 2`.
#[inline(always)]
unsafe fn scale_quad(sp: *mut u32, g: usize, q: usize) -> [u32; 4] {
    // SAFETY: TILE_ROWS + 8g + 4q + 4 <= S_HALF for g < 8, q < 2, a multiple
    // of four words past the aligned start (this fn's contract).
    unsafe {
        (*sp.add(TILE_ROWS + 8 * g + 4 * q)
            .cast::<cuda_device::vector::U32x4>())
        .0
    }
}

/// u32 words of a route tile's [`TileColumns`]: each of its 64 columns' slot,
/// then its input scale's bits.
const COLUMN_WORDS: usize = 2 * 64;
/// Where `gate_up_nvfp4_mma`'s epilogue keeps a tile's two block scales a
/// column in the B stages, after its 64 columns' sixteen Q8 code words.
const Q8_SCALES: usize = 64 * 16;
const _: () = assert!(
    (STAGES * (W_STAGE + B_STAGE + S_STAGE) + COLUMN_WORDS) * 4 <= 48 * 1024
        && 64 * PAIR_PITCH <= STAGES * W_STAGE
        && Q8_SCALES + 2 * 64 <= STAGES * B_STAGE
        // The last block's flag word and its 64 columns' top frames.
        && 64 < STAGES * S_STAGE
);

/// A route tile's column slots and input scales in the block's
/// [`COLUMN_WORDS`] shared words. The thread that copies column `sr < 64`
/// (half 0 of shared row `sr`) writes its two before the K walk, whose
/// first barrier publishes them, so the epilogue reads them without waiting
/// on a global load; a dead column holds its tile's last live column's.
#[derive(Clone, Copy)]
struct TileColumns(*mut u32);

impl TileColumns {
    /// Column `sr`'s slot `slot` and input scale `ag[col]`, by half 0 of
    /// shared row `sr < 64`.
    ///
    /// # Safety
    /// `self` is the block's [`COLUMN_WORDS`] shared words, which no thread
    /// reads before the walk's first barrier.
    #[inline(always)]
    unsafe fn put(self, (sr, half): (usize, usize), slot: usize, ag: &[f32], col: usize) {
        if sr < 64 && half == 0 {
            let scale = ag[col].to_bits();
            // SAFETY: sr < 64, this thread's own slot word.
            unsafe { *self.0.add(sr) = slot as u32 };
            // SAFETY: 64 + sr < COLUMN_WORDS, this thread's own scale word.
            unsafe { *self.0.add(64 + sr) = scale };
        }
    }

    /// Column `c`'s slot and input scale.
    ///
    /// # Safety
    /// `c < 64`, after the walk's first barrier.
    #[inline(always)]
    unsafe fn get(self, c: usize) -> (usize, f32) {
        // SAFETY: c < 64, a slot word the barrier published.
        let slot = unsafe { *self.0.add(c) } as usize;
        // SAFETY: 64 + c < COLUMN_WORDS, its scale word.
        let scale = f32::from_bits(unsafe { *self.0.add(64 + c) });
        (slot, scale)
    }
}

/// The u32 word where 16-byte chunk `q` of a stage row starts, half `q / 2`'s
/// chunk `q % 2`. The chunk number is XORed with bit 1 of the row index (onto
/// its bit 1) and bit 2 (onto its bit 0), so neither the eight rows one
/// `ldmatrix` phase reads at one chunk nor the two rows' four chunks that
/// eight threads copy at a time meet a bank twice.
#[inline(always)]
pub(super) const fn chunk(row: usize, q: usize) -> usize {
    row * ROW_W + 4 * (q ^ ((row & 2) | ((row >> 2) & 1)))
}
// Every row's chunks are aligned, inside the row and distinct; the eight rows
// one `ldmatrix` phase reads at one chunk, and the two rows' four chunks that
// eight threads (row `tid / 4`, chunk `tid % 4`) copy at a time, cover the 32
// banks once.
const _: () = {
    use cuda_device::swizzle::{WARP_LANES, conflict_degree};
    let mut row = 0;
    while row < TILE_ROWS {
        let mut seen = 0usize;
        let mut q = 0;
        while q < 2 * HALVES {
            let at = chunk(row, q);
            assert!(at.is_multiple_of(4) && row * ROW_W <= at && at + 4 <= (row + 1) * ROW_W);
            seen |= 1 << ((at - row * ROW_W) / 4);
            let mut ldmatrix = [0; WARP_LANES];
            let mut copy = [0; WARP_LANES];
            let mut i = 0;
            while i < WARP_LANES {
                ldmatrix[i] = chunk(row / 8 * 8 + i / 4, q) + i % 4;
                copy[i] = chunk(row / 2 * 2 + i / 16, i / 4 % 4) + i % 4;
                i += 1;
            }
            assert!(conflict_degree(&ldmatrix, 4) == 1 && conflict_degree(&copy, 4) == 1);
            q += 1;
        }
        assert!(seen == (1 << (2 * HALVES)) - 1);
        row += 1;
    }
};

/// The scale words of [`nvfp4_copy`]'s step `$s` into stage `$st`: this thread's half `$half` of weight row
/// `$wrow` and, for `$sr < 64`, of activation column `$col`, a word each. The `groups` form is the probe's
/// (`nvfp4mma/scale_groups.rs`), in test builds alone.
macro_rules! nvfp4_scale_copy {
    (
        (($we:ident, $wrow:ident), ($ae:ident, $col:ident)),
        $full:literal,
        ($s:ident, $st:ident),
        ($steps:ident, $sr:ident, $half:ident, $l2:literal),
        $sp:ident
    ) => {
        let k = HALVES * $s + $half;
        if $full || k < $steps {
            // SAFETY: the weight row's scale word of step k is in the plane.
            let src = unsafe { $we.as_ptr().add($wrow * $steps + k) };
            // SAFETY: this thread owns that half's word of the row in stage st.
            unsafe {
                cuda_device::async_copy::cp_async_ca_4(
                    $sp.add($st * S_STAGE + $half * S_HALF + $sr),
                    src,
                )
            };
            // Half a burst on, the line the next burst's scale words start in (the copy's own address HALVES * L2_BURST / 2 words on).
            if $l2 && $half == 0 && $s % L2_BURST == L2_BURST / 2 && k + L2_SCALE_WORDS < $steps {
                // SAFETY: a prefetch hint at the next burst's first scale word, inside the row's checked plane.
                unsafe { l2_line(src.add(L2_SCALE_WORDS)) };
            }
            if $sr < 64 {
                // SAFETY: the live column's scale word of step k is in the plane; this thread
                // owns that half's word of the column in stage st.
                unsafe {
                    cuda_device::async_copy::cp_async_ca_4(
                        $sp.add($st * S_STAGE + $half * S_HALF + TILE_ROWS + col_scale($sr)),
                        $ae.as_ptr().add($col * $steps + k),
                    )
                };
            }
        }
    };
    // The same words at the same places by the first lane of each quad, 16 bytes of the group of eight rows from
    // `$wg` or of eight columns from `$cg`: as many copy instructions a warp, a quarter of the lanes.
    (
        (groups ($we:ident, $wg:ident), ($ae:ident, $cg:ident)),
        $full:literal,
        ($s:ident, $st:ident),
        ($steps:ident, $sr:ident, $half:ident, $l2:literal),
        $sp:ident
    ) => {
        if $half == 0 && $sr % 2 == 0 {
            let (piece, half, group) = ($sr / 2 % 2, $sr / 4 % 2, $sr / 8);
            let from = |first: usize| ((first + group) * $steps + HALVES * $s + half) * 8 + 4 * piece;
            // SAFETY: rows 8 group + 4 piece and the three after it of half `half`'s scale words in stage st.
            let to = unsafe { $sp.add($st * S_STAGE + half * S_HALF + 8 * group + 4 * piece) };
            // SAFETY: the group's words of the step are in the regrouped plane; one thread copies this quad.
            unsafe { cuda_device::async_copy::cp_async_cg_16(to, $we.as_ptr().add(from($wg))) };
            if group < 8 {
                // SAFETY: the same of the tile's columns, in [`col_scale`] order after the weight rows'.
                unsafe {
                    cuda_device::async_copy::cp_async_cg_16(
                        to.add(TILE_ROWS),
                        $ae.as_ptr().add(from($cg)),
                    )
                };
            }
        }
        // The next burst's lines, four a group where a row's plane has one a row.
        let k = HALVES * $s + L2_SCALE_WORDS + 4 * ($sr % 4);
        if $l2 && $half == 0 && $s % L2_BURST == L2_BURST / 2 && k < $steps {
            // SAFETY: a prefetch hint inside the group's words.
            unsafe { l2_line($we.as_ptr().add((($wg + $sr / 8) * $steps + k) * 8)) };
        }
    };
}

/// One thread's `cp.async` copies of step `$s` (64-value steps `HALVES * $s`
/// on, below `$steps`) into stage `$st` (`$s % STAGES`) of `nvfp4_walk!`'s
/// shared arrays `$wp`, `$bp`, `$sp` (its arguments): 16-byte chunk `$cq` of
/// the step's codes of weight rows `$wr0` (of `$wq0`, into shared row `$cr`)
/// and `$wr1` (of `$wq1`, into shared row `$cr + 64`) and, for `$cr < $bc`, of
/// activation column `$acol` (into shared row `$cr`), so one copy of a warp
/// reads eight rows' whole steps; and half `$half`'s scale words of weight
/// row `$wrow` (shared row `$sr`) and, for `$sr < 64`, of activation column
/// `$col`. One group, empty for a step past the last. `$full` (a literal)
/// says every step below `$steps` has both halves, so only the step itself
/// is checked. `$l2` (a literal) turns on the `prefetch.global.L2` hints for
/// the next burst's weight and scale lines (every address inside a row this
/// walk copies one burst later).
macro_rules! nvfp4_copy {
    (
        $full:literal,
        ($s:expr, $st:expr),
        (
            ($wq0:ident, $wr0:ident),
            ($wq1:ident, $wr1:ident),
            ($aq:ident, $acol:ident),
            $cr:ident,
            $cq:ident
        ),
        $scales:tt,
        ($steps:ident, $sr:ident, $half:ident, $bc:expr, $l2:literal),
        ($wp:ident, $bp:ident, $sp:ident)
    ) => {{
        let s: usize = $s;
        let st: usize = $st;
        if HALVES * s < $steps {
            if $full || HALVES * s + $cq / 2 < $steps {
                // A row's plane holds its halves in K order, so chunk cq of step s starts 4 * cq
                // words into the step's.
                let at = HALVES * s * 8 + 4 * $cq;
                // SAFETY: the weight row's aligned chunk of step s is in the checked plane (K divides
                // 64, the chunk's half is below steps).
                let src0 = unsafe { $wq0.as_ptr().add($wr0 * $steps * 8 + at) };
                // SAFETY: cr < 64 and cq < 4 put the destination, this thread's own aligned four-word
                // chunk, inside row cr of stage st of W, read by no other thread before the barrier
                // after the wait that completes it.
                unsafe {
                    cuda_device::async_copy::cp_async_cg_16(
                        $wp.add(st * W_STAGE + chunk($cr, $cq)),
                        src0,
                    )
                };
                // SAFETY: wr1's aligned chunk is within its checked plane.
                let src1 = unsafe { $wq1.as_ptr().add($wr1 * $steps * 8 + at) };
                // SAFETY: st < STAGES, cr < 64 and cq < 4 select unique words in row cr + 64, read only
                // after the copy wait and barrier.
                unsafe {
                    cuda_device::async_copy::cp_async_cg_16(
                        $wp.add(st * W_STAGE + chunk($cr + 64, $cq)),
                        src1,
                    )
                };
                // With `$l2`, every L2_BURST steps ask L2 for the next burst's line of this thread's two weight rows (the copies'
                // own addresses a burst on), one burst ahead of the copies that read it. The fused gate-up walk leaves it off: its
                // epilogue's registers leave no room for it (a spill).
                if $l2 && s % L2_BURST == 0 && at + L2_WORDS + 28 * $cq < $steps * 8 {
                    // SAFETY: a prefetch hint at the line chunk cq of the next burst starts, inside the two rows of the checked planes.
                    unsafe {
                        l2_line(src0.add(L2_WORDS + 28 * $cq));
                        l2_line(src1.add(L2_WORDS + 28 * $cq));
                    }
                }
                if $cr < $bc {
                    // SAFETY: acol is a live column whose aligned chunk of step s is in the plane;
                    // cr < bc <= 64 and cq < 4 put the destination, this thread's own aligned
                    // four-word chunk, inside row cr of stage st of B, read by no other thread
                    // before the barrier after the wait that completes it.
                    unsafe {
                        cuda_device::async_copy::cp_async_cg_16(
                            $bp.add(st * B_STAGE + chunk($cr, $cq)),
                            $aq.as_ptr().add($acol * $steps * 8 + at),
                        )
                    };
                }
            }
            nvfp4_scale_copy!($scales, $full, (s, st), ($steps, $sr, $half, $l2), $sp);
        }
        // SAFETY: commits only this thread's copies of the step as one group.
        unsafe { cuda_device::async_copy::cp_async_commit_group() };
    }};
}

/// The K walk both native kernels share, over [`STAGES`] shared stages of
/// [`TILE_ROWS`] weight rows and 64 activation rows, [`HALVES`] 64-value
/// halves a step: each thread copies its code chunks `$codes` and scale words
/// `$scales` two steps ahead ([`nvfp4_copy`]), the activation codes of the
/// first `$bc <= 64` rows alone. The MMA reads both operands' codes as stored: a weight keeps values
/// `i` and `i + 8` of a 16-value block in byte `i`, and the activation planes
/// hold theirs in the same order ([`nvfp4_pack_q8`]), so each block's products
/// pair the same values under one scale pair. Then `$body`
/// reads each live half `$h` of the stage, in K order: its codes through
/// `$wp` and `$bp` at [`chunk`] `2 * $h` and `2 * $h + 1`, the activation's
/// in its first `$bc` rows, its scale words through `$sp`. Every thread of the block runs it, `$steps` 64-value
/// steps in all. `$full` (a literal) says `$steps` is even, so every step has
/// both halves and none of the walk's half checks remain.
macro_rules! nvfp4_walk {
    (
        $full:literal,
        $codes:tt,
        $scales:tt,
        ($steps:ident, $sr:ident, $half:ident, $bc:expr, $l2:literal),
        ($wp:ident, $bp:ident, $sp:ident, $h:ident),
        $body:block
    ) => {{
        nvfp4_copy!(
            $full,
            (0, 0),
            $codes,
            $scales,
            ($steps, $sr, $half, $bc, $l2),
            ($wp, $bp, $sp)
        );
        nvfp4_copy!(
            $full,
            (1, 1),
            $codes,
            $scales,
            ($steps, $sr, $half, $bc, $l2),
            ($wp, $bp, $sp)
        );
        // The stage this step reads, and the one its copies of step + 2 fill.
        let (mut st, mut fill) = (0, 2);
        let mut step = 0;
        while HALVES * step < $steps {
            let halves = if $full {
                HALVES
            } else {
                ($steps - HALVES * step).min(HALVES)
            };
            // SAFETY: each step commits one group, so the newest is step + 1's and waiting for all
            // but one completes this thread's copies of this step.
            unsafe { cuda_device::async_copy::cp_async_wait_group(1) };
            // SAFETY: st < STAGES, so stage st starts inside the STAGES·W_STAGE words of W.
            let ws = unsafe { $wp.add(st * W_STAGE) };
            // SAFETY: st < STAGES, so stage st starts inside the STAGES·B_STAGE words of B.
            let bs = unsafe { $bp.add(st * B_STAGE) };
            // SAFETY: st < STAGES, so stage st starts inside the STAGES·S_STAGE words of S.
            let ss = unsafe { $sp.add(st * S_STAGE) };
            // Publishes the stage and tells that every thread is done with step - 1's, which the
            // copies of step + 2 refill.
            thread::sync_threads();
            nvfp4_copy!(
                $full,
                (step + 2, fill),
                $codes,
                $scales,
                ($steps, $sr, $half, $bc, $l2),
                ($wp, $bp, $sp)
            );
            let ($wp, $bp) = (ws, bs);
            for $h in 0..HALVES {
                ::cuda_device::thread::__unroll_config::<0>();
                if $h < halves {
                    // SAFETY: h < halves <= HALVES, so half h's S_HALF scale words lie inside the
                    // S_STAGE words of stage st of S.
                    let $sp = unsafe { ss.add($h * S_HALF) };
                    $body
                }
            }
            st = if st + 1 == STAGES { 0 } else { st + 1 };
            fill = if fill + 1 == STAGES { 0 } else { fill + 1 };
            step += 1;
        }
    }};
}

/// The activation rows a walk over a tile's first `live` fragments copies:
/// the fragment pairs that hold them, which `b_pair` loads.
#[inline(always)]
const fn live_rows(live: usize) -> usize {
    16 * live.div_ceil(2)
}

/// Column `c` of the route tile at `cols[start..start + len]`, clamped to its
/// last live column: the column's slot and the activation column it reads
/// (the slot over `slot_div`).
#[inline(always)]
fn tile_column(
    cols: &[u32],
    (start, len): (usize, usize),
    slot_div: u32,
    c: usize,
) -> (usize, usize) {
    let source = cols[start + c.min(len - 1)] as usize;
    let col = if slot_div == 1 {
        source
    } else {
        source / slot_div as usize
    };
    (source, col)
}

/// A local `$walk!(true, live)` over a route tile of `$len` columns: its first
/// `live` 8-column fragments, the fewest of 1, 2, 4, 6 or 8 that hold its
/// columns, a literal in each arm, so the walk keeps no fragment check.
macro_rules! live_walk {
    ($len:expr, $walk:ident) => {
        match $len {
            0..=8 => $walk!(true, 1),
            9..=16 => $walk!(true, 2),
            17..=32 => $walk!(true, 4),
            33..=48 => $walk!(true, 6),
            _ => $walk!(true, 8),
        }
    };
}

/// An MXFP8 weight's planes, staged as stored for the native W8A8 tile. Its
/// units are E4M3 value pairs, so a 16-byte piece copies sixteen values as a
/// BF16 weight's words are copied; the exact owner decodes them as
/// [`ByteRows`] does.
#[derive(Clone, Copy)]
struct Mxfp8Rows<'a> {
    qs: &'a [u32],
    e: &'a [u32],
}

impl TileRows for Mxfp8Rows<'_> {
    #[inline(always)]
    unsafe fn stage(self, dst: *mut f32, at: usize) {
        // SAFETY: this fn's contract is ByteRows::stage's over the same planes.
        unsafe { ByteRows::<Mxfp8Bytes>::new(self.qs, self.e).stage(dst, at) };
    }
}

/// The scale word a piece checks when it does not start its row's 64-unit
/// span: every byte in range.
const UE8M0_FITS: u32 = UE8M0_ONES;

/// Four UE8M0 scales of one.
const UE8M0_ONES: u32 = 0x7f7f_7f7f;

/// Whether every UE8M0 byte of `word` keeps each nonzero E4M3 value it
/// scales normal and at most `2^47` ([`mma_fits`]): 10 to 165.
#[inline(always)]
fn ue8m0_fits(word: u32) -> bool {
    (word & 255).wrapping_sub(10) <= 155
        && ((word >> 8) & 255).wrapping_sub(10) <= 155
        && ((word >> 16) & 255).wrapping_sub(10) <= 155
        && (word >> 24).wrapping_sub(10) <= 155
}

impl MmaRows for Mxfp8Rows<'_> {
    /// The scale word of the row's 64-unit span a piece starts, which
    /// [`Self::land`] checks; [`UE8M0_FITS`] for the other pieces.
    type Piece = u32;
    const SCALED: bool = true;

    #[inline(always)]
    unsafe fn fetch(self, dst: *mut u32, at: usize) -> u32 {
        // SAFETY: units at .. at + 8 are words at / 2 .. at / 2 + 4 of the
        // value plane, laid out as a BF16 weight's (this fn's contract).
        unsafe { Bf16Rows(self.qs).fetch(dst, at) };
        if at.is_multiple_of(64) {
            // SAFETY: the span starts inside the weight's rows.
            unsafe { self.scale_word(at) }
        } else {
            UE8M0_FITS
        }
    }

    #[inline(always)]
    unsafe fn land(word: u32, _: *mut u32, _: usize) -> bool {
        ue8m0_fits(word)
    }

    #[inline(always)]
    unsafe fn landed_fits(_: *const u32) -> bool {
        true
    }

    #[inline(always)]
    unsafe fn scale_word(self, at: usize) -> u32 {
        // SAFETY: a row of K values holds K / 128 scale words, the 64-unit
        // span at / 64's among them (this fn's contract).
        unsafe { *self.e.get_unchecked(at / 64) }
    }

    #[inline(always)]
    unsafe fn mma(
        acc: [f32; 4],
        a: [u32; 4],
        b: [u32; 2],
        sa: u32,
        sb: u32,
        ta: usize,
        tb: usize,
    ) -> [f32; 4] {
        let (d0, d1, d2, d3): (f32, f32, f32, f32);
        // The selectors are immediates: one instruction a pair of quad lanes,
        // `ta` and `tb` constants where the tile unrolls its calls.
        macro_rules! selected {
            ($($sel:pat => $ta:literal $tb:literal),*) => {
                match (ta & 1, tb & 3) {
                    // SAFETY: every lane of the converged warp executes this
                    // register-only instruction (this fn's contract).
                    $($sel => unsafe {
                        ptx_asm!(
                            "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, %14, {0,%16}, %15, {0,%17};",
                            out("=f") d0, out("=f") d1, out("=f") d2, out("=f") d3,
                            in("r") a[0], in("r") a[1], in("r") a[2], in("r") a[3],
                            in("r") b[0], in("r") b[1],
                            in("f") acc[0], in("f") acc[1], in("f") acc[2], in("f") acc[3],
                            in("r") sa, in("r") sb, in("C") $ta, in("C") $tb,
                        );
                    },)*
                }
            };
        }
        selected!(
            (0, 0) => b"0\0" b"0\0", (0, 1) => b"0\0" b"1\0", (0, 2) => b"0\0" b"2\0", (0, 3) => b"0\0" b"3\0",
            (1, 0) => b"1\0" b"0\0", (1, 1) => b"1\0" b"1\0", (1, 2) => b"1\0" b"2\0", _ => b"1\0" b"3\0"
        );
        [d0, d1, d2, d3]
    }
}

/// An MXFP6 weight's planes (`crate::mxfp6`) for the tile [`Mxfp8Rows`]
/// feeds: a 16-byte piece is loaded packed before a step's products and stored
/// unpacked after them, so the products read MXFP8's bytes.
#[derive(Clone, Copy)]
struct Mxfp6Rows<'a> {
    qs: &'a [u32],
    e: &'a [u32],
}

impl TileRows for Mxfp6Rows<'_> {
    #[inline(always)]
    unsafe fn stage(self, dst: *mut f32, at: usize) {
        // SAFETY: this fn's contract is ByteRows::stage's over the same planes.
        unsafe { ByteRows::<Mxfp6Bytes>::new(self.qs, self.e).stage(dst, at) };
    }
}

impl MmaRows for Mxfp6Rows<'_> {
    /// The piece's words of its own plane, or of all three where the free bits
    /// hold it, and the scale word [`Mxfp8Rows`]' piece holds.
    type Piece = ([[u32; 4]; 3], u32);
    const COPIED: bool = false;
    const SCALED: bool = true;

    #[inline(always)]
    unsafe fn fetch(self, _: *mut u32, at: usize) -> ([[u32; 4]; 3], u32) {
        let (word, plane) = mxfp6::word_at(at / 2);
        let load = |p: usize| {
            // SAFETY: units at .. at + 8 are code words at / 2 .. at / 2 + 4,
            // inside the rows (this fn's contract), so words `word .. word + 4`
            // of each plane of their group are; `word` is a multiple of 4 and
            // the launcher checks the plane's 16-byte base.
            unsafe { (*self.qs.as_ptr().add(word + 32 * p).cast::<U32x4>()).0 }
        };
        let w = if plane < 3 {
            [load(plane), [0; 4], [0; 4]]
        } else {
            [load(0), load(1), load(2)]
        };
        let scale = if at.is_multiple_of(64) {
            // SAFETY: the span starts inside the weight's rows.
            unsafe { self.scale_word(at) }
        } else {
            UE8M0_FITS
        };
        (w, scale)
    }

    #[inline(always)]
    unsafe fn land((w, scale): ([[u32; 4]; 3], u32), dst: *mut u32, at: usize) -> bool {
        let [a, b, c] = w;
        let codes = if mxfp6::word_at(at / 2).1 < 3 {
            [
                mxfp6::own(a[0]),
                mxfp6::own(a[1]),
                mxfp6::own(a[2]),
                mxfp6::own(a[3]),
            ]
        } else {
            [
                mxfp6::fourth(a[0], b[0], c[0]),
                mxfp6::fourth(a[1], b[1], c[1]),
                mxfp6::fourth(a[2], b[2], c[2]),
                mxfp6::fourth(a[3], b[3], c[3]),
            ]
        };
        // SAFETY: dst is this fetch's own aligned 16 bytes (this fn's contract).
        unsafe { *dst.cast::<U32x4>() = U32x4(codes) };
        ue8m0_fits(scale)
    }

    #[inline(always)]
    unsafe fn landed_fits(_: *const u32) -> bool {
        true
    }

    #[inline(always)]
    unsafe fn scale_word(self, at: usize) -> u32 {
        // SAFETY: the scale planes are laid out alike (this fn's contract).
        unsafe { *self.e.get_unchecked(at / 64) }
    }

    #[inline(always)]
    unsafe fn mma(
        acc: [f32; 4],
        a: [u32; 4],
        b: [u32; 2],
        sa: u32,
        sb: u32,
        ta: usize,
        tb: usize,
    ) -> [f32; 4] {
        // SAFETY: this fn's contract: the two weights stage the same units.
        unsafe { Mxfp8Rows::mma(acc, a, b, sa, sb, ta, tb) }
    }
}

/// An FP8_B128 weight whose rows hold one scale each ([`E4m3Scales::Fp8Rows`]),
/// staged as [`Mxfp8Rows`]: its values take the unit block scale in the
/// products, and [`Self::gain`] multiplies the row's sums. The exact owner
/// decodes the planes with their own scales.
#[derive(Clone, Copy)]
struct Fp8Rows<'a> {
    qs: &'a [u32],
    e: &'a [u32],
}

impl Fp8Rows<'_> {
    /// The scale of row `r`, the one every block of its `k` values holds.
    ///
    /// # Safety
    /// `r` is a row of the weight and `e` holds `k / 128` scales a row.
    #[inline(always)]
    unsafe fn gain(self, r: usize, k: usize) -> f32 {
        // SAFETY: the row's first scale lies inside e (this fn's contract).
        f32::from_bits(unsafe { *self.e.get_unchecked(r * (k / 128)) })
    }
}

impl TileRows for Fp8Rows<'_> {
    #[inline(always)]
    unsafe fn stage(self, dst: *mut f32, at: usize) {
        // SAFETY: this fn's contract is ByteRows::stage's over the same planes.
        unsafe { ByteRows::<Fp8B128Bytes>::new(self.qs, self.e).stage(dst, at) };
    }
}

impl MmaRows for Fp8Rows<'_> {
    type Piece = ();
    const SCALED: bool = true;

    #[inline(always)]
    unsafe fn fetch(self, dst: *mut u32, at: usize) {
        // SAFETY: the value plane is laid out as a BF16 weight's words (this
        // fn's contract, as Mxfp8Rows::fetch's).
        unsafe { Bf16Rows(self.qs).fetch(dst, at) };
    }

    #[inline(always)]
    unsafe fn landed_fits(_: *const u32) -> bool {
        true
    }

    #[inline(always)]
    unsafe fn scale_word(self, _: usize) -> u32 {
        UE8M0_ONES
    }

    #[inline(always)]
    unsafe fn mma(
        acc: [f32; 4],
        a: [u32; 4],
        b: [u32; 2],
        sa: u32,
        sb: u32,
        ta: usize,
        tb: usize,
    ) -> [f32; 4] {
        // SAFETY: this fn's contract: the two weights stage the same units.
        unsafe { Mxfp8Rows::mma(acc, a, b, sa, sb, ta, tb) }
    }
}

/// The activations' MXFP8 form (`mxfp8_cols_body`): the E4M3 value pairs
/// staged as [`Bf16Cols`]' words are, with its refusal words and the f32
/// columns the replay reads, and the UE8M0 scale words, `K / 128` a column.
#[derive(Clone, Copy)]
struct Mxfp8Cols<'a> {
    pairs: Bf16Cols<'a>,
    e: &'a [u32],
}

impl<'a> MmaCols for Mxfp8Cols<'a> {
    type Piece = ();
    type Exact = F32Rows<'a>;
    const SCALED: bool = true;

    #[inline(always)]
    fn exact(&self) -> F32Rows<'a> {
        self.pairs.exact()
    }

    #[inline(always)]
    unsafe fn refused(self, c: usize) -> bool {
        // SAFETY: this fn's contract.
        unsafe { self.pairs.refused(c) }
    }

    #[inline(always)]
    unsafe fn fetch(self, dst: *mut u32, at: usize) {
        // SAFETY: this fn's contract, over the pairs' words.
        unsafe { self.pairs.fetch(dst, at) };
    }

    #[inline(always)]
    unsafe fn land(_: (), _: *mut u32) -> bool {
        true
    }

    #[inline(always)]
    unsafe fn scale_word(self, at: usize) -> u32 {
        // SAFETY: a column of K values holds K / 128 scale words, the 64-unit
        // span at / 64's among them (this fn's contract).
        unsafe { *self.e.get_unchecked(at / 64) }
    }
}

/// A 32-value block's UE8M0 scale byte for its largest magnitude `amax`,
/// `ceil(log2(amax / 448))` biased and clamped to 1..=254, and the inverse
/// scale its values are multiplied by before E4M3 rounding.
#[inline(always)]
pub(super) fn ue8m0_block(amax: f32) -> (u32, f32) {
    let bits = (amax * (1.0 / 448.0)).to_bits();
    let exp = ((bits >> 23) + u32::from(bits & 0x7f_ffff != 0)).clamp(1, 254);
    (exp, f32::from_bits((254 - exp) << 23))
}

/// [`Mxfp8Cols`]' planes of an epilogue's output columns ([`OutForm`]), with
/// `mxfp8_cols_body`'s bits: each 32-value block's E4M3 words and its scale
/// byte, and each column's refusal word, zero before the launch and ORed by
/// its pieces.
#[derive(Clone, Copy)]
struct Mxfp8Out {
    qs: *mut u32,
    e: *mut u32,
    refused: *mut u32,
}

impl Mxfp8Out {
    /// Writes the E4M3 words of the 32-value block from value `at` (a
    /// multiple of 32) that lane `l`'s `v` is value `at + l` of, lane 4q's
    /// word values 4q .. 4q + 3 as `mxfp8_cols_body`'s lane q writes them;
    /// the block's UE8M0 exponent, the same in every lane.
    ///
    /// # Safety
    ///
    /// The whole warp calls converged, and the block's 8 words lie inside the
    /// form.
    #[inline(always)]
    unsafe fn block(self, v: f32, at: usize) -> u32 {
        use cuda_device::convert::cvt_rn_satfinite_e4m3x2_f32;
        let lane = warp::lane_id() as usize;
        let mut amax = v.abs();
        amax = amax.max(warp::shuffle_xor_f32(amax, 1));
        amax = amax.max(warp::shuffle_xor_f32(amax, 2));
        amax = amax.max(warp::shuffle_xor_f32(amax, 4));
        amax = amax.max(warp::shuffle_xor_f32(amax, 8));
        amax = amax.max(warp::shuffle_xor_f32(amax, 16));
        let (exp, inv) = ue8m0_block(amax);
        let scaled = v * inv;
        let pair = u32::from(cvt_rn_satfinite_e4m3x2_f32(
            scaled,
            warp::shuffle_xor_f32(scaled, 1),
        ));
        let word = pair | (warp::shuffle_xor(pair, 2) << 16);
        if lane.is_multiple_of(4) {
            // SAFETY: word (at + lane) / 4 is this lane's own (this fn's
            // contract).
            unsafe { *self.qs.add((at + lane) / 4) = word };
        }
        exp
    }
}

impl OutForm for Mxfp8Out {
    const WRITES: bool = true;

    #[inline(always)]
    #[allow(clippy::needless_range_loop, reason = "indexed CUDA-unrolled arrays")]
    unsafe fn store<const N: usize>(self, v: [f32; N], c: usize, row0: usize, k: usize) {
        const { assert!(N == 1 || N == 4) };
        let at = c * k + row0;
        let mut fits = true;
        let mut scales = 0u32;
        for b in 0..N {
            thread::__unroll_config::<0>();
            fits &= mma_fits(v[b]);
            // SAFETY: block b lies inside column c's values (this fn's
            // contract).
            scales |= unsafe { self.block(v[b], at + 32 * b) } << (8 * b);
        }
        if warp::lane_id() == 0 {
            if N == 1 {
                // SAFETY: byte at / 32 is the block's byte of its scale word,
                // inside the form's scale words; lane 0 of this warp is its
                // only writer.
                unsafe { *self.e.cast::<u8>().add(at / 32) = scales as u8 };
            } else {
                // SAFETY: word at / 128 is the head's scale word inside the
                // form's scale words; lane 0 of this warp is its only writer.
                unsafe { *self.e.add(at / 128) = scales };
            }
        }
        // SAFETY: c is a live column the form holds (this fn's contract).
        unsafe { refuse_or(self.refused, c, fits) };
    }
}

/// The first `n` columns of `k` f32 values (`k` a multiple of 128) as
/// [`Mxfp8Cols`]' planes: each 32-value block's scale exponent
/// `ceil(log2(amax / 448))` as a UE8M0 byte, the block's values over that
/// scale as E4M3 rounded to nearest even and saturated, and each column's
/// refusal word ([`mma_fits`]). A warp walks its column 128 values at a
/// time, eight lanes a block.
///
/// # Safety
///
/// x holds n aligned K-value columns, qs n·K/4 words, e n·K/128 and
/// refused n.
#[inline(always)]
unsafe fn mxfp8_cols_body(
    x: &[f32],
    k: u32,
    n: u32,
    qs: &mut DisjointSlice<u32>,
    e: &mut DisjointSlice<u32>,
    refused: &mut DisjointSlice<u32>,
) {
    use cuda_device::convert::cvt_rn_satfinite_e4m3x2_f32;
    let (k, n) = (k as usize, n as usize);
    let c = form_col();
    let lane = warp::lane_id() as usize;
    let mut fits = true;
    if c < n {
        let mut span = 0;
        while span < k / 128 {
            let at = c * k + 128 * span + 4 * lane;
            // SAFETY: values at .. at + 4 lie in column c of x, 16-byte
            // aligned (this fn's contract).
            let v = unsafe { (*x.as_ptr().add(at).cast::<F32x4>()).0 };
            fits &= mma_fits(v[0]) & mma_fits(v[1]) & mma_fits(v[2]) & mma_fits(v[3]);
            let mut amax = v[0].abs().max(v[1].abs()).max(v[2].abs()).max(v[3].abs());
            amax = amax.max(warp::shuffle_xor_f32(amax, 1));
            amax = amax.max(warp::shuffle_xor_f32(amax, 2));
            amax = amax.max(warp::shuffle_xor_f32(amax, 4));
            let (exp, inv) = ue8m0_block(amax);
            let lo = u32::from(cvt_rn_satfinite_e4m3x2_f32(v[0] * inv, v[1] * inv));
            let hi = u32::from(cvt_rn_satfinite_e4m3x2_f32(v[2] * inv, v[3] * inv));
            // SAFETY: word at / 4 is this lane's own.
            unsafe { *qs.get_unchecked_mut(at / 4) = lo | (hi << 16) };
            // Lanes 0, 8, 16 and 24 hold the span's four block scales.
            let word = warp::shuffle(exp, 0)
                | (warp::shuffle(exp, 8) << 8)
                | (warp::shuffle(exp, 16) << 16)
                | (warp::shuffle(exp, 24) << 24);
            if lane == 0 {
                // SAFETY: lane 0 of column c's warp is the span's only writer.
                unsafe { *e.get_unchecked_mut(at / 128) = word };
            }
            span += 1;
        }
    }
    // SAFETY: c is this warp's column (this fn's contract).
    unsafe { store_refused(refused, c, n, fits) };
}

/// Fragments `n` and `n + 1` of half `h` of an activation stage `bp`, one
/// `ldmatrix` of four eight-row sets: lanes `8i .. 8i + 8` address
/// fragment `n + i / 2`'s chunk `2h + i % 2`, the sets the MMA's two
/// registers take.
///
/// # Safety
/// Every lane of the warp calls it; `bp` is an activation stage after the
/// barrier that publishes it, fragment `n + 1` among its rows and `h < HALVES`.
#[inline(always)]
pub(super) unsafe fn b_pair(bp: *mut u32, n: usize, h: usize, lane: usize) -> [[u32; 2]; 2] {
    let at = chunk(
        (n + (lane >> 4)) * 8 + (lane & 7),
        2 * h + ((lane >> 3) & 1),
    );
    // SAFETY: rows (n + lane / 16) * 8 + lane % 8 of the stage, at an aligned chunk of half h,
    // each set eight aligned rows (this fn's contract).
    let r = unsafe {
        ldmatrix_x4_shared_u32(cvta_generic_to_shared_u32(
            bp.add(at).cast_const().cast::<u8>(),
        ))
    };
    [[r[0], r[1]], [r[2], r[3]]]
}

/// Steps a lane of [`lift_column`] keeps in flight, in quads.
const LIFT_AHEAD: usize = 4;

/// A column's steps moved into its own frame by a quad of lanes: the
/// largest of its frames `fp`, returned, then each step's scale bytes `ep`
/// lowered by its distance below it, or all 0 where the column is refused.
/// Lane `sb` holds quads `sb, sb + 4, ..` of the column's `quads`.
///
/// # Safety
/// The four lanes `4i .. 4i + 4` call it together with `sb` their lane in
/// the quad; `fp` and `ep` address `4 * quads` live words, 16-byte
/// aligned, that no other thread touches.
#[inline(always)]
pub(super) unsafe fn lift_column(
    (fp, ep): (*mut u32, *mut u32),
    (sb, quads): (usize, usize),
) -> i32 {
    let mut top = FRAME_NONE;
    // Every lane makes the same passes, so the quad is whole at the shuffles.
    let mut j = 0;
    while j < quads {
        // The loads of LIFT_AHEAD quads are issued before the first is read; past the
        // column's end they read its first quad again, which moves no maximum.
        let mut f = [[0u32; 4]; LIFT_AHEAD];
        for i in 0..LIFT_AHEAD {
            ::cuda_device::thread::__unroll_config::<0>();
            let at = j + 4 * i + sb;
            // SAFETY: a quad below `quads` of the column's frames.
            f[i] = unsafe { load_gpu_x4(fp.add(4 * if at < quads { at } else { 0 })) };
        }
        for i in 0..LIFT_AHEAD {
            ::cuda_device::thread::__unroll_config::<0>();
            top = top
                .max(f[i][0] as i32)
                .max(f[i][1] as i32)
                .max(f[i][2] as i32)
                .max(f[i][3] as i32);
        }
        j += 4 * LIFT_AHEAD;
    }
    top = top.max(warp::shuffle_xor(top as u32, 1) as i32);
    top = top.max(warp::shuffle_xor(top as u32, 2) as i32);
    j = sb;
    while j < quads {
        // SAFETY: a quad below `quads` of the column's frames, which no thread writes now.
        let f = unsafe { load_gpu_x4(fp.add(4 * j)) };
        // SAFETY: the same quad of its scale words.
        let w = unsafe { load_gpu_x4(ep.add(4 * j)) };
        let mut out = [0u32; 4];
        for i in 0..4 {
            ::cuda_device::thread::__unroll_config::<0>();
            let fi = f[i] as i32;
            out[i] = if top == FRAME_REFUSED {
                0
            } else if fi == FRAME_NONE || fi == top {
                w[i]
            } else {
                shift_scales(w[i], top - fi)
            };
        }
        // SAFETY: this lane's own aligned quad of the scale words.
        unsafe {
            *ep.add(4 * j).cast::<cuda_device::vector::U32x4>() = cuda_device::vector::U32x4(out);
        }
        j += 4;
    }
    top
}

/// A product block's shared weight, activation and scale stages and its
/// column words ([`TileColumns`]), as raw pointers.
macro_rules! product_stages {
    () => {{
        static mut W: cuda_device::SharedArray<u32, { STAGES * W_STAGE }, 16> =
            cuda_device::SharedArray::UNINIT;
        static mut B: cuda_device::SharedArray<u32, { STAGES * B_STAGE }, 16> =
            cuda_device::SharedArray::UNINIT;
        static mut S: cuda_device::SharedArray<u32, { STAGES * S_STAGE }, 16> =
            cuda_device::SharedArray::UNINIT;
        static mut C: cuda_device::SharedArray<u32, COLUMN_WORDS, 16> =
            cuda_device::SharedArray::UNINIT;
        // SAFETY: W is this block's shared weight allocation.
        let wp = unsafe { cuda_device::SharedArray::as_raw_mut_ptr(&raw mut W) };
        // SAFETY: B is this block's shared activation allocation.
        let bp = unsafe { cuda_device::SharedArray::as_raw_mut_ptr(&raw mut B) };
        // SAFETY: S is this block's shared scale allocation.
        let sp = unsafe { cuda_device::SharedArray::as_raw_mut_ptr(&raw mut S) };
        // SAFETY: C is this block's shared column allocation.
        let cp = unsafe { cuda_device::SharedArray::as_raw_mut_ptr(&raw mut C) };
        (wp, bp, sp, cp)
    }};
}

#[cuda_module]
mod native {
    use super::*;

    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared_range = (168, 38112))]
    pub fn swiglu_nvfp4_32(
        g: &[f32],
        u: &[f32],
        code: u32,
        limit: f32,
        k: u32,
        write_q8: bool,
        q: DisjointSlice<u32>,
        d: DisjointSlice<f32>,
        sums: DisjointSlice<i32>,
        out: DisjointSlice<u32>,
        scales: DisjointSlice<u32>,
        global: DisjointSlice<f32>,
        fault: crate::fault::FaultSink,
    ) {
        fused_swiglu(
            g, u, code, limit, k, write_q8, 8, q, d, sums, out, scales, global, fault,
        );
    }

    /// `swiglu_nvfp4_32` with a 768-thread block a column: the few columns of a decode or verify batch leave most of the card idle
    /// under 256-thread blocks, whose loops over the column's K are the launch's wall.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(768, 1)]
    #[launch_contract(domain = 1, block = (768, 1, 1), dynamic_shared_range = (168, 38112))]
    pub fn swiglu_nvfp4_32_wide(
        g: &[f32],
        u: &[f32],
        code: u32,
        limit: f32,
        k: u32,
        write_q8: bool,
        q: DisjointSlice<u32>,
        d: DisjointSlice<f32>,
        sums: DisjointSlice<i32>,
        out: DisjointSlice<u32>,
        scales: DisjointSlice<u32>,
        global: DisjointSlice<f32>,
        fault: crate::fault::FaultSink,
    ) {
        fused_swiglu(
            g, u, code, limit, k, write_q8, 24, q, d, sums, out, scales, global, fault,
        );
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared_range = (168, 38112))]
    pub fn swiglu_nvfp4_32_sel(
        g: &[f32],
        u: &[f32],
        sel: &[u32],
        n_card: u32,
        code: u32,
        limit: f32,
        k: u32,
        q: DisjointSlice<u32>,
        d: DisjointSlice<f32>,
        sums: DisjointSlice<i32>,
        out: DisjointSlice<u32>,
        scales: DisjointSlice<u32>,
        global: DisjointSlice<f32>,
        fault: crate::fault::FaultSink,
    ) {
        let place = sel[thread::blockIdx_x() as usize];
        if place == crate::hybrid::HOST {
            return;
        }
        if place >= n_card {
            if thread::threadIdx_x() == 0 {
                fault.raise(crate::FaultSite::ExpertId);
            }
            return;
        }
        fused_swiglu(
            g, u, code, limit, k, true, 8, q, d, sums, out, scales, global, fault,
        );
    }

    /// A sub-layer's gated residual join, the next sub-layer's RMS norm and its quantizer in one launch, a row a block, the
    /// row held in shared memory between them: `y` is `elem`'s `gated_join` of the branch and the stream, and the planes
    /// are [`swiglu_nvfp4_32`]'s of `rms_norm`'s row of `y`, each bit for bit (one sum of squares, tree, root and order of
    /// roundings). The normed row itself is written nowhere.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared_range = (256, 28672))]
    pub fn gated_join_rms_nvfp4_32(
        branch: &[f32],
        gain: &[f32],
        stream: &[f32],
        scale: &[f32],
        join_eps: f32,
        next_gain: &[f32],
        norm_eps: f32,
        k: u32,
        write_q8: bool,
        mut y: DisjointSlice<f32>,
        mut q: DisjointSlice<u32>,
        mut d: DisjointSlice<f32>,
        mut sums: DisjointSlice<i32>,
        mut out: DisjointSlice<u32>,
        mut scales: DisjointSlice<u32>,
        mut global: DisjointSlice<f32>,
        fault: crate::fault::FaultSink,
    ) {
        static mut WSUM: SharedArray<f32, RMS_WARPS> = SharedArray::UNINIT;

        let col = thread::blockIdx_x() as usize;
        let tid = thread::threadIdx_x() as usize;
        let k = k as usize;
        let base = col * k;
        let quads = k / 4;
        // SAFETY: WSUM is this block's own shared allocation; every access is below RMS_WARPS and ordered by a barrier.
        let ws = unsafe { SharedArray::as_raw_mut_ptr(&raw mut WSUM) };
        let row = cuda_device::DynamicSharedArray::<f32, 16>::get();
        let mut i = tid;
        while i < quads {
            // SAFETY: i < k / 4: the quad is in the branch's checked row `col` and in the block's shared row, both 16-byte
            // aligned (the host's checks; k is a multiple of 64).
            unsafe {
                *row.add(4 * i).cast::<F32x4>() =
                    *branch.as_ptr().add(base + 4 * i).cast::<F32x4>();
            }
            i += RMS_THREADS;
        }
        thread::sync_threads();
        // SAFETY: the shared row holds the branch's k values past the barrier.
        let root = unsafe { row_root((row, ws), k, join_eps, fault) };
        i = tid;
        while i < quads {
            // SAFETY: i < k / 4: this thread's quad of the checked rows and of the shared row, all 16-byte aligned; no
            // other thread reads the shared quad before the next barrier (`row_root` ends past one).
            unsafe {
                let at = base + 4 * i;
                let g = (*gain.as_ptr().add(4 * i).cast::<F32x4>()).0;
                let s = (*stream.as_ptr().add(at).cast::<F32x4>()).0;
                let c = (*scale.as_ptr().add(4 * i).cast::<F32x4>()).0;
                let b = (*row.add(4 * i).cast::<F32x4>()).0;
                let v = [
                    gated_value(b[0], root, g[0], s[0], c[0]),
                    gated_value(b[1], root, g[1], s[1], c[1]),
                    gated_value(b[2], root, g[2], s[2], c[2]),
                    gated_value(b[3], root, g[3], s[3], c[3]),
                ];
                *y.get_unchecked_mut(at) = v[0];
                *y.get_unchecked_mut(at + 1) = v[1];
                *y.get_unchecked_mut(at + 2) = v[2];
                *y.get_unchecked_mut(at + 3) = v[3];
                *row.add(4 * i).cast::<F32x4>() = F32x4(v);
            }
            i += RMS_THREADS;
        }
        thread::sync_threads();
        // SAFETY: the shared row holds the joined row's k values past the barrier.
        let root = unsafe { row_root((row, ws), k, norm_eps, fault) };
        let stage = NormColumn {
            row,
            gain: next_gain,
            root,
            tops: ws.cast::<u32>(),
        };
        // SAFETY: a block of 256 threads; the shared row is the block's, read by its sum before `row_root`'s barrier; the
        // planes are the host's checked ones.
        unsafe {
            quant_column(
                stage,
                (col, k),
                (write_q8, RMS_WARPS),
                (&mut q, &mut d, &mut sums),
                (&mut out, &mut scales, &mut global),
                fault,
            );
        }
    }

    /// `rms_norm`'s root of the block's shared row of `k` values: thread `tid` sums the squares of values `tid`,
    /// `tid + RMS_THREADS`, … in that order, then the warp's butterfly and the warp tree.
    ///
    /// # Safety
    /// The block's [`RMS_THREADS`] threads call it together, past the barrier that published `row`'s `k` values; `ws` is
    /// the block's [`RMS_WARPS`] words, in use by nothing else until it returns, past a barrier.
    #[inline(always)]
    unsafe fn row_root(
        (row, ws): (*const f32, *mut f32),
        k: usize,
        eps: f32,
        fault: crate::fault::FaultSink,
    ) -> f32 {
        let tid = thread::threadIdx_x() as usize;
        let mut acc = 0.0f32;
        let mut i = tid;
        while i < k {
            // SAFETY: i < k (this fn's contract).
            let v = unsafe { *row.add(i) };
            acc += v * v;
            i += RMS_THREADS;
        }
        let part = warp::reduce_sum_f32(acc);
        if warp::lane_id() == 0 {
            // SAFETY: tid / 32 < RMS_WARPS; one lane a warp writes its slot.
            unsafe { *ws.add(tid / 32) = part };
        }
        thread::sync_threads();
        // SAFETY: every slot was written before the barrier.
        let sums = unsafe {
            [
                *ws.add(0),
                *ws.add(1),
                *ws.add(2),
                *ws.add(3),
                *ws.add(4),
                *ws.add(5),
                *ws.add(6),
                *ws.add(7),
            ]
        };
        let root = rms_scale_checked(rms_warp_tree(sums), k as u32, eps, fault, tid == 0);
        thread::sync_threads();
        root
    }

    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    pub fn quantize_nvfp4_32(
        q: &[u32],
        d: &[f32],
        cols: u32,
        steps: u32,
        mut out: DisjointSlice<u32>,
        mut scales: DisjointSlice<u32>,
        mut global: DisjointSlice<f32>,
    ) {
        let col = thread::index_1d().get() / 32;
        if col >= cols as usize {
            return;
        }
        let lane = warp::lane_id() as usize;
        let steps = steps as usize;
        let mut max = 0.0f32;
        let mut block = lane;
        while block < 2 * steps {
            let at = col * 16 * steps + 8 * block;
            let nonzero = q[at]
                | q[at + 1]
                | q[at + 2]
                | q[at + 3]
                | q[at + 4]
                | q[at + 5]
                | q[at + 6]
                | q[at + 7];
            // A refused block's NaN scale makes the column's global scale NaN,
            // so every output of the column reads NaN.
            let dx = d[col * 2 * steps + block];
            if !dx.is_finite() {
                max = f32::INFINITY;
            } else if nonzero != 0 {
                max = max.max(dx);
            }
            block += 32;
        }
        let mut delta = 16;
        while delta > 0 {
            max = max.max(warp::shuffle_xor_f32(max, delta));
            delta /= 2;
        }
        let gs = if !max.is_finite() {
            f32::NAN
        } else if max > 0.0 {
            max * (127.0 / 6.0)
        } else {
            1.0
        };
        if lane == 0 {
            // SAFETY: one block owns this column, below the allocated column count.
            unsafe {
                *global.get_unchecked_mut(col) = gs;
            }
        }
        block = lane;
        while block - lane < 4 * steps {
            let source = block.min(4 * steps - 1);
            let at = col * steps * 16 + source * 4;
            let dx = d[col * 2 * steps + source / 2];
            let words = [q[at], q[at + 1], q[at + 2], q[at + 3]];
            let (packed, scale) = nvfp4_pack_q8(words, dx, gs);
            if block < 4 * steps {
                // SAFETY: this lane owns the live sub-block's first word.
                unsafe {
                    *out.get_unchecked_mut(col * steps * 8 + block * 2) = packed[0];
                }
                // SAFETY: this lane owns the live sub-block's second word.
                unsafe {
                    *out.get_unchecked_mut(col * steps * 8 + block * 2 + 1) = packed[1];
                }
            }
            let mut word = scale << (8 * (lane & 3));
            word |= warp::shuffle_xor(word, 1);
            word |= warp::shuffle_xor(word, 2);
            if block < 4 * steps && lane & 3 == 0 {
                // SAFETY: one lane in each live quad owns its four packed scales.
                unsafe {
                    *scales.get_unchecked_mut(col * steps + block / 4) = word;
                }
            }
            block += 32;
        }
    }

    /// The route tiles' products `y[slot · rows + row]`: block
    /// `tile · row_tiles + rt` walks route tile `tile`'s columns over rows
    /// `rt · TILE_ROWS ..` of its expert, each value the F32 sum of the
    /// block-scaled MMA times the expert's and the column's scales; every row
    /// of a refused slot is NaN.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256, 2)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    pub fn gemm_nvfp4_mma(
        wq: &[u32],
        we: &[u32],
        ws: &[f32],
        aq: &[u32],
        ae: &[u32],
        ag: &[f32],
        cols: &[u32],
        tiles: &[u32],
        ntiles: &[u32],
        rows: u32,
        steps: u32,
        slots: u32,
        slot_div: u32,
        row_tiles: u32,
        mut y: DisjointSlice<f32>,
    ) {
        let (wp, bp, sp, cp) = product_stages!();
        // SAFETY: the launch contract's 256 threads, and the block's own
        // shared stages and column words.
        unsafe {
            product_body::<_, false>(
                (wq, we, ws),
                (aq, ae, ag),
                (cols, tiles, ntiles),
                (rows, steps, slots, slot_div, row_tiles),
                &mut y,
                (wp, bp, sp, cp),
            )
        }
    }

    /// [`gemm_nvfp4_mma`]'s products as BF16, each value its F32 one rounded
    /// to nearest even ([`ProductCell`]); a value past the BF16 range rounds
    /// to an infinity, which the reader's finite check sees.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256, 2)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    pub fn gemm_nvfp4_mma_bf16(
        wq: &[u32],
        we: &[u32],
        ws: &[f32],
        aq: &[u32],
        ae: &[u32],
        ag: &[f32],
        cols: &[u32],
        tiles: &[u32],
        ntiles: &[u32],
        rows: u32,
        steps: u32,
        slots: u32,
        slot_div: u32,
        row_tiles: u32,
        mut y: DisjointSlice<u16>,
    ) {
        let (wp, bp, sp, cp) = product_stages!();
        // SAFETY: the launch contract's 256 threads, and the block's own
        // shared stages and column words.
        unsafe {
            product_body::<_, false>(
                (wq, we, ws),
                (aq, ae, ag),
                (cols, tiles, ntiles),
                (rows, steps, slots, slot_div, row_tiles),
                &mut y,
                (wp, bp, sp, cp),
            )
        }
    }

    /// The two product entries' walk and store, each value
    /// [`ProductCell::of`] its F32 sum. `GROUPS` is the scale probe's.
    ///
    /// # Safety
    /// 256 converged threads of a [`gemm_nvfp4_mma`] launch, `wp`, `bp`, `sp`
    /// and `cp` the block's [`product_stages`] allocations.
    #[allow(
        clippy::too_many_arguments,
        reason = "device body: the entries' arguments (rust-quality R8)"
    )]
    #[inline(always)]
    pub(super) unsafe fn product_body<Y: ProductCell, const GROUPS: bool>(
        (wq, we, ws): (&[u32], &[u32], &[f32]),
        (aq, ae, ag): (&[u32], &[u32], &[f32]),
        (cols, tiles, ntiles): (&[u32], &[u32], &[u32]),
        (rows, steps, slots, slot_div, row_tiles): (u32, u32, u32, u32, u32),
        y: &mut DisjointSlice<Y>,
        (wp, bp, sp, cp): (*mut u32, *mut u32, *mut u32, *mut u32),
    ) {
        let block = thread::blockIdx_x() as usize;
        let tile = block / row_tiles as usize;
        let rt = block % row_tiles as usize;
        let tid = thread::threadIdx_x() as usize;
        let lane = warp::lane_id() as usize;
        let rows = rows as usize;
        let steps = steps as usize;
        if tile == 0 {
            let refused = ntiles[1] as usize;
            let first = slots as usize - refused;
            let mut i = tid;
            while i < refused * TILE_ROWS {
                let row = rt * TILE_ROWS + i % TILE_ROWS;
                if row < rows {
                    // SAFETY: the route's refused slots are disjoint from live tiles; one thread owns this row.
                    unsafe {
                        *y.get_unchecked_mut(cols[first + i / TILE_ROWS] as usize * rows + row) =
                            Y::of(f32::NAN);
                    }
                }
                i += TILE_THREADS as usize;
            }
        }
        if tile >= ntiles[0] as usize {
            return;
        }
        let expert = tiles[2 * tile] as usize;
        let (start, len) = super::super::route::tile_parts(tiles[2 * tile + 1]);
        let (start, len) = (start as usize, len as usize);
        let columns = TileColumns(cp);
        let row = rt * TILE_ROWS + 16 * (tid / 32);
        let g = lane / 4;
        let t = lane & 3;
        let nt = len.div_ceil(8);
        let sr = tid / 2;
        let half = tid & 1;
        let wr = expert * rows + (rt * TILE_ROWS + sr).min(rows - 1);
        let (source, col) = tile_column(cols, (start, len), slot_div, sr);
        // SAFETY: the block's column words, before the walk.
        unsafe { columns.put((sr, half), source, ag, col) };
        // The thread's code chunks: chunk cq of tile rows cr and cr + 64 and of column cr.
        let (cr, cq) = (tid / 4, tid % 4);
        let wr0 = expert * rows + (rt * TILE_ROWS + cr).min(rows - 1);
        let wr1 = expert * rows + (rt * TILE_ROWS + cr + 64).min(rows - 1);
        let acol = tile_column(cols, (start, len), slot_div, cr).1;
        let mut acc = [0.0f32; 32];
        // An even K walk over whole row tiles runs without the walk's and the
        // fragments' checks, over the tile's first `$live` fragments
        // ([`live_walk`]): a dead fragment among them runs over copies of its
        // last live column (`source`), which no store reads.
        macro_rules! walk {
            ($full:literal, $live:literal) => {
                walk!($full, $live, ((we, wr), (ae, col)))
            };
            ($full:literal, $live:literal, $scales:tt) => {
                nvfp4_walk!(
                    $full,
                    ((wq, wr0), (wq, wr1), (aq, acol), cr, cq),
                    $scales,
                    (steps, sr, half, live_rows($live), true),
                    (wp, bp, sp, h),
                    {
                        if $full || row < rows {
                            let r = 16 * (tid / 32) + g;
                            let a_off = chunk(16 * (tid / 32) + (lane & 15), 2 * h + (lane >> 4));
                            // SAFETY: all lanes issue the load; its four sets of eight aligned rows
                            // lie in the live shared stage.
                            let a = unsafe {
                                ldmatrix_x4_shared_u32(cvta_generic_to_shared_u32(
                                    wp.add(a_off).cast_const().cast::<u8>(),
                                ))
                            };
                            // SAFETY: each pair of lanes reads the scale row selected by the MMA layout.
                            let sa = unsafe { *sp.add(r + 8 * (t & 1)) };
                            for q in 0..2 {
                                ::cuda_device::thread::__unroll_config::<0>();
                                if 4 * q >= $live || (!$full && 4 * q >= nt) {
                                    continue;
                                }
                                // SAFETY: q < 2, inside this half's scale words.
                                let sb = unsafe { scale_quad(sp, g, q) };
                                // The quad's fragments load before its MMAs, so their shared
                                // waits overlap.
                                let mut b = [[0u32; 2]; 4];
                                for p in 0..2 {
                                    ::cuda_device::thread::__unroll_config::<0>();
                                    let n = 4 * q + 2 * p;
                                    if n >= $live || (!$full && n >= nt) {
                                        continue;
                                    }
                                    // SAFETY: the whole warp loads; n + 1 < 8 and h < HALVES in this
                                    // published activation stage.
                                    [b[2 * p], b[2 * p + 1]] = unsafe { b_pair(bp, n, h, lane) };
                                }
                                for i in 0..4 {
                                    ::cuda_device::thread::__unroll_config::<0>();
                                    let n = 4 * q + i;
                                    if n >= $live || (!$full && n >= nt) {
                                        continue;
                                    }
                                    let c = mma(
                                        [acc[n * 4], acc[n * 4 + 1], acc[n * 4 + 2], acc[n * 4 + 3]],
                                        a,
                                        b[i],
                                        sa,
                                        sb[i],
                                    );
                                    acc[n * 4] = c[0];
                                    acc[n * 4 + 1] = c[1];
                                    acc[n * 4 + 2] = c[2];
                                    acc[n * 4 + 3] = c[3];
                                }
                            }
                        }
                    }
                )
            };
        }
        macro_rules! routed {
            () => {
                if steps.is_multiple_of(HALVES) && rows.is_multiple_of(TILE_ROWS) {
                    live_walk!(len, walk);
                } else {
                    walk!(false, 8);
                }
            };
        }
        #[cfg(not(test))]
        routed!();
        #[cfg(test)]
        if GROUPS {
            // The groups of eight the tile's rows and columns start at, in the regrouped planes.
            let (wg, cg) = ((expert * rows + rt * TILE_ROWS) / 8, start / 8);
            walk!(true, 8, (groups(we, wg), (ae, cg)));
        } else {
            routed!();
        }
        if row >= rows {
            return;
        }
        let weight_scale = ws[expert];
        // The lane's sixteen columns, fragment n's column j at i = 2n + j: their
        // slots and input scales are all read before the first store.
        let column_of = |i: usize| 8 * (i / 2) + 2 * t + (i & 1);
        let mut slot = [0usize; 16];
        let mut input_scale = [0.0f32; 16];
        for i in 0..16 {
            ::cuda_device::thread::__unroll_config::<0>();
            if column_of(i) < len {
                // SAFETY: column_of(i) < len <= 64, after the walk's barriers.
                (slot[i], input_scale[i]) = unsafe { columns.get(column_of(i)) };
            }
        }
        for i in 0..16 {
            ::cuda_device::thread::__unroll_config::<0>();
            if column_of(i) < len {
                let (n, j) = (i / 2, i & 1);
                // SAFETY: this lane owns the first row of this live column; row counts divide 16.
                unsafe {
                    *y.get_unchecked_mut(slot[i] * rows + row + g) =
                        Y::of(crate::gemm::grouped::scaled_sum(
                            [f64::from(acc[n * 4 + j]), 0.0],
                            [weight_scale, 0.0],
                            input_scale[i],
                            0.0,
                        ) as f32);
                }
                // SAFETY: this lane owns the row eight positions later in the same live column.
                unsafe {
                    *y.get_unchecked_mut(slot[i] * rows + row + g + 8) =
                        Y::of(crate::gemm::grouped::scaled_sum(
                            [f64::from(acc[n * 4 + j + 2]), 0.0],
                            [weight_scale, 0.0],
                            input_scale[i],
                            0.0,
                        ) as f32);
                }
            }
        }
    }

    /// One route tile's [`PAIR_ROWS`] gate rows and the same up rows (block
    /// `tile · row_tiles + rt`, rows `rt · PAIR_ROWS ..`) over the tile's
    /// columns, each (slot, row) the value `gemm_nvfp4_mma` stores for the
    /// gate and for the up; then their SwiGLU (NaN where either is not
    /// finite), the 32-value Q8 of each slot's two blocks (a refused block
    /// raised as [`crate::FaultSite::QuantColumn`]) and its FP4 ([`fp4_sub`])
    /// into the slot's step `rt` of the planes `q`, `e` (`rows / 8` and
    /// `row_tiles` words a slot), the scale bytes in the step's own frame,
    /// which goes to `frames`. The tile's last block to store its step
    /// (`arrivals`, a word a tile, back to 0 after it) moves every step's
    /// scale bytes into its column's frame and writes the column scale
    /// ([`column_scale`]) to `scale`.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256, 2)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    pub fn gate_up_nvfp4_mma(
        gq: &[u32],
        ge: &[u32],
        gw: &[f32],
        uq: &[u32],
        ue: &[u32],
        uw: &[f32],
        aq: &[u32],
        ae: &[u32],
        ag: &[f32],
        cols: &[u32],
        tiles: &[u32],
        ntiles: &[u32],
        rows: u32,
        steps: u32,
        slot_div: u32,
        row_tiles: u32,
        mut q: DisjointSlice<u32>,
        mut e: DisjointSlice<u32>,
        mut scale: DisjointSlice<f32>,
        mut frames: DisjointSlice<i32>,
        mut arrivals: DisjointSlice<u32>,
        fault: crate::fault::FaultSink,
    ) {
        let block = thread::blockIdx_x() as usize;
        let at = (block / row_tiles as usize, block % row_tiles as usize);
        let stages = product_stages!();
        // SAFETY: the launch contract's 256 threads, and the block's own
        // shared stages and column words.
        unsafe {
            gate_up_body::<false>(
                at,
                ((gq, ge, gw), (uq, ue, uw)),
                (aq, ae, ag),
                (cols, tiles, ntiles),
                (rows, steps, slot_div, row_tiles),
                (&mut q, &mut e, &mut scale, &mut frames, &mut arrivals),
                stages,
                fault,
            )
        }
    }

    /// [`gate_up_nvfp4_mma`] for a table whose tiles all read one expert's
    /// rows: block `rt · col_tiles + tile`, so the blocks that read one row
    /// tile of the gate and the up run side by side and the card's L2 serves
    /// all but the first of them, where the other order comes back to a
    /// matrix wider than the L2 once a tile. The planes are the other
    /// entry's, bit for bit. `row_tiles` divides 4 (a column's frames are
    /// read four at a time).
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256, 2)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    pub fn gate_up_nvfp4_mma_dense(
        gq: &[u32],
        ge: &[u32],
        gw: &[f32],
        uq: &[u32],
        ue: &[u32],
        uw: &[f32],
        aq: &[u32],
        ae: &[u32],
        ag: &[f32],
        cols: &[u32],
        tiles: &[u32],
        ntiles: &[u32],
        rows: u32,
        steps: u32,
        slot_div: u32,
        row_tiles: u32,
        col_tiles: u32,
        mut q: DisjointSlice<u32>,
        mut e: DisjointSlice<u32>,
        mut scale: DisjointSlice<f32>,
        mut frames: DisjointSlice<i32>,
        mut arrivals: DisjointSlice<u32>,
        fault: crate::fault::FaultSink,
    ) {
        let block = thread::blockIdx_x() as usize;
        let at = (block % col_tiles as usize, block / col_tiles as usize);
        let stages = product_stages!();
        // SAFETY: the launch contract's 256 threads, and the block's own
        // shared stages and column words.
        unsafe {
            gate_up_body::<true>(
                at,
                ((gq, ge, gw), (uq, ue, uw)),
                (aq, ae, ag),
                (cols, tiles, ntiles),
                (rows, steps, slot_div, row_tiles),
                (&mut q, &mut e, &mut scale, &mut frames, &mut arrivals),
                stages,
                fault,
            )
        }
    }

    /// The two gate and up entries' block over route tile `tile` and row tile
    /// `rt`: the walk, the SwiGLU, its codes and, by the tile's last block, the
    /// columns' frames, `QUADS` a column's four at a time ([`lift_column`];
    /// `row_tiles` divides 4), else one a thread.
    ///
    /// # Safety
    /// 256 converged threads of a [`gate_up_nvfp4_mma`] or
    /// [`gate_up_nvfp4_mma_dense`] launch, whose blocks hold each
    /// `(tile, rt)` once, `wp`, `bp`, `sp` and `cp` the block's
    /// [`product_stages`] allocations.
    #[allow(
        clippy::too_many_arguments,
        reason = "device body: the entries' arguments (rust-quality R8)"
    )]
    #[inline(always)]
    unsafe fn gate_up_body<const QUADS: bool>(
        (tile, rt): (usize, usize),
        ((gq, ge, gw), (uq, ue, uw)): ((&[u32], &[u32], &[f32]), (&[u32], &[u32], &[f32])),
        (aq, ae, ag): (&[u32], &[u32], &[f32]),
        (cols, tiles, ntiles): (&[u32], &[u32], &[u32]),
        (rows, steps, slot_div, row_tiles): (u32, u32, u32, u32),
        (q, e, scale, frames, arrivals): (
            &mut DisjointSlice<u32>,
            &mut DisjointSlice<u32>,
            &mut DisjointSlice<f32>,
            &mut DisjointSlice<i32>,
            &mut DisjointSlice<u32>,
        ),
        (wp, bp, sp, cp): (*mut u32, *mut u32, *mut u32, *mut u32),
        fault: crate::fault::FaultSink,
    ) {
        if tile >= ntiles[0] as usize {
            return;
        }
        let tid = thread::threadIdx_x() as usize;
        let lane = warp::lane_id() as usize;
        let rows = rows as usize;
        let steps = steps as usize;
        let expert = tiles[2 * tile] as usize;
        let (start, len) = super::super::route::tile_parts(tiles[2 * tile + 1]);
        let (start, len) = (start as usize, len as usize);
        let columns = TileColumns(cp);
        // The SwiGLU tile reuses W once every warp has finished the walk.
        let vp = wp.cast::<f32>();
        let wi = tid / 32;
        let (wr, wc) = (wi & 3, wi >> 2);
        let g = lane / 4;
        let t = lane & 3;
        let nt = len.div_ceil(8);
        // Shared rows 0..PAIR_ROWS hold the gate's rows, the next PAIR_ROWS the up's.
        let sr = tid / 2;
        let half = tid & 1;
        let we = if sr < PAIR_ROWS { ge } else { ue };
        let wrow = expert * rows + rt * PAIR_ROWS + sr % PAIR_ROWS;
        let (source, col) = tile_column(cols, (start, len), slot_div, sr);
        // SAFETY: the block's column words, before the walk.
        unsafe { columns.put((sr, half), source, ag, col) };
        // The thread's code chunks: chunk cq of gate and up row cr (shared rows
        // cr and PAIR_ROWS + cr) and of column cr.
        let (cr, cq) = (tid / 4, tid % 4);
        let crow = expert * rows + rt * PAIR_ROWS + cr;
        let acol = tile_column(cols, (start, len), slot_div, cr).1;
        let (gate_scale, up_scale) = (gw[expert], uw[expert]);
        let mut gacc = [0.0f32; 16];
        let mut uacc = [0.0f32; 16];
        // An even K walk runs without the walk's and the fragments' checks,
        // over the tile's first `$live` fragments ([`live_walk`]): a warp
        // whose four fragments are all past them waits at the barriers alone,
        // and a dead fragment among them runs over copies of its last live
        // column (`source`), which no store reads.
        macro_rules! walk {
            ($full:literal, $live:literal) => {
                nvfp4_walk!(
                    $full,
                    ((gq, crow), (uq, crow), (aq, acol), cr, cq),
                    ((we, wrow), (ae, col)),
                    (steps, sr, half, live_rows($live), false),
                    (wp, bp, sp, h),
                    {
                        if $live <= 4 && wc != 0 {
                            continue;
                        }
                        let a_row = 16 * wr + (lane & 15);
                        let a_off = chunk(a_row, 2 * h + (lane >> 4));
                        // SAFETY: all lanes issue the load; its four sets of eight aligned gate
                        // rows lie in the live stage.
                        let a_gate = unsafe {
                            ldmatrix_x4_shared_u32(cvta_generic_to_shared_u32(
                                wp.add(a_off).cast_const().cast::<u8>(),
                            ))
                        };
                        // SAFETY: all lanes issue the load; its four sets of eight aligned rows are the
                        // gate's rows 16 * wr + (lane & 15) < PAIR_ROWS (wr < 4) moved PAIR_ROWS rows on,
                        // the up's rows, inside the TILE_ROWS rows of the live stage.
                        let a_up = unsafe {
                            ldmatrix_x4_shared_u32(cvta_generic_to_shared_u32(
                                wp.add(chunk(PAIR_ROWS + a_row, 2 * h + (lane >> 4)))
                                    .cast_const()
                                    .cast::<u8>(),
                            ))
                        };
                        let r = 16 * wr + g + 8 * (t & 1);
                        // SAFETY: each pair of lanes reads the gate scale row selected by the MMA layout.
                        let sa_gate = unsafe { *sp.add(r) };
                        // SAFETY: r < PAIR_ROWS, so PAIR_ROWS + r < TILE_ROWS is the up's scale row in this
                        // half's scale words.
                        let sa_up = unsafe { *sp.add(PAIR_ROWS + r) };
                        // SAFETY: wc < 2, inside this half's scale words.
                        let sb = unsafe { scale_quad(sp, g, wc) };
                        // The warp's fragments load before its MMAs, so their shared waits overlap.
                        let mut bs = [[0u32; 2]; 4];
                        for p in 0..2 {
                            ::cuda_device::thread::__unroll_config::<0>();
                            let nn = 4 * wc + 2 * p;
                            if nn >= $live || (!$full && nn >= nt) {
                                continue;
                            }
                            // SAFETY: the whole warp loads; nn + 1 < 8 and h < HALVES in this published
                            // activation stage.
                            [bs[2 * p], bs[2 * p + 1]] = unsafe { b_pair(bp, nn, h, lane) };
                        }
                        for n in 0..4 {
                            ::cuda_device::thread::__unroll_config::<0>();
                            if 4 * wc + n >= $live || (!$full && 4 * wc + n >= nt) {
                                continue;
                            }
                            let (b, sb) = (bs[n], sb[n]);
                            let c = mma(
                                [
                                    gacc[n * 4],
                                    gacc[n * 4 + 1],
                                    gacc[n * 4 + 2],
                                    gacc[n * 4 + 3],
                                ],
                                a_gate,
                                b,
                                sa_gate,
                                sb,
                            );
                            gacc[n * 4] = c[0];
                            gacc[n * 4 + 1] = c[1];
                            gacc[n * 4 + 2] = c[2];
                            gacc[n * 4 + 3] = c[3];
                            let c = mma(
                                [
                                    uacc[n * 4],
                                    uacc[n * 4 + 1],
                                    uacc[n * 4 + 2],
                                    uacc[n * 4 + 3],
                                ],
                                a_up,
                                b,
                                sa_up,
                                sb,
                            );
                            uacc[n * 4] = c[0];
                            uacc[n * 4 + 1] = c[1];
                            uacc[n * 4 + 2] = c[2];
                            uacc[n * 4 + 3] = c[3];
                        }
                    }
                )
            };
        }
        if steps.is_multiple_of(HALVES) {
            live_walk!(len, walk);
        } else {
            walk!(false, 8);
        }
        thread::sync_threads();
        // The lane's eight columns, fragment n's column j & 1 at i = 2n + (j & 1):
        // their input scales are all read before the first store.
        let column_of = |i: usize| (4 * wc + i / 2) * 8 + 2 * t + (i & 1);
        let mut input_scale = [0.0f32; 8];
        for i in 0..8 {
            ::cuda_device::thread::__unroll_config::<0>();
            if column_of(i) < len {
                // SAFETY: column_of(i) < len <= 64, after the walk's barriers.
                input_scale[i] = unsafe { columns.get(column_of(i)) }.1;
            }
        }
        for n in 0..4 {
            ::cuda_device::thread::__unroll_config::<0>();
            for j in 0..4 {
                ::cuda_device::thread::__unroll_config::<0>();
                let i = 2 * n + (j & 1);
                let c = column_of(i);
                if c < len {
                    let gv = crate::gemm::grouped::scaled_sum(
                        [f64::from(gacc[n * 4 + j]), 0.0],
                        [gate_scale, 0.0],
                        input_scale[i],
                        0.0,
                    ) as f32;
                    let uv = crate::gemm::grouped::scaled_sum(
                        [f64::from(uacc[n * 4 + j]), 0.0],
                        [up_scale, 0.0],
                        input_scale[i],
                        0.0,
                    ) as f32;
                    let v = if gv.is_finite() && uv.is_finite() {
                        crate::elem::silu_mul(gv, uv)
                    } else {
                        f32::NAN
                    };
                    // SAFETY: this lane owns (c, row) of the live tile; c < 64 and the row < PAIR_ROWS.
                    unsafe {
                        *vp.add(c * PAIR_PITCH + 16 * wr + g + 8 * (j >> 1)) = v;
                    }
                }
            }
        }
        thread::sync_threads();
        let i = lane & 7;
        // Each octet quantizes one (column, block) of the tile: 64 columns of two blocks,
        // whose codes and scales the B stages keep for the pack.
        let mut item = 4 * wi + (lane >> 3);
        while item - (lane >> 3) < 2 * 64 {
            let (c, blk) = (item / 2, item & 1);
            let v = if c < len {
                // SAFETY: the barrier published this live column's aligned quad.
                unsafe {
                    (*vp.add(c * PAIR_PITCH + 32 * blk + 4 * i)
                        .cast::<cuda_device::vector::F32x4>())
                    .0
                }
            } else {
                [0.0; 4]
            };
            let (word, _, dv, refused) = super::super::act32::quant32_lane(v, lane);
            if c < len {
                // SAFETY: word i of block blk of column c < 64, one lane each, inside the B
                // stages the walk no longer reads.
                unsafe { *bp.add(16 * c + 8 * blk + i) = word };
                if i == 0 {
                    // SAFETY: the block's scale word after the 64 columns' codes, the octet's
                    // first lane's.
                    unsafe { *bp.add(Q8_SCALES + 2 * c + blk) = dv.to_bits() };
                    if refused {
                        fault.raise(crate::FaultSite::QuantColumn);
                    }
                }
            }
            item += 32;
        }
        thread::sync_threads();
        // Thread (c, sb) packs sub-block sb of column c's step; a column's quad of
        // lanes takes the step's frame, the largest exponent of its sub-blocks.
        let (c, sb) = (tid / 4, tid & 3);
        let (codes, sub, m) = if c < len {
            // SAFETY: the barrier published the live column's block scale.
            let dv = f32::from_bits(unsafe { *bp.add(Q8_SCALES + 2 * c + sb / 2) });
            if dv.is_nan() {
                ([0; 2], FRAME_REFUSED, 0)
            } else {
                // SAFETY: the barrier published these four aligned code words of column c.
                let words =
                    unsafe { (*bp.add(16 * c + 4 * sb).cast::<cuda_device::vector::U32x4>()).0 };
                fp4_sub(words, dv)
            }
        } else {
            ([0; 2], FRAME_NONE, 0)
        };
        let mut frame = sub;
        frame = frame.max(warp::shuffle_xor(frame as u32, 1) as i32);
        frame = frame.max(warp::shuffle_xor(frame as u32, 2) as i32);
        let mut word = scale_byte(sub, m, frame) << (8 * sb);
        word |= warp::shuffle_xor(word, 1);
        word |= warp::shuffle_xor(word, 2);
        let n_steps = row_tiles as usize;
        if c < len {
            // SAFETY: c < len <= 64, after the walk's barriers.
            let slot = unsafe { columns.get(c) }.0;
            let at = slot * rows / 8 + 2 * (4 * rt + sb);
            // SAFETY: the two code words of sub-block 4·rt + sb < rows / 16 of this live slot's
            // column, this thread's.
            unsafe {
                *q.get_unchecked_mut(at) = codes[0];
                *q.get_unchecked_mut(at + 1) = codes[1];
            }
            if sb == 0 {
                // SAFETY: step rt < row_tiles of this live slot's column, the quad's first thread's.
                unsafe {
                    *e.get_unchecked_mut(slot * n_steps + rt) = word;
                    *frames.get_unchecked_mut(slot * n_steps + rt) = frame;
                }
            }
        }
        // The tile's last block to store moves every step into its column's frame.
        thread::sync_threads();
        if tid == 0 {
            cuda_device::fence::threadfence();
            // SAFETY: tile < ntiles[0], at most the filled slots (a route tile holds one at least),
            // which the arrival words cover; only the tile's blocks arrive at it, and its last
            // one returns it to 0 after every block arrived.
            let last = unsafe { arrive(arrivals.as_mut_ptr().add(tile)) } + 1 == row_tiles;
            if last {
                // SAFETY: the same word, which no block of this launch reads again.
                unsafe { *arrivals.get_unchecked_mut(tile) = 0 };
            }
            // SAFETY: the S stages' first word, which the walk no longer reads.
            unsafe { *sp = u32::from(last) };
        }
        thread::sync_threads();
        // SAFETY: the flag the barrier published.
        if unsafe { *sp } == 0 {
            return;
        }
        if QUADS {
            if c < len {
                // SAFETY: c < len <= 64, after the walk's barriers.
                let at = unsafe { columns.get(c) }.0 * n_steps;
                // SAFETY: the live slot's n_steps frames and scale words, stored before every
                // block's arrival, n_steps a multiple of four; this column's quad of lanes alone
                // touches them now, each lane its own quads.
                let top = unsafe {
                    lift_column(
                        (frames.as_mut_ptr().add(at).cast(), e.as_mut_ptr().add(at)),
                        (sb, n_steps / 4),
                    )
                };
                if sb == 0 {
                    // SAFETY: the live column's slot, its quad's first lane's.
                    unsafe { *scale.get_unchecked_mut(at / n_steps) = column_scale(top) };
                }
            }
            return;
        }
        // SAFETY: the 64 words after the flag, inside the S stages.
        let top = unsafe { sp.add(1) }.cast::<i32>();
        if tid < 64 {
            // SAFETY: column tid's word of the 64.
            unsafe { *top.add(tid) = FRAME_NONE };
        }
        thread::sync_threads();
        let (fp, ep) = (frames.as_mut_ptr(), e.as_mut_ptr());
        let mut item = tid;
        while item < len * n_steps {
            let (c, j) = (item / n_steps, item % n_steps);
            // SAFETY: c < len <= 64, after the walk's barriers; the frame of step j < row_tiles
            // of the live slot's column, stored before every block's arrival.
            unsafe {
                let slot = columns.get(c).0;
                let f = load_gpu(fp.add(slot * n_steps + j).cast()) as i32;
                shared_max(top.add(c), f);
            }
            item += TILE_THREADS as usize;
        }
        thread::sync_threads();
        if tid < len {
            // SAFETY: tid < len <= 64: the live column's slot and its top frame after the barrier.
            unsafe {
                let slot = columns.get(tid).0;
                *scale.get_unchecked_mut(slot) = column_scale(*top.add(tid));
            }
        }
        item = tid;
        while item < len * n_steps {
            let (c, j) = (item / n_steps, item % n_steps);
            // SAFETY: as the walk over the frames above; this thread alone touches step j's
            // scale word now.
            unsafe {
                let at = columns.get(c).0 * n_steps + j;
                let column_top = *top.add(c);
                if column_top == FRAME_REFUSED {
                    *ep.add(at) = 0;
                } else {
                    let f = load_gpu(fp.add(at).cast()) as i32;
                    if f != FRAME_NONE && f < column_top {
                        *ep.add(at) = shift_scales(load_gpu(ep.add(at)), column_top - f);
                    }
                }
            }
            item += TILE_THREADS as usize;
        }
    }

    /// The MXFP8 form of `n` f32 columns of `k` values (`act32.rs`'s
    /// `enqueue_mxfp8_cols`): their E4M3 codes, UE8M0 scale words and
    /// refusal words.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            n >= 1,
            x.len() >= n * k,
            4 * qs.len() >= n * k,
            128 * e.len() >= n * k,
            refused.len() >= n
        )
    )]
    pub fn mxfp8_cols(
        x: &[f32],
        k: u32,
        n: u32,
        mut qs: DisjointSlice<u32>,
        mut e: DisjointSlice<u32>,
        mut refused: DisjointSlice<u32>,
    ) {
        // SAFETY: the checked launch supplies aligned columns, K a multiple
        // of 128 (the form's room) and the spans in the contract.
        unsafe { mxfp8_cols_body(x, k, n, &mut qs, &mut e, &mut refused) };
    }

    /// Dense MXFP8 prompt product, W8A8 on block-scaled tensor cores: the
    /// weight's planes `qs` and `e` as stored against the activations' MXFP8
    /// form (`xq`, `xe` and `refused`, [`mxfp8_cols`]), with the f32 columns
    /// `x` the replay reads. The stages arrive by `cp.async`: the first bulk
    /// copy (TMA) of a process has the driver hold 3.4 GB of an RTX 5090
    /// until it ends.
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
            rows >= 1,
            n >= 1,
            4 * qs.len() >= rows * k,
            128 * e.len() >= rows * k,
            x.len() >= n * k,
            4 * xq.len() >= n * k,
            128 * xe.len() >= n * k,
            refused.len() >= n,
            y.len() >= rows * n
        )
    )]
    pub fn mxfp8_w8a8_gemm(
        qs: &[u32],
        e: &[u32],
        x: &[f32],
        xq: &[u32],
        xe: &[u32],
        refused: &[u32],
        rows: u32,
        k: u32,
        n: u32,
        mut y: DisjointSlice<f32>,
    ) {
        // SAFETY: the launch contract's 256 converged threads and spans.
        unsafe {
            w8a8_body(
                Mxfp8Rows { qs, e },
                (x, xq, xe, refused),
                (rows, k, n),
                &mut y,
            )
        };
    }

    /// [`mxfp8_w8a8_gemm`]'s products as BF16, each value its F32 one
    /// rounded to nearest even ([`ProductCell`]).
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
            rows >= 1,
            n >= 1,
            4 * qs.len() >= rows * k,
            128 * e.len() >= rows * k,
            x.len() >= n * k,
            4 * xq.len() >= n * k,
            128 * xe.len() >= n * k,
            refused.len() >= n,
            y.len() >= rows * n
        )
    )]
    pub fn mxfp8_w8a8_gemm_bf16(
        qs: &[u32],
        e: &[u32],
        x: &[f32],
        xq: &[u32],
        xe: &[u32],
        refused: &[u32],
        rows: u32,
        k: u32,
        n: u32,
        mut y: DisjointSlice<u16>,
    ) {
        // SAFETY: the launch contract's 256 converged threads and spans.
        unsafe {
            w8a8_body(
                Mxfp8Rows { qs, e },
                (x, xq, xe, refused),
                (rows, k, n),
                &mut y,
            )
        };
    }

    /// [`mxfp8_w8a8_gemm`] over an MXFP6 weight's planes, the same bits over
    /// the same values. `k` a positive multiple of 512 (host-checked).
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
            rows >= 1,
            n >= 1,
            16 * qs.len() >= 3 * rows * k,
            128 * e.len() >= rows * k,
            x.len() >= n * k,
            4 * xq.len() >= n * k,
            128 * xe.len() >= n * k,
            refused.len() >= n,
            y.len() >= rows * n
        )
    )]
    pub fn mxfp6_w8a8_gemm(
        qs: &[u32],
        e: &[u32],
        x: &[f32],
        xq: &[u32],
        xe: &[u32],
        refused: &[u32],
        rows: u32,
        k: u32,
        n: u32,
        mut y: DisjointSlice<f32>,
    ) {
        // SAFETY: the launch contract's 256 converged threads and spans.
        unsafe {
            w8a8_body(
                Mxfp6Rows { qs, e },
                (x, xq, xe, refused),
                (rows, k, n),
                &mut y,
            )
        };
    }

    /// The block-scaled W8A8 product entries' tile and store, each value
    /// [`ProductCell::of`] its F32 sum.
    ///
    /// # Safety
    /// 256 converged threads and `ceil(rows / MMA_ROWS) * ceil(n / MMA_COLS)`
    /// blocks; `rows >= 1`, `n >= 1`. The weight's planes hold `rows*k` codes and
    /// their scales; the activation spans hold `n*k` exact values and
    /// codes, `n*k/128` scales and `n` refusal flags. `y` holds `rows*n`
    /// writable cells.
    #[inline(always)]
    unsafe fn w8a8_body(
        w: impl MmaRows,
        form: FormPlanes<'_>,
        (rows, k, n): (u32, u32, u32),
        y: &mut DisjointSlice<impl ProductCell>,
    ) {
        static mut STAGE: SharedArray<f32, { MMA_STAGES * STAGE_FLOATS }, 16> = SharedArray::UNINIT;
        // SAFETY: this block's aligned shared allocation, accessed without a reference.
        let sh = unsafe { SharedArray::as_raw_mut_ptr(&raw mut STAGE) };
        // SAFETY: this fn's contract: the threads, the grid, K a multiple of
        // 128 and the spans.
        unsafe { bf16_mma_body(w, cols_of(form), rows, k, n, y, sh) };
    }

    /// The exact columns, codes, block scales and refusal words of an MXFP8
    /// activation form.
    type FormPlanes<'a> = (&'a [f32], &'a [u32], &'a [u32], &'a [u32]);

    #[inline(always)]
    fn cols_of<'a>((x, xq, xe, refused): FormPlanes<'a>) -> Mxfp8Cols<'a> {
        Mxfp8Cols {
            pairs: Bf16Cols {
                words: xq,
                refused,
                exact: x,
            },
            e: xe,
        }
    }

    /// [`mxfp8_w8a8_gemm`] for an FP8_B128 weight whose rows hold one scale
    /// each ([`Fp8Rows`]): `e`'s word is a 128-value block's f32 scale.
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
            rows >= 1,
            n >= 1,
            4 * qs.len() >= rows * k,
            128 * e.len() >= rows * k,
            x.len() >= n * k,
            4 * xq.len() >= n * k,
            128 * xe.len() >= n * k,
            refused.len() >= n,
            y.len() >= rows * n
        )
    )]
    pub fn fp8_rows_w8a8_gemm(
        qs: &[u32],
        e: &[u32],
        x: &[f32],
        xq: &[u32],
        xe: &[u32],
        refused: &[u32],
        rows: u32,
        k: u32,
        n: u32,
        mut y: DisjointSlice<f32>,
    ) {
        // SAFETY: the launch contract's 256 converged threads and spans.
        unsafe { fp8_rows_w8a8_body((qs, e), (x, xq, xe, refused), (rows, k, n), &mut y) };
    }

    /// [`fp8_rows_w8a8_gemm`]'s products as BF16, each value its F32 one
    /// rounded to nearest even ([`ProductCell`]).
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
            rows >= 1,
            n >= 1,
            4 * qs.len() >= rows * k,
            128 * e.len() >= rows * k,
            x.len() >= n * k,
            4 * xq.len() >= n * k,
            128 * xe.len() >= n * k,
            refused.len() >= n,
            y.len() >= rows * n
        )
    )]
    pub fn fp8_rows_w8a8_gemm_bf16(
        qs: &[u32],
        e: &[u32],
        x: &[f32],
        xq: &[u32],
        xe: &[u32],
        refused: &[u32],
        rows: u32,
        k: u32,
        n: u32,
        mut y: DisjointSlice<u16>,
    ) {
        // SAFETY: the launch contract's 256 converged threads and spans.
        unsafe { fp8_rows_w8a8_body((qs, e), (x, xq, xe, refused), (rows, k, n), &mut y) };
    }

    /// The two [`Fp8Rows`] product entries' tile and store: the rows' scales
    /// go on the sums before the store, and the cells the exact owner replays
    /// take theirs from the planes.
    ///
    /// # Safety
    /// [`mxfp8_w8a8_body`]'s, `e` one f32 a block, the same over a row.
    #[inline(always)]
    unsafe fn fp8_rows_w8a8_body(
        (qs, e): (&[u32], &[u32]),
        form: FormPlanes<'_>,
        (rows, k, n): (u32, u32, u32),
        y: &mut DisjointSlice<impl ProductCell>,
    ) {
        static mut STAGE: SharedArray<f32, { MMA_STAGES * STAGE_FLOATS }, 16> = SharedArray::UNINIT;
        // SAFETY: this block's aligned shared allocation, accessed without a reference.
        let sh = unsafe { SharedArray::as_raw_mut_ptr(&raw mut STAGE) };
        let (w, cols) = (Fp8Rows { qs, e }, cols_of(form));
        // SAFETY: this fn's contract: the threads, the grid, K a multiple of
        // 128, two values a unit, and the spans.
        let Some(mut tile) = (unsafe { bf16_mma_tile(w, cols, rows, k / 2, n, sh) }) else {
            return;
        };
        // SAFETY: `scale_rows` asks for rows below `rows`, whose scales e holds.
        tile.scale_rows(rows as usize, |r| unsafe { w.gain(r, k as usize) });
        // SAFETY: the tile's operands, spans and staging allocation.
        unsafe { mma_tile_store(tile, w, cols, (rows, k, n), y, sh) };
    }

    /// [`mxfp8_w8a8_gemm`] as a gate projection with the shared gated norm
    /// at its store (`f32tile.rs`'s `bf16_mma_norm_gate_body`), which also
    /// writes the output's MXFP8 form (`yq`, `ye`, `yrefused` zero before
    /// the launch) for the site that reads it.
    #[allow(clippy::too_many_arguments, reason = "flat kernel ABI")]
    #[kernel]
    #[launch_bounds(256, 2)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            rows >= 128,
            n >= 1,
            4 * qs.len() >= rows * k,
            128 * e.len() >= rows * k,
            x.len() >= n * k,
            4 * xq.len() >= n * k,
            128 * xe.len() >= n * k,
            refused.len() >= n,
            o.len() >= rows * n,
            gain.len() >= 128,
            z.len() >= rows * n,
            y.len() >= rows * n,
            4 * yq.len() >= rows * n,
            128 * ye.len() >= rows * n,
            yrefused.len() >= n
        )
    )]
    pub fn mxfp8_w8a8_norm_gate(
        qs: &[u32],
        e: &[u32],
        x: &[f32],
        xq: &[u32],
        xe: &[u32],
        refused: &[u32],
        rows: u32,
        k: u32,
        n: u32,
        o: &[f32],
        gain: &[f32],
        eps: f32,
        act: u32,
        fault: crate::fault::FaultSink,
        mut z: DisjointSlice<f32>,
        mut y: DisjointSlice<f32>,
        mut yq: DisjointSlice<u32>,
        mut ye: DisjointSlice<u32>,
        mut yrefused: DisjointSlice<u32>,
    ) {
        static mut STAGE: SharedArray<f32, { MMA_STAGES * STAGE_FLOATS }, 16> = SharedArray::UNINIT;
        // SAFETY: this block's aligned shared allocation, accessed without a reference.
        let sh = unsafe { SharedArray::as_raw_mut_ptr(&raw mut STAGE) };
        let cols = Mxfp8Cols {
            pairs: Bf16Cols {
                words: xq,
                refused,
                exact: x,
            },
            e: xe,
        };
        let w = Mxfp8Rows { qs, e };
        let form = Mxfp8Out {
            qs: yq.as_mut_ptr(),
            e: ye.as_mut_ptr(),
            refused: yrefused.as_mut_ptr(),
        };
        // SAFETY: the checked launch gives 256 converged threads and the MMA
        // grid, rows a multiple of HEAD, k a multiple of 128, 16-byte-aligned
        // qs and xq, the contract's spans of qs, e, x, xq, xe, refused, o,
        // gain, z, y and the output form's yq, ye and yrefused, and sh this
        // block's aligned MMA_STAGES·STAGE_FLOATS floats.
        unsafe {
            bf16_mma_norm_gate_body(
                w,
                cols,
                rows,
                k,
                n,
                o,
                gain,
                (eps, act),
                fault,
                &mut z,
                &mut y,
                form,
                sh,
            )
        };
    }

    /// `hc_gated_up_mma_mix_4`, also writing `mixed`'s MXFP8 form: its
    /// E4M3 words and scale words and each column's refusal word, zero
    /// before the launch.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            hidden > 0, rank > 0, m > 8,
            2 * w.len() >= 4 * hidden * rank,
            lo.len() >= m * rank,
            2 * lo_words.len() >= m * rank,
            lo_refused.len() >= m,
            2 * xn.len() >= m * 4 * hidden,
            g.len() >= m * 4 * hidden,
            mixed.len() >= m * hidden,
            4 * qs.len() >= m * hidden,
            128 * e.len() >= m * hidden,
            refused.len() >= m
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    pub fn hc_gated_up_mma_mix_4_mxfp8(
        w: &[u32],
        lo: &[f32],
        lo_words: &[u32],
        lo_refused: &[u32],
        xn: &[u32],
        hidden: u32,
        rank: u32,
        m: u32,
        fault: crate::fault::FaultSink,
        mut g: DisjointSlice<f32>,
        mut mixed: DisjointSlice<f32>,
        mut qs: DisjointSlice<u32>,
        mut e: DisjointSlice<u32>,
        mut refused: DisjointSlice<u32>,
    ) {
        static mut STAGE: SharedArray<f32, { MMA_STAGES * STAGE_FLOATS }, 16> = SharedArray::UNINIT;
        // SAFETY: this block's aligned shared allocation, accessed without a reference.
        let sh = unsafe { SharedArray::as_raw_mut_ptr(&raw mut STAGE) };
        let x = (lo, lo_words, lo_refused, crate::q8f32::Bf16Words(xn));
        let form = Mxfp8Out {
            qs: qs.as_mut_ptr(),
            e: e.as_mut_ptr(),
            refused: refused.as_mut_ptr(),
        };
        // SAFETY: the checked launch gives 256 converged threads, the MMA grid
        // and the spans above, the form's planes for the m columns of `hidden`
        // values, `hidden` a multiple of 128; sh is this block's allocation.
        unsafe {
            crate::hc_gated::up_mma_mix_body(
                w,
                x,
                (hidden, rank, m),
                fault,
                &mut g,
                &mut mixed,
                form,
                sh,
            )
        };
    }
}

/// Launch `swiglu_nvfp4_32_wide` for up to [`WIDE_SWIGLU_COLS`] columns and `swiglu_nvfp4_32` past them: one argument list, the block
/// width of each.
macro_rules! launch_swiglu {
    (
        $module:expr, $stream:expr, $cols:expr, $shared:expr,
        ($g:expr, $u:expr, $code:expr, $limit:expr, $k:expr, $write_q8:expr),
        ($act:ident, $out:ident), $fault:expr
    ) => {{
        if $cols <= WIDE_SWIGLU_COLS {
            let prep =
                $module.prepare_swiglu_nvfp4_32_wide(LaunchConfig1D::new($cols, 768, $shared))?;
            $module.swiglu_nvfp4_32_wide(
                $stream,
                &prep,
                $g,
                $u,
                $code,
                $limit,
                $k,
                $write_q8,
                &mut $act.q,
                &mut $act.d,
                &mut $act.s,
                &mut $out.q,
                &mut $out.e,
                &mut $out.scale,
                $fault,
            )?;
        } else {
            let prep = $module.prepare_swiglu_nvfp4_32(LaunchConfig1D::new($cols, 256, $shared))?;
            $module.swiglu_nvfp4_32(
                $stream,
                &prep,
                $g,
                $u,
                $code,
                $limit,
                $k,
                $write_q8,
                &mut $act.q,
                &mut $act.d,
                &mut $act.s,
                &mut $out.q,
                &mut $out.e,
                &mut $out.scale,
                $fault,
            )?;
        }
    }};
}

pub(super) struct Kernels {
    module: native::LoadedModule,
    /// The one-expert launches over a dense route ([`GemmRoute::dense`]) in larger tiles, the same bits.
    pub(super) dense: super::fp4_dense::Kernels,
}

/// [`Kernels::gate_up`]'s arguments: the gate and up stacks `w` of `rows`
/// rows each over the activations `x` through `route`'s fill, launched over
/// `max_tiles` route tiles with `slot_div` slots per activation column, and
/// the down's activations `act` filled over their first `n_cols` columns, the
/// blocks in `order`.
pub(super) struct GateUpArgs<'a> {
    pub(super) w: [crate::mxfp4_sel::Nvfp4Stack<'a>; 2],
    pub(super) x: &'a GemmAct32,
    pub(super) route: &'a GemmRoute,
    pub(super) rows: u32,
    pub(super) max_tiles: u32,
    pub(super) slot_div: u32,
    pub(super) n_cols: usize,
    pub(super) act: &'a mut GemmAct32,
    pub(super) order: BlockOrder,
}

pub(super) struct SwigluArgs<'a> {
    pub(super) g: &'a DeviceBuffer<f32>,
    pub(super) u: &'a DeviceBuffer<f32>,
    pub(super) selected: Option<(&'a DeviceBuffer<u32>, u32)>,
    pub(super) rule: crate::kquant::Act,
    pub(super) cols: u32,
    pub(super) act: &'a mut GemmAct32,
}

/// [`Kernels::mxfp8_w8a8_norm_gate`]'s arguments: the weight `w` over the
/// MXFP8 `form` of `x`, the checked launch `t`, the exact replay's scratch
/// `z`, the norm and gate operands `tail`, and the output form's words,
/// scale words and zeroed refusal words `out` ([`GemmAct32::out_planes`]).
pub(super) struct NativeNormGateArgs<'a> {
    pub(super) w: E4m3Weight<'a>,
    pub(super) x: &'a DeviceBuffer<f32>,
    pub(super) form: &'a ColsForm,
    pub(super) t: &'a TileLaunch,
    pub(super) z: &'a mut DeviceBuffer<f32>,
    pub(super) tail: NormGateTail<'a>,
    pub(super) out: [&'a mut DeviceBuffer<u32>; 3],
}

pub(super) struct ProductArgs<'a> {
    pub(super) w: crate::mxfp4_sel::Nvfp4Stack<'a>,
    pub(super) act: &'a GemmAct32,
    pub(super) route: &'a GemmRoute,
    pub(super) rows: u32,
    pub(super) slots: u32,
    pub(super) max_tiles: u32,
    pub(super) slot_div: u32,
    pub(super) y: ProductOut<'a>,
}

/// Whether the fused gate and up launch takes `rows` rows an expert in
/// [`BlockOrder::Rows`]: its last block reads a column's frames, one a
/// [`PAIR_ROWS`] rows, four at a time.
pub(super) const fn gate_up_by_rows(rows: usize) -> bool {
    rows.is_multiple_of(4 * PAIR_ROWS)
}

impl Kernels {
    pub(super) fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: this package owns the embedded device module.
        let module = unsafe { crate::shared_module!(native, ctx)? };
        let dense = super::fp4_dense::Kernels::load(ctx)?;
        Ok(Self { module, dense })
    }

    pub(super) fn quantize(
        &self,
        stream: &CudaStream,
        act: &mut GemmAct32,
    ) -> Result<(), GpuError> {
        let filled = act.filled() as u32;
        if let Some(out) = act.native.as_mut() {
            let prep = self.module.prepare_quantize_nvfp4_32(LaunchConfig1D::new(
                filled.div_ceil(8),
                256,
                0,
            ))?;
            self.module.quantize_nvfp4_32(
                stream,
                &prep,
                &act.q,
                &act.d,
                filled,
                (act.k / 64) as u32,
                &mut out.q,
                &mut out.e,
                &mut out.scale,
            )?;
        }
        Ok(())
    }

    /// [`native::gated_join_rms_nvfp4_32`] over `a`'s rows into its `y` and `act`'s planes, which
    /// [`super::Gemm32Kernels::enqueue_gated_join_rms32`] checked.
    pub(super) fn join_norm(
        &self,
        stream: &CudaStream,
        a: super::JoinNorm32Args<'_>,
        m: u32,
        act: &mut GemmAct32,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "NVFP4 joined norm";
        let (gain, scale, join_eps) = a.join.rows();
        for (name, buf) in [
            ("the branch", a.branch),
            ("the join's gain", gain),
            ("the residual", a.residual),
            ("the join's scale", scale),
            ("the next norm's gain", a.next_gain),
        ] {
            crate::tensor::check_alignment::<F32x4, _>(WHAT, name, buf)?;
        }
        let k = crate::launch_u32(WHAT, "k", act.k)?;
        let write_q8 = act.q8_required;
        let out = act
            .native
            .as_mut()
            .ok_or_else(|| GpuError::shape(WHAT, "native scratch required"))?;
        let prep = self
            .module
            .prepare_gated_join_rms_nvfp4_32(LaunchConfig1D::new(m, 256, 4 * k))?;
        self.module.gated_join_rms_nvfp4_32(
            stream,
            &prep,
            a.branch,
            gain,
            a.residual,
            scale,
            join_eps,
            a.next_gain,
            a.norm_eps,
            k,
            write_q8,
            a.y,
            &mut act.q,
            &mut act.d,
            &mut act.s,
            &mut out.q,
            &mut out.e,
            &mut out.scale,
            a.fault,
        )?;
        Ok(())
    }

    pub(super) fn quantize_input(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<f32>,
        cols: u32,
        act: &mut GemmAct32,
        fault: crate::fault::FaultSink,
    ) -> Result<(), GpuError> {
        let k = crate::launch_u32("NVFP4 activation", "k", act.k)?;
        let shared = act_shared_bytes(k);
        let out = act
            .native
            .as_mut()
            .ok_or_else(|| GpuError::shape("NVFP4 activation", "native scratch required"))?;
        launch_swiglu!(
            self.module,
            stream,
            cols,
            shared,
            (x, x, u32::MAX, 0.0, k, act.q8_required),
            (act, out),
            fault
        );
        Ok(())
    }

    pub(super) fn swiglu(
        &self,
        stream: &CudaStream,
        a: SwigluArgs<'_>,
        fault: crate::fault::FaultSink,
    ) -> Result<(), GpuError> {
        let SwigluArgs {
            g,
            u,
            selected,
            rule,
            cols,
            act,
        } = a;
        let (code, limit) = rule.code("NVFP4 activation")?;
        crate::tensor::check_alignment::<cuda_device::vector::F32x4, _>(
            "NVFP4 activation",
            "g",
            g,
        )?;
        crate::tensor::check_alignment::<cuda_device::vector::F32x4, _>(
            "NVFP4 activation",
            "u",
            u,
        )?;
        let k = crate::launch_u32("NVFP4 activation", "k", act.k)?;
        let shared = act_shared_bytes(k);
        let out = act
            .native
            .as_mut()
            .ok_or_else(|| GpuError::shape("NVFP4 activation", "K must divide 64"))?;
        let config = LaunchConfig1D::new(cols, 256, shared);
        if let Some((sel, n_card)) = selected {
            let prep = self.module.prepare_swiglu_nvfp4_32_sel(config)?;
            self.module.swiglu_nvfp4_32_sel(
                stream,
                &prep,
                g,
                u,
                sel,
                n_card,
                code,
                limit,
                k,
                &mut act.q,
                &mut act.d,
                &mut act.s,
                &mut out.q,
                &mut out.e,
                &mut out.scale,
                fault,
            )?;
        } else {
            launch_swiglu!(
                self.module,
                stream,
                cols,
                shared,
                (g, u, code, limit, k, true),
                (act, out),
                fault
            );
        }
        Ok(())
    }

    /// Enqueue the gate and up of `a.route`'s card slots over `a.x` in one
    /// launch (`gate_up_nvfp4_mma`): the SwiGLU of each (slot, row), its
    /// 32-value Q8 (the codes `swiglu` takes for the slot) and from them the
    /// FP4 planes of `a.act`, a scratch made for the launch
    /// ([`GemmAct32::new_gate_up_output`]), for the route's listed slots,
    /// each column scaled by a power of two ([`fp4_sub`]). Other slots keep
    /// every activation plane untouched. The blocks run in `a.order`, the
    /// planes the same under either. Refused by name: another scratch, one of
    /// another K than the rows, `n_cols` past its columns, or
    /// [`BlockOrder::Rows`] at rows [`gate_up_by_rows`] does not take.
    pub(super) fn gate_up(
        &self,
        stream: &CudaStream,
        a: GateUpArgs<'_>,
        fault: crate::fault::FaultSink,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "NVFP4 gate and up";
        let GateUpArgs {
            w: [gate, up],
            x,
            route,
            rows,
            max_tiles,
            slot_div,
            n_cols,
            act,
            order,
        } = a;
        let a = x
            .native
            .as_ref()
            .ok_or_else(|| GpuError::shape(WHAT, "activation K must divide 64"))?;
        if act.k != rows as usize || n_cols == 0 || n_cols > act.cols {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "a SwiGLU of {rows} rows over {n_cols} slots into {} columns of {} values",
                    act.cols, act.k
                ),
            ));
        }
        let Some(planes) = act.native.as_mut() else {
            return Err(GpuError::state(
                WHAT,
                "a scratch made for the fused gate and up",
            ));
        };
        if route.dense
            && slot_div == 1
            && route.filled == Some(n_cols)
            && self
                .dense
                .gate_up(stream, [gate, up], (x, a), (rows, n_cols), planes, fault)?
        {
            act.fill(n_cols);
            return Ok(());
        }
        let Act {
            q,
            e,
            scale,
            gate_up: Some(GateUpFrames { frames, arrivals }),
        } = planes
        else {
            return Err(GpuError::state(
                WHAT,
                "a scratch made for the fused gate and up",
            ));
        };
        let rt = rows / PAIR_ROWS as u32;
        let grid = max_tiles
            .checked_mul(rt)
            .ok_or_else(|| GpuError::shape(WHAT, "grid overflow"))?;
        let cfg = LaunchConfig1D::new(grid, TILE_THREADS, 0);
        macro_rules! launch {
            ($prepare:ident, $entry:ident $(, $col_tiles:expr)?) => {{
                let prep = self.module.$prepare(cfg)?;
                self.module.$entry(
                    stream,
                    &prep,
                    gate.qs.buf(),
                    gate.e.buf(),
                    gate.scales.buf(),
                    up.qs.buf(),
                    up.e.buf(),
                    up.scales.buf(),
                    &a.q,
                    &a.e,
                    &a.scale,
                    &route.cols,
                    &route.tiles,
                    &route.n_tiles,
                    rows,
                    (x.k / 64) as u32,
                    slot_div,
                    rt,
                    $($col_tiles,)?
                    q,
                    e,
                    scale,
                    frames,
                    arrivals,
                    fault,
                )?;
            }};
        }
        match order {
            BlockOrder::Tiles => launch!(prepare_gate_up_nvfp4_mma, gate_up_nvfp4_mma),
            BlockOrder::Rows if gate_up_by_rows(rows as usize) => launch!(
                prepare_gate_up_nvfp4_mma_dense,
                gate_up_nvfp4_mma_dense,
                max_tiles
            ),
            BlockOrder::Rows => {
                return Err(GpuError::shape(
                    WHAT,
                    format!("{rows} rows by row tiles; they come in steps of 256"),
                ));
            }
        }
        act.fill(n_cols);
        Ok(())
    }

    pub(super) fn product(&self, stream: &CudaStream, a: ProductArgs<'_>) -> Result<(), GpuError> {
        let ProductArgs {
            w,
            act,
            route,
            rows,
            slots,
            max_tiles,
            slot_div,
            y,
        } = a;
        let a = act
            .native
            .as_ref()
            .ok_or_else(|| GpuError::shape("NVFP4 MMA", "activation K must divide 64"))?;
        let y = if route.dense && slot_div == 1 && route.filled == Some(slots as usize) {
            match self
                .dense
                .product(stream, w, (act, a), (rows, slots as usize), y)?
            {
                Some(y) => y,
                None => return Ok(()),
            }
        } else {
            y
        };
        let rt = rows.div_ceil(TILE_ROWS as u32);
        let grid = max_tiles
            .checked_mul(rt)
            .ok_or_else(|| GpuError::shape("NVFP4 MMA", "grid overflow"))?;
        let cfg = LaunchConfig1D::new(grid, TILE_THREADS, 0);
        macro_rules! launch {
            ($prepare:ident, $entry:ident, $y:expr) => {{
                let prep = self.module.$prepare(cfg)?;
                self.module.$entry(
                    stream,
                    &prep,
                    w.qs.buf(),
                    w.e.buf(),
                    w.scales.buf(),
                    &a.q,
                    &a.e,
                    &a.scale,
                    &route.cols,
                    &route.tiles,
                    &route.n_tiles,
                    rows,
                    (act.k / 64) as u32,
                    slots,
                    slot_div,
                    rt,
                    $y,
                )?;
            }};
        }
        match y {
            ProductOut::F32(y) => launch!(prepare_gemm_nvfp4_mma, gemm_nvfp4_mma, y),
            ProductOut::Bf16(y) => launch!(prepare_gemm_nvfp4_mma_bf16, gemm_nvfp4_mma_bf16, y),
        }
        Ok(())
    }

    /// The MXFP8 form of `n` f32 columns of `k` values of `x` into `form`
    /// ([`native::mxfp8_cols`]) over the checked launch `cfg`.
    pub(super) fn mxfp8_cols(
        &self,
        stream: &CudaStream,
        cfg: LaunchConfig1D,
        x: &DeviceBuffer<f32>,
        (k, n): (u32, u32),
        form: &mut ColsForm,
    ) -> Result<(), GpuError> {
        let prep = self.module.prepare_mxfp8_cols(cfg)?;
        let (qs, e) = (&mut form.words, &mut form.scales);
        self.module
            .mxfp8_cols(stream, &prep, x, k, n, qs, e, &mut form.refused)?;
        Ok(())
    }

    /// The W8A8 product of the E4M3 weight `w` ([`E4m3Scales::native`]) and
    /// `form`, the MXFP8 form of `x`'s columns, over the checked tile launch
    /// `t` ([`native::mxfp8_w8a8_gemm`], [`native::fp8_rows_w8a8_gemm`]).
    pub(super) fn mxfp8_w8a8(
        &self,
        stream: &CudaStream,
        w: E4m3Weight<'_>,
        x: &DeviceBuffer<f32>,
        form: &ColsForm,
        t: &TileLaunch,
        y: ProductOut<'_>,
    ) -> Result<(), GpuError> {
        let cfg = LaunchConfig1D::new(t.grid, MMA_THREADS, 0);
        let (m, qs, e) = (&self.module, w.qs.buf(), w.e.buf());
        let (xq, xe, refused) = (&form.words, &form.scales, &form.refused);
        let (rows, k, n) = (t.rows, t.k, t.n);
        macro_rules! launch {
            ($prepare:ident, $entry:ident, $y:expr) => {{
                let prep = m.$prepare(cfg)?;
                m.$entry(stream, &prep, qs, e, x, xq, xe, refused, rows, k, n, $y)?
            }};
        }
        match (w.scales, y) {
            (E4m3Scales::Mxfp8, ProductOut::F32(y)) => {
                launch!(prepare_mxfp8_w8a8_gemm, mxfp8_w8a8_gemm, y);
            }
            (E4m3Scales::Mxfp8, ProductOut::Bf16(y)) => {
                launch!(prepare_mxfp8_w8a8_gemm_bf16, mxfp8_w8a8_gemm_bf16, y);
            }
            (E4m3Scales::Mxfp6, ProductOut::F32(y)) => {
                launch!(prepare_mxfp6_w8a8_gemm, mxfp6_w8a8_gemm, y);
            }
            (E4m3Scales::Fp8Rows, ProductOut::F32(y)) => {
                launch!(prepare_fp8_rows_w8a8_gemm, fp8_rows_w8a8_gemm, y);
            }
            (E4m3Scales::Fp8Rows, ProductOut::Bf16(y)) => {
                launch!(prepare_fp8_rows_w8a8_gemm_bf16, fp8_rows_w8a8_gemm_bf16, y);
            }
            (scales @ E4m3Scales::Mxfp6, ProductOut::Bf16(_))
            | (scales @ E4m3Scales::Fp8B128, _) => {
                return Err(GpuError::shape(
                    "nvfp4mma::mxfp8_w8a8",
                    format!("no entry takes a weight of {scales:?} scales into these cells"),
                ));
            }
        }
        Ok(())
    }

    /// [`Self::mxfp8_w8a8`] with the shared norm `a.tail` under its gate at its
    /// store and the MXFP8 form of its output into `a.out`, which has room
    /// for it ([`native::mxfp8_w8a8_norm_gate`]); `a.z` is the exact
    /// replay's scratch.
    pub(super) fn mxfp8_w8a8_norm_gate(
        &self,
        stream: &CudaStream,
        a: NativeNormGateArgs<'_>,
    ) -> Result<(), GpuError> {
        let NativeNormGateArgs {
            w,
            x,
            form,
            t,
            z,
            tail,
            out: [yq, ye, yrefused],
        } = a;
        let cfg = LaunchConfig1D::new(t.grid, MMA_THREADS, 0);
        let prep = self.module.prepare_mxfp8_w8a8_norm_gate(cfg)?;
        let (qs, e) = (w.qs.buf(), w.e.buf());
        let (xq, xe, refused) = (&form.words, &form.scales, &form.refused);
        self.module.mxfp8_w8a8_norm_gate(
            stream,
            &prep,
            qs,
            e,
            x,
            xq,
            xe,
            refused,
            t.rows,
            t.k,
            t.n,
            tail.o,
            tail.w,
            tail.eps,
            gate_act(tail.gate),
            tail.fault,
            z,
            tail.y,
            yq,
            ye,
            yrefused,
        )?;
        Ok(())
    }

    /// `hc_gated_up_mma_mix_4` over the checked launch `a.cfg`, also writing
    /// `mixed`'s MXFP8 form into `a.planes`
    /// ([`native::hc_gated_up_mma_mix_4_mxfp8`]).
    pub(super) fn hc_up_mix_mxfp8(
        &self,
        stream: &CudaStream,
        a: HcUpMixArgs<'_>,
    ) -> Result<(), GpuError> {
        let HcUpMixArgs {
            cfg,
            w,
            lo,
            lo_words,
            lo_refused,
            xn,
            hidden,
            rank,
            m,
            fault,
            g,
            mixed,
            planes: [qs, e, refused],
        } = a;
        let prep = self.module.prepare_hc_gated_up_mma_mix_4_mxfp8(cfg)?;
        self.module.hc_gated_up_mma_mix_4_mxfp8(
            stream, &prep, w, lo, lo_words, lo_refused, xn, hidden, rank, m, fault, g, mixed, qs,
            e, refused,
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod scale_groups;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gemm::Gemm32Kernels;

    #[test]
    #[ignore = "needs a native FP4 card"]
    fn hw_native_activation_planes() -> Result<(), GpuError> {
        let gpu = crate::Gpu::new()?;
        let stream = gpu.stream();
        let kernels = Gemm32Kernels::load(gpu.context())?;
        let sink = gpu.unlabelled_sink();
        let bits = |xs: Vec<f32>| xs.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        // 8 columns run the 768-thread entry (`swiglu_nvfp4_32_wide`), 65 the 256-thread one: both against the two-launch reference.
        for (k, cols) in [64, 128, 192, 448, 2560, crate::tensor::Q8ACT_MAX_K]
            .into_iter()
            .flat_map(|k| [(k, 8), (k, WIDE_SWIGLU_COLS as usize + 1)])
        {
            let values: Vec<f32> = (0..cols * k)
                .map(|i| match i / k {
                    0 => 0.0,
                    1 => ((i * 37 % 257) as f32 - 128.0) / 64.0,
                    2 => f32::from_bits(1) * (i % 127) as f32,
                    3 => {
                        if i % k == 3 {
                            f32::NAN
                        } else {
                            0.0
                        }
                    }
                    4 => {
                        if i % k == 5 {
                            f32::INFINITY
                        } else {
                            1.0
                        }
                    }
                    5 => f32::MAX * ((i % 3) as f32 - 1.0),
                    // The column's largest block is its last, in the highest warp of a wide block.
                    7 => 1.0 + (i % k) as f32 / k as f32,
                    _ => ((i % 31) as f32 - 15.0) * 2.0f32.powi(-120),
                })
                .collect();
            let mut padded = Vec::with_capacity(values.len() + 1);
            padded.push(0.0);
            padded.extend_from_slice(&values);
            let parent = DeviceBuffer::from_host(stream, &padded)?;
            let input = crate::Window::<f32>::of(&parent, 4, values.len())?;
            let mut reference = GemmAct32::new(stream, cols, k)?;
            kernels.enqueue_quantize_gemm32(stream, &input, cols, &mut reference, sink)?;
            let reference_fault = gpu.take_fault()?;
            reference.native = Some(Act::new(stream, cols, k)?);
            kernels.native.quantize(stream, &mut reference)?;
            for only_native in [false, true] {
                let mut act = if only_native {
                    GemmAct32::new_native_input(stream, cols, k)?
                } else {
                    GemmAct32::new_routed(stream, cols, k)?
                };
                let graph = gpu.capture(|s| {
                    kernels.enqueue_quantize_gemm32(s, &input, cols, &mut act, sink)
                })?;
                assert_eq!(
                    graph.node_count(),
                    1,
                    "native input uses one quantizer launch"
                );
                graph.launch(stream)?;
                assert_eq!(gpu.take_fault()?, reference_fault);
                let (want, got) = (
                    reference.native.as_ref().unwrap(),
                    act.native.as_ref().unwrap(),
                );
                assert_eq!(got.q.to_host_vec(stream)?, want.q.to_host_vec(stream)?);
                assert_eq!(got.e.to_host_vec(stream)?, want.e.to_host_vec(stream)?);
                assert_eq!(
                    bits(got.scale.to_host_vec(stream)?),
                    bits(want.scale.to_host_vec(stream)?)
                );
                if only_native {
                    assert_eq!(
                        act.bytes(),
                        got.bytes(),
                        "a native input holds no Q8 planes"
                    );
                    let err = kernels
                        .enqueue_swiglu_quant32(stream, &input, &input, cols, &mut act, sink)
                        .expect_err("a SwiGLU into a native input");
                    assert!(
                        err.to_string().contains("a native FP4 scratch holds none"),
                        "{err}"
                    );
                } else {
                    assert_eq!(act.q.to_host_vec(stream)?, reference.q.to_host_vec(stream)?);
                    assert_eq!(
                        bits(act.d.to_host_vec(stream)?),
                        bits(reference.d.to_host_vec(stream)?)
                    );
                    assert_eq!(act.s.to_host_vec(stream)?, reference.s.to_host_vec(stream)?);
                }
                println!(
                    "native_activation k={k} cols={cols} only_native={only_native} bytes={} fp4_codes_scales_equal=true quantizer_nodes=1 PASS",
                    act.bytes()
                );
            }
            // PIN(2026-10-31): routed quantize coverage retires with its route ABI; nvfp4_gate_up
            // checks inactive slots.
        }
        Ok(())
    }

    /// The fused gate and up launch's two block orders write the same planes, bit for bit, at one column to a unit's
    /// tiles, over weights whose block scales span the frames ([`lift_column`] moves most steps), with a zero, a
    /// subnormal and a refused column; and the planes are not empty. The routed order is held to the split launches'
    /// codes by `gate_gemm`'s `nvfp4_gate_up`.
    #[test]
    #[ignore = "needs a native FP4 card"]
    fn hw_fused_gate_up_writes_one_set_of_planes_in_either_order() -> Result<(), GpuError> {
        use crate::gemm::{Gemm32Weight, GemmInput, GemmKernels};
        use crate::mxfp4_sel::Nvfp4Stack;
        use crate::tensor::DeviceTensor;
        let gpu = crate::Gpu::new()?;
        let stream = gpu.stream();
        let kernels = Gemm32Kernels::load(gpu.context())?;
        let routes = GemmKernels::load(gpu.context())?;
        let sink = gpu.unlabelled_sink();
        let bits = |xs: Vec<f32>| xs.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut word = move || {
            seed ^= seed >> 12;
            seed ^= seed << 25;
            seed ^= seed >> 27;
            (seed.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 32) as u32
        };
        // 78 quads of frames a column (a 19,968-row block), one, and an odd count with an odd K walk.
        for (rows, k, cols) in [
            (19_968usize, 256usize, 512usize),
            (256, 128, 1),
            (256, 128, 65),
            (1_280, 192, 200),
        ] {
            let mut stack = || -> Result<_, GpuError> {
                let q: Vec<u32> = (0..rows * k / 8).map(|_| word()).collect();
                let e: Vec<u32> = (0..rows * k / 64)
                    .map(|_| u32::from_le_bytes(word().to_le_bytes().map(|b| 0x10 + b % 0x50)))
                    .collect();
                Ok((
                    DeviceTensor::upload(stream, &q, rows, k / 8)?,
                    DeviceTensor::upload(stream, &e, rows, k / 64)?,
                    DeviceTensor::upload(stream, &[0.01f32], 1, 1)?,
                ))
            };
            let (gate, up) = (stack()?, stack()?);
            let xs: Vec<f32> = (0..cols * k)
                .map(|i| match (i / k) % 7 {
                    1 => 0.0,
                    2 => f32::from_bits(1) * (i % 127) as f32,
                    3 if i / k == 3 && i % k == 5 => f32::NAN,
                    _ => ((i * 37 % 257) as f32 - 128.0) / 64.0,
                })
                .collect();
            let x_d = DeviceBuffer::from_host(stream, &xs)?;
            let mut x = GemmAct32::new_native_input(stream, cols, k)?;
            kernels.enqueue_quantize_gemm32(stream, &x_d, cols, &mut x, sink)?;
            let _ = gpu.take_fault()?;
            let mut route = GemmRoute::new(stream, cols, 1)?;
            routes.enqueue_route_dense(stream, cols, &mut route, sink)?;
            let mut runs = Vec::new();
            for order in [BlockOrder::Tiles, BlockOrder::Rows] {
                let mut act = GemmAct32::new_gate_up_output(stream, cols, rows)?;
                kernels.enqueue_gate_up_fused32(
                    stream,
                    [
                        Gemm32Weight::Nvfp4Planes(Nvfp4Stack {
                            qs: &gate.0,
                            e: &gate.1,
                            scales: &gate.2,
                        }),
                        Gemm32Weight::Nvfp4Planes(Nvfp4Stack {
                            qs: &up.0,
                            e: &up.1,
                            scales: &up.2,
                        }),
                    ],
                    rows,
                    (&x, &route, GemmInput::PerSlot),
                    (&mut act, order),
                    sink,
                )?;
                let fault = gpu.take_fault()?;
                let native = act.native.as_ref().expect("a native scratch");
                let arrivals = native
                    .gate_up
                    .as_ref()
                    .expect("the frames")
                    .arrivals
                    .to_host_vec(stream)?;
                assert!(
                    arrivals.iter().all(|&n| n == 0),
                    "{order:?}: arrivals left counted"
                );
                runs.push((
                    native.q.to_host_vec(stream)?,
                    native.e.to_host_vec(stream)?,
                    bits(native.scale.to_host_vec(stream)?),
                    fault,
                ));
            }
            let (tiles, by_rows) = (&runs[0], &runs[1]);
            assert!(tiles.0.iter().any(|&w| w != 0) && tiles.1.iter().any(|&w| w != 0));
            assert_eq!(
                tiles.3, by_rows.3,
                "rows={rows} k={k} cols={cols}: the fault word"
            );
            for (name, a, b) in [
                ("codes", &tiles.0, &by_rows.0),
                ("scale words", &tiles.1, &by_rows.1),
                ("column scales", &tiles.2, &by_rows.2),
            ] {
                let off = a.iter().zip(b).filter(|(a, b)| a != b).count();
                assert_eq!(
                    off,
                    0,
                    "rows={rows} k={k} cols={cols}: {name} differ in {off} of {}",
                    a.len()
                );
            }
            println!(
                "fused_gate_up rows={rows} k={k} cols={cols} orders_equal=true fault={:?} PASS",
                tiles.3
            );
        }
        Ok(())
    }

    /// The joined norm launch leaves the joined rows and every plane of the split launches (`enqueue_gated_join`,
    /// `enqueue_rms_norm`, `enqueue_quantize_gemm32`) bit for bit, on a scratch with the Q8 planes and on one without, with a
    /// zero row, a row whose join is not finite and one of large values among them, at one row to past a wave of blocks.
    #[test]
    #[ignore = "needs a native FP4 card"]
    fn hw_joined_norm_is_the_three_launches() -> Result<(), GpuError> {
        use crate::elem::GatedJoin;
        use crate::gemm::JoinNorm32Args;
        let gpu = crate::Gpu::new()?;
        let stream = gpu.stream();
        let kernels = Gemm32Kernels::load(gpu.context())?;
        let sink = gpu.unlabelled_sink();
        let bits = |xs: Vec<f32>| xs.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        for (k, m, q8) in [
            (6_656usize, 9usize, true),
            (6_656, 700, false),
            (7_168, 3, false),
            (192, 1, true),
        ] {
            let wave = |i: usize, by: usize| ((i * by % 509) as f32 - 254.0) / 97.0;
            let branch: Vec<f32> = (0..m * k)
                .map(|i| match i / k {
                    1 => 0.0,
                    2 if i % k == k - 1 => f32::INFINITY,
                    r => wave(i, 31) * (1 << (r % 11)) as f32,
                })
                .collect();
            let residual: Vec<f32> = (0..m * k)
                .map(|i| if i / k == 1 { 0.0 } else { wave(i, 57) })
                .collect();
            let gain: Vec<f32> = (0..k).map(|i| 0.5 + wave(i, 13).abs()).collect();
            let scale: Vec<f32> = (0..k).map(|i| 0.9 + wave(i, 7) / 40.0).collect();
            let next: Vec<f32> = (0..k).map(|i| 0.7 + wave(i, 11) / 9.0).collect();
            let up = |v: &[f32]| DeviceBuffer::from_host(stream, v);
            let (branch, residual, next) = (up(&branch)?, up(&residual)?, up(&next)?);
            let join = GatedJoin::load(stream, &gain, &scale, 1e-5)?;
            let scratch = || {
                if q8 {
                    GemmAct32::new_routed(stream, m, k)
                } else {
                    GemmAct32::new_native_input(stream, m, k)
                }
            };
            let rows = |n: usize| DeviceBuffer::<f32>::zeroed(stream, n * k);
            let (mut y, mut xn, mut want) = (rows(m)?, rows(m)?, scratch()?);
            gpu.elem()
                .enqueue_gated_join(stream, &join, (&branch, &residual), m, &mut y)?;
            gpu.elem()
                .enqueue_rms_norm(stream, &y, &next, 1e-6, k, m, &mut xn)?;
            kernels.enqueue_quantize_gemm32(stream, &xn, m, &mut want, sink)?;
            let apart = gpu.take_fault()?.is_some();
            let (mut yj, mut got) = (rows(m)?, scratch()?);
            kernels.enqueue_gated_join_rms32(
                stream,
                JoinNorm32Args {
                    join: &join,
                    branch: &branch,
                    residual: &residual,
                    next_gain: &next,
                    norm_eps: 1e-6,
                    m,
                    fault: sink,
                    y: &mut yj,
                },
                &mut got,
            )?;
            let joined = gpu.take_fault()?.is_some();
            assert_eq!(
                (apart, joined),
                (m > 2, m > 2),
                "k={k} m={m}: a fault raised"
            );
            assert_eq!(got.filled(), m);
            assert_eq!(
                bits(y.to_host_vec(stream)?),
                bits(yj.to_host_vec(stream)?),
                "k={k} m={m}: the joined rows"
            );
            let planes = |a: &GemmAct32| -> Result<_, GpuError> {
                let n = a.native.as_ref().expect("a native scratch");
                Ok((
                    n.q.to_host_vec(stream)?,
                    n.e.to_host_vec(stream)?,
                    bits(n.scale.to_host_vec(stream)?),
                    a.q.to_host_vec(stream)?,
                    bits(a.d.to_host_vec(stream)?),
                    a.s.to_host_vec(stream)?,
                ))
            };
            let (a, b) = (planes(&want)?, planes(&got)?);
            assert!(a.0.iter().any(|&w| w != 0), "k={k} m={m}: empty codes");
            assert!(a == b, "k={k} m={m} q8={q8}: the planes differ");
            println!("joined_norm k={k} m={m} q8={q8} planes_equal=true fault={joined} PASS");
        }
        Ok(())
    }
}
