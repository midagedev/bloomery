//! Device-callable kernel cores, kept outside any `#[cuda_module]` so more
//! than one kernel — a per-op wrapper and a fused block kernel — can call the
//! same body (docs/gpu-design.md decision 6). The codegen backend compiles
//! whatever a `#[kernel]` reaches, so these are ordinary functions; they must
//! stay free of host-only constructs (allocation, panicking bounds checks on
//! the hot path, std I/O).
//!
//! Contract: cores take values and return values; wrappers read thread/lane
//! indices and bounds, perform every memory access, and store. The one
//! established exception is `q4k_a_chain`, which loads its own q8 window and
//! predates the rule (measured on the 3090 with the loads inside).

use cuda_device::convert::cvt_f32_f16x2_lo;
use cuda_device::dotprod::dp4a_s32;
use cuda_device::float::{add_rn_f32, fma_rn_f32, mul_rn_f32};
use cuda_device::prmt::prmt;
use cuda_device::ptx_asm;

// ---- shared ----

/// IEEE-754 half to float, integer-only so no `f16` feature gate is needed
/// on either side of the unified compilation, and bit-identical to
/// `gguf::quant::half_to_f32` — the transcription gate-1-1 pins against
/// ggml's own table — on all 65,536 patterns, NaN payloads included.
/// `gate_p4`'s `half_decode` asserts that whole space. The hardware's
/// one-instruction `cvt.f32.f16` (`flash::half_bits_to_f32`) agrees on every
/// finite and infinite input but canonicalizes NaN payloads.
///
/// That makes the hardware convert a substitute exactly where the value
/// cannot be a NaN, and nowhere else. `q3k_sb_decode` takes it for the Q3_K
/// super-block scale: a scale read from a GGUF is
/// finite or the model's output is not a number, and ik reads the same field
/// with `__half2float`. Q4_K's `d`/`dmin`, Q6_K's inline decode and
/// `gate_p4`'s whole-space assertion still call this function, and
/// `gate_p6`'s `q3k_half_decode_shape` is what keeps the split from drifting
/// silently — no `clz` in the Q3_K entries, `clz` still present in the
/// others. A site where the payload could carry meaning keeps the software
/// path.
#[inline(always)]
pub fn half_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x3ff) as u32;
    let mag = if exp == 0x1f {
        0x7f800000 | (mant << 13)
    } else if exp == 0 {
        if mant == 0 {
            0
        } else {
            let mut e = 127 - 14;
            let mut m = mant;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            (e << 23) | ((m & 0x3ff) << 13)
        }
    } else {
        ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(sign | mag)
}

/// A 16-entry int8 code table as the four little-endian words
/// [`table16_word`] permutes: entries `4i .. 4i + 4` in word `i`.
pub(crate) const fn table16(k: &[i8; 16]) -> [u32; 4] {
    const fn word(k: &[i8; 16], i: usize) -> u32 {
        (k[4 * i] as u8 as u32)
            | ((k[4 * i + 1] as u8 as u32) << 8)
            | ((k[4 * i + 2] as u8 as u32) << 16)
            | ((k[4 * i + 3] as u8 as u32) << 24)
    }
    [word(k, 0), word(k, 1), word(k, 2), word(k, 3)]
}

/// The eight 4-bit codes of one word decoded through a 16-entry table `t`
/// ([`table16`]) to int8 values: the low nibbles of its four bytes, then the
/// high nibbles, each as four bytes in byte order. The one decode of a
/// nibble code word: FP4's E2M1 table (`mxfp4`, MXFP4 and NVFP4) and IQ4's
/// `kvalues_iq4nl` (`iq`) call it.
///
/// A register table read by byte permute: `prmt` in its generic mode indexes
/// eight bytes of two words with the low three bits of each selector nibble
/// (bit 3 would ask for sign replication, so it is masked off), once into
/// the codes `0..8` and once into `8..16`; a third permute picks between the
/// two by each code's bit 3, and two more gather the low and the high
/// nibbles. No memory is touched: a shared table would cost a load per code.
#[inline(always)]
pub(crate) fn table16_word(qs: u32, t: [u32; 4]) -> (u32, u32) {
    let sel = qs & 0x7777_7777;
    let pick = 0x3210_3210 | ((qs & 0x8888_8888) >> 1);
    let a = prmt(prmt(t[0], t[1], sel), prmt(t[2], t[3], sel), pick);
    let b = prmt(
        prmt(t[0], t[1], sel >> 16),
        prmt(t[2], t[3], sel >> 16),
        pick >> 16,
    );
    (prmt(a, b, 0x6420), prmt(a, b, 0x7531))
}

/// The u32 at a byte window sitting 2 mod 4, assembled from the two aligned
/// words that cover it (Q3_K and Q6_K super-blocks are 110/210 bytes).
#[inline(always)]
pub(crate) fn funnel16(lo: u32, hi: u32) -> u32 {
    (lo >> 16) | (hi << 16)
}

/// The global-space address of `p`, for a PTX instruction on the global
/// state space. Public for the family crates' kernels (`bloomery_gpu_mistral5::gdp`).
#[inline(always)]
#[allow(
    clippy::not_unsafe_ptr_arg_deref,
    reason = "a register-only address conversion: the asm reads the pointer's bits, never its memory"
)]
pub fn global_addr<T>(p: *const T) -> u64 {
    let g: u64;
    // SAFETY: a register-only address conversion; nothing is dereferenced.
    unsafe {
        ptx_asm!(
            "cvta.to.global.u64 %0, %1;",
            out("=l") g,
            in("l") p,
            options(register_only),
        );
    }
    g
}

/// Let the grids that depend on this one start (`crate::overlap`): a kernel that loads weights before it waits calls it
/// first of all, so a dependent of the same kind is set up while it runs. Nothing on a target below sm_90, or where no
/// dependent stands behind a programmatic edge.
#[inline(always)]
pub(crate) fn next_may_start() {
    // SAFETY: a dependent that starts now waits for this grid's end before it reads what this grid writes: only an
    // entry that waits is launched behind a programmatic edge (`crate::overlap`).
    #[cfg(bloomery_grid_wait)]
    unsafe {
        cuda_device::grid::dependency::trigger_dependents()
    };
}

/// Hold this thread until the grids this one depends on have ended and their writes are there. An entry that calls it is
/// launched early (`crate::overlap`), so the call stands before the first read of anything a launch writes and before
/// the first write, on every path that has one; ahead of it stand loads of weights, and of what names them where the
/// launch that writes that has ended before any grid this one depends on starts. It orders only the loads of slices
/// handed to [`still_written`].
#[inline(always)]
pub(crate) fn wait_for_last() {
    // SAFETY: the instruction waits and orders memory; it has no operand and no effect behind an ordinary edge.
    #[cfg(bloomery_grid_wait)]
    unsafe {
        cuda_device::grid::dependency::wait()
    };
}

/// Take `x` as memory that grids write while this one already runs: an early entry (`crate::overlap`) hands it every slice
/// one of the grids it waits for may write, ahead of its loads. A slice of a kernel's arguments that the kernel only
/// reads is compiled as memory nothing writes for as long as the kernel runs, to `ld.global.nc`. The memory model leaves
/// that load out (PTX ISA, 8.1), and the assembler lifts it over `griddepcontrol.wait`: a whole first pass then reads
/// what the grid before is still writing, whatever the order in the source. The address given to an opaque instruction
/// withdraws the promise, the loads are plain `ld.global`, and the wait holds them. It is a comment in the PTX and no
/// instruction.
#[inline(always)]
pub(crate) fn still_written<T>(x: &[T]) {
    #[cfg(bloomery_grid_wait)]
    // SAFETY: the text is a comment: nothing is read, written or executed.
    unsafe {
        ptx_asm!("// %0 is written while this grid runs", in("l") x.as_ptr())
    };
    #[cfg(not(bloomery_grid_wait))]
    let _ = x;
}

/// Ask L2 for the 128-byte lines that hold the `bytes` bytes of `w` from byte
/// `byte0` on, one line per lane per pass of the warp. A gemv warp walks its
/// row with few loads in flight per lane; issuing the row's lines first lets
/// the walk's loads hit L2. A hint only: it reads nothing into registers and
/// changes no value. It pays where a launch leaves the memory idle between its
/// passes: the entries an integrated device launches (the `_prefetch` gemvs,
/// [`crate::row_prefetch`], and the fused HC up and mix, which asks for the
/// normed streams its mix reads while its MMA runs), and `f32_gemv_mcol` of a
/// few rows.
///
/// The caller keeps the range inside `w`. The first line can start before
/// `byte0`, and before `w` itself when `w` is a window into a larger buffer;
/// it is the line that holds `byte0`, and a line never crosses a page.
#[inline(always)]
pub(crate) fn l2_prefetch<T>(w: &[T], byte0: usize, bytes: usize, lane: usize) {
    let g = global_addr(w.as_ptr().cast::<u8>().wrapping_add(byte0));
    let end = g + bytes as u64;
    let mut a = (g & !127) + 128 * lane as u64;
    while a < end {
        // SAFETY: a prefetch hint at a global line that holds bytes of the
        // range (caller's contract), so it lies in a mapped page; it writes
        // no register.
        unsafe {
            ptx_asm!("prefetch.global.L2 [%0];", in("l") a);
        }
        a += 32 * 128;
    }
}

/// [`l2_prefetch`] over a whole block of `threads`: one line per thread per pass, for an entry whose
/// one block reads many rows (a warp's 32 lines a pass would take a pass a row).
#[inline(always)]
pub(crate) fn l2_prefetch_block<T>(
    w: &[T],
    byte0: usize,
    bytes: usize,
    (tid, threads): (usize, usize),
) {
    let g = global_addr(w.as_ptr().cast::<u8>().wrapping_add(byte0));
    let end = g + bytes as u64;
    let mut a = (g & !127) + 128 * tid as u64;
    while a < end {
        // SAFETY: a prefetch hint at a global line that holds bytes of the
        // range (caller's contract, `l2_prefetch`'s), so it lies in a mapped
        // page; it writes no register.
        unsafe {
            ptx_asm!("prefetch.global.L2 [%0];", in("l") a);
        }
        a += 128 * threads as u64;
    }
}

// ---- q8_1 activation quantizer (q3k_quantize_q8_1) ----

/// One lane's four consecutive values of a 128-value block, quantized to
/// q8_1 with the block scale d = amax/127 (the caller reduces amax over the
/// warp): the packed little-endian byte word, and the lane-local signed
/// quad sum the s8 butterfly starts from.
#[inline(always)]
pub fn q8_quad(v: [f32; 4], d: f32) -> (u32, i32) {
    let q0 = ((v[0] / d).round().clamp(-127.0, 127.0) as i32 as u32) & 0xff;
    let q1 = ((v[1] / d).round().clamp(-127.0, 127.0) as i32 as u32) & 0xff;
    let q2 = ((v[2] / d).round().clamp(-127.0, 127.0) as i32 as u32) & 0xff;
    let qw = ((v[3] / d).round().clamp(-127.0, 127.0) as i32 as u32) & 0xff;
    let word = q0 | (q1 << 8) | (q2 << 16) | (qw << 24);
    let g = (q0 as i8 as i32) + (q1 as i8 as i32) + (q2 as i8 as i32) + (qw as i8 as i32);
    (word, g)
}

/// q3 slot of value-order word v4: the gemv reads the u64 pair at slot
/// 64*grp + 32p + lane, so the permutation is per 2-super-block group;
/// v4's bit 3 selects the lo/hi half of the slot and is dropped here (the
/// store combines this lane's word with its lane^8 partner's).
#[inline(always)]
pub(crate) fn q3_slot(v4: u32) -> u32 {
    64 * (v4 >> 7) + 32 * ((v4 >> 4) & 1) + 16 * ((v4 >> 6) & 1) + 8 * ((v4 >> 5) & 1) + (v4 & 7)
}

/// q4 slot of v4: the gemv reads word i of iteration it at 256*it + 32*i +
/// lane — a permutation per 4-super-block group.
#[inline(always)]
pub(crate) fn q4_slot(v4: u32) -> u32 {
    256 * (v4 >> 8) + 32 * (v4 & 7) + 8 * ((v4 >> 6) & 3) + ((v4 >> 3) & 7)
}

/// q6 slot of v4: the gemv reads word i of iteration it at 128*it + 32*i +
/// lane — a permutation per 2-super-block group.
#[inline(always)]
pub(crate) fn q6_slot(v4: u32) -> u32 {
    128 * (v4 >> 7) + 32 * (v4 & 3) + 16 * ((v4 >> 6) & 1) + ((v4 >> 2) & 15)
}

// ---- Q4_K ----

/// SWAR nibble decode: q4k weight nibble - 8 per byte (see the Q3_K
/// bias trick). Called eight times per iteration on the hoisted qs
/// words instead of once per (column, word) — the per-column re-decode
/// was half of q4k's per-column instruction count and with it twice
/// attnstk's M>1 marginal cost.
#[inline(always)]
pub(crate) fn q4k_nibble(qsw: u32, nib_sh: u32) -> u32 {
    ((((qsw >> nib_sh) & 0x0f0f0f0f) | 0x80808080).wrapping_sub(0x08080808)) ^ 0x80808080
}

/// One lane's A chain: its eight hoisted vi words against the
/// q4-permuted q8 window at base `qb`, word i at qb + 32i (so each of
/// the eight loads is 32 lane-consecutive words across the warp).
/// SAFETY: callers keep `qb + 7*32` inside one column's q8 words.
#[inline(always)]
pub(crate) fn q4k_a_chain(vi: &[u32; 8], q: &[u32], qb: usize) -> i32 {
    // SAFETY: qb + 224 stays inside the caller's column span by this fn's
    // contract: within quad group g the largest qb is 256*g + 31, so the
    // last load is at 256*g + 255 < 256*ceil(n_sb/4), the column's words.
    let (w0, w1, w2, w3, w4, w5, w6, w7) = unsafe {
        (
            *q.get_unchecked(qb),
            *q.get_unchecked(qb + 32),
            *q.get_unchecked(qb + 64),
            *q.get_unchecked(qb + 96),
            *q.get_unchecked(qb + 128),
            *q.get_unchecked(qb + 160),
            *q.get_unchecked(qb + 192),
            *q.get_unchecked(qb + 224),
        )
    };
    let a = dp4a_s32(vi[0], w0, 0);
    let a = dp4a_s32(vi[1], w1, a);
    let a = dp4a_s32(vi[2], w2, a);
    let a = dp4a_s32(vi[3], w3, a);
    let a = dp4a_s32(vi[4], w4, a);
    let a = dp4a_s32(vi[5], w5, a);
    let a = dp4a_s32(vi[6], w6, a);
    dp4a_s32(vi[7], w7, a)
}

/// get_scale_min_k4(s) against the three scale words of the super-block
/// (scales[12] @ +4): scales bytes s and s+4 live in (w1,w2) for s<4 and
/// (w2,w3) for s>=4; the s>=4 branch borrows bytes s-4 and s for the 6-bit
/// high parts.
#[inline(always)]
pub(crate) fn q4k_scale_min(s: usize, w1: u32, w2: u32, w3: u32) -> (i32, i32) {
    if s < 4 {
        let sh = 8 * s as u32;
        (((w1 >> sh) & 63) as i32, ((w2 >> sh) & 63) as i32)
    } else {
        let sh = 8 * (s - 4) as u32;
        let qs = (w2 >> sh) & 0xff; // scales byte s
        let qs4 = (w3 >> sh) & 0xff; // scales byte s+4
        let qsm = (w1 >> sh) & 0xff; // scales byte s-4
        (
            ((qs4 & 0x0f) as i32) | (((qsm >> 6) as i32) << 4),
            ((qs4 >> 4) as i32) | (((qs >> 6) as i32) << 4),
        )
    }
}

/// Column-independent chain coefficients of one sub-block: the dot on
/// quantized activations is d8*(cda*A + cdb*B) with A = dp4a(nib-8, q8)
/// and B = sum q8 — the -8 offset moves 8*B between the chains.
#[inline(always)]
pub(crate) fn q4k_coeff(d: f32, dmin: f32, sc: i32, mi: i32) -> (f32, f32) {
    let cda = d * sc as f32;
    let cdb = 8.0 * d * sc as f32 - dmin * mi as f32;
    (cda, cdb)
}

/// One sub-block's dot before its q8_1 block scale: fma(cda, A, cdb·B), the
/// B product rounded first, both operations spelled. Both Q4_K walks form
/// every term here.
#[inline(always)]
pub(crate) fn q4k_sub_value(a: i32, b: i32, cda: f32, cdb: f32) -> f32 {
    fma_rn_f32(cda, a as f32, mul_rn_f32(cdb, b as f32))
}

/// One step of a Q4_K row walk's accumulator: `f + round(e·x)` when
/// `split`, else `fma(e, x, f)`, every operation spelled. In each pair of
/// iterations `2j, 2j + 1` of the guard-free prefix (`2j + 2 <= n_sb / 4`)
/// the first term splits, while the pair's second term and each term of the
/// guarded tail take one fused multiply-add. Which terms split is a sum
/// order, as [`Q4K_ITER_UNROLL`] is: every Q4_K bit pin and the host mirror
/// (`qdot`'s `card_q4k_lane_walk`) hold this one. The m-column walk folds
/// every term here and [`q4k_row_dot_1col`] spells the same steps, so column
/// c of an m-column launch is the one-column launch of that column bit for
/// bit; `gate_mcol` pins it on every K the step runs.
#[inline(always)]
pub(crate) fn q4k_acc(f: f32, x: f32, e: f32, split: bool) -> f32 {
    if split {
        add_rn_f32(f, mul_rn_f32(e, x))
    } else {
        fma_rn_f32(e, x, f)
    }
}

/// [`q4k_sb_decode`] with the word loads only: the decode the K-quant walks
/// ([`crate::kquant::walk`]) run, whose tiled and arena entries hold more
/// live values than the gemv cores and spill under the wide loads' extra
/// registers. Same words, same outputs.
///
/// SAFETY: as [`q4k_sb_decode`].
#[inline(always)]
pub(crate) fn q4k_sb_decode_words(w: &[u32], wk: usize, s: usize) -> ([u32; 8], f32, f32) {
    // SAFETY: wk + 3 <= wk + 35, inside `w` by this fn's contract.
    let (w0, w1, w2, w3) = unsafe {
        (
            *w.get_unchecked(wk),
            *w.get_unchecked(wk + 1),
            *w.get_unchecked(wk + 2),
            *w.get_unchecked(wk + 3),
        )
    };
    let d = half_to_f32((w0 & 0xffff) as u16);
    let dmin = half_to_f32((w0 >> 16) as u16);
    let (sc, mi) = q4k_scale_min(s, w1, w2, w3);
    let (cda, cdb) = q4k_coeff(d, dmin, sc, mi);
    let qsk = wk + 4 + 8 * (s >> 1);
    let nib_sh = (s as u32 & 1) * 4;
    // SAFETY: qsk + 7 <= wk + 35, the same bound as w0..w3 above.
    let vi = unsafe {
        [
            q4k_nibble(*w.get_unchecked(qsk), nib_sh),
            q4k_nibble(*w.get_unchecked(qsk + 1), nib_sh),
            q4k_nibble(*w.get_unchecked(qsk + 2), nib_sh),
            q4k_nibble(*w.get_unchecked(qsk + 3), nib_sh),
            q4k_nibble(*w.get_unchecked(qsk + 4), nib_sh),
            q4k_nibble(*w.get_unchecked(qsk + 5), nib_sh),
            q4k_nibble(*w.get_unchecked(qsk + 6), nib_sh),
            q4k_nibble(*w.get_unchecked(qsk + 7), nib_sh),
        ]
    };
    (vi, cda, cdb)
}

/// Four words at global address `g` in one 128-bit load, cache-streaming
/// (`.cs`, evict-first): a weight word is read once a step, so its lines
/// leave room for the ones read again.
///
/// # Safety
///
/// `g` is 16-byte aligned and addresses four words of global memory.
#[inline(always)]
unsafe fn ld4_u32(g: u64) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    // SAFETY: the caller's contract.
    unsafe {
        ptx_asm!(
            "ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];",
            out("=r") a,
            out("=r") b,
            out("=r") c,
            out("=r") d,
            in("l") g,
        );
    }
    [a, b, c, d]
}

/// Word `i` of `w` in one cache-streaming (`.cs`, evict-first) load: the
/// Q6_K walks' weight words, read once a step like the Q4_K walk's
/// ([`ld4_u32`]).
///
/// # Safety
///
/// `i < w.len()`.
#[inline(always)]
pub(crate) unsafe fn ldcs(w: &[u32], i: usize) -> u32 {
    let g = global_addr(w.as_ptr()) + 4 * i as u64;
    let a: u32;
    // SAFETY: the caller's contract puts word i inside `w`.
    unsafe {
        ptx_asm!("ld.global.cs.u32 %0, [%1];", out("=r") a, in("l") g);
    }
    a
}

/// Everything one Q4_K super-block yields before a column is named: the
/// eight SWAR-decoded qs words every column's A chain reuses, and the two
/// chain coefficients of this lane's sub-block. `wk` is the super-block's
/// word base in `w` and `s` the lane's sub-block within it. The whole
/// decode lives here so the single-column body and the m-column body cannot
/// drift apart.
///
/// SAFETY: callers keep `wk + 35` — the super-block's last word — inside
/// `w`.
#[inline(always)]
pub(crate) fn q4k_sb_decode(w: &[u32], wk: usize, s: usize) -> ([u32; 8], f32, f32) {
    // A super-block's header and each lane's qs window sit 0 and 4 + 8·(s/2)
    // words past `wk`, so where the header starts on a 16-byte boundary each
    // is one 128-bit load (every walk's `wk` is a multiple of the 36-word
    // super-block, so that is wherever `w` itself is aligned); elsewhere the
    // word loads.
    let g = global_addr(w.as_ptr());
    let gk = g + 4 * wk as u64;
    let wide = gk & 15 == 0;
    let qsk = wk + 4 + 8 * (s >> 1);
    let (h, qs) = if wide {
        // SAFETY: gk is 16-byte aligned and qsk - wk a multiple of 4, so each
        // address is too; wk + 3 and qsk + 7 <= wk + 35 are inside `w` by
        // this fn's contract.
        unsafe {
            let h = ld4_u32(gk);
            let a = ld4_u32(g + 4 * qsk as u64);
            let b = ld4_u32(g + 4 * (qsk + 4) as u64);
            (h, [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]])
        }
    } else {
        // SAFETY: wk + 3 and qsk + 7 <= wk + 35, inside `w` by this fn's
        // contract.
        unsafe {
            (
                [
                    *w.get_unchecked(wk),
                    *w.get_unchecked(wk + 1),
                    *w.get_unchecked(wk + 2),
                    *w.get_unchecked(wk + 3),
                ],
                [
                    *w.get_unchecked(qsk),
                    *w.get_unchecked(qsk + 1),
                    *w.get_unchecked(qsk + 2),
                    *w.get_unchecked(qsk + 3),
                    *w.get_unchecked(qsk + 4),
                    *w.get_unchecked(qsk + 5),
                    *w.get_unchecked(qsk + 6),
                    *w.get_unchecked(qsk + 7),
                ],
            )
        }
    };
    // d/dmin word + the 12 scale bytes in words 1..3.
    let [w0, w1, w2, w3] = h;
    let d = half_to_f32((w0 & 0xffff) as u16);
    let dmin = half_to_f32((w0 >> 16) as u16);

    let (sc, mi) = q4k_scale_min(s, w1, w2, w3);
    // Column-independent chain coefficients.
    let (cda, cdb) = q4k_coeff(d, dmin, sc, mi);

    // qs word base: 8 words from super-block word 4 + 8*(s>>1); nibble
    // select is the sub-block parity, 0 (low) or 4 (high). Hoisted:
    // the window and its SWAR decode are column-independent, so
    // decode once per iteration and let every column's A chain reuse the
    // registers.
    let nib_sh = (s as u32 & 1) * 4;
    let vi = [
        q4k_nibble(qs[0], nib_sh),
        q4k_nibble(qs[1], nib_sh),
        q4k_nibble(qs[2], nib_sh),
        q4k_nibble(qs[3], nib_sh),
        q4k_nibble(qs[4], nib_sh),
        q4k_nibble(qs[5], nib_sh),
        q4k_nibble(qs[6], nib_sh),
        q4k_nibble(qs[7], nib_sh),
    ];
    (vi, cda, cdb)
}

/// One iteration's term of a single-column Q4_K row walk: the super-block
/// `sbp`'s decode, this lane's A chain against column `col0`'s q8 window,
/// and the sub-block sum, as the sub-block value ([`q4k_sub_value`]) and
/// block scale the walk folds with [`q4k_acc`]'s rounding. Every load the
/// iteration makes is in here, and none of the walk's accumulation is —
/// which is what lets the walk issue several iterations' loads before the
/// first add.
///
/// SAFETY: callers guarantee `sbp < n_sb` and the buffer lengths of
/// [`q4k_row_dot`] at `m_cols` 1.
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
)]
#[inline(always)]
fn q4k_iter_term(
    w: &[u32],
    q: &[u32],
    s8: &[i32],
    d8: &[f32],
    n_sb: usize,
    it: u32,
    row_abs: usize,
    qb0: usize,
    s8b0: usize,
    d8b0: usize,
    s: usize,
    grp: usize,
    lane: usize,
) -> (f32, f32) {
    let sbp = 4 * it as usize + grp;
    // SAFETY: sbp < n_sb by this fn's contract, so the super-block's words
    // wk..wk+35 are inside row `row_abs` of `w`.
    let (vi, cda, cdb) = q4k_sb_decode(w, row_abs * 36 * n_sb + 36 * sbp, s);
    let qb = 256 * it as usize + lane;
    let s8b = 32 * it as usize + lane;
    let d8b = 2 * sbp + (s >> 2);
    let a = q4k_a_chain(&vi, q, qb0 + qb);
    // SAFETY: sbp < n_sb keeps s8b < 8*n_sb, and s8.len() >=
    // (col0+1)*8*n_sb by the contract.
    let b = unsafe { *s8.get_unchecked(s8b0 + s8b) };
    // SAFETY: sbp < n_sb keeps d8b < 2*n_sb, and d8.len() >=
    // (col0+1)*2*n_sb by the contract.
    let e0 = unsafe { *d8.get_unchecked(d8b0 + d8b) };
    (q4k_sub_value(a, b, cda, cdb), e0)
}

/// Iterations of the single-column Q4_K walk whose loads are issued before
/// the first multiply-add that consumes them. The walk is a dependent chain
/// — every iteration's addresses are known in advance but its term feeds
/// the next add — so with one iteration in flight a lane can pay a memory
/// round trip per iteration. Issuing this many iterations' loads first is
/// what turns that walk into a bandwidth problem; it does not touch the
/// accumulation order, which stays increasing in the iteration index.
///
/// Q3_K has no such constant on purpose: the same lever measured flat on
/// its walk, so [`q3k_row_dot_1col`] keeps one iteration per pass. The two
/// walks load alike per weight — what differs is which one was waiting.
///
/// The pair is also the unit of the walk's rounding ([`q4k_acc`]), so this
/// is a numeric constant as well as a scheduling one: another value is
/// another sum order, every Q4_K bit pin moves with it, and the m-column
/// walk must follow.
pub(crate) const Q4K_ITER_UNROLL: u32 = 2;

/// One row's Q4_K dot product against a single activation column —
/// [`q4k_row_dot`]'s column 0, the same loads and the same accumulation
/// order, with the column guards gone at compile time. The guards are
/// runtime tests, so in the m-column walk each iteration's work sits behind
/// its own branch and a lane can have only that iteration's loads in
/// flight. This body runs the iterations whose super-blocks are live for
/// every lane — `n_sb/4` of them, no `sbp` test — [`Q4K_ITER_UNROLL`] at a
/// time, and leaves the guarded walk as the tail.
///
/// Caller contract as [`q4k_row_dot`] with `m_cols` 1.
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
)]
#[inline(always)]
pub(crate) fn q4k_row_dot_1col(
    w: &[u32],
    q: &[u32],
    s8: &[i32],
    d8: &[f32],
    n_sb: usize,
    iters: u32,
    row_abs: usize,
    col0: usize,
    lane: usize,
) -> f32 {
    let q_col = 256 * iters as usize; // q8 words per column
    let s8_col = 8 * n_sb; // 32-value groups per column
    let d8_col = 2 * n_sb; // 128-value blocks per column

    let s = lane & 7; // sub-block within the super-block
    let grp = lane >> 3; // super-block within this iteration (0..4)

    let mut f0 = 0.0f32;

    let qb0 = col0 * q_col;
    let s8b0 = col0 * s8_col;
    let d8b0 = col0 * d8_col;

    // Iterations every lane takes: `sbp = 4*it + grp <= 4*full - 1 <= n_sb
    // - 1` for `it < full`, whatever `grp` is, so the walk's guard is dead
    // here and the backend sees one straight counted loop.
    let full = (n_sb / 4) as u32;
    let mut it: u32 = 0;
    while it + Q4K_ITER_UNROLL <= full {
        // SAFETY: it + Q4K_ITER_UNROLL <= full, so each term's `sbp < n_sb`;
        // the rest of the contract is this fn's.
        let (x0, e0) = q4k_iter_term(
            w, q, s8, d8, n_sb, it, row_abs, qb0, s8b0, d8b0, s, grp, lane,
        );
        // `q4k_acc`'s split, its product formed before the second term.
        let t0 = mul_rn_f32(e0, x0);
        let (x1, e1) = q4k_iter_term(
            w,
            q,
            s8,
            d8,
            n_sb,
            it + 1,
            row_abs,
            qb0,
            s8b0,
            d8b0,
            s,
            grp,
            lane,
        );
        f0 = add_rn_f32(f0, t0);
        f0 = q4k_acc(f0, x1, e1, false);
        it += Q4K_ITER_UNROLL;
    }
    while it < iters {
        let sbp = 4 * it as usize + grp;
        // As `q4k_row_dot`: the guard makes a partial final iteration safe
        // and is always true when n_sb is a multiple of 4.
        if sbp < n_sb {
            // SAFETY: the guard is this term's `sbp < n_sb` precondition.
            let (x, e) = q4k_iter_term(
                w, q, s8, d8, n_sb, it, row_abs, qb0, s8b0, d8b0, s, grp, lane,
            );
            f0 = q4k_acc(f0, x, e, false);
        }

        it += 1;
    }

    f0
}

/// Two rows' [`q4k_row_dot_1col`] at once — row `row_abs` of `wa` and of
/// `wb` against the same column — with each iteration's loads for both rows
/// issued before either row's multiply-add, so a warp keeps twice the bytes
/// in flight. Each row's sum is its own [`q4k_row_dot_1col`]'s: the same
/// terms in the same order into its own accumulator, so both results are
/// that fn's bit for bit.
///
/// Caller contract as [`q4k_row_dot_1col`], for each of `wa` and `wb`.
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
)]
#[inline(always)]
pub(crate) fn q4k_row_dot_1col_pair(
    wa: &[u32],
    wb: &[u32],
    q: &[u32],
    s8: &[i32],
    d8: &[f32],
    n_sb: usize,
    iters: u32,
    row_abs: usize,
    col0: usize,
    lane: usize,
) -> (f32, f32) {
    let q_col = 256 * iters as usize;
    let s8_col = 8 * n_sb;
    let d8_col = 2 * n_sb;

    let s = lane & 7;
    let grp = lane >> 3;

    let mut fa = 0.0f32;
    let mut fb = 0.0f32;

    let qb0 = col0 * q_col;
    let s8b0 = col0 * s8_col;
    let d8b0 = col0 * d8_col;

    // As `q4k_row_dot_1col`: the guard is dead for `it < full`.
    let full = (n_sb / 4) as u32;
    let mut it: u32 = 0;
    while it + Q4K_ITER_UNROLL <= full {
        // SAFETY: it + Q4K_ITER_UNROLL <= full, so each term's `sbp < n_sb`;
        // the rest of the contract is this fn's, for each of `wa` and `wb`.
        let (xa0, ea0) = q4k_iter_term(
            wa, q, s8, d8, n_sb, it, row_abs, qb0, s8b0, d8b0, s, grp, lane,
        );
        let (xb0, eb0) = q4k_iter_term(
            wb, q, s8, d8, n_sb, it, row_abs, qb0, s8b0, d8b0, s, grp, lane,
        );
        let ta = mul_rn_f32(ea0, xa0);
        let tb = mul_rn_f32(eb0, xb0);
        let (xa1, ea1) = q4k_iter_term(
            wa,
            q,
            s8,
            d8,
            n_sb,
            it + 1,
            row_abs,
            qb0,
            s8b0,
            d8b0,
            s,
            grp,
            lane,
        );
        let (xb1, eb1) = q4k_iter_term(
            wb,
            q,
            s8,
            d8,
            n_sb,
            it + 1,
            row_abs,
            qb0,
            s8b0,
            d8b0,
            s,
            grp,
            lane,
        );
        fa = add_rn_f32(fa, ta);
        fa = q4k_acc(fa, xa1, ea1, false);
        fb = add_rn_f32(fb, tb);
        fb = q4k_acc(fb, xb1, eb1, false);
        it += Q4K_ITER_UNROLL;
    }
    while it < iters {
        let sbp = 4 * it as usize + grp;
        if sbp < n_sb {
            // SAFETY: the guard is this term's `sbp < n_sb` precondition.
            let (xa, ea) = q4k_iter_term(
                wa, q, s8, d8, n_sb, it, row_abs, qb0, s8b0, d8b0, s, grp, lane,
            );
            // SAFETY: as above.
            let (xb, eb) = q4k_iter_term(
                wb, q, s8, d8, n_sb, it, row_abs, qb0, s8b0, d8b0, s, grp, lane,
            );
            fa = q4k_acc(fa, xa, ea, false);
            fb = q4k_acc(fb, xb, eb, false);
        }

        it += 1;
    }

    (fa, fb)
}

/// One column's share of an m-column Q4_K iteration: its A chain against
/// the q8 window at `qb`, its B sum at `s8b` and its block scale at `d8b`,
/// as the sub-block value and scale [`q4k_acc`] folds.
///
/// # Safety
///
/// `qb + 224 < q.len()`, `s8b < s8.len()`, `d8b < d8.len()`.
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
)]
#[inline(always)]
unsafe fn q4k_col_term(
    vi: &[u32; 8],
    q: &[u32],
    s8: &[i32],
    d8: &[f32],
    qb: usize,
    s8b: usize,
    d8b: usize,
    cda: f32,
    cdb: f32,
) -> (f32, f32) {
    let a = q4k_a_chain(vi, q, qb);
    // SAFETY: both indices are inside their buffers by this fn's contract.
    let (b, e) = unsafe { (*s8.get_unchecked(s8b), *d8.get_unchecked(d8b)) };
    (q4k_sub_value(a, b, cda, cdb), e)
}

/// One iteration of the m-column Q4_K walk: super-block `4*it + grp`'s
/// column-independent decode ([`q4k_sb_decode`]) once, then each live
/// column's A chain, B sum and block scale folded into that column's
/// accumulator by [`q4k_acc`] with `split`. `f` is the eight accumulators
/// in and out; columns past `m` pass through untouched.
///
/// SAFETY: callers guarantee `4 * it + grp < n_sb` and the buffer lengths
/// of [`q4k_row_dot`].
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
)]
#[inline(always)]
fn q4k_iter_cols(
    w: &[u32],
    q: &[u32],
    s8: &[i32],
    d8: &[f32],
    n_sb: usize,
    it: u32,
    row_abs: usize,
    col0: usize,
    m: usize,
    lane: usize,
    split: bool,
    f: [f32; 8],
) -> [f32; 8] {
    let [
        mut f0,
        mut f1,
        mut f2,
        mut f3,
        mut f4,
        mut f5,
        mut f6,
        mut f7,
    ] = f;
    let q_col = 256 * n_sb.div_ceil(4); // q8 words per column
    let s8_col = 8 * n_sb; // 32-value groups per column
    let d8_col = 2 * n_sb; // 128-value blocks per column
    let s = lane & 7; // sub-block within the super-block
    let grp = lane >> 3; // super-block within this iteration (0..4)
    let sbp = 4 * it as usize + grp;
    // The super-block's column-independent decode — the eight hoisted qs
    // words and the chain coefficients — is `q4k_sb_decode`, shared with
    // `q4k_row_dot_1col`.
    // SAFETY: sbp < n_sb by this fn's contract, so the super-block's words
    // wk..wk+35 are inside row `row_abs` of `w`.
    let (vi, cda, cdb) = q4k_sb_decode(w, row_abs * 36 * n_sb + 36 * sbp, s);

    // This lane's q8 words in the q4 permutation: word i of column c lives
    // at q_col*c + 256it + 32i + lane (host-verified identity with the
    // value-order slot the linear layout used). The B-chain group of
    // (it, lane) is 32it + lane: 32 consecutive i32 across the warp, one
    // 128B line. This lane's fields all sit in q8_1 block 2*sbp + s/4.
    let qb = col0 * q_col + 256 * it as usize + lane;
    let s8b = col0 * s8_col + 32 * it as usize + lane;
    let d8b = col0 * d8_col + 2 * sbp + (s >> 2);

    // Column c: its A chain at q word qb + c*q_col (q4k_a_chain adds 32i),
    // its B sum at s8b + c*s8_col, its block scale at d8b + c*d8_col. Column
    // 0 is always live; columns 1..7 each behind one launch-uniform guard, so
    // the work scales with m and the branch never diverges within a warp.
    // SAFETY: for every call, column c < m <= m_cols of the walk's contract, so
    // q.len() >= (col0+c+1)*q_col > qb + c*q_col + 224 (within quad group g
    // the largest word is 256g + 255), s8.len() >= (col0+c+1)*s8_col >
    // s8b + c*s8_col and d8.len() >= (col0+c+1)*d8_col > d8b + c*d8_col, the
    // last two because sbp < n_sb.
    let (x, e) = unsafe { q4k_col_term(&vi, q, s8, d8, qb, s8b, d8b, cda, cdb) };
    f0 = q4k_acc(f0, x, e, split);
    if m > 1 {
        // SAFETY: as column 0, at c = 1.
        let (x, e) = unsafe {
            q4k_col_term(
                &vi,
                q,
                s8,
                d8,
                qb + q_col,
                s8b + s8_col,
                d8b + d8_col,
                cda,
                cdb,
            )
        };
        f1 = q4k_acc(f1, x, e, split);
    }
    if m > 2 {
        // SAFETY: as column 0, at c = 2.
        let (x, e) = unsafe {
            q4k_col_term(
                &vi,
                q,
                s8,
                d8,
                qb + 2 * q_col,
                s8b + 2 * s8_col,
                d8b + 2 * d8_col,
                cda,
                cdb,
            )
        };
        f2 = q4k_acc(f2, x, e, split);
    }
    if m > 3 {
        // SAFETY: as column 0, at c = 3.
        let (x, e) = unsafe {
            q4k_col_term(
                &vi,
                q,
                s8,
                d8,
                qb + 3 * q_col,
                s8b + 3 * s8_col,
                d8b + 3 * d8_col,
                cda,
                cdb,
            )
        };
        f3 = q4k_acc(f3, x, e, split);
    }
    if m > 4 {
        // SAFETY: as column 0, at c = 4.
        let (x, e) = unsafe {
            q4k_col_term(
                &vi,
                q,
                s8,
                d8,
                qb + 4 * q_col,
                s8b + 4 * s8_col,
                d8b + 4 * d8_col,
                cda,
                cdb,
            )
        };
        f4 = q4k_acc(f4, x, e, split);
    }
    if m > 5 {
        // SAFETY: as column 0, at c = 5.
        let (x, e) = unsafe {
            q4k_col_term(
                &vi,
                q,
                s8,
                d8,
                qb + 5 * q_col,
                s8b + 5 * s8_col,
                d8b + 5 * d8_col,
                cda,
                cdb,
            )
        };
        f5 = q4k_acc(f5, x, e, split);
    }
    if m > 6 {
        // SAFETY: as column 0, at c = 6.
        let (x, e) = unsafe {
            q4k_col_term(
                &vi,
                q,
                s8,
                d8,
                qb + 6 * q_col,
                s8b + 6 * s8_col,
                d8b + 6 * d8_col,
                cda,
                cdb,
            )
        };
        f6 = q4k_acc(f6, x, e, split);
    }
    if m > 7 {
        // SAFETY: as column 0, at c = 7.
        let (x, e) = unsafe {
            q4k_col_term(
                &vi,
                q,
                s8,
                d8,
                qb + 7 * q_col,
                s8b + 7 * s8_col,
                d8b + 7 * d8_col,
                cda,
                cdb,
            )
        };
        f7 = q4k_acc(f7, x, e, split);
    }
    [f0, f1, f2, f3, f4, f5, f6, f7]
}

/// One row's Q4_K dot products with `m_cols` (1..=8) activation columns,
/// pre-reduction: lane `lane` of the row's warp walks `iters`
/// four-super-block iterations keeping per-column partial sums in scalars
/// (the qs window decoded once per iteration and shared by every column),
/// and the CALLER reduces the returned partials across the warp.
///
/// Every column runs [`q4k_row_dot_1col`]'s walk: the same iterations in
/// the same order, each term formed by [`q4k_sub_value`] and folded by
/// [`q4k_acc`] with that walk's rounding. So column c of an m-column call
/// is the single-column call on that column bit for bit, and each weight
/// word is read once for all `m` columns.
///
/// Buffer layouts as `q4k_gemv` (see the Q4_K packing recap there): `w`
/// holds rows of `36 * n_sb` u32 words (row `row_abs` based at word
/// `row_abs * 36 * n_sb`; `row_abs` may be an indirect expert row), `q`
/// holds per column `256 * iters` u32 in the quantizer's q4 permutation,
/// `s8` per column `8 * n_sb` 32-value group sums and `d8` per column
/// `2 * n_sb` block scales. Column c reads `(col0 + c)` of each.
///
/// SAFETY: callers guarantee `w.len() >= (row_abs + 1) * 36 * n_sb`,
/// `q.len() >= (col0 + m_cols) * 256 * iters`, `s8.len() >= (col0 +
/// m_cols) * 8 * n_sb`, `d8.len() >= (col0 + m_cols) * 2 * n_sb`,
/// `iters = n_sb.div_ceil(4)`, and invoke this from all 32 lanes of one
/// warp.
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
)]
#[inline(always)]
pub(crate) fn q4k_row_dot(
    w: &[u32],
    q: &[u32],
    s8: &[i32],
    d8: &[f32],
    n_sb: usize,
    iters: u32,
    row_abs: usize,
    col0: usize,
    m_cols: usize,
    lane: usize,
) -> [f32; 8] {
    // One column is the decode shape, and it gets a body of its own: the
    // guards below are runtime tests, so in this walk each iteration's work
    // sits behind its own branch. See `q4k_row_dot_1col`.
    if m_cols == 1 {
        return [
            q4k_row_dot_1col(w, q, s8, d8, n_sb, iters, row_abs, col0, lane),
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ];
    }
    let grp = lane >> 3; // super-block within an iteration (0..4)
    let full = (n_sb / 4) as u32;
    let mut f = [0.0f32; 8];
    let mut it: u32 = 0;
    while it < iters {
        // The sbp guard makes a partial final iteration safe: guarded
        // lanes load nothing of w/q/s8/d8. It is always true when n_sb is
        // a multiple of 4.
        if 4 * it as usize + grp < n_sb {
            // `q4k_row_dot_1col`'s rounding (`q4k_acc`): the first
            // iteration of each pair of the guard-free prefix splits.
            let split = it & 1 == 0 && it + Q4K_ITER_UNROLL <= full;
            // SAFETY: the guard is this call's `4*it + grp < n_sb`; the
            // buffer lengths are this fn's contract.
            f = q4k_iter_cols(
                w, q, s8, d8, n_sb, it, row_abs, col0, m_cols, lane, split, f,
            );
        }
        it += 1;
    }
    f
}

/// One m16n8k32 integer product on the tensor cores: `a` the 16 x 32 int8 weight fragment, `b`
/// the 32 x 8 int8 column fragment, in PTX's fragment layouts (lane `(g, t)` holds `a` rows `g`
/// and `g + 8` at `k = 4t ..` and `k = 16 + 4t ..`, `b` column `g` at the same `k`); the exact i32
/// sums at rows `g`, `g + 8` and columns `2t`, `2t + 1` (the accumulator starts at zero). A dot is
/// a sum over `k`, so a walk may hand both fragments any one permutation of `k`.
#[inline(always)]
pub(crate) fn mma_s8_16x8x32(a: [u32; 4], b: [u32; 2]) -> [i32; 4] {
    let (d0, d1, d2, d3): (u32, u32, u32, u32);
    let (z0, z1, z2, z3) = (0u32, 0u32, 0u32, 0u32);
    // SAFETY: a register-only instruction; the caller runs it in every lane of its warp.
    unsafe {
        ptx_asm!(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};",
            out("=r") d0, out("=r") d1, out("=r") d2, out("=r") d3,
            in("r") a[0], in("r") a[1], in("r") a[2], in("r") a[3],
            in("r") b[0], in("r") b[1],
            in("r") z0, in("r") z1, in("r") z2, in("r") z3,
        );
    }
    [d0 as i32, d1 as i32, d2 as i32, d3 as i32]
}

/// Two words at global address `g` in one 64-bit cache-streaming load (a weight word is read
/// once a step, as [`ld4_u32`]'s).
///
/// # Safety
///
/// `g` is 8-byte aligned and addresses two words of global memory.
#[inline(always)]
unsafe fn ld2_u32_cs(g: u64) -> [u32; 2] {
    let (a, b): (u32, u32);
    // SAFETY: the caller's contract.
    unsafe {
        ptx_asm!(
            "ld.global.cs.v2.u32 {%0, %1}, [%2];",
            out("=r") a,
            out("=r") b,
            in("l") g,
        );
    }
    [a, b]
}

/// Four words at global address `g` in one 128-bit load through L1: the columns' words, which
/// the block's warps read again.
///
/// # Safety
///
/// `g` is 16-byte aligned and addresses four words of global memory.
#[inline(always)]
unsafe fn ld4_u32_ca(g: u64) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    // SAFETY: the caller's contract.
    unsafe {
        ptx_asm!(
            "ld.global.v4.u32 {%0, %1, %2, %3}, [%4];",
            out("=r") a,
            out("=r") b,
            out("=r") c,
            out("=r") d,
            in("l") g,
        );
    }
    [a, b, c, d]
}

/// The rows of a tensor-core gemv block ([`q4k_mma_tile`]).
pub(crate) const MMA_TILE_ROWS: usize = 16;
/// A lane's partials in the tile's shared array: 16 rows x 8 columns and one pad word, so the 32
/// lanes' partials of one value sit in 32 banks.
pub(crate) const MMA_TILE_PITCH: usize = MMA_TILE_ROWS * 8 + 1;

/// One lane's loads of an iteration of [`q4k_mma_tile`]: the header and the two sub-block pairs'
/// qs words of rows `g` and `g + 8`.
type Q4kMmaFrag = ([u32; 4], [u32; 4], [u32; 2], [u32; 2], [u32; 2], [u32; 2]);

/// Rows `row0 .. row0 + 16` of a Q4_K tensor against the `m` (2..=8) q8_1 columns on the tensor
/// cores, each value [`q4k_row_dot`]'s bit for bit, written row-major (`y[r · m + c]`).
///
/// [`q4k_row_dot`]'s lane `L` folds sub-block `L & 7` of super-blocks `L >> 3, 4 + (L >> 3), …`,
/// a term a column (the sub-block's exact A and B sums through [`q4k_sub_value`], then
/// [`q4k_acc`] with the walk's split), and the warp butterfly sums the 32 lanes. Here warp `w` of
/// the block folds the sub-blocks of lanes `4w .. 4w + 4` (sub-blocks `4(w & 1) ..` of super-block
/// `w >> 1` an iteration) in the same order, one partial a (lane, row, column), with each A from
/// one m16n8k32 product: the sub-block's 32 nibbles less 8 against the column's 32 q8 values,
/// lane `t` of the fragment taking words `2t` and `2t + 1` of both (one permutation of `k` on both
/// sides). The partials meet in shared memory, and a warp's 32 lanes take one value's 32 partials
/// through the same butterfly.
///
/// # Safety
///
/// Every thread of a 256-thread block calls this with the same `row0`; `part` is the block's
/// shared array of `32 · MMA_TILE_PITCH` values; `w` is 16-byte aligned and holds `n_rows · 36 ·
/// n_sb` words; `iters = ceil(n_sb / 4)`; every column `c < m <= 8` has `256 · iters` words of `q`
/// at `c · 256 · iters`, `8 n_sb` sums of `s8` at `c · 8 n_sb` and `2 n_sb` scales of `d8` at `c ·
/// 2 n_sb`, `q` and `s8` 16-byte aligned; `y` holds `m · n_rows` values, of which this block writes
/// those of its rows.
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
)]
#[inline(always)]
pub(crate) unsafe fn q4k_mma_tile(
    (w, n_rows, row0): (&[u32], usize, usize),
    (q, s8, d8): (&[u32], &[i32], &[f32]),
    (m, n_sb, iters): (usize, usize, usize),
    part: *mut f32,
    y: &mut cuda_device::DisjointSlice<f32>,
    tid: usize,
) {
    let (wp, lane) = (tid / 32, tid % 32);
    let (g, t) = (lane >> 2, lane & 3);
    let (q_col, s8_col, d8_col) = (256 * iters, 8 * n_sb, 2 * n_sb);
    let (ra, rb) = (row0 + g, row0 + g + 8);
    let (oka, okb) = (ra < n_rows, rb < n_rows);
    let (c0, c1) = (2 * t, 2 * t + 1);
    // This warp's lanes of the walk: L = 4 wp + i, sub-block s = 4 (wp & 1) + i of super-block
    // 4 it + grp.
    let l0 = 4 * wp;
    let grp = wp >> 1;
    let s_base = 4 * (wp & 1);
    let full = n_sb / 4;
    let gw = global_addr(w.as_ptr());
    let gq = global_addr(q.as_ptr());
    let gs = global_addr(s8.as_ptr());
    let (mut acc0, mut acc1, mut acc2, mut acc3) =
        ([0.0f32; 4], [0.0f32; 4], [0.0f32; 4], [0.0f32; 4]);
    // The header and the two sub-block pairs' qs words (this warp's 64 bytes) of rows g and g + 8 at
    // iteration `it`; a row past n_rows reads row0's, its products never written. Loaded one
    // iteration ahead, so a warp keeps the next iteration's words in flight while its tensor cores
    // take this one's.
    let (ra_l, rb_l) = (if oka { ra } else { row0 }, if okb { rb } else { row0 });
    let qs_off = 4 + 4 * s_base + 2 * t;
    let load = |it: usize| -> Q4kMmaFrag {
        let sbp = 4 * it + grp;
        if it >= iters || sbp >= n_sb {
            return ([0; 4], [0; 4], [0; 2], [0; 2], [0; 2], [0; 2]);
        }
        let wa = ra_l * 36 * n_sb + 36 * sbp;
        let wb = rb_l * 36 * n_sb + 36 * sbp;
        // SAFETY: wa, wb are super-block bases inside `w` (sbp < n_sb, rows < n_rows), each a
        // multiple of 4 words, so the header is 16-byte and qs_off (even) 8-byte aligned, and
        // qs_off + 9 <= 35 stays inside the super-block.
        unsafe {
            (
                ld4_u32(gw + 4 * wa as u64),
                ld4_u32(gw + 4 * wb as u64),
                ld2_u32_cs(gw + 4 * (wa + qs_off) as u64),
                ld2_u32_cs(gw + 4 * (wa + qs_off + 8) as u64),
                ld2_u32_cs(gw + 4 * (wb + qs_off) as u64),
                ld2_u32_cs(gw + 4 * (wb + qs_off + 8) as u64),
            )
        }
    };
    let mut cur = load(0);
    let mut it = 0;
    while it < iters {
        let nxt = load(it + 1);
        let sbp = 4 * it + grp;
        if sbp < n_sb {
            let split = it & 1 == 0 && it + Q4K_ITER_UNROLL as usize <= full;
            let (ha, hb, pa0, pa1, pb0, pb1) = cur;
            // Column g's q8 words 2t and 2t + 1 of the four lanes (word i of lane L at 256 it +
            // 32 i + L), and columns 2t, 2t + 1's B sums of the four lanes.
            let gcol = if g < m { g } else { 0 };
            let qb = gcol * q_col + 256 * it + l0 + 64 * t;
            let (sb0, sb1) = (
                (if c0 < m { c0 } else { 0 }) * s8_col + 32 * it + l0,
                (if c1 < m { c1 } else { 0 }) * s8_col + 32 * it + l0,
            );
            // SAFETY: column gcol < m has its 256 · iters words at gcol · q_col, and qb + 35 <
            // (gcol + 1) · q_col (l0 + 64 t + 35 <= 255); 16-byte aligned (q_col, 256 it, l0 and
            // 64 t multiples of 4). Columns c0, c1 (or 0) have 8 n_sb sums, 32 it + l0 + 3 < 8 n_sb
            // (sbp < n_sb), 16-byte aligned.
            let (qa, qb1, ba, bb) = unsafe {
                (
                    ld4_u32_ca(gq + 4 * qb as u64),
                    ld4_u32_ca(gq + 4 * (qb + 32) as u64),
                    ld4_u32_ca(gs + 4 * sb0 as u64),
                    ld4_u32_ca(gs + 4 * sb1 as u64),
                )
            };
            let blk = 2 * sbp + (s_base >> 2);
            // SAFETY: blk < 2 n_sb, inside each live column's scales.
            let (e0, e1) = unsafe {
                (
                    if c0 < m {
                        *d8.get_unchecked(c0 * d8_col + blk)
                    } else {
                        0.0
                    },
                    if c1 < m {
                        *d8.get_unchecked(c1 * d8_col + blk)
                    } else {
                        0.0
                    },
                )
            };
            let (da, dmina) = (
                half_to_f32((ha[0] & 0xffff) as u16),
                half_to_f32((ha[0] >> 16) as u16),
            );
            let (db, dminb) = (
                half_to_f32((hb[0] & 0xffff) as u16),
                half_to_f32((hb[0] >> 16) as u16),
            );
            // One sub-block of the four (lane L = l0 + $i), its products folded into `$acc`.
            macro_rules! sub {
                ($i:literal, $acc:ident) => {{
                    let s = s_base + $i;
                    let sh = 4 * ($i & 1) as u32;
                    let (wa2, wb2) = if $i < 2 { (pa0, pb0) } else { (pa1, pb1) };
                    let frag = [
                        q4k_nibble(wa2[0], sh),
                        q4k_nibble(wb2[0], sh),
                        q4k_nibble(wa2[1], sh),
                        q4k_nibble(wb2[1], sh),
                    ];
                    let b = if g < m { [qa[$i], qb1[$i]] } else { [0, 0] };
                    let a = mma_s8_16x8x32(frag, b);
                    let (sca, mia) = q4k_scale_min(s, ha[1], ha[2], ha[3]);
                    let (scb, mib) = q4k_scale_min(s, hb[1], hb[2], hb[3]);
                    let (cdaa, cdba) = q4k_coeff(da, dmina, sca, mia);
                    let (cdab, cdbb) = q4k_coeff(db, dminb, scb, mib);
                    let (bs0, bs1) = (ba[$i] as i32, bb[$i] as i32);
                    $acc[0] = q4k_acc($acc[0], q4k_sub_value(a[0], bs0, cdaa, cdba), e0, split);
                    $acc[1] = q4k_acc($acc[1], q4k_sub_value(a[1], bs1, cdaa, cdba), e1, split);
                    $acc[2] = q4k_acc($acc[2], q4k_sub_value(a[2], bs0, cdab, cdbb), e0, split);
                    $acc[3] = q4k_acc($acc[3], q4k_sub_value(a[3], bs1, cdab, cdbb), e1, split);
                }};
            }
            sub!(0, acc0);
            sub!(1, acc1);
            sub!(2, acc2);
            sub!(3, acc3);
        }
        cur = nxt;
        it += 1;
    }
    // SAFETY: part holds 32 · MMA_TILE_PITCH values (this fn's contract); lane L = 4 wp + i writes
    // its values g · 8 + c and (g + 8) · 8 + c, c < 8, inside its pitch, one writer each.
    unsafe {
        macro_rules! store {
            ($i:literal, $acc:ident) => {{
                let at = part.add((l0 + $i) * MMA_TILE_PITCH);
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
    cuda_device::thread::sync_threads();
    // Warp wp sums the tile's values wp · 16 .. wp · 16 + 16 (row v / 8, column v % 8).
    let mut i = 0;
    while i < 16 {
        let v = wp * 16 + i;
        let (r, c) = (v / 8, v % 8);
        // SAFETY: lane < 32 and v < 128 < MMA_TILE_PITCH, written before the barrier.
        let s = cuda_device::warp::reduce_sum_f32(unsafe { *part.add(lane * MMA_TILE_PITCH + v) });
        if lane == 0 && c < m && row0 + r < n_rows {
            // SAFETY: c < m and row0 + r < n_rows, so (row0 + r) · m + c < m · n_rows <= y.len();
            // lane 0 of this warp is the value's only writer.
            unsafe { *y.get_unchecked_mut((row0 + r) * m + c) = s };
        }
        i += 1;
    }
}

// ---- Q3_K ----

/// The aux[] shuffle of ggml's dequantize_row_q3_K over the three funneled
/// scale words (12 scale bytes at super-block +96): t0..t3 hold the 16
/// sub-block scale bytes, the 2-bit high parts borrowed from a2w.
#[inline(always)]
pub(crate) fn q3k_aux_scales(a0w: u32, a1w: u32, a2w: u32) -> [u32; 4] {
    let kmask1 = 0x03030303u32;
    let kmask2 = 0x0f0f0f0fu32;
    [
        ((a0w >> 4) & kmask2) | (((a2w >> 4) & kmask1) << 4),
        ((a1w >> 4) & kmask2) | (((a2w >> 6) & kmask1) << 4),
        (a0w & kmask2) | ((a2w & kmask1) << 4),
        (a1w & kmask2) | (((a2w >> 2) & kmask1) << 4),
    ]
}

/// Sub-block scale for sub-block sx: byte sx&3 of the t-word sx selects
/// (the 4-way if-chain keeps constant shifts out of local memory), minus
/// the 32 offset folded into every Q3_K scale byte.
#[inline(always)]
pub(crate) fn q3k_sub_scale(t: &[u32; 4], sx: usize) -> i32 {
    let wx = if sx < 4 {
        t[2]
    } else if sx < 8 {
        t[3]
    } else if sx < 12 {
        t[0]
    } else {
        t[1]
    };
    (((wx >> (8 * (sx & 3))) & 0xff) as u8 as i8 as i32) - 32
}

/// The four sub-block scales one lane of [`q3k_row_dot`] needs, read out of
/// the three funneled scale words directly instead of building all sixteen
/// first. `s0` is the lane's first sub-block index and takes one of four
/// values, which fixes both the byte pair and the nibble half for all four:
/// the low nibbles of sub-blocks `s0` and `s0+2` sit in bytes `s0&1` and
/// `(s0&1)+2` of `a0w`, those of `s0+4` and `s0+6` in the same two bytes of
/// `a1w`, and every 2-bit high part comes from those same two bytes of
/// `a2w`, the second pair two bits up. Two packed halves carry a pair at a
/// time, so the whole extraction is six masked shifts and two ORs.
///
/// Identical to `q3k_sub_scale(&q3k_aux_scales(a0w, a1w, a2w), s0 + 2j)` for
/// j in 0..4 — the same bits by a shorter route, which is what lets the
/// decode keep one owner. `q3k_aux_scales` still builds the full sixteen for
/// the dequant-to-rows kernel, which wants every sub-block.
#[inline(always)]
pub(crate) fn q3k_sub_scales4(a0w: u32, a1w: u32, a2w: u32, s0: usize) -> [i32; 4] {
    // 8*(s0&1) picks the byte pair inside the word, 4*(s0>>3) the nibble
    // half. Both come from the lane index alone, so the shift is loop
    // invariant and lifts out of the row walk.
    let sh = (((s0 & 1) << 3) | ((s0 >> 3) << 2)) as u32;
    let p0 = ((a0w >> sh) & 0x000f_000f) | (((a2w >> sh) & 0x0003_0003) << 4);
    let p1 = ((a1w >> sh) & 0x000f_000f) | (((a2w >> (sh + 2)) & 0x0003_0003) << 4);
    // Every scale byte is at most 63, so the 32 offset folded into Q3_K
    // scales subtracts without a sign extension.
    [
        (p0 & 0xff) as i32 - 32,
        (p0 >> 16) as i32 - 32,
        (p1 & 0xff) as i32 - 32,
        (p1 >> 16) as i32 - 32,
    ]
}

/// SWAR dequant of the lane's four field quads to signed bytes: vi byte b =
/// vil - 4*(1 - hbit). The |0x80 / ^0x80 bias makes the per-byte subtract
/// borrow-free; dp4a_s32 reads the bytes as signed.
#[inline(always)]
pub(crate) fn q3k_dequant(vl: u32, vh1: u32) -> [u32; 4] {
    [
        (((vl & 0x03030303) | 0x80808080).wrapping_sub((vh1 << 2) & 0x04040404)) ^ 0x80808080,
        (((vl >> 2) & 0x03030303) | 0x80808080).wrapping_sub(((vh1 >> 1) << 2) & 0x04040404)
            ^ 0x80808080,
        (((vl >> 4) & 0x03030303) | 0x80808080).wrapping_sub(((vh1 >> 2) << 2) & 0x04040404)
            ^ 0x80808080,
        (((vl >> 6) & 0x03030303) | 0x80808080).wrapping_sub(((vh1 >> 3) << 2) & 0x04040404)
            ^ 0x80808080,
    ]
}

/// One lane's whole per-column integer chain: four dp4a against the two u64
/// pair slots of the q3 permutation (fields 0/1 in w01 lo/hi, 2/3 in w23),
/// each scaled in int by its sub-block scale so one f32 FMA per column
/// carries both shared scales.
#[inline(always)]
pub fn q3k_chain(vi: &[u32; 4], w01: u64, w23: u64, sc: &[i32; 4]) -> i32 {
    dp4a_s32(vi[0], w01 as u32, 0) * sc[0]
        + dp4a_s32(vi[1], (w01 >> 32) as u32, 0) * sc[1]
        + dp4a_s32(vi[2], w23 as u32, 0) * sc[2]
        + dp4a_s32(vi[3], (w23 >> 32) as u32, 0) * sc[3]
}

/// One step of a Q3_K row walk's accumulator: `fma(e·drow, a, f)`, the
/// scale product rounded first — the integer chain `a` against the q8_1
/// block scale `e` and the super-block scale `drow`. Both Q3_K walks fold
/// every term here, with each operation spelled, so their sums cannot be
/// contracted differently.
#[inline(always)]
pub(crate) fn q3k_acc(f: f32, a: i32, e: f32, drow: f32) -> f32 {
    fma_rn_f32(mul_rn_f32(e, drow), a as f32, f)
}

/// Everything one Q3_K super-block yields before a column is named: this
/// lane's four dequantized weight quads, the four sub-block scales its
/// integer chain scales by, and the super-block scale. `base` is the
/// super-block's BYTE offset in `w`, `w16`/`s0` the lane constants of
/// [`q3k_row_dot`]. The whole decode lives here so the single-column body
/// and the m-column body cannot drift apart.
///
/// # Safety
///
/// Callers keep the super-block at `base` inside a row whose ceil(bytes/4)
/// words are all in `w`.
#[inline(always)]
pub unsafe fn q3k_sb_decode(
    w: &[u32],
    base: usize,
    w16: usize,
    s0: usize,
) -> ([u32; 4], [i32; 4], f32) {
    // A super-block sits 0 or 2 mod 4 depending on the row's own offset
    // too (odd n_sb shifts every other row), so the funnel select comes
    // from the byte window, not from the super-block index.
    let par = (base >> 1) & 1;

    // qs word: bytes base+32+4*w16 .. +3. The window start is 0 mod 4 or
    // 2 mod 4 with the super-block, so the same floor division addresses
    // both; odd windows reassemble with a 16-bit funnel.
    let qk = (base + 32 + 4 * w16) >> 2;
    // SAFETY: w16 < 16, so qk+1 stays inside the row's ceil(bytes/4)
    // words by this fn's contract (odd super-blocks only shift the window
    // by 2).
    let (lo, hi) = unsafe { (*w.get_unchecked(qk), *w.get_unchecked(qk + 1)) };
    let vl = if par == 0 { lo } else { funnel16(lo, hi) };

    // hmask word (bytes base+4*(w16%8) .. +3), one bit per weight: bit
    // 4*(w16/8)+field. Invert so a clear hmask bit (subtract 4) becomes a
    // set bit, pre-shifted to bit 0 of each byte.
    let hk = (base + 4 * (w16 & 7)) >> 2;
    // SAFETY: same row/base/w16 bounds as the qs window above.
    let (hlo, hhi) = unsafe { (*w.get_unchecked(hk), *w.get_unchecked(hk + 1)) };
    let hm = if par == 0 { hlo } else { funnel16(hlo, hhi) };
    let vh1 = (!hm) >> (4 * (w16 >> 3)) as u32;

    // scales: 12 bytes at base+96..108, decoded with the aux[] shuffle of
    // dequantize_row_q3_K. The 16-byte window base+96..112 (even) /
    // base+94..110 (odd) is covered by four aligned words.
    let ak = (base + 96) >> 2;
    // SAFETY: the 16-byte window ends at most 2 bytes past the row end,
    // but the floored word index stays inside the row's words.
    let (aw0, aw1, aw2, aw3) = unsafe {
        (
            *w.get_unchecked(ak),
            *w.get_unchecked(ak + 1),
            *w.get_unchecked(ak + 2),
            *w.get_unchecked(ak + 3),
        )
    };
    let (a0w, a1w, a2w) = if par == 0 {
        (aw0, aw1, aw2)
    } else {
        (funnel16(aw0, aw1), funnel16(aw1, aw2), funnel16(aw2, aw3))
    };

    // Super-block scale d (f16 at bytes base+108..109): low half of aw3
    // for an even window (word covers 108..111), high half for odd (word
    // covers 106..109).
    let d_bits = if par == 0 {
        (aw3 & 0xffff) as u16
    } else {
        (aw3 >> 16) as u16
    };
    // The hardware's widening convert, not `half_to_f32`: widening f16 to
    // f32 is exact, so the two agree on every finite and infinite pattern,
    // and a super-block scale read from a GGUF is one of those. The decode
    // is one instruction here against a seven-block branch tree whose
    // subnormal arm is a loop, and it sits on the row walk's critical path.
    let drow = cvt_f32_f16x2_lo(d_bits as u32);

    // Sub-block scales for fields 0..3: sub-block s0+2j.
    let sc = q3k_sub_scales4(a0w, a1w, a2w, s0);

    // Dequantize the four quads to signed bytes (SWAR): q3k_dequant folds
    // the hbit subtract borrow-free.
    (q3k_dequant(vl, vh1), sc, drow)
}

/// One iteration's term of a single-column Q3_K row walk: the super-block
/// `sbp`'s decode, this lane's integer chain against column `col0`'s q8
/// pair slots, and the two shared scales, as the three values [`q3k_acc`]
/// folds into the walk's accumulator. Every load the iteration makes is in here, and none of
/// the walk's accumulation is — which is what lets the walk issue several
/// iterations' loads before the first add.
///
/// SAFETY: callers guarantee `sbp < n_sb`, that `base` is that
/// super-block's byte offset inside row `row_abs`, and the buffer lengths of
/// [`q3k_row_dot`] at `m_cols` 1.
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
)]
#[inline(always)]
fn q3k_iter_term(
    w: &[u32],
    q: &[u64],
    d8: &[f32],
    base: usize,
    it: u32,
    qb0: usize,
    d8b0: usize,
    w16: usize,
    half: usize,
    s0: usize,
    d8_base: usize,
    lane: usize,
) -> (i32, f32, f32) {
    let sbp = ((it << 1) | half as u32) as usize;
    // SAFETY: `base` is this super-block's byte offset inside the row by this
    // fn's contract, so its window stays in the row.
    let (vi, sc, drow) = unsafe { q3k_sb_decode(w, base, w16, s0) };
    let qb = 64 * it as usize + lane;
    let d8b = 2 * sbp + d8_base;
    // SAFETY: qb0 + qb < (col0+1)*64*iters, the column's u64 slots, by the
    // permutation's group bound and this fn's contract.
    let w01 = unsafe { *q.get_unchecked(qb0 + qb) };
    // SAFETY: qb0 + qb + 32 <= (col0+1)*64*iters - 1 — the pair's second
    // slot is inside the same column.
    let w23 = unsafe { *q.get_unchecked(qb0 + qb + 32) };
    let a = q3k_chain(&vi, w01, w23, &sc);
    // SAFETY: d8b0 + d8b < (col0+1)*2*n_sb by sbp < n_sb and the contract.
    let e0 = unsafe { *d8.get_unchecked(d8b0 + d8b) };
    (a, e0, drow)
}

/// One row's Q3_K dot product against a single activation column —
/// [`q3k_row_dot`]'s column 0, the same loads and the same accumulation
/// order, with the column guards gone at compile time. The guards are
/// runtime tests, so in the m-column walk each iteration's work sits behind
/// its own branch and a lane can have only that iteration's loads in
/// flight; this body is one straight run of the walk instead.
///
/// It keeps one iteration per pass. Q4_K's extra lever — a guard-free
/// prefix of [`Q4K_ITER_UNROLL`] iterations whose loads all precede the
/// adds — measured flat here, so it is not carried.
///
/// Caller contract as [`q3k_row_dot`] with `m_cols` 1.
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
)]
#[inline(always)]
pub(crate) fn q3k_row_dot_1col(
    w: &[u32],
    q: &[u64],
    d8: &[f32],
    n_sb: usize,
    iters: u32,
    row_abs: usize,
    col0: usize,
    lane: usize,
) -> f32 {
    q3k_row_dot_1col_span(w, q, d8, n_sb, iters, row_abs, col0, lane, 0, iters)
}

/// [`q3k_row_dot_1col`] over the iterations `it0..it1` only: the lane folds
/// that range's terms from zero, in the same order and through the same
/// [`q3k_acc`] as the whole walk, so `0..iters` is [`q3k_row_dot_1col`]. A
/// split-K caller reduces each range's partials across its warp and adds the
/// ranges' sums in range order.
///
/// Caller contract as [`q3k_row_dot`] with `m_cols` 1, and `it0 <= it1 <=
/// iters`.
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
)]
#[inline(always)]
pub(crate) fn q3k_row_dot_1col_span(
    w: &[u32],
    q: &[u64],
    d8: &[f32],
    n_sb: usize,
    iters: u32,
    row_abs: usize,
    col0: usize,
    lane: usize,
    it0: u32,
    it1: u32,
) -> f32 {
    let q_col = 64 * iters as usize; // q8 u64 slots per column
    let d8_col = 2 * n_sb; // 128-value blocks per column

    let w16 = lane & 15;
    let half = lane >> 4; // 0: even super-block, 1: odd
    let s0 = 8 * (w16 >> 3) + ((w16 & 7) >> 2); // first sub-block index
    let d8_base = w16 >> 3; // half super-block = one 128-value q8_1 block

    let mut f0 = 0.0f32;

    let qb0 = col0 * q_col;
    let d8b0 = col0 * d8_col;

    // The super-block's byte offset is affine in the iteration — the walk
    // steps two super-blocks, 220 bytes — so it is carried and bumped.
    // Rebuilt from `it` it is a 64-bit multiply and a fresh window
    // derivation every pass: the funnel's `>> 2` of a 110-byte stride is
    // what stops the backend from reducing it.
    let mut base = row_abs * 110 * n_sb + half * 110;

    // The walk starts at iteration 0 and skips to `it0` through the guard
    // rather than starting there: at `it0` 0 the guard folds away and the
    // loop is the whole walk's own, instruction for instruction.
    let mut it: u32 = 0;
    while it < it1 {
        let sbp = ((it << 1) | half as u32) as usize;
        // As `q3k_row_dot`: the guard makes a partial final iteration safe
        // and is always true when n_sb is even.
        if it >= it0 && sbp < n_sb {
            // SAFETY: the guard is this term's `sbp < n_sb` precondition, and
            // `base` is that super-block's byte offset in row `row_abs`.
            let (a, e, drow) =
                q3k_iter_term(w, q, d8, base, it, qb0, d8b0, w16, half, s0, d8_base, lane);
            f0 = q3k_acc(f0, a, e, drow);
        }

        base += 220;
        it += 1;
    }

    f0
}

/// One row's Q3_K dot products with `m_cols` (1..=8) activation columns,
/// pre-reduction: lane `lane` of the row's warp walks `iters`
/// two-super-block iterations keeping per-column partial sums in scalars
/// (weight decode once per iteration, shared by every column — the per-op
/// gemv's own shape), and the CALLER reduces the returned partials across
/// the warp. `q3k_gemv`, `q3k_gemv_sel` and the P0b fused kernels call this
/// one body, so their outputs agree bit for bit by construction.
///
/// Buffer layouts as `q3k_gemv`: `w` holds rows of `110 * n_sb` bytes as u32
/// words (row `row_abs` based at byte `row_abs * 110 * n_sb`; `row_abs` may
/// be an indirect expert row), `q` holds per column `64 * iters` u64 in the
/// quantizer's pair permutation, `d8` holds per column `2 * n_sb` block
/// scales. Column c reads `(col0 + c)` of each.
///
/// Every column folds the same terms in the same order through the same
/// [`q3k_acc`] as [`q3k_row_dot_1col`], so column c of an m-column call is
/// the single-column call on that column bit for bit.
///
/// SAFETY: callers guarantee `4 * w.len() >= (row_abs + 1) * 110 * n_sb`
/// (every funneled window of the row stays inside its ceil(words)-per-row
/// span), `q.len() >= (col0 + m_cols) * 64 * iters`, `d8.len() >= (col0 +
/// m_cols) * 2 * n_sb`, `iters = n_sb.div_ceil(2)`, and invoke this from all
/// 32 lanes of one warp.
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
)]
#[inline(always)]
pub fn q3k_row_dot(
    w: &[u32],
    q: &[u64],
    d8: &[f32],
    n_sb: usize,
    iters: u32,
    row_abs: usize,
    col0: usize,
    m_cols: usize,
    lane: usize,
) -> [f32; 8] {
    q3k_row_dot_cols(w, q, d8, n_sb, iters, row_abs, col0, 1, m_cols, lane)
}

/// [`q3k_row_dot`] over columns `col_stride` apart: column c reads column
/// `col0 + c * col_stride` of `q` and `d8` — the block diagonal's shape at
/// m tokens, where a group's windows of consecutive tokens are `groups`
/// columns apart. `col_stride` 1 is `q3k_row_dot`.
///
/// SAFETY: as [`q3k_row_dot`], with `q.len() >= (col0 + (m_cols - 1) *
/// col_stride + 1) * 64 * iters` and `d8.len() >= (col0 + (m_cols - 1) *
/// col_stride + 1) * 2 * n_sb`, `col_stride >= 1`.
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
)]
#[inline(always)]
pub fn q3k_row_dot_cols(
    w: &[u32],
    q: &[u64],
    d8: &[f32],
    n_sb: usize,
    iters: u32,
    row_abs: usize,
    col0: usize,
    col_stride: usize,
    m_cols: usize,
    lane: usize,
) -> [f32; 8] {
    q3k_row_dot_cols_span(
        w, q, d8, n_sb, iters, row_abs, col0, col_stride, m_cols, lane, 0, iters,
    )
}

/// [`q3k_row_dot_cols`] over the iterations `it0..it1` only, every column
/// folded from zero over that range as [`q3k_row_dot_1col_span`] folds
/// column 0 — so column c of an m-column span is the single-column span on
/// that column bit for bit, and `0..iters` is [`q3k_row_dot_cols`].
///
/// SAFETY: as [`q3k_row_dot_cols`], and `it0 <= it1 <= iters`.
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
)]
#[inline(always)]
pub(crate) fn q3k_row_dot_cols_span(
    w: &[u32],
    q: &[u64],
    d8: &[f32],
    n_sb: usize,
    iters: u32,
    row_abs: usize,
    col0: usize,
    col_stride: usize,
    m_cols: usize,
    lane: usize,
    it0: u32,
    it1: u32,
) -> [f32; 8] {
    // One column is the decode shape, and it gets a body of its own: the
    // guards below are runtime tests, so in this walk each iteration's work
    // sits behind its own branch. See `q3k_row_dot_1col`.
    if m_cols == 1 {
        return [
            q3k_row_dot_1col_span(w, q, d8, n_sb, iters, row_abs, col0, lane, it0, it1),
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ];
    }
    let m = m_cols;
    let row_bytes = 110 * n_sb;
    let q_col = 64 * iters as usize; // q8 u64 slots per column
    let d8_col = 2 * n_sb; // 128-value blocks per column
    // From one used column to the next: `col_stride` columns.
    let q_step = col_stride * q_col;
    let d8_step = col_stride * d8_col;

    // Per-lane constants: this lane's qs word within the super-block and
    // the derived scale/d8 bases (see the Q3_K packing comment at
    // `q3k_gemv`; the q8 word base is the permutation position 64*it + lane).
    let w16 = lane & 15;
    let half = lane >> 4; // 0: even super-block, 1: odd
    let s0 = 8 * (w16 >> 3) + ((w16 & 7) >> 2); // first sub-block index
    let d8_base = w16 >> 3; // half super-block = one 128-value q8_1 block

    // Scalar accumulators: a runtime c would put an array in local
    // memory; m is launch-uniform so guarded scalars stay in registers.
    let mut f0 = 0.0f32;
    let mut f1 = 0.0f32;
    let mut f2 = 0.0f32;
    let mut f3 = 0.0f32;
    let mut f4 = 0.0f32;
    let mut f5 = 0.0f32;
    let mut f6 = 0.0f32;
    let mut f7 = 0.0f32;

    let qb0 = col0 * q_col;
    let d8b0 = col0 * d8_col;

    // From iteration 0, skipping to `it0` through the guard, as
    // `q3k_row_dot_1col_span`.
    let mut it: u32 = 0;
    while it < it1 {
        let sbp = ((it << 1) | half as u32) as usize;
        // The sbp guard makes a partial final iteration safe; always
        // true when n_sb is even.
        if it >= it0 && sbp < n_sb {
            // The super-block's column-independent decode — the lane's
            // four dequantized quads, its sub-block scales and the
            // super-block scale — is `q3k_sb_decode`, shared with
            // `q3k_row_dot_1col`.
            // SAFETY: row_abs is inside w by this fn's contract and sbp <
            // n_sb, so the super-block's window stays in the row.
            let (vi, sc, drow) =
                unsafe { q3k_sb_decode(w, row_abs * row_bytes + sbp * 110, w16, s0) };

            // q8_1 words in the q3 u64 pairing: field pair (2p, 2p+1)
            // of column c lives in u64 slot qb0 + q_step*c + 64it + 32p + lane
            // — lo is field 2p, hi is 2p+1. Two u64 loads per iteration
            // instead of four u32 loads: same bytes and wavefronts, half
            // the load-issue count.
            let qb = 64 * it as usize + lane;
            // d8 base for this lane (column 0): two 128-value q8_1
            // blocks per super-block, this lane's fields all sit in
            // block 2*sbp + d8_base of the column.
            let d8b = 2 * sbp + d8_base;

            // Column 0 (always active). The lane's four fields share one
            // q8_1 block: int chain (dp4a x sub-block scale), one FMA
            // with the shared block scale and the super-block scale.
            // Fields 0/1 come from u64 slot qb (lo/hi), fields 2/3
            // from qb + 32.
            {
                // SAFETY: qb0 + qb + 32 <= (col0+1)*q_col - 1 — both u64
                // slots are inside the column's q_col u64s (the
                // permutation's group bound); d8b0 + d8b < (col0+1)*d8_col
                // by the sbp guard.
                let w01 = unsafe { *q.get_unchecked(qb0 + qb) };
                // SAFETY: the second u64 slot of the same pair, still inside
                // the column: qb0 + qb + 32 <= (col0+1)*q_col - 1.
                let w23 = unsafe { *q.get_unchecked(qb0 + qb + 32) };
                let a = q3k_chain(&vi, w01, w23, &sc);
                // SAFETY: d8b0 + d8b < (col0+1)*d8_col <= d8.len() by the sbp
                // guard and the contract (m >= 1).
                f0 = q3k_acc(f0, a, unsafe { *d8.get_unchecked(d8b0 + d8b) }, drow);
            }
            // Columns 1..7, one launch-uniform guard per column so the
            // work scales with m (the amortization curve over m). Same shape
            // as column 0 with the per-column q/d8 offsets (q step q_step
            // u64, d8 d8_step).
            // SAFETY: guard m > c means q.len() >= (col0+c*col_stride+1)*
            // q_col > qb0 + c*q_step + qb + 32 and d8.len() >=
            // (col0+c*col_stride+1)*d8_col > d8b0 + c*d8_step + d8b,
            // launch-uniform.
            if m > 1 {
                let cb = qb0 + q_step + qb;
                let d8c = d8b0 + d8_step + d8b;
                // SAFETY: m > 1 => q.len() >= (col0+col_stride+1)*q_col > cb + 32,
                // so both u64 slots of the pair are inside the column.
                let w01 = unsafe { *q.get_unchecked(cb) };
                // SAFETY: the second slot of that same pair.
                let w23 = unsafe { *q.get_unchecked(cb + 32) };
                let a = q3k_chain(&vi, w01, w23, &sc);
                // SAFETY: m > 1 => d8.len() >= (col0+col_stride+1)*d8_col > d8c.
                f1 = q3k_acc(f1, a, unsafe { *d8.get_unchecked(d8c) }, drow);
            }
            if m > 2 {
                let cb = qb0 + 2 * q_step + qb;
                let d8c = d8b0 + 2 * d8_step + d8b;
                // SAFETY: m > 2 => q.len() >= (col0+2*col_stride+1)*q_col > cb + 32,
                // so both u64 slots of the pair are inside the column.
                let w01 = unsafe { *q.get_unchecked(cb) };
                // SAFETY: the second slot of that same pair.
                let w23 = unsafe { *q.get_unchecked(cb + 32) };
                let a = q3k_chain(&vi, w01, w23, &sc);
                // SAFETY: m > 2 => d8.len() >= (col0+2*col_stride+1)*d8_col > d8c.
                f2 = q3k_acc(f2, a, unsafe { *d8.get_unchecked(d8c) }, drow);
            }
            if m > 3 {
                let cb = qb0 + 3 * q_step + qb;
                let d8c = d8b0 + 3 * d8_step + d8b;
                // SAFETY: m > 3 => q.len() >= (col0+3*col_stride+1)*q_col > cb + 32,
                // so both u64 slots of the pair are inside the column.
                let w01 = unsafe { *q.get_unchecked(cb) };
                // SAFETY: the second slot of that same pair.
                let w23 = unsafe { *q.get_unchecked(cb + 32) };
                let a = q3k_chain(&vi, w01, w23, &sc);
                // SAFETY: m > 3 => d8.len() >= (col0+3*col_stride+1)*d8_col > d8c.
                f3 = q3k_acc(f3, a, unsafe { *d8.get_unchecked(d8c) }, drow);
            }
            if m > 4 {
                let cb = qb0 + 4 * q_step + qb;
                let d8c = d8b0 + 4 * d8_step + d8b;
                // SAFETY: m > 4 => q.len() >= (col0+4*col_stride+1)*q_col > cb + 32,
                // so both u64 slots of the pair are inside the column.
                let w01 = unsafe { *q.get_unchecked(cb) };
                // SAFETY: the second slot of that same pair.
                let w23 = unsafe { *q.get_unchecked(cb + 32) };
                let a = q3k_chain(&vi, w01, w23, &sc);
                // SAFETY: m > 4 => d8.len() >= (col0+4*col_stride+1)*d8_col > d8c.
                f4 = q3k_acc(f4, a, unsafe { *d8.get_unchecked(d8c) }, drow);
            }
            if m > 5 {
                let cb = qb0 + 5 * q_step + qb;
                let d8c = d8b0 + 5 * d8_step + d8b;
                // SAFETY: m > 5 => q.len() >= (col0+5*col_stride+1)*q_col > cb + 32,
                // so both u64 slots of the pair are inside the column.
                let w01 = unsafe { *q.get_unchecked(cb) };
                // SAFETY: the second slot of that same pair.
                let w23 = unsafe { *q.get_unchecked(cb + 32) };
                let a = q3k_chain(&vi, w01, w23, &sc);
                // SAFETY: m > 5 => d8.len() >= (col0+5*col_stride+1)*d8_col > d8c.
                f5 = q3k_acc(f5, a, unsafe { *d8.get_unchecked(d8c) }, drow);
            }
            if m > 6 {
                let cb = qb0 + 6 * q_step + qb;
                let d8c = d8b0 + 6 * d8_step + d8b;
                // SAFETY: m > 6 => q.len() >= (col0+6*col_stride+1)*q_col > cb + 32,
                // so both u64 slots of the pair are inside the column.
                let w01 = unsafe { *q.get_unchecked(cb) };
                // SAFETY: the second slot of that same pair.
                let w23 = unsafe { *q.get_unchecked(cb + 32) };
                let a = q3k_chain(&vi, w01, w23, &sc);
                // SAFETY: m > 6 => d8.len() >= (col0+6*col_stride+1)*d8_col > d8c.
                f6 = q3k_acc(f6, a, unsafe { *d8.get_unchecked(d8c) }, drow);
            }
            if m > 7 {
                let cb = qb0 + 7 * q_step + qb;
                let d8c = d8b0 + 7 * d8_step + d8b;
                // SAFETY: m > 7 => q.len() >= (col0+7*col_stride+1)*q_col > cb + 32,
                // so both u64 slots of the pair are inside the column.
                let w01 = unsafe { *q.get_unchecked(cb) };
                // SAFETY: the second slot of that same pair.
                let w23 = unsafe { *q.get_unchecked(cb + 32) };
                let a = q3k_chain(&vi, w01, w23, &sc);
                // SAFETY: m > 7 => d8.len() >= (col0+7*col_stride+1)*d8_col > d8c.
                f7 = q3k_acc(f7, a, unsafe { *d8.get_unchecked(d8c) }, drow);
            }
        }

        it += 1;
    }

    [f0, f1, f2, f3, f4, f5, f6, f7]
}

// ---- Q6_K ----

/// Sub-block scale: byte w16 of the four funneled scale words, signed.
#[inline(always)]
pub(crate) fn q6k_sub_scale(sw: &[u32; 4], w16: usize) -> i32 {
    let wx = if w16 < 4 {
        sw[0]
    } else if w16 < 8 {
        sw[1]
    } else if w16 < 12 {
        sw[2]
    } else {
        sw[3]
    };
    ((wx >> (8 * (w16 & 3) as u32)) & 0xff) as u8 as i8 as i32
}

/// SWAR dequant of one ql word against its qh word: q6 - 32 per byte
/// (nibble | high-bits<<4, then one borrow-free subtract with the |0x80
/// bias).
#[inline(always)]
pub(crate) fn q6k_dequant(ql: u32, qh: u32, nib_sh: u32, hib_sh: u32) -> u32 {
    (((((ql >> nib_sh) & 0x0f0f0f0f) | (((qh >> hib_sh) & 0x03030303) << 4)) | 0x80808080)
        .wrapping_sub(0x20202020))
        ^ 0x80808080
}

/// One lane's whole per-column dp4a chain over its four vi words — no B
/// chain, no min term.
#[inline(always)]
pub(crate) fn q6k_chain(vi: &[u32; 4], q: &[u32; 4]) -> i32 {
    let a = dp4a_s32(vi[0], q[0], 0);
    let a = dp4a_s32(vi[1], q[1], a);
    let a = dp4a_s32(vi[2], q[2], a);
    dp4a_s32(vi[3], q[3], a)
}

/// One step of a Q6_K row walk's accumulator: `fma(e·d·sc, a, f)`, the scale product rounded from the
/// left, for the chain `a` against the q8_1 block scale `e`, the super-block scale `d` and the
/// sub-block's `sc`. Each operation is spelled; `q6k_gemv`'s walk writes the same as one expression,
/// which the compiler contracts to these.
#[inline(always)]
pub(crate) fn q6k_acc(f: f32, a: i32, e: f32, (d, sc): (f32, i32)) -> f32 {
    fma_rn_f32(mul_rn_f32(mul_rn_f32(e, d), sc as f32), a as f32, f)
}
