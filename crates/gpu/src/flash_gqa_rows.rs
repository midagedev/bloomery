//! Head-256 grouped-query attention for a group of six query heads a key head, two rows of a pass
//! in one block: the tensor-core segment pass a 24/4 trunk's step and verify run
//! ([`FlashGqaKernels::enqueue_pass_256_r2`](crate::flash_gqa::FlashGqaKernels::enqueue_pass_256_r2)).
//!
//! The scalar pass that group has beside this one (`gqa_flash_seg_256_p2`) takes two heads a block,
//! so a row stages each key head's K and V three times and a verify of four rows twelve times. The
//! rows of a verify read the same planes, each one key further than the row before it. Here a block
//! is twelve warps, the six heads of row `2p` and the six of row `2p + 1`, over one staging of the
//! key head's tiles: the query tile's rows `0..12`, with four zero rows after them. A row stages
//! nothing of its own, so a pass reads each key head's rows once for every two rows, and once for a
//! step's single row.
//!
//! Each row keeps its own live count, its own cut of it ([`seg_span`]) and its own end inside a
//! tile. Two counts a key apart cut alike except across a multiple of `KEY_TILE · SEGMENTS`; there
//! the block walks its segment once for each row, the other row's warps folding nothing, so a row's
//! tiles never depend on its neighbour. Scores, the slices' order, the fold and the partials are the
//! head-256 tensor-core pass's (`gqa_flash_seg_mma_256`), whose rows of a tile do not meet, so every
//! head's bits are that pass's for the row alone, at any place in the pass. The merge is
//! `gqa_flash_merge_256`.

use crate::GpuError;
use crate::flash::{MMA_K, MMA_NTILE, MMA_ROWS, f32_to_f16_bits, mma_row_words};
use crate::flash_gqa::{
    F16Kv, HEAD_256, KEY_TILE, KvSrc, SEG_KEYS, SEGMENTS, fold_tile_w_p, partials_ms_len,
    partials_v_len_256, seg_span,
};
use crate::flash_gqa_h128_swa::live_keys;
use crate::launch_u32;
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::float::{add_rn_f32, mul_rn_f32};
use cuda_device::{
    DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, shared, thread, warp, wmma,
};
use cuda_host::cuda_module;
use std::sync::Arc;

/// Query heads a key head.
pub const GROUP_6: usize = 6;
/// Rows of a pass a block takes.
pub const ROWS_2: usize = 2;
/// Warps of a block, one a query head of each row, and the zero rows after them in the tile.
const WARPS: usize = GROUP_6 * ROWS_2;
const PAD: usize = MMA_ROWS - WARPS;
const THREADS: usize = WARPS * 32;
const THREADS_U32: u32 = THREADS as u32;
/// Values of a query row one accumulator scores, and the accumulators of a head.
const SLICE: usize = 128;
const QW: usize = HEAD_256 / SLICE;
const ROW_W: usize = mma_row_words(HEAD_256);
const ROW_QWORDS: usize = HEAD_256 / 4;
const TILE_WORDS: usize = KEY_TILE * ROW_QWORDS;
/// Words of the K and of the V tile one thread stages, the last pass short.
const STAGE: usize = TILE_WORDS.div_ceil(THREADS);
// The entry's launch contract spells GROUP_6, the block and HEAD_256 out as 6, 384 and 256.
const _: () = assert!(GROUP_6 == 6 && ROWS_2 == 2 && THREADS_U32 == 384 && HEAD_256 == 256);
const _: () = assert!(WARPS > MMA_ROWS / 2 && PAD <= WARPS && KEY_TILE == 4 * MMA_NTILE);
const _: () = assert!(ROW_W * 4 % 128 == 16 && SLICE.is_multiple_of(2 * MMA_K));

/// The keys two rows of `n` live keys (0: a refused or absent row) take of segment `seg`, as the
/// walks of a block: walk `i` runs its tiles from `lo[i]`, row `r`'s keys ending at `end[i][r]`
/// (at or below `lo[i]`: none in this walk). One walk serves both rows where they cut alike.
#[derive(Clone, Copy)]
struct Cut {
    walks: usize,
    lo: [usize; 2],
    end: [[usize; 2]; 2],
}

#[inline(always)]
const fn cut(n: [usize; 2], seg: usize, segs: usize, floor: usize) -> Cut {
    const fn least(a: usize, b: usize) -> usize {
        if a < b { a } else { b }
    }
    let s = [seg_span(n[0], segs, floor), seg_span(n[1], segs, floor)];
    let lo = [seg * s[0], seg * s[1]];
    let end = [least(lo[0] + s[0], n[0]), least(lo[1] + s[1], n[1])];
    if s[0] == s[1] {
        Cut {
            walks: 1,
            lo: [lo[0], 0],
            end: [end, [0, 0]],
        }
    } else {
        Cut {
            walks: 2,
            lo,
            end: [[end[0], 0], [0, end[1]]],
        }
    }
}

/// Whether [`cut`] gives each row of `n` exactly the keys its own cut does, over every segment.
const fn cut_holds(n: [usize; 2]) -> bool {
    let mut seg = 0;
    while seg < SEGMENTS {
        let c = cut(n, seg, SEGMENTS, SEG_KEYS);
        let mut r = 0;
        while r < 2 {
            let span = seg_span(n[r], SEGMENTS, SEG_KEYS);
            let lo = seg * span;
            let hi = if lo + span < n[r] { lo + span } else { n[r] };
            let mut walks = 0;
            let mut i = 0;
            while i < c.walks {
                if c.end[i][r] > c.lo[i] {
                    if c.lo[i] != lo || c.end[i][r] != hi {
                        return false;
                    }
                    walks += 1;
                }
                i += 1;
            }
            if walks != (hi > lo) as usize {
                return false;
            }
            r += 1;
        }
        seg += 1;
    }
    true
}
// Neighbouring counts through the floor's end and the next two span steps, a refused row on either
// side, and counts far apart.
const _: () = {
    let mut n = 0;
    while n < 7_800 {
        assert!(cut_holds([n, n + 1]));
        n += if n % 2_560 > 2_550 || n % 2_560 < 6 {
            1
        } else {
            37
        };
    }
    assert!(cut_holds([0, 9_000]) && cut_holds([9_000, 0]) && cut_holds([31, 262_144]));
};

#[cuda_module]
mod flash_gqa_rows_kernels {
    use super::*;

    /// Block `b = (seg·n_kv + kh)·⌈m/2⌉ + p`: segment `seg` of key head `kh` for rows `2p` and
    /// `2p + 1` (absent past `m`), warp `w` query head `kh·6 + w mod 6` of row `2p + w / 6`. The
    /// partial of (row, head, segment) is at `(t·n_head + h)·segs + seg`; a row with no key in the
    /// segment writes the neutral partial, and so does a refused count (zero, or past `ctx`), whose
    /// fault the merge raises.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[allow(
        clippy::needless_range_loop,
        reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
    )]
    #[kernel]
    #[launch_bounds(384)]
    #[launch_contract(
        domain = 1,
        block = (384, 1, 1),
        requires = (
            n_keys_buf.len() >= m,
            segs >= 1,
            q.len() >= m * n_kv * 6 * 256,
            kc.len() >= n_kv * ctx * 256,
            vc.len() >= n_kv * ctx * 256,
            part_v.len() >= m * n_kv * 6 * segs * 256,
            part_ms.len() >= m * n_kv * 6 * segs * 2
        )
    )]
    pub fn gqa_flash_seg_mma_256_r2g6(
        q: &[f32],
        kc: &[u16],
        vc: &[u16],
        n_keys_buf: &[u32],
        scale: f32,
        n_kv: u32,
        ctx: u32,
        segs: u32,
        seg_keys: u32,
        m: u32,
        mut part_v: DisjointSlice<f32>,
        mut part_ms: DisjointSlice<f32>,
    ) {
        static mut QT: SharedArray<u32, { MMA_ROWS * ROW_W }> = SharedArray::UNINIT;
        static mut KT: SharedArray<u32, { KEY_TILE * ROW_W }> = SharedArray::UNINIT;
        static mut VS: SharedArray<u64, { KEY_TILE * ROW_QWORDS }> = SharedArray::UNINIT;
        static mut WS: SharedArray<f32, { WARPS * KEY_TILE }> = SharedArray::UNINIT;
        // SAFETY: each `static mut` above is this block's own shared allocation; the raw form
        // reaches it without a reference.
        let (qt, kt, vs, ws) = unsafe {
            (
                SharedArray::as_raw_mut_ptr(&raw mut QT),
                SharedArray::as_raw_mut_ptr(&raw mut KT),
                SharedArray::as_raw_mut_ptr(&raw mut VS),
                SharedArray::as_raw_mut_ptr(&raw mut WS),
            )
        };

        let b = thread::blockIdx_x() as usize;
        let nkv = n_kv as usize;
        let n_seg = segs as usize;
        let rows = m as usize;
        let pairs = rows.div_ceil(ROWS_2);
        if b >= n_seg * nkv * pairs {
            return; // block-uniform
        }
        let sk = b / pairs;
        let t_a = (b - sk * pairs) * ROWS_2;
        let seg = sk / nkv;
        let kh = sk - seg * nkv;
        let tid = thread::threadIdx_x() as usize;
        let w = tid / 32;
        let lane = warp::lane_id() as usize;
        let second = w >= GROUP_6;
        let has_b = t_a + 1 < rows;
        // An absent row's warps stage and score with the block and fold and write nothing.
        let present = !second || has_b;
        let t = if second && has_b { t_a + 1 } else { t_a };
        let h = kh * GROUP_6 + if second { w - GROUP_6 } else { w };
        let n_head = nkv * GROUP_6;
        let idx = (t * n_head + h) * n_seg + seg;
        let ctx = ctx as usize;
        // SAFETY: t_a < m, and t_a + 1 < m where it is read: inside n_keys_buf by the launch
        // contract.
        let (n_a, n_b) = unsafe {
            (
                live_keys(*n_keys_buf.get_unchecked(t_a), ctx),
                if has_b {
                    live_keys(*n_keys_buf.get_unchecked(t_a + 1), ctx)
                } else {
                    0
                },
            )
        };
        let c = cut([n_a, n_b], seg, n_seg, seg_keys as usize);
        let first_a = c.end[0][0] > c.lo[0];
        let first_b = c.end[0][1] > c.lo[0];
        let last_b = c.walks == 2 && c.end[1][1] > c.lo[1];
        if !(first_a || first_b || last_b) {
            if present && lane == 0 {
                // SAFETY: idx < m·n_head·segs, both slots inside part_ms.
                unsafe {
                    *part_ms.get_unchecked_mut(2 * idx) = f32::NEG_INFINITY;
                    *part_ms.get_unchecked_mut(2 * idx + 1) = 0.0;
                }
            }
            return; // block-uniform: the cut is the block's
        }

        // Warp w's query row rounded to f16 pairs into row w of the tile, and a zero row a warp
        // after the twelve.
        let q64 = q.as_ptr() as *const u64;
        let qb = (t * n_head + h) * HEAD_256;
        let mut raw = [0u64; 2 * QW];
        for i in 0usize..2 * QW {
            cuda_device::thread::__unroll_config::<0>();
            // SAFETY: word qb/2 + wd holds values qb + 2·wd and + 1 (wd = lane + 32·i <
            // HEAD_256/2), inside (t·n_head + h + 1)·HEAD_256 <= m·n_head·HEAD_256 <= q.len(); the
            // buffer starts 8-byte aligned (a device allocation).
            unsafe { raw[i] = *q64.add(qb / 2 + lane + 32 * i) };
        }
        for i in 0usize..2 * QW {
            cuda_device::thread::__unroll_config::<0>();
            let wd = lane + 32 * i;
            let lo16 = f32_to_f16_bits(f32::from_bits(raw[i] as u32)) as u32;
            let hi16 = f32_to_f16_bits(f32::from_bits((raw[i] >> 32) as u32)) as u32;
            // SAFETY: wd < HEAD_256/2 < ROW_W, w < WARPS and WARPS + w < MMA_ROWS for w < PAD:
            // inside QT, one writer a word.
            unsafe {
                *qt.add(w * ROW_W + wd) = lo16 | (hi16 << 16);
                if w < PAD {
                    *qt.add((WARPS + w) * ROW_W + wd) = 0;
                }
            }
        }

        let head = F16Kv { k: kc, v: vc }.head::<HEAD_256>(kh, ctx);
        let key0 = (w % 4) * MMA_NTILE;
        let arow = lane % MMA_ROWS;
        let ahalf = lane / MMA_ROWS;
        let bkey = lane % MMA_NTILE;
        let boct = lane / MMA_NTILE;
        let mut mx = f32::NEG_INFINITY;
        let mut s_sum = 0.0f32;
        let mut acc = [[0.0f32; 4]; QW];
        let mut walk = 0usize;
        while walk < c.walks {
            let (mut t0, end_a, end_b) = if walk == 0 {
                (c.lo[0], c.end[0][0], c.end[0][1])
            } else {
                (c.lo[1], c.end[1][0], c.end[1][1])
            };
            // The tiles run to the further row's end; a warp's own keys end at its row's.
            let hi = end_a.max(end_b);
            let own = if second { end_b } else { end_a };
            while t0 < hi {
                thread::sync_threads();
                let mut i = 0usize;
                while i < STAGE {
                    let e = tid + THREADS * i;
                    if e < TILE_WORDS {
                        let key = e / ROW_QWORDS;
                        let word = e - key * ROW_QWORDS;
                        let (kw, vw) = if t0 + key < hi {
                            // SAFETY: t0 + key < hi <= ctx, kh < n_kv and word < HEAD_256/4.
                            unsafe { <F16Kv<'_> as KvSrc>::word::<HEAD_256>(head, t0 + key, word) }
                        } else {
                            (0u64, 0u64)
                        };
                        // SAFETY: key < 32 and 2·word + 1 < HEAD_256/2 < ROW_W: inside KT;
                        // key·ROW_QWORDS + word < TILE_WORDS: inside VS.
                        unsafe {
                            *kt.add(key * ROW_W + 2 * word) = kw as u32;
                            *kt.add(key * ROW_W + 2 * word + 1) = (kw >> 32) as u32;
                            *vs.add(key * ROW_QWORDS + word) = vw;
                        }
                    }
                    i += 1;
                }
                thread::sync_threads();

                if w < 4 {
                    let mut s = [[0.0f32; 4]; QW];
                    for i in 0..QW {
                        cuda_device::thread::__unroll_config::<0>();
                        let mut d = SLICE * i;
                        while d < SLICE * (i + 1) {
                            // SAFETY: key row key0 + bkey < KEY_TILE and words d/2 + 4·boct .. + 4
                            // <= HEAD_256/2 are inside KT; every lane of the warp issues the load,
                            // after the barrier that staged it.
                            let bf = unsafe {
                                let bp = kt.add((key0 + bkey) * ROW_W + d / 2 + boct * 4);
                                wmma::ldmatrix_x4_shared_u32(shared::cvta_generic_to_shared_u32(
                                    bp.cast_const().cast::<u8>(),
                                ))
                            };
                            // SAFETY: query row arow < MMA_ROWS and words d/2 + 4·ahalf .. + 4 +
                            // MMA_K/2 <= HEAD_256/2 are inside QT, published by the first barrier;
                            // the whole warp issues both loads and both `mma.sync`.
                            unsafe {
                                let ap0 = qt.add(arow * ROW_W + d / 2 + ahalf * (MMA_K / 4));
                                let af0 = wmma::ldmatrix_x4_shared_u32(
                                    shared::cvta_generic_to_shared_u32(
                                        ap0.cast_const().cast::<u8>(),
                                    ),
                                );
                                s[i] = wmma::mma_m16n8k16_f32_f16(s[i], af0, [bf[0], bf[1]]);
                                let ap1 = ap0.add(MMA_K / 2);
                                let af1 = wmma::ldmatrix_x4_shared_u32(
                                    shared::cvta_generic_to_shared_u32(
                                        ap1.cast_const().cast::<u8>(),
                                    ),
                                );
                                s[i] = wmma::mma_m16n8k16_f32_f16(s[i], af1, [bf[2], bf[3]]);
                            }
                            d += 2 * MMA_K;
                        }
                    }
                    // Tile rows lane/4 and lane/4 + 8 at keys key0 + 2·(lane mod 4) + {0, 1}, the
                    // slices added in ascending order.
                    let g = lane / 4;
                    let kk = key0 + 2 * (lane % 4);
                    let mut sc = s[0];
                    for i in 1..QW {
                        cuda_device::thread::__unroll_config::<0>();
                        sc[0] = add_rn_f32(sc[0], s[i][0]);
                        sc[1] = add_rn_f32(sc[1], s[i][1]);
                        sc[2] = add_rn_f32(sc[2], s[i][2]);
                        sc[3] = add_rn_f32(sc[3], s[i][3]);
                    }
                    // SAFETY: g < 8 < WARPS, g + 8 < WARPS where it is written, and kk + 1 <
                    // KEY_TILE: inside WS, one writer a (head, key) slot.
                    unsafe {
                        *ws.add(g * KEY_TILE + kk) = mul_rn_f32(scale, sc[0]);
                        *ws.add(g * KEY_TILE + kk + 1) = mul_rn_f32(scale, sc[1]);
                        if g + MMA_ROWS / 2 < WARPS {
                            let r = g + MMA_ROWS / 2;
                            *ws.add(r * KEY_TILE + kk) = mul_rn_f32(scale, sc[2]);
                            *ws.add(r * KEY_TILE + kk + 1) = mul_rn_f32(scale, sc[3]);
                        }
                    }
                }
                thread::sync_threads();
                // Warp-uniform: a tile past the row's own end is the other row's.
                if t0 < own {
                    let live = t0 + lane < own;
                    // SAFETY: w < WARPS and lane < KEY_TILE: inside WS, written before the barrier.
                    let sc = unsafe { *ws.add(w * KEY_TILE + lane) };
                    let sc = if live { sc } else { f32::NEG_INFINITY };
                    warp::sync_mask(u32::MAX);
                    // SAFETY: WS and VS are this block's tiles, VS staged before the barriers
                    // above; w < WARPS and lane < 32, all lanes of the warp together.
                    unsafe {
                        fold_tile_w_p::<HEAD_256, QW>(
                            sc, live, &mut mx, &mut s_sum, &mut acc, ws, vs, w, lane,
                        )
                    };
                }
                t0 += KEY_TILE;
            }
            walk += 1;
        }

        if present {
            // SAFETY: idx < m·n_head·segs; dims 4·lane + 128·i .. +3 of the partial row are this
            // lane's alone, and lane 0 writes (m, s).
            unsafe {
                for i in 0..QW {
                    cuda_device::thread::__unroll_config::<0>();
                    let o = idx * HEAD_256 + 4 * lane + SLICE * i;
                    *part_v.get_unchecked_mut(o) = acc[i][0];
                    *part_v.get_unchecked_mut(o + 1) = acc[i][1];
                    *part_v.get_unchecked_mut(o + 2) = acc[i][2];
                    *part_v.get_unchecked_mut(o + 3) = acc[i][3];
                }
                if lane == 0 {
                    *part_ms.get_unchecked_mut(2 * idx) = mx;
                    *part_ms.get_unchecked_mut(2 * idx + 1) = s_sum;
                }
            }
        }
    }
}

/// The segment launch's inputs, [`GqaArgs`](crate::flash_gqa::GqaArgs) without what only the merge
/// reads.
pub(crate) struct RowsSeg<'a> {
    pub(crate) q: &'a DeviceBuffer<f32>,
    pub(crate) kc: &'a DeviceBuffer<u16>,
    pub(crate) vc: &'a DeviceBuffer<u16>,
    pub(crate) n_keys: &'a DeviceBuffer<u32>,
    pub(crate) scale: f32,
    pub(crate) n_kv: usize,
    pub(crate) ctx: usize,
    pub(crate) m: usize,
    pub(crate) part_v: &'a mut DeviceBuffer<f32>,
    pub(crate) part_ms: &'a mut DeviceBuffer<f32>,
}

/// The loaded module.
pub(crate) struct RowsKernels {
    module: flash_gqa_rows_kernels::LoadedModule,
}

impl RowsKernels {
    /// Load this file's device bundle into `ctx`. Load-time only.
    pub(crate) fn load(ctx: &Arc<CudaContext>) -> Result<RowsKernels, GpuError> {
        // SAFETY: this package owns the embedded device bundle produced for the module above; the
        // launcher checks its launch contract.
        let module = unsafe { crate::shared_module!(flash_gqa_rows_kernels, ctx)? };
        Ok(RowsKernels { module })
    }

    /// The segment pass over `a.m` rows of `6 · a.n_kv` query heads: `⌈m/2⌉ · n_kv ·
    /// `[`SEGMENTS`]` blocks of 384 threads. A shape past its buffers is refused by name.
    /// Asynchronous, allocation-free, capturable.
    pub(crate) fn enqueue_seg(
        &self,
        what: &'static str,
        stream: &CudaStream,
        a: RowsSeg<'_>,
    ) -> Result<(), GpuError> {
        let (m, n_kv, ctx) = (a.m, a.n_kv, a.ctx);
        if n_kv == 0 || ctx == 0 || m == 0 {
            return Err(GpuError::shape(
                what,
                format!("need n_kv, ctx and m >= 1, got n_kv={n_kv} ctx={ctx} m={m}"),
            ));
        }
        let n_head = n_kv * GROUP_6;
        crate::short(
            what,
            &[
                ("q", a.q.len(), m * n_head * HEAD_256),
                ("kc", a.kc.len(), n_kv * ctx * HEAD_256),
                ("vc", a.vc.len(), n_kv * ctx * HEAD_256),
                ("n_keys", a.n_keys.len(), m),
                ("part_v", a.part_v.len(), partials_v_len_256(m, n_head)),
                ("part_ms", a.part_ms.len(), partials_ms_len(m, n_head)),
            ],
        )?;
        let grid = launch_u32(what, "grid", m.div_ceil(ROWS_2) * n_kv * SEGMENTS)?;
        let prep = self
            .module
            .prepare_gqa_flash_seg_mma_256_r2g6(LaunchConfig1D::new(grid, THREADS_U32, 0))?;
        self.module.gqa_flash_seg_mma_256_r2g6(
            stream,
            &prep,
            a.q,
            a.kc,
            a.vc,
            a.n_keys,
            a.scale,
            launch_u32(what, "n_kv", n_kv)?,
            launch_u32(what, "ctx", ctx)?,
            launch_u32(what, "segs", SEGMENTS)?,
            launch_u32(what, "seg_keys", SEG_KEYS)?,
            launch_u32(what, "m", m)?,
            a.part_v,
            a.part_ms,
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{GROUP_6, ROWS_2};
    use crate::Gpu;
    use crate::fault::{Fault, FaultSite, LAYER_NONE};
    use crate::flash_gqa::{
        FlashGqaKernels, GROUP, GqaArgs, HEAD_256, partials_ms_len, partials_v_len_256,
    };
    use crate::span_test::Lcg;
    use cuda_core::DeviceBuffer;

    const N_KV: usize = 4;
    const CTX: usize = 7_744;
    const SCALE: f32 = 0.0625;
    const HEADS: usize = N_KV * GROUP_6;
    const EIGHTS: usize = N_KV * GROUP;

    /// `n` f16 values in `±[2^-3, 2^-1)`.
    fn plane(rng: &mut Lcg, n: usize) -> Vec<u16> {
        (0..n)
            .map(|_| {
                let v = rng.next_u32() >> 8;
                (((v >> 12) & 1) << 15 | (0x3000 + ((v & 0xfff) >> 1))) as u16
            })
            .collect()
    }

    /// One pass's `y`: the pass under test over `q`'s rows of six heads a key head, or the group of
    /// eight's tensor-core pass over rows of eight.
    fn run(
        gpu: &Gpu,
        k: &FlashGqaKernels,
        (q, counts): (&[f32], &[u32]),
        (kc, vc): (&DeviceBuffer<u16>, &DeviceBuffer<u16>),
        six: bool,
    ) -> Vec<f32> {
        let stream = gpu.stream();
        let m = counts.len();
        let n_head = if six { HEADS } else { EIGHTS };
        let q = DeviceBuffer::from_host(stream, q).expect("q");
        let n_keys = DeviceBuffer::from_host(stream, counts).expect("counts");
        // Sentinel partials: a segment the pass leaves unwritten reaches the merge.
        let mut part_v =
            DeviceBuffer::from_host(stream, &vec![9.0f32; partials_v_len_256(m, n_head)])
                .expect("part_v");
        let mut part_ms =
            DeviceBuffer::from_host(stream, &vec![9.0f32; partials_ms_len(m, n_head)])
                .expect("part_ms");
        let mut y = DeviceBuffer::<f32>::zeroed(stream, m * n_head * HEAD_256).expect("y");
        let args = GqaArgs {
            q: &q,
            kc,
            vc,
            n_keys: &n_keys,
            scale: SCALE,
            n_kv: N_KV,
            ctx: CTX,
            m,
            part_v: &mut part_v,
            part_ms: &mut part_ms,
            fault: gpu.unlabelled_sink(),
            y: &mut y,
        };
        if six {
            k.enqueue_pass_256_r2(stream, args, n_head).expect("pass");
        } else {
            k.enqueue_pass_256(stream, args, true).expect("eights");
        }
        y.to_host_vec(stream).expect("rows")
    }

    /// Every row of a pass, at one to five rows, is the group-of-eight tensor-core pass's row alone
    /// on the same query rows and count, bit for bit: counts a key apart inside a tile, across a
    /// tile and a segment edge, across the two span steps where the rows cut apart (5,120 and
    /// 7,680 keys), and far apart.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it"]
    fn hw_a_row_beside_another_is_the_group_of_eights_row() {
        let gpu = Gpu::new().expect("card");
        let stream = gpu.stream();
        let k = FlashGqaKernels::load(gpu.context()).expect("module");
        let mut rng = Lcg(0x5eed_0071);
        let kc = DeviceBuffer::from_host(stream, &plane(&mut rng, N_KV * CTX * HEAD_256));
        let vc = DeviceBuffer::from_host(stream, &plane(&mut rng, N_KV * CTX * HEAD_256));
        let (kc, vc) = (kc.expect("k"), vc.expect("v"));
        let cases: [&[u32]; 9] = [
            &[1],
            &[300],
            &[31, 32],
            &[64, 65, 66],
            &[5_118, 5_119, 5_120, 5_121],
            &[5_120, 5_121],
            &[7_679, 7_680, 7_681],
            &[1, 7_744, 3, 2_000, 5_121],
            &[7_744],
        ];
        for counts in cases {
            let m = counts.len();
            // Rows of eight heads a key head; the six are each group's first six.
            let eights: Vec<f32> = (0..m * EIGHTS * HEAD_256)
                .map(|_| rng.half_to_one_and_a_half() - 1.0)
                .collect();
            let row = |t: usize| &eights[t * EIGHTS * HEAD_256..(t + 1) * EIGHTS * HEAD_256];
            let head = |r: &[f32], h: usize| {
                let at = (h / GROUP_6 * GROUP + h % GROUP_6) * HEAD_256;
                r[at..at + HEAD_256].to_vec()
            };
            let sixes: Vec<f32> = (0..m)
                .flat_map(|t| (0..HEADS).flat_map(move |h| head(row(t), h)))
                .collect();
            let got = run(&gpu, &k, (&sixes, counts), (&kc, &vc), true);
            assert!(gpu.take_fault().expect("word").is_none(), "{counts:?}");
            for t in 0..m {
                let want = run(&gpu, &k, (row(t), &counts[t..=t]), (&kc, &vc), false);
                for h in 0..HEADS {
                    let at = (t * HEADS + h) * HEAD_256;
                    let want = head(&want, h);
                    let same = got[at..at + HEAD_256]
                        .iter()
                        .zip(&want)
                        .all(|(a, b)| a.to_bits() == b.to_bits());
                    assert!(same, "{counts:?}: row {t} head {h}");
                }
            }
        }
    }

    /// A count past the cache beside a good one: the bad row is NaN with
    /// [`FaultSite::KeyCount`], its neighbour's bits are its row's alone; and a group that is not
    /// six is refused by name.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it"]
    fn hw_a_refused_count_leaves_its_neighbour_alone() {
        let gpu = Gpu::new().expect("card");
        let stream = gpu.stream();
        let k = FlashGqaKernels::load(gpu.context()).expect("module");
        let mut rng = Lcg(0x5eed_0072);
        let kc = DeviceBuffer::from_host(stream, &plane(&mut rng, N_KV * CTX * HEAD_256));
        let vc = DeviceBuffer::from_host(stream, &plane(&mut rng, N_KV * CTX * HEAD_256));
        let (kc, vc) = (kc.expect("k"), vc.expect("v"));
        let row = HEADS * HEAD_256;
        let q: Vec<f32> = (0..ROWS_2 * row)
            .map(|_| rng.half_to_one_and_a_half() - 1.0)
            .collect();
        for bad in 0..ROWS_2 {
            let good = 1 - bad;
            let mut counts = [700u32; ROWS_2];
            counts[bad] = CTX as u32 + 1;
            let got = run(&gpu, &k, (&q, &counts), (&kc, &vc), true);
            let fault = gpu.take_fault().expect("word");
            assert_eq!(fault, Some(Fault::at(LAYER_NONE, FaultSite::KeyCount)));
            let alone = run(
                &gpu,
                &k,
                (&q[good * row..(good + 1) * row], &[700]),
                (&kc, &vc),
                true,
            );
            assert!(got[bad * row..(bad + 1) * row].iter().all(|v| v.is_nan()));
            assert!(
                got[good * row..(good + 1) * row]
                    .iter()
                    .zip(&alone)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "row {good} moved beside a refused row {bad}"
            );
        }
        let buf = DeviceBuffer::<f32>::zeroed(stream, EIGHTS * HEAD_256).expect("q");
        let n_keys = DeviceBuffer::from_host(stream, &[1u32]).expect("counts");
        let mut part_v =
            DeviceBuffer::<f32>::zeroed(stream, partials_v_len_256(1, EIGHTS)).expect("part_v");
        let mut part_ms =
            DeviceBuffer::<f32>::zeroed(stream, partials_ms_len(1, EIGHTS)).expect("part_ms");
        let mut y = DeviceBuffer::<f32>::zeroed(stream, EIGHTS * HEAD_256).expect("y");
        let a = GqaArgs {
            q: &buf,
            kc: &kc,
            vc: &vc,
            n_keys: &n_keys,
            scale: SCALE,
            n_kv: N_KV,
            ctx: CTX,
            m: 1,
            part_v: &mut part_v,
            part_ms: &mut part_ms,
            fault: gpu.unlabelled_sink(),
            y: &mut y,
        };
        let e = k.enqueue_pass_256_r2(stream, a, EIGHTS).expect_err("eight");
        assert!(e.to_string().contains("six query heads a key head"), "{e}");
    }
}
