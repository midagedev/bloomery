//! A prompt unit's attention at a head of [`HEAD`] values on the tensor cores: `flash_gqa_prefill`'s
//! 128-value walk (its module doc's steps, staging and layout) with what the head-128 windowed
//! layers add to it — a window, a ring store and more than one pack of [`GROUP`] query heads a key
//! head. The row-at-a-time passes it stands in for (`flash_gqa_h128_swa`, `attention_h128_ring`)
//! stage a key row again for every query row; a block here stages it once for [`POSITIONS`] rows of
//! [`GROUP`] heads.
//!
//! Geometry: block `b` is query tile `n_tiles − 1 − b / (n_kv · packs)`, rows `POSITIONS·tile ..`,
//! and unit `r = b % (n_kv · packs)`: key head `r / packs`, query heads `r·GROUP ..`. Row `t`
//! attends the keys `window_cut(n_keys[t], window)` gives: the last `window` of its count, or all
//! of them at `window` 0. The block walks its keys in [`KEY_TILE`]-key tiles at absolute positions
//! from the tile that holds its smallest first key to the one that holds its largest key.
//!
//! The store holds `rows` rows a key head: the plane at `rows == ctx`, else a ring where key `p`
//! is row `p mod rows`. A ring's `rows` is a whole number of tiles (the launcher refuses another),
//! so a tile is one run of rows wherever it falls. The keys a block reads are the rows' windows,
//! which the append of the unit left in the store (`Binding::chunk_rows`); a key below the block's
//! smallest first key or past its largest count is staged as zeros and never read, as its ring row
//! may hold another key.
//!
//! A row's arithmetic is `gqa_prefill_flash`'s over its own keys and the fixed tile partition, so
//! over finite stores its bits do not depend on the unit's size, the rows beside it, the ring or
//! the other packs: a key outside a row's window is `−inf` and weighs 0, a tile outside every
//! window of a warp's two rows is skipped by that warp. A non-finite value the block stages for one
//! row reaches a row it is outside the window of through its zero weight, as in that walk.
//!
//! A count of zero or past `ctx` on a row below `t_rows` raises [`FaultSite::KeyCount`] and the
//! row is NaN; no key is read for it.

use crate::fault::{FaultSink, FaultSite};
use crate::flash::f32x2_to_f16x2_bits;
use crate::flash_gqa::{GROUP, HEAD, window_cut};
use crate::flash_gqa_prefill::{KEY_TILE, POSITIONS, layout_holds, prefill_softmax, staged};
use crate::{GpuError, launch_u32, short};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::{
    DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, shared, thread, warp, wmma,
};
use cuda_host::cuda_module;
use std::sync::Arc;

const WARPS: usize = POSITIONS / 2;
const THREADS: usize = WARPS * 32;
const THREADS_U32: u32 = THREADS as u32;
/// 16-byte chunks of one store row, per thread per tile, and the keys one pass of the block's
/// copies covers.
const ROW_CHUNKS: usize = HEAD / 8;
const CHUNKS: usize = KEY_TILE * ROW_CHUNKS / THREADS;
const PASS_KEYS: usize = THREADS / ROW_CHUNKS;
/// u32 words of a store row and of a tile.
const ROW_WORDS: usize = HEAD / 2;
const TILE_WORDS: usize = KEY_TILE * ROW_WORDS;
/// The query staging: f16 pairs a row, rows a pass, passes a position and a block.
const Q_PAIRS: usize = HEAD / 2;
const Q_ROW_STEP: usize = THREADS / Q_PAIRS;
const Q_POS_PASSES: usize = GROUP / Q_ROW_STEP;
const Q_WORDS: usize = Q_POS_PASSES * POSITIONS;
/// The score's k16 steps and n8 key tiles, the value product's k16 steps and n16 dim pairs.
const QK_STEPS: usize = HEAD / 16;
const KEY_NT: usize = KEY_TILE / 8;
const PV_STEPS: usize = KEY_TILE / 16;
const DIM_PAIRS: usize = HEAD / 16;
const HALF_ROW: usize = ROW_WORDS / 2;
const HALF_PAIRS: usize = HALF_ROW / 8;
const KEY_TILE_U32: u32 = KEY_TILE as u32;

// The launch contract spells these out.
const _: () = assert!(THREADS == 128 && GROUP == 8 && HEAD == 128 && KEY_TILE == 64);
const _: () = assert!(CHUNKS * THREADS == KEY_TILE * ROW_CHUNKS && PASS_KEYS.is_multiple_of(8));
const _: () = assert!(Q_WORDS * THREADS == POSITIONS * GROUP * Q_PAIRS);
const _: () = assert!(POSITIONS * GROUP <= KEY_TILE && layout_holds(KEY_TILE, ROW_WORDS));

/// The staged word of word `w` of tile row `row`.
#[inline(always)]
const fn staged_word(row: usize, w: usize) -> usize {
    staged(row, w, ROW_WORDS)
}

#[cuda_module]
mod flash_gqa_h128_prefill_kernels {
    use super::*;
    use cuda_device::async_copy::{cp_async_cg_16, cp_async_commit_group, cp_async_wait_group};
    use cuda_device::float::{add_rn_f32, mul_rn_f32};
    use cuda_device::vector::U32x4;

    /// The module doc's attention over the f16 store: row `t`'s query head `h` read at
    /// `q[(t·n_head + h)·128 ..]`, `n_head = n_kv · packs · 8`, its output written at the same
    /// index of `y`.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[allow(
        clippy::needless_range_loop,
        reason = "a range `for` is the loop the unroller recognizes; an iterator loop keeps its array in a local depot"
    )]
    #[kernel]
    #[launch_bounds(128, 2)]
    #[launch_contract(
        domain = 1,
        block = (128, 1, 1),
        requires = (
            packs >= 1,
            rows >= 1,
            rows <= ctx,
            n_keys_buf.len() >= t_rows,
            q.len() >= t_rows * n_kv * packs * 8 * 128,
            kc.len() >= n_kv * rows * 128,
            vc.len() >= n_kv * rows * 128,
            y.len() >= t_rows * n_kv * packs * 8 * 128
        )
    )]
    pub fn gqa_prefill_flash_h128(
        q: &[f32],
        kc: &[u16],
        vc: &[u16],
        n_keys_buf: &[u32],
        scale: f32,
        n_kv: u32,
        packs: u32,
        ctx: u32,
        rows: u32,
        window: u32,
        t_rows: u32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
    ) {
        // 128-byte aligned: the layout's sectors and halves are aligned only if the tile base is.
        static mut KT: SharedArray<u32, TILE_WORDS, 128> = SharedArray::UNINIT;
        static mut VT: SharedArray<u32, TILE_WORDS, 128> = SharedArray::UNINIT;
        // SAFETY: each `static mut` above is this block's own shared allocation, TILE_WORDS
        // words; the raw form reaches it without a reference.
        let (kt, vt) = unsafe {
            (
                SharedArray::as_raw_mut_ptr(&raw mut KT),
                SharedArray::as_raw_mut_ptr(&raw mut VT),
            )
        };

        let b = thread::blockIdx_x() as usize;
        let units = n_kv as usize * packs as usize;
        let t_end = t_rows as usize;
        let n_tiles = t_end.div_ceil(POSITIONS);
        if b >= n_tiles * units {
            return; // block-uniform
        }
        let unit = b % units;
        let t0 = (n_tiles - 1 - b / units) * POSITIONS;
        let kh = unit / packs as usize;
        let head0 = unit * GROUP;
        let n_head = units * GROUP;
        let tid = thread::threadIdx_x() as usize;
        let lane = warp::lane_id() as usize;
        let wid = tid / 32;
        let g = lane / 4;
        let t4 = lane % 4;

        // Every row's keys as the walk uses them: none for a row past `t_rows` and for a refused
        // one. `lo .. hi` bounds the keys the block stages.
        let mut hi = 0u32;
        let mut lo = u32::MAX;
        let mut cnt = [0u32; 2];
        let mut first = [0u32; 2];
        let mut bad = [false; 2];
        #[unroll]
        for lp in 0..POSITIONS {
            let t = t0 + lp;
            let (c, k0, refused) = if t < t_end {
                // SAFETY: t < t_rows <= n_keys_buf.len() (launch contract).
                let c = unsafe { *n_keys_buf.get_unchecked(t) };
                if c == 0 || c > ctx {
                    (0, 0, true)
                } else {
                    (c, window_cut(c as usize, window as usize).0 as u32, false)
                }
            } else {
                (0, 0, false)
            };
            if c > 0 {
                hi = hi.max(c);
                lo = lo.min(k0);
            }
            if lp / 2 == wid {
                cnt[lp % 2] = c;
                first[lp % 2] = k0;
                bad[lp % 2] = refused;
            }
        }
        if lane == 0 && (bad[0] || bad[1]) {
            fault.raise(FaultSite::KeyCount);
        }
        // The warp's bounds: a tile past `warp_hi` or below `warp_first` holds no key of its rows,
        // one inside `warp_first_hi .. warp_lo` only keys of both.
        let warp_hi = cnt[0].max(cnt[1]);
        let warp_lo = cnt[0].min(cnt[1]);
        let warp_first = if cnt[0] == 0 {
            first[1]
        } else if cnt[1] == 0 {
            first[0]
        } else {
            first[0].min(first[1])
        };
        let warp_first_hi = first[0].max(first[1]);

        // The block's query rows as f16 pairs through the key tile: staged row `lp·GROUP + j` is
        // position `t0 + lp`'s head `head0 + j`; a row past `t_rows` is zero.
        let wd = tid % Q_PAIRS;
        let r0 = tid / Q_PAIRS;
        let q_first = (t0 * n_head + head0 + r0) * Q_PAIRS + wd;
        let q_pos = n_head * Q_PAIRS;
        let q64 = q.as_ptr().cast::<u64>();
        let mut raw = [0u64; Q_WORDS];
        #[unroll]
        for e in 0..Q_WORDS {
            if t0 + e / Q_POS_PASSES < t_end {
                let at = q_first
                    + (e / Q_POS_PASSES) * q_pos
                    + Q_ROW_STEP * (e % Q_POS_PASSES) * Q_PAIRS;
                // SAFETY: the position is below t_rows and the head head0 + Q_ROW_STEP·(e %
                // Q_POS_PASSES) + r0 < head0 + GROUP <= n_head, so the row lies inside q (launch
                // contract); q starts 8-byte aligned (host-checked), so the u64 read of values
                // 2·wd, 2·wd + 1 is aligned.
                raw[e] = unsafe { *q64.add(at) };
            }
        }
        let mut q_at = [0usize; Q_POS_PASSES];
        #[unroll]
        for j in 0..Q_POS_PASSES {
            q_at[j] = staged_word(Q_ROW_STEP * j + r0, wd);
        }
        #[unroll]
        for e in 0..Q_WORDS {
            let pair = f32x2_to_f16x2_bits(
                f32::from_bits(raw[e] as u32),
                f32::from_bits((raw[e] >> 32) as u32),
            );
            // SAFETY: row Q_ROW_STEP·e + r0 < POSITIONS·GROUP <= KEY_TILE and wd < ROW_WORDS:
            // inside KT; one owner per word.
            unsafe {
                *kt.add(q_at[e % Q_POS_PASSES] + (e / Q_POS_PASSES) * GROUP * ROW_WORDS) = pair;
            }
        }
        thread::sync_threads();
        let mut qa = [[0u32; 4]; QK_STEPS];
        #[unroll]
        for kk in 0..QK_STEPS {
            let row = wid * 16 + lane % 16;
            // SAFETY: row < POSITIONS·GROUP and words 8·kk + 4·(lane/16) .. + 4 <= ROW_WORDS are
            // one whole chunk, which staged_word keeps whole and 16-byte aligned inside KT,
            // published by the barrier above; every lane issues the load.
            qa[kk] = unsafe {
                let p = kt.add(staged_word(row, 8 * kk + 4 * (lane / 16)));
                wmma::ldmatrix_x4_shared_u32(shared::cvta_generic_to_shared_u32(
                    p.cast_const().cast::<u8>(),
                ))
            };
        }
        // Every warp has its fragments before the first key tile lands.
        thread::sync_threads();

        // Thread `tid`'s copies of a tile: pass `i` is tile row `tid / ROW_CHUNKS + PASS_KEYS·i`,
        // 16-byte column `tid % ROW_CHUNKS`.
        let src_word = kh * rows as usize * ROW_WORDS + 4 * tid;
        let k_src = kc.as_ptr().cast::<u32>().wrapping_add(src_word);
        let v_src = vc.as_ptr().cast::<u32>().wrapping_add(src_word);
        let dst_col = 4 * (tid % ROW_CHUNKS);
        let key_of_pass0 = (tid / ROW_CHUNKS) as u32;
        // Stage tile `kb` of the store `src` into `dst`, committed as one group; `full` (a
        // literal) is the tile inside `lo .. hi`, where no copy is tested.
        macro_rules! stage {
            (@copy $dst:expr, $src:expr, $kb:expr, $full:literal) => {{
                let (dst, src, kb): (*mut u32, *const u32, u32) = ($dst, $src, $kb);
                let tile_row = (kb * KEY_TILE_U32) % rows;
                let tile_src = src.wrapping_add(tile_row as usize * ROW_WORDS);
                let key0 = kb * KEY_TILE_U32 + key_of_pass0;
                for i in 0..CHUNKS {
                    cuda_device::thread::__unroll_config::<0>();
                    let at = staged_word(tid / ROW_CHUNKS + i * PASS_KEYS, dst_col);
                    // SAFETY: the tile row is below KEY_TILE and words dst_col .. + 4 are one
                    // whole chunk, which staged_word keeps whole: the 16 destination bytes are
                    // inside the tile and 16-byte aligned.
                    let d = unsafe { dst.add(at) };
                    let key = key0 + (i * PASS_KEYS) as u32;
                    if $full || (key >= lo && key < hi) {
                        // SAFETY: the key is below hi <= ctx. On the plane (rows == ctx) its row
                        // is itself; on a ring rows is whole tiles (host-checked), so the tile's
                        // KEY_TILE rows from tile_row are below rows. Either way the row is
                        // inside key head kh's store (launch contract); rows are 256 bytes and
                        // both stores start 16-byte aligned (host-checked).
                        unsafe {
                            cp_async_cg_16(d, tile_src.wrapping_add(i * PASS_KEYS * ROW_WORDS));
                        }
                    } else {
                        // SAFETY: `d` is 16 bytes inside the tile, 16-byte aligned, this thread's
                        // chunk alone, and no warp reads the tile before the barrier after this
                        // stage's wait.
                        unsafe { *d.cast::<U32x4>() = U32x4::splat(0) };
                    }
                }
                // SAFETY: closes this thread's copies above as one group.
                unsafe { cp_async_commit_group() };
            }};
            ($dst:expr, $src:expr, $kb:expr) => {
                if KEY_TILE_U32 * $kb >= lo && KEY_TILE_U32 * ($kb + 1) <= hi {
                    stage!(@copy $dst, $src, $kb, true);
                } else {
                    stage!(@copy $dst, $src, $kb, false);
                }
            };
        }
        let tiles = hi.div_ceil(KEY_TILE_U32);
        let mut kb = if hi > 0 { lo / KEY_TILE_U32 } else { 0 };
        if kb < tiles {
            stage!(kt, k_src, kb);
        }

        // This lane's `ldmatrix` addresses in the first sixteen rows and the first half-row, one
        // per chunk pair (`flash_gqa_prefill`'s walk): every other address of the walk is one of
        // these plus a constant.
        let k_row = lane % 8 + 8 * (lane / 16);
        let v_row = lane % 8 + 8 * ((lane / 8) % 2);
        let mut k_at = [0u32; HALF_PAIRS];
        let mut v_at = [0u32; HALF_PAIRS];
        #[unroll]
        for j in 0..HALF_PAIRS {
            // SAFETY: k_row, v_row < 16 <= KEY_TILE and words 8·j + 4 .. + 4 <= HALF_ROW: inside
            // the tiles; only the addresses are formed here.
            unsafe {
                k_at[j] = shared::cvta_generic_to_shared_u32(
                    kt.add(staged_word(k_row, 8 * j + 4 * ((lane / 8) % 2)))
                        .cast_const()
                        .cast::<u8>(),
                );
                v_at[j] = shared::cvta_generic_to_shared_u32(
                    vt.add(staged_word(v_row, 8 * j + 4 * (lane / 16)))
                        .cast_const()
                        .cast::<u8>(),
                );
            }
        }

        let t4k = 2 * t4 as u32;
        let mut m = [f32::NEG_INFINITY; 2];
        let mut l = [0.0f32; 2];
        let mut o = [[0.0f32; 4]; 2 * DIM_PAIRS];
        while kb < tiles {
            // The tile's first key and one past its last.
            let at0 = KEY_TILE_U32 * kb;
            let end = at0 + KEY_TILE_U32;
            // Key tile kb has landed, and every warp is done reading the value tile before it.
            // SAFETY: waits for this thread's outstanding groups; the barrier then publishes
            // every thread's copies.
            unsafe { cp_async_wait_group(0) };
            thread::sync_threads();
            stage!(vt, v_src, kb);
            let live = at0 < warp_hi && end > warp_first;

            // ---- S = Q·Kᵀ, then the online softmax into f16 weights.
            let mut pa = [[0u32; 4]; PV_STEPS];
            let mut f = [1.0f32; 2];
            if live {
                let mut sc = [[0.0f32; 4]; KEY_NT];
                #[unroll]
                for kk in 0..QK_STEPS {
                    #[unroll]
                    for nj in 0..KEY_NT / 2 {
                        // Key row 16·nj + k_row, chunk 2·kk + (lane/8) % 2.
                        let at = k_at[kk % HALF_PAIRS]
                            + (4 * (16 * nj * ROW_WORDS + HALF_ROW * (kk / HALF_PAIRS))) as u32;
                        // SAFETY: the row is below KEY_TILE and the chunk is whole inside KT
                        // (staged_word, layout_holds), published by the barrier above; every lane
                        // issues the load, then both `mma.sync` with its own fragments.
                        unsafe {
                            let bf = wmma::ldmatrix_x4_shared_u32(at);
                            sc[2 * nj] =
                                wmma::mma_m16n8k16_f32_f16(sc[2 * nj], qa[kk], [bf[0], bf[1]]);
                            sc[2 * nj + 1] =
                                wmma::mma_m16n8k16_f32_f16(sc[2 * nj + 1], qa[kk], [bf[2], bf[3]]);
                        }
                    }
                }
                prefill_softmax! {
                    unmasked: end <= warp_lo && at0 >= warp_first_hi,
                    key0: at0 + t4k,
                    tiles: (KEY_NT, PV_STEPS),
                    scores: sc,
                    counts: cnt,
                    lower: (true, first),
                    scale: scale,
                    state: (m, l, f),
                    weights: pa,
                }
                // The accumulators times f, unless no lane of the warp has a factor other than 1
                // (the vote keeps the branch uniform).
                if warp::any(f[0] != 1.0 || f[1] != 1.0) {
                    #[unroll]
                    for nd in 0..2 * DIM_PAIRS {
                        #[unroll]
                        for j in 0usize..4 {
                            o[nd][j] = mul_rn_f32(o[nd][j], f[j / 2]);
                        }
                    }
                }
            }

            // The value tile has landed, and every warp is done reading the key tile.
            // SAFETY: waits for this thread's copies of value tile kb; the barrier then publishes
            // every thread's copies before the value product reads VT.
            unsafe { cp_async_wait_group(0) };
            thread::sync_threads();
            if kb + 1 < tiles {
                stage!(kt, k_src, kb + 1);
            }

            // ---- O += P̂·V.
            if live {
                #[unroll]
                for kk2 in 0..PV_STEPS {
                    #[unroll]
                    for nd in 0..DIM_PAIRS {
                        // Value row 16·kk2 + v_row, chunk 2·nd + lane/16.
                        let at = v_at[nd % HALF_PAIRS]
                            + (4 * (16 * kk2 * ROW_WORDS + HALF_ROW * (nd / HALF_PAIRS))) as u32;
                        // SAFETY: the row is below KEY_TILE and the chunk is whole inside VT
                        // (staged_word, layout_holds), published by the barrier above; every lane
                        // issues the load, then both `mma.sync` with its own fragments.
                        unsafe {
                            let bf = wmma::ldmatrix_x4_trans_shared_u32(at);
                            o[2 * nd] =
                                wmma::mma_m16n8k16_f32_f16(o[2 * nd], pa[kk2], [bf[0], bf[1]]);
                            o[2 * nd + 1] =
                                wmma::mma_m16n8k16_f32_f16(o[2 * nd + 1], pa[kk2], [bf[2], bf[3]]);
                        }
                    }
                }
            }
            kb += 1;
        }

        // ---- the row sums over the four lanes of a row, then o · (1/l).
        let mut inv = [0.0f32; 2];
        #[unroll]
        for h in 0usize..2 {
            let a = add_rn_f32(l[h], warp::shuffle_xor_f32(l[h], 1));
            let s = add_rn_f32(a, warp::shuffle_xor_f32(a, 2));
            inv[h] = 1.0 / s;
        }
        #[unroll]
        for nd in 0..2 * DIM_PAIRS {
            #[unroll]
            for j in 0usize..4 {
                let h = j / 2;
                let t = t0 + 2 * wid + h;
                if t < t_end {
                    let d = 8 * nd + 2 * t4 + j % 2;
                    let v = if bad[h] {
                        f32::NAN
                    } else {
                        mul_rn_f32(o[nd][j], inv[h])
                    };
                    // SAFETY: t < t_rows, head0 + g < n_head and d < HEAD: the index is below
                    // t_rows·n_head·HEAD <= y.len() (launch contract); one owner lane per value.
                    unsafe {
                        *y.get_unchecked_mut((t * n_head + head0 + g) * HEAD + d) = v;
                    }
                }
            }
        }
    }
}

/// [`H128PrefillKernels::enqueue`]'s arguments: `t` rows of `n_head` query heads over `n_kv` key
/// heads, each row's live count in `n_keys`, over the f16 stores `kc` and `vc` of `rows` rows a
/// key head (the plane at `rows == ctx`, else a ring), `window` 0 for a full layer.
pub(crate) struct H128PrefillArgs<'a> {
    pub q: &'a DeviceBuffer<f32>,
    pub kc: &'a DeviceBuffer<u16>,
    pub vc: &'a DeviceBuffer<u16>,
    pub n_keys: &'a DeviceBuffer<u32>,
    pub scale: f32,
    pub n_head: usize,
    pub n_kv: usize,
    pub ctx: usize,
    pub rows: usize,
    pub window: usize,
    pub t: usize,
    pub fault: FaultSink,
    pub y: &'a mut DeviceBuffer<f32>,
}

/// Whether the walk serves `n_head` query heads over `n_kv` key heads and a store of `rows` rows
/// a key head at `ctx` positions: whole packs of [`GROUP`], and the plane or a ring of whole tiles.
#[must_use]
pub(crate) fn serves(n_head: usize, n_kv: usize, rows: usize, ctx: usize) -> bool {
    n_kv > 0
        && n_head > 0
        && n_head.is_multiple_of(n_kv * GROUP)
        && (rows == ctx || rows.is_multiple_of(KEY_TILE))
}

/// The loaded module. Owns no stream: each enqueue takes the engine stream.
pub(crate) struct H128PrefillKernels {
    module: flash_gqa_h128_prefill_kernels::LoadedModule,
}

impl H128PrefillKernels {
    /// Load this file's device bundle into `ctx`. Load-time only.
    pub(crate) fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
        // SAFETY: this package owns the embedded device bundle produced for the module above; the
        // launcher checks its launch contract.
        let module = unsafe { crate::shared_module!(flash_gqa_h128_prefill_kernels, ctx)? };
        Ok(Self { module })
    }

    /// Enqueue `args.t` rows' attention, one launch. Refused by name: a group or a store the walk
    /// does not serve ([`serves`]), an empty launch, a non-finite scale, a ring its window and
    /// rows do not fit, a short buffer and a misaligned one. Asynchronous, allocation-free,
    /// capturable.
    pub(crate) fn enqueue(
        &self,
        stream: &CudaStream,
        args: H128PrefillArgs<'_>,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "flash_gqa_h128_prefill::enqueue";
        let H128PrefillArgs {
            q,
            kc,
            vc,
            n_keys,
            scale,
            n_head,
            n_kv,
            ctx,
            rows,
            window,
            t,
            fault,
            y,
        } = args;
        if t == 0
            || rows == 0
            || rows > ctx
            || !scale.is_finite()
            || !serves(n_head, n_kv, rows, ctx)
            || (rows < ctx && (window == 0 || window > rows || t > rows - window + 1))
        {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{n_head} heads over {n_kv}, {t} rows, a store of {rows} rows at {ctx} \
                     positions, window {window}, scale {scale}"
                ),
            ));
        }
        // The walk counts keys in u32 up to one tile past the largest count.
        if ctx > u32::MAX as usize - KEY_TILE {
            return Err(GpuError::shape(
                WHAT,
                format!("ctx = {ctx}: the key walk counts to ctx + {KEY_TILE} in u32"),
            ));
        }
        let store = n_kv * rows * HEAD;
        let out = t * n_head * HEAD;
        short(
            WHAT,
            &[
                ("q", q.len(), out),
                ("kc", kc.len(), store),
                ("vc", vc.len(), store),
                ("n_keys", n_keys.len(), t),
                ("y", y.len(), out),
            ],
        )?;
        crate::tensor::check_alignment::<u64, _>(WHAT, "q", q)?;
        crate::tensor::check_alignment::<cuda_device::vector::U32x4, _>(WHAT, "kc", kc)?;
        crate::tensor::check_alignment::<cuda_device::vector::U32x4, _>(WHAT, "vc", vc)?;
        let packs = n_head / (n_kv * GROUP);
        let grid = launch_u32(WHAT, "grid", t.div_ceil(POSITIONS) * n_kv * packs)?;
        let prep = self
            .module
            .prepare_gqa_prefill_flash_h128(LaunchConfig1D::new(grid, THREADS_U32, 0))?;
        self.module.gqa_prefill_flash_h128(
            stream,
            &prep,
            q,
            kc,
            vc,
            n_keys,
            scale,
            launch_u32(WHAT, "n_kv", n_kv)?,
            launch_u32(WHAT, "packs", packs)?,
            launch_u32(WHAT, "ctx", ctx)?,
            launch_u32(WHAT, "rows", rows)?,
            launch_u32(WHAT, "window", window)?,
            launch_u32(WHAT, "t", t)?,
            fault,
            y,
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Gpu;
    use gguf::quant::f32_to_f16_bits;

    const N_KV: usize = 2;
    const NAN16: u16 = 0x7e00;

    /// One launch's shape: `t` rows at positions `base ..` of `heads` query heads.
    #[derive(Clone, Copy, Debug)]
    struct Shape {
        heads: usize,
        ctx: usize,
        rows: usize,
        window: usize,
        base: usize,
        t: usize,
    }

    /// A launch's host inputs: the query rows and the key and value rows by absolute position,
    /// `[kv][base + t][HEAD]`. The queries share a direction every 97th key lies along, so those
    /// keys hold most of a row's weight and a window one key off moves the row by percents.
    struct Inputs {
        q: Vec<f32>,
        k: Vec<f32>,
        v: Vec<f32>,
    }

    fn inputs(c: Shape) -> Inputs {
        let mut st = 0x2468_ace1u32;
        let mut next = move || {
            st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((st >> 16) & 0x3ff) as f32 / 512.0 - 1.0
        };
        let live = c.base + c.t;
        let q = (0..c.t * c.heads * HEAD)
            .map(|_| 1.0 + 0.5 * next())
            .collect();
        let half = |v: f32| gguf::quant::half_to_f32(f32_to_f16_bits(v));
        let k = (0..N_KV * live * HEAD)
            .map(|i| {
                let along = if (i / HEAD % live).is_multiple_of(97) {
                    0.5
                } else {
                    0.0
                };
                half(along + 0.25 * next())
            })
            .collect();
        let v = (0..N_KV * live * HEAD).map(|_| half(next())).collect();
        Inputs { q, k, v }
    }

    /// The rows by absolute position laid into a store: key `p` in row `p mod rows`, a row no key
    /// of the unit's windows lies in NaN.
    fn store(c: Shape, by_pos: &[f32]) -> Vec<u16> {
        let live = c.base + c.t;
        let first = window_cut(c.base + 1, c.window).0;
        let mut out = vec![NAN16; N_KV * c.rows * HEAD];
        for kv in 0..N_KV {
            for p in first..live {
                let (from, to) = ((kv * live + p) * HEAD, (kv * c.rows + p % c.rows) * HEAD);
                for d in 0..HEAD {
                    out[to + d] = f32_to_f16_bits(by_pos[from + d]);
                }
            }
        }
        out
    }

    fn launch(
        gpu: &Gpu,
        k: &H128PrefillKernels,
        c: Shape,
        (q, n_keys): (&[f32], &[u32]),
        (kc, vc): (&[u16], &[u16]),
        fault: FaultSink,
    ) -> Result<Vec<f32>, GpuError> {
        let s = gpu.stream();
        let mut y = DeviceBuffer::<f32>::zeroed(s, q.len())?;
        k.enqueue(
            s,
            H128PrefillArgs {
                q: &DeviceBuffer::from_host(s, q)?,
                kc: &DeviceBuffer::from_host(s, kc)?,
                vc: &DeviceBuffer::from_host(s, vc)?,
                n_keys: &DeviceBuffer::from_host(s, n_keys)?,
                scale: 1.0 / (HEAD as f32).sqrt(),
                n_head: c.heads,
                n_kv: N_KV,
                ctx: c.ctx,
                rows: c.rows,
                window: c.window,
                t: n_keys.len(),
                fault,
                y: &mut y,
            },
        )?;
        s.synchronize()?;
        Ok(y.to_host_vec(s)?)
    }

    /// The walk against attention computed on the host in f64 over the f16 rows it reads, one and
    /// two packs a key head, over the plane and over rings that wrap, with a window and without,
    /// at units that end inside a block and windows that start inside a tile: every output within
    /// 0.3 % of its row's largest value, and no store row outside the unit's windows read (NaN
    /// there). A row of a unit is its one-row launch bit for bit, a rerun the same bits.
    /// Mutants: the lower mask off (`lower: (false, first)`); the ring's `% rows` dropped from the
    /// tile's row; the key head read as the unit (`kh = unit`).
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_h128_prefill_is_attention_over_each_rows_window() {
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let k = H128PrefillKernels::load(gpu.context()).expect("the module");
        let scale = 1.0 / (HEAD as f64).sqrt();
        let plane = |heads, ctx, window, base, t| Shape {
            heads,
            ctx,
            rows: ctx,
            window,
            base,
            t,
        };
        let ring = |heads, rows, window, base, t| Shape {
            heads,
            ctx: 4096,
            rows,
            window,
            base,
            t,
        };
        for c in [
            plane(16, 700, 0, 0, 203),
            plane(32, 700, 0, 301, 200),
            plane(32, 700, 256, 301, 200),
            ring(16, 576, 256, 1000, 321),
            ring(32, 576, 256, 1003, 321),
            ring(32, 576, 256, 0, 300),
        ] {
            let i = inputs(c);
            let counts: Vec<u32> = (0..c.t).map(|t| (c.base + t + 1) as u32).collect();
            let (kc, vc) = (store(c, &i.k), store(c, &i.v));
            let run = |q: &[f32], n: &[u32]| {
                launch(&gpu, &k, c, (q, n), (&kc, &vc), gpu.unlabelled_sink()).expect("a launch")
            };
            let got = run(&i.q, &counts);
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&got), bits(&run(&i.q, &counts)), "{c:?}: a rerun");
            let row = c.heads * HEAD;
            for t in [0, 7, 8, c.t / 2, c.t - 1] {
                let one = run(&i.q[t * row..(t + 1) * row], &counts[t..=t]);
                assert_eq!(
                    bits(&got[t * row..(t + 1) * row]),
                    bits(&one),
                    "{c:?}: row {t} against its one-row launch"
                );
            }
            let (live, group) = (c.base + c.t, c.heads / N_KV);
            let mut worst = 0.0f64;
            for (at, (q, got)) in i.q.chunks(HEAD).zip(got.chunks(HEAD)).enumerate() {
                let (t, kv) = (at / c.heads, at % c.heads / group);
                let (first, n) = window_cut(c.base + t + 1, c.window);
                let of =
                    |p: &'_ [f32], key: usize, d: usize| f64::from(p[(kv * live + key) * HEAD + d]);
                let scores: Vec<f64> = (first..first + n)
                    .map(|key| {
                        scale
                            * (0..HEAD)
                                .map(|d| f64::from(q[d]) * of(&i.k, key, d))
                                .sum::<f64>()
                    })
                    .collect();
                let top = scores.iter().copied().fold(f64::MIN, f64::max);
                let mut want = [0.0f64; HEAD];
                let mut total = 0.0;
                for (j, s) in scores.iter().enumerate() {
                    let w = (s - top).exp();
                    total += w;
                    for (d, o) in want.iter_mut().enumerate() {
                        *o += w * of(&i.v, first + j, d);
                    }
                }
                let size = want.iter().fold(0.0f64, |m, v| m.max((v / total).abs()));
                for (d, (&g, w)) in got.iter().zip(want).enumerate() {
                    let err = (f64::from(g) - w / total).abs() / size;
                    worst = worst.max(err);
                    assert!(
                        err <= 0.003,
                        "{c:?}: head row {at} value {d} is {g}, the host's {}",
                        w / total
                    );
                }
            }
            eprintln!("{c:?}: worst error over its row's largest value {worst:.2e}");
        }
        assert!(gpu.take_fault().expect("the fault word").is_none());
    }

    /// A count of zero and one past `ctx` are the fault and NaN in their rows alone; a group the
    /// walk does not pack, a ring of no whole tiles and a unit past the ring's chunk are refused
    /// by name.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_h128_prefill_refuses_bad_counts_and_shapes() {
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let k = H128PrefillKernels::load(gpu.context()).expect("the module");
        let c = Shape {
            heads: 32,
            ctx: 256,
            rows: 256,
            window: 0,
            base: 100,
            t: 12,
        };
        let i = inputs(c);
        let (kc, vc) = (store(c, &i.k), store(c, &i.v));
        let good: Vec<u32> = (0..c.t).map(|t| (c.base + t + 1) as u32).collect();
        let sink = gpu.unlabelled_sink();
        let whole = launch(&gpu, &k, c, (&i.q, &good), (&kc, &vc), sink).expect("a launch");
        assert!(gpu.take_fault().expect("the fault word").is_none());
        for bad in [0, c.ctx as u32 + 1] {
            let mut counts = good.clone();
            counts[5] = bad;
            let got = launch(&gpu, &k, c, (&i.q, &counts), (&kc, &vc), sink).expect("a launch");
            let fault = gpu.take_fault().expect("the fault word");
            assert!(
                fault.is_some_and(|f| f.site() == Some(FaultSite::KeyCount)),
                "count {bad}"
            );
            let row = c.heads * HEAD;
            for t in 0..c.t {
                let (g, w) = (&got[t * row..(t + 1) * row], &whole[t * row..(t + 1) * row]);
                if t == 5 {
                    assert!(g.iter().all(|v| v.is_nan()), "count {bad}: row {t}");
                } else {
                    assert!(g == w, "count {bad}: row {t} moved");
                }
            }
        }
        assert!(!serves(8, 2, 256, 256), "a group of four");
        assert!(!serves(32, 2, 200, 256), "a ring of no whole tiles");
        let ring = Shape {
            rows: 128,
            window: 120,
            ..c
        };
        let refused = launch(&gpu, &k, ring, (&i.q, &good), (&kc, &vc), sink);
        assert!(refused.is_err(), "12 rows over a ring with room for 9");
    }
}
