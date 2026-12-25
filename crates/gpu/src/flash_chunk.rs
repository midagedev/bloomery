//! The latent attention of a prompt chunk: whole rows a block, both products on the tensor cores.
//!
//! The maths is [`flash`](crate::flash)'s latent attention with a sink a head: a query row of
//! `[rope 64 | latent 512]` f16 against key rows of the same width that every head shares, the
//! key's latent its value, `y = Σ softmax(scale · q·k, sink) · v`. The decode step's launch cuts one
//! row's keys over many blocks and folds their partials in a second pass; a chunk of a prompt has
//! rows enough to fill the card, so here a block is [`ROWS`] heads of one token over the token's
//! whole key range and writes `y` itself: no partial goes through memory and no merge follows.
//!
//! The query comes in the two parts the layer makes them in ([`ChunkRows`]): the part before the
//! rotation, which the block turns as it stages it, and the latent products, read where the
//! per-head product wrote them.
//!
//! One tile is [`KEYS`] keys, staged once for the block's rows:
//!
//! 1. `S = Q·Kᵀ` on `mma.sync.m16n8k16`: a warp takes sixteen rows by eight keys over half of the
//!    row's dims, so the block's sixteen warps cover the tile, and a score is the sum of its halves.
//! 2. The online softmax of [`flash`](crate::flash), in f32: a warp takes two rows, a lane a key.
//! 3. `O += P·V` on `mma.sync`: a warp takes sixteen rows by sixty-four dims, the value read from
//!    the staged key tile (`ldmatrix.trans`). A weight goes in as two f16, its rounding and what the
//!    rounding left, so the product carries the f32 weight to `2⁻²⁵` of the row's largest and stays
//!    inside the bands of the f32 accumulation.
//!
//! The last step folds the head's sink as [`online_fold`] does. A row's bits depend on its query,
//! its keys in their order and its sink alone, never on the rows beside it or the chunk's length.
//!
//! Two key sources ([`KeyRows`]): the window's ring ⧺ the chunk's own staged rows, and a list of the
//! cache's rows a token. Two outputs ([`ChunkOut`]): the rows in f32, and the columns a per-head
//! product reads, the 32-value quantizer's planes of those rows bit for bit with the rows written
//! nowhere.

use crate::cores::q8_quad;
use crate::elem::rope_pair_core;
use crate::fault::quad_finite;
use crate::flash::{
    LATENT, MMA_WIDTH, RingRows, dev_exp, f32x2_to_f16x2_bits, mma_row_words, online_fold,
    window_count, window_row,
};
use crate::gemm::GemmAct32;
use crate::tensor::{DeviceTensor, check_alignment};
use crate::{FaultSink, FaultSite, GpuError, launch_u32};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::convert::{cvt_f16x2_f32, cvt_f32_f16x2_lo};
use cuda_device::float::fma_rn_f32;
use cuda_device::vector::F32x2;
use cuda_device::{
    DisjointSlice, DynamicSharedArray, kernel, launch_bounds, launch_contract, thread, warp, wmma,
};
use cuda_host::cuda_module;
use std::sync::Arc;

/// Query rows of a block: heads of one token, whole blocks of a token's heads.
pub const ROWS: usize = 32;
/// Keys of a tile, a warp's lanes in the softmax.
const KEYS: usize = 32;
/// The block's width.
const THREADS: u32 = 512;
/// Leading dims of a row that are its rope part; the value starts after them.
const ROPE: usize = MMA_WIDTH - LATENT;
/// u32 words of a row, and of a staged row (`mma_row_words`: an `ldmatrix` phase over eight rows
/// meets each bank once).
const WORDS: usize = MMA_WIDTH / 2;
const STAGED: usize = mma_row_words(MMA_WIDTH);
/// Dims of one half of the score's walk, and its `ldmatrix.x4` steps of thirty-two.
const HALF: usize = MMA_WIDTH / 2;
const HALF_STEPS: usize = HALF / 32;
/// f16 slots, and u32 words, of a staged weight row: the tile's keys and eight of padding.
const WEIGHT_SLOTS: usize = KEYS + 8;
const WEIGHT_WORDS: usize = WEIGHT_SLOTS / 2;
/// Loads of 32 lanes that cover a row's words.
const PASSES: usize = WORDS / 32;

// The block's shared memory in u32 words: the query tile, the key tile, the two halves of the
// scores, the weights' two f16 parts, a factor a row.
const AT_KEYS: usize = ROWS * STAGED;
const AT_SCORES: usize = AT_KEYS + KEYS * STAGED;
const AT_HI: usize = AT_SCORES + 2 * ROWS * KEYS;
const AT_LO: usize = AT_HI + ROWS * WEIGHT_WORDS;
const AT_FACTOR: usize = AT_LO + ROWS * WEIGHT_WORDS;
const SHARED_BYTES: usize = (AT_FACTOR + ROWS) * 4;
const SHARED_BYTES_U32: u32 = SHARED_BYTES as u32;

// The launch contracts spell these out.
const _: () = assert!(SHARED_BYTES == 88_192 && THREADS == 512 && LATENT == 512 && ROPE == 64);
const _: () = assert!(PASSES * 32 == WORDS && HALF_STEPS * 32 == HALF && ROPE == 2 * 32);
const _: () = assert!(AT_KEYS.is_multiple_of(4) && AT_HI.is_multiple_of(4));
const _: () = assert!(AT_LO.is_multiple_of(4) && WEIGHT_WORDS.is_multiple_of(4));

/// A token's key rows, key `i` of the walk at some row of a store of [`WORDS`]-word rows.
trait KeyRows: Copy {
    /// The first word of key `key`'s row.
    ///
    /// # Safety
    /// `key` is below the token's count, and the store holds every row the source names.
    unsafe fn row(self, key: usize) -> *const u32;
}

/// Batch token `t`'s window over ring ⧺ staging ([`window_row`]).
#[derive(Clone, Copy)]
struct Window {
    rows: RingRows,
    base: u32,
    t: usize,
    ring_rows: u32,
}

impl KeyRows for Window {
    #[inline(always)]
    unsafe fn row(self, key: usize) -> *const u32 {
        // SAFETY: key < window_count(base, t, ring_rows), so window_row is a row of the ring or a
        // staged row at or before the token's own (the caller's contract).
        unsafe {
            self.rows
                .add(window_row(self.base, self.t, key, self.ring_rows) * WORDS)
        }
    }
}

/// The cache rows a token's list names.
#[derive(Clone, Copy)]
struct Listed {
    kv: *const u32,
    /// The token's first list entry.
    list: *const u32,
    cache_rows: u32,
    fault: FaultSink,
}

impl KeyRows for Listed {
    #[inline(always)]
    unsafe fn row(self, key: usize) -> *const u32 {
        // SAFETY: key is below the token's count, at most the list's stride (the caller's contract).
        let r = unsafe { *self.list.add(key) };
        let r = if r < self.cache_rows {
            r
        } else {
            self.fault.raise(FaultSite::CachePos);
            0
        };
        // SAFETY: r < cache_rows, a row of the cache.
        unsafe { self.kv.add(r as usize * WORDS) }
    }
}

/// A chunk's query rows, `[rope | latent]` in two buffers read as pairs, f32 and f16, and one token's
/// cosines and sines.
#[derive(Clone, Copy)]
struct Queries {
    /// Row `r`'s [`ROPE`] values before the rotation at `tail + r · stride`, in pairs.
    tail: *const F32x2,
    stride: usize,
    /// The block's token's `(cos, sin)` a pair.
    cs: *const F32x2,
    /// Row `r`'s [`LATENT`] values at `latent + r · LATENT / 2`, in pairs.
    latent: *const u32,
}

impl Queries {
    /// The rows of a chunk whose block works on token `t`.
    #[inline(always)]
    fn of(q: &[f32], (stride, at): (u32, u32), cs: &[f32], latent: &[u16], t: usize) -> Queries {
        Queries {
            tail: q.as_ptr().cast::<F32x2>().wrapping_add(at as usize / 2),
            stride: stride as usize / 2,
            cs: cs.as_ptr().cast::<F32x2>().wrapping_add(t * ROPE / 2),
            latent: latent.as_ptr().cast(),
        }
    }
}

/// Where a block's output rows go. The warp's accumulator holds sixty-four dims of a row in four
/// lanes: lane `t4` of the four the values `8 · nd + 2 · t4 + {0, 1}` of `v[nd]`.
trait Out {
    /// Store dims `dims .. dims + 64` of row `row`.
    ///
    /// # Safety
    /// Every lane of the warp calls it, the four lanes of a group (`lane / 4`) with one `row`, which
    /// the output holds and no other warp stores at these dims; `dims + 64 <= LATENT` and `dims` is a
    /// multiple of 64.
    unsafe fn put(&mut self, row: usize, dims: usize, v: [[f32; 2]; 8]);
}

/// The rows in f32, [`LATENT`] values each.
struct Rows<'y> {
    y: DisjointSlice<'y, f32>,
}

impl Out for Rows<'_> {
    #[inline(always)]
    #[allow(
        clippy::needless_range_loop,
        reason = "a range `for` is the loop the unroller recognizes"
    )]
    unsafe fn put(&mut self, row: usize, dims: usize, v: [[f32; 2]; 8]) {
        let t4 = warp::lane_id() as usize % 4;
        for nd in 0..8usize {
            thread::__unroll_config::<0>();
            let d = dims + 8 * nd + 2 * t4;
            // SAFETY: the row is the output's and d + 1 < LATENT (the caller's contract), one thread a
            // value.
            unsafe {
                *self.y.get_unchecked_mut(row * LATENT + d) = v[nd][0];
                *self.y.get_unchecked_mut(row * LATENT + d + 1) = v[nd][1];
            }
        }
    }
}

/// Each row as a column of a 32-value scratch (`GemmAct32`): `quant32_group`'s planes.
struct Blocks32<'q, 'd, 's> {
    q: DisjointSlice<'q, u32>,
    d: DisjointSlice<'d, f32>,
    s: DisjointSlice<'s, i32>,
    steps: usize,
    fault: FaultSink,
}

impl Out for Blocks32<'_, '_, '_> {
    /// The rule is `quant32_group`'s, value for value: the scale the block's largest magnitude over
    /// 127 (1 for a block of zeros), the codes and their sum `cores::q8_quad`'s, a block holding a
    /// value that is not finite refused with a NaN scale and zero codes, and raised.
    #[inline(always)]
    unsafe fn put(&mut self, row: usize, dims: usize, v: [[f32; 2]; 8]) {
        let lane = warp::lane_id() as usize;
        let (group, t4) = (lane / 4, lane % 4);
        for half in 0..2usize {
            thread::__unroll_config::<0>();
            let v = [
                v[4 * half],
                v[4 * half + 1],
                v[4 * half + 2],
                v[4 * half + 3],
            ];
            let lo = [v[0][0], v[0][1], v[1][0], v[1][1]];
            let hi = [v[2][0], v[2][1], v[3][0], v[3][1]];
            let bad = warp::ballot(!(quad_finite(lo) & quad_finite(hi)));
            let refused = (bad >> (4 * group)) & 0xf != 0;
            let mut amax = 0.0f32;
            for i in 0..4usize {
                thread::__unroll_config::<0>();
                amax = amax.max(lo[i].abs()).max(hi[i].abs());
            }
            amax = amax.max(warp::shuffle_xor_f32(amax, 1));
            amax = amax.max(warp::shuffle_xor_f32(amax, 2));
            let dv = if amax > 0.0 { amax / 127.0 } else { 1.0 };
            let ((w_lo, s_lo), (w_hi, s_hi)) = (q8_quad(lo, dv), q8_quad(hi, dv));
            let mut sum = s_lo + s_hi;
            sum += warp::shuffle_xor(sum as u32, 1) as i32;
            sum += warp::shuffle_xor(sum as u32, 2) as i32;
            let (w_lo, w_hi, sum, dv) = if refused {
                (0, 0, 0, f32::NAN)
            } else {
                (w_lo, w_hi, sum, dv)
            };
            // A word holds four values: two of this lane's and the two of the lane beside it. The
            // even lane takes the words of the even `nd`, the odd lane those of the odd.
            let (o_lo, o_hi) = (warp::shuffle_xor(w_lo, 1), warp::shuffle_xor(w_hi, 1));
            let odd = t4 % 2;
            let word = |mine: u32, other: u32| {
                if odd == 0 {
                    (mine & 0xffff) | (other << 16)
                } else {
                    (other >> 16) | (mine & 0xffff_0000)
                }
            };
            let b = dims / 32 + half;
            // Block b's word of the pair `nd` and the lanes t4, t4 ^ 1 is 2 · nd + t4 / 2.
            let at = 16 * self.steps * row + 8 * b + t4 / 2 + 2 * odd;
            // SAFETY: b < LATENT / 32 <= 2 · steps, so the words lie in the row's 16 · steps and the
            // entry in its 2 · steps (the caller's contract); one lane stores each word, and lane 0
            // of the four the scale and the sum.
            unsafe {
                *self.q.get_unchecked_mut(at) = word(w_lo, o_lo);
                *self.q.get_unchecked_mut(at + 4) = word(w_hi, o_hi);
                if t4 == 0 {
                    *self.d.get_unchecked_mut(2 * self.steps * row + b) = dv;
                    *self.s.get_unchecked_mut(2 * self.steps * row + b) = sum;
                }
            }
            if refused && t4 == 0 {
                self.fault.raise(FaultSite::QuantColumn);
            }
        }
    }
}

/// The block's walk (the module doc) for query rows `base_row .. base_row + ROWS`, one token's,
/// over the token's `limit` keys.
///
/// # Safety
/// Every thread of a [`THREADS`]-thread block calls it with the same arguments; `shared` is the
/// block's dynamic shared memory of [`SHARED_BYTES`] bytes, 16-byte aligned; `q` holds the rows and
/// its three parts start 8-byte aligned; `src` holds `limit` keys; `sinks` holds `heads` values; `out`
/// holds the rows, and no other block writes them.
#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    reason = "a range `for` is the loop the unroller recognizes; the arguments are the kernel's own"
)]
unsafe fn walk<K: KeyRows, O: Out>(
    shared: *mut u32,
    q: Queries,
    src: K,
    limit: usize,
    (base_row, heads): (usize, usize),
    sinks: &[f32],
    scale: f32,
    mut out: O,
) {
    let lane = warp::lane_id() as usize;
    let wid = thread::threadIdx_x() as usize / 32;
    // SAFETY: the offsets are inside the block's allocation (the constants above).
    let (qs, kt, scores, hi, lo, factor) = unsafe {
        (
            shared,
            shared.add(AT_KEYS),
            shared.add(AT_SCORES).cast::<f32>(),
            shared.add(AT_HI),
            shared.add(AT_LO),
            shared.add(AT_FACTOR).cast::<f32>(),
        )
    };

    // The query rows as f16: warp `wid` stages rows `wid` and `wid + 16`. The first pass is the
    // rotated part, a lane a pair, the others the latent, f16 as they lie.
    // SAFETY: lane < ROPE / 2 pairs of the token's row.
    let cs = unsafe { *q.cs.add(lane) }.to_array();
    let mut tail = [F32x2::splat(0.0); 2];
    let mut raw = [0u32; 2 * PASSES];
    for e in 0..2 * PASSES {
        thread::__unroll_config::<0>();
        let row = base_row + wid + 16 * (e / PASSES);
        // SAFETY: the row is one of the block's; lane < ROPE / 2 pairs of its tail, and lane + 32 ·
        // (pass − 1) < LATENT / 2 pairs of its latent.
        unsafe {
            if e % PASSES == 0 {
                tail[e / PASSES] = *q.tail.add(row * q.stride + lane);
            } else {
                raw[e] = *q
                    .latent
                    .add(row * (LATENT / 2) + lane + 32 * (e % PASSES - 1));
            }
        }
    }
    for e in 0..2 * PASSES {
        thread::__unroll_config::<0>();
        let pair = if e % PASSES == 0 {
            let v = tail[e / PASSES].to_array();
            let (a, b) = rope_pair_core(v[0], v[1], cs[0], cs[1]);
            f32x2_to_f16x2_bits(a, b)
        } else {
            raw[e]
        };
        // SAFETY: row < ROWS and the word is below WORDS <= STAGED: inside the query tile, one
        // thread a word.
        unsafe { *qs.add((wid + 16 * (e / PASSES)) * STAGED + lane + 32 * (e % PASSES)) = pair };
    }

    // `ldmatrix` lane roles (PTX ISA, `mma.sync.m16n8k16` fragments): A holds row `lane % 16`, eight
    // values at half `lane / 16`; B of the scores key `lane % 8`, octet `lane / 8`; B of the values,
    // transposed, key `lane % 8 + 8 · ((lane / 8) % 2)`, dim octet `lane / 16`.
    let (a_row, a_half) = (lane % 16, lane / 16);
    let v_key = lane % 8 + 8 * ((lane / 8) % 2);
    // The accumulator's rows `group` and `group + 8`, columns `2 · t4 + {0, 1}`.
    let (group, t4) = (lane / 4, lane % 4);
    // The warp's part of the scores: half of the dims, sixteen rows, eight keys.
    let (s_half, s_rows, s_keys) = (wid / 8, 16 * ((wid / 4) % 2), 8 * (wid % 4));
    // The warp's part of the output: sixteen rows, sixty-four dims.
    let (o_rows, o_dims) = (16 * (wid / 8), 64 * (wid % 8));

    let mut mx = [f32::NEG_INFINITY; 2];
    let mut ss = [0.0f32; 2];
    let mut o = [[0.0f32; 4]; 8];
    let mut blk = 0usize;
    while blk < limit {
        // Every read of the tile before is done; on the first pass this publishes the query tile.
        thread::sync_threads();
        let mut kr = [0u32; 2 * PASSES];
        for rr in 0..2usize {
            thread::__unroll_config::<0>();
            let key = blk + 2 * wid + rr;
            if key < limit {
                // SAFETY: key < limit (the caller's contract on `src`).
                let row = unsafe { src.row(key) };
                for i in 0..PASSES {
                    thread::__unroll_config::<0>();
                    // SAFETY: lane + 32 · i < WORDS, a word of that row.
                    kr[rr * PASSES + i] = unsafe { *row.add(lane + 32 * i) };
                }
            }
        }
        for e in 0..2 * PASSES {
            thread::__unroll_config::<0>();
            let at = (2 * wid + e / PASSES) * STAGED + lane + 32 * (e % PASSES);
            // SAFETY: the row is below KEYS and the word below WORDS <= STAGED: inside the key
            // tile, one thread a word. A key past the limit is zero, its row not read.
            unsafe { *kt.add(at) = kr[e] };
        }
        thread::sync_threads();

        // ---- S = Q · Kᵀ, half of the dims a warp.
        let mut c = [0.0f32; 4];
        for s in 0..HALF_STEPS {
            thread::__unroll_config::<0>();
            let w = (s_half * HALF + 32 * s) / 2;
            // SAFETY: the key row is below KEYS and its words w .. w + 16 <= WORDS, the query row
            // below ROWS and its words w .. w + 16: inside the tiles, 16-byte aligned (STAGED, w and
            // the offsets are multiples of four words), published by the barrier above; every lane
            // of the warp issues the loads and both `mma.sync`.
            unsafe {
                let b =
                    wmma::ldmatrix_x4_shared_u32(cuda_device::shared::cvta_generic_to_shared_u32(
                        kt.add((s_keys + lane % 8) * STAGED + w + 4 * (lane / 8))
                            .cast_const()
                            .cast::<u8>(),
                    ));
                let a = qs.add((s_rows + a_row) * STAGED + w + 4 * a_half);
                let a0 = wmma::ldmatrix_x4_shared_u32(
                    cuda_device::shared::cvta_generic_to_shared_u32(a.cast_const().cast::<u8>()),
                );
                c = wmma::mma_m16n8k16_f32_f16(c, a0, [b[0], b[1]]);
                let a1 =
                    wmma::ldmatrix_x4_shared_u32(cuda_device::shared::cvta_generic_to_shared_u32(
                        a.add(8).cast_const().cast::<u8>(),
                    ));
                c = wmma::mma_m16n8k16_f32_f16(c, a1, [b[2], b[3]]);
            }
        }
        for j in 0usize..4 {
            thread::__unroll_config::<0>();
            let row = s_rows + group + 8 * (j / 2);
            let key = s_keys + 2 * t4 + j % 2;
            // SAFETY: s_half < 2, row < ROWS and key < KEYS: a score slot, one thread a slot.
            unsafe { *scores.add((s_half * ROWS + row) * KEYS + key) = c[j] };
        }
        thread::sync_threads();

        // ---- the online softmax: warp `wid` owns rows `wid` and `wid + 16`, a lane a key.
        for rr in 0..2usize {
            thread::__unroll_config::<0>();
            let row = wid + 16 * rr;
            // SAFETY: both slots are inside the scores, published by the barrier above.
            let sum =
                unsafe { *scores.add(row * KEYS + lane) + *scores.add((ROWS + row) * KEYS + lane) };
            let sv = if blk + lane < limit {
                scale * sum
            } else {
                f32::NEG_INFINITY
            };
            let top = warp::reduce_max_f32(sv);
            let mut f = 1.0f32;
            if top > mx[rr] {
                // A first bump scales by 0: the accumulators are still zero.
                f = if mx[rr] > f32::NEG_INFINITY {
                    dev_exp(mx[rr] - top)
                } else {
                    0.0
                };
                ss[rr] *= f;
                mx[rr] = top;
            }
            let p = if sv == f32::NEG_INFINITY {
                0.0
            } else {
                dev_exp(sv - mx[rr])
            };
            ss[rr] += warp::reduce_sum_f32(p);
            let p_hi = cvt_f16x2_f32(p, 0.0);
            let p_lo = cvt_f16x2_f32(p - cvt_f32_f16x2_lo(p_hi), 0.0);
            // SAFETY: row < ROWS and lane < KEYS <= WEIGHT_SLOTS: a slot of each weight tile, one
            // lane a slot; the factor's slot is lane 0's.
            unsafe {
                *hi.cast::<u16>().add(row * WEIGHT_SLOTS + lane) = p_hi as u16;
                *lo.cast::<u16>().add(row * WEIGHT_SLOTS + lane) = p_lo as u16;
                if lane == 0 {
                    *factor.add(row) = f;
                }
            }
        }
        thread::sync_threads();

        // ---- O = O · f + P · V, sixteen rows by sixty-four dims a warp. The product of a tile starts at
        // zero and joins the row's sum by one rounded fma: `mma.sync` does not round its own sum
        // to nearest, and a loss a product at the size of the row's sum would add up over the row's keys.
        // SAFETY: o_rows + group + 8 < ROWS: the rows' factors, published by the barrier above.
        let f = unsafe { [*factor.add(o_rows + group), *factor.add(o_rows + group + 8)] };
        let mut tile = [[0.0f32; 4]; 8];
        for kk in 0..KEYS / 16 {
            thread::__unroll_config::<0>();
            // SAFETY: weight row below ROWS and words 8 · kk + 4 · a_half .. + 4 <= KEYS / 2, the key
            // row below KEYS and its value words inside WORDS (ROPE + o_dims + 64 <= MMA_WIDTH):
            // inside their tiles, 16-byte aligned, published; every lane of the warp issues each load
            // and `mma.sync`.
            unsafe {
                let w_at = (o_rows + a_row) * WEIGHT_WORDS + 8 * kk + 4 * a_half;
                let p_hi =
                    wmma::ldmatrix_x4_shared_u32(cuda_device::shared::cvta_generic_to_shared_u32(
                        hi.add(w_at).cast_const().cast::<u8>(),
                    ));
                let p_lo =
                    wmma::ldmatrix_x4_shared_u32(cuda_device::shared::cvta_generic_to_shared_u32(
                        lo.add(w_at).cast_const().cast::<u8>(),
                    ));
                for nd in 0..4usize {
                    thread::__unroll_config::<0>();
                    let v_at =
                        (16 * kk + v_key) * STAGED + (ROPE + o_dims + 16 * nd) / 2 + 4 * a_half;
                    let b = wmma::ldmatrix_x4_trans_shared_u32(
                        cuda_device::shared::cvta_generic_to_shared_u32(
                            kt.add(v_at).cast_const().cast::<u8>(),
                        ),
                    );
                    let (l, r) = ([b[0], b[1]], [b[2], b[3]]);
                    let (even, odd) = (2 * nd, 2 * nd + 1);
                    // The remainders first: they are the small ones.
                    tile[even] = wmma::mma_m16n8k16_f32_f16(tile[even], p_lo, l);
                    tile[even] = wmma::mma_m16n8k16_f32_f16(tile[even], p_hi, l);
                    tile[odd] = wmma::mma_m16n8k16_f32_f16(tile[odd], p_lo, r);
                    tile[odd] = wmma::mma_m16n8k16_f32_f16(tile[odd], p_hi, r);
                }
            }
        }
        for nd in 0..8usize {
            thread::__unroll_config::<0>();
            for j in 0usize..4 {
                thread::__unroll_config::<0>();
                o[nd][j] = fma_rn_f32(o[nd][j], f[j / 2], tile[nd][j]);
            }
        }
        blk += KEYS;
    }

    // The head's sink joins the row's sums as one more logit without a value; the row's factor is
    // its rescale over the sum.
    thread::sync_threads();
    for rr in 0..2usize {
        thread::__unroll_config::<0>();
        let row = wid + 16 * rr;
        // SAFETY: (base_row + row) % heads < heads <= sinks.len() (the caller's contract).
        let sink = unsafe { *sinks.get_unchecked((base_row + row) % heads) };
        let (_, s, f) = online_fold(mx[rr], ss[rr], 1.0, sink, 1.0, 0.0);
        if lane == 0 {
            // SAFETY: row < ROWS: the row's factor, lane 0 its writer.
            unsafe { *factor.add(row) = if limit > 0 && s > 0.0 { f / s } else { 0.0 } };
        }
    }
    thread::sync_threads();
    for j in 0..2usize {
        thread::__unroll_config::<0>();
        let row = o_rows + group + 8 * j;
        // SAFETY: row < ROWS: a factor the barrier above published.
        let f = unsafe { *factor.add(row) };
        let mut v = [[0.0f32; 2]; 8];
        for nd in 0..8usize {
            thread::__unroll_config::<0>();
            v[nd] = [o[nd][2 * j] * f, o[nd][2 * j + 1] * f];
        }
        // SAFETY: the row is one of the block's, the warp's dims lie inside LATENT and no other warp
        // stores them (the caller's contract).
        unsafe { out.put(base_row + row, o_dims, v) };
    }
}

#[cuda_module]
mod flash_chunk_kernels {
    use super::*;

    /// The window attention of `tokens` tokens at positions `b .. b + tokens`, `b = pos[0]`, whose
    /// own rows sit in `stage` while the ring still holds the positions below `b`: token `t` over
    /// its [`window_count`]`(b, t, ring_rows)` keys in slot order.
    #[kernel]
    #[launch_bounds(512)]
    #[launch_contract(
        domain = 1,
        block = (512, 1, 1),
        dynamic_shared = 88192,
        requires = (
            pos.len() >= 1,
            ring_rows >= 1,
            heads >= 32,
            q_stride >= q_at + 64,
            q.len() >= tokens * heads * q_stride,
            cs.len() >= tokens * 64,
            latent.len() >= tokens * heads * 512,
            ring.len() >= ring_rows * 576,
            stage.len() >= tokens * 576,
            sinks.len() >= heads,
            y.len() >= tokens * heads * 512
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    pub fn flash_chunk_window(
        q: &[f32],
        cs: &[f32],
        latent: &[u16],
        ring: &[u16],
        stage: &[u16],
        pos: &[u32],
        sinks: &[f32],
        scale: f32,
        q_stride: u32,
        q_at: u32,
        tokens: u32,
        heads: u32,
        ring_rows: u32,
        y: DisjointSlice<f32>,
    ) {
        let base_row = thread::blockIdx_x() as usize * ROWS;
        let heads = heads as usize;
        if base_row >= tokens as usize * heads {
            return; // block-uniform
        }
        let t = base_row / heads;
        // SAFETY: pos.len() >= 1 (launch contract).
        let base = unsafe { *pos.get_unchecked(0) };
        let src = Window {
            rows: RingRows::split(ring, stage, ring_rows),
            base,
            t,
            ring_rows,
        };
        let limit = window_count(base, t, ring_rows);
        // SAFETY: the launch contract sizes the buffers and the shared memory; the host holds heads
        // to a multiple of ROWS, so the block's rows are one token's, the query's stride and offset
        // to whole pairs and its three buffers to 8-byte alignment.
        unsafe {
            let shared = DynamicSharedArray::<u32, 16>::get();
            walk(
                shared,
                Queries::of(q, (q_stride, q_at), cs, latent, t),
                src,
                limit,
                (base_row, heads),
                sinks,
                scale,
                Rows { y },
            );
        }
    }

    /// [`flash_chunk_window`] with each row stored as a column of a 32-value scratch ([`Blocks32`]).
    #[kernel]
    #[launch_bounds(512)]
    #[launch_contract(
        domain = 1,
        block = (512, 1, 1),
        dynamic_shared = 88192,
        requires = (
            pos.len() >= 1,
            ring_rows >= 1,
            heads >= 32,
            q_stride >= q_at + 64,
            q.len() >= tokens * heads * q_stride,
            cs.len() >= tokens * 64,
            latent.len() >= tokens * heads * 512,
            ring.len() >= ring_rows * 576,
            stage.len() >= tokens * 576,
            sinks.len() >= heads,
            steps >= 8,
            oq.len() >= tokens * heads * 16 * steps,
            od.len() >= tokens * heads * 2 * steps,
            os.len() >= tokens * heads * 2 * steps
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    pub fn flash_chunk_window_q32(
        q: &[f32],
        cs: &[f32],
        latent: &[u16],
        ring: &[u16],
        stage: &[u16],
        pos: &[u32],
        sinks: &[f32],
        scale: f32,
        q_stride: u32,
        q_at: u32,
        tokens: u32,
        heads: u32,
        ring_rows: u32,
        steps: u32,
        fault: FaultSink,
        oq: DisjointSlice<u32>,
        od: DisjointSlice<f32>,
        os: DisjointSlice<i32>,
    ) {
        let base_row = thread::blockIdx_x() as usize * ROWS;
        let heads = heads as usize;
        if base_row >= tokens as usize * heads {
            return; // block-uniform
        }
        let t = base_row / heads;
        // SAFETY: pos.len() >= 1 (launch contract).
        let base = unsafe { *pos.get_unchecked(0) };
        let src = Window {
            rows: RingRows::split(ring, stage, ring_rows),
            base,
            t,
            ring_rows,
        };
        let limit = window_count(base, t, ring_rows);
        // SAFETY: the launch contract sizes the buffers and the shared memory; the host holds heads
        // to a multiple of ROWS, so the block's rows are one token's, the query's stride and offset
        // to whole pairs and its three buffers to 8-byte alignment.
        unsafe {
            let shared = DynamicSharedArray::<u32, 16>::get();
            walk(
                shared,
                Queries::of(q, (q_stride, q_at), cs, latent, t),
                src,
                limit,
                (base_row, heads),
                sinks,
                scale,
                Blocks32 {
                    q: oq,
                    d: od,
                    s: os,
                    steps: steps as usize,
                    fault,
                },
            );
        }
    }

    /// The attention of `tokens` tokens over the cache rows their lists name: token `t` over
    /// `list[t · stride ..][.. counts[t]]` in the list's order. A count of 0 or past `stride` raises
    /// [`FaultSite::KeyCount`] and an entry past the cache [`FaultSite::CachePos`], each walked as
    /// `flash_latent_mma_sel` walks it.
    #[kernel]
    #[launch_bounds(512)]
    #[launch_contract(
        domain = 1,
        block = (512, 1, 1),
        dynamic_shared = 88192,
        requires = (
            cache_rows >= 1,
            heads >= 32,
            q_stride >= q_at + 64,
            q.len() >= tokens * heads * q_stride,
            cs.len() >= tokens * 64,
            latent.len() >= tokens * heads * 512,
            kv.len() >= cache_rows * 576,
            list.len() >= tokens * stride,
            counts.len() >= tokens,
            sinks.len() >= heads,
            y.len() >= tokens * heads * 512
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    pub fn flash_chunk_listed(
        q: &[f32],
        cs: &[f32],
        latent: &[u16],
        kv: &[u16],
        list: &[u32],
        counts: &[u32],
        sinks: &[f32],
        scale: f32,
        q_stride: u32,
        q_at: u32,
        tokens: u32,
        heads: u32,
        cache_rows: u32,
        stride: u32,
        fault: FaultSink,
        y: DisjointSlice<f32>,
    ) {
        let base_row = thread::blockIdx_x() as usize * ROWS;
        let heads = heads as usize;
        if base_row >= tokens as usize * heads {
            return; // block-uniform
        }
        let t = base_row / heads;
        // SAFETY: t < tokens <= counts.len() (launch contract).
        let count = unsafe { *counts.get_unchecked(t) };
        if (count == 0 || count > stride) && thread::threadIdx_x() == 0 {
            fault.raise(FaultSite::KeyCount);
        }
        let src = Listed {
            kv: kv.as_ptr().cast(),
            list: list.as_ptr().wrapping_add(t * stride as usize),
            cache_rows,
            fault,
        };
        let limit = count.min(stride) as usize;
        // SAFETY: as in `flash_chunk_window`; the list holds stride entries a token.
        unsafe {
            let shared = DynamicSharedArray::<u32, 16>::get();
            walk(
                shared,
                Queries::of(q, (q_stride, q_at), cs, latent, t),
                src,
                limit,
                (base_row, heads),
                sinks,
                scale,
                Rows { y },
            );
        }
    }

    /// [`flash_chunk_listed`] with each row stored as a column of a 32-value scratch ([`Blocks32`]).
    #[kernel]
    #[launch_bounds(512)]
    #[launch_contract(
        domain = 1,
        block = (512, 1, 1),
        dynamic_shared = 88192,
        requires = (
            cache_rows >= 1,
            heads >= 32,
            q_stride >= q_at + 64,
            q.len() >= tokens * heads * q_stride,
            cs.len() >= tokens * 64,
            latent.len() >= tokens * heads * 512,
            kv.len() >= cache_rows * 576,
            list.len() >= tokens * stride,
            counts.len() >= tokens,
            sinks.len() >= heads,
            steps >= 8,
            oq.len() >= tokens * heads * 16 * steps,
            od.len() >= tokens * heads * 2 * steps,
            os.len() >= tokens * heads * 2 * steps
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    pub fn flash_chunk_listed_q32(
        q: &[f32],
        cs: &[f32],
        latent: &[u16],
        kv: &[u16],
        list: &[u32],
        counts: &[u32],
        sinks: &[f32],
        scale: f32,
        q_stride: u32,
        q_at: u32,
        tokens: u32,
        heads: u32,
        cache_rows: u32,
        stride: u32,
        fault: FaultSink,
        steps: u32,
        oq: DisjointSlice<u32>,
        od: DisjointSlice<f32>,
        os: DisjointSlice<i32>,
    ) {
        let base_row = thread::blockIdx_x() as usize * ROWS;
        let heads = heads as usize;
        if base_row >= tokens as usize * heads {
            return; // block-uniform
        }
        let t = base_row / heads;
        // SAFETY: t < tokens <= counts.len() (launch contract).
        let count = unsafe { *counts.get_unchecked(t) };
        if (count == 0 || count > stride) && thread::threadIdx_x() == 0 {
            fault.raise(FaultSite::KeyCount);
        }
        let src = Listed {
            kv: kv.as_ptr().cast(),
            list: list.as_ptr().wrapping_add(t * stride as usize),
            cache_rows,
            fault,
        };
        let limit = count.min(stride) as usize;
        // SAFETY: as in `flash_chunk_window`; the list holds stride entries a token.
        unsafe {
            let shared = DynamicSharedArray::<u32, 16>::get();
            walk(
                shared,
                Queries::of(q, (q_stride, q_at), cs, latent, t),
                src,
                limit,
                (base_row, heads),
                sinks,
                scale,
                Blocks32 {
                    q: oq,
                    d: od,
                    s: os,
                    steps: steps as usize,
                    fault,
                },
            );
        }
    }
}

/// The launches, loaded into a context.
pub struct FlashChunkKernels {
    module: flash_chunk_kernels::LoadedModule,
}

/// Where a chunk's rows go: `tokens · heads` rows of 512 f32 values, or as many columns of a scratch
/// of K = 512, `Gemm32Kernels::enqueue_quantize_gemm32`'s planes of those rows, a row holding a value
/// that is not finite raised as that launch raises it.
pub enum ChunkOut<'a> {
    Rows(&'a mut DeviceBuffer<f32>),
    Blocks32(&'a mut GemmAct32),
}

/// What both launches read and write: `tokens · heads` query rows, one sink a head, the logits'
/// scale, and the same rows of latent outputs. Row `r`'s rope part is `q[r · q_stride + q_at ..]`,
/// 64 values before the rotation by its token's `cs` (`[cos, sin]` a pair, a row a token); its latent
/// part is `latent[r · 512 ..]`, f16 bits ([`crate::heads_gemm::HeadOut::F16`]).
pub struct ChunkRows<'a> {
    pub q: &'a DeviceBuffer<f32>,
    pub q_stride: usize,
    pub q_at: usize,
    pub cs: &'a DeviceBuffer<f32>,
    pub latent: &'a DeviceBuffer<u16>,
    pub sinks: &'a DeviceBuffer<f32>,
    pub tokens: usize,
    pub heads: usize,
    pub kq_scale: f32,
    pub y: ChunkOut<'a>,
    pub fault: FaultSink,
}

/// A window layer's keys: the ring of the positions before the chunk, the chunk's own rows (row `j`
/// position `pos[0] + j`) and the chunk's first position.
pub struct WindowKeys<'a> {
    pub ring: &'a DeviceTensor<u16>,
    pub stage: &'a DeviceTensor<u16>,
    pub pos: &'a DeviceBuffer<u32>,
}

/// A sparse layer's keys: token `t`'s rows of `kv` at `list[t · stride ..][.. counts[t]]`.
pub struct ListedKeys<'a> {
    pub kv: &'a DeviceTensor<u16>,
    pub list: &'a DeviceBuffer<u32>,
    pub counts: &'a DeviceBuffer<u32>,
    pub stride: usize,
}

/// A checked launch of a chunk: its grid and the scalars both kernels take.
struct ChunkLaunch {
    grid: u32,
    tokens: u32,
    heads: u32,
    q_stride: u32,
    q_at: u32,
    rows: usize,
}

impl ChunkRows<'_> {
    /// The launch of the rows. Refused by name: heads that are not whole blocks, no token, a scale
    /// that is not finite, a rope part that is not whole pairs inside its row, a short buffer or a
    /// query part not 8-byte aligned.
    fn check(&self, what: &'static str) -> Result<ChunkLaunch, GpuError> {
        let rows = self.tokens * self.heads;
        if rows == 0
            || !self.heads.is_multiple_of(ROWS)
            || !self.kq_scale.is_finite()
            || !self.q_stride.is_multiple_of(2)
            || !self.q_at.is_multiple_of(2)
            || self.q_at + ROPE > self.q_stride
        {
            return Err(GpuError::shape(
                what,
                format!(
                    "{} tokens of {} heads (whole blocks of {ROWS}) at scale {}, the rope part's \
                     {ROPE} values from {} of rows of {} (whole pairs)",
                    self.tokens, self.heads, self.kq_scale, self.q_at, self.q_stride
                ),
            ));
        }
        crate::short(
            what,
            &[
                ("q", self.q.len(), rows * self.q_stride),
                ("cs", self.cs.len(), self.tokens * ROPE),
                ("latent", self.latent.len(), rows * LATENT),
                ("sinks", self.sinks.len(), self.heads),
            ],
        )?;
        match &self.y {
            ChunkOut::Rows(y) => crate::short(what, &[("y", y.len(), rows * LATENT)])?,
            // The scratch's own columns are `GemmAct32::planes_mut`'s check.
            ChunkOut::Blocks32(act) if act.k() == LATENT => {}
            ChunkOut::Blocks32(act) => {
                return Err(GpuError::shape(
                    what,
                    format!("columns of {} values for rows of {LATENT}", act.k()),
                ));
            }
        }
        for (name, b) in [("q", self.q), ("cs", self.cs)] {
            check_alignment::<F32x2, _>(what, name, b)?;
        }
        check_alignment::<u32, _>(what, "latent", self.latent)?;
        Ok(ChunkLaunch {
            grid: launch_u32(what, "blocks", rows / ROWS)?,
            tokens: launch_u32(what, "tokens", self.tokens)?,
            heads: launch_u32(what, "heads", self.heads)?,
            q_stride: launch_u32(what, "q_stride", self.q_stride)?,
            q_at: launch_u32(what, "q_at", self.q_at)?,
            rows,
        })
    }
}

/// A store of key rows: at least `rows` rows of [`MMA_WIDTH`].
fn check_store(
    what: &'static str,
    name: &str,
    t: &DeviceTensor<u16>,
    rows: usize,
) -> Result<(), GpuError> {
    if t.cols() != MMA_WIDTH || t.rows() < rows {
        return Err(GpuError::shape(
            what,
            format!(
                "{name} is {}x{}, needs {rows} rows of {MMA_WIDTH}",
                t.rows(),
                t.cols()
            ),
        ));
    }
    Ok(())
}

impl FlashChunkKernels {
    /// Load this file's device bundle into `ctx`. Load-time only.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<FlashChunkKernels, GpuError> {
        // SAFETY: this crate owns the embedded device bundle produced for the module above; the
        // launcher checks its launch contract.
        let module = unsafe { crate::shared_module!(flash_chunk_kernels, ctx)? };
        Ok(FlashChunkKernels { module })
    }

    /// Enqueue a chunk's window attention, one launch. The ring is not written
    /// (`FlashKernels::enqueue_kv_ring_commit` does that after). Refused by name: [`ChunkRows`]'
    /// shapes, a ring or stage of another width, a stage short of the tokens, no position word.
    /// Asynchronous, allocation-free, capturable.
    pub fn enqueue_window(
        &self,
        stream: &CudaStream,
        a: ChunkRows<'_>,
        k: WindowKeys<'_>,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "flash_chunk::enqueue_window";
        let l = a.check(WHAT)?;
        check_store(WHAT, "the ring", k.ring, 1)?;
        check_store(WHAT, "the stage", k.stage, a.tokens)?;
        if k.pos.is_empty() {
            return Err(GpuError::shape(WHAT, "the position buffer holds no word"));
        }
        let ring_rows = launch_u32(WHAT, "ring rows", k.ring.rows())?;
        let cfg = LaunchConfig1D::new(l.grid, THREADS, SHARED_BYTES_U32);
        match a.y {
            ChunkOut::Rows(y) => {
                let prep = self.module.prepare_flash_chunk_window(cfg)?;
                self.module.flash_chunk_window(
                    stream,
                    &prep,
                    a.q,
                    a.cs,
                    a.latent,
                    k.ring.buf(),
                    k.stage.buf(),
                    k.pos,
                    a.sinks,
                    a.kq_scale,
                    l.q_stride,
                    l.q_at,
                    l.tokens,
                    l.heads,
                    ring_rows,
                    y,
                )?;
            }
            ChunkOut::Blocks32(act) => {
                let steps = launch_u32(WHAT, "steps", act.steps())?;
                let p = act.planes_mut(WHAT, l.rows)?;
                let prep = self.module.prepare_flash_chunk_window_q32(cfg)?;
                self.module.flash_chunk_window_q32(
                    stream,
                    &prep,
                    a.q,
                    a.cs,
                    a.latent,
                    k.ring.buf(),
                    k.stage.buf(),
                    k.pos,
                    a.sinks,
                    a.kq_scale,
                    l.q_stride,
                    l.q_at,
                    l.tokens,
                    l.heads,
                    ring_rows,
                    steps,
                    a.fault,
                    p.q,
                    p.d,
                    p.s,
                )?;
            }
        }
        Ok(())
    }

    /// Enqueue a chunk's attention over each token's list, one launch. Refused by name:
    /// [`ChunkRows`]' shapes, a cache of another width or no row, a list or counts short of the
    /// tokens. Asynchronous, allocation-free, capturable.
    pub fn enqueue_listed(
        &self,
        stream: &CudaStream,
        a: ChunkRows<'_>,
        k: ListedKeys<'_>,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "flash_chunk::enqueue_listed";
        let l = a.check(WHAT)?;
        check_store(WHAT, "the cache", k.kv, 1)?;
        if k.stride == 0 || k.list.len() < a.tokens * k.stride || k.counts.len() < a.tokens {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "lists of {} for {} tokens: list holds {}, counts {}",
                    k.stride,
                    a.tokens,
                    k.list.len(),
                    k.counts.len()
                ),
            ));
        }
        let cache_rows = launch_u32(WHAT, "cache rows", k.kv.rows())?;
        let stride = launch_u32(WHAT, "stride", k.stride)?;
        let cfg = LaunchConfig1D::new(l.grid, THREADS, SHARED_BYTES_U32);
        match a.y {
            ChunkOut::Rows(y) => {
                let prep = self.module.prepare_flash_chunk_listed(cfg)?;
                self.module.flash_chunk_listed(
                    stream,
                    &prep,
                    a.q,
                    a.cs,
                    a.latent,
                    k.kv.buf(),
                    k.list,
                    k.counts,
                    a.sinks,
                    a.kq_scale,
                    l.q_stride,
                    l.q_at,
                    l.tokens,
                    l.heads,
                    cache_rows,
                    stride,
                    a.fault,
                    y,
                )?;
            }
            ChunkOut::Blocks32(act) => {
                let steps = launch_u32(WHAT, "steps", act.steps())?;
                let p = act.planes_mut(WHAT, l.rows)?;
                let prep = self.module.prepare_flash_chunk_listed_q32(cfg)?;
                self.module.flash_chunk_listed_q32(
                    stream,
                    &prep,
                    a.q,
                    a.cs,
                    a.latent,
                    k.kv.buf(),
                    k.list,
                    k.counts,
                    a.sinks,
                    a.kq_scale,
                    l.q_stride,
                    l.q_at,
                    l.tokens,
                    l.heads,
                    cache_rows,
                    stride,
                    a.fault,
                    steps,
                    p.q,
                    p.d,
                    p.s,
                )?;
            }
        }
        Ok(())
    }
}
