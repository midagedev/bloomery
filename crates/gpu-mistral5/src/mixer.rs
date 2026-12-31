//! The two mixers of Mistral 5 on the card with their per-sequence state: the Gated DeltaProduct
//! (`M`) and the DSA sparse multi-query attention (`*`). [`Mixers`] holds every mixer block's
//! state, the pass's scratch and the pass's position words; [`MixerCall`] lends it the weights for
//! one pass and is the [`Mixer`] the block program calls. The host references are
//! `model::arch::mistral5::{gdp, attn}`.
//!
//! An `M` mixer is four launches over `m` rows: the joined in-projection (`q | k | v | z | beta |
//! decay`, six BF16 tensors joined at load in the card's row order, [`gdp_in`]), `gdp_conv_prep`,
//! `gdp_delta` (the gated group norm fused) and the output projection.
//!
//! A `*` mixer is eleven: the indexer query's LayerNorm, the joined `wq | wk | wv` (MXFP8 or MXFP6,
//! [`attn_qkv`]), the joined indexer `wk | weights_proj` (BF16, [`indexer_kw`]), the indexer's
//! `wq_b`, the index key append (LayerNorm, e4m3), the K/V append (q8_0 planes), the score, the
//! top-k, the listed flash (segments and merge) and `wo`. At one row the joined outputs are cut
//! by windows; past one row each part is copied out by one strided copy (the kernels read
//! contiguous rows).
//!
//! The position words every launch reads are the pass's ([`Mixers::words`], written by the host
//! before the pass): row `t`'s position, its live key count `n_vis = pos + 1`, its listed count
//! `min(n_vis, top_k)`, and `top_k`. A captured step reads them where they sit, so one capture
//! serves every position.
//!
//! A draft's verify takes positions back ([`Mixers::rollback`]): a pass that keeps row states
//! ([`Mixers::set_keep`], armed by [`Mixers::arm_rows`]) has each GDP block's delta store the
//! state after each of its first rows (`crate::gdp`'s row states), and a take-back to `k` of its
//! rows copies row `k - 1` into the block's lane. Nothing else holds a position: the conv ring
//! holds the input of position `p` in slot `p mod RING_ROWS` (a pass of up to `RING_ROWS - 3`
//! rows leaves the slots a kept position reads untouched), and the attention caches are read only
//! below the live count, which the next pass's words set.

#[path = "bulk_mixer.rs"]
pub(crate) mod bulk;

use std::mem::ManuallyDrop;
use std::ops::Range;

use crate::gdp::{GDP_V, GdpConvArgs, GdpDeltaArgs, GdpKernels, GdpShape};
use bloomery_gpu::checkpoint::saved::Spans;
use bloomery_gpu::flash_gqa::{
    CachePlanes, FlashGqaKernels, GqaListArgs, GqaSelArgs, HEAD_256, KvAppendQ8Args, PACK_16,
    PACK_16X2, listed_partials_ms_len, listed_partials_v_len_256,
};
use bloomery_gpu::indexer::TopkArgs;
use bloomery_gpu::indexer_fp8::{
    HEADS_M5, HEADS_M5X2, IndexerFp8Kernels, IndexerFp8Scratch, KEY_WORDS_M5, KeyAppendFp8Args,
    ScoreFp8Args,
};
use bloomery_gpu::rope_neox::q8_plane_lens;
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{
    Gpu, GpuError, Pitched, Window, WindowMut, dtod_2d, fill_u32_async, to_host, window,
};
use cuda_core::{CudaStream, DeviceBuffer};

use crate::block::{MixCx, Mixer};

/// What this file's errors name.
const WHAT: &str = "mistral5::Mixers";

/// The indexer's head width (`index_head_dim`).
pub const INDEX_DIM: usize = 128;
/// The attention's query heads the card runs, of [`HEAD_256`] on one key/value head: the Nano's and
/// the Flash's ([`FlashGqaKernels::enqueue_pass_256_p16_sel`]).
pub const ATTN_HEADS: [usize; 2] = [PACK_16, PACK_16X2];
/// The indexer's heads the card runs, of [`INDEX_DIM`].
pub const INDEX_HEADS: [usize; 2] = [HEADS_M5, HEADS_M5X2];
/// The GDP short convolution's taps the card's ring holds.
pub const CONV_TAPS: usize = 4;

/// The joined GDP in-projection of block `b`: `q | k | v | z | beta | decay` rows.
#[must_use]
pub fn gdp_in(b: usize) -> String {
    format!("derived.blk.{b}.gdp_in.weight")
}

/// The joined attention projection of block `b`: `wq | wk | wv` rows.
#[must_use]
pub fn attn_qkv(b: usize) -> String {
    format!("derived.blk.{b}.attn_qkv.weight")
}

/// The joined indexer projection of block `b`: the index key `wk` and `weights_proj` rows.
#[must_use]
pub fn indexer_kw(b: usize) -> String {
    format!("derived.blk.{b}.indexer_kw.weight")
}

/// The model's mixer widths, from its header.
#[derive(Clone, Copy, Debug)]
pub struct Dims {
    /// The hidden row (`n_embd`).
    pub dim: usize,
    /// The GDP heads, value width and Householder steps (the key width is the card's 128).
    pub gdp: GdpShape,
    /// The GDP gated norm's epsilon.
    pub gdp_eps: f32,
    /// The least a GDP head's log decay is, where the header names a floor.
    pub gdp_floor: Option<f32>,
    /// The attention's query heads, one of [`ATTN_HEADS`].
    pub attn_heads: usize,
    /// The indexer's heads, one of [`INDEX_HEADS`].
    pub index_heads: usize,
    /// The indexer's LayerNorm epsilon.
    pub index_eps: f32,
    /// The indexer's `top_k`.
    pub top_k: usize,
}

/// A `M` block's resolved inputs and its sequence state.
pub struct GdpLayer {
    pub(crate) w_in: String,
    pub(crate) w_out: String,
    pub(crate) conv_w: DeviceBuffer<f32>,
    pub(crate) dt_bias: DeviceBuffer<f32>,
    pub(crate) ssm_a: DeviceBuffer<f32>,
    pub(crate) gain: DeviceBuffer<f32>,
    ring: DeviceBuffer<f32>,
    /// The block's window of [`GdpStates::state`].
    state: ManuallyDrop<DeviceBuffer<f32>>,
    lane: DeviceBuffer<u32>,
    /// The row states a verify keeps (`[keep_max][heads][64][HEAD]`), the block's window of
    /// [`GdpStates::rows`]; one value until [`Mixers::arm_rows`].
    rows: ManuallyDrop<DeviceBuffer<f32>>,
}

/// One sequence's recurrent states of every GDP block, in block order in one allocation, and the
/// row states of its last verify in another, so a take-back is one copy ([`Mixers::rollback`]).
/// The blocks hold windows of them, which move with this owner ([`Mixers::swap_seq`]).
struct GdpStates {
    blocks: usize,
    /// `[blocks][heads][64][HEAD]`.
    state: DeviceBuffer<f32>,
    /// `[blocks][keep_max][heads][64][HEAD]`; one value a block until [`Mixers::arm_rows`].
    rows: DeviceBuffer<f32>,
}

impl GdpStates {
    /// The zeroed states of `blocks` blocks: `state` and `rows` f32s a block, each at least one.
    fn zeroed(gpu: &Gpu, blocks: usize, (state, rows): (usize, usize)) -> Result<Self, GpuError> {
        Ok(GdpStates {
            blocks,
            state: zeros(gpu, blocks * state.max(1))?,
            rows: zeros(gpu, blocks * rows.max(1))?,
        })
    }

    /// Block `i`'s windows of the two, in GDP block order. Refused by name past the blocks.
    #[allow(
        clippy::type_complexity,
        reason = "the two windows of a block, one tuple"
    )]
    fn of(
        &self,
        gpu: &Gpu,
        i: usize,
    ) -> Result<
        (
            ManuallyDrop<DeviceBuffer<f32>>,
            ManuallyDrop<DeviceBuffer<f32>>,
        ),
        GpuError,
    > {
        if i >= self.blocks {
            return Err(GpuError::shape(
                WHAT,
                format!("GDP block {i} of {} states", self.blocks),
            ));
        }
        let of = |buf: &DeviceBuffer<f32>| {
            let n = buf.len() / self.blocks;
            let at = buf.cu_deviceptr() + (i * n * size_of::<f32>()) as u64;
            // SAFETY: `at .. at + n` f32s lie inside `buf`, `i` being below the blocks it holds `n`
            // f32s for. The blocks' windows live in the struct that owns `buf` or move with it
            // (`Mixers`, `MixersSeq`), and it is replaced only where every window of it is
            // (`Mixers::arm_rows`), before a capture bakes an address in.
            unsafe { window(at, n, gpu.context()) }
        };
        Ok((of(&self.state), of(&self.rows)))
    }
}

/// A `*` block's resolved inputs and its cache.
pub struct AttnLayer {
    pub(crate) qkv: String,
    pub(crate) ikw: String,
    pub(crate) wq_b: String,
    pub(crate) wo: String,
    pub(crate) q_norm: [DeviceBuffer<f32>; 2],
    pub(crate) k_norm: [DeviceBuffer<f32>; 2],
    keys: DeviceBuffer<u32>,
    kq: DeviceBuffer<u32>,
    kd: DeviceBuffer<u16>,
    vq: DeviceBuffer<u32>,
    vd: DeviceBuffer<u16>,
}

/// A mixer block's inputs as the loader resolved them (host vectors; the card copies are made by
/// [`Mixers::new`]).
pub enum LayerIn {
    Gdp {
        w_in: String,
        w_out: String,
        /// `[channels][taps]`: the q, k, then v channels' taps.
        conv_w: Vec<f32>,
        dt_bias: Vec<f32>,
        /// The decay's rate, `-exp(A_log)` a head.
        ssm_a: Vec<f32>,
        gain: Vec<f32>,
    },
    Attn {
        qkv: String,
        ikw: String,
        wq_b: String,
        wo: String,
        /// The indexer query LayerNorm's gain and bias.
        q_norm: [Vec<f32>; 2],
        /// The index key LayerNorm's gain and bias.
        k_norm: [Vec<f32>; 2],
    },
}

#[allow(
    clippy::large_enum_variant,
    reason = "one a mixer block, built once at load and matched once a pass"
)]
enum Layer {
    Gdp(GdpLayer),
    Attn(Box<AttnLayer>),
}

/// The pass's scratch rows, for `cap` tokens.
struct Scratch {
    /// The joined projection's rows (GDP `row_width`, attention `q | k | v`).
    proj: DeviceBuffer<f32>,
    qkv: DeviceBuffer<f32>,
    beta: DeviceBuffer<f32>,
    decay: DeviceBuffer<f32>,
    o: DeviceBuffer<f32>,
    yg: DeviceBuffer<f32>,
    lnq: DeviceBuffer<f32>,
    ikw: DeviceBuffer<f32>,
    iq: DeviceBuffer<f32>,
    q: DeviceBuffer<f32>,
    k: DeviceBuffer<f32>,
    v: DeviceBuffer<f32>,
    ik: DeviceBuffer<f32>,
    iw: DeviceBuffer<f32>,
    list: DeviceBuffer<u32>,
    ix: IndexerFp8Scratch,
    part_v: DeviceBuffer<f32>,
    part_ms: DeviceBuffer<f32>,
    att: DeviceBuffer<f32>,
}

struct Kernels {
    gdp: GdpKernels,
    ix: IndexerFp8Kernels,
    fl: FlashGqaKernels,
}

/// One sequence's parked mixer stores (GDP ring/state/lane/rows and DSA keys/Q8 KV planes).
pub struct MixersSeq {
    layers: Vec<Option<LayerSeq>>,
    /// The owner of the `state` and `rows` windows in `layers`.
    states: GdpStates,
}

enum LayerSeq {
    Gdp {
        ring: DeviceBuffer<f32>,
        state: ManuallyDrop<DeviceBuffer<f32>>,
        lane: DeviceBuffer<u32>,
        rows: ManuallyDrop<DeviceBuffer<f32>>,
    },
    Attn {
        keys: DeviceBuffer<u32>,
        kq: DeviceBuffer<u32>,
        kd: DeviceBuffer<u16>,
        vq: DeviceBuffer<u32>,
        vd: DeviceBuffer<u16>,
    },
}

impl Mixers {
    /// Device bytes held by one sequence's per-layer mixer stores.
    #[must_use]
    pub fn store_bytes(&self) -> usize {
        self.layers
            .iter()
            .flatten()
            .map(|l| match l {
                Layer::Gdp(g) => {
                    g.ring.num_bytes()
                        + g.state.num_bytes()
                        + g.lane.num_bytes()
                        + g.rows.num_bytes()
                }
                Layer::Attn(a) => {
                    a.keys.num_bytes()
                        + a.kq.num_bytes()
                        + a.kd.num_bytes()
                        + a.vq.num_bytes()
                        + a.vd.num_bytes()
                }
            })
            .sum()
    }

    /// Allocate a fresh zeroed sequence's mixer stores matching the live layout.
    pub fn new_seq(&self, gpu: &Gpu) -> Result<MixersSeq, GpuError> {
        let stream = gpu.stream();
        let n = self.dims.gdp.state_len();
        let states = GdpStates::zeroed(gpu, self.states.blocks, (n, self.keep_max * n))?;
        let mut at = 0;
        let mut layers = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            layers.push(match l {
                None => None,
                Some(Layer::Gdp(g)) => {
                    let (state, rows) = states.of(gpu, at)?;
                    at += 1;
                    Some(LayerSeq::Gdp {
                        ring: DeviceBuffer::zeroed(stream, g.ring.len())?,
                        state,
                        lane: DeviceBuffer::zeroed(stream, g.lane.len())?,
                        rows,
                    })
                }
                Some(Layer::Attn(a)) => Some(LayerSeq::Attn {
                    keys: DeviceBuffer::zeroed(stream, a.keys.len())?,
                    kq: DeviceBuffer::zeroed(stream, a.kq.len())?,
                    kd: DeviceBuffer::zeroed(stream, a.kd.len())?,
                    vq: DeviceBuffer::zeroed(stream, a.vq.len())?,
                    vd: DeviceBuffer::zeroed(stream, a.vd.len())?,
                }),
            });
        }
        Ok(MixersSeq { layers, states })
    }

    /// The value rows `0 .. n` of block `b`'s cache on the host (a gate's read), `[n][256]` as the attention reads them.
    /// Refused by name: a block with no cache, more rows than it holds.
    pub(crate) fn value_rows(&self, gpu: &Gpu, b: usize, n: usize) -> Result<Vec<f32>, GpuError> {
        let Some(Some(Layer::Attn(a))) = self.layers.get(b) else {
            return Err(GpuError::shape(WHAT, format!("block {b} has no cache")));
        };
        let codes = to_host(gpu.stream(), &a.vq)?;
        let scales = to_host(gpu.stream(), &a.vd)?;
        if n * HEAD_256 > scales.len() * 32 {
            return Err(GpuError::shape(
                WHAT,
                format!("{n} rows of a cache of {}", scales.len() * 32 / HEAD_256),
            ));
        }
        let codes = codes.iter().flat_map(|w| w.to_le_bytes());
        Ok(codes
            .take(n * HEAD_256)
            .enumerate()
            .map(|(i, c)| f32::from(c.cast_signed()) * gguf::quant::half_to_f32(scales[i / 32]))
            .collect())
    }

    /// Exchange the live sequence's mixer stores with a parked sequence's: all of them, or none
    /// and a refusal by name (another layer count, or a layer of another kind).
    pub fn swap_seq(&mut self, seq: &mut MixersSeq) -> Result<(), GpuError> {
        if self.layers.len() != seq.layers.len() {
            return Err(GpuError::shape(
                WHAT,
                "parked Mistral 5 sequence has another layer count",
            ));
        }
        let same = |(live, parked): (&Option<Layer>, &Option<LayerSeq>)| {
            matches!(
                (live, parked),
                (None, None)
                    | (Some(Layer::Gdp(_)), Some(LayerSeq::Gdp { .. }))
                    | (Some(Layer::Attn(_)), Some(LayerSeq::Attn { .. }))
            )
        };
        if !self.layers.iter().zip(&seq.layers).all(same) {
            return Err(GpuError::shape(
                WHAT,
                "parked Mistral 5 sequence layer kind mismatch",
            ));
        }
        std::mem::swap(&mut self.states, &mut seq.states);
        for (live, parked) in self.layers.iter_mut().zip(&mut seq.layers) {
            match (live, parked) {
                (
                    Some(Layer::Gdp(g)),
                    Some(LayerSeq::Gdp {
                        ring,
                        state,
                        lane,
                        rows,
                    }),
                ) => {
                    std::mem::swap(&mut g.ring, ring);
                    std::mem::swap(&mut g.state, state);
                    std::mem::swap(&mut g.lane, lane);
                    std::mem::swap(&mut g.rows, rows);
                }
                (
                    Some(Layer::Attn(a)),
                    Some(LayerSeq::Attn {
                        keys,
                        kq,
                        kd,
                        vq,
                        vd,
                    }),
                ) => {
                    std::mem::swap(&mut a.keys, keys);
                    std::mem::swap(&mut a.kq, kq);
                    std::mem::swap(&mut a.kd, kd);
                    std::mem::swap(&mut a.vq, vq);
                    std::mem::swap(&mut a.vd, vd);
                }
                // No layer on both sides: the kinds are the same.
                _ => {}
            }
        }
        Ok(())
    }
}

/// Every mixer block's state, the pass's scratch and its position words.
pub struct Mixers {
    dims: Dims,
    cap: usize,
    ctx: usize,
    /// The listed flash's list width: `top_k` rounded up to 64.
    width: usize,
    layers: Vec<Option<Layer>>,
    /// The owner of the GDP blocks' `state` and `rows` windows.
    states: GdpStates,
    k: Kernels,
    s: Scratch,
    /// `[pos: cap | n_vis: cap | n_sel: cap | top_k | ids: cap | pos0]`, written by the host before
    /// a pass ([`Mixers::words_of`]).
    words: DeviceBuffer<u32>,
    /// The row states a GDP block's buffer holds ([`Mixers::arm_rows`]); 0 until armed.
    keep_max: usize,
    /// The row states the next passes keep ([`Mixers::set_keep`]); 0 for steps and prompts.
    keep: usize,
}

/// Where the position words sit in [`Mixers::words`], for a pass of `cap` rows.
#[derive(Clone, Copy, Debug)]
pub struct WordsAt {
    pub cap: usize,
}

impl WordsAt {
    pub const fn pos(self) -> usize {
        0
    }
    pub const fn n_vis(self) -> usize {
        self.cap
    }
    pub const fn n_sel(self) -> usize {
        2 * self.cap
    }
    pub const fn top_k(self) -> usize {
        3 * self.cap
    }
    pub const fn ids(self) -> usize {
        3 * self.cap + 1
    }
    pub const fn pos0(self) -> usize {
        4 * self.cap + 1
    }
    /// Words the buffer holds.
    pub const fn total(self) -> usize {
        4 * self.cap + 2
    }
}

/// A host vector on the card, refused by name unless it holds `n` finite values.
fn upload(gpu: &Gpu, what: &str, v: &[f32], n: usize) -> Result<DeviceBuffer<f32>, GpuError> {
    if v.len() != n || v.iter().any(|x| !x.is_finite()) {
        return Err(GpuError::shape(
            WHAT,
            format!("{what}: {} values, want {n} finite ones", v.len()),
        ));
    }
    Ok(DeviceBuffer::from_host(gpu.stream(), v)?)
}

/// `n` zero f32 on the card.
fn zeros(gpu: &Gpu, n: usize) -> Result<DeviceBuffer<f32>, GpuError> {
    Ok(DeviceBuffer::zeroed(gpu.stream(), n.max(1))?)
}

/// Zero every value of an f32 buffer on `gpu`'s stream (one memset).
fn clear_f32(gpu: &Gpu, buf: &mut DeviceBuffer<f32>) -> Result<(), GpuError> {
    let n = buf.len();
    let mut words = WindowMut::<u32>::of_mut(buf, 0, n)?;
    fill_u32_async(gpu.stream(), &mut words, (0, n), 0)
}

impl Mixers {
    /// The mixers of `layers` (one entry a block, `None` for none), their state for `ctx`
    /// positions and the scratch of passes of up to `cap` rows. Load-time only.
    pub fn new(
        gpu: &Gpu,
        dims: Dims,
        layers: Vec<Option<LayerIn>>,
        (cap, ctx): (usize, usize),
    ) -> Result<Mixers, GpuError> {
        let g = dims.gdp;
        g.check(WHAT)?;
        if cap == 0 || ctx == 0 || dims.top_k == 0 {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "passes of {cap} rows, {ctx} positions, top_k {}: all above 0",
                    dims.top_k
                ),
            ));
        }
        let (d, ah, ih) = (dims.dim, dims.attn_heads, dims.index_heads);
        if !ATTN_HEADS.contains(&ah) || !INDEX_HEADS.contains(&ih) {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{ah} query heads and {ih} index heads; the card runs {ATTN_HEADS:?} and \
                     {INDEX_HEADS:?}"
                ),
            ));
        }
        let stream = gpu.stream();
        let (q_len, d_len) = q8_plane_lens(HEAD_256, 1, ctx);
        let mut out = Vec::with_capacity(layers.len());
        let gdps = layers
            .iter()
            .flatten()
            .filter(|l| matches!(l, LayerIn::Gdp { .. }))
            .count();
        let states = GdpStates::zeroed(gpu, gdps, (g.state_len(), 0))?;
        let (mut at_gdp, mut any_attn) = (0, false);
        for l in layers {
            out.push(match l {
                None => None,
                Some(LayerIn::Gdp {
                    w_in,
                    w_out,
                    conv_w,
                    dt_bias,
                    ssm_a,
                    gain,
                }) => {
                    let (state, rows) = states.of(gpu, at_gdp)?;
                    at_gdp += 1;
                    Some(Layer::Gdp(GdpLayer {
                        w_in,
                        w_out,
                        conv_w: upload(gpu, "gdp conv taps", &conv_w, g.channels() * CONV_TAPS)?,
                        dt_bias: upload(gpu, "gdp dt_bias", &dt_bias, g.heads)?,
                        ssm_a: upload(gpu, "gdp ssm_a", &ssm_a, g.heads)?,
                        gain: upload(gpu, "gdp out norm", &gain, g.out_width())?,
                        ring: zeros(gpu, g.ring_len())?,
                        state,
                        lane: DeviceBuffer::zeroed(stream, 1)?,
                        rows,
                    }))
                }
                Some(LayerIn::Attn {
                    qkv,
                    ikw,
                    wq_b,
                    wo,
                    q_norm: [qw, qb],
                    k_norm: [kw, kb],
                }) => {
                    any_attn = true;
                    Some(Layer::Attn(Box::new(AttnLayer {
                        qkv,
                        ikw,
                        wq_b,
                        wo,
                        q_norm: [
                            upload(gpu, "indexer q_norm", &qw, d)?,
                            upload(gpu, "indexer q_norm bias", &qb, d)?,
                        ],
                        k_norm: [
                            upload(gpu, "indexer k_norm", &kw, INDEX_DIM)?,
                            upload(gpu, "indexer k_norm bias", &kb, INDEX_DIM)?,
                        ],
                        keys: DeviceBuffer::zeroed(stream, ctx * KEY_WORDS_M5)?,
                        kq: DeviceBuffer::zeroed(stream, q_len)?,
                        kd: DeviceBuffer::zeroed(stream, d_len)?,
                        vq: DeviceBuffer::zeroed(stream, q_len)?,
                        vd: DeviceBuffer::zeroed(stream, d_len)?,
                    })))
                }
            });
        }
        let width = dims.top_k.next_multiple_of(64);
        let qkv_w = (ah + 2) * HEAD_256;
        let rows = |n: usize| zeros(gpu, cap * n);
        // A model with no attention block keeps one-row stand-ins for the attention scratch.
        let (acap, actx) = if any_attn { (cap, ctx) } else { (1, 1) };
        let gcap = if gdps > 0 { cap } else { 1 };
        let s = Scratch {
            proj: rows(g.row_width().max(qkv_w))?,
            qkv: zeros(gpu, gcap * g.channels())?,
            beta: zeros(gpu, gcap * g.betas())?,
            decay: zeros(gpu, gcap * g.heads)?,
            o: zeros(gpu, gcap * g.out_width())?,
            yg: zeros(gpu, gcap * g.out_width())?,
            lnq: zeros(gpu, acap * d)?,
            ikw: zeros(gpu, acap * (INDEX_DIM + ih))?,
            iq: zeros(gpu, acap * ih * INDEX_DIM)?,
            q: zeros(gpu, acap * ah * HEAD_256)?,
            k: zeros(gpu, acap * HEAD_256)?,
            v: zeros(gpu, acap * HEAD_256)?,
            ik: zeros(gpu, acap * INDEX_DIM)?,
            iw: zeros(gpu, acap * ih)?,
            list: DeviceBuffer::zeroed(stream, acap * width)?,
            ix: IndexerFp8Scratch::new(stream, ih, acap, actx)?,
            part_v: zeros(gpu, listed_partials_v_len_256(acap, ah, width))?,
            part_ms: zeros(gpu, listed_partials_ms_len(acap, ah, width))?,
            att: zeros(gpu, acap * ah * HEAD_256)?,
        };
        let at = WordsAt { cap };
        let mut words = vec![0u32; at.total()];
        words[at.top_k()] = u32::try_from(dims.top_k)
            .map_err(|_| GpuError::shape(WHAT, format!("top_k {} past u32", dims.top_k)))?;
        let ctx_dev = gpu.context();
        Ok(Mixers {
            dims,
            cap,
            ctx,
            width,
            layers: out,
            states,
            k: Kernels {
                gdp: GdpKernels::load(ctx_dev)?,
                ix: IndexerFp8Kernels::load(ctx_dev, ih, INDEX_DIM)?,
                fl: FlashGqaKernels::load(ctx_dev)?,
            },
            s,
            words: DeviceBuffer::from_host(stream, &words)?,
            keep_max: 0,
            keep: 0,
        })
    }

    /// Give each GDP block room for `keep_max` row states (a verify of up to `keep_max + 1` rows):
    /// `keep_max · heads · 64 · HEAD` f32s a block. Refused by name past `cap - 1` or past
    /// `RING_ROWS - 3` (the conv ring's slots a kept position reads, module doc). Load-time only,
    /// before the step's capture: the captured delta names the buffer it held.
    pub fn arm_rows(&mut self, gpu: &Gpu, keep_max: usize) -> Result<(), GpuError> {
        let ring_room = bloomery_gpu::linear::RING_ROWS - (CONV_TAPS - 1);
        if keep_max == 0 || keep_max >= self.cap || keep_max >= ring_room {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{keep_max} row states: 1 ..= {} (passes of {} rows, a ring of {} slots)",
                    (self.cap - 1).min(ring_room - 1),
                    self.cap,
                    bloomery_gpu::linear::RING_ROWS
                ),
            ));
        }
        let n = keep_max * self.dims.gdp.state_len();
        self.states.rows = zeros(gpu, self.states.blocks * n)?;
        let gdp = self.layers.iter_mut().flatten().filter_map(|l| match l {
            Layer::Gdp(g) => Some(g),
            Layer::Attn(_) => None,
        });
        for (i, g) in gdp.enumerate() {
            g.rows = self.states.of(gpu, i)?.1;
        }
        self.keep_max = keep_max;
        Ok(())
    }

    /// The row states the next passes keep: `keep` below their rows, at most the armed count
    /// ([`Mixers::arm_rows`]); 0 keeps none. Refused by name past the armed count.
    pub fn set_keep(&mut self, keep: usize) -> Result<(), GpuError> {
        if keep > self.keep_max {
            return Err(GpuError::shape(
                WHAT,
                format!("{keep} row states kept; the blocks hold {}", self.keep_max),
            ));
        }
        self.keep = keep;
        Ok(())
    }

    /// The row states the next passes keep.
    #[must_use]
    pub fn keep(&self) -> usize {
        self.keep
    }

    /// Take each GDP block's recurrent state back to the state after row `row` of the last pass,
    /// which the caller ran keeping at least `row + 1` row states (a verify): one copy, of every
    /// block's row `row` into its lane. Refused by name past the armed rows. Asynchronous.
    pub fn rollback(&mut self, gpu: &Gpu, row: usize) -> Result<(), GpuError> {
        if row >= self.keep_max {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "a take-back to row {row}; the blocks hold {} row states",
                    self.keep_max
                ),
            ));
        }
        if self.states.blocks == 0 {
            return Ok(());
        }
        let n = self.dims.gdp.state_len() * size_of::<f32>();
        dtod_2d(
            gpu.stream(),
            (&self.states.rows, row * n),
            (&mut self.states.state, 0),
            Pitched {
                width: n,
                rows: self.states.blocks,
                dev_pitch: self.keep_max * n,
                host_pitch: n,
            },
        )
    }

    /// Rows a pass takes.
    #[must_use]
    pub fn cap(&self) -> usize {
        self.cap
    }

    /// Positions the state holds.
    #[must_use]
    pub fn ctx(&self) -> usize {
        self.ctx
    }

    /// Fill `out` ([`WordsAt::total`] words) with the words of a pass of `ids` from position
    /// `pos` ([`WordsAt`]); refused by name past the rows or the positions.
    pub fn fill_words(&self, ids: &[u32], pos: u32, out: &mut [u32]) -> Result<(), GpuError> {
        self.fill_words_at(WordsAt { cap: self.cap }, ids, pos, out)
    }

    /// [`Mixers::fill_words`] at another buffer's layout (the bulk prompt's, [`bulk`]).
    pub(crate) fn fill_words_at(
        &self,
        at: WordsAt,
        ids: &[u32],
        pos: u32,
        out: &mut [u32],
    ) -> Result<(), GpuError> {
        let m = ids.len();
        let end = (pos as usize).checked_add(m);
        if m == 0 || m > at.cap || end.is_none_or(|e| e > self.ctx) || out.len() != at.total() {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "a pass of {m} rows from position {pos} into {} words: rows 1..={}, positions \
                     below {}, {} words",
                    out.len(),
                    at.cap,
                    self.ctx,
                    at.total()
                ),
            ));
        }
        let top_k =
            u32::try_from(self.dims.top_k).map_err(|_| GpuError::shape(WHAT, "top_k past u32"))?;
        out.fill(0);
        for (t, &id) in ids.iter().enumerate() {
            // `pos + t < ctx`, which the open bounds by u32 positions.
            let p = pos + t as u32;
            out[at.pos() + t] = p;
            out[at.n_vis() + t] = p + 1;
            out[at.n_sel() + t] = (p + 1).min(top_k);
            out[at.ids() + t] = id;
        }
        out[at.top_k()] = top_k;
        out[at.pos0()] = pos;
        Ok(())
    }

    /// The position words on the card, for the host's upload and the embedding lookup.
    pub fn words_mut(&mut self) -> &mut DeviceBuffer<u32> {
        &mut self.words
    }

    /// The position words on the card.
    #[must_use]
    pub fn words(&self) -> &DeviceBuffer<u32> {
        &self.words
    }

    /// What a checkpoint copies of the sequence: each GDP block's conv ring and recurrent state,
    /// in block order, ring before state. The lane word stays 0 (one lane), the row states belong
    /// to the last verify alone, and the attention caches are rows by position that a cut leaves
    /// below the live count.
    pub fn copied(&mut self) -> Vec<&mut DeviceBuffer<f32>> {
        let mut out = Vec::new();
        for l in self.layers.iter_mut().flatten() {
            if let Layer::Gdp(g) = l {
                out.push(&mut g.ring);
                out.push(&mut g.state);
            }
        }
        out
    }

    /// What a sequence state copies ([`crate::seq`]), lent for one call: every attention block's
    /// rows of the positions below `n` as [`Spans::by_position`] runs (the indexer's key words,
    /// then the K and V planes' codes and scales, in block order), and the stores
    /// [`Mixers::copied`] lists, in its order. One walk of the layers, so the borrows are one.
    /// Refused by name past the stores' positions.
    pub fn lend(
        &mut self,
        n: usize,
    ) -> Result<(Vec<Spans<'_>>, Vec<&mut DeviceBuffer<f32>>), GpuError> {
        if n > self.ctx {
            return Err(GpuError::shape(
                WHAT,
                format!("{n} positions lent; the stores hold {}", self.ctx),
            ));
        }
        let mut spans = Vec::new();
        let mut recurrent = Vec::new();
        for l in self.layers.iter_mut().flatten() {
            match l {
                Layer::Gdp(g) => {
                    recurrent.push(&mut g.ring);
                    recurrent.push(&mut g.state);
                }
                Layer::Attn(a) => {
                    let AttnLayer {
                        keys,
                        kq,
                        kd,
                        vq,
                        vd,
                        ..
                    } = &mut **a;
                    spans.push(Spans::by_position(keys, 1, 0, n, KEY_WORDS_M5)?);
                    spans.push(Spans::by_position(kq, 1, 0, n, HEAD_256 / 4)?);
                    spans.push(Spans::by_position(kd, 1, 0, n, HEAD_256 / 32)?);
                    spans.push(Spans::by_position(vq, 1, 0, n, HEAD_256 / 4)?);
                    spans.push(Spans::by_position(vd, 1, 0, n, HEAD_256 / 32)?);
                }
            }
        }
        Ok((spans, recurrent))
    }

    /// Every attention block's rows of the positions `at` zeroed (key words, K and V codes): rows no
    /// pass of this sequence wrote, which would else be another sequence's. Asynchronous.
    pub(crate) fn clear_rows(
        &mut self,
        stream: &CudaStream,
        at: Range<usize>,
    ) -> Result<(), GpuError> {
        if at.is_empty() {
            return Ok(());
        }
        if at.end > self.ctx {
            return Err(GpuError::shape(
                WHAT,
                format!("rows {at:?} of stores of {} positions", self.ctx),
            ));
        }
        for l in self.layers.iter_mut().flatten() {
            if let Layer::Attn(a) = l {
                let AttnLayer { keys, kq, vq, .. } = &mut **a;
                for (buf, len) in [(keys, KEY_WORDS_M5), (kq, HEAD_256 / 4), (vq, HEAD_256 / 4)] {
                    fill_u32_async(stream, buf, (at.start * len, at.len() * len), 0)?;
                }
            }
        }
        Ok(())
    }

    /// Every sequence state back to a fresh sequence's: each GDP block's conv ring, recurrent
    /// state and lane word zeroed (position 0 continues a zero ring). The attention caches need
    /// nothing: a pass reads only the rows below its live count, which it wrote. Asynchronous.
    pub fn reset(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
        for l in self.layers.iter_mut().flatten() {
            if let Layer::Gdp(g) = l {
                clear_f32(gpu, &mut g.ring)?;
                clear_f32(gpu, &mut g.state)?;
                fill_u32_async(gpu.stream(), &mut g.lane, (0, 1), 0)?;
            }
        }
        Ok(())
    }

    /// Device bytes of the state, the scratch and the words.
    #[must_use]
    pub fn bytes(&self) -> usize {
        let mut n = self.words.num_bytes();
        for l in self.layers.iter().flatten() {
            n += match l {
                Layer::Gdp(g) => [
                    &g.conv_w, &g.dt_bias, &g.ssm_a, &g.gain, &g.ring, &g.state, &g.rows,
                ]
                .iter()
                .map(|b| b.num_bytes())
                .sum::<usize>(),
                Layer::Attn(a) => {
                    a.keys.num_bytes()
                        + a.kq.num_bytes()
                        + a.kd.num_bytes()
                        + a.vq.num_bytes()
                        + a.vd.num_bytes()
                }
            };
        }
        n + self.scratch_bytes()
    }

    /// The device bytes of the indexer's scores alone (`[rows][positions]` f32), a part of
    /// [`Mixers::scratch_bytes`]: the plan counts them by the position (its position scratch,
    /// `model::arch::mistral5::place::PASS_SCORE_ROW` a row), not in the pass's reserve.
    #[must_use]
    pub fn score_bytes(&self) -> usize {
        self.s.ix.scores.num_bytes()
    }

    /// The device bytes of the passes' scratch alone (rows of up to [`Mixers::cap`], the
    /// indexer's scores over the context's positions a row): what a pass's rows make beside the
    /// state.
    #[must_use]
    pub fn scratch_bytes(&self) -> usize {
        let s = &self.s;
        [
            &s.proj, &s.qkv, &s.beta, &s.decay, &s.o, &s.yg, &s.lnq, &s.ikw, &s.iq, &s.q, &s.k,
            &s.v, &s.ik, &s.iw, &s.part_v, &s.part_ms, &s.att,
        ]
        .iter()
        .map(|b| b.num_bytes())
        .sum::<usize>()
            + s.list.num_bytes()
            + s.ix.device_bytes()
    }

    /// The GDP mixer of `l` over `m` rows of `x` into `y` (module doc): four launches.
    fn gdp(
        &mut self,
        (cx, w): (&MixCx<'_>, &Weights),
        b: usize,
        x: &DeviceBuffer<f32>,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let (gpu, stream, m) = (cx.gpu, cx.stream, cx.m);
        let shape = self.dims.gdp;
        let fault = gpu.layer_sink(b)?;
        let Some(Some(Layer::Gdp(l))) = self.layers.get_mut(b) else {
            return Err(GpuError::shape(WHAT, format!("block {b} has no GDP mixer")));
        };
        let s = &mut self.s;
        cx.lin
            .enqueue_on((gpu, stream), (w, &l.w_in), fault, x, m, &mut s.proj)?;
        let at = WordsAt { cap: self.cap };
        let pos = Window::<u32>::of(&self.words, at.pos() * 4, m)?;
        self.k.gdp.enqueue_conv_prep(
            stream,
            GdpConvArgs {
                shape,
                m,
                x: &s.proj,
                pitch: shape.row_width(),
                conv_w: &l.conv_w,
                dt_bias: &l.dt_bias,
                ssm_a: &l.ssm_a,
                floor: self.dims.gdp_floor,
                pos: &pos,
                fault,
                qkv: &mut s.qkv,
                beta: &mut s.beta,
                decay: &mut s.decay,
                ring: &mut l.ring,
            },
        )?;
        self.k.gdp.enqueue_delta(
            stream,
            GdpDeltaArgs {
                shape,
                m,
                qkv: &s.qkv,
                beta: &s.beta,
                decay: &s.decay,
                x: &s.proj,
                pitch: shape.row_width(),
                gain: &l.gain,
                eps: self.dims.gdp_eps,
                lane: &l.lane,
                lane_at: 0,
                lanes: 1,
                fault,
                o: &mut s.o,
                y: &mut s.yg,
                state: &mut l.state,
                keep: self.keep.min(m - 1),
                rows: &mut l.rows,
            },
        )?;
        cx.lin
            .enqueue_on((gpu, stream), (w, &l.w_out), fault, &s.yg, m, y)
    }

    /// The attention mixer of block `b` over `m` rows of `x` into `y` (module doc): eleven
    /// launches, and past one row five strided copies.
    fn attn(
        &mut self,
        (cx, w): (&MixCx<'_>, &Weights),
        b: usize,
        x: &DeviceBuffer<f32>,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let (gpu, stream, m) = (cx.gpu, cx.stream, cx.m);
        let (d, ah, ih) = (self.dims.dim, self.dims.attn_heads, self.dims.index_heads);
        let fault = gpu.layer_sink(b)?;
        let Some(Some(Layer::Attn(l))) = self.layers.get_mut(b) else {
            return Err(GpuError::shape(
                WHAT,
                format!("block {b} has no attention mixer"),
            ));
        };
        let s = &mut self.s;
        gpu.elem().enqueue_ln_rows(
            stream,
            x,
            &l.q_norm[0],
            &l.q_norm[1],
            self.dims.index_eps,
            d,
            m,
            fault,
            &mut s.lnq,
        )?;
        cx.lin
            .enqueue_on((gpu, stream), (w, &l.qkv), fault, x, m, &mut s.proj)?;
        cx.lin
            .enqueue_on((gpu, stream), (w, &l.ikw), fault, x, m, &mut s.ikw)?;
        cx.lin
            .enqueue_on((gpu, stream), (w, &l.wq_b), fault, &s.lnq, m, &mut s.iq)?;
        let qw = ah * HEAD_256;
        let qkv_w = qw + 2 * HEAD_256;
        let ikw_w = INDEX_DIM + ih;
        // The joined rows' parts: windows at one row, strided copies past it.
        let cut = |src: &DeviceBuffer<f32>,
                   (src_w, off, n): (usize, usize, usize),
                   dst: &mut DeviceBuffer<f32>|
         -> Result<(), GpuError> {
            dtod_2d(
                stream,
                (src, off * 4),
                (dst, 0),
                Pitched {
                    width: n * 4,
                    rows: m,
                    dev_pitch: src_w * 4,
                    host_pitch: n * 4,
                },
            )
        };
        let one = m == 1;
        if !one {
            cut(&s.proj, (qkv_w, 0, qw), &mut s.q)?;
            cut(&s.proj, (qkv_w, qw, HEAD_256), &mut s.k)?;
            cut(&s.proj, (qkv_w, qw + HEAD_256, HEAD_256), &mut s.v)?;
            cut(&s.ikw, (ikw_w, 0, INDEX_DIM), &mut s.ik)?;
            cut(&s.ikw, (ikw_w, INDEX_DIM, ih), &mut s.iw)?;
        }
        fn win(buf: &DeviceBuffer<f32>, off: usize, n: usize) -> Result<Window<'_, f32>, GpuError> {
            Window::<f32>::of(buf, off * 4, n)
        }
        let q_one = win(&s.proj, 0, if one { qw } else { 1 })?;
        let k_one = win(&s.proj, qw, if one { HEAD_256 } else { 1 })?;
        let v_one = win(&s.proj, qw + HEAD_256, if one { HEAD_256 } else { 1 })?;
        let ik_one = win(&s.ikw, 0, if one { INDEX_DIM } else { 1 })?;
        let iw_one = win(&s.ikw, INDEX_DIM, if one { ih } else { 1 })?;
        let [q, k, v, ik, iw]: [&DeviceBuffer<f32>; 5] = if one {
            [&*q_one, &*k_one, &*v_one, &*ik_one, &*iw_one]
        } else {
            [&s.q, &s.k, &s.v, &s.ik, &s.iw]
        };
        let at = WordsAt { cap: self.cap };
        let pos = Window::<u32>::of(&self.words, at.pos() * 4, m)?;
        let n_sel = Window::<u32>::of(&self.words, at.n_sel() * 4, m)?;
        self.k.ix.enqueue_key_append(
            stream,
            KeyAppendFp8Args {
                x: ik,
                gain: &l.k_norm[0],
                bias: &l.k_norm[1],
                pos: &pos,
                eps: self.dims.index_eps,
                amax_floor: 0.0,
                ctx: self.ctx,
                m,
                fault,
                rows: &mut l.keys,
            },
        )?;
        self.k.fl.enqueue_kv_append_256_q8(
            stream,
            KvAppendQ8Args {
                k,
                v,
                pos: &pos,
                ctx: self.ctx,
                m,
                fault,
                kq: &mut l.kq,
                kd: &mut l.kd,
                vq: &mut l.vq,
                vd: &mut l.vd,
            },
        )?;
        self.k.ix.enqueue_score(
            stream,
            ScoreFp8Args {
                q: &s.iq,
                w: iw,
                ints: &self.words,
                n_vis_at: at.n_vis(),
                top_k_at: at.top_k(),
                keys: &l.keys,
                rows: self.ctx,
                tokens: m,
                q_amax_floor: 0.0,
                stride: self.width,
                fault,
                scratch: &mut s.ix,
            },
        )?;
        self.k.ix.enqueue_topk(
            stream,
            TopkArgs {
                ints: &self.words,
                n_vis_at: at.n_vis(),
                top_k_at: at.top_k(),
                scores: &s.ix.scores,
                tokens: m,
                rows: self.ctx,
                stride: self.width,
                hist: &mut s.ix.hist,
                list: &mut s.list,
            },
        )?;
        self.k.fl.enqueue_pass_256_p16_sel(
            stream,
            GqaSelArgs {
                attn: GqaListArgs {
                    q,
                    kv: CachePlanes::Q8 {
                        kq: &l.kq,
                        kd: &l.kd,
                        vq: &l.vq,
                        vd: &l.vd,
                    },
                    list: &s.list,
                    n_sel: &n_sel,
                    width: self.width,
                    scale: 1.0 / (HEAD_256 as f32).sqrt(),
                    n_kv: 1,
                    ctx: self.ctx,
                    m,
                    fault,
                    y: &mut s.att,
                },
                part_v: &mut s.part_v,
                part_ms: &mut s.part_ms,
                gate: None,
            },
            ah,
        )?;
        cx.lin
            .enqueue_on((gpu, stream), (w, &l.wo), fault, &s.att, m, y)
    }
}

/// The mixers lent the pass's weights: the [`Mixer`] the block program calls.
pub struct MixerCall<'a> {
    pub mixers: &'a mut Mixers,
    pub w: &'a Weights,
}

impl Mixer for MixerCall<'_> {
    fn enqueue(
        &mut self,
        cx: &MixCx<'_>,
        x: &DeviceBuffer<f32>,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let b = cx.block;
        if cx.m > self.mixers.cap {
            return Err(GpuError::shape(
                WHAT,
                format!("a pass of {} rows on scratch of {}", cx.m, self.mixers.cap),
            ));
        }
        match self.mixers.layers.get(b) {
            Some(Some(Layer::Gdp(_))) => self.mixers.gdp((cx, self.w), b, x, y),
            Some(Some(Layer::Attn(_))) => self.mixers.attn((cx, self.w), b, x, y),
            _ => Err(GpuError::shape(WHAT, format!("block {b} has no mixer"))),
        }
    }
}

/// The card's GDP shape of a header's widths: the card runs a 128-value key and
/// [`GDP_V`]-value values; another width is refused by name.
pub fn gdp_shape(
    heads: usize,
    (qk_dim, v_dim): (usize, usize),
    steps: usize,
) -> Result<GdpShape, GpuError> {
    if qk_dim != 128 || v_dim != GDP_V {
        return Err(GpuError::shape(
            WHAT,
            format!(
                "a GDP head of {qk_dim} key and {v_dim} value values; the card runs 128 and {GDP_V}"
            ),
        ));
    }
    let shape = GdpShape {
        heads,
        v_dim,
        steps,
    };
    shape.check(WHAT)?;
    Ok(shape)
}
