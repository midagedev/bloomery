//! Host bindings for token-pool selector (`qwen4exp`, `kernels/qsa.metal`).
//!
//! Four launches matching `runtime::qsa` / `gpu::qsa`:
//! - [`Kernels::qsa_pool`] — pool 4 raw indexer keys -> mean -> RMSNorm -> NEOX RoPE -> f16;
//! - [`Kernels::qsa_key_append`] — commit last `min(m, QSA_RING_ROWS)` raw keys to ring;
//! - [`Kernels::qsa_score`] — norm+rope 4 query heads, score `sum_h relu(q_h . k_p)`;
//! - [`Kernels::qsa_topk`] — exact 3-pass radix top-k pools (lower-pool tie) + tail -> token list.

use bloomery_device::{DeviceError, Window, WindowMut};

use crate::device::MetalDevice;
use crate::encode::{Binding, Bindings, ComputeEncoder};
use crate::fault::MetalFaultWord;
use crate::library::{Library, Pipeline};

use super::{Kernels, check_window_len, pack, range, word};

const WHAT: &str = "qsa";

pub const QSA_HEADS: usize = 4;
pub const QSA_DIM: usize = 128;
pub const QSA_ROT: usize = 64;
pub const QSA_POOL: usize = 4;
pub const QSA_RING_ROWS: usize = 11;

const POOL_THREADS: usize = 32;
const APPEND_THREADS: usize = 256;
const SCORE_THREADS: usize = 128;
const TOPK_THREADS: usize = 256;

/// Pipelines for `kernels/qsa.metal`.
pub(crate) struct Pipelines {
    pool: Pipeline,
    append: Pipeline,
    score: Pipeline,
    topk: Pipeline,
}

impl Pipelines {
    pub(crate) fn new(library: &Library) -> Result<Self, DeviceError> {
        Ok(Self {
            pool: library.pipeline("qsa_pool")?,
            append: library.pipeline("qsa_key_append")?,
            score: library.pipeline("qsa_score")?,
            topk: library.pipeline("qsa_topk")?,
        })
    }
}

/// Parameters for [`Kernels::qsa_pool`].
pub struct QsaPoolParams<'w> {
    pub m: usize,
    pub pos0: u32,
    pub ctx: usize,
    /// Raw keys `[m][QSA_DIM]`.
    pub raw_k: Window<'w, f32, MetalDevice>,
    /// Raw key ring `[QSA_RING_ROWS][QSA_DIM]` f16 bits.
    pub ring: Window<'w, u16, MetalDevice>,
    /// Key RMS gain `[QSA_DIM]`.
    pub k_gain: Window<'w, f32, MetalDevice>,
    /// RoPE table `[ctx][QSA_ROT]` interleaved (cos, sin).
    pub rope: Window<'w, f32, MetalDevice>,
    /// Pooled keys `[ctx / 4][QSA_DIM]` f16 bits.
    pub pooled_k: WindowMut<'w, u16, MetalDevice>,
    pub eps: f32,
    pub layer: u32,
    pub fault: &'w MetalFaultWord,
}

/// Parameters for [`Kernels::qsa_key_append`].
pub struct QsaAppendParams<'w> {
    pub m: usize,
    pub pos0: u32,
    pub raw_k: Window<'w, f32, MetalDevice>,
    pub ring: WindowMut<'w, u16, MetalDevice>,
    pub layer: u32,
    pub fault: &'w MetalFaultWord,
}

/// Parameters for [`Kernels::qsa_score`].
pub struct QsaScoreParams<'w> {
    pub m: usize,
    pub pos0: u32,
    pub ctx: usize,
    pub kept: usize,
    pub score_stride: usize,
    /// Raw queries `[m][QSA_HEADS * QSA_DIM]`.
    pub raw_q: Window<'w, f32, MetalDevice>,
    /// Query RMS gain `[QSA_DIM]`.
    pub q_gain: Window<'w, f32, MetalDevice>,
    /// RoPE table `[ctx][QSA_ROT]`.
    pub rope: Window<'w, f32, MetalDevice>,
    /// Pooled keys `[ctx / 4][QSA_DIM]` f16 bits.
    pub pooled_k: Window<'w, u16, MetalDevice>,
    /// Output scores `[m][score_stride]`.
    pub scores: WindowMut<'w, f32, MetalDevice>,
    pub eps: f32,
    pub layer: u32,
    pub fault: &'w MetalFaultWord,
}

/// Parameters for [`Kernels::qsa_topk`].
pub struct QsaTopkParams<'w> {
    pub m: usize,
    pub pos0: u32,
    pub ctx: usize,
    pub kept: usize,
    pub score_stride: usize,
    pub list_stride: usize,
    pub scores: Window<'w, f32, MetalDevice>,
    pub token_list: WindowMut<'w, u32, MetalDevice>,
    pub vis_len: WindowMut<'w, u32, MetalDevice>,
    pub layer: u32,
    pub fault: &'w MetalFaultWord,
}

fn refuse(detail: impl Into<String>) -> DeviceError {
    range(WHAT, detail)
}

impl Kernels {
    /// Encode QSA key pooling (`qsa_pool`).
    #[must_use = "a refused launch encoded nothing"]
    pub fn qsa_pool(
        &self,
        encoder: &mut ComputeEncoder<'_>,
        p: QsaPoolParams<'_>,
    ) -> Result<(), DeviceError> {
        if p.m == 0 || p.ctx == 0 {
            return Err(refuse(format!("zero shape: m={}, ctx={}", p.m, p.ctx)));
        }
        if !p.eps.is_finite() || p.eps <= 0.0 {
            return Err(refuse(format!("eps {} is not finite and positive", p.eps)));
        }
        check_window_len(WHAT, "raw_k", p.raw_k.len(), p.m * QSA_DIM)?;
        check_window_len(WHAT, "ring", p.ring.len(), QSA_RING_ROWS * QSA_DIM)?;
        check_window_len(WHAT, "k_gain", p.k_gain.len(), QSA_DIM)?;
        check_window_len(WHAT, "rope", p.rope.len(), p.ctx * QSA_ROT)?;
        check_window_len(
            WHAT,
            "pooled_k",
            p.pooled_k.len(),
            (p.ctx / QSA_POOL) * QSA_DIM,
        )?;

        let args = [
            word(WHAT, "m", p.m)?,
            p.pos0,
            word(WHAT, "ctx", p.ctx)?,
            p.layer,
            p.eps.to_bits(),
        ]
        .map(u32::to_ne_bytes);
        encoder.set_pipeline(&self.qsa.pool);
        let mut slot = Bindings::new(encoder);
        slot.set(Binding::of(&p.raw_k)?)?;
        slot.set(Binding::of(&p.ring)?)?;
        slot.set(Binding::of(&p.k_gain)?)?;
        slot.set(Binding::of(&p.rope)?)?;
        slot.set(Binding::of_mut(&p.pooled_k)?)?;
        slot.set(Binding::bytes(pack(&args))?)?;
        slot.set(p.fault.binding())?;
        slot.dispatch_groups(p.m, 1, POOL_THREADS)
    }

    /// Encode QSA raw key ring append (`qsa_key_append`).
    #[must_use = "a refused launch encoded nothing"]
    pub fn qsa_key_append(
        &self,
        encoder: &mut ComputeEncoder<'_>,
        p: QsaAppendParams<'_>,
    ) -> Result<(), DeviceError> {
        if p.m == 0 {
            return Err(refuse("m of 0"));
        }
        check_window_len(WHAT, "raw_k", p.raw_k.len(), p.m * QSA_DIM)?;
        check_window_len(WHAT, "ring", p.ring.len(), QSA_RING_ROWS * QSA_DIM)?;

        let keep = p.m.min(QSA_RING_ROWS);
        let total = keep * QSA_DIM;
        let args = [word(WHAT, "m", p.m)?, p.pos0, p.layer].map(u32::to_ne_bytes);
        encoder.set_pipeline(&self.qsa.append);
        let mut slot = Bindings::new(encoder);
        slot.set(Binding::of(&p.raw_k)?)?;
        slot.set(Binding::of_mut(&p.ring)?)?;
        slot.set(Binding::bytes(pack(&args))?)?;
        slot.set(p.fault.binding())?;
        slot.dispatch_groups(total.div_ceil(APPEND_THREADS), 1, APPEND_THREADS)
    }

    /// Encode QSA pool scoring (`qsa_score`).
    #[must_use = "a refused launch encoded nothing"]
    pub fn qsa_score(
        &self,
        encoder: &mut ComputeEncoder<'_>,
        p: QsaScoreParams<'_>,
    ) -> Result<(), DeviceError> {
        if p.m == 0 || p.ctx == 0 {
            return Err(refuse(format!("zero shape: m={}, ctx={}", p.m, p.ctx)));
        }
        if !p.eps.is_finite() || p.eps <= 0.0 {
            return Err(refuse(format!("eps {} is not finite and positive", p.eps)));
        }
        let max_live = (p.pos0 as usize + p.m).min(p.ctx);
        let max_complete = max_live / QSA_POOL;
        if p.score_stride < max_complete {
            return Err(refuse(format!(
                "score_stride {} < max_complete {}",
                p.score_stride, max_complete
            )));
        }
        check_window_len(WHAT, "raw_q", p.raw_q.len(), p.m * QSA_HEADS * QSA_DIM)?;
        check_window_len(WHAT, "q_gain", p.q_gain.len(), QSA_DIM)?;
        check_window_len(WHAT, "rope", p.rope.len(), p.ctx * QSA_ROT)?;
        check_window_len(
            WHAT,
            "pooled_k",
            p.pooled_k.len(),
            (p.ctx / QSA_POOL) * QSA_DIM,
        )?;
        check_window_len(WHAT, "scores", p.scores.len(), p.m * p.score_stride)?;

        let tiles = max_complete.div_ceil(SCORE_THREADS).max(1);
        let args = [
            word(WHAT, "m", p.m)?,
            p.pos0,
            word(WHAT, "ctx", p.ctx)?,
            word(WHAT, "kept", p.kept)?,
            word(WHAT, "score_stride", p.score_stride)?,
            p.layer,
            p.eps.to_bits(),
        ]
        .map(u32::to_ne_bytes);
        encoder.set_pipeline(&self.qsa.score);
        let mut slot = Bindings::new(encoder);
        slot.set(Binding::of(&p.raw_q)?)?;
        slot.set(Binding::of(&p.q_gain)?)?;
        slot.set(Binding::of(&p.rope)?)?;
        slot.set(Binding::of(&p.pooled_k)?)?;
        slot.set(Binding::of_mut(&p.scores)?)?;
        slot.set(Binding::bytes(pack(&args))?)?;
        slot.set(p.fault.binding())?;
        slot.dispatch_groups(tiles, p.m, SCORE_THREADS)
    }

    /// Encode QSA top-k selection (`qsa_topk`).
    #[must_use = "a refused launch encoded nothing"]
    pub fn qsa_topk(
        &self,
        encoder: &mut ComputeEncoder<'_>,
        p: QsaTopkParams<'_>,
    ) -> Result<(), DeviceError> {
        if p.m == 0 || p.ctx == 0 {
            return Err(refuse(format!("zero shape: m={}, ctx={}", p.m, p.ctx)));
        }
        let min_list = p.kept * QSA_POOL + QSA_POOL - 1;
        if p.list_stride < min_list {
            return Err(refuse(format!(
                "list_stride {} < minimum width {}",
                p.list_stride, min_list
            )));
        }
        check_window_len(WHAT, "scores", p.scores.len(), p.m * p.score_stride)?;
        check_window_len(WHAT, "token_list", p.token_list.len(), p.m * p.list_stride)?;
        check_window_len(WHAT, "vis_len", p.vis_len.len(), p.m)?;

        let args = [
            word(WHAT, "m", p.m)?,
            p.pos0,
            word(WHAT, "ctx", p.ctx)?,
            word(WHAT, "kept", p.kept)?,
            word(WHAT, "score_stride", p.score_stride)?,
            word(WHAT, "list_stride", p.list_stride)?,
            p.layer,
        ]
        .map(u32::to_ne_bytes);
        encoder.set_pipeline(&self.qsa.topk);
        let mut slot = Bindings::new(encoder);
        slot.set(Binding::of(&p.scores)?)?;
        slot.set(Binding::of_mut(&p.token_list)?)?;
        slot.set(Binding::of_mut(&p.vis_len)?)?;
        slot.set(Binding::bytes(pack(&args))?)?;
        slot.set(p.fault.binding())?;
        slot.dispatch_groups(p.m, 1, TOPK_THREADS)
    }
}
