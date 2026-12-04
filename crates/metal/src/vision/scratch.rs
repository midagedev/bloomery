//! The activations of one image's encode, allocated once at load for the largest image the
//! tower's token limits allow ([`Lens`]). An image of `n` patches uses the first `n` rows of each
//! buffer: its patches, the rope table and the position rows are written first, and every launch
//! reads only rows a copy or an earlier launch of the same image wrote, so nothing a larger image
//! left behind is read ([`Scratch::start`]).

use bloomery_device::{Device, Elems};
use vision::arch::qwen3vl::tables::{PAIRS, ROPE_BASE, RopeTable72};
use vision::arch::qwen3vl::{Hparams, TEMPORAL_FRAMES};

use crate::buffer::MetalBuffer;
use crate::device::MetalDevice;

use super::{TowerError, WHAT};

/// The buffers' lengths in values for an image of at most `max_tokens` merged tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Lens {
    /// The patches as f32 rows: `patch_len` values each, the bf16 values widened exactly.
    pub patches: usize,
    /// The rope table: `(cos, sin)` pairs, a patch's row of `2 · 36` values.
    pub cs: usize,
    /// The residual stream: the block input and output, f32 rows of `dim`.
    pub stream: usize,
    /// The LayerNorms' f16 rows of `dim` (the GEMMs' and the merger's operand).
    pub h: usize,
    /// The fused q/k/v rows after the RoPE: f16, `3 · dim` a row.
    pub qkv: usize,
    /// The attention's f16 rows of `dim`.
    pub att: usize,
    /// A GEMM's f32 output: the q/k/v projection (`3 · dim` a row) or the up projection (`ff`
    /// a row), and a tapped projection's rows before the residual adds to them.
    pub wide: usize,
    /// The up projection after the GELU: f16 rows of the padded `ff`.
    pub up: usize,
    /// The merger's first GEMM output, f32 rows of `merge² · dim` a merged token.
    pub hidden: usize,
    /// The same rows after the GELU, f16.
    pub hidden16: usize,
    /// The rows the text model reads: f32, `out_dim` a merged token.
    pub rows: usize,
}

impl Lens {
    /// The lengths for a file with these hyperparameters at `max_tokens` merged tokens, or the
    /// refusal of a product that does not fit.
    pub(crate) fn of(hp: &Hparams, max_tokens: usize) -> Result<Lens, TowerError> {
        let product = |what: &str, a: usize, b: usize| {
            a.checked_mul(b).ok_or_else(|| {
                TowerError::shape(WHAT, format!("{what}: {a} times {b} values do not fit"))
            })
        };
        let (dim, ff, merged) = (
            hp.dim,
            super::load::ff_padded(hp),
            hp.dim * hp.merge * hp.merge,
        );
        let n = product("the patch count", max_tokens, hp.merge * hp.merge)?;
        let wide = (3 * dim).max(ff);
        Ok(Lens {
            patches: product("the patches", n, TEMPORAL_FRAMES * 3 * hp.patch * hp.patch)?,
            cs: product("the rope table", n, 2 * PAIRS)?,
            stream: product("the stream", n, dim)?,
            h: product("the normed rows", n, dim)?,
            qkv: product("the q/k/v rows", n, 3 * dim)?,
            att: product("the attention rows", n, dim)?,
            wide: product("the projections", n, wide)?,
            up: product("the up rows", n, ff)?,
            hidden: product("the merger's rows", max_tokens, merged)?,
            hidden16: product("the merger's gated rows", max_tokens, merged)?,
            rows: product("the output rows", max_tokens, hp.out_dim)?,
        })
    }

    /// Bytes of every buffer: four a float, two a half.
    pub(crate) fn bytes(self) -> u64 {
        let floats = self.patches + self.cs + self.stream + self.wide + self.hidden + self.rows;
        let halves = self.h + self.qkv + self.att + self.up + self.hidden16;
        u64::try_from(4 * floats + 2 * halves).unwrap_or(u64::MAX)
    }
}

/// The buffers of one `Lens`, zero-filled.
pub(crate) struct Scratch {
    lens: Lens,
    pub(crate) patches: MetalBuffer<f32>,
    pub(crate) cs: MetalBuffer<f32>,
    pub(crate) stream: MetalBuffer<f32>,
    pub(crate) h: MetalBuffer<u16>,
    pub(crate) qkv: MetalBuffer<u16>,
    pub(crate) att: MetalBuffer<u16>,
    pub(crate) wide: MetalBuffer<f32>,
    pub(crate) up: MetalBuffer<u16>,
    pub(crate) hidden: MetalBuffer<f32>,
    pub(crate) hidden16: MetalBuffer<u16>,
    pub(crate) rows: MetalBuffer<f32>,
}

impl Scratch {
    /// The zeroed buffers at `lens`. Load-time only.
    pub(crate) fn new(device: &MetalDevice, lens: Lens) -> Result<Scratch, TowerError> {
        let stream = device.stream();
        let halves = |n: usize| device.zeroed::<u16>(stream, Elems(n));
        let floats = |n: usize| device.zeroed::<f32>(stream, Elems(n));
        Ok(Scratch {
            patches: floats(lens.patches)?,
            cs: floats(lens.cs)?,
            stream: floats(lens.stream)?,
            h: halves(lens.h)?,
            qkv: halves(lens.qkv)?,
            att: halves(lens.att)?,
            wide: floats(lens.wide)?,
            up: halves(lens.up)?,
            hidden: floats(lens.hidden)?,
            hidden16: halves(lens.hidden16)?,
            rows: floats(lens.rows)?,
            lens,
        })
    }

    /// Start an `n_h × n_w` image: refuse a grid that is not whole merge groups or is larger
    /// than the buffers, write its rope table, and return its patch count. Nothing is in flight
    /// on these buffers (the last encode waited), so the host writes land before the first
    /// launch reads.
    pub(crate) fn start(
        &mut self,
        hp: &Hparams,
        (n_h, n_w): (usize, usize),
    ) -> Result<usize, TowerError> {
        let n = n_h * n_w;
        if n_h == 0 || n_w == 0 || !n_h.is_multiple_of(hp.merge) || !n_w.is_multiple_of(hp.merge) {
            return Err(TowerError::shape(
                "Qwen3-VL tower encode",
                format!(
                    "a {n_h}x{n_w} grid is not whole {}x{} merge groups",
                    hp.merge, hp.merge
                ),
            ));
        }
        if n * hp.dim > self.lens.stream {
            let tokens = self.lens.stream / hp.dim / (hp.merge * hp.merge);
            return Err(TowerError::shape(
                "Qwen3-VL tower encode",
                format!(
                    "a {n_h}x{n_w} grid ({n} patches, {} tokens) does not fit the tower's buffers, sized for {tokens} tokens",
                    n / (hp.merge * hp.merge)
                ),
            ));
        }
        let table = RopeTable72::in_merge_order(n_h, n_w, hp.merge, ROPE_BASE);
        self.cs
            .write_at(Elems(0), &table.cs)
            .map_err(TowerError::Device)?;
        Ok(n)
    }

    /// The patches as f32 rows: the bf16 values widened exactly.
    pub(crate) fn set_patches(&mut self, patches: &[u16], len: usize) -> Result<(), TowerError> {
        debug_assert_eq!(patches.len(), len);
        let mut wide = Vec::with_capacity(len);
        wide.extend(
            patches
                .iter()
                .map(|&bits| f32::from_bits(u32::from(bits) << 16)),
        );
        self.patches
            .write_at(Elems(0), &wide)
            .map_err(TowerError::Device)?;
        Ok(())
    }
}
