//! The activations of one image's encode, allocated once at load for the largest image the
//! tower's token limits allow ([`Lens`]). An image of `n` patches uses the first `n + 1` rows of
//! each per-row buffer (the class row first): its patches, its RoPE table and the class row are
//! written first, and every launch reads only rows a host write or an earlier launch of the same
//! image wrote, so nothing a larger image left behind is read ([`Scratch::start`]). The patches'
//! padded columns are zero from the allocation and no write reaches them.

use bloomery_device::{Device, Elems};
use vision::arch::inkling2v::{CLASS_ROWS, Hparams, rope};

use crate::buffer::MetalBuffer;
use crate::device::MetalDevice;

use super::{TowerError, WHAT};

/// The buffers' lengths in values for an image of at most `max_tokens` merged tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Lens {
    /// The patches as f32 rows: `k_padded` values each, the bf16 values widened exactly, then
    /// zeros.
    pub patches: usize,
    /// The RoPE table: `(cos, sin)` pairs, a row of `2 · 32` values, the class row's first.
    pub cs: usize,
    /// The residual stream: f32 rows of `dim`, the class row first.
    pub stream: usize,
    /// The front rows before `pre_ln` (the class row, then the position rows with the patch
    /// embedding added), and every GEMM's f32 output: the q/k/v projection (`3 · dim` a row), the
    /// output and down projections (`dim`), the up projection (`ff`).
    pub wide: usize,
    /// The LayerNorms' f16 rows of `dim` (the GEMMs' operand).
    pub h: usize,
    /// The fused q/k/v rows after the RoPE: f16, `3 · dim` a row.
    pub qkv: usize,
    /// The attention's f16 rows of `dim`.
    pub att: usize,
    /// The up projection after the GELU: f16 rows of `ff`.
    pub up: usize,
    /// The projector's first GEMM output, f32 rows of `merge² · dim` a merged token.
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
        let (dim, ff, merged) = (hp.dim, hp.ff, hp.merged());
        let n = product("the patch count", max_tokens, hp.merge * hp.merge)?;
        let r = n + CLASS_ROWS;
        let wide = (3 * dim).max(ff);
        Ok(Lens {
            patches: product("the patches", n, super::load::k_padded(hp))?,
            cs: product("the rope table", r, 2 * rope::PAIRS)?,
            stream: product("the stream", r, dim)?,
            wide: product("the projections", r, wide)?,
            h: product("the normed rows", r, dim)?,
            qkv: product("the q/k/v rows", r, 3 * dim)?,
            att: product("the attention rows", r, dim)?,
            up: product("the up rows", r, ff)?,
            hidden: product("the projector's rows", max_tokens, merged)?,
            hidden16: product("the projector's gated rows", max_tokens, merged)?,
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
    pub(crate) wide: MetalBuffer<f32>,
    pub(crate) h: MetalBuffer<u16>,
    pub(crate) qkv: MetalBuffer<u16>,
    pub(crate) att: MetalBuffer<u16>,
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
            wide: floats(lens.wide)?,
            h: halves(lens.h)?,
            qkv: halves(lens.qkv)?,
            att: halves(lens.att)?,
            up: halves(lens.up)?,
            hidden: floats(lens.hidden)?,
            hidden16: halves(lens.hidden16)?,
            rows: floats(lens.rows)?,
            lens,
        })
    }

    /// Start an `n_h × n_w` image: refuse a grid that is not whole merge groups or is larger
    /// than the buffers, write its RoPE table and the class row (row 0 of the front rows), copy
    /// its patches in, and return its patch count. Nothing is in flight on these buffers (the
    /// last encode waited), so the host writes land before the first launch reads.
    pub(crate) fn start(
        &mut self,
        hp: &Hparams,
        (n_h, n_w): (usize, usize),
        cls: &[f32],
        patches: &[u16],
    ) -> Result<usize, TowerError> {
        const ENCODE: &str = "Inkling 2 tower encode";
        let n = n_h * n_w;
        if n_h == 0 || n_w == 0 || !n_h.is_multiple_of(hp.merge) || !n_w.is_multiple_of(hp.merge) {
            return Err(TowerError::shape(
                ENCODE,
                format!(
                    "a {n_h}x{n_w} grid is not whole {}x{} merge groups",
                    hp.merge, hp.merge
                ),
            ));
        }
        if (n + CLASS_ROWS) * hp.dim > self.lens.stream {
            let tokens = (self.lens.stream / hp.dim - CLASS_ROWS) / (hp.merge * hp.merge);
            return Err(TowerError::shape(
                ENCODE,
                format!(
                    "a {n_h}x{n_w} grid ({n} patches, {} tokens) does not fit the tower's buffers, sized for {tokens} tokens",
                    n / (hp.merge * hp.merge)
                ),
            ));
        }
        let k = 3 * hp.patch * hp.patch;
        if patches.len() != n * k {
            return Err(TowerError::shape(
                ENCODE,
                format!("{} patch values for {n} patches of {k}", patches.len()),
            ));
        }
        let table = rope::table(n_h, n_w, hp.merge, rope::THETA);
        self.cs.write_at(Elems(0), &table)?;
        self.wide.write_at(Elems(0), cls)?;
        // The bf16 values widened exactly, each row's padded columns left at zero.
        let kp = super::load::k_padded(hp);
        let mut wide = vec![0f32; n * kp];
        for (row, src) in wide.chunks_exact_mut(kp).zip(patches.chunks_exact(k)) {
            for (v, &bits) in row.iter_mut().zip(src) {
                *v = f32::from_bits(u32::from(bits) << 16);
            }
        }
        self.patches.write_at(Elems(0), &wide)?;
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use vision::arch::inkling2v::Hparams;
    use vision::preprocess::ChannelStats;

    use super::Lens;

    /// The activations at 1,024 tokens (4,096 patches, 4,097 rows): f32 patches 4,096·1,216,
    /// table 4,097·64, stream 4,097·1,024, wide 4,097·4,096, projector 1,024·4,096, rows
    /// 1,024·2,304; f16 h and att 4,097·1,024 each, qkv 4,097·3,072, up 4,097·4,096, gated
    /// projector 1,024·4,096.
    #[test]
    fn the_scratch_figure() {
        let hp = Hparams {
            n_layer: 23,
            dim: 1024,
            n_head: 16,
            ff: 4096,
            patch: 20,
            merge: 2,
            out_dim: 2304,
            eps: 1e-5,
            stats: ChannelStats {
                mean: [0.5; 3],
                std: [0.5; 3],
            },
        };
        let lens = Lens::of(&hp, 1024).unwrap();
        let r = 4097u64;
        let floats = 4096 * 1216 + r * 64 + r * 1024 + r * 4096 + 1024 * 4096 + 1024 * 2304;
        let halves = r * 1024 * 2 + r * 3072 + r * 4096 + 1024 * 4096;
        assert_eq!(lens.bytes(), 4 * floats + 2 * halves);
        assert_eq!(lens.bytes(), 214_997_248);
    }
}
