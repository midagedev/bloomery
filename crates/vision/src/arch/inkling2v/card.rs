//! The tower's bytes on its card, from the hyperparameters and the token limits alone — the one
//! figure the loaded tower and a plan that reserves room for it both read. Every figure here is
//! derived from the file's table and from the layout below; the tower (`gpu_vision`'s
//! `inkling2v`) allocates that layout and refuses a load whose uploads or buffers differ, and the
//! figures were re-pinned on 2026-12-04 from its first card run (the gate's `load:` line, RTX 5090).
//!
//! * the weights: the file's tensors as the card holds them ([`weights`]). Every matrix is bf16,
//!   the f32 patch kernel narrowed to it (only when every value round-trips through bf16, which
//!   the load checks by name); a block's query, key and value matrices are one `[3·dim, dim]`
//!   matrix with one `3·dim` bias; the position table (the position kernel resamples it from f32,
//!   as the file holds it), every norm gain, norm bias, linear bias and residual scale (`ls1`,
//!   `ls2`, applied by the epilogue of the GEMM that closes each branch) stay f32, as do the
//!   class row's two vectors. No width needs padding:
//!   every output width (1,024, 3,072, 4,096, 2,304) is a multiple of the GEMM's tile
//!   ([`super::hparams::TILE_N`]).
//! * the activations: the buffers of the largest image the limits allow ([`ScratchLens`]), which
//!   the tower allocates from these lengths. The residual stream is f32 and the rest bf16; the
//!   attention is the encoder's fused kernel, which holds no score matrix, as the other towers'
//!   figures assume.

use super::hparams::TILE_N;
use super::{CLASS_ROWS, Hparams, POS_SIDE};
pub use crate::arch::card::CardBytes;
use crate::arch::card::activation_bytes;
use crate::size::TokenLimits;

/// The f32 values a rotation angle takes in a RoPE table row: its cosine and its sine. A row has
/// half a head's width of angles, the first half for the column and the second for the row.
const ROPE_COLS_PER_ANGLE: usize = 2;

/// The tower of a file of `hp` at `limits` image tokens (module doc).
#[must_use]
pub fn of(hp: &Hparams, limits: TokenLimits) -> CardBytes {
    CardBytes {
        weights: weights(hp),
        scratch: ScratchLens::of(hp, limits).bytes(),
    }
}

/// Bytes of weights the tower uploads (module doc).
#[must_use]
pub fn weights(hp: &Hparams) -> u64 {
    debug_assert!(
        [hp.dim, 3 * hp.dim, hp.ff, hp.out_dim]
            .iter()
            .all(|&n| (n as u64).is_multiple_of(TILE_N)),
        "an output width is not a multiple of the GEMM tile"
    );
    let d = |n: usize| n as u64;
    let (dim, ff, out, merged) = (d(hp.dim), d(hp.ff), d(hp.out_dim), d(hp.merged()));
    let k_patch = d(3 * hp.patch * hp.patch);
    let pos = d(POS_SIDE * POS_SIDE) * dim;
    let block_mats = 3 * dim * dim + dim * dim + 2 * ff * dim;
    // ln1 and ln2 (gain, bias), ls1 and ls2, the q, k, v and output biases, then the MLP's two
    let block_vecs = 4 * dim + 2 * dim + 4 * dim + ff + dim;
    2 * (d(hp.n_layer) * block_mats + dim * k_patch + merged * merged + merged * out)
        + 4 * (d(hp.n_layer) * block_vecs + 2 * dim + 2 * dim + pos)
}

/// The values each activation buffer of the tower holds, for the largest image `limits` allow:
/// `max_tokens` merged tokens, `merge²` times as many patches, and the class row ahead of them.
/// The two residual streams are f32, every other buffer bf16; an image of fewer patches uses the
/// first rows of each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScratchLens {
    /// The patches the buffers are sized for.
    pub max_patches: usize,
    /// The merged tokens they are sized for.
    pub max_tokens: usize,
    /// The stream's rows: the class row and the patches.
    pub rows: usize,
    /// The image's patches, `3·patch²` values each, as the host cuts them.
    pub patches: usize,
    /// The position rows of the image's patches.
    pub pos: usize,
    /// One f32 residual stream, `rows` of `dim`; the block's input and output are two.
    pub stream: usize,
    /// The norm's output, bf16, the GEMM's input.
    pub norm: usize,
    /// The q, k, v rows.
    pub qkv: usize,
    /// The attention output.
    pub att: usize,
    /// The MLP's up rows, the GELU's in place.
    pub up: usize,
    /// The projector's hidden rows: `mm.1`'s output, its GELU in place.
    pub hidden: usize,
    /// The projector's output rows, one a merged token: all the text model reads of the image.
    pub proj: usize,
    /// The f32 RoPE table, a cosine and a sine for each rotation angle of a row.
    pub rope: usize,
}

impl ScratchLens {
    /// The lengths for images of at most `limits.max()` tokens.
    #[must_use]
    pub fn of(hp: &Hparams, limits: TokenLimits) -> ScratchLens {
        let max_tokens = limits.max();
        let max_patches = max_tokens * hp.merge * hp.merge;
        let rows = max_patches + CLASS_ROWS;
        ScratchLens {
            max_patches,
            max_tokens,
            rows,
            patches: max_patches * 3 * hp.patch * hp.patch,
            pos: max_patches * hp.dim,
            stream: rows * hp.dim,
            norm: rows * hp.dim,
            qkv: rows * 3 * hp.dim,
            att: rows * hp.dim,
            up: rows * hp.ff,
            hidden: max_tokens * hp.merged(),
            proj: max_tokens * hp.out_dim,
            rope: rows * ROPE_COLS_PER_ANGLE * (hp.head_dim() / 2),
        }
    }

    /// Bytes of every buffer: the two f32 streams and the RoPE table at four bytes a value, the
    /// patches, the position rows, the norm's output, qkv, attention, up and the projector's two
    /// at two.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        activation_bytes(
            2 * self.stream + self.rope,
            [
                self.patches,
                self.pos,
                self.norm,
                self.qkv,
                self.att,
                self.up,
                self.hidden,
                self.proj,
            ],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{ScratchLens, of, weights};
    use crate::arch::inkling2v::tensors::expected;
    use crate::arch::inkling2v::tensors::tests::hp as tests_hp;
    use crate::size::TokenLimits;

    /// The weights are the file's bytes less what the card holds narrower: the f32 patch kernel
    /// at half its bytes (the position table stays f32). The file's bytes are the table's,
    /// 641,781,760.
    // PIN(2026-12-04): 639,324,160 replaces R1's 637,227,008. R1 derived the position table
    // narrowed to bf16; the tower (`gpu_vision::inkling2v`) keeps it f32, because the resampler
    // (`vis_pos_half`) reads an f32 table and a narrowed one would round every position row twice.
    // The difference is the table's 32·32·1,024 values at 2 B = 2,097,152 B. Measured: the gate's
    // `load:` line on the RTX 5090 (specs/ivis2/out/gate-run-1.log, 2026-12-04) printed `weights on
    // the card 639324160 B`, and the load refuses an upload that differs from this figure.
    #[test]
    fn inkling2v_the_weights_are_the_files_tensors_as_the_card_holds_them() {
        let hp = tests_hp();
        let file: u64 = expected(&hp).iter().map(|e| e.bytes()).sum();
        let narrowed: u64 = 1024 * 1200 * 2;
        assert_eq!(weights(&hp), file - narrowed);
        assert_eq!(weights(&hp), 639_324_160);
    }

    /// At mtmd's own budget (4,096 tokens, 16,384 patches and a class row) the activations are
    /// the derived sum, and the figure grows with the limit.
    // PIN(2026-12-04): 565,733,632 B and the 1,205,057,792 B sum below, measured: the same card
    // run printed `activations 565733632 B at 4096 tokens`; the figure is R1's, unchanged, because
    // the tower's buffers are `ScratchLens`' (the load refuses a difference).
    #[test]
    fn inkling2v_the_scratch_is_the_largest_images_buffers() {
        let hp = tests_hp();
        let at = |max| ScratchLens::of(&hp, TokenLimits::new(1, max).expect("limits"));
        let l = at(4096);
        assert_eq!(
            (l.max_patches, l.max_tokens, l.rows),
            (16_384, 4096, 16_385)
        );
        let (n, s) = (16_384u64, 16_385u64);
        let f32_values = 2 * s * 1024 + s * 64;
        let bf16_values = n * 1200
            + n * 1024
            + s * 1024
            + s * 3072
            + s * 1024
            + s * 4096
            + 4096 * 4096
            + 4096 * 2304;
        assert_eq!(l.bytes(), 4 * f32_values + 2 * bf16_values);
        assert_eq!(l.bytes(), 565_733_632);
        assert!(at(1024).bytes() < l.bytes());
        let card = of(&hp, TokenLimits::new(1, 4096).expect("limits"));
        assert_eq!(card.weights + card.scratch, 1_205_057_792);
    }
}
