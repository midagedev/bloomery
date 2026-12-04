//! Every hyperparameter an `inkling2v` encoder file declares, read once from its header, and a
//! refusal for every value this crate does not run.
//!
//! The encoder is one fixed network — the Mini's `vision_config` has a single value for each key —
//! so each count must hold exactly that value, and the error names the key, the value the file
//! holds and the config entry the module runs. The file carries no pixel budget and no `use_gelu`
//! key: the image bounds are mtmd's for this projector ([`MIN_PIXELS`], [`MAX_PIXELS`]), the GELU
//! is exact by the architecture, and the width of the projector's output is the text model's
//! embedding width. The other values the file does not carry are the tensors' shapes
//! ([`super::tensors`]).

use gguf::Gguf;

use super::PROJECTOR_TYPE;
use crate::VisionError;
use crate::arch::header::{
    KEY_HAS_VISION, KEY_MEAN, KEY_STD, Meta, channels, check_architecture, check_eps,
    check_projector, check_true, count_multiple, counts,
};
use crate::preprocess::ChannelStats;
use crate::size::{SizeRule, TokenLimits};

const KEY_PROJECTION_DIM: &str = "clip.vision.projection_dim";

/// The tile width of the encoder's GEMM (`gpu_vision`'s `gemm_bf16`): every output width of a
/// linear layer is a multiple of it, the projector's included.
pub const TILE_N: u64 = 64;

/// mtmd's `image_min_pixels` for this projector (`tools/mtmd/mtmd.cpp`'s hparams of `inkling2v`,
/// one token of 40×40 pixels), as the oracle set's `# projector` line states it.
pub const MIN_PIXELS: usize = 1_600;

/// mtmd's `image_max_pixels` for this projector, 4,096 tokens of 40×40 pixels (2,560²), the same
/// line. The file does not carry either bound.
pub const MAX_PIXELS: usize = 6_553_600;

/// `(key, the value the module runs, where that value comes from)` for the counts. The projection
/// width is not among them: it is the text model's width.
const COUNTS: [(&str, u64, &str); 7] = [
    (
        "clip.vision.block_count",
        23,
        "config.json vision_config.num_hidden_layers",
    ),
    (
        "clip.vision.embedding_length",
        1024,
        "config.json vision_config.hidden_size",
    ),
    (
        "clip.vision.attention.head_count",
        16,
        "config.json vision_config.num_attention_heads",
    ),
    (
        "clip.vision.feed_forward_length",
        4096,
        "config.json vision_config.mlp_ratio 4.0 of hidden_size",
    ),
    (
        "clip.vision.patch_size",
        20,
        "config.json vision_config.native_patch_size",
    ),
    (
        "clip.vision.spatial_merge_size",
        2,
        "config.json vision_config.adapter_merge_size",
    ),
    (
        "clip.vision.image_size",
        640,
        "config.json vision_config.posemb_grid_size 32 of native_patch_size 20 (the converter's)",
    ),
];

/// The vision tower's `layer_norm_eps`, which is also every LayerNorm's epsilon, as the f32 the
/// file stores.
const EPS: f32 = 1e-5;

/// The hyperparameters of one `inkling2v` file.
#[derive(Clone, Debug, PartialEq)]
pub struct Hparams {
    /// ViT blocks.
    pub n_layer: usize,
    /// ViT width.
    pub dim: usize,
    /// Attention heads; a head is `dim / n_head` wide.
    pub n_head: usize,
    /// The MLP's hidden width.
    pub ff: usize,
    /// Pixels per patch side.
    pub patch: usize,
    /// Patches per merge group side: the projector joins `merge`² patches into one token.
    pub merge: usize,
    /// The projector's output width: the embedding width of the text model the file pairs with.
    pub out_dim: usize,
    /// LayerNorm epsilon.
    pub eps: f32,
    /// The per-channel normalization of the pixels.
    pub stats: ChannelStats,
}

impl Hparams {
    /// Read the file's hyperparameters, refusing every value this crate does not run.
    pub fn read(gguf: &Gguf) -> Result<Hparams, VisionError> {
        check_architecture(gguf)?;
        Hparams::from_meta(gguf)
    }

    /// The image-token limits of mtmd's own pixel bounds: 1 and 4,096 merged tokens of 40×40
    /// pixels each. A seat that is given no limit starts from these; the CUDA tower runs them
    /// all, the Metal tower's own default is 1,024 (`TokenLimits::new(1, 1024)`).
    pub fn default_limits(&self) -> Result<TokenLimits, VisionError> {
        let per_token = (self.patch * self.merge).pow(2);
        TokenLimits::new(MIN_PIXELS / per_token, MAX_PIXELS / per_token)
    }

    /// The size rule an image is planned with, at `limits` image tokens.
    pub fn size_rule(&self, limits: TokenLimits) -> Result<SizeRule, VisionError> {
        SizeRule::new(self.patch, self.merge, limits)
    }

    /// A head's width.
    #[must_use]
    pub fn head_dim(&self) -> usize {
        self.dim / self.n_head
    }

    /// The projector's hidden width: a merge group's `merge²·dim` values joined (`mm.1.weight`'s
    /// input and output count).
    #[must_use]
    pub fn merged(&self) -> usize {
        self.dim * self.merge * self.merge
    }

    fn from_meta(m: &impl Meta) -> Result<Hparams, VisionError> {
        check_projector(m, PROJECTOR_TYPE)?;
        check_true(m, KEY_HAS_VISION, "an encoder file's vision tower needs")?;
        let [n_layer, dim, n_head, ff, patch, merge, _image_size] =
            counts(m, PROJECTOR_TYPE, COUNTS)?;
        let out_dim = count_multiple(
            m,
            KEY_PROJECTION_DIM,
            TILE_N,
            "the projector's output width is a GEMM tile count: it must be",
        )?;
        let eps = check_eps(m, EPS, "the vision tower's LayerNorms")?;
        let stats = ChannelStats {
            mean: channels(m, KEY_MEAN, ChannelStats::HALF.mean)?,
            std: channels(m, KEY_STD, ChannelStats::HALF.std)?,
        };
        Ok(Hparams {
            n_layer,
            dim,
            n_head,
            ff,
            patch,
            merge,
            out_dim,
            eps,
            stats,
        })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::Hparams;
    use crate::arch::header::testing::{Table, expect_refusals};
    use crate::preprocess::ChannelStats;
    use gguf::Value;

    fn triple(v: [f32; 3]) -> Value {
        Value::Array(v.iter().map(|&x| Value::F32(x)).collect())
    }

    /// The keys this module reads, with the values of the Mini's `mmproj-BF16.gguf` header (19
    /// keys; `general.*` and `clip.vision.projector_type` apart, these are the rest). The file
    /// names its projector under the vision key, which the common reader falls back to.
    pub(crate) fn ink() -> Table {
        Table(vec![
            (
                "clip.vision.projector_type",
                Value::String("inkling2v".into()),
            ),
            ("clip.has_vision_encoder", Value::Bool(true)),
            ("clip.vision.projection_dim", Value::U32(2304)),
            ("clip.vision.image_size", Value::U32(640)),
            ("clip.vision.patch_size", Value::U32(20)),
            ("clip.vision.embedding_length", Value::U32(1024)),
            ("clip.vision.feed_forward_length", Value::U32(4096)),
            ("clip.vision.block_count", Value::U32(23)),
            ("clip.vision.attention.head_count", Value::U32(16)),
            ("clip.vision.image_mean", triple(ChannelStats::HALF.mean)),
            ("clip.vision.image_std", triple(ChannelStats::HALF.std)),
            (
                "clip.vision.attention.layer_norm_epsilon",
                Value::F32(9.999_999_747_378_752e-6_f64 as f32),
            ),
            ("clip.vision.spatial_merge_size", Value::U32(2)),
        ])
    }

    #[test]
    fn inkling2v_header_reads() {
        let hp = Hparams::from_meta(&ink()).expect("the Mini's header reads");
        assert_eq!(
            (
                hp.n_layer, hp.dim, hp.n_head, hp.ff, hp.patch, hp.merge, hp.out_dim
            ),
            (23, 1024, 16, 4096, 20, 2, 2304)
        );
        assert_eq!(hp.eps, 1e-5);
        assert_eq!((hp.head_dim(), hp.merged()), (64, 4096));
        assert_eq!(hp.stats, ChannelStats::HALF);
        let limits = hp.default_limits().expect("limits");
        assert_eq!((limits.min(), limits.max()), (1, 4096));
        let rule = hp.size_rule(limits).expect("rule");
        assert_eq!((rule.patch(), rule.merge(), rule.align()), (20, 2, 40));
    }

    /// The common key is read first and the vision key second: a file that names its projector
    /// under the first reads the same.
    #[test]
    fn inkling2v_the_projector_key_is_either_of_the_two() {
        let t = ink()
            .without("clip.vision.projector_type")
            .with("clip.projector_type", Value::String("inkling2v".into()));
        assert!(Hparams::from_meta(&t).is_ok());
    }

    /// Every value this crate does not run is refused, and the error names the key and the value
    /// the file holds.
    #[test]
    fn inkling2v_other_values_are_refused_by_key_and_value() {
        let cases = vec![
            (
                ink().with(
                    "clip.vision.projector_type",
                    Value::String("hy_v4_flash".into()),
                ),
                "metadata clip.projector_type: is \"hy_v4_flash\";",
            ),
            (
                ink().without("clip.vision.projector_type"),
                "metadata clip.projector_type: is absent",
            ),
            (
                ink().with("clip.vision.block_count", Value::U32(24)),
                "metadata clip.vision.block_count: is 24; inkling2v runs 23",
            ),
            (
                ink().with("clip.vision.embedding_length", Value::U32(1152)),
                "metadata clip.vision.embedding_length: is 1152;",
            ),
            (
                ink().with("clip.vision.attention.head_count", Value::U32(12)),
                "metadata clip.vision.attention.head_count: is 12;",
            ),
            (
                ink().with("clip.vision.feed_forward_length", Value::U32(4304)),
                "metadata clip.vision.feed_forward_length: is 4304;",
            ),
            (
                ink().with("clip.vision.patch_size", Value::U32(16)),
                "metadata clip.vision.patch_size: is 16;",
            ),
            (
                ink().with("clip.vision.spatial_merge_size", Value::U32(3)),
                "metadata clip.vision.spatial_merge_size: is 3;",
            ),
            (
                ink().with("clip.vision.image_size", Value::U32(448)),
                "metadata clip.vision.image_size: is 448;",
            ),
            (
                ink().with("clip.vision.projection_dim", Value::U32(2300)),
                "metadata clip.vision.projection_dim: is 2300; the projector's output width is a GEMM tile count: it must be a positive multiple of 64",
            ),
            (
                ink().without("clip.vision.projection_dim"),
                "metadata clip.vision.projection_dim: is absent",
            ),
            (
                ink().with("clip.has_vision_encoder", Value::Bool(false)),
                "metadata clip.has_vision_encoder:",
            ),
            (
                ink().with("clip.vision.attention.layer_norm_epsilon", Value::F32(1e-6)),
                "metadata clip.vision.attention.layer_norm_epsilon: is 1e-6;",
            ),
            (
                ink().with("clip.vision.image_mean", triple([0.48, 0.46, 0.41])),
                "metadata clip.vision.image_mean:",
            ),
            (
                ink().with("clip.vision.image_std", Value::U32(1)),
                "metadata clip.vision.image_std:",
            ),
        ];
        expect_refusals(cases, Hparams::from_meta);
    }

    /// The header prints the epsilon as 9.999999747378752e-06: that f64 is the f32 1e-5.
    #[test]
    fn inkling2v_the_files_epsilon_is_the_f32_one() {
        assert_eq!(9.999_999_747_378_752e-6_f64 as f32, super::EPS);
    }

    /// The pixel bounds are mtmd's, 1 and 4,096 tokens of 40² pixels, as the oracle set states
    /// them: 1,600 and 6,553,600.
    #[test]
    fn inkling2v_the_bounds_are_the_sets() {
        assert_eq!((super::MIN_PIXELS, super::MAX_PIXELS), (1_600, 6_553_600));
        assert_eq!(super::MAX_PIXELS, 2560 * 2560);
    }
}
