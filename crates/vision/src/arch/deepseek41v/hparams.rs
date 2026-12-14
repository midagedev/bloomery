//! Every hyperparameter a `deepseek41v` encoder file declares, read once from its header, and a
//! refusal for every value this crate does not run.
//!
//! The encoder is one fixed network — the reference config (`inference/config.json`) has a single
//! value for each `vision_*` key — so each key must hold exactly that value, and the error names
//! the key, the value the file holds and the value the reference runs. Values the reference reads
//! but the file does not carry keep the reference's value: the RoPE base (`vision_rope_theta`) is
//! not in the file.
//!
//! Two keys are the exception: `clip.vision.image_max_tokens` and `clip.vision.image_max_wh_ratio`
//! are written by smalinin's converter and not by llama.cpp mainline's, whose mtmd hardcodes both
//! for this projector type. [`Hparams::read`] takes mtmd's values for an absent one and says so on
//! stderr, naming the key; a key the file does hold is read and refused as before.

use std::sync::Mutex;

use gguf::{Gguf, Value};

use super::PROJECTOR_TYPE;
use super::grid::GridParams;
use crate::VisionError;
use crate::arch::header::{
    KEY_HAS_VISION, Meta, check_architecture, check_eps, check_mean_std, check_projector,
    check_true, counts, need, refusal,
};

const KEY_SILU: &str = "clip.use_silu";
const KEY_MAX_TOKENS: &str = "clip.vision.image_max_tokens";
const KEY_WH_RATIO: &str = "clip.vision.image_max_wh_ratio";

/// The keys llama.cpp mainline's converter does not write for this projector type, with the value
/// its mtmd hardcodes instead: `hparams.dsv4_max_n_token = 1024; hparams.dsv4_max_wh_ratio = 0;`
/// under `case PROJECTOR_TYPE_DEEPSEEK41V` (`tools/mtmd/mtmd-model.cpp:603-605` at 59b7165, whose
/// comment reads "vision_max_n_token = 1024, vision_max_wh_ratio = null (converter asserts
/// both)"; the reference's null ratio is a 0 there, as in smalinin's file). Both equal what this
/// module refuses every other value for, so an absent key and a present one run the same network.
const MTMD_HARDCODED: [(&str, u32); 2] = [(KEY_MAX_TOKENS, 1024), (KEY_WH_RATIO, 0)];

/// `(key, the reference's value, the config.json name it comes from)` for the counts.
const COUNTS: [(&str, u64, &str); 9] = [
    ("clip.vision.block_count", 32, "config.json vision_n_layers"),
    (
        "clip.vision.embedding_length",
        1024,
        "config.json vision_dim",
    ),
    (
        "clip.vision.attention.head_count",
        16,
        "config.json vision_n_heads",
    ),
    (
        "clip.vision.feed_forward_length",
        2816,
        "config.json vision_inter_dim",
    ),
    (
        "clip.vision.patch_size",
        14,
        "config.json vision_patch_size",
    ),
    (
        "clip.vision.projector.scale_factor",
        3,
        "config.json vision_downsample_ratio",
    ),
    (
        "clip.vision.image_max_tokens",
        1024,
        "config.json vision_max_n_token",
    ),
    (
        "clip.vision.image_min_pixels",
        295_936,
        "config.json vision_min_pixels",
    ),
    ("clip.vision.projection_dim", 5120, "config.json dim"),
];

/// vision.py `RMSNorm(dim, eps=1e-6)`; torch adds it to an f32 tensor, so it is this f32.
const EPS: f32 = 1e-6;
/// config.json `vision_rope_theta`.
const ROPE_THETA: f32 = 10_000.0;

/// The hyperparameters of one `deepseek41v` file.
#[derive(Clone, Debug, PartialEq)]
pub struct Hparams {
    /// ViT blocks.
    pub n_layer: usize,
    /// ViT width.
    pub dim: usize,
    /// Attention heads; a head is `dim / n_head` wide and RoPE turns all of it.
    pub n_head: usize,
    /// The MLP's hidden width (each of gate and up).
    pub ff: usize,
    /// Pixels per patch side.
    pub patch: usize,
    /// Patches per aligner cell side.
    pub downsample: usize,
    /// Most tokens per image, delimiters included.
    pub max_tokens: usize,
    /// Smaller images are scaled up to this many pixels.
    pub min_pixels: usize,
    /// The aligner's output width, the text model's embedding width.
    pub out_dim: usize,
    /// RMSNorm epsilon.
    pub eps: f32,
    /// 2D RoPE base; not in the file.
    pub rope_theta: f32,
}

/// A header with mtmd's hardcoded values ([`MTMD_HARDCODED`]) standing in for the keys the file
/// does not hold; every key the file holds is the file's.
struct WithMtmdDefaults<'a, M: Meta> {
    file: &'a M,
    absent: Vec<(&'static str, Value)>,
}

impl<'a, M: Meta> WithMtmdDefaults<'a, M> {
    fn of(file: &'a M) -> Self {
        let absent = MTMD_HARDCODED
            .iter()
            .filter(|(key, _)| file.value(key).is_none())
            .map(|&(key, v)| (key, Value::U32(v)))
            .collect();
        WithMtmdDefaults { file, absent }
    }

    /// One line per key the file lacks: the key, and the value taken.
    fn notes(&self) -> Vec<String> {
        self.absent
            .iter()
            .map(|(key, v)| {
                format!(
                    "bloomery vision: {key} is absent from the encoder file; using {}, the value \
                     llama.cpp's mtmd hardcodes for {PROJECTOR_TYPE} (tools/mtmd/mtmd-model.cpp:603-605)",
                    v.as_unsigned().unwrap_or_default()
                )
            })
            .collect()
    }
}

impl<M: Meta> Meta for WithMtmdDefaults<'_, M> {
    fn value(&self, key: &str) -> Option<&Value> {
        self.file
            .value(key)
            .or_else(|| self.absent.iter().find(|(k, _)| *k == key).map(|(_, v)| v))
    }
}

/// The lines already written to stderr: `read` runs once per consumer of one load (the plan, the
/// encoder, the media model), and a line says its fact once.
static SAID: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// `line` to stderr, unless this process already wrote it.
fn say_once(line: &str) {
    let mut said = SAID
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !said.iter().any(|l| l == line) {
        eprintln!("{line}");
        said.push(line.to_string());
    }
}

impl Hparams {
    /// Read the file's hyperparameters, refusing every value this crate does not run. A key
    /// llama.cpp mainline's converter does not write takes mtmd's value and is named on stderr
    /// ([`MTMD_HARDCODED`]).
    pub fn read(gguf: &Gguf) -> Result<Hparams, VisionError> {
        check_architecture(gguf)?;
        Hparams::read_meta(gguf, &mut |line| say_once(line))
    }

    /// [`Hparams::from_meta`] over the header with [`MTMD_HARDCODED`] filled in; once the header
    /// is accepted, each note is handed to `say` (a refused header carries its own error).
    fn read_meta(m: &impl Meta, say: &mut impl FnMut(&str)) -> Result<Hparams, VisionError> {
        let filled = WithMtmdDefaults::of(m);
        let hp = Hparams::from_meta(&filled)?;
        for line in filled.notes() {
            say(&line);
        }
        Ok(hp)
    }

    /// The resize plan's parameters.
    #[must_use]
    pub fn grid(&self) -> GridParams {
        GridParams {
            patch: self.patch,
            downsample: self.downsample,
            max_tokens: self.max_tokens,
            min_pixels: self.min_pixels,
        }
    }

    fn from_meta(m: &impl Meta) -> Result<Hparams, VisionError> {
        check_projector(m, PROJECTOR_TYPE)?;
        let why = "the ViT and its SiLU-gated MLP";
        for key in [KEY_HAS_VISION, KEY_SILU] {
            check_true(m, key, why)?;
        }
        let [
            n_layer,
            dim,
            n_head,
            ff,
            patch,
            downsample,
            max_tokens,
            min_pixels,
            out_dim,
        ] = counts(m, PROJECTOR_TYPE, COUNTS)?;
        let eps = check_eps(m, EPS, "vision.py's RMSNorm")?;
        check_mean_std(m, "load_image normalizes (x - 0.5) / 0.5 per channel")?;
        // The reference's `vision_max_wh_ratio` is null; the file writes that as 0.
        let v = need(m, KEY_WH_RATIO)?;
        if v.as_unsigned() != Some(0) {
            return Err(refusal(
                KEY_WH_RATIO,
                format!(
                    "is {v:?}; the reference sets no aspect limit (vision_max_wh_ratio null, written 0)"
                ),
            ));
        }
        Ok(Hparams {
            n_layer,
            dim,
            n_head,
            ff,
            patch,
            downsample,
            max_tokens,
            min_pixels,
            out_dim,
            eps,
            rope_theta: ROPE_THETA,
        })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::Hparams;
    use crate::arch::header::testing::{Table, expect_refusals};
    use gguf::Value;

    /// The keys this module reads, with the values of smalinin's mmproj header.
    pub(crate) fn v41() -> Table {
        let half = || Value::Array(vec![Value::F32(0.5); 3]);
        Table(vec![
            ("clip.projector_type", Value::String("deepseek41v".into())),
            ("clip.has_vision_encoder", Value::Bool(true)),
            ("clip.use_silu", Value::Bool(true)),
            ("clip.vision.block_count", Value::U32(32)),
            ("clip.vision.embedding_length", Value::U32(1024)),
            ("clip.vision.attention.head_count", Value::U32(16)),
            ("clip.vision.feed_forward_length", Value::U32(2816)),
            ("clip.vision.patch_size", Value::U32(14)),
            ("clip.vision.projector.scale_factor", Value::U32(3)),
            ("clip.vision.image_max_tokens", Value::U32(1024)),
            ("clip.vision.image_min_pixels", Value::U32(295_936)),
            ("clip.vision.projection_dim", Value::U32(5120)),
            ("clip.vision.attention.layer_norm_epsilon", Value::F32(1e-6)),
            ("clip.vision.image_mean", half()),
            ("clip.vision.image_std", half()),
            ("clip.vision.image_max_wh_ratio", Value::U32(0)),
        ])
    }

    /// `Hparams::read_meta`'s notes for `t`, with the result.
    fn read_noted(t: &Table) -> (Result<Hparams, String>, Vec<String>) {
        let mut said = Vec::new();
        let r = Hparams::read_meta(t, &mut |l| said.push(l.to_string()));
        (r.map_err(|e| e.to_string()), said)
    }

    /// llama.cpp mainline's header lacks the two keys: the read takes mtmd's values, which are the
    /// ones the file with the keys holds, and names each key it filled in with the value taken.
    #[test]
    fn absent_keys_take_mtmds_values_and_are_named() {
        let want = Hparams::from_meta(&v41()).expect("the V4.1 header reads");

        let (hp, said) = read_noted(&v41());
        assert_eq!(
            (hp, said),
            (Ok(want.clone()), vec![]),
            "a full header says nothing"
        );

        let both = v41()
            .without("clip.vision.image_max_tokens")
            .without("clip.vision.image_max_wh_ratio");
        let (hp, said) = read_noted(&both);
        assert_eq!(hp, Ok(want.clone()));
        let line = |key: &str, v: u32| {
            format!(
                "bloomery vision: {key} is absent from the encoder file; using {v}, the value \
                 llama.cpp's mtmd hardcodes for deepseek41v (tools/mtmd/mtmd-model.cpp:603-605)"
            )
        };
        assert_eq!(
            said,
            vec![
                line("clip.vision.image_max_tokens", 1024),
                line("clip.vision.image_max_wh_ratio", 0)
            ]
        );

        let (hp, said) = read_noted(&v41().without("clip.vision.image_max_wh_ratio"));
        assert_eq!(
            (hp, said),
            (Ok(want), vec![line("clip.vision.image_max_wh_ratio", 0)])
        );
    }

    /// A key the file holds keeps its reading whether or not the other is absent, and a header
    /// refused for any reason says nothing about a default.
    #[test]
    fn a_present_key_keeps_its_reading() {
        let (hp, said) = read_noted(
            &v41()
                .with("clip.vision.image_max_tokens", Value::U32(384))
                .without("clip.vision.image_max_wh_ratio"),
        );
        assert!(
            hp.unwrap_err()
                .starts_with("metadata clip.vision.image_max_tokens: is 384;")
        );
        assert!(said.is_empty(), "{said:?}");

        let (hp, said) = read_noted(
            &v41()
                .without("clip.vision.image_max_tokens")
                .with("clip.vision.image_max_wh_ratio", Value::U32(2)),
        );
        assert!(
            hp.unwrap_err()
                .starts_with("metadata clip.vision.image_max_wh_ratio: is U32(2);")
        );
        assert!(said.is_empty(), "{said:?}");

        // Every other key stays required: the defaults reach those two alone.
        let (hp, _) = read_noted(&v41().without("clip.vision.patch_size"));
        assert!(
            hp.unwrap_err()
                .starts_with("metadata clip.vision.patch_size: is absent")
        );
    }

    /// `from_meta` itself is the strict reading: the two keys are required there, and only
    /// `read` fills them in.
    #[test]
    fn the_strict_reading_still_refuses_the_absent_keys() {
        for key in [
            "clip.vision.image_max_tokens",
            "clip.vision.image_max_wh_ratio",
        ] {
            let e = Hparams::from_meta(&v41().without(key)).unwrap_err();
            assert_eq!(e.to_string(), format!("metadata {key}: is absent"));
        }
    }

    /// One load reads the header several times; stderr gets each line once.
    #[test]
    fn a_line_is_written_once_per_process() {
        let line = "bloomery vision: a_line_is_written_once_per_process test line";
        let written = |l: &str| {
            let before = super::SAID.lock().unwrap().len();
            super::say_once(l);
            super::SAID.lock().unwrap().len() - before
        };
        assert_eq!((written(line), written(line)), (1, 0));
    }

    #[test]
    fn v41_header_reads() {
        let hp = Hparams::from_meta(&v41()).expect("the V4.1 header reads");
        assert_eq!(
            (
                hp.n_layer,
                hp.dim,
                hp.n_head,
                hp.ff,
                hp.patch,
                hp.downsample,
                hp.max_tokens,
                hp.min_pixels,
                hp.out_dim
            ),
            (32, 1024, 16, 2816, 14, 3, 1024, 295_936, 5120)
        );
        assert_eq!((hp.eps, hp.rope_theta), (1e-6, 10_000.0));
    }

    /// Every value this crate does not run is refused, and the error names the key and the value
    /// the file holds.
    #[test]
    fn other_values_are_refused_by_key_and_value() {
        let cases = vec![
            (
                v41().with("clip.projector_type", Value::String("deepseek4v".into())),
                "metadata clip.projector_type: is \"deepseek4v\";",
            ),
            (
                v41().with("clip.vision.block_count", Value::U32(24)),
                "metadata clip.vision.block_count: is 24; deepseek41v runs 32",
            ),
            (
                v41().with("clip.vision.embedding_length", Value::U32(1152)),
                "metadata clip.vision.embedding_length: is 1152;",
            ),
            (
                v41().with("clip.vision.attention.head_count", Value::U32(12)),
                "metadata clip.vision.attention.head_count: is 12;",
            ),
            (
                v41().with("clip.vision.feed_forward_length", Value::U32(4096)),
                "metadata clip.vision.feed_forward_length: is 4096;",
            ),
            (
                v41().with("clip.vision.patch_size", Value::U32(16)),
                "metadata clip.vision.patch_size: is 16;",
            ),
            (
                v41().with("clip.vision.projector.scale_factor", Value::U32(2)),
                "metadata clip.vision.projector.scale_factor: is 2;",
            ),
            (
                v41().with("clip.vision.image_max_tokens", Value::U32(384)),
                "metadata clip.vision.image_max_tokens: is 384;",
            ),
            (
                v41().with("clip.vision.image_min_pixels", Value::U32(200_704)),
                "metadata clip.vision.image_min_pixels: is 200704;",
            ),
            (
                v41().with("clip.vision.projection_dim", Value::U32(4096)),
                "metadata clip.vision.projection_dim: is 4096;",
            ),
            (
                v41().with("clip.vision.attention.layer_norm_epsilon", Value::F32(1e-5)),
                "metadata clip.vision.attention.layer_norm_epsilon: is 1e-5;",
            ),
            (
                v41().with(
                    "clip.vision.image_mean",
                    Value::Array(vec![Value::F32(0.485); 3]),
                ),
                "metadata clip.vision.image_mean: is Array",
            ),
            (
                v41().with("clip.vision.image_max_wh_ratio", Value::U32(2)),
                "metadata clip.vision.image_max_wh_ratio: is U32(2);",
            ),
            (
                v41().with("clip.use_silu", Value::Bool(false)),
                "metadata clip.use_silu: is Some(false);",
            ),
            (
                v41().without("clip.vision.patch_size"),
                "metadata clip.vision.patch_size: is absent",
            ),
        ];
        expect_refusals(cases, Hparams::from_meta);
    }
}
