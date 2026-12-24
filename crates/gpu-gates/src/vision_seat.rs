//! The vision seat every serve seat that takes images shares: the `--mmproj` flags, the projector
//! file's checks against the text model, where the image encoder sits, the plan's reserve for it,
//! the sequence table's per-position bytes, the card binding around a tower call, and the one
//! `vision` record.
//!
//! A seat owns only what its text model's architecture forces (its tensors, its recurrent state,
//! how an image's rows enter its prompt call); everything below is the same for every seat, and the
//! checks are keyed by the projector's type ([`rules`]), never by seat:
//!
//! * [`Flags`] — llama-server's spelling: `--mmproj FILE`, `--no-mmproj`, `--image-min-tokens N`,
//!   `--image-max-tokens N`. A limit not given is the projector's own default ([`Rule`]: 8 and 4096
//!   for `qwen3vl_merger`, the file's 16 and 8000 for `glm5v`); a projector that plans its own
//!   sizes takes no limit.
//! * [`Projector`] — the file opened on the host: its projector type refused by name unless the
//!   seat takes it, the limits resolved once, the tower's bytes on its card, the model's image
//!   input, and the row width; [`Projector::check_text`] holds it against the text model, every
//!   mismatch refused by name.
//! * [`open_seat`] — the flags to the opened encoder: the projector held against the text model and
//!   seated for the plan ([`Opened`]); [`Resident::open`] loads its tower on that card.
//! * [`EncoderSeat`] — where the tower sits: the smallest card outside the plan, else a reserve on
//!   the stage card ([`crate::beside::reserve_on`] puts the same reserve into a placed plan and a
//!   whole-fit probe).
//! * [`table_bytes_per_position`] — the plan's side of it, in [`crate::image_plan`] (a placement
//!   module of every build takes it): what a plan adds per position of a sequence for a media load.
//! * [`on_encoder_card`] — binds the tower's card for a tower call and the model's card back.
//! * [`Resident`] — a serve seat's resident encoder: the tower on its card, its stream, the row
//!   width and the model's image input; [`Resident::encode_with`] encodes a media call's images
//!   and reads them back as the rows a prompt call splices. The seat gives only its model's splice
//!   of one image's rows.
//! * [`Resident::encode_with`] and [`Encoded::prompt`] — the two steps of a seat's media call
//!   (GLM, Qwen3.6 and V4.1; Clef takes the first and makes its own hidden-state call), the one
//!   place the seats' rows pass between the readback and the prompt call: the images encoded on the model's card and read back as [`Encoded`] rows
//!   with the seat's own splice and kinds ([`Resident::encode`] is the merger towers' splice,
//!   [`merged_cells`]; a reference reads the rows with [`Encoded::rows`]), then the one prompt
//!   call over the spans the seat's builder makes of them ([`app::Session::prompt_media`]). What
//!   a seat does beside them (GLM's draft turn-off between the two, V4.1's draft refusal before
//!   them) and how its splice and spans are made stay the seat's.
//! * [`SpanRows::media_spans`] and [`SpanRows::image_spans`] — the call's spans as the plain
//!   [`MediaSpan`]s of a body that takes nothing beside a span's positions and rows, and as the
//!   [`ImageSpan`]s of a body that also takes each image's token grid, which [`span_rows_of`]
//!   records in each span ([`SpanAt::grid`]) from the image the span is of — a seat passes none.
//! * [`span_rows_of`] — the host half of a resident's encode, which takes the readback as a
//!   closure; every tower writes one row of `width` a cell of the plan's token grid.
//! * [`seat_record`] — the `vision_seat` line a seat prints with its plan, before any load (also the
//!   projector [`kept`] drops, as `seat=not-loaded`); [`record`] — the `vision` line after the
//!   tower's load.

use std::fmt::Display;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bloomery_gpu::media::{ImageShape, ImageSpan, MediaBody, MediaSpan};
use cuda_core::CudaContext;
use gguf::Gguf;
use model::arch::models::{Mixer, ModelSpec, NgramRule, RopeMode};
use model::placement::workstation::{CardSpec, DeviceInfo};
use vision::arch::card::CardBytes;
use vision::arch::minicpmv::{self, Group};
pub(crate) use vision::arch::qwen3vl::TokenLimits;
use vision::arch::{deepseek41v, gemma4v, glm5v, hy4v, inkling2v, pixtral, qwen3vl};
use vision::mrope::Canvas;
use vision::{EncoderInput, MediaModel, Patches, Prepared, VisionError};

use crate::GateError;
use crate::generate::Place;
pub use crate::image_plan::{TABLES_RESERVE, table_bytes_per_position};
use crate::record::{self, Record};

/// A [`MediaModel`] the server holds across its threads (`serve::media::SharedMediaModel`).
pub type SharedMedia = Arc<dyn MediaModel + Send + Sync>;

/// The MiniCPM-V 4.7 tower is sized for one tile of this many tokens. A 1000×700
/// slice is 10×7. A larger tile is the tower's existing buffer refusal. The slice
/// plan is unchanged. One is the floor [`TokenLimits`] requires; the plan, not this
/// floor, decides a small tile.
pub const MINICPM_TILE_TOKENS: usize = 70;

/// Patches in one merged MiniCPM-V token. Both mergers fold 2×2, the same figure
/// `bloomery_gpu_vision::minicpmv::PATCHES_PER_TOKEN` is, so 70 tokens are 1120 patches.
pub const MINICPM_PATCHES_PER_TOKEN: usize = 16;

/// What a build without the `vision` feature says of `--mmproj`: the tower's device code is not
/// compiled, so the flag is refused by name.
pub const NO_TOWER: &str =
    "--mmproj: this build takes no images (built without the vision feature)";

/// Policy governing where the image encoder runs (`--mmproj-offload` / `--no-mmproj-offload`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OffloadPolicy {
    /// Adaptive default: use an off-plan GPU or free stage-reserve GPU when it costs nothing;
    /// otherwise use `on-demand` (0 B static VRAM reserve, transient GPU encode when live VRAM
    /// permits, automatic host CPU fallback when live VRAM is tight).
    #[default]
    Auto,
    /// Always use 0 B static GPU VRAM reserve: load the GPU tower transiently per image request
    /// when live free VRAM has headroom, and fall back to host CPU otherwise.
    OnDemand,
    /// Force resident GPU placement (`off-plan` or `stage-reserve`); never downgrade to on-demand
    /// or CPU.
    Gpu,
    /// Force host CPU execution (`seat=host-offload`, 0 B GPU VRAM); also selected by
    /// `--no-mmproj-offload`.
    Cpu,
}

impl OffloadPolicy {
    fn parse(flag: &str, v: &str) -> Result<OffloadPolicy, GateError> {
        match v {
            "auto" => Ok(OffloadPolicy::Auto),
            "on-demand" => Ok(OffloadPolicy::OnDemand),
            "gpu" => Ok(OffloadPolicy::Gpu),
            "cpu" => Ok(OffloadPolicy::Cpu),
            _ => Err(format!("{flag} {v:?}: expected one of auto, on-demand, gpu, cpu").into()),
        }
    }
}

/// The image-input flags of a serve seat, llama-server's spelling.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Flags {
    mmproj: Option<PathBuf>,
    no_mmproj: bool,
    offload: Option<OffloadPolicy>,
    /// True when `--no-mmproj-offload` was passed (kept for crisp contradiction errors).
    no_mmproj_offload_flag: bool,
    min_tokens: Option<usize>,
    max_tokens: Option<usize>,
}

/// The flags [`Flags::take`] reads, for a seat's usage line.
pub const USAGE: &str = "[--mmproj FILE | --no-mmproj] [--mmproj-offload auto|on-demand|gpu|cpu] \
                         [--no-mmproj-offload] [--image-min-tokens N] [--image-max-tokens N]";

impl Flags {
    /// Reads `flag` — and its value from `rest`, which `--no-mmproj` and `--no-mmproj-offload`
    /// have none of — when it is one of the six; `false` when it is another flag, which the
    /// caller reads.
    pub fn take<'a>(
        &mut self,
        flag: &str,
        rest: &mut impl Iterator<Item = &'a str>,
    ) -> Result<bool, GateError> {
        let mut value = || {
            rest.next()
                .ok_or_else(|| format!("{flag} needs a value: {USAGE}"))
        };
        match flag {
            "--mmproj" => self.mmproj = Some(PathBuf::from(value()?)),
            "--no-mmproj" => self.no_mmproj = true,
            "--no-mmproj-offload" => {
                if let Some(prev) = self.offload
                    && prev != OffloadPolicy::Cpu
                {
                    return Err(
                        "--no-mmproj-offload with --mmproj-offload: the two flags contradict; \
                         give one"
                            .into(),
                    );
                }
                self.offload = Some(OffloadPolicy::Cpu);
                self.no_mmproj_offload_flag = true;
            }
            "--mmproj-offload" => {
                let policy = OffloadPolicy::parse(flag, value()?)?;
                if self.no_mmproj_offload_flag && policy != OffloadPolicy::Cpu {
                    return Err(
                        "--no-mmproj-offload with --mmproj-offload: the two flags contradict; \
                         give one"
                            .into(),
                    );
                }
                self.offload = Some(policy);
            }
            "--image-min-tokens" => self.min_tokens = Some(count(flag, value()?)?),
            "--image-max-tokens" => self.max_tokens = Some(count(flag, value()?)?),
            _ => return Ok(false),
        }
        self.mmproj()?;
        Ok(true)
    }

    /// The encoder file `--mmproj` names; `None` serves no image. `--mmproj` and `--no-mmproj`
    /// together, or `--no-mmproj` beside `--no-mmproj-offload`/`--mmproj-offload`, are refused by
    /// name.
    pub fn mmproj(&self) -> Result<Option<&Path>, GateError> {
        if self.no_mmproj && self.offload.is_some() {
            if self.no_mmproj_offload_flag {
                return Err(
                    "--no-mmproj with --no-mmproj-offload: the two flags contradict; give one"
                        .into(),
                );
            }
            return Err(
                "--no-mmproj with --mmproj-offload: the two flags contradict; give one".into(),
            );
        }
        match (&self.mmproj, self.no_mmproj) {
            (Some(p), true) => Err(format!(
                "--mmproj {} with --no-mmproj: the two flags contradict; give one",
                p.display()
            )
            .into()),
            (Some(p), false) => Ok(Some(p)),
            (None, _) => Ok(None),
        }
    }

    /// Checks impossible explicit limits, the build's image support and limits on disabled
    /// images. Unset bounds wait for the projector's defaults.
    pub fn check_before_model(&self, from_repo: bool) -> Result<(), GateError> {
        self.limits_over(TokenLimits::new(1, usize::MAX)?)?;
        if !cfg!(feature = "vision")
            && (self.mmproj()?.is_some() || self.sets_limits() || self.offload.is_some())
        {
            return Err(NO_TOWER.into());
        }
        self.check_source(from_repo)?;
        Ok(())
    }

    /// [`Flags::mmproj`], refused by name when a token limit is given with no encoder file to
    /// bound: no `--mmproj`, and no `--hf` repo whose projector [`Flags::encoder`] could pick.
    pub fn wanted(&self) -> Result<Option<&Path>, GateError> {
        self.check_source(crate::model_file::hf_repo().is_some())?;
        self.mmproj()
    }

    /// Limits need an explicit projector or a repository from which one can be selected.
    fn check_source(&self, from_repo: bool) -> Result<(), GateError> {
        match self.mmproj()? {
            None if self.sets_limits() && !self.may_pick(from_repo) => Err(
                "--image-min-tokens/--image-max-tokens without --mmproj: no image input to bound"
                    .into(),
            ),
            _ => Ok(()),
        }
    }

    /// Whether [`Flags::encoder`] may take the `--hf` repo's projector: a build with the encoder,
    /// a model file from `--hf`, and neither `--mmproj` nor `--no-mmproj`.
    fn may_pick(&self, from_repo: bool) -> bool {
        cfg!(feature = "vision") && self.mmproj.is_none() && !self.no_mmproj && from_repo
    }

    /// The encoder file the seat serves images with, as llama-server's `-hf` picks it:
    /// `--mmproj`'s file, else, when the seat `takes` an image in this mode, the projector the
    /// `--hf` repo holds beside the model ([`crate::model_file::hf_projector`]) unless
    /// `--no-mmproj` says none. `None` serves no image.
    pub fn encoder(&self, takes: bool) -> Result<Option<PathBuf>, GateError> {
        record::require(
            record::groups::vision_seat::RECORDS,
            "vision_seat::Flags::encoder",
        );
        record::require(record::groups::fetch::FETCH, "vision_seat::Flags::encoder");
        match self.mmproj()? {
            Some(file) => Ok(Some(file.to_owned())),
            None if takes && self.may_pick(crate::model_file::hf_repo().is_some()) => {
                crate::model_file::hf_projector()
            }
            None => Ok(None),
        }
    }

    /// [`Flags::encoder`], extended for local `-m PATH` runs: when neither `--mmproj` nor
    /// `--no-mmproj` is set, the seat `takes` images in this mode, and the model did not come
    /// from `--hf`, scan `model_path` (if a folder) and its sibling directories for a sole
    /// unambiguous `clip` projector matching any entry in `projectors` and `target_hidden`
    /// ([`refset::arch::draft::discover_mmproj_beside`]).
    ///
    /// Note: explicit `--image-min-tokens`/`--image-max-tokens` bounds still require `--mmproj`
    /// or `--hf` (`check_source`) so preflight catches typos before opening the model.
    pub fn encoder_for(
        &self,
        takes: bool,
        model_path: &Path,
        target_hidden: usize,
        projectors: &[&str],
    ) -> Result<Option<PathBuf>, GateError> {
        if let Some(file) = self.encoder(takes)? {
            return Ok(Some(file));
        }
        if !takes
            || !cfg!(feature = "vision")
            || self.no_mmproj
            || crate::model_file::hf_repo().is_some()
        {
            return Ok(None);
        }
        let discovered = refset::arch::draft::discover_mmproj_beside(
            model_path,
            target_hidden as u64,
            projectors,
        );
        if let Some(ref path) = discovered {
            eprintln!(
                "vision: auto-discovered mmproj {} beside {} (--no-mmproj to disable)",
                path.display(),
                model_path.display()
            );
        }
        // A checkpoint folder whose `params.json` declares the Pixtral tower holds its own weights:
        // the folder is the encoder ([`Projector::open_folder`]).
        if discovered.is_none()
            && model_path.is_dir()
            && projectors.contains(&pixtral::PROJECTOR_TYPE)
            && pixtral::consolidated::declares_tower(model_path)
        {
            eprintln!(
                "vision: the checkpoint folder {} holds its own image tower (--mmproj {} names it)",
                model_path.display(),
                model_path.display()
            );
            return Ok(Some(model_path.to_owned()));
        }
        Ok(discovered)
    }

    /// Whether the start asks for images by name: `--mmproj`, or a token limit, which only an encoder
    /// reads. A projector found without either ([`Flags::encoder_for`]) gives way to the text model.
    pub fn named(&self) -> Result<bool, GateError> {
        Ok(self.mmproj()?.is_some() || self.sets_limits())
    }

    /// Whether `--image-min-tokens` or `--image-max-tokens` was given.
    #[must_use]
    pub fn sets_limits(&self) -> bool {
        self.min_tokens.is_some() || self.max_tokens.is_some()
    }

    /// Whether the caller explicitly disables a repository's projector.
    #[must_use]
    pub fn disabled(&self) -> bool {
        self.no_mmproj
    }

    /// The configured vision offload policy (defaults to [`OffloadPolicy::Auto`]).
    #[must_use]
    pub fn offload(&self) -> OffloadPolicy {
        self.offload.unwrap_or(OffloadPolicy::Auto)
    }

    /// Whether the caller explicitly forces host CPU execution (`--no-mmproj-offload` or
    /// `--mmproj-offload cpu`).
    #[must_use]
    pub fn no_mmproj_offload(&self) -> bool {
        self.offload == Some(OffloadPolicy::Cpu)
    }

    /// The image-token limits: the flags' values over `default`, the limits the projector starts
    /// from when no flag gives one ([`Rule`]), refused by name when `min` is 0 or above `max`.
    pub fn limits_over(&self, default: TokenLimits) -> Result<TokenLimits, GateError> {
        TokenLimits::new(
            self.min_tokens.unwrap_or(default.min()),
            self.max_tokens.unwrap_or(default.max()),
        )
        .map_err(|e| format!("--image-min-tokens/--image-max-tokens: {e}").into())
    }
}

/// A flag's count: an unsigned integer, or refused by name.
fn count(flag: &str, v: &str) -> Result<usize, GateError> {
    v.parse::<usize>()
        .map_err(|e| format!("{flag} {v:?}: {e}").into())
}

/// What the common checks know of a projector type: the ids its prompt carries and the text model
/// it needs. One row a type, as data.
#[derive(Debug)]
pub struct Rule {
    /// `clip.projector_type`.
    pub projector: &'static str,
    /// The ids of the image's span, each with the string the text model's vocabulary holds it as.
    pub ids: &'static [(u32, &'static str)],
    /// The IMROPE sections the text model must rotate by; `None` asks nothing of its rope.
    pub text_rope: Option<[u32; 4]>,
    /// Whether the seat puts each image row at the sequence's next position, on one axis: a text file
    /// that writes position sections (`rope.dimension_sections`) places an image's rows by grid
    /// instead, so its images are not this seat's.
    pub sequence_rows: bool,
    /// Whether the image-token limits steer the projector's plan: V4.1 plans from its file's own
    /// grid, so a limit given for it is refused by name.
    pub takes_limits: bool,
    /// The row width the projector writes (the text model's embedding width).
    out_dim: fn(&Gguf) -> Result<usize, VisionError>,
    /// The limits the projector starts from when a flag gives none: its size rule's own (V4.1
    /// takes none, and the limits it is opened with steer nothing).
    default_limits: fn(&Gguf) -> Result<TokenLimits, VisionError>,
    /// The most image tokens one image takes, at `limits`.
    cap: fn(&Gguf, TokenLimits) -> Result<usize, VisionError>,
}

/// The projector types the seats run, by `clip.projector_type`: the one table that maps a type to
/// its host crate's module.
#[must_use]
pub fn rules() -> &'static [Rule] {
    static RULES: &[Rule] = &[
        Rule {
            projector: qwen3vl::PROJECTOR_TYPE,
            ids: &[
                (qwen3vl::media::VISION_START_ID, "<|vision_start|>"),
                (qwen3vl::media::VISION_END_ID, "<|vision_end|>"),
                (qwen3vl::media::IMAGE_TOKEN_ID, "<|image_pad|>"),
            ],
            text_rope: Some([11, 11, 10, 0]),
            sequence_rows: false,
            takes_limits: true,
            out_dim: |f| Ok(qwen3vl::Hparams::read(f)?.out_dim),
            default_limits: |_| Ok(TokenLimits::DEFAULT),
            cap: |_, limits| Ok(limits.max()),
        },
        Rule {
            projector: deepseek41v::PROJECTOR_TYPE,
            ids: &[(
                deepseek41v::IMAGE_TOKEN_ID,
                deepseek41v::media::IMAGE_PLACEHOLDER,
            )],
            text_rope: None,
            sequence_rows: false,
            takes_limits: false,
            out_dim: |f| Ok(deepseek41v::Hparams::read(f)?.out_dim),
            default_limits: |_| Ok(TokenLimits::DEFAULT),
            cap: |f, _| Ok(deepseek41v::Hparams::read(f)?.grid().max_tokens),
        },
        Rule {
            projector: glm5v::PROJECTOR_TYPE,
            ids: &[
                (glm5v::media::BEGIN_OF_IMAGE_ID, "<|begin_of_image|>"),
                (glm5v::media::END_OF_IMAGE_ID, "<|end_of_image|>"),
                (glm5v::media::IMAGE_TOKEN_ID, "<|image|>"),
            ],
            text_rope: None,
            sequence_rows: false,
            takes_limits: true,
            out_dim: |f| Ok(glm5v::Hparams::read(f)?.out_dim),
            default_limits: |f| glm5v::Hparams::read(f)?.default_limits(),
            cap: |_, limits| Ok(limits.max()),
        },
        Rule {
            projector: minicpmv::PROJECTOR_TYPE,
            // The marks around a group are the text tokenizer's ([`minicpmv::Marks::lookup`]),
            // not ids of the projector.
            ids: &[],
            // The sections are the text file's own, read in its `rope.section_order`.
            text_rope: None,
            sequence_rows: false,
            takes_limits: false,
            out_dim: |f| Ok(minicpmv::Hparams::read(f)?.out_dim),
            // The tower is sized for [`MINICPM_TILE_TOKENS`]. Flags do not steer it.
            default_limits: |_| TokenLimits::new(1, MINICPM_TILE_TOKENS),
            cap: |_, limits| Ok(limits.max()),
        },
        Rule {
            projector: pixtral::PROJECTOR_TYPE,
            // The break rows between grid rows are the tower's own, so the prompt holds neither
            // `[IMG_BREAK]` nor any id but the image token (expanded to one copy per row) and
            // the ordinary `[IMG_END]` after it.
            ids: &[
                (pixtral::media::IMAGE_TOKEN_ID, "[IMG]"),
                (pixtral::media::IMAGE_END_ID, "[IMG_END]"),
            ],
            text_rope: None,
            sequence_rows: false,
            takes_limits: true,
            out_dim: |f| Ok(pixtral::Hparams::read(f)?.out_dim),
            default_limits: |f| pixtral::Hparams::read(f)?.default_limits(),
            cap: |_, limits| Ok(limits.max()),
        },
        Rule {
            projector: gemma4v::PROJECTOR_TYPE,
            ids: &[],
            text_rope: None,
            sequence_rows: false,
            takes_limits: true,
            out_dim: |f| Ok(gemma4v::Hparams::read(f)?.out_dim),
            default_limits: |f| gemma4v::Hparams::read(f)?.default_limits(),
            cap: |_, limits| Ok(limits.max()),
        },
        Rule {
            projector: hy4v::PROJECTOR_TYPE,
            // The newline rows after each grid row are the tower's own, so the prompt holds the
            // start mark, the pad id (expanded to one copy per row) and the end mark. The releases
            // spell the three with a tag of their own, so the media holds them to the vocabulary
            // (`MediaModel::respelled`).
            ids: &[],
            text_rope: None,
            sequence_rows: true,
            takes_limits: true,
            out_dim: |f| Ok(hy4v::Hparams::read(f)?.out_dim),
            default_limits: |f| hy4v::Hparams::read(f)?.default_limits(),
            cap: |_, limits| Ok(limits.max()),
        },
        Rule {
            projector: inkling2v::PROJECTOR_TYPE,
            // The prompt holds the template's image mark and, after it, the pad id (expanded to
            // one copy per merged token): no delimiter or newline row sits between the rows, and
            // the text rotates by no sections of its own (an image row takes the next position).
            ids: &[
                (
                    inkling2v::media::CONTENT_IMAGE_ID,
                    inkling2v::media::CONTENT_IMAGE,
                ),
                (inkling2v::media::IMAGE_PAD_ID, inkling2v::media::IMAGE_PAD),
            ],
            text_rope: None,
            sequence_rows: false,
            takes_limits: true,
            out_dim: |f| Ok(inkling2v::Hparams::read(f)?.out_dim),
            default_limits: |f| inkling2v::Hparams::read(f)?.default_limits(),
            cap: |_, limits| Ok(limits.max()),
        },
    ];
    RULES
}

/// What the text model's file says that its projector must agree with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextFacts {
    /// `embedding_length`.
    pub n_embd: usize,
    /// The rope's `rope.dimension_sections` when the text rotates by IMROPE; `None` for any other
    /// rope.
    pub imrope: Option<[u32; 4]>,
    /// The text model's `ple.image_token_id`.
    pub ple: PleImage,
}

impl TextFacts {
    /// The facts of a description whose every attention layer rotates by IMROPE over one set of
    /// sections: its width, those sections, and no per-layer embedding.
    ///
    /// # Errors
    /// A description with no attention layer, an attention layer that rotates otherwise, or two
    /// attention layers with different sections.
    pub fn of_imrope(spec: &ModelSpec) -> Result<TextFacts, GateError> {
        let mut sections = None;
        for (layer, l) in spec.layers.iter().enumerate() {
            let Mixer::Gqa(g) = &l.mixer else { continue };
            let RopeMode::Imrope { sections: s } = g.rope.mode else {
                return Err(
                    format!("layer {layer}: the attention does not rotate by IMROPE").into(),
                );
            };
            if *sections.get_or_insert(s) != s {
                return Err(format!(
                    "layer {layer}: the attention rotates over sections {s:?}, not the first layer's {sections:?}"
                )
                .into());
            }
        }
        let sections =
            sections.ok_or("the description holds no attention layer to rotate by IMROPE")?;
        Ok(TextFacts {
            n_embd: spec.hidden as usize,
            imrope: Some(sections),
            ple: PleImage::Absent,
        })
    }
}

/// A text model's `ple.image_token_id`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PleImage {
    /// The architecture has no per-layer embedding.
    Absent,
    /// It has one and the file carries no `ple.image_token_id`.
    NoKey,
    Id(u32),
}

impl PleImage {
    /// The text model's PLE site as the check reads it: `site` is `None` with no site, else the
    /// site's `ple.image_token_id` (`None` when the file carries none).
    #[must_use]
    pub fn of(site: Option<Option<u32>>) -> PleImage {
        match site {
            None => PleImage::Absent,
            Some(image) => image.map_or(PleImage::NoKey, PleImage::Id),
        }
    }

    /// The PLE site of `spec` as [`PleImage::of`] reads it: the description's n-gram site of the
    /// PLE rule, none for a description with no site or one of another rule.
    #[must_use]
    pub fn of_spec(spec: &ModelSpec) -> PleImage {
        PleImage::of(spec.engram.as_ref().and_then(|e| match e.rule {
            NgramRule::Ple { image, .. } => Some(image),
            NgramRule::Engram | NgramRule::EngramMasked => None,
        }))
    }
}

/// An encoder file opened on the host, held against its seat by [`Projector::check_text`]. Nothing
/// of it is on a card: the tower's load is the seat's.
pub struct Projector {
    pub path: PathBuf,
    pub rule: &'static Rule,
    /// The tower's weight and activation bytes on its card.
    pub card: CardBytes,
    /// The model's image input.
    pub media: SharedMedia,
    /// The width of a row the projector writes.
    pub out_dim: usize,
    /// The image-token limits the file was opened at, resolved once: the flags over the
    /// projector's own defaults ([`Rule`]).
    pub limits: TokenLimits,
    /// The most image tokens one image takes, which the tower's activations are sized for.
    pub cap: usize,
}

impl Projector {
    /// The encoder file at `path`, opened as the type its `clip.projector_type` names and refused
    /// by name when that type is not one of `takes` (the projector types the seat's text model
    /// can run), when the file is not one the host crate runs, or when the limits `flags` gives
    /// steer a projector that plans its own sizes. The limits are `flags`' over the projector's
    /// own defaults, once: the host crate, the cap and the tower all read [`Projector::limits`].
    pub fn open(path: &Path, flags: &Flags, takes: &[&str]) -> Result<Projector, GateError> {
        if path.is_dir() {
            return Projector::open_folder(path, flags, takes);
        }
        let at = |e: &dyn Display| format!("--mmproj {}: {e}", path.display());
        let file = Gguf::open(path).map_err(|e| at(&e))?;
        let kind = vision::arch::projector_type(&file).map_err(|e| at(&e))?;
        if !takes.contains(&kind) {
            return Err(at(&format!(
                "projector type {kind:?}; this seat's text model takes {takes:?}"
            ))
            .into());
        }
        let rule = rules()
            .iter()
            .find(|r| r.projector == kind)
            .ok_or_else(|| {
                at(&format!(
                    "projector type {kind:?} has no rule in the vision seat's table"
                ))
            })?;
        if flags.sets_limits() && !rule.takes_limits {
            return Err(at(&format!(
                "the {kind} projector plans an image from its file's own grid; \
                 --image-min-tokens and --image-max-tokens steer only the projectors whose \
                 size rule they bound"
            ))
            .into());
        }
        let default = (rule.default_limits)(&file).map_err(|e| at(&e))?;
        let limits = flags.limits_over(default)?;
        let (card, media) = vision::arch::open(&file, limits).map_err(|e| at(&e))?;
        let out_dim = (rule.out_dim)(&file).map_err(|e| at(&e))?;
        let cap = (rule.cap)(&file, limits).map_err(|e| at(&e))?;
        Ok(Projector {
            path: path.to_owned(),
            rule,
            card,
            media,
            out_dim,
            limits,
            cap,
        })
    }

    /// The projector of a checkpoint folder that holds its own Pixtral tower (Mistral 5's
    /// `params.json` and consolidated weights, `--mmproj <folder>` or the folder of `-m` itself):
    /// the projector type is `pixtral`'s, refused by name unless the seat takes it, and the folder's
    /// `params.json` read as the tower's hyperparameters. The image rule is mistral-common's
    /// ([`pixtral::mistral_common`]), which plans an image from its own grid (the longest side at
    /// most 1540 px), so a token limit steers nothing and is refused by name; the tower is sized for
    /// the largest image that rule allows.
    fn open_folder(path: &Path, flags: &Flags, takes: &[&str]) -> Result<Projector, GateError> {
        use pixtral::mistral_common as mc;
        let at = |e: &dyn Display| format!("--mmproj {}: {e}", path.display());
        let kind = pixtral::PROJECTOR_TYPE;
        if !takes.contains(&kind) {
            return Err(at(&format!(
                "a checkpoint folder holds the {kind} tower; this seat's text model takes {takes:?}"
            ))
            .into());
        }
        if flags.sets_limits() {
            return Err(at(&format!(
                "the {kind} tower of a checkpoint folder plans an image from mistral-common's own \
                 grid (the longest side at most {} px); --image-min-tokens and --image-max-tokens \
                 steer none",
                mc::MAX_SIZE
            ))
            .into());
        }
        let rule = rules()
            .iter()
            .find(|r| r.projector == kind)
            .ok_or_else(|| {
                at(&format!(
                    "projector type {kind:?} has no rule in the vision seat's table"
                ))
            })?;
        let hp = pixtral::consolidated::hparams_of(path).map_err(|e| at(&e))?;
        let (cols, rows) = mc::grid(mc::MAX_SIZE, mc::MAX_SIZE);
        let limits = TokenLimits::new(1, cols * rows).map_err(|e| at(&e))?;
        Ok(Projector {
            path: path.to_owned(),
            rule,
            card: pixtral::card::of(&hp, limits),
            media: Arc::new(mc::Media),
            out_dim: hp.out_dim,
            limits,
            cap: limits.max(),
        })
    }

    /// The projector seated on `seat`: the file, the model's image input, the cap, the card
    /// figure and the limits it was opened at ([`Projector::limits`]), which the tower is loaded
    /// at.
    fn seated(self, seat: EncoderSeat) -> Opened {
        Opened {
            path: self.path,
            projector: self.rule.projector,
            out_dim: self.out_dim,
            seat,
            media: self.media,
            cap: self.cap,
            card: self.card,
            limits: self.limits,
        }
    }

    /// The image input under the text model's own spelling of the projector's marks
    /// ([`MediaModel::respelled`]); a vocabulary that does not hold them is refused by name.
    fn respell(&mut self, token: &dyn Fn(u32) -> Option<String>) -> Result<(), GateError> {
        let spelled = self
            .media
            .respelled(token)
            .map_err(|e| format!("--mmproj {}: {e}", self.path.display()))?;
        if let Some(media) = spelled {
            self.media = media;
        }
        Ok(())
    }

    /// Why an image's rows would not stand where the text file places them ([`Rule::sequence_rows`]).
    fn rows_refused(&self, text: &TextFacts) -> Option<String> {
        let sections = text.imrope.filter(|_| self.rule.sequence_rows)?;
        Some(format!(
            "the text file places image rows by rope sections {sections:?}, and this engine places \
             the {} projector's rows at the sequence's own positions",
            self.rule.projector
        ))
    }

    /// The projector against the text model: every mismatch refused by name. `token` is the
    /// text model's vocabulary, an id's string.
    pub fn check_text(
        &self,
        text: &TextFacts,
        token: &dyn Fn(u32) -> Option<String>,
    ) -> Result<(), GateError> {
        let at = |e: &dyn Display| -> GateError {
            format!("--mmproj {}: {e}", self.path.display()).into()
        };
        if self.out_dim != text.n_embd {
            return Err(at(&format!(
                "the encoder's aligner rows are {} wide, the model's embedding is {}",
                self.out_dim, text.n_embd
            )));
        }
        for &(id, want) in self.rule.ids {
            match token(id) {
                Some(got) if got == want => {}
                got => {
                    return Err(at(&format!(
                        "the {} projector's image id {id} is {want:?}, and the model's \
                         vocabulary holds {}",
                        self.rule.projector,
                        got.map_or("no such token".to_owned(), |g| format!("{g:?}"))
                    )));
                }
            }
        }
        if let Some(want) = self.rule.text_rope
            && text.imrope != Some(want)
        {
            return Err(at(&format!(
                "the {} projector places image rows by IMROPE sections {want:?}, and the text \
                 model's rope is {}",
                self.rule.projector,
                text.imrope.map_or("not IMROPE".to_owned(), |s| format!(
                    "IMROPE sections {s:?}"
                ))
            )));
        }
        if let Some(why) = self.rows_refused(text) {
            return Err(at(&why));
        }
        match text.ple {
            PleImage::Absent => {}
            PleImage::NoKey => {
                return Err(at(&"the text model carries per-layer embeddings and no \
                    ple.image_token_id, which must be the projector's image token"));
            }
            PleImage::Id(id) => {
                let image = self.media.image_token().ok_or_else(|| {
                    at(&"the projector has no chat image token for ple.image_token_id")
                })?;
                if id != image {
                    return Err(at(&format!(
                        "the text model's ple.image_token_id is {id}, the projector's image token \
                         is {image}"
                    )));
                }
            }
        }
        Ok(())
    }
}

/// What `--mmproj` opened for a seat's plan: the encoder file held against the text model, where
/// its tower sits and the bytes the plan reserves for it.
#[derive(Clone)]
pub struct Opened {
    pub path: PathBuf,
    /// `clip.projector_type` of the opened projector (used by host-offload checks and loader).
    pub projector: &'static str,
    /// Width of one encoded image embedding row (the text model's `embedding_length`).
    pub out_dim: usize,
    pub seat: EncoderSeat,
    /// The model's image input, which the server renders and expands image parts by.
    pub media: SharedMedia,
    /// The most image tokens one image takes ([`Projector::cap`]).
    pub cap: usize,
    /// The tower's card figure: the plan's reserve on a stage-reserve seat, and what the tower's
    /// load in [`Resident::open`] is held to.
    pub card: CardBytes,
    /// The image-token limits the tower's activations are sized for ([`Projector::limits`]).
    pub limits: TokenLimits,
}

impl Opened {
    /// Clone this opened projector seated on host CPU (`seat=host-offload`, 0 B VRAM reserve).
    #[must_use]
    pub fn to_host(&self) -> Opened {
        Opened {
            seat: EncoderSeat::host(),
            ..self.clone()
        }
    }

    /// Clone this opened projector as adaptive on-demand (`seat=on-demand`, 0 B static VRAM
    /// reserve; targets the same GPU card transiently when live VRAM allows, else host CPU).
    #[must_use]
    pub fn to_on_demand(&self) -> Opened {
        Opened {
            seat: EncoderSeat::on_demand(self.seat.name.clone(), self.seat.ordinal),
            ..self.clone()
        }
    }

    /// Re-seat on `place`, preserving host-offload or on-demand policies.
    pub fn reseat(self, place: Place) -> Result<Opened, GateError> {
        match self.seat.mode {
            SeatMode::Host => Ok(self),
            SeatMode::OnDemand => {
                let target = encoder_seat(place, self.card.total())?;
                Ok(Opened {
                    seat: EncoderSeat::on_demand(target.name, target.ordinal),
                    ..self
                })
            }
            SeatMode::Gpu => {
                let seat = encoder_seat(place, self.card.total())?;
                Ok(Opened { seat, ..self })
            }
        }
    }
}

/// Resolve the initial [`EncoderSeat`] for a checked `projector` according to `flags` and `place`.
pub fn seat_for_flags(
    flags: &Flags,
    projector: &'static str,
    place: Place,
    bytes: u64,
) -> Result<EncoderSeat, GateError> {
    match flags.offload() {
        OffloadPolicy::Cpu => {
            if !vision::cpu::supports(projector) {
                return Err(format!(
                    "--no-mmproj-offload / --mmproj-offload cpu: projector type {projector:?} has \
                     no CPU host tower"
                )
                .into());
            }
            Ok(EncoderSeat::host())
        }
        OffloadPolicy::OnDemand => {
            if !vision::cpu::supports(projector) {
                return Err(format!(
                    "--mmproj-offload on-demand: projector type {projector:?} has no CPU fallback \
                     tower"
                )
                .into());
            }
            let target = encoder_seat(place, bytes)?;
            Ok(EncoderSeat::on_demand(target.name, target.ordinal))
        }
        OffloadPolicy::Auto | OffloadPolicy::Gpu => encoder_seat(place, bytes),
    }
}

/// The seat's encoder: `file`, the encoder file the seat resolved ([`Flags::encoder`]: `--mmproj`'s,
/// or the `--hf` repo's projector). `None`
/// serves no image, and a limit given then is refused by name (no image input to bound); else the
/// file opened ([`Projector::open`], its type one of `takes`, the limits from `flags`), held
/// against the text model (`text`, `token` — [`Projector::check_text`]) and seated for a plan on
/// `place` ([`seat_for_flags`]). Every check runs before a card is touched; whether a file stays
/// resident on GPU, uses on-demand GPU+CPU offload, or is dropped is the plan's question
/// ([`kept`]).
pub fn open_seat(
    flags: &Flags,
    file: Option<&Path>,
    place: Place,
    takes: &[&str],
    text: &TextFacts,
    token: &dyn Fn(u32) -> Option<String>,
) -> Result<Option<Opened>, GateError> {
    let Some(path) = file else {
        // `wanted` refuses a limit with neither `--mmproj` nor an `--hf` repo; a repo that holds
        // no projector leaves nothing to bound either.
        flags.wanted()?;
        if flags.sets_limits() {
            return Err(
                "--image-min-tokens/--image-max-tokens with no encoder file (no --mmproj, and \
                 no projector the --hf repo holds): no image input to bound"
                    .into(),
            );
        }
        return Ok(None);
    };
    let mut projector = Projector::open(path, flags, takes)?;
    // A projector nobody asked for by name (found beside the model or in its `--hf` repo) that the
    // text file cannot use leaves the text served, and says so.
    if !flags.named()?
        && let Some(why) = projector.rows_refused(text)
    {
        eprintln!("vision: images are off: {}: {why}", path.display());
        return Ok(None);
    }
    projector.respell(token)?;
    projector.check_text(text, token)?;
    let seat = seat_for_flags(
        flags,
        projector.rule.projector,
        place,
        projector.card.total(),
    )?;
    Ok(Some(projector.seated(seat)))
}

/// What a plan gives the text model, for comparing a plan with the encoder's reserve and without:
/// whether the model loads whole on a card, the experts a placed plan's cards hold, and the
/// context.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cost {
    pub whole: bool,
    pub card_experts: u64,
    pub ctx: u64,
}

impl Cost {
    /// A placed plan's: the experts its stage cards and tier cards hold, at `ctx` positions.
    #[must_use]
    pub fn of(plan: &model::placement::Plan<'_>, ctx: u64) -> Cost {
        Cost {
            whole: false,
            card_experts: plan.n_l.iter().sum::<u64>()
                + plan.tier_n_l.iter().flatten().sum::<u64>(),
            ctx,
        }
    }

    /// A load whole on one card, at `ctx` positions.
    #[must_use]
    pub fn whole(ctx: u64) -> Cost {
        Cost {
            whole: true,
            card_experts: 0,
            ctx,
        }
    }
}

/// Emit one deduplicated note when context-aware vision placement switches a tower to on-demand
/// GPU+CPU offload (0 B static VRAM reserve).
fn announce_auto_offload(v: &Opened, why: &str) {
    let msg = format!(
        "vision: auto-selected on-demand GPU+CPU offload for {} tower (saved {} MiB static VRAM; \
         GPU stage-reserve caused {why}; --mmproj-offload gpu|cpu or --no-mmproj to override)",
        v.projector,
        v.card.total() / (1024 * 1024)
    );
    static SAID_ON_DEMAND: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    if let Ok(mut said) = SAID_ON_DEMAND.lock()
        && !said.contains(&msg)
    {
        eprintln!("{msg}");
        said.push(msg);
    }
}

/// `vision` as the seat's plan keeps it.
///
/// * Explicit `--mmproj-offload cpu` / `--no-mmproj-offload` (`seat=host-offload`) or
///   `--mmproj-offload on-demand` (`seat=on-demand`) hold 0 B static VRAM reserve and stay as-is.
/// * Explicit `--mmproj-offload gpu` keeps the projector resident on GPU as-is.
/// * Under default `--mmproj-offload auto`:
///   - An auto-discovered projector (from `--hf` or beside `-m PATH`) stays resident on GPU when
///     free; if a GPU `stage-reserve` would cost context, card experts, whole-card fit, or fail
///     OOM and a CPU fallback tower exists (`vision::cpu::supports`), it automatically switches to
///     `seat=on-demand` (0 B static reserve: transient GPU when live VRAM permits, CPU fallback
///     when tight) if that makes the text plan free; otherwise it falls back to `seat=not-loaded`.
///   - An explicit `--mmproj` or token limit stays resident on GPU whenever the plan accepts it;
///     if the GPU `stage-reserve` causes the plan to refuse (e.g. large `--ctx` OOM) and
///     `seat=on-demand` lets the plan succeed, it automatically switches to `seat=on-demand`
///     instead of failing.
pub fn kept(
    vision: Option<Opened>,
    flags: &Flags,
    cost: impl Fn(Option<&Opened>) -> Result<Cost, GateError>,
) -> Result<Option<Opened>, GateError> {
    let Some(v) = vision else {
        return Ok(None);
    };
    if v.seat.is_zero_reserve() || flags.offload() == OffloadPolicy::Gpu {
        return Ok(Some(v));
    }
    if flags.named()? {
        if v.seat.reserve.is_some() && vision::cpu::supports(v.projector) && cost(Some(&v)).is_err()
        {
            let on_demand = v.to_on_demand();
            if cost(Some(&on_demand)).is_ok() {
                announce_auto_offload(&v, "plan-refused");
                return Ok(Some(on_demand));
            }
        }
        return Ok(Some(v));
    }
    let without = cost(None)?;
    let Some(costs) = cost_of(without, cost(Some(&v)).map_err(|e| e.to_string())) else {
        return Ok(Some(v));
    };
    if v.seat.reserve.is_some() && vision::cpu::supports(v.projector) {
        let on_demand = v.to_on_demand();
        if cost_of(without, cost(Some(&on_demand)).map_err(|e| e.to_string())).is_none() {
            let why = match &costs {
                Costs::Plan { .. } => "plan-cost",
                Costs::Whole => "whole-load",
                Costs::Refused(_) => "plan-refused",
            };
            announce_auto_offload(&v, why);
            return Ok(Some(on_demand));
        }
    }
    let line = not_loaded(&v, &costs).line();
    // A seat plans a placement more than once (its offer, then the load): one record per verdict.
    static SAID: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let mut said = SAID
        .lock()
        .map_err(|_| "the vision_seat record's lock is poisoned")?;
    if !said.contains(&line) {
        eprintln!("{line}");
        eprintln!(
            "vision: images are off: the auto-discovered projector would cost the plan what the record above \
             says; --mmproj {} loads it anyway",
            v.path.display()
        );
        said.push(line);
    }
    Ok(None)
}

/// What a load that has no prompt pass (`why`) does with the encoder `v`, whose rows a pass stages: one
/// nobody named goes, with a line; one named by `flags` is refused with what gives the pass its room,
/// `others` first (what the seat can give up besides, each a clause).
pub fn without_a_pass(
    v: &Opened,
    flags: &Flags,
    why: &str,
    others: &[&str],
) -> Result<(), GateError> {
    let path = v.path.display();
    if !flags.named()? {
        eprintln!(
            "vision: images are off: {path}: an image needs the prompt pass, and this load steps its prompt: {why}; \
             --mmproj {path} asks for it"
        );
        return Ok(());
    }
    let off_card = if v.seat.reserve.is_some() && vision::cpu::supports(v.projector) {
        ", --mmproj-offload on-demand"
    } else {
        ""
    };
    let none = if flags.mmproj()?.is_some() {
        "no --mmproj"
    } else {
        "--no-mmproj and no --image-*-tokens"
    };
    Err(format!(
        "--mmproj: an image needs the prompt pass, and this load steps its prompt: {why}; give up one of: {}{none}{off_card}",
        others.iter().map(|o| format!("{o}, ")).collect::<String>()
    )
    .into())
}

/// What the encoder's reserve costs the text model.
#[derive(Debug, PartialEq, Eq)]
enum Costs {
    /// The card experts and the context positions the plan gives up.
    Plan { experts: u64, ctx: u64 },
    /// The load that fits whole on one card is placed instead.
    Whole,
    /// The plan refuses the reserve, for this reason.
    Refused(String),
}

/// What the encoder's reserve costs the text model, `with` it against `without` it; `None` when
/// it costs nothing.
fn cost_of(without: Cost, with: Result<Cost, String>) -> Option<Costs> {
    match with {
        Ok(with) if with == without => None,
        Ok(with) if with.whole != without.whole => Some(Costs::Whole),
        Ok(with) => Some(Costs::Plan {
            experts: without.card_experts.saturating_sub(with.card_experts),
            ctx: without.ctx.saturating_sub(with.ctx),
        }),
        Err(e) => Some(Costs::Refused(e)),
    }
}

/// Execution mode for a seated vision tower.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SeatMode {
    /// Resident on GPU (`off-plan` when `reserve.is_none()`, `stage-reserve` when `reserve.is_some()`).
    #[default]
    Gpu,
    /// Zero static GPU reserve: probes live free VRAM on `ordinal` per image request, loads the
    /// GPU tower transiently and frees it right after encoding when headroom allows, or falls back
    /// seamlessly to the pure-Rust CPU tower when VRAM is tight.
    OnDemand,
    /// Always runs on host CPU (`seat=host-offload`, 0 B GPU VRAM).
    Host,
}

/// Where the image encoder sits under `--mmproj`: on a card this process holds that the
/// placement's plan leaves off it (at no cost to the plan), on the stage card as a named reserve
/// the plan's fit counts ([`model::placement::Card::reserves`]), on-demand with 0 B static reserve
/// (`SeatMode::OnDemand`), or always on the host CPU (`SeatMode::Host`, 0 B VRAM).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncoderSeat {
    /// The target GPU card's name as the placement's plan gives it, or `"host"` for CPU offload.
    pub name: String,
    /// The target GPU card's CUDA ordinal in this process (unused when `mode == SeatMode::Host`).
    pub ordinal: u32,
    /// The bytes the plan reserves on the stage card — the tower's card figure
    /// ([`CardBytes::total`]), the one its load holds itself to; `None` off-plan, on-demand, or on
    /// host CPU.
    pub reserve: Option<u64>,
    /// Resident GPU, adaptive on-demand GPU+CPU, or host CPU offload.
    pub mode: SeatMode,
}

impl EncoderSeat {
    /// A seat on host CPU using zero GPU VRAM.
    #[must_use]
    pub fn host() -> EncoderSeat {
        EncoderSeat {
            name: "host".to_owned(),
            ordinal: 0,
            reserve: None,
            mode: SeatMode::Host,
        }
    }

    /// An adaptive on-demand seat targeting `(name, ordinal)` with 0 B static VRAM reserve.
    #[must_use]
    pub fn on_demand(name: impl Into<String>, ordinal: u32) -> EncoderSeat {
        EncoderSeat {
            name: name.into(),
            ordinal,
            reserve: None,
            mode: SeatMode::OnDemand,
        }
    }

    /// Whether the tower always runs on host CPU (`seat=host-offload`).
    #[must_use]
    pub fn is_host(&self) -> bool {
        self.mode == SeatMode::Host
    }

    /// Whether the tower runs on-demand (`seat=on-demand`).
    #[must_use]
    pub fn is_on_demand(&self) -> bool {
        self.mode == SeatMode::OnDemand
    }

    /// Whether the tower takes zero static VRAM reserve (`OnDemand` or `Host`).
    #[must_use]
    pub fn is_zero_reserve(&self) -> bool {
        self.mode != SeatMode::Gpu
    }

    /// The `seat` word of the `vision` / `vision_seat` record.
    #[must_use]
    pub fn word(&self) -> &'static str {
        match self.mode {
            SeatMode::Host => "host-offload",
            SeatMode::OnDemand => "on-demand",
            SeatMode::Gpu if self.reserve.is_some() => "stage-reserve",
            SeatMode::Gpu => "off-plan",
        }
    }
}

/// The tower's seat under `place` for a tower of `bytes` on its card: the census resolved against
/// the placement, then [`seat_of`].
pub fn encoder_seat(place: Place, bytes: u64) -> Result<EncoderSeat, GateError> {
    // The aliases' specs name this workstation's cards with no device; the census resolution is
    // what makes the plan's cards mean the cards this process holds.
    let specs = place.on_host()?.card_specs()?;
    let census = bloomery_gpu::census()?;
    seat_of(&census, &specs, place.name(), bytes)
}

/// The seat for a tower of `bytes` among `census`, the cards this process sees, given `plan`, the
/// cards the placement `place` uses, the stage card first: the off-plan card of the fewest bytes —
/// several tie to the lower ordinal — else the stage card with `bytes` as its reserve.
pub fn seat_of(
    census: &[DeviceInfo],
    plan: &[CardSpec],
    place: &str,
    bytes: u64,
) -> Result<EncoderSeat, GateError> {
    let on_plan = |uuid: &[u8; 16]| {
        plan.iter()
            .filter_map(|c| c.device)
            .any(|d| &d.uuid == uuid)
    };
    if let Some(d) = census
        .iter()
        .filter(|d| !on_plan(&d.uuid))
        .min_by_key(|d| (d.total_bytes, d.ordinal))
    {
        return Ok(EncoderSeat {
            name: d.name.clone(),
            ordinal: d.ordinal,
            reserve: None,
            mode: SeatMode::Gpu,
        });
    }
    let spec = plan.first().ok_or("--place names no stage card")?;
    let device = spec
        .device
        .ok_or_else(|| format!("--place {place}: the stage card was not resolved to a device"))?;
    Ok(EncoderSeat {
        name: spec.name.to_string(),
        ordinal: device.ordinal,
        reserve: Some(bytes),
        mode: SeatMode::Gpu,
    })
}

/// Runs `work` — tower calls, which leave the tower's card bound to the engine thread — then binds
/// `model` (the model's own context) back, whether or not `work` succeeded, so every body call
/// after it runs with the model's card bound.
pub fn on_encoder_card<T>(
    model: &CudaContext,
    work: impl FnOnce() -> Result<T, GateError>,
) -> Result<T, GateError> {
    let out = work();
    // An allocation lands in the thread's current context (cuda-core's DeviceBuffer), not in its
    // stream's: the body's would land on the tower's card.
    model
        .bind_to_thread()
        .map_err(|e| format!("binding the model's card back after the tower: {e}"))?;
    out
}

/// The tower of the checkpoint folder `at.path` (Mistral 5's consolidated weights) loaded on its
/// seat's card as [`open_tower`] loads a file's, with the row of the text model's own embedding of
/// the id that closes an image's span (`[IMG_END]`), which the folder's table holds.
#[cfg(feature = "vision")]
#[allow(
    clippy::type_complexity,
    reason = "the one place the three parts come back together"
)]
fn open_folder_tower(
    model: &CudaContext,
    at: &Opened,
) -> Result<
    (
        Arc<cuda_core::CudaStream>,
        Box<dyn bloomery_gpu_vision::Tower>,
        Arc<[u16]>,
    ),
    GateError,
> {
    let on = |e: &dyn Display| format!("--mmproj {}: {e}", at.path.display());
    let hp = pixtral::consolidated::hparams_of(&at.path).map_err(|e| on(&e))?;
    let src = pixtral::consolidated::Consolidated::open(&at.path, &hp).map_err(|e| on(&e))?;
    let close: Arc<[u16]> = src.img_end().map_err(|e| on(&e))?.into();
    let ordinal = usize::try_from(at.seat.ordinal)
        .map_err(|_| on(&format!("the card's ordinal {}", at.seat.ordinal)))?;
    let (stream, tower) = on_encoder_card(model, || {
        let (ctx, stream) = bloomery_gpu::capsync::fresh_stream(ordinal)
            .map_err(|e| on(&format!("the card {}: {e}", at.seat.name)))?;
        let tower: Box<dyn bloomery_gpu_vision::Tower> = Box::new(
            bloomery_gpu_vision::pixtral::Encoder::load_from(&ctx, &stream, hp, &src, at.limits)
                .map_err(|e| on(&e))?,
        );
        let loaded = tower.weight_bytes() + tower.scratch_bytes();
        if loaded != at.card.total() {
            return Err(on(&format!(
                "the tower holds {} B of weights and {} B of activations, {loaded} B; the plan \
                 reserved {} B for it",
                tower.weight_bytes(),
                tower.scratch_bytes(),
                at.card.total()
            ))
            .into());
        }
        Ok((stream, tower))
    })?;
    Ok((stream, tower, close))
}

/// The tower of `at`'s file loaded on its seat's card, with the stream its readbacks run on
/// ([`span_rows`]): the card bound for the load and the model's context (`model`) bound back
/// ([`on_encoder_card`]), refused by name when the load's weight and activation bytes are not the
/// card figure the plan reserved.
#[cfg(feature = "vision")]
fn open_tower(
    model: &CudaContext,
    at: &Opened,
) -> Result<
    (
        Arc<cuda_core::CudaStream>,
        Box<dyn bloomery_gpu_vision::Tower>,
    ),
    GateError,
> {
    let on = |e: &dyn Display| format!("--mmproj {}: {e}", at.path.display());
    let file = Gguf::open(&at.path).map_err(|e| on(&e))?;
    let ordinal = usize::try_from(at.seat.ordinal)
        .map_err(|_| on(&format!("the card's ordinal {}", at.seat.ordinal)))?;
    on_encoder_card(model, || {
        let (ctx, stream) = bloomery_gpu::capsync::fresh_stream(ordinal)
            .map_err(|e| on(&format!("the card {}: {e}", at.seat.name)))?;
        let tower =
            bloomery_gpu_vision::open(&ctx, &stream, &file, at.limits).map_err(|e| on(&e))?;
        let loaded = tower.weight_bytes() + tower.scratch_bytes();
        if loaded != at.card.total() {
            return Err(on(&format!(
                "the tower holds {} B of weights and {} B of activations, {loaded} B; the plan \
                 reserved {} B for it",
                tower.weight_bytes(),
                tower.scratch_bytes(),
                at.card.total()
            ))
            .into());
        }
        Ok((stream, tower))
    })
}

/// One image of a media call: where its span starts in the call's ids, the encoder input the
/// tower reads, and the positions its span takes (what the model's prepare said). A reader that
/// encodes one grid takes [`EncoderInput::grid`]; a tile group is refused by name there.
#[derive(Clone, Copy, Debug)]
pub struct Image<'a> {
    pub at: usize,
    pub input: &'a EncoderInput,
    pub span_len: usize,
}

impl<'a> Image<'a> {
    /// The image whose span starts at `at` in the call's ids, as its model's prepare made it.
    #[must_use]
    pub fn of(at: usize, prepared: &'a Prepared) -> Image<'a> {
        Image {
            at,
            input: &prepared.input,
            span_len: prepared.span_len,
        }
    }
}

/// A media call's spans in one pair of buffers: the rows (`width` bf16 values a position), the
/// kind of each position, and each span's ranges of them.
#[derive(Debug, PartialEq, Eq)]
pub struct SpanRows<K> {
    pub rows: Vec<u16>,
    pub kinds: Vec<K>,
    pub ats: Vec<SpanAt>,
}

impl<K> SpanRows<K> {
    /// The call's spans as [`MediaSpan`]s, each borrowing its own values of [`SpanRows::rows`]: a
    /// body whose media call takes nothing beside a span's positions and rows.
    #[must_use]
    pub fn media_spans(&self) -> Vec<MediaSpan<'_>> {
        self.ats
            .iter()
            .map(|a| MediaSpan {
                at: a.positions.clone(),
                rows: &self.rows[a.rows.clone()],
            })
            .collect()
    }

    /// [`SpanRows::media_spans`] with each span's token grid, the `(nx, ny)` its own image's plan
    /// gave it ([`SpanAt::grid`]): a body that shifts its rotation table by each image's grid. A
    /// grid holds `nx · ny` positions only for a span that is its cells ([`merged_cells`]); a span
    /// with rows around them (V4.1's delimiters) fails `ImageSpan::check`.
    #[must_use]
    pub fn image_spans(&self) -> Vec<ImageSpan<'_>> {
        self.media_spans()
            .into_iter()
            .zip(&self.ats)
            .map(|(span, a)| ImageSpan {
                span,
                shape: ImageShape::Grid(a.grid.0, a.grid.1),
            })
            .collect()
    }
}

/// One span's ranges: its positions in the call's ids, its values of [`SpanRows::rows`] and its
/// entries of [`SpanRows::kinds`], and its image's token grid.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpanAt {
    pub positions: Range<usize>,
    pub rows: Range<usize>,
    pub kinds: Range<usize>,
    /// `(nx, ny)` of the image's plan: tokens along a line and lines
    /// (`vision::GridPlan::span_grid` holds the order), recorded where the span is made, from the
    /// image the span is of.
    pub grid: (usize, usize),
}

/// [`SpanRows`] of `images`, encoded on `tower` in order and read back on `stream`, the stream the
/// tower was opened with ([`span_rows_of`] holds the rules).
#[cfg(feature = "vision")]
fn span_rows<'a, T: bloomery_gpu_vision::Tower + ?Sized, K>(
    tower: &mut T,
    stream: &Arc<cuda_core::CudaStream>,
    images: impl IntoIterator<Item = Image<'a>>,
    (width, kept): (usize, Kept),
    splice: impl FnMut(&[u16], &Patches) -> Result<(Vec<u16>, Vec<K>), GateError>,
) -> Result<SpanRows<K>, GateError> {
    span_rows_by(
        images,
        width,
        kept,
        |patches| {
            let encoded = tower.encode(patches).map_err(|e| e.to_string())?;
            bloomery_gpu::to_host(stream, encoded.rows.buf()).map_err(|e| e.to_string())
        },
        splice,
    )
}

/// Load a CPU host vision tower in host RAM (0 B GPU VRAM).
#[cfg(feature = "vision")]
#[allow(
    clippy::type_complexity,
    reason = "host tower plus optional closing embedding row for folder checkpoints"
)]
fn open_host_tower(
    at: &Opened,
) -> Result<(Box<dyn vision::cpu::HostTower>, Option<Arc<[u16]>>), GateError> {
    let on = |e: &dyn Display| format!("--mmproj {}: {e}", at.path.display());
    if at.path.is_dir() {
        let hp = pixtral::consolidated::hparams_of(&at.path).map_err(|e| on(&e))?;
        let src = pixtral::consolidated::Consolidated::open(&at.path, &hp).map_err(|e| on(&e))?;
        let close: Arc<[u16]> = src.img_end().map_err(|e| on(&e))?.into();
        let tower: Box<dyn vision::cpu::HostTower> = Box::new(
            vision::cpu::pixtral::Encoder::load_from(hp, &src, at.limits).map_err(|e| on(&e))?,
        );
        return Ok((tower, Some(close)));
    }
    let file = Gguf::open(&at.path).map_err(|e| on(&e))?;
    let tower: Box<dyn vision::cpu::HostTower> = match at.projector {
        qwen3vl::PROJECTOR_TYPE => {
            Box::new(vision::cpu::qwen3vl::Encoder::load(&file, at.limits).map_err(|e| on(&e))?)
        }
        pixtral::PROJECTOR_TYPE => {
            Box::new(vision::cpu::pixtral::Encoder::load(&file, at.limits).map_err(|e| on(&e))?)
        }
        glm5v::PROJECTOR_TYPE => {
            Box::new(vision::cpu::glm5v::Encoder::load(&file, at.limits.max()).map_err(|e| on(&e))?)
        }
        deepseek41v::PROJECTOR_TYPE => {
            Box::new(vision::cpu::deepseek41v::Encoder::load(&file).map_err(|e| on(&e))?)
        }
        hy4v::PROJECTOR_TYPE => {
            Box::new(vision::cpu::hy4v::Encoder::load(&file, at.limits).map_err(|e| on(&e))?)
        }
        inkling2v::PROJECTOR_TYPE => {
            Box::new(vision::cpu::inkling2v::Encoder::load(&file, at.limits).map_err(|e| on(&e))?)
        }
        minicpmv::PROJECTOR_TYPE => Box::new(
            vision::cpu::minicpmv::Encoder::load(
                &file,
                at.limits.max() * MINICPM_PATCHES_PER_TOKEN,
            )
            .map_err(|e| on(&e))?,
        ),
        gemma4v::PROJECTOR_TYPE => {
            Box::new(vision::cpu::gemma4v::Encoder::load(&file, at.limits).map_err(|e| on(&e))?)
        }
        other => {
            return Err(on(&format!("projector type {other:?} has no CPU host tower")).into());
        }
    };
    Ok((tower, None))
}

/// Safety margin kept free on the GPU when deciding whether an on-demand tower can load
/// transiently onto the card without risking OOM (512 MiB).
#[cfg(feature = "vision")]
const ON_DEMAND_MARGIN: u64 = 512 * 1024 * 1024;

/// Query live free VRAM on CUDA `ordinal`, honoring `BLOOMERY_CARD_BUDGET` when set, and rebind
/// `model` before returning.
#[cfg(feature = "vision")]
fn live_free_vram(model: &CudaContext, ordinal: usize) -> Result<u64, GateError> {
    on_encoder_card(model, || {
        let (_ctx, _stream) = bloomery_gpu::capsync::fresh_stream(ordinal)
            .map_err(|e| format!("probing free VRAM on card {ordinal}: {e}"))?;
        let (free, total) = bloomery_gpu::current_card_mem_info()
            .map_err(|e| format!("cuMemGetInfo on card {ordinal}: {e}"))?;
        let used = (total as u64).saturating_sub(free as u64);
        let mut avail = free as u64;
        if let Ok(levers) = bloomery_levers::Levers::from_env() {
            let budget = match levers.card_budget() {
                bloomery_levers::CardBudget::Every(b) => Some(b),
                bloomery_levers::CardBudget::Per(per) => u32::try_from(ordinal)
                    .ok()
                    .and_then(|o| per.iter().find(|&&(ord, _)| ord == o).map(|&(_, b)| b)),
                bloomery_levers::CardBudget::Unset | bloomery_levers::CardBudget::Shares(_) => None,
            };
            if let Some(budget) = budget {
                avail = avail.min(budget.saturating_sub(used));
            }
        }
        Ok(avail)
    })
}

/// Encode every patch grid in `patches` on a transient GPU tower loaded onto `at.seat.ordinal`,
/// dropping the GPU tower and stream immediately before returning so 100% of VRAM is freed.
#[cfg(feature = "vision")]
fn encode_patches_transient_gpu(
    model: &CudaContext,
    at: &Opened,
    patches: &[&Patches],
) -> Result<Vec<Vec<u16>>, GateError> {
    let (stream, mut tower) = if at.path.is_dir() {
        let (stream, tower, _close) = open_folder_tower(model, at)?;
        (stream, tower)
    } else {
        open_tower(model, at)?
    };
    let out = on_encoder_card(model, || {
        let mut results = Vec::with_capacity(patches.len());
        for p in patches {
            let encoded = tower.encode(p).map_err(|e| e.to_string())?;
            let host =
                bloomery_gpu::to_host(&stream, encoded.rows.buf()).map_err(|e| e.to_string())?;
            results.push(host);
        }
        Ok(results)
    });
    drop(tower);
    drop(stream);
    out
}

/// Encode a MiniCPM-V tile `group` on a transient GPU tower loaded onto `at.seat.ordinal`,
/// dropping the GPU tower and stream immediately before returning so 100% of VRAM is freed.
#[cfg(feature = "vision")]
fn encode_group_transient_gpu(
    model: &CudaContext,
    at: &Opened,
    group: &Group,
) -> Result<(Vec<u16>, Canvas), GateError> {
    let (stream, mut tower) = open_tower(model, at)?;
    let out = on_encoder_card(model, || group_rows(&mut *tower, &stream, group));
    drop(tower);
    drop(stream);
    out
}

#[cfg(feature = "vision")]
enum TowerBackend {
    Gpu {
        tower: Box<dyn bloomery_gpu_vision::Tower>,
        stream: Arc<cuda_core::CudaStream>,
    },
    OnDemand {
        at: Opened,
        host: Option<Box<dyn vision::cpu::HostTower>>,
    },
    Host {
        tower: Box<dyn vision::cpu::HostTower>,
    },
}

#[cfg(feature = "vision")]
impl TowerBackend {
    fn out_dim(&self) -> usize {
        match self {
            Self::Gpu { tower, .. } => tower.out_dim(),
            Self::OnDemand { at, .. } => at.out_dim,
            Self::Host { tower } => tower.out_dim(),
        }
    }
    fn weight_bytes(&self) -> u64 {
        match self {
            Self::Gpu { tower, .. } => tower.weight_bytes(),
            Self::OnDemand { .. } => 0,
            Self::Host { tower } => tower.weight_bytes(),
        }
    }
    fn scratch_bytes(&self) -> u64 {
        match self {
            Self::Gpu { tower, .. } => tower.scratch_bytes(),
            Self::OnDemand { .. } => 0,
            Self::Host { tower } => tower.scratch_bytes(),
        }
    }
}

/// A serve seat's resident image encoder under `--mmproj`: the tower on the card, on-demand
/// GPU+CPU, or host CPU as the plan seated it ([`Resident::open`]), the width of a row (the text
/// model's embedding, which the tower writes) and the model's image input the server renders and
/// expands image parts by. What a seat adds is its model's splice of one image's rows.
#[cfg(feature = "vision")]
pub struct Resident {
    backend: TowerBackend,
    n_embd: usize,
    media: SharedMedia,
    /// The row an image's span closes on, for a tower of a checkpoint folder
    /// ([`Resident::encode_closed`]); `None` for a file's.
    close: Option<Arc<[u16]>>,
}

#[cfg(feature = "vision")]
impl Resident {
    /// The tower of `at`'s file opened on its seat (`Gpu`, `OnDemand`, or `Host`); when loaded
    /// resident on GPU, the model's context (`model`) is bound back and the load's bytes are held
    /// to the plan's card figure. `SeatMode::OnDemand` holds 0 B on GPU and loads lazily only when
    /// an image request arrives.
    pub fn open(model: &CudaContext, at: &Opened) -> Result<Resident, GateError> {
        let (backend, close) = match at.seat.mode {
            SeatMode::Host => {
                let (tower, close) = open_host_tower(at)?;
                (TowerBackend::Host { tower }, close)
            }
            SeatMode::OnDemand => {
                let close = if at.path.is_dir() {
                    let on = |e: &dyn Display| format!("--mmproj {}: {e}", at.path.display());
                    let hp = pixtral::consolidated::hparams_of(&at.path).map_err(|e| on(&e))?;
                    let src = pixtral::consolidated::Consolidated::open(&at.path, &hp)
                        .map_err(|e| on(&e))?;
                    Some(src.img_end().map_err(|e| on(&e))?.into())
                } else {
                    None
                };
                (
                    TowerBackend::OnDemand {
                        at: at.clone(),
                        host: None,
                    },
                    close,
                )
            }
            SeatMode::Gpu if at.path.is_dir() => {
                let (stream, tower, close) = open_folder_tower(model, at)?;
                (TowerBackend::Gpu { tower, stream }, Some(close))
            }
            SeatMode::Gpu => {
                let (stream, tower) = open_tower(model, at)?;
                (TowerBackend::Gpu { tower, stream }, None)
            }
        };
        Ok(Resident {
            n_embd: backend.out_dim(),
            backend,
            media: at.media.clone(),
            close,
        })
    }

    /// The `vision` record of the load that began at `started`: the card (or `host`), which seat
    /// it is, the tower's resident bytes, where its activations live and the most image tokens one
    /// image takes.
    pub fn announce(&self, at: &Opened, home: ScratchHome, started: std::time::Instant) {
        let home = match at.seat.mode {
            SeatMode::Host => ScratchHome::Host,
            SeatMode::OnDemand => ScratchHome::OnDemand,
            SeatMode::Gpu => home,
        };
        record(
            &at.seat,
            (self.backend.weight_bytes(), self.backend.scratch_bytes()),
            home,
            at.cap,
            started.elapsed().as_secs_f64(),
        )
        .eprint();
    }

    /// The model's image input.
    #[must_use]
    pub fn media(&self) -> SharedMedia {
        self.media.clone()
    }

    /// The model's image input, borrowed.
    #[must_use]
    pub fn media_ref(&self) -> &dyn MediaModel {
        &*self.media
    }

    /// The width of a row.
    #[must_use]
    pub fn n_embd(&self) -> usize {
        self.n_embd
    }

    /// Run `images` through the active backend (resident GPU, adaptive on-demand GPU+CPU, or host
    /// CPU directly).
    fn run_span_rows<'a, K>(
        &mut self,
        model: &CudaContext,
        images: impl IntoIterator<Item = Image<'a>>,
        kept: Kept,
        splice: impl FnMut(&[u16], &Patches) -> Result<(Vec<u16>, Vec<K>), GateError>,
    ) -> Result<SpanRows<K>, GateError> {
        let width = self.n_embd;
        match &mut self.backend {
            TowerBackend::Gpu { tower, stream } => on_encoder_card(model, || {
                span_rows(&mut **tower, stream, images, (width, kept), splice)
            }),
            TowerBackend::Host { tower } => span_rows_by(
                images,
                width,
                kept,
                |patches| tower.encode(patches).map_err(|e| e.to_string()),
                splice,
            ),
            TowerBackend::OnDemand { at, host } => {
                let images_vec: Vec<Image<'a>> = images.into_iter().collect();
                let grids: Vec<&Patches> = images_vec
                    .iter()
                    .map(|img| {
                        img.input
                            .grid()
                            .map_err(|e| GateError::from(format!("the image at {}: {e}", img.at)))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let need = at.card.total().saturating_add(ON_DEMAND_MARGIN);
                let ordinal = usize::try_from(at.seat.ordinal).unwrap_or(0);
                let avail = live_free_vram(model, ordinal).unwrap_or(0);
                if avail >= need {
                    let t0 = std::time::Instant::now();
                    match encode_patches_transient_gpu(model, at, &grids) {
                        Ok(rows_list) => {
                            eprintln!(
                                "vision: on-demand GPU encode on {} ({:.0} ms, {} MiB freed; \
                                 free was {} MiB)",
                                at.seat.name,
                                t0.elapsed().as_secs_f64() * 1000.0,
                                at.card.total() / (1024 * 1024),
                                avail / (1024 * 1024)
                            );
                            let mut iter = rows_list.into_iter();
                            return span_rows_by(
                                images_vec,
                                width,
                                kept,
                                |_| {
                                    iter.next().ok_or_else(|| {
                                        "internal: missing transient GPU image result".to_owned()
                                    })
                                },
                                splice,
                            );
                        }
                        Err(err) => {
                            eprintln!(
                                "vision: on-demand GPU encode failed ({err}); falling back to \
                                 host CPU"
                            );
                        }
                    }
                }
                let t0 = std::time::Instant::now();
                let tower = match host.as_mut() {
                    Some(t) => t,
                    None => {
                        let (t, _) = open_host_tower(at)?;
                        host.insert(t)
                    }
                };
                let out = span_rows_by(
                    images_vec,
                    width,
                    kept,
                    |patches| tower.encode(patches).map_err(|e| e.to_string()),
                    splice,
                )?;
                eprintln!(
                    "vision: on-demand CPU fallback ({:.0} ms; GPU free {} MiB < need {} MiB)",
                    t0.elapsed().as_secs_f64() * 1000.0,
                    avail / (1024 * 1024),
                    need / (1024 * 1024)
                );
                Ok(out)
            }
        }
    }

    /// Step (e) of a seat's media call: `images` encoded and read back as the rows the prompt call
    /// splices — with the seat's own `splice` (what its spans add around the cells' rows, and the
    /// kind of each position). For GPU towers, the tower's card is bound for the calls and `model`
    /// is bound back after them ([`on_encoder_card`]). The prompt call over them is
    /// [`Encoded::prompt`].
    pub fn encode_with<'a, K>(
        &mut self,
        model: &CudaContext,
        images: impl IntoIterator<Item = Image<'a>>,
        splice: impl FnMut(&[u16], &Patches) -> Result<(Vec<u16>, Vec<K>), GateError>,
    ) -> Result<Encoded<K>, GateError> {
        let rows = self.run_span_rows(model, images, Kept::Cells, splice)?;
        Ok(Encoded { rows })
    }

    /// [`Resident::encode_with`] of a tower that writes each span whole ([`Kept::Span`]): the
    /// rows as the tower wrote them, one position a row of the image's span, nothing around them.
    pub fn encode_whole<'a>(
        &mut self,
        model: &CudaContext,
        images: impl IntoIterator<Item = Image<'a>>,
    ) -> Result<Encoded, GateError> {
        let width = self.n_embd;
        let rows = self.run_span_rows(model, images, Kept::Span, |rows, _| {
            Ok((rows.to_vec(), vec![(); rows.len() / width]))
        })?;
        Ok(Encoded { rows })
    }

    /// [`Resident::encode_with`] of a tower that writes its span but the last position
    /// ([`Kept::Closed`]) and a closing row of the text model's own, the one a checkpoint folder's
    /// tower carries ([`open_folder_tower`]): each image's rows as the tower wrote them, then the
    /// closing row, one position a row of the image's span. Refused by name for a tower of a file,
    /// which has no closing row.
    pub fn encode_closed<'a>(
        &mut self,
        model: &CudaContext,
        images: impl IntoIterator<Item = Image<'a>>,
    ) -> Result<Encoded, GateError> {
        let close = self.close.clone().ok_or(
            "the encoder has no closing row: only the tower of a checkpoint folder closes its span \
             on the text model's own row",
        )?;
        let width = self.n_embd;
        let rows = self.run_span_rows(model, images, Kept::Closed, |rows, _| {
            let mut all = Vec::with_capacity(rows.len() + close.len());
            all.extend_from_slice(rows);
            all.extend_from_slice(&close);
            let positions = all.len() / width;
            Ok((all, vec![(); positions]))
        })?;
        Ok(Encoded { rows })
    }

    /// [`Resident::encode_with`] of a merger tower's span: [`merged_cells`] (one row a cell of
    /// each grid, the ids carry the delimiters).
    pub fn encode<'a>(
        &mut self,
        model: &CudaContext,
        images: impl IntoIterator<Item = Image<'a>>,
    ) -> Result<Encoded, GateError> {
        self.encode_with(model, images, merged_cells)
    }

    /// The rows of one image group ([`group_rows`]) with the tower's card bound for the calls and
    /// `model`, the context the seat's body runs on, bound back after them
    /// ([`on_encoder_card`]): the span's rows and the canvas that places them, which the seat's
    /// `ImageSpan` takes as its shape ([`ImageShape::Canvas`]).
    pub fn group_rows(
        &mut self,
        model: &CudaContext,
        group: &Group,
    ) -> Result<(Vec<u16>, Canvas), GateError> {
        match &mut self.backend {
            TowerBackend::Gpu { tower, stream } => {
                on_encoder_card(model, || group_rows(&mut **tower, stream, group))
            }
            TowerBackend::Host { tower } => {
                let (width, separators) =
                    (tower.out_dim(), tower.separators().map(<[f32]>::to_vec));
                group_rows_of(group, width, separators.as_deref(), |patches| {
                    tower.encode(patches).map_err(|e| e.to_string())
                })
            }
            TowerBackend::OnDemand { at, host } => {
                let need = at.card.total().saturating_add(ON_DEMAND_MARGIN);
                let ordinal = usize::try_from(at.seat.ordinal).unwrap_or(0);
                let avail = live_free_vram(model, ordinal).unwrap_or(0);
                if avail >= need {
                    let t0 = std::time::Instant::now();
                    match encode_group_transient_gpu(model, at, group) {
                        Ok(out) => {
                            eprintln!(
                                "vision: on-demand GPU group encode on {} ({:.0} ms, {} MiB \
                                 freed; free was {} MiB)",
                                at.seat.name,
                                t0.elapsed().as_secs_f64() * 1000.0,
                                at.card.total() / (1024 * 1024),
                                avail / (1024 * 1024)
                            );
                            return Ok(out);
                        }
                        Err(err) => {
                            eprintln!(
                                "vision: on-demand GPU group encode failed ({err}); falling back \
                                 to host CPU"
                            );
                        }
                    }
                }
                let t0 = std::time::Instant::now();
                let tower = match host.as_mut() {
                    Some(t) => t,
                    None => {
                        let (t, _) = open_host_tower(at)?;
                        host.insert(t)
                    }
                };
                let (width, separators) =
                    (tower.out_dim(), tower.separators().map(<[f32]>::to_vec));
                let out = group_rows_of(group, width, separators.as_deref(), |patches| {
                    tower.encode(patches).map_err(|e| e.to_string())
                })?;
                eprintln!(
                    "vision: on-demand CPU group fallback ({:.0} ms; GPU free {} MiB < need {} \
                     MiB)",
                    t0.elapsed().as_secs_f64() * 1000.0,
                    avail / (1024 * 1024),
                    need / (1024 * 1024)
                );
                Ok(out)
            }
        }
    }
}

/// The resident encoder of `--mmproj` for a serve seat: the tower of `at` loaded on the card the
/// plan seated it ([`Resident::open`], `model` the context the seat's body runs on) and the
/// `vision` record that names the card, which of the two seats it is and the tower's bytes
/// ([`Resident::announce`], the tower's activations its own). `None` without an encoder. A seat
/// opens it after its model's captures.
#[cfg(feature = "vision")]
pub fn open_resident(
    model: &CudaContext,
    at: Option<Opened>,
) -> Result<Option<Resident>, GateError> {
    let Some(at) = at else {
        return Ok(None);
    };
    let started = std::time::Instant::now();
    let resident = Resident::open(model, &at)?;
    resident.announce(&at, ScratchHome::Own, started);
    Ok(Some(resident))
}

/// The rows of one media call, read back by [`Resident::encode_with`] ([`Resident::encode`] for a
/// merger tower: `K = ()`) and not yet spliced into a prompt call; `K` is the kind a seat's splice
/// gives each position. [`Encoded::rows`] lends them read-only; [`Encoded::prompt`] makes the one
/// call that splices them and consumes them, so no later read can see what it did to its own copy.
#[derive(Debug)]
pub struct Encoded<K = ()> {
    rows: SpanRows<K>,
}

impl<K> Encoded<K> {
    /// The rows of a media call read back elsewhere than [`Resident::encode_with`], wrapped to
    /// take [`Encoded::prompt`]: a gate that holds a seat's prompt step to its body without a
    /// tower (`gate_ds41_media`: the vision set's aligner rows, spliced by [`span_rows_of`])
    /// builds its [`SpanRows`] and hands them here. It only wraps: the prompt call over the rows
    /// is [`Encoded::prompt`], the one call, and a seat's rows come from its tower.
    #[must_use]
    pub fn from_rows(rows: SpanRows<K>) -> Encoded<K> {
        Encoded { rows }
    }

    /// The call's rows and each span's ranges of them.
    #[must_use]
    pub fn rows(&self) -> &SpanRows<K> {
        &self.rows
    }

    /// Step (p) of a media call, the only place a seat's rows pass on their way to the prompt
    /// call: `build` makes the body's spans of the rows (the seat's own: [`SpanRows::media_spans`]
    /// for a body that takes nothing beside positions and rows, [`SpanRows::image_spans`] for one
    /// that takes each image's grid, the rows with their kinds for one that checks a splice
    /// shape), then one [`app::Session::prompt_media`] of `ids` over them, the greedy token after
    /// the last id. It is the call's one residency pass: a body's own `prefill_media` is never
    /// called beside it.
    pub fn prompt<B, F>(
        self,
        s: &mut app::Session<B>,
        ids: &[u32],
        build: F,
    ) -> Result<u32, GateError>
    where
        B: MediaBody,
        F: for<'r> FnOnce(&'r SpanRows<K>) -> Vec<B::Span<'r>>,
    {
        self.prompt_by::<B, _, _>(build, |spans| {
            Ok(s.prompt_media(ids, spans, runtime::Want::Argmax)?.argmax())
        })
    }

    /// [`Encoded::prompt`] with the call the seat's own: `build` makes the body's spans of the
    /// rows, and `call` is the one prompt call over them, which returns the greedy token after
    /// the last id (the session's [`app::Session::prompt_media`], or a draft's media prompt call
    /// that opens the residency pass itself). The rows are consumed, as in [`Encoded::prompt`]:
    /// `call` is the only reader of them. The body `B` is named by the caller (`prompt_by::<B, _,
    /// _>`): a span type does not name its body.
    pub fn prompt_by<B, F, C>(self, build: F, call: C) -> Result<u32, GateError>
    where
        B: MediaBody,
        F: for<'r> FnOnce(&'r SpanRows<K>) -> Vec<B::Span<'r>>,
        C: for<'r> FnOnce(&[B::Span<'r>]) -> Result<u32, GateError>,
    {
        let rows = self.rows;
        let spans = build(&rows);
        call(&spans)
    }
}

/// The host half of a resident's encode ([`Resident::encode_with`]): each image encoded and read
/// back as bf16 by `encode`, the first `n_llm_h · n_llm_w · width` values kept (the tower writes
/// one row of `width` a cell of the plan's grid; fewer is refused by name) and handed to `splice`
/// with the patches, which returns the span's rows and the kind of each of its positions; their
/// count is the image's `span_len`, refused by name when it is not. The span records its image's
/// own token grid ([`SpanAt::grid`]). What a span adds around the cells' rows (V4.1's delimiters,
/// none for a merger's tokens) is `splice`; the rest is the same for every tower.
pub fn span_rows_of<'a, K, E: Display>(
    images: impl IntoIterator<Item = Image<'a>>,
    width: usize,
    encode: impl FnMut(&Patches) -> Result<Vec<u16>, E>,
    splice: impl FnMut(&[u16], &Patches) -> Result<(Vec<u16>, Vec<K>), GateError>,
) -> Result<SpanRows<K>, GateError> {
    span_rows_by(images, width, Kept::Cells, encode, splice)
}

/// Which of a tower's encoded rows a span keeps ([`span_rows_by`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kept {
    /// The first row of each cell of the plan's grid: the tower writes one row a cell and the
    /// seat's splice adds what goes around them.
    Cells,
    /// The first `span_len` rows the image's prepare named: a tower that writes the whole span
    /// itself, its break rows between grid rows included (`pixtral`).
    Span,
    /// The first `span_len - 1` rows the image's prepare named: a tower that writes its span but
    /// the last position, which the seat's splice closes with a row of its own (Mistral 5's
    /// `[IMG_END]`: the text model's embedding of it, `Resident::encode_closed`).
    Closed,
}

/// [`span_rows_of`] keeping the rows `kept` names of each image's encoded rows.
pub fn span_rows_by<'a, K, E: Display>(
    images: impl IntoIterator<Item = Image<'a>>,
    width: usize,
    kept: Kept,
    mut encode: impl FnMut(&Patches) -> Result<Vec<u16>, E>,
    mut splice: impl FnMut(&[u16], &Patches) -> Result<(Vec<u16>, Vec<K>), GateError>,
) -> Result<SpanRows<K>, GateError> {
    let mut out = SpanRows {
        rows: Vec::new(),
        kinds: Vec::new(),
        ats: Vec::new(),
    };
    for Image {
        at,
        input,
        span_len,
    } in images
    {
        let patches = input
            .grid()
            .map_err(|e| format!("the image at {at}: {e}"))?;
        let (h, w) = (patches.plan.n_llm_h, patches.plan.n_llm_w);
        let all = encode(patches).map_err(|e| format!("the image at {at}: {e}"))?;
        let want = match kept {
            Kept::Cells => h * w,
            Kept::Span => span_len,
            Kept::Closed => span_len.saturating_sub(1),
        } * width;
        let image = all.get(..want).ok_or_else(|| {
            format!(
                "the image at {at}: {} encoded values for a {h}x{w} grid, want {want}",
                all.len()
            )
        })?;
        let (rows, kinds) = splice(image, patches)?;
        if kinds.len() != span_len {
            return Err(format!(
                "the image at {at}: a {h}x{w} grid splices {} positions, its prepare said {span_len}",
                kinds.len()
            )
            .into());
        }
        out.ats.push(SpanAt {
            positions: at..at + kinds.len(),
            rows: out.rows.len()..out.rows.len() + rows.len(),
            kinds: out.kinds.len()..out.kinds.len() + kinds.len(),
            grid: patches.plan.span_grid(),
        });
        out.rows.extend(rows);
        out.kinds.extend(kinds);
    }
    Ok(out)
}

/// The splice of a merger tower's span ([`Resident::encode`]): the cells' rows as the tower wrote
/// them, one position a cell, nothing around them — the placeholder's delimiters are ordinary ids.
pub fn merged_cells(rows: &[u16], patches: &Patches) -> Result<(Vec<u16>, Vec<()>), GateError> {
    let cells = patches.plan.n_llm_h * patches.plan.n_llm_w;
    Ok((rows.to_vec(), vec![(); cells]))
}

/// How many of `inputs` are tile groups, when every image is that kind or none is. A mix of a
/// patch grid and a tile group is refused by name: one call is one shape, and the table takes a
/// call's images in one change.
pub fn tile_group_count(inputs: &[&EncoderInput]) -> Result<usize, GateError> {
    let n = inputs
        .iter()
        .filter(|input| matches!(input, EncoderInput::Tiles(_)))
        .count();
    if n != 0 && n != inputs.len() {
        return Err(format!(
            "{n} tile groups among {} images: a call's images are all grids or all \
             canvas groups",
            inputs.len()
        )
        .into());
    }
    Ok(n)
}

/// The rows of `v.tok_embd_sep` a group's tiles draw their separators from: `</image>`,
/// `<slice>`, `</slice>` and `\n`.
const SEPARATOR_ROWS: usize = 4;

/// The rows of one MiniCPM-V image group in the order of its prompt span, whose positions are the
/// group's canvas: for each tile of `group` in canvas order, the tile's cells as the tower wrote
/// them (`encode` reads one back, a row of `width` a cell) and then the separator rows the tile
/// names ([`vision::mrope::Tile::seps`]), each a row of `separators` (the tower's four f32 rows of
/// `v.tok_embd_sep`) rounded to bf16 as the cells are. The span the rows make holds
/// `canvas.rows()` positions, `Marks::rows` of the same canvas; the canvas is returned beside them
/// for the span's shape. A tower with no separator rows, separators of another width, a tile whose
/// grid is not its canvas tile's and a total off the canvas's rows are refused by name.
pub fn group_rows_of<E: Display>(
    group: &Group,
    width: usize,
    separators: Option<&[f32]>,
    mut encode: impl FnMut(&Patches) -> Result<Vec<u16>, E>,
) -> Result<(Vec<u16>, Canvas), GateError> {
    let canvas = *group.canvas();
    let separators = separators.ok_or_else(|| {
        GateError::from("the tower has no separator rows: an image group needs the projector's")
    })?;
    if separators.len() != SEPARATOR_ROWS * width {
        return Err(format!(
            "{} separator values for {SEPARATOR_ROWS} rows of {width}",
            separators.len()
        )
        .into());
    }
    if group.tiles.len() != canvas.tiles() {
        return Err(format!(
            "a group of {} tiles for a canvas of {}",
            group.tiles.len(),
            canvas.tiles()
        )
        .into());
    }
    let mut out = Vec::with_capacity(canvas.rows() * width);
    for (k, patches) in group.tiles.iter().enumerate() {
        let tile = canvas.tile(k);
        if patches.plan.span_grid() != (tile.nx, tile.ny) {
            return Err(format!(
                "tile {k} of the group: a {:?} token grid for a canvas tile of {}x{}",
                patches.plan.span_grid(),
                tile.nx,
                tile.ny
            )
            .into());
        }
        let all = encode(patches).map_err(|e| format!("tile {k} of the group: {e}"))?;
        let want = tile.nx * tile.ny * width;
        let cells = all.get(..want).ok_or_else(|| {
            format!(
                "tile {k} of the group: {} encoded values for a {}x{} grid, want {want}",
                all.len(),
                tile.ny,
                tile.nx
            )
        })?;
        out.extend_from_slice(cells);
        for &row in tile.seps {
            let at = usize::from(row) * width;
            out.extend(
                separators[at..at + width]
                    .iter()
                    .map(|&x| cuda_device::convert::f32_to_bf16_rne(x)),
            );
        }
    }
    if out.len() != canvas.rows() * width {
        return Err(format!(
            "the group's rows are {} values, the canvas's {} rows of {width}",
            out.len(),
            canvas.rows()
        )
        .into());
    }
    Ok((out, canvas))
}

/// [`group_rows_of`] of `group` on `tower`, each tile encoded in turn and read back on `stream`,
/// the stream the tower was opened with; the separator rows are the tower's
/// ([`bloomery_gpu_vision::Tower::separators`]).
#[cfg(feature = "vision")]
pub fn group_rows<T: bloomery_gpu_vision::Tower + ?Sized>(
    tower: &mut T,
    stream: &Arc<cuda_core::CudaStream>,
    group: &Group,
) -> Result<(Vec<u16>, Canvas), GateError> {
    let (width, separators) = (tower.out_dim(), tower.separators().map(<[f32]>::to_vec));
    group_rows_of(group, width, separators.as_deref(), |patches| {
        let encoded = tower.encode(patches).map_err(|e| e.to_string())?;
        bloomery_gpu::to_host(stream, encoded.rows.buf()).map_err(|e| e.to_string())
    })
}

/// Where a tower's activations live.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScratchHome {
    /// The tower's own buffers on GPU.
    Own,
    /// The prompt's arena, lent while no prompt call runs.
    Arena,
    /// Loaded transiently on GPU when live VRAM allows, else host CPU (`seat=on-demand`).
    OnDemand,
    /// Host RAM (CPU vision offload, 0 B GPU VRAM).
    Host,
}

impl ScratchHome {
    fn word(self) -> &'static str {
        match self {
            ScratchHome::Own => "own",
            ScratchHome::Arena => "arena",
            ScratchHome::OnDemand => "on-demand",
            ScratchHome::Host => "host",
        }
    }
}

/// The `vision` record after a tower's load: the card, which seat it is, the tower's weight and
/// activation bytes, where the activations live, the most image tokens one image takes, and the
/// load's seconds.
pub fn record(
    seat: &EncoderSeat,
    (weights, scratch): (u64, u64),
    home: ScratchHome,
    cap: usize,
    load_s: f64,
) -> Record {
    Record::new(&record::VISION)
        .w("card", seat.name.replace(' ', "_"))
        .w("seat", seat.word())
        .u("weights", weights)
        .u("scratch", scratch)
        .w("scratch_home", home.word())
        .u("cap", cap)
        .f("load_s", load_s)
}

/// The `seat` word of a projector [`kept`] drops.
const NOT_LOADED: &str = "not-loaded";

/// The `vision_seat` record of the encoder `at` seated for the plan: the card, which seat it is
/// and the reserve it takes on the stage card (0 off the plan), the tower's card figure and the
/// most image tokens one image takes. Printed with the plan, before any load.
pub fn seat_record(at: &Opened) -> Record {
    seat_line(at, at.seat.word(), None)
}

/// The `vision_seat` record of the encoder a seat seated, nothing without one, so a load without
/// `--mmproj` prints its lines as it did.
pub fn print_seat(at: Option<&Opened>) {
    if let Some(at) = at {
        seat_record(at).eprint();
    }
}

/// What a seat's plans and its open take of `--mmproj`: whether the load is a media load (every
/// sequence holds the rotation table an image's positions rewrite) and the bytes the encoder
/// reserves on the stage card, when its tower sits there.
#[must_use]
pub fn images_of(at: Option<&Opened>) -> (bool, Option<u64>) {
    (at.is_some(), at.and_then(|v| v.seat.reserve))
}

/// The `vision_seat` record of a projector [`kept`] drops: the seat it would have taken, the
/// reserve it would have reserved and what that costs the plan.
fn not_loaded(at: &Opened, costs: &Costs) -> Record {
    seat_line(at, NOT_LOADED, Some(costs))
}

fn seat_line(at: &Opened, seat: &str, dropped: Option<&Costs>) -> Record {
    let (experts, ctx) = match dropped {
        Some(&Costs::Plan { experts, ctx }) => (experts, ctx),
        _ => (0, 0),
    };
    let line = Record::new(&record::VISION_SEAT)
        .w("card", at.seat.name.replace(' ', "_"))
        .w("seat", seat)
        .u("reserve", at.seat.reserve.unwrap_or(0))
        .u("weights", at.card.weights)
        .u("scratch", at.card.scratch)
        .u("cap", at.cap)
        .u("cost_experts", experts)
        .u("cost_ctx", ctx);
    match dropped {
        None => line,
        Some(Costs::Plan { .. }) => line.w("why", "plan-cost"),
        Some(Costs::Whole) => line.w("why", "whole-load"),
        Some(Costs::Refused(e)) => line.w("why", "plan-refused").w("refusal", e),
    }
}

#[cfg(test)]
mod tests {
    use gguf::Value;
    use model::placement::devices::DeviceId;
    use model::placement::workstation::{A6000, RTX_3090};

    use super::*;

    fn flags(args: &[&str]) -> Result<Flags, String> {
        let mut f = Flags::default();
        let mut it = args.iter().copied();
        while let Some(flag) = it.next() {
            if !f.take(flag, &mut it).map_err(|e| e.to_string())? {
                return Err(format!("unread {flag}"));
            }
        }
        Ok(f)
    }

    /// The limits a flag set gives over mtmd's defaults for the Qwen3-VL projector (8 and 4096).
    fn over_qwens(f: &Flags) -> (usize, usize) {
        let l = f.limits_over(TokenLimits::DEFAULT).unwrap();
        (l.min(), l.max())
    }

    /// The four flags in llama-server's spelling; `--no-mmproj` has no value, a limit not given is
    /// the default the caller passes (mtmd's 8 and 4096 here), and every refusal names its flag.
    #[test]
    fn a_repository_can_supply_limits_only_in_a_vision_build() {
        let f = flags(&["--image-max-tokens", "1024"]).unwrap();
        assert_eq!(f.check_source(true).is_ok(), cfg!(feature = "vision"));
        assert!(f.check_source(false).is_err());
    }

    /// A build without `vision` refuses an image flag by name before any model path, whether or not
    /// an `--hf` repository could supply a projector; a start that gives no image flag, or only
    /// `--no-mmproj`, passes. Every seat reaches [`Flags::check_before_model`] before its fetch
    /// (`gate_serve_preflight` runs the seats offline, at the build that has the tower), so the
    /// arm of the build without it is held here, at the check itself.
    #[cfg(not(feature = "vision"))]
    #[test]
    fn check_before_model_refuses_images_in_a_build_without_vision() {
        for from_repo in [false, true] {
            for args in [
                &["--mmproj", "p.gguf"][..],
                &["--image-min-tokens", "16"],
                &["--image-max-tokens", "1024"],
                &["--mmproj", "p.gguf", "--image-max-tokens", "1024"],
            ] {
                let err = flags(args).unwrap().check_before_model(from_repo);
                assert_eq!(
                    err.unwrap_err().to_string(),
                    NO_TOWER,
                    "{args:?}, from_repo {from_repo}"
                );
            }
            for args in [&[][..], &["--no-mmproj"]] {
                flags(args)
                    .unwrap()
                    .check_before_model(from_repo)
                    .unwrap_or_else(|e| panic!("{args:?}, from_repo {from_repo}: {e}"));
            }
        }
    }

    /// Limits given beside `--no-mmproj` have no image input to bound: refused by name before any
    /// model path, as the build's own reason (no tower, or no projector to pick).
    #[test]
    fn check_before_model_refuses_limits_of_disabled_images() {
        let f = flags(&["--no-mmproj", "--image-max-tokens", "1024"]).unwrap();
        let want = if cfg!(feature = "vision") {
            "--image-min-tokens/--image-max-tokens without --mmproj: no image input to bound"
        } else {
            NO_TOWER
        };
        for from_repo in [false, true] {
            assert_eq!(
                f.check_before_model(from_repo).unwrap_err().to_string(),
                want,
                "from_repo {from_repo}"
            );
        }
    }

    #[test]
    fn the_flags_read_llama_servers_spelling() {
        let f = flags(&["--mmproj", "/m/p.gguf", "--image-min-tokens", "16"]).unwrap();
        assert_eq!(f.mmproj().unwrap(), Some(Path::new("/m/p.gguf")));
        assert_eq!(over_qwens(&f), (16, 4096));
        assert!(f.sets_limits());
        let f = flags(&["--no-mmproj", "--image-max-tokens", "1024"]).unwrap();
        assert_eq!(f.mmproj().unwrap(), None);
        assert_eq!(over_qwens(&f), (8, 1024));
        let d = flags(&[]).unwrap();
        assert_eq!((d.mmproj().unwrap(), d.sets_limits()), (None, false));
        assert_eq!(over_qwens(&d), (8, 4096));
        // Another seat flag is the caller's, and is not consumed.
        let mut other = Flags::default();
        assert!(!other.take("--ctx", &mut ["8"].into_iter()).unwrap());
        assert_eq!(other, Flags::default());
    }

    #[test]
    fn the_flags_refuse_by_name() {
        let said = |a: &[&str]| {
            flags(a)
                .and_then(|f| {
                    f.mmproj()
                        .map(|_| ())
                        .and(f.limits_over(TokenLimits::DEFAULT).map(|_| ()))
                        .map_err(|e| e.to_string())
                })
                .unwrap_err()
        };
        assert_eq!(
            said(&["--mmproj"]),
            format!("--mmproj needs a value: {USAGE}")
        );
        assert_eq!(
            said(&["--mmproj", "/m/p.gguf", "--no-mmproj"]),
            "--mmproj /m/p.gguf with --no-mmproj: the two flags contradict; give one"
        );
        assert!(said(&["--image-min-tokens", "x"]).starts_with("--image-min-tokens \"x\": "));
        assert!(said(&["--image-max-tokens", "-1"]).starts_with("--image-max-tokens \"-1\": "));
        assert!(
            said(&["--image-min-tokens", "9", "--image-max-tokens", "8"])
                .starts_with("--image-min-tokens/--image-max-tokens: image size limits: min 9")
        );
        assert!(said(&["--image-min-tokens", "0"]).contains("need 1 <= min <= max"));
    }

    fn device(ordinal: u32, name: &str, gib: u64, uuid: u8) -> DeviceInfo {
        DeviceInfo {
            ordinal,
            name: name.to_owned(),
            total_bytes: gib << 30,
            free_bytes: gib << 30,
            uuid: [uuid; 16],
            pci_bus: format!("0000:0{ordinal}:00.0"),
            held_by: None,
            compute_capability: None,
            granule_bytes: None,
            integrated: false,
        }
    }

    fn on(spec: CardSpec, ordinal: u32, uuid: u8) -> CardSpec {
        CardSpec {
            device: Some(DeviceId {
                ordinal,
                uuid: [uuid; 16],
            }),
            ..spec
        }
    }

    const BYTES: u64 = 1_476_000_000;

    /// Two cards with the plan on one: the encoder takes the card the plan leaves, no reserve.
    #[test]
    fn two_cards_with_the_plan_on_one_seat_the_encoder_off_plan() {
        let census = [
            device(0, "NVIDIA RTX A6000", 48, 1),
            device(1, "NVIDIA GeForce RTX 3090", 24, 2),
        ];
        let plan = [on(A6000, 0, 1)];
        let seat = seat_of(&census, &plan, "a", BYTES).unwrap();
        assert_eq!(
            seat,
            EncoderSeat {
                name: "NVIDIA GeForce RTX 3090".to_owned(),
                ordinal: 1,
                reserve: None,
                mode: SeatMode::Gpu,
            }
        );
        assert_eq!(seat.word(), "off-plan");
        // Of several off-plan cards the smallest, a tie to the lower ordinal.
        let three = [
            device(0, "NVIDIA RTX A6000", 48, 1),
            device(1, "NVIDIA GeForce RTX 3090", 24, 2),
            device(2, "NVIDIA GeForce RTX 4090", 24, 3),
            device(3, "NVIDIA RTX 6000 Ada", 48, 4),
        ];
        let seat = seat_of(&three, &plan, "a", BYTES).unwrap();
        assert_eq!((seat.ordinal, seat.reserve), (1, None));
    }

    /// One card, or every held card on the plan: a reserve of the encoder's bytes on the stage card.
    #[test]
    fn one_card_seats_the_encoder_as_a_stage_reserve() {
        let one = [device(0, "NVIDIA RTX A6000", 48, 1)];
        let seat = seat_of(&one, &[on(A6000, 0, 1)], "a", BYTES).unwrap();
        assert_eq!(
            seat,
            EncoderSeat {
                name: A6000.name.to_owned(),
                ordinal: 0,
                reserve: Some(BYTES),
                mode: SeatMode::Gpu,
            }
        );
        assert_eq!(seat.word(), "stage-reserve");
        let both = [
            device(0, "NVIDIA RTX A6000", 48, 1),
            device(1, "NVIDIA GeForce RTX 3090", 24, 2),
        ];
        let bp = [on(A6000, 0, 1), on(RTX_3090, 1, 2)];
        let seat = seat_of(&both, &bp, "bp", BYTES).unwrap();
        assert_eq!((seat.ordinal, seat.reserve), (0, Some(BYTES)));
        let said = |e: GateError| e.to_string();
        // No visible card at all: the plan has no stage card, or its stage card was never resolved.
        assert_eq!(
            said(seat_of(&[], &[], "x", BYTES).unwrap_err()),
            "--place names no stage card"
        );
        assert_eq!(
            said(seat_of(&[], &[A6000], "a", BYTES).unwrap_err()),
            "--place a: the stage card was not resolved to a device"
        );
    }

    /// The encoder `seat` opened, with a card figure that sums to [`BYTES`].
    fn opened(seat: EncoderSeat) -> Opened {
        Opened {
            path: PathBuf::from("/m/mmproj.gguf"),
            projector: qwen3vl::PROJECTOR_TYPE,
            out_dim: 2560,
            seat,
            media: Arc::new(Stub(1)),
            cap: 4096,
            card: CardBytes {
                weights: 1_000_000_000,
                scratch: 476_000_000,
            },
            limits: TokenLimits::DEFAULT,
        }
    }

    /// The plan-time record: an off-plan seat names its card with reserve 0, a stage seat its
    /// reserve in bytes (the tower's card figure), and both the figure the seat was sized from.
    #[test]
    fn the_seat_record_names_the_seat_and_its_reserve() {
        let both = [
            device(0, "NVIDIA RTX A6000", 48, 1),
            device(1, "NVIDIA GeForce RTX 3090", 24, 2),
        ];
        let off = opened(seat_of(&both, &[on(A6000, 0, 1)], "a", BYTES).unwrap());
        assert_eq!(
            seat_record(&off).line(),
            "vision_seat card=NVIDIA_GeForce_RTX_3090 seat=off-plan reserve=0 weights=1000000000 \
             scratch=476000000 cap=4096 cost_experts=0 cost_ctx=0"
        );
        let bp = [on(A6000, 0, 1), on(RTX_3090, 1, 2)];
        let stage = opened(seat_of(&both, &bp, "bp", BYTES).unwrap());
        assert_eq!(
            seat_record(&stage).line(),
            format!(
                "vision_seat card={} seat=stage-reserve reserve={BYTES} weights=1000000000 \
                 scratch=476000000 cap=4096 cost_experts=0 cost_ctx=0",
                A6000.name.replace(' ', "_")
            )
        );
        assert_eq!(BYTES, stage.card.total());
    }

    /// A media model of one image token.
    struct Stub(u32);

    impl MediaModel for Stub {
        fn image_placeholder(&self, _index: usize) -> std::borrow::Cow<'_, str> {
            std::borrow::Cow::Borrowed("<img>")
        }
        fn image_marker(&self) -> &str {
            "<img>"
        }
        fn image_token(&self) -> Option<u32> {
            Some(self.0)
        }
        fn prepare(&self, _: &vision::Rgb8) -> Result<vision::Prepared, VisionError> {
            Err(VisionError::Limits {
                detail: "the stub prepares nothing".into(),
            })
        }
    }

    fn projector(rule: usize, out_dim: usize, token: u32) -> Projector {
        Projector {
            path: PathBuf::from("/m/mmproj.gguf"),
            rule: &rules()[rule],
            card: CardBytes {
                weights: 1,
                scratch: 2,
            },
            media: Arc::new(Stub(token)),
            out_dim,
            limits: TokenLimits::DEFAULT,
            cap: 4096,
        }
    }

    /// The vocabulary the Qwen3-VL family's text models carry.
    fn qwen_vocab(id: u32) -> Option<String> {
        match id {
            248_053 => Some("<|vision_start|>".to_owned()),
            248_054 => Some("<|vision_end|>".to_owned()),
            248_056 => Some("<|image_pad|>".to_owned()),
            _ => None,
        }
    }

    const QWEN_ROPE: Option<[u32; 4]> = Some([11, 11, 10, 0]);

    fn facts(n_embd: usize, imrope: Option<[u32; 4]>, ple: PleImage) -> TextFacts {
        TextFacts {
            n_embd,
            imrope,
            ple,
        }
    }

    /// The text model's PLE site is the check's third kind: none, a site with no image key, and a
    /// site that names the id the projector's image token must equal.
    #[test]
    fn a_ple_site_is_read_by_its_image_key() {
        assert_eq!(PleImage::of(None), PleImage::Absent);
        assert_eq!(PleImage::of(Some(None)), PleImage::NoKey);
        assert_eq!(PleImage::of(Some(Some(248_056))), PleImage::Id(248_056));
    }

    /// `open_seat` before any file or card: no `--mmproj` is no encoder, a limit without it is
    /// refused by name (also beside `--no-mmproj`), a file that is not there is refused naming it.
    #[test]
    fn open_seat_refuses_by_name_before_a_card() {
        let text = facts(2048, QWEN_ROPE, PleImage::Absent);
        let open = |a: &[&str]| -> Result<bool, GateError> {
            let f = flags(a).unwrap();
            open_seat(&f, f.mmproj()?, Place::A, &[], &text, &qwen_vocab).map(|o| o.is_some())
        };
        assert!(!open(&[]).unwrap());
        assert!(!open(&["--no-mmproj"]).unwrap());
        let limits =
            "--image-min-tokens/--image-max-tokens without --mmproj: no image input to bound";
        assert_eq!(
            open(&["--image-min-tokens", "4"]).unwrap_err().to_string(),
            limits
        );
        assert_eq!(
            open(&["--no-mmproj", "--image-max-tokens", "9"])
                .unwrap_err()
                .to_string(),
            limits
        );
        let gone = open(&["--mmproj", "/nowhere/p.gguf"])
            .unwrap_err()
            .to_string();
        assert!(gone.starts_with("--mmproj /nowhere/p.gguf: "), "{gone}");
    }

    /// `encoder` returns `--mmproj`'s file whatever the mode, and with no `--hf` model file (a
    /// test process names none) no file at all; the contradiction stays refused by name.
    #[test]
    fn the_encoder_is_the_flags_file_without_an_hf_repo() {
        let f = flags(&["--mmproj", "/m/p.gguf"]).unwrap();
        assert_eq!(f.encoder(true).unwrap(), Some(PathBuf::from("/m/p.gguf")));
        assert_eq!(f.encoder(false).unwrap(), Some(PathBuf::from("/m/p.gguf")));
        assert_eq!(Flags::default().encoder(true).unwrap(), None);
        assert_eq!(
            flags(&["--no-mmproj"]).unwrap().encoder(true).unwrap(),
            None
        );
        let both = Flags {
            mmproj: Some(PathBuf::from("/m/p.gguf")),
            no_mmproj: true,
            ..Flags::default()
        };
        assert!(both.encoder(true).is_err());
    }

    #[test]
    fn encoder_for_discovers_local_mmproj_and_honors_no_mmproj_and_takes() {
        let dir = std::env::temp_dir().join(format!(
            "bloomery-vision-seat-encoder-for-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let model = dir.join("target.gguf");
        std::fs::write(&model, b"placeholder").unwrap();

        let mmproj = dir.join("opaque_projector.bin");
        let kv = [
            (
                gguf::GENERAL_ARCHITECTURE.to_owned(),
                Value::String("clip".to_owned()),
            ),
            (
                "clip.projector_type".to_owned(),
                Value::String("qwen3vl_merger".to_owned()),
            ),
            ("clip.vision.projection_dim".to_owned(), Value::U32(2048)),
        ];
        let layout = gguf::write::Layout::new(&kv, Vec::new()).unwrap();
        let file = std::fs::File::create(&mmproj).unwrap();
        gguf::write::Writer::new(file, layout)
            .and_then(gguf::write::Writer::finish)
            .unwrap();

        let expected = cfg!(feature = "vision").then_some(mmproj);
        assert_eq!(
            Flags::default()
                .encoder_for(true, &model, 2048, &["qwen3vl_merger"])
                .unwrap(),
            expected
        );
        // `takes=false`, `--no-mmproj`, wrong hidden, wrong projector type all yield None.
        assert_eq!(
            Flags::default()
                .encoder_for(false, &model, 2048, &["qwen3vl_merger"])
                .unwrap(),
            None
        );
        assert_eq!(
            flags(&["--no-mmproj"])
                .unwrap()
                .encoder_for(true, &model, 2048, &["qwen3vl_merger"])
                .unwrap(),
            None
        );
        assert_eq!(
            Flags::default()
                .encoder_for(true, &model, 4096, &["qwen3vl_merger"])
                .unwrap(),
            None
        );
        assert_eq!(
            Flags::default()
                .encoder_for(true, &model, 2048, &["deepseek41v"])
                .unwrap(),
            None
        );
        // Explicit `--mmproj` takes precedence over local discovery.
        assert_eq!(
            flags(&["--mmproj", "/explicit/p.gguf"])
                .unwrap()
                .encoder_for(true, &model, 2048, &["qwen3vl_merger"])
                .unwrap(),
            Some(PathBuf::from("/explicit/p.gguf"))
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A reserve is free only when the plan gives the same load, experts and context with it; each
    /// cost is named: experts and context lost, the whole load lost, a plan that refuses it. The
    /// dropped projector's record carries the seat it would have taken and the cost in its fields.
    #[test]
    fn a_reserve_is_free_only_when_the_plan_is_unchanged() {
        let placed = |card_experts, ctx| Cost {
            whole: false,
            card_experts,
            ctx,
        };
        assert_eq!(cost_of(placed(940, 4096), Ok(placed(940, 4096))), None);
        assert_eq!(cost_of(Cost::whole(4096), Ok(Cost::whole(4096))), None);
        let one = [device(0, "NVIDIA RTX A6000", 48, 1)];
        let at = opened(seat_of(&one, &[on(A6000, 0, 1)], "a", BYTES).unwrap());
        let said = |costs: Option<Costs>| not_loaded(&at, &costs.unwrap()).line();
        let head = format!(
            "vision_seat card={} seat=not-loaded reserve={BYTES} weights=1000000000 \
             scratch=476000000 cap=4096",
            A6000.name.replace(' ', "_")
        );
        assert_eq!(
            said(cost_of(placed(940, 4096), Ok(placed(727, 4096)))),
            format!("{head} cost_experts=213 cost_ctx=0 why=plan-cost")
        );
        assert_eq!(
            said(cost_of(placed(940, 8192), Ok(placed(940, 4096)))),
            format!("{head} cost_experts=0 cost_ctx=4096 why=plan-cost")
        );
        assert_eq!(
            said(cost_of(Cost::whole(4096), Ok(placed(900, 4096)))),
            format!("{head} cost_experts=0 cost_ctx=0 why=whole-load")
        );
        assert_eq!(
            said(cost_of(placed(940, 4096), Err("no room".to_owned()))),
            format!("{head} cost_experts=0 cost_ctx=0 why=plan-refused refusal=no room")
        );
    }

    /// A load with no prompt pass drops an encoder nobody named and refuses one the start names,
    /// with the flags that give the pass its room. Mutant: a refusal for both, which stops the
    /// text model over a projector its user never gave.
    #[test]
    fn a_load_without_a_pass_keeps_the_text_unless_images_were_asked_for() {
        let one = [device(0, "NVIDIA GeForce RTX 3090", 24, 1)];
        let v = opened(seat_of(&one, &[on(RTX_3090, 0, 1)], "a", BYTES).unwrap());
        let asks = |f: &[&str], others: &[&str]| {
            without_a_pass(&v, &flags(f).unwrap(), "no room", others).map_err(|e| e.to_string())
        };
        assert_eq!(asks(&[], &["context (--ctx-size)"]), Ok(()));
        let named = asks(&["--mmproj", "/m/x"], &["context (--ctx-size)"]).unwrap_err();
        assert_eq!(
            named,
            "--mmproj: an image needs the prompt pass, and this load steps its prompt: no room; give up \
             one of: context (--ctx-size), no --mmproj, --mmproj-offload on-demand"
        );
        let limit = asks(&["--image-max-tokens", "64"], &[]).unwrap_err();
        assert!(
            limit.contains("one of: --no-mmproj and no --image-*-tokens"),
            "{limit}"
        );
    }

    /// An `--hf` projector off the plan is held to the same rule as a stage reserve: a media plan
    /// that costs context drops it, a free one keeps it, and `--mmproj` or a limit keeps it at any
    /// cost.
    #[test]
    fn an_off_plan_projector_stays_only_when_its_media_plan_is_free() {
        let census = [
            device(0, "NVIDIA RTX A6000", 48, 1),
            device(1, "NVIDIA GeForce RTX 3090", 24, 2),
        ];
        let off = || {
            Some(opened(
                seat_of(&census, &[on(A6000, 0, 1)], "a", BYTES).unwrap(),
            ))
        };
        let placed = |ctx| Cost {
            whole: false,
            card_experts: 940,
            ctx,
        };
        let tables = |v: Option<&Opened>| Ok(placed(if v.is_some() { 4096 } else { 8192 }));
        let free = |_: Option<&Opened>| Ok(placed(8192));
        assert!(kept(off(), &flags(&[]).unwrap(), tables).unwrap().is_none());
        assert!(kept(off(), &flags(&[]).unwrap(), free).unwrap().is_some());
        let mmproj = flags(&["--mmproj", "/m/mmproj.gguf"]).unwrap();
        assert!(kept(off(), &mmproj, tables).unwrap().is_some());
        let limit = flags(&["--image-max-tokens", "1024"]).unwrap();
        assert!(kept(off(), &limit, tables).unwrap().is_some());
    }

    /// Context-aware adaptive vision offloading: when a stage-reserve GPU tower shrinks `ctx`,
    /// evicts experts, loses whole-card fit, or causes plan refusal (OOM), `kept` automatically
    /// switches supported projectors to `seat=on-demand` (0 B static VRAM reserve, transient GPU
    /// when live VRAM allows else host CPU fallback), while respecting explicit
    /// `--mmproj-offload auto|on-demand|gpu|cpu` and `--no-mmproj-offload`.
    #[test]
    fn context_aware_kept_offloads_stage_reserve_to_on_demand() {
        let one = [device(0, "NVIDIA GeForce RTX 3090", 24, 1)];
        let stage = || {
            Some(opened(
                seat_of(&one, &[on(RTX_3090, 0, 1)], "a", BYTES).unwrap(),
            ))
        };
        let by_reserve = |v: Option<&Opened>| -> Result<Cost, GateError> {
            let reserve = v.and_then(|o| o.seat.reserve).unwrap_or(0);
            if reserve > 0 {
                Ok(Cost::whole(65_536))
            } else {
                Ok(Cost::whole(131_072))
            }
        };
        // Auto-discovered projector: GPU reserve cuts ctx in half -> auto-selected `seat=on-demand`
        // (0 B static reserve, preserving GPU card name & ordinal for transient GPU probing!).
        let auto = kept(stage(), &flags(&[]).unwrap(), by_reserve)
            .unwrap()
            .expect("auto-selected on-demand instead of not-loaded");
        assert!(auto.seat.is_on_demand());
        assert!(auto.seat.is_zero_reserve());
        assert_eq!(auto.seat.word(), "on-demand");
        assert_eq!(auto.seat.reserve, None);
        assert_eq!(auto.seat.ordinal, 0);
        assert_eq!(
            seat_record(&auto).line(),
            "vision_seat card=3090 seat=on-demand reserve=0 weights=1000000000 \
             scratch=476000000 cap=4096 cost_experts=0 cost_ctx=0"
        );

        // Explicit `--mmproj`: when GPU reserve fits, stays resident on GPU; when GPU reserve
        // OOMs, automatically switches to `seat=on-demand` instead of failing.
        let mmproj = flags(&["--mmproj", "/m/mmproj.gguf"]).unwrap();
        let fits_gpu = kept(stage(), &mmproj, by_reserve).unwrap().unwrap();
        assert!(!fits_gpu.seat.is_zero_reserve());
        assert_eq!(fits_gpu.seat.word(), "stage-reserve");

        let oom_on_gpu = |v: Option<&Opened>| -> Result<Cost, GateError> {
            if v.and_then(|o| o.seat.reserve).is_some() {
                Err("not enough card memory for requested --ctx".into())
            } else {
                Ok(Cost::whole(262_144))
            }
        };
        let saved = kept(stage(), &mmproj, oom_on_gpu).unwrap().unwrap();
        assert!(saved.seat.is_on_demand());
        assert_eq!(saved.seat.word(), "on-demand");

        // Explicit `--mmproj-offload gpu`: never downgrades even when GPU costs ctx or OOMs.
        let gpu_only = flags(&["--mmproj-offload", "gpu"]).unwrap();
        let forced_gpu = kept(stage(), &gpu_only, by_reserve).unwrap().unwrap();
        assert_eq!(forced_gpu.seat.word(), "stage-reserve");

        // Explicit `--mmproj-offload cpu` / `--no-mmproj-offload` -> `seat=host-offload`.
        let host = stage().unwrap().to_host();
        assert!(host.seat.is_host());
        assert_eq!(host.seat.word(), "host-offload");
        assert_eq!(
            seat_record(&host).line(),
            "vision_seat card=host seat=host-offload reserve=0 weights=1000000000 \
             scratch=476000000 cap=4096 cost_experts=0 cost_ctx=0"
        );

        // Every registered projector type in `vision_seat::rules()` has a CPU fallback tower; an
        // unknown/unregistered projector string still falls back to `not-loaded` when GPU costs ctx.
        for r in rules() {
            assert!(
                vision::cpu::supports(r.projector),
                "{} must have a CPU host tower",
                r.projector
            );
        }
        let mut unsupported = stage().unwrap();
        unsupported.projector = "unimplemented_projector";
        assert!(
            kept(Some(unsupported), &flags(&[]).unwrap(), by_reserve)
                .unwrap()
                .is_none()
        );

        // Flag parsing and contradiction checks for `--mmproj-offload` & `--no-mmproj-offload`.
        assert_eq!(flags(&[]).unwrap().offload(), OffloadPolicy::Auto);
        assert_eq!(
            flags(&["--mmproj-offload", "on-demand"]).unwrap().offload(),
            OffloadPolicy::OnDemand
        );
        assert_eq!(
            flags(&["--mmproj-offload", "gpu"]).unwrap().offload(),
            OffloadPolicy::Gpu
        );
        assert_eq!(
            flags(&["--mmproj-offload", "cpu"]).unwrap().offload(),
            OffloadPolicy::Cpu
        );
        let off_flag = flags(&["--no-mmproj-offload"]).unwrap();
        assert!(off_flag.no_mmproj_offload());
        assert_eq!(off_flag.offload(), OffloadPolicy::Cpu);
        assert_eq!(
            flags(&["--no-mmproj", "--no-mmproj-offload"]).unwrap_err(),
            "--no-mmproj with --no-mmproj-offload: the two flags contradict; give one"
        );
        assert_eq!(
            flags(&["--no-mmproj", "--mmproj-offload", "on-demand"]).unwrap_err(),
            "--no-mmproj with --mmproj-offload: the two flags contradict; give one"
        );
        assert!(flags(&["--mmproj-offload", "gpu", "--no-mmproj-offload"]).is_err());
        assert!(flags(&["--mmproj-offload", "bogus"]).is_err());
    }

    /// The projector-to-text checks of the qwen3vl type, each refused by name; the Qwen3.8 text
    /// (PLE with the media token), the Qwen3.6 and Clef texts (no PLE) pass.
    #[test]
    fn a_qwen3vl_projector_is_held_against_its_text_model() {
        let said = |p: &Projector, t: TextFacts, v: &dyn Fn(u32) -> Option<String>| {
            p.check_text(&t, v).unwrap_err().to_string()
        };
        let p = projector(0, 2560, 248_056);
        p.check_text(&facts(2560, QWEN_ROPE, PleImage::Id(248_056)), &qwen_vocab)
            .unwrap();
        p.check_text(&facts(2560, QWEN_ROPE, PleImage::Absent), &qwen_vocab)
            .unwrap();
        assert_eq!(
            said(&p, facts(2048, QWEN_ROPE, PleImage::Absent), &qwen_vocab),
            "--mmproj /m/mmproj.gguf: the encoder's aligner rows are 2560 wide, the model's \
             embedding is 2048"
        );
        assert_eq!(
            said(&p, facts(2560, QWEN_ROPE, PleImage::Absent), &|id| {
                (id != 248_054).then(|| qwen_vocab(id)).flatten()
            }),
            "--mmproj /m/mmproj.gguf: the qwen3vl_merger projector's image id 248054 is \
             \"<|vision_end|>\", and the model's vocabulary holds no such token"
        );
        assert_eq!(
            said(&p, facts(2560, QWEN_ROPE, PleImage::Absent), &|id| {
                if id == 248_056 {
                    Some("<|pad|>".to_owned())
                } else {
                    qwen_vocab(id)
                }
            }),
            "--mmproj /m/mmproj.gguf: the qwen3vl_merger projector's image id 248056 is \
             \"<|image_pad|>\", and the model's vocabulary holds \"<|pad|>\""
        );
        assert_eq!(
            said(&p, facts(2560, None, PleImage::Absent), &qwen_vocab),
            "--mmproj /m/mmproj.gguf: the qwen3vl_merger projector places image rows by IMROPE \
             sections [11, 11, 10, 0], and the text model's rope is not IMROPE"
        );
        assert_eq!(
            said(
                &p,
                facts(2560, Some([24, 20, 20, 0]), PleImage::Absent),
                &qwen_vocab
            ),
            "--mmproj /m/mmproj.gguf: the qwen3vl_merger projector places image rows by IMROPE \
             sections [11, 11, 10, 0], and the text model's rope is IMROPE sections [24, 20, 20, 0]"
        );
        assert_eq!(
            said(
                &p,
                facts(2560, QWEN_ROPE, PleImage::Id(248_044)),
                &qwen_vocab
            ),
            "--mmproj /m/mmproj.gguf: the text model's ple.image_token_id is 248044, the \
             projector's image token is 248056"
        );
        assert_eq!(
            said(&p, facts(2560, QWEN_ROPE, PleImage::NoKey), &qwen_vocab),
            "--mmproj /m/mmproj.gguf: the text model carries per-layer embeddings and no \
             ple.image_token_id, which must be the projector's image token"
        );
    }

    /// V4.1's type asks nothing of the rope, and its one id is the placeholder's string.
    #[test]
    fn a_deepseek41v_projector_is_held_by_its_one_id() {
        let p = projector(1, 4096, 129_264);
        let vocab = |id: u32| (id == 129_264).then(|| "<｜deepseek_image｜>".to_owned());
        p.check_text(&facts(4096, None, PleImage::Absent), &vocab)
            .unwrap();
        let e = p
            .check_text(&facts(4096, None, PleImage::Absent), &qwen_vocab)
            .unwrap_err();
        assert_eq!(
            e.to_string(),
            "--mmproj /m/mmproj.gguf: the deepseek41v projector's image id 129264 is \
             \"<｜deepseek_image｜>\", and the model's vocabulary holds no such token"
        );
    }

    /// The vocabulary of Inkling 2's text model, for the two ids its projector places.
    fn inkling_vocab(id: u32) -> Option<String> {
        match id {
            200_005 => Some("<|content_image|>".to_owned()),
            200_054 => Some("<|unused_200054|>".to_owned()),
            _ => None,
        }
    }

    /// Inkling 2's type is the last row: the template's image mark and the pad id, no rope
    /// sections asked of the text (an image row takes the next position), the limits steering
    /// the plan; the text is held to both ids, each refused by name, to the row width, and to no
    /// per-layer embedding site.
    #[test]
    fn an_inkling2v_projector_is_held_by_its_two_ids() {
        let row = rules().last().expect("the table holds rows");
        assert_eq!(row.projector, "inkling2v");
        assert_eq!(
            row.ids,
            [
                (200_005, "<|content_image|>"),
                (200_054, "<|unused_200054|>")
            ]
        );
        assert_eq!((row.text_rope, row.takes_limits), (None, true));
        let p = projector(rules().len() - 1, 2304, 200_054);
        p.check_text(&facts(2304, None, PleImage::Absent), &inkling_vocab)
            .unwrap();
        let said = |t: TextFacts, v: &dyn Fn(u32) -> Option<String>| {
            p.check_text(&t, v).unwrap_err().to_string()
        };
        assert_eq!(
            said(facts(4096, None, PleImage::Absent), &inkling_vocab),
            "--mmproj /m/mmproj.gguf: the encoder's aligner rows are 2304 wide, the model's \
             embedding is 4096"
        );
        assert_eq!(
            said(facts(2304, None, PleImage::Absent), &|id| {
                (id != 200_054).then(|| inkling_vocab(id)).flatten()
            }),
            "--mmproj /m/mmproj.gguf: the inkling2v projector's image id 200054 is \
             \"<|unused_200054|>\", and the model's vocabulary holds no such token"
        );
        assert_eq!(
            said(facts(2304, None, PleImage::Absent), &|id| {
                if id == 200_005 {
                    Some("<|content_video|>".to_owned())
                } else {
                    inkling_vocab(id)
                }
            }),
            "--mmproj /m/mmproj.gguf: the inkling2v projector's image id 200005 is \
             \"<|content_image|>\", and the model's vocabulary holds \"<|content_video|>\""
        );
        assert_eq!(
            said(facts(2304, None, PleImage::NoKey), &inkling_vocab),
            "--mmproj /m/mmproj.gguf: the text model carries per-layer embeddings and no \
             ple.image_token_id, which must be the projector's image token"
        );
    }

    /// The vocabulary of GLM-5.3-Flash's text model, for the ids its projector places.
    fn glm_vocab(id: u32) -> Option<String> {
        match id {
            154_830 => Some("<|begin_of_image|>".to_owned()),
            154_831 => Some("<|end_of_image|>".to_owned()),
            154_854 => Some("<|image|>".to_owned()),
            _ => None,
        }
    }

    /// GLM's type is the third row: its three ids, no rope sections asked of the text, and the
    /// limits steering its plan; the text is held to the ids, each refused by name, and to the row
    /// width.
    #[test]
    fn a_glm5v_projector_is_held_by_its_three_ids() {
        let row = &rules()[2];
        assert_eq!(row.projector, "glm5v");
        assert_eq!(
            row.ids,
            [
                (154_830, "<|begin_of_image|>"),
                (154_831, "<|end_of_image|>"),
                (154_854, "<|image|>")
            ]
        );
        assert_eq!((row.text_rope, row.takes_limits), (None, true));
        let p = projector(2, 4096, 154_854);
        p.check_text(&facts(4096, None, PleImage::Absent), &glm_vocab)
            .unwrap();
        let said = |t: TextFacts, v: &dyn Fn(u32) -> Option<String>| {
            p.check_text(&t, v).unwrap_err().to_string()
        };
        assert_eq!(
            said(facts(2048, None, PleImage::Absent), &glm_vocab),
            "--mmproj /m/mmproj.gguf: the encoder's aligner rows are 4096 wide, the model's \
             embedding is 2048"
        );
        assert_eq!(
            said(facts(4096, None, PleImage::Absent), &|id| {
                (id != 154_854).then(|| glm_vocab(id)).flatten()
            }),
            "--mmproj /m/mmproj.gguf: the glm5v projector's image id 154854 is \"<|image|>\", \
             and the model's vocabulary holds no such token"
        );
        assert_eq!(
            said(facts(4096, None, PleImage::Absent), &|id| {
                if id == 154_830 {
                    Some("<|begin_of_box|>".to_owned())
                } else {
                    glm_vocab(id)
                }
            }),
            "--mmproj /m/mmproj.gguf: the glm5v projector's image id 154830 is \
             \"<|begin_of_image|>\", and the model's vocabulary holds \"<|begin_of_box|>\""
        );
        assert_eq!(
            said(facts(4096, None, PleImage::Id(154_000)), &glm_vocab),
            "--mmproj /m/mmproj.gguf: the text model's ple.image_token_id is 154000, the \
             projector's image token is 154854"
        );
    }

    /// The keys of GLM-5.3-Flash's mmproj header that the host crate holds a file to
    /// (`glm5v::Hparams::read`), without the architecture and the projector type.
    fn glm5v_header() -> Vec<(String, Value)> {
        let clip =
            |bits: [u32; 3]| Value::Array(bits.map(|b| Value::F32(f32::from_bits(b))).to_vec());
        vec![
            ("clip.has_vision_encoder", Value::Bool(true)),
            ("clip.use_silu", Value::Bool(true)),
            ("clip.vision.block_count", Value::U32(24)),
            ("clip.vision.embedding_length", Value::U32(1024)),
            ("clip.vision.attention.head_count", Value::U32(16)),
            ("clip.vision.feed_forward_length", Value::U32(4096)),
            ("clip.vision.patch_size", Value::U32(14)),
            ("clip.vision.spatial_merge_size", Value::U32(2)),
            ("clip.vision.projection_dim", Value::U32(4096)),
            ("clip.vision.image_size", Value::U32(448)),
            ("clip.vision.image_min_pixels", Value::U32(12_544)),
            ("clip.vision.image_max_pixels", Value::U32(6_272_000)),
            ("clip.vision.swiglu_clamp", Value::F32(10.0)),
            ("clip.vision.attention.layer_norm_epsilon", Value::F32(1e-5)),
            (
                "clip.vision.image_mean",
                clip([0x3ef6_813a, 0x3eea_685e, 0x3ed1_00ff]),
            ),
            (
                "clip.vision.image_std",
                clip([0x3e89_89d0, 0x3e85_c974, 0x3e8d_32a8]),
            ),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v))
        .collect()
    }

    /// A header-only GGUF with `clip.projector_type` `kind` and the keys `more`, deleted when
    /// dropped.
    struct Clip(PathBuf);

    impl Clip {
        fn new(kind: Option<&str>) -> Clip {
            Clip::with(kind, Vec::new())
        }

        fn with(kind: Option<&str>, more: Vec<(String, Value)>) -> Clip {
            use std::sync::atomic::{AtomicUsize, Ordering};
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let mut kvs = vec![(
                gguf::GENERAL_ARCHITECTURE.to_string(),
                Value::String("clip".into()),
            )];
            if let Some(k) = kind {
                kvs.push(("clip.projector_type".to_owned(), Value::String(k.into())));
            }
            kvs.extend(more);
            let layout = gguf::write::Layout::new(&kvs, Vec::new()).expect("layout");
            let path = std::env::temp_dir().join(format!(
                "bloomery-vision-seat-{}-{}.gguf",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            let file = std::fs::File::create(&path).expect("create");
            gguf::write::Writer::new(file, layout)
                .and_then(gguf::write::Writer::finish)
                .expect("write");
            Clip(path)
        }
    }

    impl Drop for Clip {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// The file's own refusals before the host crate reads it: a projector type the seat's text
    /// cannot run, one with no rule, an absent type, a limit on a projector that plans its own, a
    /// file the host crate refuses by key, and a file that is no GGUF.
    #[test]
    fn the_file_is_refused_by_name_before_it_is_read() {
        let open = |c: &Clip, f: &Flags, takes: &[&str]| {
            Projector::open(&c.0, f, takes)
                .err()
                .expect("refused")
                .to_string()
        };
        let none = Flags::default();
        let qwen = Clip::new(Some("qwen3vl_merger"));
        assert_eq!(
            open(&qwen, &none, &["deepseek41v"]),
            format!(
                "--mmproj {}: projector type \"qwen3vl_merger\"; this seat's text model takes \
                 [\"deepseek41v\"]",
                qwen.0.display()
            )
        );
        let stranger = Clip::new(Some("qwen2vl_merger"));
        assert_eq!(
            open(&stranger, &none, &["qwen2vl_merger"]),
            format!(
                "--mmproj {}: projector type \"qwen2vl_merger\" has no rule in the vision \
                 seat's table",
                stranger.0.display()
            )
        );
        let glm = Clip::new(Some("glm5v"));
        assert_eq!(
            open(&glm, &none, &["deepseek41v"]),
            format!(
                "--mmproj {}: projector type \"glm5v\"; this seat's text model takes \
                 [\"deepseek41v\"]",
                glm.0.display()
            )
        );
        let said = open(&glm, &none, &["glm5v"]);
        assert!(
            said.starts_with(&format!("--mmproj {}: metadata clip.", glm.0.display())),
            "{said}"
        );
        let bare = Clip::new(None);
        assert_eq!(
            open(&bare, &none, &["deepseek41v"]),
            format!(
                "--mmproj {}: metadata clip.projector_type: is absent",
                bare.0.display()
            )
        );
        let v41 = Clip::new(Some("deepseek41v"));
        let limited = flags(&["--image-max-tokens", "512"]).unwrap();
        let said = open(&v41, &limited, &["deepseek41v"]);
        assert!(
            said.contains("the deepseek41v projector plans an image from its file's own grid"),
            "{said}"
        );
        let missing = PathBuf::from("/nonexistent/mmproj.gguf");
        let e = Projector::open(&missing, &none, &["deepseek41v"])
            .err()
            .expect("refused");
        assert!(
            e.to_string()
                .starts_with("--mmproj /nonexistent/mmproj.gguf: "),
            "{e}"
        );
    }

    /// The limits are resolved once over the projector's own defaults: GLM's file gives 16 and
    /// 8000 tokens with no flag, each flag moves its own side, and the card figure and the cap
    /// follow the resolved limits; a minimum over the file's maximum is refused by name. The
    /// Qwen3-VL and V4.1 rows hand out mtmd's 8 and 4096.
    #[test]
    fn the_limits_resolve_once_over_the_projectors_own_defaults() {
        let glm = Clip::with(Some("glm5v"), glm5v_header());
        let at = |a: &[&str]| {
            let f = flags(a).unwrap();
            Projector::open(&glm.0, &f, &["glm5v"])
                .map(|p| {
                    (
                        p.limits.min(),
                        p.limits.max(),
                        p.cap,
                        p.card.total(),
                        p.out_dim,
                    )
                })
                .map_err(|e| e.to_string())
        };
        assert_eq!(at(&[]), Ok((16, 8000, 8000, 3_144_794_112, 4096)));
        assert_eq!(
            at(&["--image-max-tokens", "1024"]),
            Ok((16, 1024, 1024, 1_386_172_416, 4096))
        );
        assert_eq!(
            at(&["--image-min-tokens", "100"]),
            Ok((100, 8000, 8000, 3_144_794_112, 4096))
        );
        assert_eq!(
            at(&["--image-min-tokens", "9000"]),
            Err(
                "--image-min-tokens/--image-max-tokens: image size limits: min 9000 and max \
                 8000 tokens; need 1 <= min <= max"
                    .to_owned()
            )
        );
        let bare = |kind: &str| {
            let c = Clip::new(Some(kind));
            let file = Gguf::open(&c.0).expect("opens");
            let rule = rules()
                .iter()
                .find(|r| r.projector == kind)
                .expect("a rule");
            let l = (rule.default_limits)(&file).expect("limits");
            (l.min(), l.max())
        };
        assert_eq!(bare("qwen3vl_merger"), (8, 4096));
        assert_eq!(bare("deepseek41v"), (8, 4096));
    }

    /// The seat takes the projector's resolved limits, cap and card figure as they are, so the
    /// tower is loaded at the limits its card figure was computed for.
    #[test]
    fn a_seated_projector_keeps_the_limits_it_was_opened_at() {
        let mut p = projector(2, 4096, 154_854);
        p.limits = TokenLimits::new(16, 1024).unwrap();
        p.cap = 1024;
        let seat = EncoderSeat {
            name: "NVIDIA RTX A6000".to_owned(),
            ordinal: 0,
            reserve: Some(3),
            mode: SeatMode::Gpu,
        };
        let at = p.seated(seat.clone());
        assert_eq!((at.limits.min(), at.limits.max(), at.cap), (16, 1024, 1024));
        assert_eq!((at.card.total(), at.seat), (3, seat));
        assert_eq!(at.path, PathBuf::from("/m/mmproj.gguf"));
    }

    /// An image of a media call reads its three facts off the prepare: the position its span starts
    /// at, the encoder input it reads (that one, not a copy) and the positions it takes.
    #[test]
    fn an_image_is_read_off_its_prepare() {
        let prepared = Prepared::of_grid(7, patches(2, 3));
        let image = Image::of(5, &prepared);
        assert_eq!((image.at, image.span_len), (5, 7));
        assert!(std::ptr::eq(image.input, &prepared.input));
    }

    /// The `vision` record: the line the old eprintln printed, with the home and the cap added,
    /// read back whole by its kind.
    #[test]
    fn the_vision_record_renders_and_reads_back() {
        let seat = EncoderSeat {
            name: "NVIDIA GeForce RTX 3090".to_owned(),
            ordinal: 1,
            reserve: None,
            mode: SeatMode::Gpu,
        };
        let line = record(
            &seat,
            (970_924_032, 339_878_648),
            ScratchHome::Own,
            1024,
            3.04,
        )
        .line();
        assert_eq!(
            line,
            "vision card=NVIDIA_GeForce_RTX_3090 seat=off-plan weights=970924032 \
             scratch=339878648 scratch_home=own cap=1024 load_s=3.0"
        );
        let log = record::Log::of(&line, &[&record::VISION]);
        let f = log.one(&record::VISION).unwrap();
        assert_eq!(f.word("seat").unwrap(), "off-plan");
        assert_eq!(
            (f.u64("weights").unwrap(), f.u64("cap").unwrap()),
            (970_924_032, 1024)
        );
        let reserve = EncoderSeat {
            reserve: Some(1),
            ..seat
        };
        let line = record(&reserve, (1, 2), ScratchHome::Arena, 4096, 0.5).line();
        assert!(
            line.contains("seat=stage-reserve") && line.contains("scratch_home=arena"),
            "{line}"
        );
    }

    /// Values a position holds in the span tests.
    const W: usize = 3;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Kind {
        Start,
        Image,
        NewLine,
        End,
    }

    fn patches(h: usize, w: usize) -> Patches {
        Patches {
            plan: vision::GridPlan {
                n_llm_h: h,
                n_llm_w: w,
                best_h: 0,
                best_w: 0,
            },
            n_vit_h: 0,
            n_vit_w: 0,
            patch_len: 0,
            bf16: Vec::new(),
        }
    }

    /// One image's encoder input: the patch grid `patches` builds.
    fn grid_input(h: usize, w: usize) -> EncoderInput {
        EncoderInput::Grid(patches(h, w))
    }

    /// The rows a tower writes for a plan's grid, one row a cell.
    fn cells(p: &Patches) -> usize {
        p.plan.n_llm_h * p.plan.n_llm_w
    }

    /// A merger tower's span ([`merged_cells`]) is the rows the tower wrote, a position a cell of
    /// the plan's grid, with nothing around them.
    #[test]
    fn a_merged_span_is_the_cells_rows() {
        let rows: Vec<u16> = (0..6 * W as u16).collect();
        let (span, kinds) = merged_cells(&rows, &patches(2, 3)).unwrap();
        assert_eq!(span, rows);
        assert_eq!(kinds.len(), 6);
    }

    /// A merger tower's spans become the plain spans of a media call: each at its own positions
    /// over its own values of the one buffer of rows.
    #[test]
    fn merged_spans_are_plain_media_spans_over_the_one_buffer() {
        let (a, b) = (grid_input(1, 2), grid_input(2, 1));
        let images = [
            Image {
                at: 3,
                input: &a,
                span_len: 2,
            },
            Image {
                at: 9,
                input: &b,
                span_len: 2,
            },
        ];
        let mut n = 0u16;
        let encode = |p: &Patches| -> Result<Vec<u16>, String> {
            n += 1;
            Ok((0..(cells(p) * W) as u16).map(|i| n * 100 + i).collect())
        };
        let got = span_rows_of(images, W, encode, merged_cells).unwrap();
        let spans = got.media_spans();
        assert_eq!(spans.len(), 2);
        assert_eq!(spans[0].at, 3..5);
        assert_eq!(spans[0].rows, [100, 101, 102, 103, 104, 105]);
        assert_eq!(spans[1].at, 9..11);
        assert_eq!(spans[1].rows, [200, 201, 202, 203, 204, 205]);
    }

    /// The values a tower writes for a plan's grid, 0, 1, 2, ... one row a cell.
    fn ramp(p: &Patches) -> Result<Vec<u16>, String> {
        Ok((0..(cells(p) * W) as u16).collect())
    }

    /// The two spans of a merged call as `ImageSpan`s: the same positions over the same values as
    /// the plain spans, each with the grid of its own image.
    #[test]
    fn image_spans_are_the_media_spans_with_each_spans_grid() {
        let (a, b) = (grid_input(1, 2), grid_input(2, 1));
        let images = [
            Image {
                at: 3,
                input: &a,
                span_len: 2,
            },
            Image {
                at: 9,
                input: &b,
                span_len: 2,
            },
        ];
        let got = span_rows_of(images, W, ramp, merged_cells).unwrap();
        let spans = got.image_spans();
        assert_eq!(spans.len(), 2);
        assert_eq!(
            (spans[0].span.at.clone(), spans[0].shape),
            (3..5, ImageShape::Grid(2, 1))
        );
        assert_eq!(
            (spans[1].span.at.clone(), spans[1].shape),
            (9..11, ImageShape::Grid(1, 2))
        );
        let plain = got.media_spans();
        assert_eq!(spans[0].span.rows, plain[0].rows);
        assert_eq!(spans[1].span.rows, plain[1].rows);
    }

    /// Two images of equal area whose grids are each other's transpose: a span takes the grid of
    /// its own image, `(nx, ny)` = `(n_llm_w, n_llm_h)`, in feed order. A swapped pair, or a span
    /// given another image's grid, still holds `nx · ny` positions, so `ImageSpan::check` passes it.
    #[test]
    fn equal_area_images_keep_their_own_swapped_grids_in_feed_order() {
        let (a, b) = (grid_input(2, 3), grid_input(3, 2));
        let images = [
            Image {
                at: 3,
                input: &a,
                span_len: 6,
            },
            Image {
                at: 12,
                input: &b,
                span_len: 6,
            },
        ];
        let got = span_rows_of(images, W, ramp, merged_cells).unwrap();
        let spans = got.image_spans();
        assert_eq!(spans.len(), 2);
        let grid = |input: &EncoderInput| {
            let p = input.grid().expect("a grid");
            ImageShape::Grid(p.plan.span_grid().0, p.plan.span_grid().1)
        };
        assert_eq!(spans[0].shape, grid(&a));
        assert_eq!(spans[1].shape, grid(&b));
        assert_eq!(
            [spans[0].shape, spans[1].shape],
            [ImageShape::Grid(3, 2), ImageShape::Grid(2, 3)]
        );
        assert!(ImageSpan::check("test", &spans, 30, W).is_ok());
        assert_eq!(
            ImageSpan::rows_of(0, &spans),
            [(3, 3, 2), (12, 2, 3)],
            "the rotation table's (first row, nx, ny)"
        );
    }

    /// A span that adds rows around the tower's: a Start row of 9s, each grid row's cells and a
    /// NewLine row of 8s, an End row of 7s.
    fn delimited(rows: &[u16], p: &Patches) -> Result<(Vec<u16>, Vec<Kind>), GateError> {
        let (mut out, mut kinds) = (vec![9; W], vec![Kind::Start]);
        for row in rows.chunks(p.plan.n_llm_w * W) {
            out.extend_from_slice(row);
            kinds.extend(vec![Kind::Image; row.len() / W]);
            out.extend([8; W]);
            kinds.push(Kind::NewLine);
        }
        out.extend([7; W]);
        kinds.push(Kind::End);
        Ok((out, kinds))
    }

    #[test]
    fn two_images_come_back_in_one_pair_of_buffers_with_each_spans_ranges() {
        let (a, b) = (grid_input(2, 2), grid_input(1, 3));
        let images = [
            Image {
                at: 5,
                input: &a,
                span_len: 8,
            },
            Image {
                at: 20,
                input: &b,
                span_len: 6,
            },
        ];
        let mut seen = Vec::new();
        // The tower's rows of image n: values n·100…, and the first image's window is wider than
        // its grid: only the grid's rows are the image's.
        let encode = |p: &Patches| -> Result<Vec<u16>, String> {
            seen.push((p.plan.n_llm_h, p.plan.n_llm_w));
            let n = seen.len() as u16;
            let len = cells(p) * W + if n == 1 { 2 * W } else { 0 };
            Ok((0..len as u16).map(|i| n * 100 + i).collect())
        };
        let got = span_rows_of(images, W, encode, delimited).unwrap();
        assert_eq!(seen, [(2, 2), (1, 3)]);
        assert_eq!(
            got.ats,
            [
                SpanAt {
                    positions: 5..13,
                    rows: 0..8 * W,
                    kinds: 0..8,
                    grid: (2, 2)
                },
                SpanAt {
                    positions: 20..26,
                    rows: 8 * W..14 * W,
                    kinds: 8..14,
                    grid: (3, 1)
                },
            ]
        );
        assert_eq!((got.rows.len(), got.kinds.len()), (14 * W, 14));
        let one = &got.rows[got.ats[0].rows.clone()];
        let cell = |first: u16| [first, first + 1, first + 2];
        let want_one: Vec<u16> = [
            [9; W],
            cell(100),
            cell(103),
            [8; W],
            cell(106),
            cell(109),
            [8; W],
            [7; W],
        ]
        .concat();
        assert_eq!(one, want_one);
        let two = &got.rows[got.ats[1].rows.clone()];
        let want_two: Vec<u16> = [[9; W], cell(200), cell(203), cell(206), [8; W], [7; W]].concat();
        assert_eq!(two, want_two);
        assert_eq!(
            &got.kinds[got.ats[1].kinds.clone()],
            [
                Kind::Start,
                Kind::Image,
                Kind::Image,
                Kind::Image,
                Kind::NewLine,
                Kind::End
            ]
        );
    }

    #[test]
    fn a_short_window_a_wrong_span_and_a_failed_encode_are_refused_by_name() {
        let p = grid_input(2, 2);
        let image = |span_len| {
            [Image {
                at: 5,
                input: &p,
                span_len,
            }]
        };
        let rows = |len: usize| move |_: &Patches| Ok::<_, String>(vec![1; len]);
        let refused = |r: Result<SpanRows<Kind>, GateError>| r.unwrap_err().to_string();
        let short = span_rows_of(image(8), W, rows(4 * W - 1), delimited);
        assert_eq!(
            refused(short),
            "the image at 5: 11 encoded values for a 2x2 grid, want 12"
        );
        let span = span_rows_of(image(7), W, rows(4 * W), delimited);
        assert_eq!(
            refused(span),
            "the image at 5: a 2x2 grid splices 8 positions, its prepare said 7"
        );
        let failed = span_rows_of(
            image(8),
            W,
            |_: &Patches| Err::<Vec<u16>, _>("device lost"),
            delimited,
        );
        assert_eq!(refused(failed), "the image at 5: device lost");
    }

    use vision::arch::minicpmv::group::preprocess_group;
    use vision::arch::minicpmv::{Hparams, Marks, Sep};

    /// MiniCPM-V 4.7's mmproj figures (35B-A3B): the slice size is the file's 448.
    fn minicpm_hp() -> Hparams {
        Hparams {
            n_layer: 27,
            dim: 1152,
            n_head: 16,
            ff: 4304,
            patch: 14,
            slice_size: 448,
            merge: 4,
            max_slices: 9,
            merger_after: 6,
            out_dim: 2048,
            eps: 1e-6,
        }
    }

    const PAD: u32 = 900;

    fn marks() -> Marks {
        Marks {
            image_id_open: 101,
            image_id_close: 102,
            image_open: 103,
            image_close: 104,
            slice_open: 105,
            slice_close: 106,
            row_end: 107,
            digits: std::array::from_fn(|d| 200 + d as u32),
        }
    }

    /// Four distinct separator rows of `W` f32, the last value of the first not a bf16 value.
    fn separator_rows() -> Vec<f32> {
        let mut rows: Vec<f32> = (0..4 * W).map(|i| 1.0 + i as f32 / 4.0).collect();
        rows[W - 1] = 1.0 + 1.0 / 1024.0;
        rows
    }

    /// The rows the prompt's span carries, read off `Marks::rows` of the canvas alone: a run of
    /// pad ids is one tile's cells (the tower's rows of tile `k`), and every other id is the
    /// separator row its mark names. A tower writes `1000·(k + 1) + i` as value `i` of tile `k`.
    fn rows_by_marks(canvas: &Canvas) -> Vec<u16> {
        let (marks, seps) = (marks(), separator_rows());
        let ids = marks.rows(canvas, PAD);
        let (mut out, mut tile, mut cell, mut in_run) = (Vec::new(), 0u16, 0usize, false);
        for id in ids {
            if id == PAD {
                if !in_run {
                    (tile, cell, in_run) = (tile + 1, 0, true);
                }
                out.extend((0..W).map(|j| 1000 * tile + (cell * W + j) as u16));
                cell += 1;
            } else {
                in_run = false;
                let row = [Sep::ImageEnd, Sep::SliceStart, Sep::SliceEnd, Sep::RowEnd]
                    .into_iter()
                    .find(|&s| marks.sep(s) == id)
                    .expect("a separator mark")
                    .row();
                out.extend(
                    seps[row * W..(row + 1) * W]
                        .iter()
                        .map(|&x| vision::preprocess::f32_to_bf16(x)),
                );
            }
        }
        out
    }

    /// A fake tower: tile `k` (in call order) gets `cells · W + 2` values `1000·(k + 1) + i`, a
    /// window wider than its grid as a tower's buffer is.
    fn fake_tower(group: &Group) -> impl FnMut(&Patches) -> Result<Vec<u16>, String> + use<> {
        let mut k = 0u16;
        let cells: Vec<usize> = group.tiles.iter().map(cells).collect();
        move |_| {
            let n = cells[usize::from(k)] * W + 2;
            k += 1;
            Ok((0..n as u16).map(|i| 1000 * k + i).collect())
        }
    }

    /// A group's rows are, per tile in canvas order, the tower's cells then the separator rows the
    /// tile names, rounded to bf16 as the cells are: the order `Marks::rows` gives the prompt's
    /// ids, for the overview alone and for the 1000x700 image's overview and four slices.
    #[test]
    fn a_groups_rows_are_each_tiles_cells_then_its_separator_rows() {
        let hp = minicpm_hp();
        for (w, h, rows, tiles) in [(200, 200, 65, 1), (1000, 700, 360, 5)] {
            let group =
                preprocess_group(&vision::Rgb8::filled(w, h, [10, 20, 30]), &hp).expect("group");
            assert_eq!((group.rows(), group.tiles.len()), (rows, tiles), "{w}x{h}");
            let (got, canvas) =
                group_rows_of(&group, W, Some(&separator_rows()), fake_tower(&group))
                    .expect("the group's rows");
            assert_eq!(canvas, *group.canvas(), "{w}x{h}");
            assert_eq!(got.len(), rows * W, "{w}x{h}: one row a position");
            assert_eq!(got, rows_by_marks(&canvas), "{w}x{h}: rows in Marks order");
        }
    }

    /// A group needs its tower's separator rows, whole; a tile reads as many cells as its canvas
    /// tile holds.
    #[test]
    fn a_group_without_its_separators_or_cells_is_refused_by_name() {
        let hp = minicpm_hp();
        let group =
            preprocess_group(&vision::Rgb8::filled(200, 200, [1, 2, 3]), &hp).expect("group");
        let refused = |separators: Option<&[f32]>, cells: usize| {
            group_rows_of(&group, W, separators, move |_: &Patches| {
                Ok::<_, String>(vec![1u16; cells])
            })
            .unwrap_err()
            .to_string()
        };
        let need = 64 * W;
        assert_eq!(
            refused(None, need),
            "the tower has no separator rows: an image group needs the projector's"
        );
        assert_eq!(
            refused(Some(&separator_rows()[..4 * W - 1]), need),
            format!("{} separator values for 4 rows of {W}", 4 * W - 1)
        );
        assert_eq!(
            refused(Some(&separator_rows()), need - 1),
            format!(
                "tile 0 of the group: {} encoded values for a 8x8 grid, want {need}",
                need - 1
            )
        );
    }

    /// A reader that encodes one grid refuses a tile group by name, and does not ask the tower.
    /// 448×448 is one overview: 64 cells and the `</image>` row, one tile.
    #[test]
    fn a_tile_group_handed_to_a_grid_encode_is_refused_by_name() {
        let group = preprocess_group(&vision::Rgb8::filled(448, 448, [1, 2, 3]), &minicpm_hp())
            .expect("group");
        let (tiles, span) = (group.tiles.len(), group.rows());
        assert_eq!((tiles, span), (1, 65));
        let input = EncoderInput::Tiles(group);
        let mut encoded = false;
        let err = span_rows_of(
            [Image {
                at: 4,
                input: &input,
                span_len: span,
            }],
            W,
            |_: &Patches| {
                encoded = true;
                Ok::<Vec<u16>, String>(Vec::new())
            },
            merged_cells,
        )
        .expect_err("a tile group is not a grid")
        .to_string();
        assert!(
            !encoded,
            "a grid reader refuses a tile group before it encodes"
        );
        assert_eq!(
            err,
            "the image at 4: the image is a group of 1 tiles, not one patch grid; \
             this encoder runs one grid per image"
        );
    }

    /// A call is all grids or all tile groups. The count is how many groups it holds, and a mix
    /// names both numbers.
    #[test]
    fn a_call_is_all_grids_or_all_tile_groups() {
        let grid = grid_input(1, 1);
        let group = preprocess_group(&vision::Rgb8::filled(448, 448, [4, 5, 6]), &minicpm_hp())
            .expect("group");
        let tiles = EncoderInput::Tiles(group);
        assert_eq!(tile_group_count(&[]).expect("no image"), 0);
        assert_eq!(tile_group_count(&[&grid, &grid]).expect("grids"), 0);
        assert_eq!(tile_group_count(&[&tiles, &tiles]).expect("groups"), 2);
        let err = tile_group_count(&[&grid, &tiles])
            .expect_err("a grid beside a group")
            .to_string();
        assert_eq!(
            err,
            "1 tile groups among 2 images: a call's images are all grids or all canvas groups"
        );
    }

    /// The seat serves a Hy4 projector under the marks the text file's vocabulary holds: with the
    /// Hy4.1-flash checkpoint's tag the prompt's placeholder is that tag's, and a vocabulary without the marks is
    /// refused by the file's name. Mutant: [`Projector::respell`] left out of [`open_seat`]'s order,
    /// or keeping the media it got.
    #[test]
    fn a_hy4v_projector_takes_the_vocabularys_marks() {
        let i = rules()
            .iter()
            .position(|r| r.projector == hy4v::PROJECTOR_TYPE)
            .expect("the table's row");
        let mut p = projector(i, 3072, hy4v::media::IMAGE_PAD_ID);
        let rule = vision::size::SizeRule::new(16, 2, p.limits).expect("a rule");
        p.media = Arc::new(hy4v::Media::new(
            rule,
            vision::preprocess::ChannelStats::HALF,
        ));
        let theirs = hy4v::media::IMAGE_PLACEHOLDER.replace(":6124c78e", ":opensource");
        let marks: Vec<String> = theirs.split_inclusive('>').map(str::to_owned).collect();
        let vocab = |id: u32| {
            let at = [
                hy4v::media::IMAGE_START_ID,
                hy4v::media::IMAGE_PAD_ID,
                hy4v::media::IMAGE_END_ID,
            ];
            Some(marks[at.iter().position(|&i| i == id)?].clone())
        };
        let e = p.respell(&|_| None).unwrap_err().to_string();
        assert!(e.starts_with("--mmproj /m/mmproj.gguf: "), "{e}");
        p.respell(&vocab).expect("the marks are the vocabulary's");
        assert_eq!(p.media.image_marker(), theirs);
    }

    /// Hy4's image rows stand at the sequence's own positions, so its projector takes a text file
    /// that writes no rope sections and refuses one that does (llama.cpp's converter writes them) by
    /// naming them; no other row of the table asks that. Mutant: `sequence_rows` false on its row, or
    /// true on MiniCPM-V's, whose text file's sections place its rows.
    #[test]
    fn a_hy4v_projector_is_refused_by_a_text_file_with_rope_sections() {
        let i = rules()
            .iter()
            .position(|r| r.projector == hy4v::PROJECTOR_TYPE)
            .expect("the table's row");
        let asks: Vec<&str> = rules()
            .iter()
            .filter(|r| r.sequence_rows)
            .map(|r| r.projector)
            .collect();
        assert_eq!(asks, [hy4v::PROJECTOR_TYPE]);
        let p = projector(i, 3072, hy4v::media::IMAGE_PAD_ID);
        p.check_text(&facts(3072, None, PleImage::Absent), &|_| None)
            .unwrap();
        let sections = facts(3072, Some([12, 10, 10, 0]), PleImage::Absent);
        assert_eq!(
            p.check_text(&sections, &|_| None).unwrap_err().to_string(),
            format!(
                "--mmproj /m/mmproj.gguf: the text file places image rows by rope sections \
                 [12, 10, 10, 0], and this engine places the {} projector's rows at the sequence's \
                 own positions",
                hy4v::PROJECTOR_TYPE
            )
        );
    }

    /// MiniCPM-V's row asks nothing of the text rope or the vocabulary's ids, takes no limit
    /// flag, and sizes the tower for a 70-token tile.
    #[test]
    fn a_minicpmv_projector_sizes_a_70_token_tile() {
        let row = &rules()[3];
        assert_eq!(row.projector, "minicpmv4_7");
        assert!(row.ids.is_empty());
        assert_eq!((row.text_rope, row.takes_limits), (None, false));
        let c = Clip::new(Some("minicpmv4_7"));
        let file = Gguf::open(&c.0).expect("opens");
        let limits = (row.default_limits)(&file).expect("70-token bound");
        assert_eq!((limits.min(), limits.max()), (1, MINICPM_TILE_TOKENS));
        assert_eq!((row.cap)(&file, limits).expect("cap"), MINICPM_TILE_TOKENS);
        assert_eq!(MINICPM_TILE_TOKENS * MINICPM_PATCHES_PER_TOKEN, 1120);
    }
}
